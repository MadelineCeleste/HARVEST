import numpy as np
from .DHNG import MIXED, UNKNOWN, UNOWNED

CORE_MIN_AXIS = 1e-3

def fit_MVEE(x, x_opt, n_nearest = None):

    x = np.unique(x, axis=0)
    x = x[np.any(x != x_opt, axis=1)]

    if n_nearest is not None and n_nearest < 0:
        raise ValueError("n_nearest must be non-negative")

    idx = np.argsort(np.sum((x - x_opt)**2, axis=1))
    x_near = x[idx[:n_nearest]]

    x = np.vstack([x_opt, x_near])
    n, n_dim = x.shape

    #### Below - Khachiyan's algorithm ####

    #todo: tol and max_iter parameters below should be setable, of course
    p = n_dim + 1
    tol = 0.01
    max_iter = 500

    Q = np.column_stack((x, np.ones(n)))
    weights = np.full(n, 1/n)

    for _ in range(max_iter):

        H = Q.T @ (weights[:,None] * Q)
        try:
            solve = np.linalg.solve(H, Q.T).T
        except np.linalg.LinAlgError:
            solve = (np.linalg.pinv(H) @ Q.T).T
        M = np.sum(Q*solve, axis=1)
        j = np.argmax(M)

        if M[j] <= (1+tol)*p:
            break

        alpha = (M[j] - p)/(p*(M[j]-1))
        weights *= 1-alpha
        weights[j] += alpha

    center = weights @ x
    centered = x - center
    S = centered.T @ ((weights[:, None]) * centered)

    #usual regularisation because numerical can be annoying for small MVEEs
    reg = 1e-12 * max(np.trace(S)/n_dim, 1e-30)
    identity = np.eye(n_dim)
    shape = n_dim * (S + reg * identity)
    scores = np.sum(centered * np.linalg.solve(shape, centered.T).T, axis=1)
    shape *= max(1.0, scores.max())
    shape += CORE_MIN_AXIS**2 * identity
    A = np.linalg.inv(shape)

    return(center, A)

def fit_weighted_quadratic(U, y, hb):

    n, n_dim = U.shape

    if hb <= 0:
        return None

    V = U/hb

    relative_radii = np.linalg.norm(V,axis=1)
    sqrt_w = np.maximum(0,1 - relative_radii**2)

    i,j = np.triu_indices(n_dim)
    quadratic_terms = V[:,i]*V[:,j]
    mat_design = np.column_stack((quadratic_terms, V, np.ones(n)))

    n_coeff = mat_design.shape[1]
    if np.count_nonzero(sqrt_w) < n_coeff:
        return(None)

    R = mat_design*sqrt_w[:,None]
    target = y*sqrt_w

    gram = R.T@R
    reg = 1e-12*np.trace(gram)/n_coeff
    gram += reg*np.eye(n_coeff)

    try:
        beta = np.linalg.solve(gram, R.T@target)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(R, target, rcond=None)[0]

    n_quad = len(i)
    Q = np.zeros((n_dim,n_dim))
    Q[i,j] = beta[:n_quad] / hb**2
    Q = (Q + Q.T)/2

    b = beta[n_quad:n_quad + n_dim] / hb
    c = beta[-1]

    return(Q, b, c)

def test_rank(true_diff, pred_diff, accuracy):

    use = np.abs(true_diff) > accuracy
    m = np.count_nonzero(use)

    if m == 0:
        return(False)

    true_rank = np.count_nonzero(true_diff[use]<0)
    pred_rank = np.count_nonzero(pred_diff[use]<0)

    random_error = (true_rank * (true_rank+1) + (m-true_rank)*(m-true_rank+1))/(2*(m+1))

    pred = abs(pred_rank - true_rank) > random_error

    return(pred)

def quadratic_core(x, y, x_opt, cov, accuracy):

    n, n_dim = x.shape

    q = (n_dim+1)*(n_dim+2)//2
    init_p = 2*q

    if (n < init_p + 3):
        return None

    eta = 1e-12 * np.trace(cov)/n_dim
    L = np.linalg.cholesky(cov + eta*np.eye(n_dim))

    U = np.linalg.solve(L, (x - x_opt).T).T
    radii = np.linalg.norm(U, axis=1)
    order = np.argsort(radii)

    #min number of first points to verify full quadratic model number of coefficients

    #### Fit of f(u)=u@Q@u + b@U + c in n-D ####

    accepted = order[:init_p].tolist()
    batch_size = max(1, n//150)

    current_fit = None
    peak_fit = None
    y_hat = np.empty(n)

    for i in range(init_p, n, batch_size):

        candidates = order[i:i+batch_size]
        hb = radii[candidates[-1]]

        if peak_fit is None:
            current_fit = fit_weighted_quadratic(U[accepted], y[accepted], hb)

            if current_fit is None:
                accepted.extend(candidates)
                continue

            Q, b, c = current_fit
            if np.linalg.eigvalsh(Q)[-1] < 0:
                peak_fit = current_fit

        Q, b, c = current_fit
        rows = np.concatenate((accepted[-init_p:], candidates))
        u = U[rows]
        y_hat[rows] = np.sum((u@Q)*u, axis=1) + u@b + c

        failed = False

        for j in candidates:
            jury = accepted[-init_p:]

            if test_rank(y[j] -  y[jury], y_hat[j] - y_hat[jury], accuracy):
                failed = True
                break

            accepted.append(j)

        if failed:
            break

        #whole batch is good to go
        if peak_fit is not None:
            current_fit = fit_weighted_quadratic(U[accepted], y[accepted], hb)
            if current_fit is None:
                break

            Q, b, c = current_fit
            if np.linalg.eigvalsh(Q)[-1] < 0:
                peak_fit = current_fit

    if peak_fit is None:
        return(None)

    Q, b, c = peak_fit
    accepted = np.asarray(accepted, dtype=int)

    #### Mapping back the quadratic core ####
    u0 = -0.5 * np.linalg.solve(Q, b)
    center = x_opt + L@u0

    U_acc = U[accepted]
    pred = np.sum((U_acc@Q)*U_acc, axis=1) + U_acc @ b + c
    treshold = pred.min()

    peak_y = u0@Q@u0 + b@u0 + c
    gap = peak_y - treshold
    if not np.isfinite(gap) or gap <= 0:
        return(None)

    curvature, dir_u = np.linalg.eigh(-Q)
    if np.any(curvature <= 0):
        return(None)

    axes_u = np.sqrt(gap/curvature)
    reach = np.abs((U_acc - u0) @ dir_u).max(axis=0)
    axes_u = np.minimum(axes_u, reach)

    mapped_axes = L@dir_u@np.diag(axes_u)
    map_axes = mapped_axes @ mapped_axes.T
    axis_lengths_sq, dir_x = np.linalg.eigh(map_axes)

    #flooring the clipping in case of
    axis_lengths_sq = np.maximum(axis_lengths_sq, CORE_MIN_AXIS**2)
    A = dir_x @ np.diag(1/axis_lengths_sq)@dir_x.T

    dx = x_opt - center
    opt_dist_sq = dx@A@dx

    if opt_dist_sq > 1:
        A /= opt_dist_sq

    return(center, A)

def check_containement(x, ellipsoid):
    #ellipsoids is a (center, A) here ; x is a batch of points

    center, A = ellipsoid
    delta = np.asarray(x) - center

    inside = np.sum((delta@A)*delta, axis=-1) <= 1.0 + 1e-12
    return(inside)

#reusing previous assignments
def compute_pure_owners(owners, successors):
    pure_owner = owners.copy()
    highest, nearest = successors.T

    pending = np.flatnonzero((owners == UNOWNED) & (highest >= 0))
    pure_owner[pending] = UNKNOWN

    # A point with one successor inherits that successor's label.
    nearest = np.where(nearest < 0, highest, nearest)

    while pending.size:
        a = pure_owner[highest[pending]]
        b = pure_owner[nearest[pending]]

        both_known = (a != UNKNOWN) & (b != UNKNOWN)
        ready = both_known | (a == MIXED) | (b == MIXED)

        a_ready = a[ready]
        b_ready = b[ready]
        pure_owner[pending[ready]] = np.where(a_ready == b_ready, a_ready, MIXED)

        pending = pending[~ready]

    return pure_owner

def shrink_and_assign_cores(archive, successors, kd_tree=None):

    n = archive.arxiv_i
    x = archive.arxiv["x"][:n]
    #owners receive geometric assignements while pure_owner holds the labels before core assignment
    owners = archive.owners[:n].copy()
    pure_owner = compute_pure_owners(owners, successors)
    active_cores = []
    limit = 1 + 1e-12

    for eid, core in enumerate(archive.optima["quadratic"]):
        center, A = core
        values, directions = np.linalg.eigh(A)

        if kd_tree is not None:
            radius = np.sqrt(limit / values[0])
            rows = np.asarray(kd_tree.query_ball_point(center, radius, return_sorted=True), dtype=np.intp)
        else:
            half_width = np.sqrt((directions**2) @ (limit / values))
            axes = np.argsort(half_width)

            j = axes[0]
            rows = np.flatnonzero(np.abs(x[:, j] - center[j]) <= half_width[j])
            for j in axes[1:]:
                rows = rows[np.abs(x[rows, j] - center[j]) <= half_width[j]]

        inside_rows = rows[check_containement(x[rows], core)]
        labels = pure_owner[inside_rows]
        foreign_rows = inside_rows[(labels >= 0) & (labels != eid)]

        active = core
        if foreign_rows.size:
            active = shrink_core(core, archive.optima["x"][eid], x[foreign_rows])
        active_cores.append(active)

        if active is None:
            continue

        #if no pure foreign points inside, then inside_rows gives the containment results for assignement ; if core shrink we can therefore can check only the unowned subset instead of everything :D
        unowned_rows = inside_rows[owners[inside_rows] == UNOWNED]
        if foreign_rows.size:
            unowned_rows = unowned_rows[check_containement(x[unowned_rows], active)]
        owners[unowned_rows] = eid

    return active_cores, owners

def shrink_core(core, elite, foreign):

    #emergency shrinking in case a pure point from another elite is discovered in another quadratic core. This is EXTREMELY rare to trigger, but can save accidental edge cases where a quadratic core got a bit elongated

    center, A = core
    if len(foreign) == 0:
        return(core)

    eig, V = np.linalg.eigh(A)
    axes = 1 / np.sqrt(eig)
    elite_u = (elite-center)@V
    limit = 1 + 1e-12 #check containement threshold, just for numerical purposes

    for u in (foreign-center)@V:
        z2 = (u/axes)**2
        q = z2.sum()
        if q > limit:
            continue

        for j in np.argsort(z2)[::-1]:
            rest = q - z2[j]
            if u[j] == 0 or rest >= 1:
                continue

            trial = axes.copy()
            trial[j] = (1-1e-6)*abs(u[j])/np.sqrt(1-rest)

            if not 0 < trial[j] < axes[j]:
                continue

            elite_q = np.sum((elite_u/trial)**2)
            foreign_q = np.sum((u/trial)**2)

            if elite_q <= limit < foreign_q:
                axes = trial
                break
        else:
            return(None)

    result = (center, V@np.diag(1/axes**2)@V.T)
    if not check_containement(elite, result) or check_containement(foreign, result).any():
        return(None)

    return(result)