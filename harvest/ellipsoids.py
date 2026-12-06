import numpy as np

def fit_MVEE(x, y, n_nearest = None):

    x, i_near = np.unique(x, return_index = True, axis=0)
    y = y[i_near]

    i_max = np.argsort(y, descending=True)

    x,y = x[i_max], y[i_max]

    x_opt = x[0,:]
    x = x[1:]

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
    S_reg = S + reg*np.eye(n_dim)
    A = np.linalg.inv(S_reg) / n_dim

    #ensuring all points are indeed contained in the ellipsoid
    scores = np.sum((centered @ A) * centered, axis=1)
    A /= max(1, scores.max())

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

def quadratic_core(x, y, cov, accuracy):

    n, n_dim = x.shape

    q = (n_dim+1)*(n_dim+2)//2
    init_p = 2*q

    if (n < init_p + 3):
        return None

    i_opt = np.argmax(y)
    x_opt = x[i_opt]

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
    axis_lengths_sq = np.maximum(axis_lengths_sq, (1e-3)**2)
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

def owners_quadratic(archive, quadratic_cores):
    #attributes owners according to quadratic cores

    n = archive.arxiv_i
    x = archive.arxiv["x"][:n]
    owners = archive.owners[:n].copy()
    #this copy is mandatory, because it is also used for the quadratic core shrinking, which mutates owners if no copy().
    unassigned = np.flatnonzero(owners == -1)

    for elite_id, core in enumerate(quadratic_cores):
        if not len(unassigned):
            break
        if core is None:
            continue

        inside = check_containement(x[unassigned], core)
        owners[unassigned[inside]] = elite_id
        unassigned = unassigned[~inside]

    return(owners)

def shrink_core(core, elite, foreign):

    #emergency shrinking in case a pure point from another elite is discovered in another quadratic core. This is EXTREMELY rare to trigger, but can save accidental edge cases where a quadratic core got a bit elongated

    center, A = core
    hits = foreign[check_containement(foreign, core)]
    if len(hits) == 0:
        return(core)

    eig, V = np.linalg.eigh(A)
    axes = 1 / np.sqrt(eig)
    elite_u = (elite-center)@V
    limit = 1 + 1e-12 #check containement threshold, just for numerical purposes

    for u in (hits-center)@V:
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