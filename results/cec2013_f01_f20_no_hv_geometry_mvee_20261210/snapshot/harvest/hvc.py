import numpy as np
from scipy.spatial import cKDTree

def hv_clustering(x:np.ndarray, y:np.ndarray, n_dim:int, archive, eval, n_opt, surviving_leftovers=()):

    """Basic implementation of hv-clustering based on the HillVallEA method
    x,y array are already sorted and optima are already added

    This particular implementation is NOT paralelisation friendly, but saves the most function evaluations"""

    ### for oracle ###
    n_archive = archive.arxiv_i
    archive_x = archive.arxiv["x"][:n_archive]
    archive_y = archive.arxiv["y"][:n_archive]
    neighborhoods = {}

    if (len(archive_y) > 4*(n_dim+1)) and (n_dim <= 5): #minimal check for neighbors for oracle ; useless for default parameters of HARVEST though
        tree = cKDTree(archive_x)
    else:
        tree = None

    ## regular HVC ##
    n = len(y)
    trials = np.full((n,n_dim+1), fill_value=-1)#negative value indicates no trials, otherwise, trial against x at index value

    n_fill = max(1, n_opt)
    n_cluster = np.full(n,fill_value=-1)
    n_cluster[:n_fill] = np.arange(n_fill)
    next_cid = n_fill

    EEL = (1/n)**(1/n_dim)

    clusters   = [[x[i]] for i in range(n_fill)]
    clusters_y = [[y[i]] for i in range(n_fill)]
    supports   = [[] for _ in range(n_fill)]
    supports_y = [[] for _ in range(n_fill)]
    n_support = []

    linked_to = np.full(n, -1, dtype=np.intp)
    for _, rows in surviving_leftovers:
        linked_to[rows[1:]] = rows[0]

    for i in range(n_fill,n):

        if linked_to[i] >= 0:
            continue

        eligible = np.flatnonzero(y[:i] >= y[i])
        k = min(len(eligible), n_dim + 1)
        if k == 0:
            continue

        dists = np.sum((x[eligible] - x[i])**2, axis=1)
        nearest = np.argpartition(dists, k - 1)[:k]
        nearest = nearest[np.argsort(dists[nearest])]
        trials[i, :k] = eligible[nearest]

    for i in range(n_fill,n):

        if linked_to[i] >= 0:
            cid = n_cluster[linked_to[i]]
            n_cluster[i] = cid
            clusters[cid].append(x[i])
            clusters_y[cid].append(y[i])
            continue

        a = x[i]
        y_a = y[i]

        neighbors = trials[i]

        for j in neighbors[neighbors>=0]:
            delta = x[j] - a
            distance = np.linalg.norm(delta)
            n_samples = 1 + int(np.floor(distance/EEL))

            if (distance <= EEL) and (i > 0.5*n): #only for the 50% worst points
                n_cluster[i] = n_cluster[j]
                clusters[n_cluster[j]].append(x[i]) #no support point to add, we skipped midpoint
                clusters_y[n_cluster[j]].append(y[i])
                break

            step = delta / (n_samples + 1)
            start = archive.arxiv_i
            passed = True

            for l in range(1, n_samples + 1):
                sample = a + l * step
                y_s = oracle(sample, y_a, tree, archive_x, archive_y, neighborhoods)
                if y_s is None:
                    y_s = eval(sample)[0]
                if y_s < y_a:
                    passed = False
                    break

            stop = archive.arxiv_i
            cid = n_cluster[j]
            n_support.extend([cid if passed else -1] * (stop - start))

            if passed:
                n_cluster[i] = cid
                clusters[cid].append(a)
                clusters_y[cid].append(y_a)
                supports[cid].extend(archive.arxiv["x"][start:stop])
                supports_y[cid].extend(archive.arxiv["y"][start:stop])
                break
        else:
            n_cluster[i] = next_cid #all neighbors failed
            clusters.append([x[i]]) #no support points to keep here again
            clusters_y.append([y[i]])
            supports.append([])
            supports_y.append([])
            next_cid += 1

    clusters = [np.asarray(cluster) for cluster in clusters]
    supports = [np.asarray(support, dtype=x.dtype).reshape(-1, n_dim) for support in supports] #in case no support points exist, the reshape keeps everything consistent

    clusters_y = [np.asarray(cluster) for cluster in clusters_y]
    supports_y = [np.asarray(support) for support in supports_y]

    clusters = {"clusters":clusters, "supports":supports}
    clusters_y = {"clusters_y":clusters_y, "supports_y":supports_y}

    return(clusters, clusters_y, EEL, n_cluster, np.asarray(n_support))

def oracle(sample, floor, tree, archive_x, archive_y, neighborhoods):

    if tree is None:
        return None

    distance, witness = tree.query(sample, k=1)

    if witness not in neighborhoods:
        k = 2 * (tree.m + 1)
        distances, neighbors = tree.query(archive_x[witness], k=k + 1)
        keep = np.flatnonzero(neighbors != witness)[:k]

        spread = np.ptp(archive_y[neighbors[keep]])
        radius = max(distances[keep[-1]], 1e-12)
        neighborhoods[witness] = (spread, radius)

    spread, radius = neighborhoods[witness]
    margin = 2*spread*distance/radius
    witness_y = archive_y[witness]

    if abs(witness_y - floor)>margin:
        return(witness_y)

    return(None)

def affine_rank_check(clusters):

    #here, only cluster is passed. HV-samples are useless in giving new directions, since they lie on the segment linking two points of the cluster already.

    affine_ranks = []
    incubated = clusters.get("incubated")

    for cid, cluster in enumerate(clusters["clusters"]):

        full_cluster = cluster
        if incubated is not None:
            full_cluster = np.vstack([cluster, incubated[cid]])

        centered = full_cluster - full_cluster[0] #centering from one row to reduce cancellation in the mean
        centered -= centered.mean(axis=0) #centered = x_cluster - x_cluster.mean(axis=0) ; done in this order for numerical reasons
        singular = np.linalg.svd(centered, compute_uv=False) #singular value decomposition, aka, spread if centered points along one of the cluster's principal directions; so if there is enough direction (n_dim) where the spread is large enough, congratulation, full affine rank.
        scale = max(float(singular[0]), float(np.linalg.norm(full_cluster)))#that's just the scale for numerical precision, so that we don't count every little thing as it's own direction
        tolerance = np.finfo(float).eps*max(full_cluster.shape)*scale #cutoff on the scale of whatever singular value is non-zero
        affine_ranks.append(int(np.count_nonzero(singular > tolerance))) #how many singular values are above tolerance, giving the actual rank

    return(np.asarray(affine_ranks))
