import numpy as np

def hv_clustering(x:np.ndarray, y:np.ndarray, n_dim:int, eval, archive):

    """Basic implementation of hv-clustering based on the HillVallEA method
    x,y array are already sorted and optima are already added
    
    This particular implementation is NOT paralelisation friendly, but saves the most function evaluations"""

    n = len(y)
    trials = np.full((n,n_dim+1), fill_value=-1)#negative value indicates no trials, otherwise, trial against x at index value

    #TODO: add optima at the top bud

    n_cluster = np.full(n,fill_value=-1)
    n_cluster[0] = 0

    EEL = (1/n)**(1/n_dim)

    clusters = [[x[0]]]
    clusters_y = [[y[0]]]
    supports = [[]]
    supports_y = [[]]

    sample_x, sample_y = [], []

    for i in range(1,n):

        dists = np.sum((x[:i]-x[i])**2,axis=1)

        k = min(i,n_dim+1)
        index_nearest = np.argpartition(dists, k-1)[:k]#neat trick to avoid full sorting dists
        trials[i,:k] = index_nearest[np.argsort(dists[index_nearest])]

    next_cid = 1 #next_cluster_id

    for i in range(1,n):

        a = x[i]
        y_a = y[i]
        k = min(i,n_dim+1)

        for j in trials[i,:k]:
            delta = x[j] - a
            distance = np.linalg.norm(delta)
            n_samples = 1 + int(np.floor(distance/EEL))

            if (distance <= EEL) and (i > 0.5*n): #only for the 50% worst points
                n_cluster[i] = n_cluster[j]
                clusters[n_cluster[j]].append(x[i]) #no support point to add, we skipped midpoint
                clusters_y[n_cluster[j]].append(y[i])
                break

            step = delta/(n_samples+1)
            samples = np.array([a + step*l for l in range(1,n_samples+1)])
            for sample in samples:
                y_s = eval(sample)
                sample_x.append(sample) #for archive purposes
                sample_y.append(y_s[0]) #for archive purposes
                if y_s[0] < y_a:
                    break #found a valley ; no support kept
            else:
                n_cluster[i] = n_cluster[j] #same cluster since every sample passed
                clusters[n_cluster[j]].append(x[i])
                clusters_y[n_cluster[j]].append(y[i])

                supports[n_cluster[j]].extend(sample for sample in samples)
                supports_y[n_cluster[j]].extend(sample_y[-n_samples:])
                #all support point kept ; only case (aka, the full pass case)
                break
        else:
            n_cluster[i] = next_cid #all neighbors failed
            clusters.append([x[i]]) #no support points to keep here again
            clusters_y.append([y[i]])
            supports.append([])
            supports_y.append([])
            next_cid += 1

    archive._add_to_arxiv(np.asarray(sample_x),np.asarray(sample_y))

    clusters = [np.asarray(cluster) for cluster in clusters]
    supports = [np.asarray(support, dtype=x.dtype).reshape(-1, n_dim) for support in supports] #in case no support points exist, the reshape keeps everything consistent

    clusters_y = [np.asarray(cluster) for cluster in clusters_y]
    supports_y = [np.asarray(support) for support in supports_y]

    clusters = {"clusters":clusters, "supports":supports}
    clusters_y = {"clusters_y":clusters_y, "supports_y":supports_y}

    return(clusters, clusters_y, EEL)

def affine_rank_check(clusters):

    #here, only cluster is passed. HV-samples are useless in giving new directions, since they lie on the segment linking two points of the cluster already.

    affine_ranks = []

    for cluster in clusters["clusters"]:

        if len(cluster) < 0:
            affine_ranks.append(0)

        centered = cluster - cluster[0] #centering from one row to reduce cancellation in the mean
        centered -= centered.mean(axis=0) #centered = x_cluster - x_cluster.mean(axis=0) ; done in this order for numerical reasons
        singular = np.linalg.svd(centered, compute_uv=False) #singular value decomposition, aka, spread if centered points along one of the cluster's principal directions; so if there is enough direction (n_dim) where the spread is large enough, congratulation, full affine rank.
        scale = max(float(singular[0]), float(np.linalg.norm(cluster)))#that's just the scale for numerical precision, so that we don't count every little thing as it's own direction
        tolerance = np.finfo(float).eps*max(cluster.shape)*scale #cutoff on the scale of whatever singular value is non-zero
        affine_ranks.append(int(np.count_nonzero(singular > tolerance))) #how many singular values are above tolerance, giving the actual rank

    return(np.asarray(affine_ranks))

