import numpy as np

def hv_clustering(x:np.ndarray, y:np.ndarray, n_dim:int, eval):

    """Basic implementation of hv-clustering based on the HillVallEA method
    x,y array are already sorted and optima are already added
    
    This particular implementation is NOT paralelisation friendly, but saves the most function evaluations"""

    n = len(y)
    trials = np.full((n,n_dim+1), fill_value=-1)#negative value indicates no trials, otherwise, trial against x at index value

    cluster = np.full(n,fill_value=-1)
    cluster[0] = 0

    EEL = (1/n)**(1/n_dim)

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
            n_samples = 1 + int(np.floor(np.linalg.norm(delta)/EEL))

            if n_samples == 1:
                cluster[i] = cluster[j]
                break

            step = delta/(n_samples+1)
            for l in range(1,n_samples+1):
                if eval(a+l*step) < y_a:
                    break #found a valley
            else:
                cluster[i] = cluster[j] #same cluster since every sample passed
                break
        else:
            cluster[i] = next_cid #all neighbors failed
            next_cid += 1

    return(cluster)