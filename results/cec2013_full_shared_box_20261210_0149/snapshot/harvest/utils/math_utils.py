import numpy as np

def greedy_maximin(x, n, rng):
    """Greedy maximin thinning
    random first pick from the shared rng,
    then repeatedly the candidate maximising the min squared distance to the picked set
    (np.argmax first-occurrence ties)."""
    M = x.shape[0]
    select = np.empty(n, int)
    select[0] = int(rng.integers(M))
    dist = np.sum((x - x[select[0]])**2, axis=1)
    for i in range(1, n):
        select[i] = int(np.argmax(dist))
        dist = np.minimum(dist, np.sum((x - x[select[i]])**2, axis=1))
    return x[select]