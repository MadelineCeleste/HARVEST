import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from . import ellipsoids as ells

class Tree:

    def __init__(self, n_dim, fe_budget, seed=None):

        self.n_dim = n_dim
        self.fe_budget = fe_budget

        shape = (fe_budget, n_dim+1)
        self.n_near = n_dim + 1  #todo: should be tunable

        self._neighbor_ids = np.empty(shape, dtype=np.int32)
        self._neighbors_distances = np.empty(shape, dtype=np.float64)
        self._x = np.empty((0,self.n_dim), dtype=np.float64)

        self.n_indexed = 0
        self.n_builds = 0

        if self.n_dim > 6: #use hnsw instead of a cKDTree
            import hnswlib

            self.tree = hnswlib.Index(space="l2", dim=self.n_dim)
            self.tree.init_index(max_elements=1024,
                                 M=16,
                                 ef_construction=160,
                                 random_seed= 0 if seed is None else int(seed) & 0x7fffffff)
            self.tree.set_ef(160) #todo: maybe settable ?
            self.tree.set_num_threads(1)#todo: para ?

    def query(self, x, k=None):
        ### query k neighbors from each row of x ###
        ### returns (distances, archive IDS) in (n_queries, d) form

        x = np.atleast_2d(np.array(x, dtype=np.float64))
        k = min(self.n_near if k is None else int(k), len(self._x))

        if self.n_dim <= 6:
            dd, ii = self.tree.query(x, k=k, workers=1) #todo: para?
            return(dd.reshape(len(x),k), ii.reshape(len(x), k))

        ids = np.empty((len(x),k), dtype=np.int64)
        distances = np.empty((len(x), k), dtype=np.float64)

        order = cKDTree(x, leafsize=16).indices if len(x) > 1 else np.arange(len(x))

        for start in range(0, len(x), 2048): #2048 ?
            rows = order[start:start+2048]
            batch = x[rows]
            try:
                candidates, _ = self.tree.knn_query(batch.astype(np.float32), k=k, num_threads=1)#todo: para ?

            except RuntimeError as err:
                if "Cannot return the results in a contiguous 2D array" not in str(err):
                    raise
                #means HNSW could not supply k points, so we retry
                dd, ii = cKDTree(self._x).query(x, k=k, workers=1) #todo: para ?
                return(dd.reshape(len(x), k), ii.reshape(len(x), k))

            #recomputing distances at archive precision --> is this actually necessary ? Why are we jumpy precision like that ?
            delta = self._x[candidates]
            delta -= batch[:,None,:] #I dislike this very much
            dd = np.sqrt(np.einsum("nkd,nkd->nk", delta, delta))
            rank = np.argsort(dd, axis = 1, kind="stable")
            ids[rows] = np.take_along_axis(candidates, rank, axis=1)
            distances[rows] = np.take_along_axis(dd, rank, axis=1)

        return(distances, ids)

    def update_tree(self,x):
        ## wrapper for both types of updates ##
        if self.n_dim <= 6:
            return(self.update_ckdtree(x))
        return(self.update_hnsw(x))


    def prep_update(self, x):

        ## Same things for both ckdtree and hnsw ; prepares the arrays + safety checks ##
        if x.ndim != 2 or x.shape[1] != self.n_dim:
            raise ValueError("Expected archive coordinates with shape (n,n_dim)")

        n = len(x)
        if not self.n_indexed <= n <= self.fe_budget:
            raise ValueError("The archive must grow within pre-allocated capacity") #I think that might be never active ?
        return(x, self._neighbor_ids[:n], self._neighbors_distances[:n])

    def update_ckdtree(self,x):

        x, ids, distances = self.prep_update(x)
        n, k = ids.shape
        self._x = x #this is useless in <= 6, but cleaner for query() to work directly for both ckdtree and hnsw

        n_old = self.n_indexed
        if n > n_old:
            self.tree = cKDTree(x)
            ids[n_old:] , distances[n_old:] = self._archive_neighbors(n_old, k)
            if n_old > 0 : #weird condition no ?

                order = np.lexsort((ids[:n_old], distances[:n_old]), axis=1)
                ids[:n_old] = np.take_along_axis(ids[:n_old], order, axis=1)

                rows, merged_ids, merged_distances = self._merge_new_kd(x, ids[:n_old], distances[:n_old])

                ids[rows] = merged_ids
                distances[rows] = merged_distances

        self.n_indexed = n
        self.n_builds += 1

        self.ids = ids
        self.distances = distances

    def _merge_new_kd(self, x, old_ids, old_distances):

        ### check each old rows saved radius against its nearest newcomer ; this is done to shortcut query later on

        n_old, k = old_ids.shape
        new_tree = cKDTree(x[n_old:])
        radii = old_distances[:,-1]
        bound = radii.max()
        bound += 64*np.finfo(float).eps*max(1,bound) #for ties at bound

        nearest_dist, nearest_id = new_tree.query(x[:n_old], k=1, distance_upper_bound=bound)
        affected = np.flatnonzero(nearest_dist <= radii)
        if not affected.size:
            return(affected, old_ids[affected], old_distances[affected])

        n_candidates = min(k, len(x)-n_old)
        if n_candidates == 1:
            new_distances = nearest_dist[affected, None]
            new_ids = nearest_id[affected, None]
        else:
            new_distances, new_ids = new_tree.query(x[affected], k=n_candidates)

        candidates = np.hstack((old_ids[affected], new_ids + n_old))
        lengths = np.hstack((old_distances[affected], new_distances))
        keep = np.lexsort((candidates, lengths), axis=1)[:,:k]
        merged_ids = np.take_along_axis(candidates, keep, axis=1)
        merged_distances = np.take_along_axis(lengths, keep, axis=1)

        return(affected, merged_ids, merged_distances)

    def update_hnsw(self, x):

        x, ids, distances = self.prep_update(x)
        n, k = ids.shape
        n_old = self.n_indexed

        capa = self.tree.get_max_elements()
        if n > capa:
            self.tree.resize_index(max(n,2*capa))
        indexed = self.tree.get_current_count()

        if n > indexed:
            self.tree.add_items(x[indexed:n].astype(np.float32),
                                np.arange(indexed,n),
                                num_threads=1)#todo: para?
        self._x = x #this time, used to keep original coordinates for float64 computations.

        if self.n_builds%32 == 0:#just in case, since hnsw isn't exact and can eventually have bad recall. This prevents it in cases where it is often rebuilt.
            ids[:], distances[:] = self._archive_neighbors(0, k)
        elif n > n_old:
            ids[n_old:], distances[n_old:] = self._archive_neighbors(n_old, k)
            ids[:n_old], distances[:n_old] = self._update_old_rows(x, ids[:n_old], distances[:n_old])

        self.n_indexed = n
        self.n_builds += 1

        self.ids = ids
        self.distances = distances

    def _archive_neighbors(self, start, k):
        ### finds first k non-self neighbors for each archive row from start onwards ###

        points = self._x[start:]
        distances, ids = self.query(points, k+1)
        row_ids = np.arange(start, len(self._x))
        keep = (ids != row_ids[:, None])
        missing_self = keep.all(axis=1)
        keep[missing_self, -1] = False #drop the farthest extra result

        return(ids[keep].reshape(len(points),k), distances[keep].reshape(len(points), k))

    def _update_old_rows(self, x, old_ids, old_distances):

        n_old, k = old_ids.shape
        d = self.n_dim

        order = np.lexsort((old_ids, old_distances), axis=1)
        ids = np.take_along_axis(old_ids, order, axis=1)
        distances = old_distances.copy()

        norms = np.einsum("ij,ij->i", x, x)
        x32 = x.astype(np.float32) #necessary or not ? to check.
        screen_eps = 8*(d+2)*np.finfo(np.float32).eps
        screen_floor = 8*d*np.finfo(np.float32).tiny

        for old_start in range(0, n_old, 256):
            old = slice(old_start, min(old_start + 256, n_old))
            for new_start in range(n_old, len(x), 1024):
                new = slice(new_start, new_start +1024)

                gram = x32[old] @ x32[new].T
                scale = norms[old, None] + norms[None, new]
                approx_sq = scale - 2.0 * gram.astype(np.float64)
                radius_sq = distances[old, -1, None]**2
                possible = approx_sq <= radius_sq + screen_eps*scale + screen_floor

                for offset in np.flatnonzero(possible.any(axis=1)):
                    row = old_start + offset
                    incoming = new_start + np.flatnonzero(possible[offset])

                    measured = cdist(x[row:row+1], x[incoming], metric="euclidean")[0]
                    candidates = np.concatenate((ids[row], incoming))
                    lengths = np.concatenate((distances[row], measured))
                    keep = np.lexsort((candidates, lengths))[:k]
                    ids[row] = candidates[keep]
                    distances[row] = lengths[keep]

        return(ids, distances)

### DHNG ###

def build_dhng(archive, tree):

    n = archive.arxiv_i
    y = archive.arxiv["y"][:n]

    #ties are broken by archive order --> kind=stable
    order = np.argsort(-y, kind="stable")

    neighbors, distances, order = tree.ids, tree.distances, order

    ## find successors (highest and nearest) improving ##

    n = len(order)
    rows = np.arange(n)
    rank = np.empty(n)
    rank[order] = rows
    neighbor_rank = rank[neighbors]
    eligible = neighbor_rank < rank[:,None]

    highest = neighbors[rows, neighbor_rank.argmin(axis=1)]
    highest[rank[highest] > rank] = -1

    #equal distances --> ties broken by archive (again)
    nearest_distance = np.min(distances, axis=-1, where=eligible, initial=np.inf)
    closest = eligible & (distances == nearest_distance[:,None])
    nearest = np.min(neighbors, axis=1, where=closest, initial=n)
    nearest[(nearest == n ) | (nearest == highest)] = -1

    successors = np.column_stack((highest, nearest))

    # membership propagation in owners #

    owners = archive.owners[:n]

    mass, pure_owner = propagate_ownership(order, successors, owners)

    # formatting #

    dhng = {"order": order,
            "successors": successors,
            "neighbor_radius": tree.distances[:,-1].copy(),
            "mass": mass,
            "pure_owner": pure_owner}

    return(dhng)

def propagate_ownership(order, successors, owners):

    #used for classic DNHG and for quadratic core shrinking

    anchored = owners >= 0
    mass = anchored.astype(np.float64)
    pure_owner = owners.copy()

    for i in order:
        if anchored[i]:
            continue

        highest, nearest = successors[i]
        if highest == -1:
            continue

        mass[i] = mass[highest]
        pure_owner[i] = pure_owner[highest]

        if nearest != -1:
            mass[i] = 0.5 * (mass[highest] + mass[nearest])
            if pure_owner[highest] != pure_owner[nearest]:
                pure_owner[i] = -2 #mixed

    return(mass, pure_owner)

def repulse(x, rolls, tree, graph):

    x = np.atleast_2d(x)

    if graph is None or len(graph["mass"]) == 0:
        return(np.zeros(len(x), dtype=bool))

    distances, neighbors = tree.query(x)
    inside = distances <= graph["neighbor_radius"][neighbors]

    proba = np.mean(graph["mass"][neighbors]*inside, axis=1)

    cond = np.asarray(rolls) > 1.0 - proba

    return(cond)