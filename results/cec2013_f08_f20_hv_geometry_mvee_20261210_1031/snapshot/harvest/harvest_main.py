"""Hill-valley based Adaptive Real-Valued Evolutionary STrategy (HARVEST)
- serial implementation
- Maximization convention"""

import numpy as np
from .utils import math_utils as mu
from typing import Callable
from . import hvc as hv
from . import local_opt as cmaes
from . import ellipsoids as ells
from . import DHNG as dhng
from . import incubation_leftovers as in_le

class HarvestParameters:
    """Sets parameters default values as a dictionnary

    Parameters:
        -- 'n_pop_init_per_dim' is the initial population multiplicative factor.
            The initial population is therefore n_pop_init_per_dim * dim.
        -- 'n_pop_cap_per_dim' is the cap factor on the maximum population attainable.
            The maximum population is therefore bounded at n_pop_cap_per_dim * dim.
        -- 'oversampling factor' is the factor used to determine the target population at initial
            maximin sampling.
        """

    n_pop_init_per_dim: int = 32
    n_pop_cap_per_dim: int = 1024
    oversampling_factor: int = 8
    selection_cut: float = 0.25
    accuracy: float = 1e-5
    opt_mode: int = -1
    cma_options = {"verbose": -9,
                   "tolfun": 1e-5,
                   "CMA_elitist": True,
                   "CMA_diagonal": False,
                   "tolx": 1e-14,
                   "tolxstagnation": False,
                   "bounds": [0,1]} #todo ; make those settable
    mvee_neighbors: int | None = None


class HarvestOptima:
    """The main Harvest class, which represents a full HARVEST runs,
    maximizing 'func' within 'bounds'.
    """

    def __init__(self, n_dim:int, func, bounds, fe_budget: int, master_seed=None,
                 *, parameters: HarvestParameters | None = None):

        self.parameters = HarvestParameters() if parameters is None else parameters
        if not isinstance(self.parameters, HarvestParameters):
            raise TypeError('Parameters must be a HarvestParameters instance, got {} instead'.format(type(parameters)))

        if not isinstance(n_dim, int):
            raise TypeError('n_dim must be an integer, got {} instead'.format(type(parameters)))
        self.n_dim = int(n_dim)
        self.fe_budget = int(fe_budget)

        #### General Restarts Parameters ####
        self.n_pop = self.parameters.n_pop_init_per_dim*self.n_dim
        self.n_pop_cap = self.parameters.n_pop_cap_per_dim*self.n_dim
        self.accuracy = self.parameters.accuracy
        self.n_restarts = 0

        seed_sequence = np.random.SeedSequence(master_seed)
        self.master_seed = seed_sequence.entropy
        self.seed_rng = np.random.default_rng(seed_sequence)

        self.cma_options = self.parameters.cma_options.copy()
        default_cma_popsize = 2 * int(4 + np.floor(3*np.log(self.n_dim)))
        self.cma_options.setdefault("popsize", default_cma_popsize)

        self.mvee_neighbors = 2*(self.n_dim+1) if self.parameters.mvee_neighbors is None else self.parameters.mvee_neighbors

        if self.parameters.opt_mode >= -1 and self.parameters.opt_mode != 0:
            self.opt_mode = self.parameters.opt_mode
        else:
            raise ValueError(f"opt_mode cannot be {self.parameters.opt_mode} must be either -1 or > 0.")

        self.archive = Archive(n_dim, fe_budget)
        self.evaluate = Evaluator(self.n_dim, func, bounds, fe_budget, self.archive)
        self.tree = dhng.Tree(self.n_dim, self.fe_budget, seed=self._next_seed())

        #setting up CMAES_opt
        self.CMAopt = cmaes.CMAES_opt(
            self.n_dim,
            self.accuracy,
            self._next_seed(),
            self.cma_options)

        self.dhng = None
        self.active_cores = []

        self.leftovers = []

    def _uniform(self, n, seed=None, use_maximim=False):

        rng = np.random.default_rng(seed)

        if use_maximim: #for the first restart
            pool_size = n*self.parameters.oversampling_factor
            pool = rng.random((pool_size, self.n_dim))
            return(mu.greedy_maximin(pool, n, rng))

        x = np.empty((n, self.n_dim))
        filled = 0
        batches = 0

        while filled < n and batches < 50: #limit on iterations, we never know
            batches += 1
            candidates = rng.random((n, self.n_dim))

            inside_core = np.zeros(n, dtype=bool)
            for core in self.active_cores:
                if core is not None:
                    in_this_core = ells.check_containement(candidates, core)
                    inside_core[in_this_core] = True

            candidates = candidates[~inside_core]
            if len(candidates) == 0:
                continue

            rolls = rng.random(len(candidates))
            rejected = dhng.repulse(candidates, rolls, self.tree, self.dhng)
            accepted = candidates[~rejected]

            take = min(len(accepted),n-filled)
            x[filled:filled+take] = accepted[:take]
            filled += take

        if filled < n:
            x[filled:] = rng.random((n-filled, self.n_dim))

        return(x)

    def optimize(self):

        try:
            while self.evaluate.func_evals < self.fe_budget:
                self.restart()
        except BudgetExceeded:
            return

    def restart(self):

        #Init --> HVC --> Incubation --> Local optimization --> Quad cores --> DHNG --> Leftovers --> Loop

        #for doubling population purposes:
        elites_before = self.archive.optima["x"].copy()

        n_remembered = sum(len(group["members_y"]) for group in self.leftovers)
        n_fresh = self.n_pop - n_remembered

        #FRESH POINT SAMPLING#
        x = self._uniform(n_fresh, self._next_seed(), self.n_restarts==0)
        init_archive_i = self.archive.arxiv_i#use after clustering
        y = self.evaluate.eval(x)

        fresh_rows = np.arange(init_archive_i, self.archive.arxiv_i, dtype=np.intp)
        remembered_rows = [leftover["member_rows"] for leftover in self.leftovers]
        population_rows = np.concatenate(remembered_rows + [fresh_rows])

        if self.leftovers:
            x = np.vstack([group["members"] for group in self.leftovers] + [x])
            y = np.concatenate([group["members_y"] for group in self.leftovers] + [y])
        #and here we go, leftovers added

        #CLUSTERING#
        x, y, sorted_idx = self._sort_xy(x,y)
        x, y = self._cut_xy(x,y) #selection cut
        sorted_idx = sorted_idx[:len(y)]
        selected_rows = population_rows[sorted_idx]

        #hvc
        x_hv, y_hv = self.archive._stack_optima(x,y) #reintroducing optima for HVC
        n_opt = len(self.archive.optima["y"])

        surviving_leftovers = []
        start = 0

        for leftover in self.leftovers:
            stop = start + len(leftover["members_y"])

            rows = np.flatnonzero((sorted_idx >= start) & (sorted_idx < stop))

            if rows.size:
                surviving_leftovers.append((leftover, n_opt + rows))

            start = stop

        pre_clustering_archive_i = self.archive.arxiv_i
        self.clusters, self.clusters_y, self.eel, n_cluster, n_support = hv.hv_clustering(x_hv, y_hv, self.n_dim, self.archive, self.evaluate.eval, n_opt, surviving_leftovers=surviving_leftovers)#n_clusters and n_support are only for the absorbing set when finding owners here

        #mapping owners#
        #fresh draws firsts#
        member_labels = n_cluster[n_opt:]
        has_elite = (member_labels >= 0) & (member_labels < n_opt)
        self.archive.owners[selected_rows[has_elite]] = member_labels[has_elite]

        #and HVC sample points now
        sample_labels = np.asarray(n_support, dtype=np.intp)
        has_elite = (sample_labels >= 0) & (sample_labels < n_opt)
        self.archive.owners[pre_clustering_archive_i:self.archive.arxiv_i] = np.where(has_elite, sample_labels, dhng.UNOWNED)

        self.clusters["incubated"] = [np.empty((0, self.n_dim)) for _ in self.clusters["clusters"]]
        self.clusters_y["incubated"] = [np.empty(0) for _ in self.clusters["clusters"]]
        self.clusters["incubated_rows"] = [np.empty(0, dtype=np.intp) for _ in self.clusters["clusters"]]

        for leftover, rows in surviving_leftovers: #adding incubated leftovers back for affine rank support
            cid = n_cluster[rows[0]]

            self.clusters["incubated"][cid] = np.vstack((self.clusters["incubated"][cid], leftover["incubated"]))
            self.clusters_y["incubated"][cid] = np.concatenate((self.clusters_y["incubated"][cid], leftover["incubated_y"]))
            old_rows = leftover["incubated_rows"]
            self.clusters["incubated_rows"][cid] = np.concatenate((self.clusters["incubated_rows"][cid], old_rows))
            if cid < n_opt:
                self.archive.owners[old_rows] = cid

        #checking for affine ranking first#
        self.affine_ranks = hv.affine_rank_check(self.clusters)

        ## INCUBATION ##
        in_le.incubation(self.clusters, self.clusters_y, self.affine_ranks, n_opt,self.eel, self._next_seed(), self.evaluate.eval, self.archive, self.active_cores)

        #checking again affine ranks after incubation#
        self.affine_ranks = hv.affine_rank_check(self.clusters)

        ### LOCAL OPTIMISATION ###
        self.CMAopt.eel = self.eel

        #todo LOCKSTEP engine + para of course
        for cluster, cluster_y, incubated, incubated_y, hv_support, rank in zip(
            self.clusters["clusters"],
            self.clusters_y["clusters_y"],
            self.clusters["incubated"],
            self.clusters_y["incubated"],
            self.clusters["supports"],
            self.affine_ranks
        ):

            if rank == self.n_dim:#only opt on affine rank clusters, rest are leftovers

                full_cluster, full_cluster_y = cluster, cluster_y

                if len(incubated_y) > 0:

                    full_cluster = np.vstack([cluster, incubated])
                    full_cluster_y = np.concatenate([cluster_y, incubated_y])

                x_arr, y_arr, x_sample_arr, y_sample_arr, is_local = self.CMAopt.optimize(
                    full_cluster, full_cluster_y, self.archive.optima, self.evaluate.eval,
                    self.opt_mode, seed=self._next_seed(), hv_support=hv_support,
                )
                #actual local opt

                if is_local:
                    continue

                y_opt = -float(self.CMAopt.es.best.f)
                x_opt = self.CMAopt.es.best.x

                if len(self.archive.optima["y"]) == 0:
                    keep_candidate = True #no other optima in archive
                elif self.opt_mode > 0:
                    keep_candidate = len(self.archive.optima["y"]) < self.opt_mode or y_opt > self.archive.optima["y"].min()
                else:
                    keep_candidate = y_opt >= self.archive.optima["y"].max() - self.accuracy #checking it's not local by default IF the opt_mode is -1; aka, no optima archive limit + all globals.

                if not keep_candidate:
                    continue

                if any(ells.check_containement(x_opt, core) for core in self.archive.optima["core_MVEE"]):
                    continue

                #add it to the archive of optima if it passes
                self.archive._add_optima(x_opt, y_opt)

                #then, we compute it's core_MVEE
                mvee = ells.fit_MVEE(x_arr, x_opt, n_nearest=self.mvee_neighbors)
                self.archive.optima["core_MVEE"].append(mvee)

                #and its quadratic core
                quad_fit = ells.quadratic_core(x_arr, y_arr, x_opt, self.CMAopt.es.C, self.accuracy)
                outer_core = mvee
                if quad_fit is not None:
                    _, logdet_mvee = np.linalg.slogdet(mvee[1])
                    _, logdet_quad = np.linalg.slogdet(quad_fit[1])
                    if logdet_quad < logdet_mvee:
                        outer_core = quad_fit
                self.archive.optima["quadratic"].append(outer_core)

                self._check_elites()#check if elites need pruning, so if there is a local optima remnant; this can be often the case for the first local optimizations

        #exit the local_opt loop - DHNG now needs to be built
        archive_x = self.archive.arxiv["x"][:self.archive.arxiv_i]
        self.tree.update_tree(archive_x)
        self.dhng = dhng.build_dhng(self.archive, self.tree)
        kd_tree = self.tree.tree if self.n_dim <= 6 else None #very important optimisation line!!!
        self.active_cores, owners = ells.shrink_and_assign_cores(self.archive, self.dhng["successors"], kd_tree)

        self.dhng["mass"] = dhng.propagate_ownership(
            self.dhng["order"], self.dhng["successors"], owners
        )

        self.n_restarts += 1

        #doubling of population if elites have not changed whatsoever
        if np.array_equal(elites_before, self.archive.optima["x"]):
            self.n_pop = min(2 * self.n_pop, self.n_pop_cap)

        self.leftovers = [
            {
                "members": self.clusters["clusters"][cid],
                "members_y": self.clusters_y["clusters_y"][cid],
                "member_rows": selected_rows[member_labels == cid],
                "incubated": self.clusters["incubated"][cid],
                "incubated_y": self.clusters_y["incubated"][cid],
                "incubated_rows": self.clusters["incubated_rows"][cid]
            }
            for cid in range(n_opt, len(self.affine_ranks))
            if self.affine_ranks[cid] < self.n_dim
        ]

    def _next_seed(self):

        return(int(self.seed_rng.integers(1, 2**32)))

    def _cut_xy(self, x, y):

        l = len(y)
        sc = self.parameters.selection_cut

        return(x[:int(l*sc)], y[:int(l*sc)])

    def _sort_xy(self, x, y):

        idx = np.argsort(y, kind="stable")[::-1] #highest first
        return(x[idx,:], y[idx], idx)

    def _check_elites(self):

        y = self.archive.optima["y"]

        if self.opt_mode == -1:
            keep = y >= y.max() - self.accuracy
        else:
            best = np.argsort(-y, kind="stable")[:self.opt_mode]
            keep = np.zeros(len(y), dtype=bool)
            keep[best] = True

        if not keep.all(): #need for pruning

            optima = self.archive.optima
            kept_ids = np.flatnonzero(keep) #old ids

            #map pruned elite to -1
            old_to_new = np.full(len(keep), dhng.UNOWNED)
            old_to_new[kept_ids] = np.arange(len(kept_ids))

            owners = self.archive.owners[:self.archive.arxiv_i]
            assigned = owners >= 0

            owners[assigned] = old_to_new[owners[assigned]]

            optima["x"] = optima["x"][kept_ids]
            optima["y"] = optima["y"][kept_ids]
            optima["core_MVEE"] = [optima["core_MVEE"][i] for i in kept_ids]
            optima["quadratic"] = [optima["quadratic"][i] for i in kept_ids]

class BudgetExceeded(Exception):
    pass

class Evaluator():
    '''The class which evaluates points, corrects out of bounds ones and convert [0,1]^d point into bounds ones'''

    def __init__(self, n_dim: int, func: Callable, bounds: np.ndarray, fe_budget: int, archive):

        self.n_dim = int(n_dim)
        self.func = func
        self.bounds = bounds
        self.fe_budget = int(fe_budget)
        self.func_evals = 0
        self.archive = archive

        self.bounds = np.asarray(bounds)
        if self.bounds.shape == (self.n_dim, 2):
            self.lb, self.ub = self.bounds[:,0], self.bounds[:,1]
        else:
            self.lb, self.ub = np.full(self.n_dim, self.bounds[0]), np.full(self.n_dim, self.bounds[1])

    def to_real_coords(self, x):
        return(self.lb + np.asarray(x, float) * (self.ub - self.lb))

    def eval(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        n = len(x)

        if self.func_evals + n > self.fe_budget:
            raise BudgetExceeded

        y = np.array([float(np.asarray(self.func(xs)).ravel()[0]) for xs in self.to_real_coords(x)]) #.ravel()[0] for [xx.xx] cases

        self.archive._add_to_arxiv(x,y)
        self.func_evals += n

        #careful, even for a singular value, this returns an array [[value]]
        #This is intended behavior
        return(y)

class Archive():

    '''The class that has the evaluations archive and the optima archive'''

    def __init__(self, n_dim: int, fe_budget:int):

        self.n_dim = n_dim
        self.arxiv = {"x":np.empty((fe_budget, n_dim), dtype=np.float64),
                       "y":np.empty(fe_budget, dtype=np.float64)}
        self.optima = {"x":np.empty((0,n_dim)),
                        "y":np.empty(0),
                        "core_MVEE":[],
                        "quadratic":[]}
        self.arxiv_i = 0
        self.owners = np.full(fe_budget, dhng.UNOWNED)

    def _add_to_arxiv(self,x,y):

        self.arxiv["x"][self.arxiv_i:self.arxiv_i+len(y),:] = x
        self.arxiv["y"][self.arxiv_i:self.arxiv_i+len(y)] = y
        self.arxiv_i += len(y)

    def _add_optima(self, x_opt, y_opt):

        ### for DHNG ###
        candidates = np.flatnonzero(self.arxiv["y"][:self.arxiv_i] == y_opt)
        same_x = np.all(self.arxiv["x"][candidates] == x_opt, axis=1)
        archive_row = candidates[same_x][0]

        self.optima["x"] = np.vstack([self.optima["x"],x_opt])
        self.optima["y"] = np.append(self.optima["y"], y_opt)
        self.owners[archive_row] = len(self.optima["y"])-1

    def _stack_optima(self,x,y):

        if len(self.optima['y']) > 0:
            x_stacked = np.vstack([self.optima["x"],x])
            y_concat = np.concatenate((self.optima["y"],y))
        else:
            return(x,y)
        return(x_stacked, y_concat)
