"""Hill-valley based Adaptive Real-Valued Evolutionary STrategy (HARVEST)
- serial implementation
- Maximization convention"""

import numpy as np
from .utils import math_utils as mu
from typing import Callable
from . import hvc as hv
from . import local_opt as cmaes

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

    n_pop_init_per_dim: int = 500
    n_pop_cap_per_dim: int = 1024
    oversampling_factor: int = 8
    selection_cut: float = 0.25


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

        #### General Restarts Parameters ####
        self.n_pop = self.parameters.n_pop_init_per_dim*self.n_dim
        self.n_pop_cap = self.parameters.n_pop_cap_per_dim*self.n_dim
        self.n_restarts = 0
        self.master_seed = master_seed

        self.evaluate = Evaluator(self.n_dim, func, bounds, fe_budget)
        self.archive = Archive(n_dim, fe_budget)

    def _uniform(self, n:int, seed=None, use_maximin=False):

        """Base uniform sampling, with a greedy maximin option"""

        rng = np.random.default_rng(seed)
        target_n = n*self.parameters.oversampling_factor if use_maximin else n
        candidates = rng.random((target_n, self.n_dim))

        return(mu.greedy_maximin(candidates, n, rng) if use_maximin else candidates[:n])

    def optimize(self):

        #Init --> HVC --> Incub --> Local opt --> Quadratic cores --> DHNG --> Leftovers --> until budget limit

            maximin = False
            if self.n_restarts == 0:
                maximin = True

            x = self._uniform(self.n_pop, self.master_seed, maximin)
            y = self.evaluate.eval(x)

            self.archive._add_to_arxiv(x,y) #add newly sampled points to archive

            x_hv, y_hv = self.archive._stack_optima(x,y) #adding optima for HVC
            x_hv,y_hv = self._sort_xy(x_hv,y_hv)#ordering for HVC

            self.clusters, self.clusters_y, eel = hv.hv_clustering(x_hv, y_hv, self.n_dim, self.evaluate.eval, self.archive) #hill_valley clustering

            self.affine_ranks = hv.affine_rank_check(self.clusters)

            self.cma_pop = 2*int(4+np.floor(3*np.log(self.n_dim))) #TODO: this is a variable, not something that should be fixed, in fact, that's for the whole cma_options, except bounds, bounds should stay [0,1], no reason to change that one.
            self.cma_options = {"popsize": self.cma_pop, "verbose": -9, "tolfun": 1e-5, "CMA_elitist": True, "CMA_diagonal": False, "tolx": 1e-14, "tolxstagnation": False, "bounds": [0,1]}

            self.CMAopt = cmaes.CMAES_opt(self.evaluate.eval, self.n_dim, self.master_seed, self.cma_options)

            for cluster, cluster_y, support, support_y, rank in zip(
                self.clusters["clusters"],
                self.clusters_y["clusters_y"],
                self.clusters["supports"],
                self.clusters_y["supports_y"],
                self.affine_ranks):

                if rank == self.n_dim:

                    if len(support_y) > 0:

                        full_cluster = np.vstack([cluster, support])
                        full_cluster_y = np.concatenate([cluster_y, support_y])

                    self.CMAopt.set_CMAEvolSetup(full_cluster, full_cluster_y)

                x_arr, y_arr, x_sample_arr, y_sample_arr, is_local = self.CMAopt.optimize(self.archive.optima,self.evaluate.eval)

                self.archive._add_to_arxiv(x_arr, y_arr)
                self.archive._add_to_arxiv(x_sample_arr, y_sample_arr)

                

            return(self.clusters)


    def _cut_xy(self, x, y):

        l = len(y)
        sc = self.parameters.selection_cut

        return(x[:int(l*sc)], y[:int(l*sc)])

    def _sort_xy(self, x, y):

        idx = np.argsort(y)[::-1] #highest first
        return(x[idx,:], y[idx])


class Evaluator():
    '''The class which evaluates points, corrects out of bounds ones and convert [0,1]^d point into bounds ones'''

    def __init__(self, n_dim: int, func: Callable, bounds: np.ndarray, fe_budget: int):

        self.n_dim = int(n_dim)
        self.func = func
        self.bounds = bounds
        self.fe_budget = int(fe_budget)
        self.func_evals = 0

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

        y = np.array([float(np.asarray(self.func(xs)).ravel()[0]) for xs in self.to_real_coords(x)]) #.ravel()[0] for [xx.xx] cases
        self.func_evals += n

        return(y) #careful, even for a singular value, this returns an array [[value]]

class Archive():

    '''The class that has the evaluations archive and the optima archive'''

    def __init__(self, n_dim: int, fe_budget:int):

        self.n_dim = n_dim
        self.arxiv = {"x":np.empty((fe_budget, n_dim), dtype=np.float64),
                       "y":np.empty(fe_budget, dtype=np.float64)}
        self.optima = {"x":np.empty((0,n_dim)),
                        "y":np.empty(0)}
        self.arxiv_i = 0

    def _add_to_arxiv(self,x,y):

        self.arxiv["x"][self.arxiv_i:self.arxiv_i+len(y),:] = x
        self.arxiv["y"][self.arxiv_i:self.arxiv_i+len(y)] = y
        self.arxiv_i += len(y)

    def _stack_optima(self,x,y):

        if len(self.optima['y']) > 0:
            x_stacked = np.vstack((self.optima["x"],x))
            y_concat = np.concatenate(self.optima["y"],y)
        else:
            return(x,y)
        return(x_stacked, y_concat)