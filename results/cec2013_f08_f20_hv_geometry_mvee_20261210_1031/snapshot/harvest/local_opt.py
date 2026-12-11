import numpy as np
import cma
from sklearn.covariance import oas
from . import ellipsoids as ell

class CMAES_opt:

    """Local optimization using the pycma package"""

    def __init__(self, n_dim, accuracy, cma_seed, cma_options):

        self.cma_seed = cma_seed
        self.n_dim = n_dim
        self.options = cma_options
        self.y_max = None
        self.max_n_gen = None
        self.window = 5 #todo: should be tunable ; but not inferior to 5 I think ?
        self.lopt_gen_factor = 50 #todo: should be tunable
        self.accuracy = accuracy

    def set_CMAEvolSetup(self, x, y, i_head, seed=None, *, hv_support=None):

        options = {**self.options, "seed":seed}

        geometry = x
        if hv_support is not None and len(hv_support):
            geometry = np.vstack((x, hv_support))
        m0 = geometry.mean(axis=0)

        cov, _ = oas(geometry)
        mean_variance = np.trace(cov) / self.n_dim

        sigma0 = np.sqrt(mean_variance)
        C0 = cov/mean_variance #C0 from sigma0**2 * C0 = cov; tr(C0)=d ; C0 the set as the initial CMA-ES C.

        self.es = cma.CMAEvolutionStrategy(m0, sigma0, options=options)

        if type(self.es.sm) is not cma.sampler.GaussFullSampler:
            raise TypeError('Expected the default pycma full sampler')

        self.es.sm.C = C0
        self.es.sm.update_now(-1)#recomputes eigenvectors and axis lengths used BEFORE the first ask
        self.es._updateBDfromSM() #synchronize this computation with the updated sampler, so that the first generation is correct

        ### initializing the head at cluster's head ###
        self.es.best.update([x[i_head]], arf=[-float(y[i_head])], evals=0)
        self.es.best.evals = 0
        self.es.best.x_geno = self.es.gp.geno(
            x[i_head], from_bounds=self.es.boundary_handler.inverse, copy=True
        )#note ; from_bounds here is necessary since x_geno coordinates are from the internal Gaussian draw and are not necessarly corresponding to the correct mapping in [0,1]^d

    def optimize(self, x, y, optima, eval, opt_mode, seed=None, *, hv_support=None):

        i_head = np.argmax(y)
        head_x = x[i_head]
        best_seen = float(y[i_head])
        x_arr = np.array([head_x])
        y_arr = np.array([best_seen])

        x_sample_arr = np.empty((0, self.n_dim))
        y_sample_arr = np.empty(0)

        if len(optima["y"]) > 0: #moving this ahead of set_CMAEvolSetup saves quite some time in some smooth functions cases
            x_sample_arr, y_sample_arr, same_cluster = self.pre_cma_hv(optima, eval, head_x, best_seen)
            if same_cluster:
                return(x_arr, y_arr, x_sample_arr, y_sample_arr, True)

        self.set_CMAEvolSetup(x, y, i_head, seed=seed, hv_support=hv_support)
        mean_y = []
        n_gens = 0

        while not self.es.stop():

            xs = self.es.ask()
            ys = eval(np.asarray(xs))

            x_arr = np.vstack([x_arr, xs])
            y_arr = np.concatenate([y_arr, ys])

            self.es.tell(xs, -np.asarray(ys))

            mean_y.append(np.mean(np.sort(ys)[-self.es.sp.mu:]))

            n_gens += 1

            best_seen = -float(self.es.best.f) #this is distinct from max(ys), as it is not tied to this specific generation

            if opt_mode == -1:
                reached_elite_y = len(optima["y"]) > 0 and best_seen >= optima["y"].max() - self.accuracy
            else:
                reached_elite_y = len(optima["y"]) > 0 and best_seen >= optima["y"].min()

            if self.y_max is None or best_seen > self.y_max:
                self.y_max = best_seen

            mean_x = self.es.result.xfavorite
            if any(ell.check_containement(mean_x, core) for core in optima["core_MVEE"]):
                return(x_arr, y_arr, x_sample_arr, y_sample_arr, True)

            if (
                self.max_n_gen is not None
                and len(mean_y) >= self.window
                and len(optima["y"]) >= opt_mode
                and not reached_elite_y
            ):
                target_y = self.y_max if opt_mode == -1 else optima["y"].min()
                recent_means = mean_y[-self.window:]

                if (
                    target_y - max(ys) > self.accuracy
                    and np.all(np.diff(recent_means) >= 0)
                    and self.local_opt_detection(recent_means, n_gens, target_y)
                ):
                    return x_arr, y_arr, x_sample_arr, y_sample_arr, True

            if (n_gens%self.window == 0) and (len(optima["y"]) > 0) and best_seen < np.min(optima["y"]) and not (reached_elite_y):

                i_max = np.argmax(ys)

                sample_x, sample_y, terminate = self.periodic_hv_test(eval, optima, xs[i_max], ys[i_max])

                if sample_x:

                    x_sample_arr = np.vstack([x_sample_arr, np.asarray(sample_x)])
                    y_sample_arr = np.concatenate([y_sample_arr, np.asarray(sample_y)])

                if terminate:
                    return(x_arr, y_arr, x_sample_arr, y_sample_arr, True)

        if opt_mode == -1:
            too_low = len(optima["y"]) > 0 and best_seen < optima["y"].max() - self.accuracy
        else:
            too_low = len(optima["y"]) >= opt_mode and best_seen <= optima["y"].min()

        if too_low:
            return x_arr, y_arr, x_sample_arr, y_sample_arr, True

        if self.max_n_gen is None or n_gens > self.max_n_gen:
            self.max_n_gen = n_gens

        return(x_arr, y_arr, x_sample_arr, y_sample_arr, False)

    def pre_cma_hv(self, optima, eval, best_x, best_y):

            minus = optima["x"] - best_x
            dists = np.linalg.norm(minus, axis=1)
            i_min = np.argmin(dists)

            #in case the best_x is an elite which we added before the HVC below
            if np.array_equal(best_x, optima["x"][i_min]) and best_y == optima["y"][i_min]:
                return np.empty((0, self.n_dim)), np.empty(0), True

            #then an HV test. Might be a good idea to create a general HV-test class, that'd be cleaner.
            n_samples = 1 + int(np.floor(dists[i_min]/self.eel))
            step = minus[i_min] / (n_samples+1)
            sample_x = best_x + np.arange(1, n_samples+1)[:,None]*step
            sample_y = eval(sample_x)

            threshold = min(best_y, optima["y"][i_min])
            same_cluster = bool(np.all(sample_y >= threshold))

            return(sample_x, sample_y, same_cluster)

    def local_opt_detection(self, recent_means, n_gens, target_y):
        pred_old = target_y - recent_means[0]
        pred_new = target_y - recent_means[-1]

        if not (0 < pred_new < pred_old):
            return False

        gen_remaining = self.window * (
            np.log10(1e-12 / pred_new) / np.log10(pred_new / pred_old)
        )
        return n_gens + gen_remaining > self.lopt_gen_factor * self.max_n_gen

    def periodic_hv_test(self, eval, optima, x_max, y_max):

        sample_x = []
        sample_y = []

        x_opt = optima["x"]
        y_opt = optima["y"]

        eligible = np.flatnonzero(y_opt >= y_max)
        #making sure that there is in fact a nearest better elite to try against
        if eligible.size == 0:
            return(sample_x, sample_y, False)

        x_opt, y_opt = x_opt[eligible], y_opt[eligible]

        dists = np.linalg.norm((x_opt- x_max), axis=1)
        i_near = np.argmin(dists)
        x_opt, y_opt = x_opt[i_near], y_opt[i_near]
        dist_opt = dists[i_near]

        n_samples = 1 + int(np.floor(dist_opt/self.eel))
        delta = x_opt - x_max
        step = delta/(n_samples+1)

        samples = np.array([x_max + step*l for l in range(1,n_samples+1)])
        for sample in samples:
            y_s = eval(sample)
            sample_x.append(sample)
            sample_y.append(y_s[0])
            if y_s[0] < y_max:
                return(sample_x, sample_y, False)

        return(sample_x, sample_y, True)