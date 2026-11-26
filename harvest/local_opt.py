import numpy as np
import cma
from sklearn.covariance import oas

class CMAES_opt:

    """Local optimization using the pycma package"""

    def __init__(self, eval, n_dim, eel, cma_seed, cma_options):

        self.eval = eval
        self.eel = eel
        self.cma_seed = cma_seed
        self.n_dim = n_dim
        self.options = cma_options

    def set_CMAEvolSetup(self, x, y):

        m0 = x.mean(axis=0) #init mean for CMA-ES

        cov, _ = oas(x)
        mean_variance = np.trace(cov) / self.n_dim

        sigma0 = np.sqrt(mean_variance)
        C0 = cov/mean_variance #C0 from sigma0**2 * C0 = cov; tr(C0)=d ; C0 the set as the initial CMA-ES C.

        self.es = cma.CMAEvolutionStrategy(m0, sigma0, options=self.options)

        if type(self.es.sm) is not cma.sampler.GaussFullSampler:
            raise TypeError('Expected the default pycma full sampler')

        self.es.sm.C = C0
        self.es.sm.update_now(-1)#recomputes eigenvectors and axis lengths used BEFORE the first ask
        self.es._updateBDfromSM() #synchronize this computation with the updated sampler, so that the first generation is correct

        ### initializing the head at cluster's head ###
        i_head = np.argmax(y)
        self.es.best.update([x[i_head]], arf=-float(y[i_head]), evals=0)
        self.es.best.evals = 0
        self.es.best.x_geno = self.es.gp.geno(
            x[i_head], from_bounds=self.es.boundary_handler.inverse, copy=True
        )#note ; from_bounds here is necessary since x_geno coordinates are from the internal Gaussian draw and are not necessarly corresponding to the correct mapping in [0,1]^d

    def optimize(self):

        while not self.es.stop():

            xs = self.es.ask()
            ys = self.eval(np.asarray(xs))
            self.es.tell(xs, -np.asarray(ys))


