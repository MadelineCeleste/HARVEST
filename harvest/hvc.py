import numpy as np

def hv_clustering(x:np.ndarray, y:np.ndarray, n_dim, evaluate, optima: None | dict = None):

    """Round method implementation of hv-clustering based on the serial HillVallEA method"""

    x = 1