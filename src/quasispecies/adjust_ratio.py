"""
Module to generate elements of the growth matrix when the ratio
s_max/Nu_max is varied.
"""

from . import adjust_mutation

import numpy as np
import time


def generate_rates(N, R, sign, gauge=True):
    """Generate influx rate and mutation rate matrices.

    Parameters
    ----------
    N : int
        The number of types.
    R : float
        The ratio s_max/Nu_max.
    sign : str
        The sign of the influx rates.
    gauge : bool, optional
        Whether to use the influx gauge, by default True

    Returns
    -------
    arr
        The influx rates.
    arr
        The mutation rate matrix.
    str
        Flag to repeat simulation due to a large relative error between desired and actual s_var.
    """

    mean_u_sq = 10**2
    u = adjust_mutation.sample_mutation_matrix(N, 'uniform', mean_u_sq)
    u_max = np.max(u)

    # Use influx gauge
    if gauge:
       for i in range(N):
           u[i,i] = -np.sum(u[i])

    # Assign distribution parameters
    s_max = R*N*u_max
    if sign == "nonzero":
        bounds = [-s_max, s_max]
    else:
        bounds = [0, s_max]

    # Sample clonal rates
    s = np.random.uniform(bounds[0],bounds[1],N)
    error = ""
    start = time.time()
    max_time = 1.5
    tol = 0.001
    
    while abs(np.max(s)/s_max - 1) >= tol: 
        s = np.random.uniform(bounds[0],bounds[1],N)
        elapsed = time.time() - start
        if elapsed > 1:
            tol = 0.05
        if elapsed > max_time:
            error = f"Max time reached: Sampled clonal rate with relative error {np.max(s)/s_max - 1}."
            break

    return s, u, error