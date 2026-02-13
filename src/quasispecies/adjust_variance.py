"""
Module to generate elements of the growth matrix with influx rate variance adjusted freely 
and mutation rates fixed.
"""

from . import adjust_mutation

import numpy as np

eps = 1e-100

def sample_mutation_matrix(N, dist):
    """Sample mutation rates from a specified distribution.

    Parameters
    ----------
    N : int
        The number of types.
    dist : str
        The distribution of the mutation rates.

    Returns
    -------
    arr
        The sampled mutation rate matrix.
    """

    u_min = eps
    u_max = 1
    u = np.zeros((N,N))        

    match dist:
        case 'same':
            u = np.ones((N,N))
        case 'uniform':
            u = np.random.uniform(u_min, u_max, (N,N))
        case 'beta':
            alpha = np.random.uniform(10,100)
            beta = np.random.uniform(10,100)
            u = u_min + (u_max - u_min)*np.random.beta(alpha, beta, (N,N))
        case 'dirichlet':
            u = adjust_mutation.sample_dirichlet(N, (u_max+u_min)/2, u)

    np.fill_diagonal(u, np.zeros(N))

    return u

def generate_mutation_rates(N, symmetry=False, dist='dirichlet', gauge=True):
    """Generate mutation rate matrix.

    Parameters
    ----------
    N : int
        The number of types
    symmetry : bool, optional
        Whether the mutation rate matrix is symmetric, by default False.
    dist : str, optional
        The distribution of the mutation rates, by default 'dirichlet'.
    gauge : bool, optional
        Whether to use the influx gauge, by default True.

    Returns
    -------
    arr
        The final mutation rate matrix with the diagonal influx gauge (if used).
    """

    # Build a random mutation matrix
    u = sample_mutation_matrix(N, dist)

    # Symmetrize
    if symmetry:
       u = np.where(np.tri(*u.shape, dtype=bool), u, u.T)

    # Use influx gauge
    if gauge:
        for i in range(N):
            u[i,i] = -np.sum(u[i])

    return u

def generate_influx_rates(N, F, mean_u_sq, min_usum, sign):
    """_summary_

    Parameters
    ----------
    N : int
        The number of types.
    F : float
        The localization factor.
    mean_u_sq : float
        The mean mutation rate squared.
    min_usum : float
        The negative of the maximum mutational bias. 
    sign : str
        The sign of the influx rates.

    Returns
    -------
    arr
        The sampled influx rates. 
    str
        Flag to repeat simulation due to a large relative error between desired and actual s_var.
    """

    # Assign distribution parameters
    s_var = F*mean_u_sq
    s = np.sqrt(s_var) * np.random.randn(N)
    s_min = np.abs(min_usum)
    s_max = np.sqrt(12*s_var)+s_min 

    # Sample influx rates
    s, error = adjust_mutation.sample_influx_rates(sign, s_min, s_max, s_var, N)

    return s, error