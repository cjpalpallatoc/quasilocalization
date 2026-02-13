"""
Module to generate elements of the growth matrix with influx rate variance fixed 
and mutation rates adjusted freely.
"""

import numpy as np
import time

eps = 1e-100

def sample_dirichlet(N, mean_u, u):
    """Sample mutation rates from the Dirichlet distribution.

    Parameters
    ----------
    N : int
        The number of types.
    mean_u : float
        The mean mutation rate.
    u : arr
        The mutation rate matrix.

    Returns
    -------
    arr
        The sampled mutation rate matrix.
    """
    
    mean_A = mean_u*N
    A_min = eps
    A_max = 2*mean_A - A_min
    A = np.random.uniform(eps, A_max, N)
    for i in range(N): 
        alpha = np.random.uniform(10, 100, N-1)
        vec =  np.random.dirichlet(alpha)
        vec = np.append(vec, 0) 
        vec[i], vec[-1] = vec[-1], vec[i] # Makes entries sum to one
        u[:,i] = vec*A[i]
    #dirichlet_scale = mean_u*N
    #u = u*dirichlet_scale

    return u

def sample_mutation_matrix(N, dist, mean_u_sq):
    """Sample mutation rates from a specified distribution.

    Parameters
    ----------
    N : int
        The number of types.
    dist : str
        The distribution of the mutation rates.
    mean_u_sq : float
        The mean mutation rate squared.

    Returns
    -------
    arr
        The sampled mutation rate matrix.
    """

    mean_u = np.sqrt(mean_u_sq)
    u_min = eps
    u_max = 2*mean_u - u_min
    u = np.zeros((N,N))

    match dist:
        case 'same':
            u = np.ones((N,N))*mean_u
        case 'uniform':
            u = np.random.uniform(u_min, u_max, (N,N))
        case 'beta':
            alpha = np.random.uniform(10,100)
            beta = np.random.uniform(10,100)
            mean_beta = alpha/(alpha + beta)
            beta_scale = mean_u/mean_beta
            u = beta_scale*np.random.beta(alpha, beta, (N,N))
        case 'dirichlet':
            u = sample_dirichlet(N, mean_u, u)
            tol = 0.01
            while abs(u.mean()**2/mean_u_sq - 1) >= tol:
                u = sample_dirichlet(N, mean_u, u)
                
    np.fill_diagonal(u, np.zeros(N))

    return u

def generate_mutation_rates(N, F, s_var, symmetry=False, dist='dirichlet', gauge=True):
    """Generate final mutation rate matrix.

    Parameters
    ----------
    N : int
        The number of types.
    F : float
        The localization factor.
    s_var : float
        The variance of the influx rates.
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

    # Assign distribution parameters
    mean_u_sq = s_var/F

    # Build a random mutation matrix
    u = sample_mutation_matrix(N, dist, mean_u_sq)

    # Symmetrize
    if symmetry:
       u = np.where(np.tri(*u.shape, dtype=bool), u, u.T)

    # Use influx gauge
    if gauge:
        for i in range(N):
            u[i,i] = -np.sum(u[i])

    return u

def sample_influx_rates(sign, s_min, s_max, s_var, N):
    """Sample influx rates from the uniform distribution.

    Parameters
    ----------
    sign : str
        The sign of the influx rates.
    s_min : float
        The minimum influx rate.
    s_max : float
        The maximum influx rate.
    s_var : float
        The variance of the influx rates.
    N : int
        The number of types.

    Returns
    -------
    arr
        The sampled influx rates. 
    str
        Flag to repeat simulation due to a large relative error between desired and actual s_var.
    """

    if sign == "nonzero":
        bounds = [-s_max, s_max]
    else:
        bounds = [s_min, s_max, s_var]
    s = np.random.uniform(bounds[0],bounds[1],N)

    # Ensure variance is equal to s_var
    s_mean = s.mean()
    s_var_current = s.var(ddof=1)
    error = ""
    if sign == "nonzero":
        s = s_mean + (s-s_mean)*np.sqrt(s_var/s_var_current)
    else:
        start = time.time()
        max_time = 1.5
        tol = 0.001
        error = ""
        while abs(s.var(ddof=1)/s_var - 1) >= tol: 
            s = np.random.uniform(bounds[0],bounds[1],N)
            elapsed = time.time() - start
            if elapsed > 1:
                tol = 0.05
            if elapsed > max_time:
                error = f"Max time reached: Sampled clonal rate with relative error {s.var(ddof=1)/s_var - 1}."
                break

    return s, error

def generate_influx_rates(N, sign):
    """Assign default parameters and generate influx rates.

    Parameters
    ----------
    N : int
        The number of types.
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
    s_var = 100
    s_min = eps
    s_max = np.sqrt(12*s_var)+s_min 

    # Sample influx rates
    s, error = sample_influx_rates(sign, s_min, s_max, s_var, N)

    return s, error