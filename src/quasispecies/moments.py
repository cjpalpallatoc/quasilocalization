"""Module to calculate moments and related quantities."""

import numpy as np

def average(p, z):
    """Calculate the ensemble average of an observable 
    with respect to a probability distribution over time.

    Parameters
    ----------
    p : arr
        An txN array of probability distribution per state over time.
    z : arr
        An txN array of observable values in time.

    Returns
    -------
    arr
        A tx1 array of the average observable value in time.
    """
    if p.shape[0] != z.shape[0]:
        raise ValueError("Incompatible shapes for observables and probability states.")

    if p.ndim > 1:
        time_length = p.shape[0]
        z_ave = np.zeros(time_length)
        for t in range(time_length):
            z_ave[t] = p[t,:] @ z[t,:]
    else:
        z_ave = np.array(p @ z)

    return z_ave

def deviation(z, p=None, ave=None):
    """Calculate the deviation of an observable from its average over time.

    Parameters
    ----------
    z : arr
        An txN array of observable values in time.
    p : arr
        An txN array of probability distribution per state over time.
    ave : arr, default : None
        A 1xt array of the ensemble average of the observable over time with respect to its probability distribution.
    
    Returns
    -------
    arr
        A tx1 array of the average observable value in time.
    """

    if ave is None:
        if p is None:
            raise ValueError("Must provide computed average or probability distribution.")
        
        ave = average(p, z)
    
    zdev = np.zeros((z.shape[0], z.shape[1]))
    for i in range(zdev.shape[1]):
        zdev[:, i] = z[:, i] - ave

    return zdev
    
def variance(z, p, ave=None):
    """Calculate the variance of an observable over time.

    Parameters
    ----------
    z : arr
        An Nxt array of observable values in time.
    p : arr
        An Nxt array of probability distribution per state over time.
    ave : arr, default : None
        A 1xt array of the ensemble average of the observable over time with respect to its probability distribution.
    
    Returns
    -------
    arr
        A 1xt array of the variance of the observable in time.
    """

    dev_sq = deviation(z=z, p=p, ave=ave)**2
    return average(p=p, z=dev_sq)

def covariance(z1, z2, p):
    """Calculate the covariance of observables over time.
    
    Parameters
    ----------
    z1 : arr
        An Nxt array of observable values in time.
    z2 : arr
        An Nxt array of observable values in time.  
    p : arr
        An Nxt array of probability distribution per state over time.
    
    Returns
    -------
    arr
        A 1xt array of the covariance of the observable in time.
    """

    dev1 = deviation(z=z1, p=p)
    dev2 = deviation(z=z2, p=p)
    dev_sq = dev1 * dev2
    return average(p=p, z=dev_sq)