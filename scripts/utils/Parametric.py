# Functions for parametric fitting of ring rate and connection distributions
# Primarily the parametric form of the ring rate distribution, but also a 
# simple rational function for the remaining inputs

# imports
import numpy as np
import scipy 

# ------------- Parametric form of the ring rate distribution -------------
# power law with exponential cutoff - or just power law (cutoff at infinity)
def cutoff_power_law(lengths, c=None, gamma=None, lc=np.inf, beta=None):
    if beta is not None: 
        if len(beta)==2: c,gamma    = beta # pure power law
        else:            c,gamma,lc = beta # either supply parameters individually or as a vector
    lengths=np.array(lengths)
    return c * np.power(lengths,-gamma)*np.exp(-lengths/lc)

# simple Gaussian curve (does not need to integrate to 1)
def gaussian(lengths, c=None, mu=None, sigma=None, beta=None):
    if beta is not None: c, mu, sigma = beta
    return c / np.sqrt(2*np.pi*sigma**2) * np.exp(-0.5*((lengths-mu)/sigma)**2)

# error function for Gaussian type cutoff - wrapper for a scipy function   
def erfc(lengths,c=None,mu=None,sigma=None,beta=None):
    if beta is not None: c, mu, sigma = beta
    # sigma = np.sqrt(mu)
    return scipy.special.erfc((lengths - mu) / sigma) / 2

# parametric correction for short rings, quadratic function in log-log space with a cutoff
def short_ring_correction(lengths, c=None, z1=None, z2=None, mu=None, sigma=None, beta=None):
    if beta is not None: c,z1,z2,mu,sigma = beta
    log_correction = c * np.log(lengths/z1) * np.log(lengths/z2) * \
            erfc(np.log(lengths), mu=np.log(mu), sigma=sigma)
    return np.exp(log_correction)

# full form
def ring_rate_approx(lengths,beta):
    # split into three major components
    return cutoff_power_law(lengths,beta=beta[:3]) * \
        short_ring_correction(lengths,beta=beta[3:-3]) * \
            erfc(lengths,beta=beta[-3:]) + gaussian(lengths,beta=beta[-3:])


# ------------- Rational approximation -------------
def f_rational(x,c,z,p):
    # evaluate rational f(x) = c * (x-z1)*...*(x-zm) / (x-p1)*....*(x-pn)
    # c scalar const, z list of zeros, p list of poles
    return c * np.prod(np.subtract.outer(x,z),axis=1) / np.prod(np.subtract.outer(x,p),axis=1)