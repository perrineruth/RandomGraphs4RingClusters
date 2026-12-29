# Codes for time series. Most notably the SDOM
# function estimates the standard deviation of the
# mean for a Markov chain. 

import numpy as np

def autocovariance(X):
    # X shape: (N, num_series) or (N) - time axis = 0
    N = len(X)
    
    # Center each time series
    X_c = X - np.mean(X, axis=0, keepdims=True)
    n_fft = 2 * N - 1
    
    # 1D FFT along the time axis
    FFT_X = np.fft.fft(X_c, n=n_fft, axis=0)
    
    # Power spectral density & IFFT
    S = np.abs(FFT_X) ** 2
    r_xx = np.fft.ifft(S, axis=0).real
    c = r_xx / N
    
    # Concatenate negative and positive lags for each series
    c_full = np.concatenate([c[-(N-1):], c[:N]])
    return c_full

def SDOM(X):
    N = len(X)
    ACV = autocovariance(X)
    ACV0 = ACV[N-1:]  # Lags 0 to N-1

    if X.ndim == 1: 
        return _1D_SDOM_from_ACV(ACV0)
    else:
        return np.array([_1D_SDOM_from_ACV(ACV0[:,i]) for i in range(X.shape[1])])

def _1D_SDOM_from_ACV(ACV0):
    N = len(ACV0)
    # use first negative value as cutoff
    for idx,val in enumerate(ACV0):
        if val<0: break # keep idx - fallback is N
    # variance [\gamma(0) + 2 \sum_{k=1}^n((n-k)/n * \gamma(k))]/n
    var = ACV0[0]/N+2*(1-np.arange(1,idx)/N).dot(ACV0[1:idx])/N
    return np.sqrt(var)


def SDOM_AR1_vectorized(X):
    # X shape: (N, num_series)
    N = len(X)
    
    # standard deviation - gamma(0)
    s = np.std(X, axis=0, ddof=1)
    
    # Compute lag-1 autocorrelation (rho_1) for each centered series
    X_c = X - np.mean(X, axis=0, keepdims=True)
    c0 = np.sum(X_c**2, axis=0)
    c1 = np.sum(X_c[:-1] * X_c[1:], axis=0)
    
    rho1 = c1 / c0
    
    # Clip rho1 to prevent division by zero or negative bounds (-1 < rho1 < 1)
    rho1 = np.clip(rho1, -0.9999, 0.9999)
    
    # 3. Calculate Effective Sample Size (ESS)
    N_eff = N * (1 - rho1) / (1 + rho1)
    
    # 4. Standard Error of the Mean
    return s / np.sqrt(N_eff)