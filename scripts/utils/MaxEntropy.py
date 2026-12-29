# Fit maximum entropy distributions over 1...n
# Assumes the mean (mu) and standard deviation (sigma) or
# just the mean are fixed
# Optimization codes are made with the assistance of Gemini
# for "max_entropy_discrete" and Claude for its vectorized version.

import warnings

import numpy as np
import scipy.optimize

def max_entropy_discrete(n, mu, sigma=None):
    """
    Finds the maximum entropy probability distribution on {1, ..., n}
    matching the target mean (mu) and standard deviation (sigma).
    
    Returns:
        p (np.ndarray): Probability vector of length n
        lambdas (tuple): Parameter estimates (lambda_1, lambda_2)
    """
    # constrain moments - [1, n] for mean, [0, sqrt((mu-1)*(n-mu))] for standard deviation
    if sigma is None:
        # special case, when only the mean is specified (sigma is None)
        mu = min(max(mu, 1), n)
        target_m = np.array([mu])
    else: 
        mu = min(max(mu, 1), n)
        sigma = min(max(sigma, 0), np.sqrt((mu-1)*(n-mu)))
        target_m = np.array([mu, mu**2 + sigma**2])

    k = len(target_m)
    # pmf (probability mass function) based on the current lambda parameters
    def probs(lambdas):
        log_weights = -np.power.outer(np.arange(1, n+1), np.arange(k)+1) @ lambdas
        p  = np.exp(log_weights-np.max(log_weights)) # initial probabilities before normalization
        p /= np.sum(p)
        return p
    
    # Residual function for root finding
    def objective(lambdas):
        p = probs(lambdas)
        # Calculate expected moments
        m = p @ np.power.outer(np.arange(1, n+1), np.arange(k)+1)        
        return m - target_m

    # Solve for lambdas starting from initial guess zeros (uniform distribution)
    res = scipy.optimize.root(objective, x0=np.zeros(k), method='hybr')
    
    if not res.success:
        raise ValueError(f"Optimization failed: {res.message}")

    lambdas = res.x
    p = probs(lambdas)

    return p, lambdas

def max_entropy_CDF_matrix(K, M, S, tol=1e-10, max_iter=200, eps=1e-8):
    """
    Compute the CDF of max entropy distributions over 1,...,k with given mean and 
    standard deviation:
        p(x) = exp(-a*x - b*x^2)/Z,
    where parameters are input as matrices.

    Input:
     - K: n x n matrix of maximum values k
     - M: n x n matrix of means
     - S: n x n matrix of standard deviations

    Optional:
     - tol: convergence tolerance on the (standardized) moment residuals
     - max_iter: maximum number of Newton iterations
     - eps: relative margin used to keep (M, S) strictly inside the feasible
            region, where the max entropy distribution exists (boundary cases
            are degenerate, e.g. point masses, and are approximated to ~eps)

    Return:
     - C: n x n x kmax tensor of CDFs for each max entropy distribution, with
          C[i, j, m] = P(X_ij <= m+1). Entries with m+1 >= K[i, j] equal 1.

    Notes:
     - Here z is the standardized support point z = (x - c)/h, c = (k+1)/2,
       h = (k-1)/2, which maps {1,...,k} onto [-1, 1] and keeps the problem well
       conditioned for all k.
     - Means are clipped to [1, k] and standard deviations to the feasible range
       [sqrt(f(1-f)), sqrt((mu-1)(k-mu))], f = frac(mu), for each entry.
     - Duplicate (k, mu, sigma) triples are solved once (e.g. symmetric inputs
       such as K[i, j] = min(i+3, j+3)//2 roughly halve the work).
     - All distributions are solved simultaneously by a damped Newton method on
       the convex dual  F(a, b) = log Z(a, b) + a*E[z] + b*E[z^2].

    AI disclosure: Code written by Claude Opus 5.5, reviewed, edited, and commented by perrineruth
    """
    K = np.asarray(K)
    M = np.asarray(M, dtype=float)
    S = np.asarray(S, dtype=float)
    if not (K.shape == M.shape == S.shape):
        raise ValueError("K, M and S must have the same shape")
    shape = K.shape

    K = np.rint(K).astype(int)
    if np.any(K < 0):
        raise ValueError("All entries of K must be >= 0")
        # = 0 is allowed just to help with indexing
    kmax = K.max()

    # --- solve each unique (k, mu, sigma) triple only once ---
    triples = np.stack([K.ravel().astype(float), M.ravel(), S.ravel()], axis=1)
    uniq, inverse = np.unique(triples, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    k = uniq[:, 0].astype(int)
    mu = uniq[:, 1]
    sigma = uniq[:, 2]
    N = len(k)

    # --- project moments onto the feasible region ---
    delta = eps * np.maximum(k - 2, 1)       # for k>2, use eps to add tolerance to max ent
    mu = np.clip(mu, 1.0 + delta, k + delta)
    frac = mu - np.floor(mu)
    vmin = frac * (1.0 - frac)               # variance of boolean on {floor(mu), ceil(mu)}
    vmax = (mu - 1.0) * (k - mu)             #             boolean on {1, k}
    vrng = vmax - vmin
    var = np.maximum(sigma, 0.0) ** 2
    var = np.clip(var, vmin + eps * vrng, vmax - eps * vrng)

    P = np.zeros((N, kmax))

    # k = 1: point mass at 1
    idx1 = (k == 1)
    P[idx1, 0] = 1.0

    # k = 2: boolean {1,2} fixed by mean alone
    idx2 = (k == 2)
    P[idx2, 0] = 2.0 - mu[idx2]
    P[idx2, 1] = mu[idx2] - 1.0

    # k > 2: solve the two-parameter dual problem
    gen = (k > 2)
    if np.any(gen):
        P[gen] = _vectorized_max_entropy_pmf(k[gen], mu[gen], var[gen], kmax, 
                                             tol=tol, max_iter=max_iter)

    C = np.cumsum(P, axis=1)
    # force exact 1 at and beyond the support maximum, guard against round-off
    C[np.arange(kmax)[None, :] >= (k[:, None] - 1)] = 1.0
    np.clip(C, 0.0, 1.0, out=C)

    return C[inverse].reshape(*shape, kmax)


def _vectorized_max_entropy_pmf(k, mu, var, kmax, tol=1e-10, max_iter=200):
    """
    Vectorized damped Newton solve of the max entropy problem on {1,...,k}
    (k >= 3) for many (k, mu, var) at once. Returns an (N, kmax) array of pmfs,
    zero-padded beyond each k.
    
    AI disclosure: Code written by Claude Opus 5.5, reviewed, edited, and commented by perrineruth
    """
    N = len(k)
    x = np.arange(1, kmax + 1)[None, :].astype(float)
    mask = x <= k[:, None]
    
    # standardized variable z on [-1, 1]
    mid = (k + 1) / 2.0
    width = (k - 1) / 2.0
    X1 = np.where(mask, (x - mid[:, None]) / width[:, None], 0.0)
    X2 = X1**2

    # target moments of the standardized variable
    m1 = (mu - mid) / width
    m2 = var / width**2 + m1**2
    m = np.stack([m1, m2], axis=1)

    def pmf_logZ(lam, x1, x2, mask):
        # probability mass function and log of normalization const.
        # pmf(x) = exp(-lam1*x-lam2*x^2) / Z
        log_pmf = -(lam[:, 0:1] * x1 + lam[:, 1:2] * x2)
        log_pmf = np.where(mask, log_pmf, -np.inf)
        # subtract maximum to avoid overflow errors in exponential
        aux = log_pmf.max(axis=1, keepdims=True)
        pmf = np.exp(log_pmf - aux)
        s = pmf.sum(axis=1)
        return pmf / s[:, None], aux[:, 0] + np.log(s)

    ### loss function ###
    def cross_entropy(lam, logZ, rows):
        # cross entropy H(p,q) = sum(pi*log(1/qi))
        # pi and qi are the true and estimate distributions
        # minimized when qi = pi (Gibbs' inequality)
        return logZ + np.sum(lam * m[rows], axis=1)

    lam = np.zeros((N, 2))   # uniform
    active = np.arange(N)
    p = np.zeros((N, kmax))  # pmf placeholder
    unconverged = set()

    for _ in range(max_iter):
        rows = active
        L = lam[rows]
        x1, x2 = X1[rows], X2[rows]
        maskr = mask[rows]
        pr, logZ = pmf_logZ(L, x1, x2, maskr)
        p[rows] = pr

        e1 = np.sum(pr * x1, axis=1) # first moments of pmfs pr
        e2 = np.sum(pr * x2, axis=1) # second moments of pmfs pr
        g = np.stack([m[rows, 0] - e1, m[rows, 1] - e2], axis=1)  # gradient

        done = np.max(np.abs(g), axis=1) < tol
        if np.all(done):
            active = rows[:0]
            break

        # Hessian - works out to covariance
        e3 = np.sum(pr * x1 * x2, axis=1)
        e4 = np.sum(pr * x2 * x2, axis=1)
        h11 = e2 - e1 ** 2
        h12 = e3 - e1 * e2
        h22 = e4 - e2 ** 2
        reg = 1e-14 * (h11 + h22) + 1e-300
        h11 = h11 + reg
        h22 = h22 + reg
        det = np.maximum(h11 * h22 - h12 ** 2, 1e-100)
        # Newton direction d = -H^{-1} g
        d = -np.stack([(h22 * g[:, 0] - h12 * g[:, 1]) / det,
                       (-h12 * g[:, 0] + h11 * g[:, 1]) / det], axis=1)

        # backtracking (Armijo) line search on the convex loss
        H0 = cross_entropy(L, logZ, rows)
        slope = np.sum(g * d, axis=1)  # < 0 for a descent direction
        t = np.ones(len(rows))
        # Near the optimum the expected decrease (-slope/2, the Newton decrement)
        # is below the float resolution of F, so the Armijo test is meaningless;
        # take the full Newton step there (quadratic convergence regime).
        pending = ~done & (-slope > 1e-10 * np.maximum(1.0, np.abs(H0)))
        for _ in range(40):
            if not np.any(pending):
                break
            idx = np.nonzero(pending)[0]
            Lt = L[idx] + t[idx, None] * d[idx]
            _, logZt = pmf_logZ(Lt, x1[idx], x2[idx], maskr[idx])
            Ht = cross_entropy(Lt, logZt, rows[idx])
            ok = Ht <= H0[idx] + 1e-4 * t[idx] * slope[idx]
            pending[idx[ok]] = False
            t[idx[~ok]] *= 0.5 
        # no decrease possible: the dual is minimized to machine precision
        # (happens for moments very close to the feasible boundary)
        stalled = pending
        t[done | stalled] = 0.0
        stalled_rows = rows[stalled]
        if len(stalled_rows):
            g_stalled = np.max(np.abs(g[stalled]), axis=1)
            unconverged.update(stalled_rows[g_stalled > 1e3 * np.sqrt(tol)].tolist())

        lam[rows] = L + t[:, None] * d
        active = rows[~(done | stalled)]
        if len(active) == 0:
            break

    if len(active) > 0:
        # final update of p for those still active
        pr, _ = pmf_logZ(lam[active], X1[active], X2[active], mask[active])
        p[active] = pr
        unconverged.update(active.tolist())

    if unconverged:
        warnings.warn(f"max_entropy_CDF_matrix: {len(unconverged)} of {N} distributions "
                      f"did not converge within {max_iter} iterations")

    return p