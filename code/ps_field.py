import numpy as np

from scipy.special import gammaln, ive

def log_lr(u, s, L):
    x = np.maximum(s * np.asarray(u, float), 1e-12)
    z = 2 * np.sqrt(x)
    return -s + gammaln(L) + 0.5 * (1 - L) * np.log(x) + np.log(ive(L - 1, z)) + z
