import numpy as np

NOTCH = 3

DENSE_SNR = (-30, -34, -36, -38, -40, -40)

def _clutter(S, rng, n=30, cnr=30.0, direct=50.0):
    out = []
    for l in range(S.L):
        R = np.r_[0.0, S.Rmax * (0.02 + 0.96 * rng.random(n))]
        v = np.r_[0.0, 0.05 * rng.standard_normal(n)]
        p = np.r_[10 ** (direct / 10), 10 ** (cnr / 10) * np.ones(n)]
        out.append((R, v, np.sqrt(p) * np.exp(2j * np.pi * rng.random(n + 1))))
    return out
