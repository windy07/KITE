import numpy as np
from numba import njit, prange

import ps_core as pc
import ps_explain as px

DT = 0.5


@njit(cache=True, parallel=True)
def _links_nb(F, X, T, Rx, base, fc_c, dR, dnu, Rmax, numax, nearest):
    L = F.shape[0]
    Kz = F.shape[1] - 1
    Pz = F.shape[2] - 1
    n = X.shape[0]
    out = np.empty((L, n))
    for i in prange(n):
        x, y, vx, vy = X[i, 0], X[i, 1], X[i, 2], X[i, 3]
        for l in range(L):
            dtx = x - T[l, 0]
            dty = y - T[l, 1]
            dt = np.sqrt(dtx * dtx + dty * dty)
            drx = x - Rx[l, 0]
            dry = y - Rx[l, 1]
            dr = np.sqrt(drx * drx + dry * dry)
            a = ((dt + dr - base[l]) % Rmax) / dR
            b = ((fc_c * (vx * (dtx / dt + drx / dr) + vy * (dty / dt + dry / dr))) % numax) / dnu
            ia = int(a)
            fa = a - ia
            if ia >= Kz:
                ia = Kz - 1
                fa = 1.0
            ib = int(b)
            fb = b - ib
            if ib >= Pz:
                ib = Pz - 1
                fb = 1.0
            if nearest:
                out[l, i] = F[l, ia + (1 if fa >= 0.5 else 0), ib + (1 if fb >= 0.5 else 0)]
            else:
                out[l, i] = (1 - fa) * ((1 - fb) * F[l, ia, ib] + fb * F[l, ia, ib + 1]) + \
                    fa * ((1 - fb) * F[l, ia + 1, ib] + fb * F[l, ia + 1, ib + 1])
    return out


def read(S, F, X, nearest=False):
    return _links_nb(F, np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64), *S.geo(), nearest)


def systematic(w, n, rng):
    c = np.cumsum(w)
    c /= c[-1]
    return np.minimum(np.searchsorted(c, (rng.random() + np.arange(n)) / n), len(w) - 1)


def move(X, dt, sig_a, rng):
    a = sig_a * rng.standard_normal((len(X), 2))
    return np.column_stack([X[:, :2] + dt * X[:, 2:] + 0.5 * dt * dt * a, X[:, 2:] + dt * a])


@njit(cache=True)
def keep_separate(X, taken, n, radius, speed, suppress_within):
    indices = np.empty(min(n, len(X)), np.int64)
    count = 0
    for i in range(len(X)):
        if count == n:
            break
        overlaps = False
        for k in range(len(taken) + (count if suppress_within else 0)):
            q = taken[k] if k < len(taken) else X[indices[k-len(taken)]]
            if (np.hypot(X[i,0]-q[0], X[i,1]-q[1]) < radius and
                    np.hypot(X[i,2]-q[2], X[i,3]-q[3]) < speed):
                overlaps = True
                break
        if not overlaps:
            indices[count] = i
            count += 1
    return indices[:count]


def birth_cells(S, F, n, taken=(), rx=15.0, rv=1.5):
    B, I = pc.vscan_nb(F, S.xgrid, S.xgrid, S.vgrid, np.ones((S.xgrid.size, S.xgrid.size), np.bool_), *S.geo())
    C = px.candidates(S, B, I, n + 4 * len(taken))
    other = np.asarray(taken,float).reshape(-1,4)
    C = C[keep_separate(C,other,n,rx,rv,False)]
    ix = np.rint((C[:,:2]-S.xgrid[0])/(S.xgrid[1]-S.xgrid[0])).astype(int)
    val = B[ix[:,0],ix[:,1]]
    return C, val


def logit(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return float(np.log(p) - np.log1p(-p))
