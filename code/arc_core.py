import math

import numpy as np
from numba import njit, prange

import ps_core as pc
from ps_field import log_lr

DT = 0.5
QS = 256.0
ENERGIES = (3.0, 6.0, 12.0, 24.0)
WE = (0.1, 0.3, 0.3, 0.3)


def quantise(F):
    F = F[:, :1024, :256]
    return np.minimum(np.floor(F * QS), 65535.0).astype(np.uint16)


def lr_logtable(energies=ENERGIES, L=8, umax=400.0):
    n = int(umax * QS) + 1
    u = np.arange(n) / QS
    return np.stack([log_lr(u, float(s), L) for s in energies]).astype(np.float32)


@njit(cache=True, fastmath=False)
def _arc(px, py, vx, vy, w, tau):
    a = w * tau
    if abs(a) < 1e-4:
        A = tau * (1.0 - a * a / 6.0)
        B = tau * a * 0.5
    else:
        A = math.sin(a) / w
        B = (1.0 - math.cos(a)) / w
    c, s = math.cos(a), math.sin(a)
    return px + A * vx - B * vy, py + B * vx + A * vy, c * vx - s * vy, s * vx + c * vy


def arc_states(a, tau):
    a = np.asarray(a, float)
    tau = np.asarray(tau, float)
    w = a[..., 4]
    wt = w * tau
    small = np.abs(wt) < 1e-4
    ws = np.where(small, 1.0, w)
    A = np.where(small, tau * (1 - wt * wt / 6), np.sin(wt) / ws)
    B = np.where(small, tau * wt / 2, (1 - np.cos(wt)) / ws)
    c, s = np.cos(wt), np.sin(wt)
    vx, vy = a[..., 2], a[..., 3]
    return np.stack([a[..., 0] + A * vx - B * vy, a[..., 1] + B * vx + A * vy, c * vx - s * vy, s * vx + c * vy], -1)


@njit(cache=True, fastmath=False)
def _node(x, y, vx, vy, tx, ty, rx, ry, base, fc_c, dR, dnu):
    ax, ay = x - tx, y - ty
    dt = math.sqrt(ax * ax + ay * ay)
    bx, by = x - rx, y - ry
    dr = math.sqrt(bx * bx + by * by)
    R = dt + dr - base
    nu = fc_c * (vx * (ax / dt + bx / dr) + vy * (ay / dt + by / dr))
    i = int(math.floor(R / dR + 0.5)) & 1023
    j = int(math.floor(nu / dnu + 0.5)) & 255
    return i, j


@njit(cache=True)
def read_u(Q, X, T, Rx, base, fc_c, dR, dnu):
    n = X.shape[0]
    L = Q.shape[0]
    out = np.zeros(n, np.int64)
    for q in range(n):
        s = 0
        for l in range(L):
            i, j = _node(X[q, 0], X[q, 1], X[q, 2], X[q, 3], T[l, 0], T[l, 1], Rx[l, 0], Rx[l, 1], base[l], fc_c, dR, dnu)
            s += Q[l, i, j]
        out[q] = s
    return out


@njit(cache=True, parallel=True)
def arc_llr(Q, has, a, k0, k1, ka, tab, dt, T, Rx, base, fc_c, dR, dnu, area):
    n, nE, m = a.shape[0], tab.shape[0], k1 - k0 + 1
    ring = Q.shape[0]
    L = Q.shape[1]
    top = tab.shape[1] - 1
    out = np.zeros((n, nE, m), np.float32)
    for q in prange(n):
        acc = np.zeros(nE)
        for f in range(m):
            k = k0 + f
            if has[k]:
                x, y, vx, vy = _arc(a[q, 0], a[q, 1], a[q, 2], a[q, 3], a[q, 4], (k - ka) * dt)
                if abs(x) <= area and abs(y) <= area:
                    s = 0
                    for l in range(L):
                        i, j = _node(x, y, vx, vy, T[l, 0], T[l, 1], Rx[l, 0], Rx[l, 1], base[l], fc_c, dR, dnu)
                        s += Q[k % ring, l, i, j]
                    if s > top:
                        s = top
                    for e in range(nE):
                        acc[e] += tab[e, s]
            for e in range(nE):
                out[q, e, f] = acc[e]
    return out


def geo(S):
    T, Rx, base, fc_c, dR, dnu, _, _ = S.geo()
    return T, Rx, base, fc_c, dR, dnu


def power_maps(S, Y, workers=1):
    from scipy import fft as sf
    y = np.ascontiguousarray(np.moveaxis(Y, 2, 0)).astype(np.complex64)
    z = sf.ifft(y, n=S.Pz, axis=2, norm="forward", workers=workers)
    z = sf.ifft(z, n=S.Kz, axis=1, norm="forward", workers=workers)
    return (z.real ** 2 + z.imag ** 2) / np.float32(S.N)


class ArcPrior:

    def __init__(self, area=1000.0, H=30, dp=2.0, dv=0.2, dw=0.2, vmax=22.0, wmax=6.0, p0=1.0 / 3.0):
        self.dp, self.dv, self.dw, self.vmax, self.wmax, self.p0, self.H = dp, dv, dw, vmax, wmax, p0, H
        self.nP = (2 * int(round(area / dp)) + 1) ** 2
        g = dv * np.arange(-int(vmax / dv), int(vmax / dv) + 1)
        self.nV = int(np.sum(g[:, None] ** 2 + g[None, :] ** 2 <= vmax ** 2 + 1e-9))
        self.nW = 2 * int(round(wmax / dw)) + 1
        self.lw_state = -math.log(self.nP) - math.log(self.nV) - math.log(H)
        self.lw_straight = self.lw_state + math.log(p0)
        self.lw_turn = self.lw_state + math.log((1 - p0) / self.nW)
        self.lwe = np.log(np.asarray(WE))
