import numpy as np
from numba import njit, prange
from scipy.optimize import minimize, linear_sum_assignment

C0 = 299792458.0


class Scenario:
    def __init__(self):
        self.c = C0
        self.fc = 3.5e9
        self.Nsc = 256
        self.df = 60e3
        self.P = 64
        self.Ts = 1e-3
        self.k = np.arange(-self.Nsc // 2, self.Nsc // 2).astype(float)
        self.tp = (np.arange(self.P) - (self.P - 1) / 2) * self.Ts
        self.tx = np.array([[-1800.0, 0.0], [1800.0, 600.0]])
        self.rx = np.array([[-900.0, -1400.0], [900.0, -1400.0], [-900.0, 1400.0], [900.0, 1400.0]])
        n, m = np.meshgrid(np.arange(4), np.arange(2), indexing="ij")
        self.pairs = np.column_stack([n.ravel(order="F"), m.ravel(order="F")])
        self.L = self.pairs.shape[0]
        self.area = 1000.0
        self.vmax = 20.0
        self.snr = -30.0
        self.xgrid = np.arange(-1000.0, 1000.0 + 1e-9, 10.0)
        self.vgrid = np.arange(-22.0, 22.0 + 1e-9, 1.0)
        self.N = self.Nsc * self.P
        self.w = -2j * np.pi * (self.fc + self.k * self.df) / self.c
        self.T = np.ascontiguousarray(self.tx[self.pairs[:, 1]])
        self.Rx = np.ascontiguousarray(self.rx[self.pairs[:, 0]])
        self.base = np.linalg.norm(self.T - self.Rx, axis=1)
        self.Kz = 4 * self.Nsc
        self.Pz = 4 * self.P
        self.dR = self.c / (self.Kz * self.df)
        self.dnu = 1.0 / (self.Pz * self.Ts)
        self.Rmax = self.c / self.df
        self.numax = 1.0 / self.Ts
        self.lam = 6.2372
        self.gospa_c = 50.0

    def geo(self):
        return (self.T, self.Rx, self.base, self.fc / self.c, self.dR, self.dnu, self.Rmax, self.numax)


def draw_targets(S, kind, rng):
    if kind == "ghost":
        K = 4
        return np.column_stack([S.area * (2 * rng.random((K, 2)) - 1) * 0.9,
                                S.vmax * (2 * rng.random((K, 2)) - 1) * 0.8])
    if kind == "single":
        tg = draw_targets(S, "ghost", rng)
        return tg[:1]
    if kind == "cluster":
        K = 4
        c0 = S.area * (2 * rng.random(2) - 1) * 0.7
        v0 = S.vmax * (2 * rng.random(2) - 1) * 0.6
        r = 40 * np.sqrt(rng.random(K))
        ph = 2 * np.pi * rng.random(K)
        return np.column_stack([c0 + r[:, None] * np.column_stack([np.cos(ph), np.sin(ph)]),
                                v0 + 3 * (2 * rng.random((K, 2)) - 1)])
    raise ValueError(kind)


def atom(S, th, l, deriv=False):
    t = S.T[l]
    r = S.Rx[l]
    px = th[0] + th[2] * S.tp
    py = th[1] + th[3] * S.tp
    dt = np.hypot(px - t[0], py - t[1])
    dr = np.hypot(px - r[0], py - r[1])
    R = dt + dr - S.base[l]
    A = np.exp(S.w[:, None] * R[None, :]) / np.sqrt(S.N)
    if not deriv:
        return A
    gx = (px - t[0]) / dt + (px - r[0]) / dr
    gy = (py - t[1]) / dt + (py - r[1]) / dr
    g = np.stack([gx, gy, gx * S.tp, gy * S.tp])
    dA = A[None, :, :] * (S.w[None, :, None] * g[:, None, :])
    return A, dA


def simulate(S, tg, rng, snr=None, amps=None, return_parts=False):
    snr = S.snr if snr is None else snr
    amp = np.sqrt(S.N * 10 ** (snr / 10))
    W = (rng.standard_normal((S.Nsc, S.P, S.L)) + 1j * rng.standard_normal((S.Nsc, S.P, S.L))) / np.sqrt(2)
    Sig = np.zeros_like(W)
    K = tg.shape[0]
    used = np.zeros((K, S.L), complex)
    for i in range(K):
        for l in range(S.L):
            if amps is None:
                a = amp * (0.5 + rng.random()) * np.exp(2j * np.pi * rng.random())
            else:
                a = amps[i, l]
            used[i, l] = a
            Sig[:, :, l] += a * atom(S, tg[i], l)
    if return_parts:
        return Sig + W, Sig, W, used
    return Sig + W


def rd_complex(S, Y):
    z = np.fft.ifft(np.fft.ifft(Y, n=S.Kz, axis=0), n=S.Pz, axis=1) * (S.Kz * S.Pz)
    return np.moveaxis(z, 2, 0)


def _wrap(F):
    L, Kz, Pz = F.shape
    Fe = np.empty((L, Kz + 1, Pz + 1))
    Fe[:, :Kz, :Pz] = F
    Fe[:, Kz, :Pz] = F[:, 0, :]
    Fe[:, :, Pz] = Fe[:, :, 0]
    return Fe


def rdmaps(S, Y):
    z = rd_complex(S, Y)
    return _wrap((z.real ** 2 + z.imag ** 2) / S.N)


@njit(cache=True, parallel=True)
def fused_nb(F, X, V, T, Rx, base, fc_c, dR, dnu, Rmax, numax):
    n = X.shape[0]
    L = F.shape[0]
    Kz = F.shape[1] - 1
    Pz = F.shape[2] - 1
    out = np.zeros(n)
    for i in prange(n):
        s = 0.0
        for l in range(L):
            dtx = X[i, 0] - T[l, 0]
            dty = X[i, 1] - T[l, 1]
            dt = np.sqrt(dtx * dtx + dty * dty)
            drx = X[i, 0] - Rx[l, 0]
            dry = X[i, 1] - Rx[l, 1]
            dr = np.sqrt(drx * drx + dry * dry)
            R0 = dt + dr - base[l]
            nu = fc_c * (V[i, 0] * (dtx / dt + drx / dr) + V[i, 1] * (dty / dt + dry / dr))
            a = (R0 % Rmax) / dR
            b = (nu % numax) / dnu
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
            s += (1 - fa) * ((1 - fb) * F[l, ia, ib] + fb * F[l, ia, ib + 1]) + \
                 fa * ((1 - fb) * F[l, ia + 1, ib] + fb * F[l, ia + 1, ib + 1])
        out[i] = s
    return out


@njit(cache=True)
def fused1_nb(F, x, y, vx, vy, T, Rx, base, fc_c, dR, dnu, Rmax, numax):
    L = F.shape[0]
    Kz = F.shape[1] - 1
    Pz = F.shape[2] - 1
    s = 0.0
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
        s += (1 - fa) * ((1 - fb) * F[l, ia, ib] + fb * F[l, ia, ib + 1]) + \
             fa * ((1 - fb) * F[l, ia + 1, ib] + fb * F[l, ia + 1, ib + 1])
    return s


def fused(S, F, X, V):
    X = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
    V = np.ascontiguousarray(np.atleast_2d(V), dtype=np.float64)
    return fused_nb(F, X, V, *S.geo())


@njit(cache=True, parallel=True)
def posbound_nb(prof, xg, yg, T, Rx, base, dR, Rmax):
    nx = xg.shape[0]
    ny = yg.shape[0]
    L = prof.shape[0]
    Kz = prof.shape[1] - 1
    U = np.zeros((nx, ny))
    for ix in prange(nx):
        for iy in range(ny):
            s = 0.0
            for l in range(L):
                dt = np.sqrt((xg[ix] - T[l, 0]) ** 2 + (yg[iy] - T[l, 1]) ** 2)
                dr = np.sqrt((xg[ix] - Rx[l, 0]) ** 2 + (yg[iy] - Rx[l, 1]) ** 2)
                a = ((dt + dr - base[l]) % Rmax) / dR
                ia = int(a)
                fa = a - ia
                if ia >= Kz:
                    ia = Kz - 1
                    fa = 1.0
                s += (1 - fa) * prof[l, ia] + fa * prof[l, ia + 1]
            U[ix, iy] = s
    return U


@njit(cache=True, parallel=True)
def vscan_nb(F, xg, yg, vg, mask, T, Rx, base, fc_c, dR, dnu, Rmax, numax, fixed8=True):
    nx = xg.shape[0]
    ny = yg.shape[0]
    nv = vg.shape[0]
    L = F.shape[0]
    Kz = F.shape[1] - 1
    Pz = F.shape[2] - 1
    SH = 1024
    B = np.zeros((nx, ny))
    I = np.zeros((nx, ny), dtype=np.int64)
    for ix in prange(nx):
        row = np.empty((L, Pz))
        i1 = np.empty((L, nv), dtype=np.int64)
        i2 = np.empty((L, nv), dtype=np.int64)
        for iy in range(ny):
            if not mask[ix, iy]:
                B[ix, iy] = -1.0
                continue
            for l in range(L):
                dtx = xg[ix] - T[l, 0]
                dty = yg[iy] - T[l, 1]
                dt = np.sqrt(dtx * dtx + dty * dty)
                drx = xg[ix] - Rx[l, 0]
                dry = yg[iy] - Rx[l, 1]
                dr = np.sqrt(drx * drx + dry * dry)
                a = ((dt + dr - base[l]) % Rmax) / dR
                ia = int(a)
                fa = a - ia
                if ia >= Kz:
                    ia = Kz - 1
                    fa = 1.0
                for j in range(Pz):
                    row[l, j] = (1 - fa) * F[l, ia, j] + fa * F[l, ia + 1, j]
                bx = fc_c * (dtx / dt + drx / dr) / dnu
                by = fc_c * (dty / dt + dry / dr) / dnu
                for q in range(nv):
                    i1[l, q] = int(((vg[q] * bx) % Pz) * SH + 0.5)
                    i2[l, q] = int(((vg[q] * by) % Pz) * SH + 0.5)
            best = -1.0
            ibest = 0
            for a1 in range(nv):
                for a2 in range(nv):
                    s = 0.0
                    if fixed8 and L == 8 and Pz == 256:


                        for l in range(8):
                            s += row[l, ((i1[l, a1] + i2[l, a2] + 512) >> 10) & 255]
                    else:
                        for l in range(L):
                            s += row[l, ((i1[l, a1] + i2[l, a2] + SH // 2) // SH) % Pz]
                    if s > best:
                        best = s
                        ibest = a1 * nv + a2
            B[ix, iy] = best
            I[ix, iy] = ibest
    return B, I


def regional_max(U):
    P = np.pad(U, 1, mode="constant", constant_values=-np.inf)
    c = P[1:-1, 1:-1]
    m = np.ones(U.shape, bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            m &= c >= P[1 + dx:P.shape[0] - 1 + dx, 1 + dy:P.shape[1] - 1 + dy]
    return m


def scan_candidates(S, F, n, vgrid=None, prune=False):
    xg = S.xgrid
    vg = S.vgrid if vgrid is None else vgrid
    mask = np.ones((xg.size, xg.size), bool)
    if prune:
        T, Rx, base, fc_c, dR, dnu, Rmax, numax = S.geo()
        U = posbound_nb(F.max(axis=2), xg, xg, T, Rx, base, dR, Rmax)
        m0 = U >= np.partition(U.ravel(), -64)[-64]
        B0, _ = vscan_nb(F, xg, xg, vg, m0, *S.geo())
        mask = U >= 0.8 * B0.max()
    B, I = vscan_nb(F, xg, xg, vg, mask, *S.geo())
    idx = np.argwhere(regional_max(B) & mask)
    o = np.argsort(-B[idx[:, 0], idx[:, 1]], kind="stable")[:n]
    out = np.empty((o.size, 4))
    for j, q in enumerate(o):
        ix, iy = idx[q]
        a1, a2 = divmod(I[ix, iy], vg.size)
        out[j] = (xg[ix], xg[iy], vg[a1], vg[a2])
    return out


def _polish(S, F, th, maxfev=400):
    g = S.geo()
    obj = lambda z: -fused1_nb(F, z[0], z[1], z[2], z[3], *g)
    r = minimize(obj, th, method="Nelder-Mead",
                 options={"xatol": 1e-3, "fatol": 1e-4, "maxfev": maxfev, "maxiter": 800})
    return r.x, -r.fun


@njit(cache=True)
def vplane_nb(F, x, y, vg, T, Rx, base, fc_c, dR, dnu, Rmax, numax):
    nv = vg.shape[0]
    L = F.shape[0]
    Kz = F.shape[1] - 1
    Pz = F.shape[2] - 1
    SH = 1024
    out = np.zeros((nv, nv))
    row = np.empty(Pz)
    i1 = np.empty(nv, dtype=np.int64)
    i2 = np.empty(nv, dtype=np.int64)
    for l in range(L):
        dtx = x - T[l, 0]
        dty = y - T[l, 1]
        dt = np.sqrt(dtx * dtx + dty * dty)
        drx = x - Rx[l, 0]
        dry = y - Rx[l, 1]
        dr = np.sqrt(drx * drx + dry * dry)
        a = ((dt + dr - base[l]) % Rmax) / dR
        ia = int(a)
        fa = a - ia
        if ia >= Kz:
            ia = Kz - 1
            fa = 1.0
        for j in range(Pz):
            row[j] = (1 - fa) * F[l, ia, j] + fa * F[l, ia + 1, j]
        bx = fc_c * (dtx / dt + drx / dr) / dnu
        by = fc_c * (dty / dt + dry / dr) / dnu
        for q in range(nv):
            i1[q] = int(((vg[q] * bx) % Pz) * SH + 0.5)
            i2[q] = int(((vg[q] * by) % Pz) * SH + 0.5)
        for a1 in range(nv):
            for a2 in range(nv):
                out[a1, a2] += row[((i1[a1] + i2[a2] + SH // 2) // SH) % Pz]
    return out


def pooled_maps(S, F):
    from scipy.ndimage import maximum_filter
    hx = np.hypot(S.xgrid[1] - S.xgrid[0], S.xgrid[1] - S.xgrid[0]) / 2
    hv = np.hypot(S.vgrid[1] - S.vgrid[0], S.vgrid[1] - S.vgrid[0]) / 2
    X, Yg = np.meshgrid(S.xgrid[::10], S.xgrid[::10], indexing="ij")
    P = np.column_stack([X.ravel(), Yg.ravel()])
    dmin = lambda Q: np.sqrt(((P[:, None, :] - Q[None]) ** 2).sum(-1)).min()
    du = hx / dmin(S.tx) + hx / dmin(S.rx)
    vm = np.abs(S.vgrid).max() * np.sqrt(2)
    wr = int(np.ceil(2 * hx / S.dR)) + 1
    wd = int(np.ceil((2 * hv + du * vm) * S.fc / S.c / S.dnu + 0.5)) + 1
    return _wrap(maximum_filter(F[:, :-1, :-1], size=(1, 2 * wr + 1, 2 * wd + 1), mode="wrap"))


_SUB = np.array([[i, j, k, m] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) for m in (-1, 0, 1)], float) / 3


def best_atom_bnb(S, F, max_polish=20000, verbose=False):
    g = S.geo()
    xg, vg = S.xgrid, S.vgrid
    dx, dv = xg[1] - xg[0], vg[1] - vg[0]
    Fp = pooled_maps(S, F)
    B, _ = vscan_nb(Fp, xg, xg, vg, np.ones((xg.size, xg.size), bool), *g)
    order = np.argsort(-B.ravel(), kind="stable")
    sub = _SUB * np.array([dx, dx, dv, dv])
    best, bth = -np.inf, None
    found = np.zeros((0, 4))
    npol = 0
    for q in order:
        ix, iy = divmod(int(q), xg.size)
        if B[ix, iy] <= best or npol >= max_polish:
            break
        plane = vplane_nb(Fp, xg[ix], xg[iy], vg, *g)
        cells = np.argwhere(plane > best)
        cells = cells[np.argsort(-plane[cells[:, 0], cells[:, 1]], kind="stable")]
        for a1, a2 in cells:
            if plane[a1, a2] <= best:
                break
            c = np.array([xg[ix], xg[iy], vg[a1], vg[a2]])
            if found.shape[0]:
                d = np.abs(found - c)
                if np.any((d[:, 0] <= dx) & (d[:, 1] <= dx) & (d[:, 2] <= dv) & (d[:, 3] <= dv)):
                    continue
            pts = c + sub
            v0 = fused_nb(F, np.ascontiguousarray(pts[:, :2]), np.ascontiguousarray(pts[:, 2:]), *g)
            th, val = _polish(S, F, pts[int(np.argmax(v0))], 200)
            npol += 1
            found = np.vstack([found, th])
            if val > best:
                best, bth = val, th
    if verbose:
        print("  branch and bound: %d cells maximised, largest bound %.1f, maximum %.1f" % (npol, B.max(), best))
    return bth, best


@njit(cache=True, parallel=True)
def vscan2_nb(F, Fp, xg, yg, vg, tau, T, Rx, base, fc_c, dR, dnu, Rmax, numax):
    nx = xg.shape[0]
    ny = yg.shape[0]
    nv = vg.shape[0]
    L = F.shape[0]
    Kz = F.shape[1] - 1
    Pz = F.shape[2] - 1
    SH = 1024
    qx = (xg[1] - xg[0]) / 4
    qy = (yg[1] - yg[0]) / 4
    qv = (vg[1] - vg[0]) / 4
    B = np.zeros((nx, ny))
    A = np.zeros((nx, ny, 4))
    NR = np.zeros((nx, ny), dtype=np.int64)
    for ix in prange(nx):
        rowp = np.empty((L, Pz))
        rows = np.empty((4, L, Pz))
        bxs = np.empty((4, L))
        bys = np.empty((4, L))
        i1 = np.empty((L, nv), dtype=np.int64)
        i2 = np.empty((L, nv), dtype=np.int64)
        for iy in range(ny):
            for l in range(L):
                dtx = xg[ix] - T[l, 0]
                dty = yg[iy] - T[l, 1]
                dt = np.sqrt(dtx * dtx + dty * dty)
                drx = xg[ix] - Rx[l, 0]
                dry = yg[iy] - Rx[l, 1]
                dr = np.sqrt(drx * drx + dry * dry)
                a = ((dt + dr - base[l]) % Rmax) / dR
                ia = int(a)
                fa = a - ia
                if ia >= Kz:
                    ia = Kz - 1
                    fa = 1.0
                for j in range(Pz):
                    rowp[l, j] = (1 - fa) * Fp[l, ia, j] + fa * Fp[l, ia + 1, j]
                bx = fc_c * (dtx / dt + drx / dr) / dnu
                by = fc_c * (dty / dt + dry / dr) / dnu
                for q in range(nv):
                    i1[l, q] = int(((vg[q] * bx) % Pz) * SH + 0.5)
                    i2[l, q] = int(((vg[q] * by) % Pz) * SH + 0.5)
            have = False
            best = -1.0
            p0 = 0.0
            p1 = 0.0
            p2 = 0.0
            p3 = 0.0
            nr = 0
            for a1 in range(nv):
                for a2 in range(nv):
                    sp = 0.0
                    for l in range(L):
                        sp += rowp[l, ((i1[l, a1] + i2[l, a2] + SH // 2) // SH) % Pz]
                    if sp <= tau:
                        continue
                    nr += 1
                    if not have:
                        for s in range(4):
                            xs = xg[ix] + (2 * (s // 2) - 1) * qx
                            ys = yg[iy] + (2 * (s % 2) - 1) * qy
                            for l in range(L):
                                dtx = xs - T[l, 0]
                                dty = ys - T[l, 1]
                                dt = np.sqrt(dtx * dtx + dty * dty)
                                drx = xs - Rx[l, 0]
                                dry = ys - Rx[l, 1]
                                dr = np.sqrt(drx * drx + dry * dry)
                                a = ((dt + dr - base[l]) % Rmax) / dR
                                ia = int(a)
                                fa = a - ia
                                if ia >= Kz:
                                    ia = Kz - 1
                                    fa = 1.0
                                for j in range(Pz):
                                    rows[s, l, j] = (1 - fa) * F[l, ia, j] + fa * F[l, ia + 1, j]
                                bxs[s, l] = fc_c * (dtx / dt + drx / dr) / dnu
                                bys[s, l] = fc_c * (dty / dt + dry / dr) / dnu
                        have = True
                    for s in range(4):
                        for t in range(4):
                            vx = vg[a1] + (2 * (t // 2) - 1) * qv
                            vy = vg[a2] + (2 * (t % 2) - 1) * qv
                            val = 0.0
                            for l in range(L):
                                jb = int(((vx * bxs[s, l] + vy * bys[s, l]) % Pz) + 0.5)
                                if jb >= Pz:
                                    jb -= Pz
                                val += rows[s, l, jb]
                            if val > best:
                                best = val
                                p0 = xg[ix] + (2 * (s // 2) - 1) * qx
                                p1 = yg[iy] + (2 * (s % 2) - 1) * qy
                                p2 = vx
                                p3 = vy
            B[ix, iy] = best
            A[ix, iy, 0] = p0
            A[ix, iy, 1] = p1
            A[ix, iy, 2] = p2
            A[ix, iy, 3] = p3
            NR[ix, iy] = nr
    return B, A, NR


FINE_FLOOR = 40.0


def best_atom_fine(S, F, nCand=20, floor=None, verbose=False):
    g = S.geo()
    xg, vg = S.xgrid, S.vgrid
    dx, dv = xg[1] - xg[0], vg[1] - vg[0]
    floor = FINE_FLOOR if floor is None else floor
    B0, I0 = vscan_nb(F, xg, xg, vg, np.ones((xg.size, xg.size), bool), *g)
    c0 = float(B0.max())
    B, A, NR = vscan2_nb(F, pooled_maps(S, F), xg, xg, vg, max(c0, floor), *g)
    pts, vals = [], []
    idx = np.argwhere(regional_max(B0))
    for q in np.argsort(-B0[idx[:, 0], idx[:, 1]], kind="stable")[:nCand]:
        ix, iy = idx[q]
        a1, a2 = divmod(I0[ix, iy], vg.size)
        pts.append((xg[ix], xg[iy], vg[a1], vg[a2]))
        vals.append(B0[ix, iy])
    for q in np.argsort(-B.ravel(), kind="stable")[:20 * nCand]:
        ix, iy = divmod(int(q), xg.size)
        if B[ix, iy] <= 0:
            break
        pts.append(tuple(A[ix, iy]))
        vals.append(B[ix, iy])
    pts, vals = np.array(pts), np.array(vals)
    keep = []
    for j in np.argsort(-vals, kind="stable"):
        d = np.abs(pts[keep] - pts[j]) if keep else np.zeros((0, 4))
        if not np.any((d[:, 0] <= dx) & (d[:, 1] <= dx) & (d[:, 2] <= dv) & (d[:, 3] <= dv)):
            keep.append(j)
        if len(keep) >= nCand:
            break
    best, bth = -np.inf, None
    for j in keep:
        th, val = _polish(S, F, pts[j], 200)
        if val > best:
            best, bth = val, th
    if verbose:
        print("  fine search: lattice maximum %.1f, cells read on the half-spacing lattice %d (%.2f %% of all), "
              "best value read %.1f, after polishing %.1f" % (c0, NR.sum(), 100.0 * NR.sum() / (xg.size ** 2 * vg.size ** 2), max(B.max(), c0), best))
    return bth, best


def best_atom(S, F, nCand=20, scan=False):
    xg = S.xgrid
    if isinstance(scan, str):
        if scan == "bnb":
            return best_atom_bnb(S, F)
        if scan == "fine":
            return best_atom_fine(S, F, nCand)
        raise ValueError("unknown search " + scan)
    if scan:
        cand = scan_candidates(S, F, min(nCand, 10), prune=True)
        best = (-np.inf, None)
        for th0 in cand:
            th, val = _polish(S, F, th0, 200)
            if val > best[0]:
                best = (val, th)
        return best[1], best[0]
    prof = F.max(axis=2)
    T, Rx, base, fc_c, dR, dnu, Rmax, numax = S.geo()
    U = posbound_nb(prof, xg, xg, T, Rx, base, dR, Rmax)
    idx = np.argwhere(regional_max(U))
    o = np.argsort(-U[idx[:, 0], idx[:, 1]], kind="stable")[:nCand]
    vx, vy = np.meshgrid(S.vgrid, S.vgrid, indexing="ij")
    Vg = np.column_stack([vx.ravel(order="F"), vy.ravel(order="F")])
    val, th = -np.inf, None
    for q in o:
        x = np.array([xg[idx[q, 0]], xg[idx[q, 1]]])
        Fv = fused_nb(F, np.repeat(x[None, :], Vg.shape[0], 0), Vg, *S.geo())
        j = int(np.argmax(Fv))
        if Fv[j] > val:
            val, th = Fv[j], np.r_[x, Vg[j]]
    return _polish(S, F, th)


def dictionary(S, th, deriv=False):
    K = th.shape[0]
    Phi = np.empty((S.L, S.N, K), complex)
    dPhi = np.empty((S.L, S.N, K, 4), complex) if deriv else None
    for l in range(S.L):
        for i in range(K):
            if deriv:
                A, dA = atom(S, th[i], l, True)
                Phi[l, :, i] = A.ravel()
                dPhi[l, :, i, :] = dA.reshape(4, -1).T
            else:
                Phi[l, :, i] = atom(S, th[i], l).ravel()
    return (Phi, dPhi) if deriv else Phi


def ls_fit(S, Y, th, ridge=1e-10):
    K = th.shape[0]
    Phi = dictionary(S, th)
    a = np.zeros((S.L, K), complex)
    G = np.zeros((S.L, K, K), complex)
    R = np.empty_like(Y)
    for l in range(S.L):
        y = Y[:, :, l].ravel()
        G[l] = Phi[l].conj().T @ Phi[l]
        a[l] = np.linalg.solve(G[l] + ridge * np.eye(K), Phi[l].conj().T @ y)
        R[:, :, l] = (y - Phi[l] @ a[l]).reshape(S.Nsc, S.P)
    return a, R, G, Phi


def group_lasso(S, Y, th, lam, iters=300):
    K = th.shape[0]
    Phi = dictionary(S, th)
    G = np.einsum("lni,lnj->lij", Phi.conj(), Phi)
    b = np.einsum("lni,nl->li", Phi.conj(), Y.reshape(S.N, S.L))
    Lip = max(np.linalg.eigvalsh(G[l]).max() for l in range(S.L))
    a = np.zeros((S.L, K), complex)
    z = a.copy()
    tk = 1.0
    for _ in range(iters):
        g = np.einsum("lij,lj->li", G, z) - b
        u = z - g / Lip
        nrm = np.linalg.norm(u, axis=0)
        an = u * np.maximum(0.0, 1 - (lam / Lip) / np.maximum(nrm, np.finfo(float).eps))
        tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        z = an + (tk - 1) / tn * (an - a)
        a, tk = an, tn
    return a, Phi


def residual(S, Y, Phi, a):
    R = Y.reshape(S.N, S.L) - np.einsum("lni,li->nl", Phi, a)
    return R.reshape(S.Nsc, S.P, S.L)


def vp_normal(S, Y, th, project=None):
    K = th.shape[0]
    Phi, dPhi = dictionary(S, th, True)
    H = np.zeros((4 * K, 4 * K))
    g = np.zeros(4 * K)
    cost = 0.0
    for l in range(S.L):
        y = Y[:, :, l].ravel()
        P = Phi[l]
        if project is not None:
            P = project(l, P)
        G = P.conj().T @ P + 1e-10 * np.eye(K)
        a = np.linalg.solve(G, P.conj().T @ y)
        r = y - P @ a
        cost += np.vdot(r, r).real
        D = (dPhi[l] * a[None, :, None]).reshape(S.N, 4 * K)
        if project is not None:
            D = project(l, D)
        J = -(D - P @ np.linalg.solve(G, P.conj().T @ D))
        H += (J.conj().T @ J).real
        g += (J.conj().T @ r).real
    return cost, H, g


def vp_cost(S, Y, th):
    K = th.shape[0]
    Phi = dictionary(S, th)
    cost = 0.0
    for l in range(S.L):
        y = Y[:, :, l].ravel()
        P = Phi[l]
        G = P.conj().T @ P + 1e-10 * np.eye(K)
        a = np.linalg.solve(G, P.conj().T @ y)
        cost += (np.vdot(y, y) - np.vdot(P.conj().T @ y, a)).real
    return cost


def slide(S, Y, th, prior=None, maxit=30, tol=1e-3, normal=vp_normal):
    th = np.array(th, float)
    K = th.shape[0]
    if K == 0:
        return th, np.zeros((0, 0))

    def total(th):
        c, H, g = normal(S, Y, th)
        f = 0.5 * c
        if prior is not None:
            d = (th - prior[0]).ravel()
            f += 0.5 * d @ prior[1] @ d
            H = H + prior[1]
            g = g + prior[1] @ d
        return f, H, g

    f, H, g = total(th)
    mu = 1e-3
    for _ in range(maxit):
        dg = np.diag(H).copy()
        dg[dg <= 0] = 1.0
        ok = False
        for _try in range(8):
            try:
                step = -np.linalg.solve(H + mu * np.diag(dg), g)
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            thn = th + step.reshape(K, 4)
            fn, Hn, gn = total(thn)
            if fn < f:
                ok = True
                break
            mu *= 10
        if not ok:
            break
        small = np.max(np.abs(step.reshape(K, 4)) / np.array([1.0, 1.0, 0.1, 0.1])) < tol or (f - fn) < 1e-10 * max(f, 1.0)
        th, f, H, g = thn, fn, Hn, gn
        mu = max(mu / 5, 1e-9)
        if small:
            break
    return th, H


def nms(est, rad, vrad=2.0):
    keep = np.ones(est.shape[0], bool)
    for i in range(est.shape[0]):
        for j in range(i + 1, est.shape[0]):
            if keep[j] and np.linalg.norm(est[i, :2] - est[j, :2]) < rad and \
                    np.linalg.norm(est[i, 2:] - est[j, 2:]) < vrad:
                keep[j] = False
    return est[keep]


def sfw_group(S, Y, lam=None, maxit=8, scan=False):
    lam = S.lam if lam is None else lam
    est = np.zeros((0, 4))
    R = Y
    trace = []
    for _ in range(maxit):
        th, f = best_atom(S, rdmaps(S, R), 20, scan)
        trace.append(np.r_[th, np.sqrt(f)])
        if np.sqrt(f) <= lam:
            break
        est = np.vstack([est, th])
        a, _ = group_lasso(S, Y, est, lam)
        est = est[np.linalg.norm(a, axis=0) > 0]
        if est.shape[0] == 0:
            break
        est, _ = slide(S, Y, est)
        est = nms(est, 5.0)
        a, Phi = group_lasso(S, Y, est, lam)
        keep = np.linalg.norm(a, axis=0) > 0
        est, a, Phi = est[keep], a[:, keep], Phi[:, :, keep]
        R = residual(S, Y, Phi, a)
    return est, np.array(trace)


def sfw_ls(S, Y, lam=None, maxit=8, scan=False):
    lam = S.lam if lam is None else lam
    est = np.zeros((0, 4))
    R = Y
    trace = []
    for _ in range(maxit):
        th, f = best_atom(S, rdmaps(S, R), 20, scan)
        trace.append(np.r_[th, np.sqrt(f)])
        if np.sqrt(f) <= lam:
            break
        old = est.copy()
        est = np.vstack([est, th])
        est, _ = slide(S, Y, est)
        est = nms(est, 5.0)
        _, R, _, _ = ls_fit(S, Y, est)
        if est.shape == old.shape and np.allclose(est, old):
            break
    return est, np.array(trace)


def pivot_maps(S, Y, th, eps=0.05):
    if th.shape[0] == 0:
        return rdmaps(S, Y), None
    a, R, G, Phi = ls_fit(S, Y, th)
    num = rd_complex(S, R)
    num = (num.real ** 2 + num.imag ** 2) / S.N
    K = th.shape[0]
    zA = np.empty((K, S.L, S.Kz, S.Pz), complex)
    for i in range(K):
        zA[i] = rd_complex(S, Phi[:, :, i].T.reshape(S.Nsc, S.P, S.L))
    den = np.ones((S.L, S.Kz, S.Pz))
    for l in range(S.L):
        Gi = np.linalg.inv(G[l] + 1e-10 * np.eye(K))
        c = zA[:, l].reshape(K, -1).conj() / np.sqrt(S.N)
        den[l] = 1.0 - np.einsum("in,ij,jn->n", c.conj(), Gi, c).real.reshape(S.Kz, S.Pz)
    Fq = np.where(den > eps, num / np.maximum(den, eps), 0.0)
    return _wrap(Fq), (a, R, G, Phi)


def pivot_exact(S, th_new, fit, eps=0.05):
    a, R, G, Phi = fit
    K = Phi.shape[2]
    q = 0.0
    for l in range(S.L):
        v = atom(S, th_new, l).ravel()
        c = Phi[l].conj().T @ v
        den = 1.0 - np.vdot(c, np.linalg.solve(G[l] + 1e-10 * np.eye(K), c)).real
        if den > eps:
            q += abs(np.vdot(v, R[:, :, l].ravel())) ** 2 / den
    return q


def loo_stat(S, Y, th):
    a, R, G, Phi = ls_fit(S, Y, th)
    K = th.shape[0]
    q = np.zeros(K)
    for l in range(S.L):
        Gi = np.linalg.inv(G[l] + 1e-10 * np.eye(K))
        q += np.abs(a[l]) ** 2 / np.real(np.diag(Gi))
    return q


EXACT_TO_LATTICE = 0.95
_SPLIT_OFFS = np.array([[10, 0, 0, 0], [-10, 0, 0, 0], [0, 10, 0, 0], [0, -10, 0, 0],
                        [0, 0, .7, 0], [0, 0, -.7, 0], [0, 0, 0, .7], [0, 0, 0, -.7],
                        [7, 7, .5, .5], [-7, -7, -.5, -.5], [7, -7, .5, -.5], [-7, 7, -.5, .5],
                        [7, 7, -.5, -.5], [-7, -7, .5, .5], [7, -7, -.5, .5], [-7, 7, .5, -.5]], float)


@njit(cache=True)
def _pivot_exact_nb(th, Rres, PhiH, Ginv, tp, f0, df, c, T, Rx, base, eps):
    L, Nsc, P = Rres.shape
    K = PhiH.shape[1]
    N = Nsc * P
    q = 0.0
    cv = np.empty(K, dtype=np.complex128)
    for l in range(L):
        num = 0j
        for i in range(K):
            cv[i] = 0j
        for p in range(P):
            px = th[0] + th[2] * tp[p]
            py = th[1] + th[3] * tp[p]
            R = np.sqrt((px - T[l, 0]) ** 2 + (py - T[l, 1]) ** 2) + \
                np.sqrt((px - Rx[l, 0]) ** 2 + (py - Rx[l, 1]) ** 2) - base[l]
            ph = -2 * np.pi * f0 * R / c
            dph = -2 * np.pi * df * R / c
            z = complex(np.cos(ph), np.sin(ph))
            dz = complex(np.cos(dph), np.sin(dph))
            for k in range(Nsc):
                num += z.conjugate() * Rres[l, k, p]
                for i in range(K):
                    cv[i] += PhiH[l, i, k, p] * z
                z *= dz
        quad = 0.0
        for i in range(K):
            for j in range(K):
                quad += (cv[i].conjugate() * Ginv[l, i, j] * cv[j]).real
        den = 1.0 - quad / N
        if den > eps:
            q += (num.real ** 2 + num.imag ** 2) / N / den
    return q


def pivot_prep(S, fit):
    a, R, G, Phi = fit
    K = Phi.shape[2]
    Rres = np.ascontiguousarray(np.moveaxis(R, 2, 0))
    PhiH = np.ascontiguousarray(Phi.conj().reshape(S.L, S.Nsc, S.P, K).transpose(0, 3, 1, 2))
    Ginv = np.ascontiguousarray(np.linalg.inv(G + 1e-10 * np.eye(K)[None]))
    return Rres, PhiH, Ginv


def pivot_exact_fast(S, th, prep, eps=0.02):
    return _pivot_exact_nb(np.asarray(th, float), prep[0], prep[1], prep[2], S.tp,
                           S.fc + S.k[0] * S.df, S.df, S.c, S.T, S.Rx, S.base, eps)


def split_search(S, est, fit, eps=0.02, nstart=1):
    prep = pivot_prep(S, fit)
    best_q, best_th = -np.inf, None
    for i in range(est.shape[0]):
        starts = est[i] + _SPLIT_OFFS
        q0 = np.array([pivot_exact_fast(S, s, prep, eps) for s in starts])
        for j in np.argsort(-q0)[:nstart]:
            r = minimize(lambda z: -pivot_exact_fast(S, z, prep, eps), starts[j], method="Nelder-Mead",
                         options={"xatol": 1e-2, "fatol": 1e-3, "maxfev": 100})
            if -r.fun > best_q:
                best_q, best_th = -r.fun, r.x
    return best_th, best_q


def pivot_fw(S, Y, lam=None, maxit=10, scan=False, eps=0.05, verbose=False, split=False):
    lam = S.lam if lam is None else lam
    est = np.zeros((0, 4))
    trace = []
    for it in range(maxit):
        F, fit = pivot_maps(S, Y, est, eps)


        th, f = best_atom(S, F, 20, scan)
        cands = [(th, f)]
        if split and est.shape[0]:
            th2, q2 = split_search(S, est, fit)

            cands.append((th2, EXACT_TO_LATTICE * q2))
        cands.sort(key=lambda c: -c[1])
        th, f = cands[0]
        trace.append(np.r_[th, np.sqrt(max(f, 0.0))])
        if verbose:
            for c in cands:
                print("  it", it, "cand", np.round(c[0], 2), "sqrt(Q)=%.3f" % np.sqrt(max(c[1], 0)))
        cands = [c for c in cands if np.sqrt(max(c[1], 0.0)) > lam]
        if not cands:
            break
        new, _ = slide(S, Y, np.vstack([est, cands[0][0]]))
        if len(cands) == 2:
            alt, _ = slide(S, Y, np.vstack([est, cands[1][0]]))
            c0, c1 = vp_cost(S, Y, new), vp_cost(S, Y, alt)
            if verbose:
                print("    look-ahead: residual first %.2f, second %.2f" % (c0, c1))
            if c1 < c0:
                new = alt
        dropped_new = False
        while new.shape[0] > 0:
            q = loo_stat(S, Y, new)
            j = int(np.argmin(q))
            if np.sqrt(q[j]) > lam:
                break
            if verbose:
                print("    drop", j, "sqrt(Q_loo)=%.3f" % np.sqrt(q[j]))
            dropped_new = dropped_new or (j == new.shape[0] - 1)
            new = np.delete(new, j, 0)
            if new.shape[0]:
                new, _ = slide(S, Y, new)
        same = new.shape == est.shape and np.allclose(new, est, atol=1e-3)
        est = new
        if dropped_new and same:
            break
    return est, np.array(trace)


def gospa(tg, est, c=50.0):
    n, m = tg.shape[0], est.shape[0]
    if m == 0:
        return np.sqrt(n * c * c / 2), n, 0
    if n == 0:
        return np.sqrt(m * c * c / 2), 0, m
    d2 = np.minimum(((tg[:, None, :2] - est[None, :, :2]) ** 2).sum(-1), c * c)
    r, q = linear_sum_assignment(d2)
    ok = d2[r, q] < c * c
    k = int(ok.sum())
    return np.sqrt(d2[r, q][ok].sum() + (n + m - 2 * k) * c * c / 2), n - k, m - k


def match_strict(tg, est, tolx=5.0, tolv=0.5):
    if est.shape[0] == 0:
        return 0
    dx = np.linalg.norm(tg[:, None, :2] - est[None, :, :2], axis=-1)
    dv = np.linalg.norm(tg[:, None, 2:] - est[None, :, 2:], axis=-1)
    ok = (dx < tolx) & (dv < tolv)
    r, q = linear_sum_assignment(np.where(ok, dx / tolx + dv / tolv, 1e3))
    return int(ok[r, q].sum())
