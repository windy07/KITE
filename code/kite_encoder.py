import math

import numpy as np
from numba import njit, prange

DT = 0.5
A0, DA, NCH = -3.6, 0.4, 19
ACC = A0 + DA * np.arange(NCH)
STEP = 4.0


class Kernels:

    def __init__(self, path):
        from scipy.special import i0e
        z = np.load(path, allow_pickle=False)
        p = np.arange(65536) / 256.0
        self.scale = {}
        for F in (1, 2, 4, 8):
            en = z["en%d" % F]
            s = 2 * np.sqrt(np.outer(en, p))
            lut = np.minimum(i0e(s) * np.exp(np.minimum(s - en[:, None], 69.0)), 1e30).astype(np.float32)
            m, a, b = z["m%d" % F], z["a%d" % F], z["b%d" % F]
            self.scale[F] = dict(tau=np.asarray(z["tau%d" % F], float), om=np.deg2rad(z["om%d" % F]), lut=lut, k0=np.float32(m[0]),
                                 hd=(m[1:, None] * a / np.array([1.0, 2.0, 2.0])).astype(np.float32), hv=(b / np.array([1.0, 2.0, 2.0, 2.0])).astype(np.float32))


@njit(cache=True, parallel=True, fastmath=True)
def layer1(Q, lut, k0, hd, hv, out):
    L, nR, nD = Q.shape
    nE = lut.shape[0]
    for l in prange(L):
        S = np.empty((nR, nD), np.float32)
        S[:] = k0
        A = np.empty((nR, nD + 6), np.float32)
        B = np.empty((nR + 4, nD), np.float32)
        for e in range(nE):
            tab = lut[e]
            h0, h1, h2, h3 = hv[e, 0], hv[e, 1], hv[e, 2], hv[e, 3]
            g0, g1, g2 = hd[e, 0], hd[e, 1], hd[e, 2]
            for i in range(nR):
                a = A[i]
                for j in range(nD):
                    a[j + 3] = tab[Q[l, i, j]]
                for j in range(3):
                    a[j] = a[nD + j]
                    a[nD + 3 + j] = a[3 + j]
                b = B[i + 2]
                for j in range(nD):
                    b[j] = h0 * a[j + 3] + h1 * (a[j + 2] + a[j + 4]) + h2 * (a[j + 1] + a[j + 5]) + h3 * (a[j] + a[j + 6])
            for j in range(nD):
                B[0, j], B[1, j] = B[nR, j], B[nR + 1, j]
                B[nR + 2, j], B[nR + 3, j] = B[2, j], B[3, j]
            for i in range(nR):
                s, b0, b1, b2, b3, b4 = S[i], B[i + 2], B[i + 1], B[i + 3], B[i], B[i + 4]
                for j in range(nD):
                    s[j] += g0 * b0[j] + g1 * (b1[j] + b2[j]) + g2 * (b3[j] + b4[j])
        for j0 in range(0, nD, 16):
            for i in range(nR):
                for j in range(j0, j0 + 16):
                    out[l, j, i] = math.log(S[i, j])


@njit(cache=True, parallel=True, fastmath=True)
def walk1(Phi, rows, tau, fc_c, dR, dnu):
    L, nD, nR = Phi.shape[1:]
    M = np.empty((L, nR, nD), np.float32)
    for l in prange(L):
        T = np.empty((nD, nR), np.float32)
        for j in range(nD):
            ub = (j if j < nD // 2 else j - nD) * dnu / fc_c
            row = T[j]
            row[:] = 0.0
            for f in range(rows.size):
                di = int(math.floor(ub * tau[f] / dR + 0.5)) % nR
                src = Phi[rows[f], l, j]
                n1 = nR - di
                for i in range(n1):
                    row[i] += src[i + di]
                for i in range(n1, nR):
                    row[i] += src[i + di - nR]
        for i0 in range(0, nR, 32):
            for j in range(nD):
                for i in range(i0, i0 + 32):
                    M[l, i, j] = T[j, i]
    return M


@njit(cache=True, parallel=True, fastmath=True)
def walk(Phi, rows, tau, acc, fc_c, dR, dnu, M):
    L, nD, nR = Phi.shape[1:]
    F, C = rows.size, acc.size
    for l in prange(L):
        T = np.empty((C, nD, nR), np.int8)
        row = np.empty(nR, np.float32)
        for c in range(C):
            for j in range(nD):
                ub = (j if j < nD // 2 else j - nD) * dnu / fc_c
                row[:] = 0.0
                for f in range(F):
                    dj = int(math.floor(acc[c] * tau[f] * fc_c / dnu + 0.5))
                    di = int(math.floor((ub * tau[f] + 0.5 * acc[c] * tau[f] ** 2) / dR + 0.5)) % nR
                    src = Phi[rows[f], l, (j + dj) & (nD - 1)]
                    n1 = nR - di
                    for i in range(n1):
                        row[i] += src[i + di]
                    for i in range(n1, nR):
                        row[i] += src[i + di - nR]
                t = T[c, j]
                for i in range(nR):
                    t[i] = np.int8(min(max(row[i] * np.float32(STEP), np.float32(-127.0)), np.float32(127.0)))
        for i0 in range(0, nR, 32):
            for j in range(nD):
                for c in range(C):
                    t = T[c, j]
                    for i in range(i0, i0 + 32):
                        M[l, i, j, c] = t[i]


@njit(cache=True)
def _shrink(R, n):
    t = np.sort(R[:n, 5].copy())[n // 2]
    above = 0
    for q in range(n):
        above += R[q, 5] > t
    m = 0
    for q in range(n):
        if R[q, 5] > t or (above < n // 8 and R[q, 5] == t and m < 3 * n // 4):
            R[m] = R[q]
            m += 1
    return m, t


@njit(cache=True, parallel=True, fastmath=True)
def lift(M1, M, two, xg, vg, hb, om, thr1, thr2, a0, da, cap, T, Rx, base, fc_c, dR, dnu):
    nx, nv, nw = xg.size, vg.size, om.size
    C = M.shape[3]
    q2 = int(math.ceil(thr2 * STEP))
    cnt, seen, over = np.zeros(nx, np.int64), np.zeros(nx, np.int64), np.zeros(nx, np.int64)
    rows = np.empty((nx, cap, 6), np.float32)
    for ix in prange(nx):
        i1, i2 = np.empty((8, nv), np.int32), np.empty((8, nv), np.int32)
        row = np.empty((8, 256), np.float32)
        gx, gy, hxx, hxy, hyy = np.empty(8), np.empty(8), np.empty(8), np.empty(8), np.empty(8)
        ii = np.empty(8, np.int64)
        sm = np.empty(nw, np.int64)
        n, m, tot, lim = 0, 0, 0, -1e9
        for iy in range(nx):
            x, y = xg[ix], xg[iy]
            for l in range(8):
                ax, ay = x - T[l, 0], y - T[l, 1]
                dt = math.sqrt(ax * ax + ay * ay)
                bx, by = x - Rx[l, 0], y - Rx[l, 1]
                dr = math.sqrt(bx * bx + by * by)
                ax, ay, bx, by = ax / dt, ay / dt, bx / dr, by / dr
                gx[l], gy[l] = ax + bx, ay + by
                hxx[l] = (1 - ax * ax) / dt + (1 - bx * bx) / dr
                hxy[l] = -ax * ay / dt - bx * by / dr
                hyy[l] = (1 - ay * ay) / dt + (1 - by * by) / dr
                ii[l] = int(math.floor((dt + dr - base[l]) / dR + 0.5)) & 1023
                for j in range(256):
                    row[l, j] = M1[l, ii[l], j]
                f1, f2 = gx[l] * fc_c / dnu * 1024.0, gy[l] * fc_c / dnu * 1024.0
                for a in range(nv):
                    i1[l, a] = int(math.floor(vg[a] * f1 + 0.5)) + 512 + 262144 * 64
                    i2[l, a] = int(math.floor(vg[a] * f2 + 0.5))
            for a in range(nv):
                if hb[a] < 0:
                    continue
                k0, k1, k2, k3, k4, k5, k6, k7 = i1[0, a], i1[1, a], i1[2, a], i1[3, a], i1[4, a], i1[5, a], i1[6, a], i1[7, a]
                for b in range(nv // 2 - hb[a], nv // 2 + hb[a] + 1):
                    u = row[0, ((k0 + i2[0, b]) >> 10) & 255] + row[1, ((k1 + i2[1, b]) >> 10) & 255] + \
                        row[2, ((k2 + i2[2, b]) >> 10) & 255] + row[3, ((k3 + i2[3, b]) >> 10) & 255] + \
                        row[4, ((k4 + i2[4, b]) >> 10) & 255] + row[5, ((k5 + i2[5, b]) >> 10) & 255] + \
                        row[6, ((k6 + i2[6, b]) >> 10) & 255] + row[7, ((k7 + i2[7, b]) >> 10) & 255]
                    if u < thr1:
                        continue
                    m += 1
                    if not two:
                        tot += 1
                        if u > lim and n == cap:
                            n, lim = _shrink(rows[ix], n)
                        if u > lim:
                            rows[ix, n, 0], rows[ix, n, 1], rows[ix, n, 2] = ix, iy, a
                            rows[ix, n, 3], rows[ix, n, 4], rows[ix, n, 5] = b, 0, u
                            n += 1
                        continue
                    vx, vy = vg[a], vg[b]
                    sm[:] = 0
                    for l in range(8):
                        j = ((i1[l, a] + i2[l, b]) >> 10) & 255
                        sl = (gy[l] * vx - gx[l] * vy) / da
                        a1 = (hxx[l] * vx * vx + 2 * hxy[l] * vx * vy + hyy[l] * vy * vy - a0) / da + 0.5
                        r = ii[l]
                        for w in range(nw):
                            c = int(a1 + om[w] * sl)
                            if c < 0:
                                c = 0
                            elif c >= C:
                                c = C - 1
                            sm[w] += M[l, r, j, c]
                    for w in range(nw):
                        if sm[w] >= q2:
                            tot += 1
                            v = sm[w] / STEP
                            if v > lim and n == cap:
                                n, lim = _shrink(rows[ix], n)
                            if v > lim:
                                rows[ix, n, 0], rows[ix, n, 1], rows[ix, n, 2] = ix, iy, a
                                rows[ix, n, 3], rows[ix, n, 4], rows[ix, n, 5] = b, w, v
                                n += 1
        cnt[ix], seen[ix], over[ix] = n, m, tot
    return cnt, rows, seen, over


@njit(cache=True, fastmath=True)
def probe(M1, x, y, vx, vy, T, Rx, base, fc_c, dR, dnu):
    out = np.empty(x.size, np.float32)
    for q in range(x.size):
        s = 0.0
        for l in range(8):
            ax, ay = x[q] - T[l, 0], y[q] - T[l, 1]
            dt = math.sqrt(ax * ax + ay * ay)
            bx, by = x[q] - Rx[l, 0], y[q] - Rx[l, 1]
            dr = math.sqrt(bx * bx + by * by)
            i = int(math.floor((dt + dr - base[l]) / dR + 0.5)) & 1023
            j = int(math.floor(fc_c * (vx[q] * (ax / dt + bx / dr) + vy[q] * (ay / dt + by / dr)) / dnu + 0.5)) & 255
            s += M1[l, i, j]
        out[q] = s
    return out


class Encoder:

    def __init__(self, S, path, vmax=22.0, step=10.0):
        self.K, self.S, self.vmax = Kernels(path), S, vmax
        self.xg = np.arange(-S.area, S.area + 1e-6, step)
        self.vg = np.arange(-math.floor(vmax), math.floor(vmax) + 1.0)
        nv = len(self.vg)
        self.hb = np.array([max([abs(b - nv // 2) for b in range(nv) if self.vg[a] ** 2 + self.vg[b] ** 2 <= vmax ** 2 + 1e-9] + [-1]) for a in range(nv)])
        self.nvel = int((2 * self.hb[self.hb >= 0] + 1).sum())
        self.ncell = len(self.xg) ** 2 * self.nvel
        rng = np.random.default_rng(1)
        r, th = vmax * np.sqrt(rng.random(40000)), 2 * np.pi * rng.random(40000)
        self.smp = (self.xg[rng.integers(0, len(self.xg), 40000)], self.xg[rng.integers(0, len(self.xg), 40000)], r * np.cos(th), r * np.sin(th))
        self.phi, self.have = {}, {}
        self.M = None

    def forget(self, frames=None):
        for F in self.have:
            self.have[F] = [-1 if frames is None or k in frames else k for k in self.have[F]]

    def tokens(self, Q, frames, F, kmax, keep1=0.08, thr2=None, cap=4000):
        from arc_core import geo
        g = geo(self.S)
        c = self.K.scale[F]
        L, ring = Q.shape[1], Q.shape[0]
        if F not in self.phi:
            self.phi[F], self.have[F] = np.empty((F, L, 256, 1024), np.float32), [-1] * F
        Phi, have = self.phi[F], self.have[F]
        for k in frames:
            if have[k % F] != k:
                layer1(Q[k % ring], c["lut"], c["k0"], c["hd"], c["hv"], Phi[k % F])
                have[k % F] = k
        rows, tau = np.array([k % F for k in frames], np.int64), c["tau"]
        thr2 = math.log(self.ncell * len(c["om"]) / kmax) - 3.0 if thr2 is None else thr2
        if self.M is None:
            self.M = np.empty((L, 1024, 256, NCH), np.int8)
        if F <= 2:
            M1, thr1, two = walk1(Phi, rows, tau, *g[3:]), thr2, False
        else:
            mid = np.flatnonzero(np.abs(tau) < 0.8)
            M1, two = walk1(Phi, rows[mid], tau[mid], *g[3:]), True
            walk(Phi, rows, tau, ACC, *g[3:], self.M)
            thr1 = float(np.quantile(probe(M1, *self.smp, *g), 1 - keep1))
        cnt, R, seen, over = lift(M1, self.M, two, self.xg, self.vg, self.hb, c["om"], thr1, thr2, A0, DA, cap, *g)
        R = np.concatenate([R[i, :k] for i, k in enumerate(cnt)]) if cnt.sum() else np.empty((0, 6), np.float32)
        n = len(R)
        if n > kmax:
            R = R[np.argpartition(-R[:, 5], kmax)[:kmax]]
        R = R[np.argsort(-R[:, 5], kind="stable")]
        I = R[:, :5].astype(np.int64)
        H = np.column_stack([self.xg[I[:, 0]], self.xg[I[:, 1]], self.vg[I[:, 2]], self.vg[I[:, 3]], c["om"][I[:, 4]], R[:, 5]])
        return H, dict(above=int(over.sum()), stage1=int(seen.sum()), full=bool((over > cap).any()), thr1=thr1, thr2=thr2)
