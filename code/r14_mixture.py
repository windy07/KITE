import math

import numpy as np
from numba import njit

FINE, HALF = 4, 24
UNIT = np.array([5.0, 5.0, 0.5, 0.5, math.pi / 180])
WIDE = np.diag(1 / np.array([115.0, 115.0, 25.0, 25.0, 4.0]) ** 2)


@njit(cache=True)
def _walk(A, tau, T, R, base, dR, dnu, fcc, C, M, lut, step, out):
    h = (M.shape[2] - 1) // 2
    for i in range(len(A)):
        x, y, vx, vy, w = A[i]
        s = 0.0
        for k in range(len(tau)):
            t = tau[k]
            a = w * t
            q, c = math.sin(a), math.cos(a)
            if abs(a) < 1e-4:
                p, r = t, t * a / 2
            else:
                p, r = q / w, (1 - c) / w
            px, py, ux, uy = x + p * vx - r * vy, y + r * vx + p * vy, c * vx - q * vy, q * vx + c * vy
            for l in range(len(T)):
                ax, ay, bx, by = px - T[l, 0], py - T[l, 1], px - R[l, 0], py - R[l, 1]
                d1, d2 = math.sqrt(ax * ax + ay * ay), math.sqrt(bx * bx + by * by)
                i0 = int(math.floor(((d1 + d2 - base[l]) / dR - C[k, l, 0]) * FINE + 0.5)) + h
                j0 = int(math.floor((fcc * ((ax / d1 + bx / d2) * ux + (ay / d1 + by / d2) * uy) / dnu - C[k, l, 1]) * FINE + 0.5)) + h
                if i0 < 0 or j0 < 0 or i0 > 2 * h or j0 > 2 * h:
                    s = -math.inf
                    break
                else:
                    z = min(M[k, l, i0, j0] * step, len(lut) - 1.001)
                    n = int(z)
                    s += lut[n] + (z - n) * (lut[n + 1] - lut[n])
        out[i] = s


class Local:
    def __init__(self, S, tr, llr, lp, seed=0, draws=8000):
        self.S, self.tr, self.lp, self.N = S, tr, np.exp(lp), draws
        self.T, self.R, self.base = np.asarray(S.T, float), np.asarray(S.Rx, float), np.asarray(S.base, float)
        self.rng, self.step = np.random.default_rng(seed), 200.0
        self.lut = llr((np.arange(8001) / self.step) ** 2)
        h = FINE * HALF
        self.off = np.arange(-h, h + 1) / FINE
        self.M = np.zeros((len(tr), S.L, 2 * h + 1, 2 * h + 1), np.float32)
        self.C = np.zeros((len(tr), S.L, 2))

    def add(self, k, Y):
        S = self.S
        d1, d2 = self.tr[k, :2] - self.T, self.tr[k, :2] - self.R
        r1, r2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1)
        g = d1 / r1[:, None] + d2 / r2[:, None]
        self.C[k] = np.round(np.column_stack([(r1 + r2 - self.base) / S.dR, S.fc / S.c * (g @ self.tr[k, 2:4]) / S.dnu]))
        for l in range(S.L):
            a = np.exp(2j * np.pi * S.df / S.c * S.dR * np.outer(self.C[k, l, 0] + self.off, S.k))
            b = np.exp(2j * np.pi * S.dnu * np.outer(S.tp, self.C[k, l, 1] + self.off))
            self.M[k, l] = np.abs(a @ Y[:, :, l] @ b) / math.sqrt(S.N)

    def density(self, w):
        return (self.lp[1] * (w < 1) / 2 + self.lp[2] * ((w >= 1) & (w < 7)) / 2 + self.lp[0] * (w < 7) / 14) / 16

    def one(self, a, b, n, V):
        S, final = self.S, False
        wide = near = (np.zeros(5), np.linalg.cholesky(3 * V))
        for turn in range(7):
            N = self.N * 2 ** max(0, turn - 3)
            g, u = self.rng.standard_normal((N, 5)), self.rng.chisquare(6, N) / 6
            k, X = 3 * N // 10, (g / np.sqrt(u)[:, None])
            X[:k], X[k:] = wide[0] + X[:k] @ wide[1].T, near[0] + X[k:] @ near[1].T
            lq = []
            for c, L in (wide, near):
                m = (np.linalg.solve(L, (X - c).T) ** 2).sum(0)
                lq.append(math.lgamma(5.5) - math.lgamma(3) - 2.5 * math.log(6 * math.pi) - np.log(np.diag(L)).sum() - 5.5 * np.log1p(m / 6))
            A, out = a + X * UNIT, np.empty(N)
            _walk(A, 0.5 * np.arange(n - b), self.T, self.R, self.base, S.dR, S.dnu, S.fc / S.c, self.C[b:n], self.M[b:n], self.lut, self.step, out)


            centre = np.rint(A[:, :4] / [10., 10., 1., 1.])
            inside = (np.max(np.abs(centre[:, :2]), axis=1) <= S.area / 10) & ((centre[:, 2:4]**2).sum(1) <= 22**2)
            mass = self.density(np.abs(np.rad2deg(A[:, 4])))
            support = inside & (mass > 0)
            w = np.full(N, -np.inf)
            proposal = np.logaddexp(lq[0] + math.log(0.3), lq[1] + math.log(0.7))
            w[support] = out[support] + np.log(mass[support]) - proposal[support]
            top = w.max()
            if not np.isfinite(top):
                raise ArithmeticError("no finite weight within the retained region")
            q = np.exp(w - top)
            ess = q.sum() ** 2 / (q ** 2).sum()
            if final or turn == 6:
                return top + math.log(q.mean()), ess
            final = turn >= 1 and ess > 1000
            p = q / q.sum()
            c = p @ X
            near = c, np.linalg.cholesky(1.3 * ((X - c).T * p) @ (X - c) + (0.02 if ess > 200 else 0.2) * V)

    def log(self, checks, arc, info):
        val, ess = [], []
        for n in checks:
            r = [self.one(np.r_[self.tr[b], arc[4]], b, n, np.linalg.inv(info(b, n) + WIDE)) for b in (0, 1) if b < n]
            val.append(np.logaddexp.reduce([x[0] for x in r]))
            ess.append(min(x[1] for x in r))
        return np.array(val), np.array(ess)
