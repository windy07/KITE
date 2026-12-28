import json
import math
import os
import sys

import numpy as np

C0, FC, NSC, DF, NP, TS = 299792458.0, 3.5e9, 256, 60e3, 64, 1e-3
DR, DNU, FCC = C0 / (4 * NSC * DF), 1.0 / (4 * NP * TS), FC / C0
TX = np.array([[-1800.0, 0.0], [1800.0, 600.0]])
RX = np.array([[-900.0, -1400.0], [900.0, -1400.0], [-900.0, 1400.0], [900.0, 1400.0]])
LINKS = [(t, r) for t in range(2) for r in range(4)]
LT, LR = TX[[t for t, r in LINKS]], RX[[r for t, r in LINKS]]
BASE = np.sqrt(((LT - LR) ** 2).sum(1))
HI, HJ = 2, 3
ORB = [(a, b) for a in range(HI + 1) for b in range(HJ + 1)]

SCALES = {1: dict(tau=(0.0,), om=(0.0,), band=(-36.0, -28.0), en=(4.0, 12.0, 40.0)),
          2: dict(tau=(-0.25, 0.25), om=(0.0,), band=(-39.0, -33.0), en=(2.0, 5.0, 14.0)),
          4: dict(tau=(-0.75, -0.25, 0.25, 0.75), om=(-4.0, 0.0, 4.0), band=(-42.5, -37.0), en=(0.8, 2.0, 6.0)),
          8: dict(tau=tuple(np.arange(8) * 0.5 - 1.75), om=(-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0), band=(-46.0, -41.0), en=(0.5, 1.2))}
A0, DA, NCH = -3.6, 0.4, 19


def nominal(x, y, vx, vy, om, taus):
    ax, ay = x[:, None] - LT[:, 0], y[:, None] - LT[:, 1]
    dt = np.hypot(ax, ay)
    bx, by = x[:, None] - LR[:, 0], y[:, None] - LR[:, 1]
    dr = np.hypot(bx, by)
    ax, ay, bx, by = ax / dt, ay / dt, bx / dr, by / dr
    gx, gy = ax + bx, ay + by
    hxx = (1 - ax * ax) / dt + (1 - bx * bx) / dr
    hxy = -ax * ay / dt - bx * by / dr
    hyy = (1 - ay * ay) / dt + (1 - by * by) / dr
    ii = np.floor((dt + dr - BASE) / DR + 0.5)
    jn = np.floor(FCC / DNU * (gx * vx[:, None] + gy * vy[:, None]) + 0.5)
    acc = hxx * vx[:, None] ** 2 + 2 * hxy * (vx * vy)[:, None] + hyy * vy[:, None] ** 2 + om[:, None] * (gy * vx[:, None] - gx * vy[:, None])
    acc = A0 + DA * np.clip(np.floor((acc - A0) / DA + 0.5), 0, NCH - 1)
    if len(taus) <= 2:
        acc = np.zeros_like(acc)
    ub = jn * DNU / FCC
    out = np.empty(ii.shape + (len(taus), 2))
    for f, t in enumerate(taus):
        out[..., f, 0] = ii + np.floor((ub * t + 0.5 * acc * t * t) / DR + 0.5)
        out[..., f, 1] = jn + np.floor(acc * t * FCC / DNU + 0.5)
    return out


def true_nodes(a, taus):
    from arc_core import arc_states
    X = arc_states(a[:, None, :], np.asarray(taus)[None, :])
    d1 = X[:, None, :, :2] - LT[None, :, None, :]
    d2 = X[:, None, :, :2] - LR[None, :, None, :]
    r1, r2 = np.sqrt((d1 ** 2).sum(-1)), np.sqrt((d2 ** 2).sum(-1))
    g = d1 / r1[..., None] + d2 / r2[..., None]
    return np.stack([(r1 + r2 - BASE[None, :, None]) / DR, FCC / DNU * (g * X[:, None, :, 2:]).sum(-1)], -1)


def draw(n, scale, rng):
    x = rng.uniform(-800, 800, (n, 2))
    sp, th = rng.uniform(2, 20, n), rng.uniform(0, 2 * np.pi, n)
    w = np.where(rng.random(n) < 1 / 3, 0.0, rng.uniform(-6, 6, n))
    v = np.column_stack([sp * np.cos(th), sp * np.sin(th)])
    om = np.array(SCALES[scale]["om"])
    c = np.column_stack([10 * np.floor(x / 10 + rng.random((n, 2))) + 0.0, np.floor(v + rng.random((n, 2)))])
    off = x - c[:, :2]
    c[:, :2] += 10 * np.round(off / 10)
    c[:, 2:] += np.round(v - c[:, 2:])
    k = np.abs(w[:, None] - om[None, :]).argmin(1)
    return np.column_stack([x, v, np.deg2rad(w)]), np.column_stack([c, np.deg2rad(om[k])])


def dirichlet(x, n):
    a = np.pi * x / 4
    s = np.sin(a / n)
    sm = np.abs(s) < 1e-9
    return np.where(sm, 1.0, np.sin(a) / (n * np.where(sm, 1.0, s)))


def factor(n, half):
    k = np.arange(-half, half + 1)
    d = (k[:, None] - k[None, :]).astype(float)
    w, v = np.linalg.eigh(dirichlet(d, n))
    return v * np.sqrt(np.maximum(w, 0))


FI, FJ = factor(NSC, HI), factor(NP, HJ)
DI, DJ = np.arange(-HI, HI + 1), np.arange(-HJ, HJ + 1)


def patches(delta, e, rng):
    n = len(e)
    z = (rng.standard_normal((n, 2 * HI + 1, 2 * HJ + 1)) + 1j * rng.standard_normal((n, 2 * HI + 1, 2 * HJ + 1))) * math.sqrt(0.5)
    z = np.einsum("ik,nkl,jl->nij", FI, z, FJ)
    am = np.sqrt(e) * np.exp(2j * np.pi * rng.random(n))
    z = z + am[:, None, None] * dirichlet(DI[None, :] - delta[:, :1], NSC)[:, :, None] * dirichlet(DJ[None, :] - delta[:, 1:], NP)[:, None, :]
    return z.real ** 2 + z.imag ** 2


def lr(p, e):
    from scipy.special import i0e
    z = 2 * np.sqrt(e * p)
    return i0e(z) * np.exp(z - e)


def assets(P, en):
    n = len(P)
    X = np.ones((n, 1 + len(en) * len(ORB)))
    q = 1
    for e in en:
        R = lr(P, e)
        for a, b in ORB:
            i = sorted({HI - a, HI + a})
            j = sorted({HJ - b, HJ + b})
            X[:, q] = R[:, i][:, :, j].mean((1, 2))
            q += 1
    return X


def fit(X, gap=1e-3, iters=20000, k=None):
    n, m = X.shape
    k = np.full(m, 1.0 / m) if k is None else k
    tr = []
    for it in range(iters):
        s = X @ k
        r = X.T @ (1.0 / s) / n
        tr.append((np.log(s).mean(), math.log(max(r.max(), 1.0))))
        if tr[-1][1] < gap:
            break
        k = k * r ** (1.0 if it < 30 else 1.6)
        k = k / k.sum()
    return k, np.array(tr)


def separable(X, k, en, iters=4000, tol=1e-9):
    A, B, nE = HI + 1, HJ + 1, len(en)

    def project(k):
        K = k[1:].reshape(nE, A, B)
        m = K.sum((1, 2))
        a, b = K.sum(2) / np.maximum(m, 1e-300)[:, None], K.sum(1) / np.maximum(m, 1e-300)[:, None]
        return np.r_[k[0], (m[:, None, None] * a[:, :, None] * b[:, None, :]).ravel()], m, a, b
    k, m, a, b = project(k)
    last = -np.inf
    for it in range(iters):
        s = X @ k
        g = np.log(s).mean()
        if g - last < tol:
            break
        last = g
        k, m, a, b = project(k * (X.T @ (1.0 / s) / len(X)))
        k = k / k.sum()
    return k, m, a, b, g


def sample(scale, n, rng, lever=None):
    c = SCALES[scale]
    a, h = draw(n, scale, rng)
    D = true_nodes(a, c["tau"]) - nominal(h[:, 0], h[:, 1], h[:, 2], h[:, 3], h[:, 4], c["tau"])
    fs = [f for f, t in enumerate(c["tau"]) if lever is None or abs(abs(t) - lever) < 1e-9]
    d = D[np.arange(n), rng.integers(0, 8, n), rng.choice(fs, n)]
    e = NSC * NP * 10 ** (rng.uniform(*c["band"], n) / 10) * rng.uniform(0.5, 1.5, n) ** 2
    return assets(patches(d, e, rng), c["en"]), d


def hand(scale):
    nE = len(SCALES[scale]["en"])
    m = np.zeros(nE + 1)
    m[0], m[2] = 0.1, 0.9
    a, b = np.zeros((nE, HI + 1)), np.zeros((nE, HJ + 1))
    a[:, 0] = b[:, 0] = 1.0
    return m, a, b


def flat(m, a, b):
    return np.r_[m[0], (m[1:, None, None] * a[:, :, None] * b[:, None, :]).ravel()]


def run(folder, n=120000, seed=11):
    rng = np.random.default_rng(seed)
    out, ref, logs = {}, {}, {}
    for scale, c in SCALES.items():
        X, d = sample(scale, n, rng)
        half = n // 2
        k, tr = fit(X[:half])
        ks, m, ka, kb, gs = separable(X[:half], k, c["en"])
        test, tests = np.log(X[half:] @ k), np.log(X[half:] @ ks)
        hm = hand(scale)
        th = np.log(X[half:] @ flat(*hm))
        own = []
        for lever in sorted({abs(t) for t in c["tau"]}):
            Y, _ = sample(scale, n, rng, lever)
            q, _t = fit(Y[:half])
            own.append((lever, float(np.log(Y[half:] @ q).mean()), float(np.log(Y[half:] @ ks).mean())))
        cut = max(1, len(tr) // 300)
        logs[scale] = dict(steps=len(tr), growth=tr[::cut, 0].tolist(), gap=tr[::cut, 1].tolist(), every=cut, train=float(tr[-1, 0]), cert=float(tr[-1, 1]),
                           test=float(test.mean()), sep_test=float(tests.mean()), sep_se=float(tests.std() / math.sqrt(half)), hand=float(th.mean()),
                           own_levers=own, offset_sd=d.std(0).tolist(), cash=float(ks[0]))
        print("window %d: %d steps, growth per read train %.4f, test %.4f (separable %.4f +- %.4f), hand-set %.4f, certificate %.1e, own kernels per lever arm %s" % (
            scale, len(tr), tr[-1, 0], test.mean(), tests.mean(), tests.std() / math.sqrt(half), th.mean(), tr[-1, 1], [(a, round(b, 4), round(e, 4)) for a, b, e in own]), flush=True)
        for o, (mm, aa, bb) in ((out, (np.r_[ks[0], m], ka, kb)), (ref, hm)):
            o["m%d" % scale], o["a%d" % scale], o["b%d" % scale] = mm, aa, bb
            o["tau%d" % scale], o["om%d" % scale], o["en%d" % scale] = np.array(c["tau"]), np.array(c["om"]), np.array(c["en"])
        out["full%d" % scale] = k
    np.savez(os.path.join(folder, "encoder.npz"), **out)
    np.savez(os.path.join(folder, "encoder_hand.npz"), **ref)
    json.dump(logs, open(os.path.join(folder, "encoder_fit.json"), "w"))
    return out, logs


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
