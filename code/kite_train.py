import os
import sys

if __name__ == "__main__" and "--devices" in sys.argv:
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=%s" % sys.argv[sys.argv.index("--devices") + 1]
import functools
import json
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

C0, FC, NSC, DF, NP, TS = 299792458.0, 3.5e9, 256, 60e3, 64, 1e-3
DR, DNU, FCC = C0 / (4 * NSC * DF), 1.0 / (4 * NP * TS), FC / C0
TX = np.array([[-1800.0, 0.0], [1800.0, 600.0]])
RX = np.array([[-900.0, -1400.0], [900.0, -1400.0], [-900.0, 1400.0], [900.0, 1400.0]])
LINKS = np.array([(t, r) for t in range(2) for r in range(4)])
LT, LR_ = jnp.array(TX[LINKS[:, 0]], jnp.float32), jnp.array(RX[LINKS[:, 1]], jnp.float32)
SC = jnp.array([5.0, 5.0, 0.5, 0.5, math.pi / 180], jnp.float32)
HR, HQ = 2, 4
M = 3
NCTX, HID = 6, 16
NB = 1 << 15
MULT = np.array([1.0, 2.0, 2.0, 4.0], np.float32)


def dirichlet(x, n, os_=4):
    a = jnp.pi * x / os_
    s = jnp.sin(a / n)
    sm = jnp.abs(s) < 1e-6
    return jnp.where(sm, 1.0 - a * a / 6, jnp.sin(a) / (n * jnp.where(sm, 1.0, s)))


def _factor(n, half, step):
    k = step * np.arange(-half, half + 1)
    d = k[:, None] - k[None, :]
    a = np.pi * d / 4
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(d == 0, 1.0, np.sin(a) / (n * np.sin(a / n)))
    w, v = np.linalg.eigh(c)
    keep = w > 1e-9
    return v[:, keep] * np.sqrt(w[keep])


def noise_bank(seed=7):
    rng = np.random.default_rng(seed)
    out = np.empty((4, NB, 2, 2 * HR + 1, 2 * HQ + 1), np.float32)
    for a in range(2):
        for b in range(2):
            A, B = _factor(NSC, HR, a + 1), _factor(NP, HQ, b + 1)
            G = rng.standard_normal((NB, 2, A.shape[1], B.shape[1])) * math.sqrt(0.5)
            out[2 * a + b] = A @ G @ B.T
    return out.reshape(4 * NB, 2, 2 * HR + 1, 2 * HQ + 1)


GR = (jnp.arange(-HR, HR + 1.0)[:, None] * jnp.ones((1, 2 * HQ + 1))).ravel()
GQ = (jnp.arange(-HQ, HQ + 1.0)[None, :] * jnp.ones((2 * HR + 1, 1))).ravel()


def path(a, tau):
    x, y, vx, vy, w = a[0], a[1], a[2], a[3], a[4]
    t = w * tau
    sm = jnp.abs(t) < 1e-3
    ws = jnp.where(sm, 1.0, w)
    s, c = jnp.sin(t), jnp.cos(t)
    A = jnp.where(sm, tau * (1 - t * t / 6), s / ws)
    B = jnp.where(sm, tau * t / 2, (1 - c) / ws)
    dA = jnp.where(sm, -t * tau * tau / 3, (tau * c - A) / ws)
    dB = jnp.where(sm, tau * tau / 2 * (1 - t * t / 4), (tau * s - B) / ws)
    p = jnp.array([x + A * vx - B * vy, y + B * vx + A * vy])
    v = jnp.array([c * vx - s * vy, s * vx + c * vy])
    Dp = jnp.array([[1, 0, A, -B, dA * vx - dB * vy], [0, 1, B, A, dB * vx + dA * vy]])
    Dv = jnp.array([[0, 0, c, -s, -tau * v[1]], [0, 0, s, c, tau * v[0]]])
    return p, v, Dp, Dv


def nodes(p, v):
    a, b = p[None, :] - LT, p[None, :] - LR_
    dt, dr = jnp.sqrt(jnp.sum(a * a, 1)), jnp.sqrt(jnp.sum(b * b, 1))
    g = a / dt[:, None] + b / dr[:, None]
    base = jnp.sqrt(jnp.sum((LT - LR_) ** 2, 1))
    return jnp.stack([(dt + dr - base) / DR, FCC * (g @ v) / DNU], 1), g


def init(key, kernel=False):
    k1, k2 = jax.random.split(key)
    g = lambda k, a, b: jax.random.normal(k, (a, b)) / math.sqrt(a)
    extra = dict(kern=jnp.array([[4.0, 0.0, 0.0, -1.0]] * M, jnp.float32)) if kernel else {}
    return dict(**extra,
        W1=g(k1, NCTX, HID), b1=jnp.zeros(HID),
        W2=g(k2, HID, HID), b2=jnp.zeros(HID),
        We=jnp.zeros((HID, M)), be=jnp.log(jnp.array([0.4, 1.0, 2.5], jnp.float32)),
        Wm=jnp.zeros((HID, M)), bm=jnp.zeros(M),
        Wa=jnp.zeros((HID, 2)), ba=jnp.array([-3.5, 0.0]),
        ls0=jnp.log(jnp.array([[0.7, 0.7, 0.7], [0.7, 0.7, 3.5]])),
        le0=jnp.log(jnp.array([1.0, 4.0])),
    )


def context(p, z):
    h = jnp.tanh(z @ p["W1"] + p["b1"])
    h = h + jnp.tanh(h @ p["W2"] + p["b2"])
    le = p["be"] + h @ p["We"] + z[0]
    lw = jax.nn.log_softmax(p["bm"] + h @ p["Wm"])
    a = p["ba"] + h @ p["Wa"]
    return jnp.exp(jnp.clip(le, -3.0, 6.0)), lw, jax.nn.sigmoid(a[0]), jnp.exp(jnp.clip(a[1], -1.5, 1.5))


def logi0sq(x):
    q = 4.0 * x
    z = jnp.sqrt(q + 1e-9)
    return z + jnp.log1p(jnp.exp(-2 * z)) - 0.6931471805599453 + \
        jnp.log((1 + 0.24273 * q) / ((1 + 0.43023 * q) * jnp.sqrt(jnp.sqrt(1 + 0.25 * q))))


def convolve(k, pw):
    q = jnp.pad(pw, 1, mode="edge")
    c = q[1:-1, 1:-1]
    r = q[:-2, 1:-1] + q[2:, 1:-1]
    d = q[1:-1, :-2] + q[1:-1, 2:]
    x = q[:-2, :-2] + q[:-2, 2:] + q[2:, :-2] + q[2:, 2:]
    return k @ jnp.stack([c.ravel(), r.ravel(), d.ravel(), x.ravel()])


def rollout(p, k, bank, a_true, a0, E, taus, idx, ph, kind):
    s0 = jnp.exp(p["ls0"][kind])
    P = jnp.diag(jnp.stack([s0[0], s0[0], s0[1], s0[1], s0[2]]) ** 2)

    def frame(st, inp):
        tau, e_f, ix_f, ph_f = inp
        u, P, Se, n, lz = st
        ps, vs, _, _ = path(a_true, tau)
        tq, _ = nodes(ps, vs)
        pe, ve, Dp, Dv = path(a0 + SC * u, tau)
        rq, g = nodes(pe, ve)
        J = jnp.stack([g @ Dp / DR, FCC * (g @ Dv) / DNU], 1) * SC
        S0 = jnp.einsum("lai,ij,lbj->lab", J, P, J)
        eh = jnp.maximum((Se + 4.0 * jnp.exp(p["le0"][kind])) / (n + 4.0), 0.25)
        z = jnp.array([jnp.log(eh), 0.5 * jnp.log1p(n) - 1.0, jnp.clip(lz / 10.0, -1.0, 4.0),
                       0.5 * jnp.log(jnp.mean(S0[:, 0, 0]) + 0.05), 0.5 * jnp.log(jnp.mean(S0[:, 1, 1]) + 0.05), 1.0 * kind])
        e, lw, eps, wid = context(p, z)
        le1 = (lw - e)[:, None]
        l1e, leps = jnp.log1p(-eps), jnp.log(eps)
        u_f = u

        def link(st, inp2):
            u, P, Se, lf = st
            J, rq0, tq, el, ix, ph = inp2
            rq = rq0 + J @ (u - u_f)
            JP = J @ P
            S0 = JP @ J.T
            sr = jnp.where(S0[0, 0] > 1.5 ** 2, 1, 0)
            sq = jnp.where(S0[1, 1] > 2.6 ** 2, 1, 0)
            fr, fq = 1.0 + sr, 1.0 + sq
            a, b, c = S0[0, 0] + 0.12 * fr ** 2, S0[0, 1], S0[1, 1] + 0.12 * fq ** 2
            det = a * c - b * b
            Si = jnp.array([[c, -b], [-b, a]]) / det
            cen = jnp.floor(rq + 0.5)
            W = bank[(2 * sr + sq) * NB + ix]
            am = jnp.sqrt(el) * dirichlet(cen[0] + fr * jnp.arange(-HR, HR + 1.0) - tq[0], NSC)[:, None] * \
                dirichlet(cen[1] + fq * jnp.arange(-HQ, HQ + 1.0) - tq[1], NP)[None, :]
            pw = (W[0] + am * jnp.cos(ph)) ** 2 + (W[1] + am * jnp.sin(ph)) ** 2
            pw = jax.lax.stop_gradient(pw)
            dr, dq = cen[0] - rq[0] + fr * GR, cen[1] - rq[1] + fq * GQ
            lp = jax.nn.log_softmax(-0.5 / wid * (Si[0, 0] * dr * dr + 2 * Si[0, 1] * dr * dq + Si[1, 1] * dq * dq))
            q = jnp.broadcast_to(pw.ravel(), (M, GR.size)) if k is None else convolve(k, pw)
            f = jax.nn.logsumexp(le1 + logi0sq(e[:, None] * q), axis=0)
            lt = lp + f
            top = jax.nn.logsumexp(lt)
            lZ = jnp.logaddexp(l1e + top, leps)
            t = jnp.exp(lt + l1e - lZ)
            rest = jnp.exp(leps - lZ)
            pr = jnp.exp(lp)
            x, y = dr - pr @ dr, dq - pr @ dq
            mx, my = t @ x, t @ y
            c0 = jnp.array([pr @ (x * x), pr @ (x * y), pr @ (y * y)])
            c1 = jnp.array([t @ (x * x) - mx * mx, t @ (x * y) - mx * my, t @ (y * y) - my * my]) + rest * c0
            D = c0 - c1
            D = D / jnp.maximum(1.0, jnp.maximum(D[0] / (0.95 * a), D[2] / (0.95 * c)))
            K = JP.T @ Si
            u = u + K[:, 0] * mx + K[:, 1] * my
            P = P - K @ jnp.array([[D[0], D[1]], [D[1], D[2]]]) @ K.T
            P = 0.5 * (P + P.T)
            return (u, P, Se + t @ (q[1] - 1.0), lf + lZ), None
        (u, P, Se, lf), _ = jax.lax.scan(link, (u, P, Se, 0.0), (J, rq, tq, e_f, ix_f, ph_f))
        return (u, P, Se, n + 8.0, lz + lf), lf
    st0 = (jnp.zeros(5), P, 0.0, 0.0, 0.0)
    st, lz = jax.lax.scan(frame, st0, (taus, E, idx, ph))
    return lz, st[0], st[1], (a_true - a0) / SC


def order(T, mode):
    if mode == "s":
        return -0.5 * np.arange(T)
    w = np.array([0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75])
    return np.concatenate([w, -(np.arange(max(T - 8, 0)) * 0.5 + 2.25)])[:T]


def sample(key, B, T, snr, kind):
    ks = jax.random.split(key, 10)
    r = lambda k, a, b, s=(B,): jax.random.uniform(k, s, minval=a, maxval=b)
    x = r(ks[0], -800.0, 800.0, (B, 2))
    sp, th = r(ks[1], 2.0, 20.0), r(ks[2], 0.0, 2 * math.pi)
    w = jnp.where(r(ks[3], 0.0, 1.0) < 1 / 3, 0.0, r(ks[4], -6.0, 6.0))
    a = jnp.stack([x[:, 0], x[:, 1], sp * jnp.cos(th), sp * jnp.sin(th), jnp.deg2rad(w)], 1)
    off = r(ks[5], -1.0, 1.0, (B, 5)) * jnp.array([5.0, 5.0, 0.5, 0.5, math.pi / 180])
    a0 = a + off
    if kind:
        a0 = a0.at[:, 4].set(0.0)
    s = r(ks[6], snr[0], snr[1])
    e = NSC * NP * 10 ** (s / 10)
    E = e[:, None, None] * r(ks[7], 0.5, 1.5, (B, T, 8)) ** 2
    idx = jax.random.randint(ks[8], (B, T, 8), 0, NB)
    ph = r(ks[9], 0.0, 2 * math.pi, (B, T, 8))
    return a, a0, E, idx, ph, s


def forward(p, bank, key, B, T, kind, mode, side, snr, present=1.0):
    a, a0, E, idx, ph, s = sample(key, B, T, snr, kind)
    taus = jnp.array(order(T, mode), jnp.float32) * side
    k = jax.nn.softmax(p["kern"] + jnp.log(MULT), axis=1) / MULT if "kern" in p else None
    lz, u, P, d = jax.vmap(lambda a, b, e, i, f: rollout(p, k, bank, a, b, e, taus, i, f, kind))(a, a0, E * present, idx, ph)
    return lz, u, P, d, s


def ideal_rate(snr):
    s = jnp.array([-48.0, -46.0, -44.0, -42.0, -40.0, -38.0, -36.0, -34.0, -32.0, -30.0, -26.0])
    g = jnp.array([0.26, 0.60, 1.38, 2.95, 6.05, 11.83, 22.1, 38.5, 64.0, 104.0, 262.0])
    return jnp.exp(jnp.interp(snr, s, jnp.log(g)))


def score(lz, snr, goal=28.0, width=10.0):
    T = lz.shape[1]
    c = jnp.cumsum(lz, 1)
    ref = ideal_rate(snr)[:, None] * jnp.arange(1.0, T + 1.0)
    w = jnp.exp(-((ref - goal) / width) ** 2) + 1e-6
    first = jnp.argmax(ref >= goal, axis=1)
    w = w + 0.5 * jax.nn.one_hot(jnp.where(ref[:, -1] >= goal, first, T - 1), T)
    w = w / w.sum(1, keepdims=True)
    return jnp.sum(w * c / ref, 1)


def loss_fn(p, bank, key, B, T, kind, mode, side, snr):
    lz, u, P, d, s = forward(p, bank, key, B, T, kind, mode, side, snr)
    return -jnp.mean(score(lz, s))


VAL = ((0, "c", -45.0, 48), (0, "c", -43.0, 32), (0, "c", -40.0, 16), (0, "s", -45.0, 48), (0, "s", -43.0, 32), (0, "s", -40.0, 16),
       (1, "s", -40.0, 16), (1, "s", -36.0, 6), (1, "s", -30.0, 2))
BANDS = ((0, "c", -46.0, -43.5, 40), (0, "s", -43.0, -38.0, 20), (1, "s", -42.0, -37.0, 16), (0, "c", -44.0, -41.0, 28),
         (0, "s", -46.0, -42.5, 36), (1, "s", -37.0, -28.0, 5), (0, "c", -41.5, -38.0, 16))


def replicate(x):
    dev = jax.local_devices()
    if hasattr(jax, "device_put_replicated") and tuple(int(v) for v in jax.__version__.split(".")[:2]) < (0, 8):
        return jax.device_put_replicated(x, dev)
    s = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(dev), ("d",)), jax.sharding.PartitionSpec("d"))
    return jax.device_put(np.broadcast_to(np.asarray(x)[None], (len(dev),) + np.shape(x)), s)


class Machine:

    def __init__(self, B):
        self.nd = jax.local_device_count()
        self.b = B // self.nd
        self.bank = replicate(noise_bank())
        self.g, self.f = {}, {}

    def grad(self, p, key, kind, mode, T, side, snr):
        c = (kind, mode, T)
        if c not in self.g:
            def h(p, bank, key, side, snr):
                l, g = jax.value_and_grad(lambda q: loss_fn(q, bank, key, self.b, T, kind, mode, side, snr))(p)
                return jax.lax.pmean(l, "d"), jax.lax.pmean(g, "d")
            self.g[c] = jax.pmap(h, "d", in_axes=(None, 0, 0, None, None))
        l, g = self.g[c](p, self.bank, jax.random.split(key, self.nd), side, snr)
        return float(l[0]), jax.tree_util.tree_map(lambda x: x[0], g)

    def run(self, p, key, kind, mode, T, side, snr, n, present=1.0):
        m = n // self.nd
        c = (kind, mode, T, m)
        if c not in self.f:
            self.f[c] = jax.pmap(lambda p, bank, key, side, snr, pr: forward(p, bank, key, m, T, kind, mode, side, snr, pr),
                                 in_axes=(None, 0, 0, None, None, None))
        o = self.f[c](p, self.bank, jax.random.split(key, self.nd), side, snr, present)
        return [np.asarray(x).reshape((-1,) + x.shape[2:]) for x in o]


def validate(mc, p, n=512, seed=990):
    out, cur = [], []
    for q, (kind, mode, s, T) in enumerate(VAL):
        lz = mc.run(p, jax.random.PRNGKey(seed + q), kind, mode, T, -1.0, (s, s), n)[0]
        out.append(np.asarray(score(jnp.asarray(lz), jnp.full(len(lz), s))))
        cur.append(np.cumsum(lz, 1).mean(0))
    return np.array(out), cur


def save(path_, p, meta):
    np.savez(path_ + ".tmp.npz", meta=json.dumps(meta), **{k: np.asarray(v) for k, v in p.items()})
    os.replace(path_ + ".tmp.npz", path_)


def load(path_):
    z = np.load(path_, allow_pickle=False)
    return {k: jnp.asarray(z[k]) for k in z.files if k != "meta"}, json.loads(str(z["meta"]))


@jax.jit
def adam(p, m, v, ema, g, lr, n):
    gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)))
    c = jnp.minimum(1.0, 1.0 / (gn + 1e-9))
    g = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x * c), g)
    m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    s = lr * jnp.sqrt(1 - 0.999 ** n) / (1 - 0.9 ** n)
    p = jax.tree_util.tree_map(lambda a, b, c_: a - s * b / (jnp.sqrt(c_) + 1e-8), p, m, v)
    ema = jax.tree_util.tree_map(lambda a, b: 0.98 * a + 0.02 * b, ema, p)
    return p, m, v, ema, gn


def train(name, folder, seed=0, B=256, lr0=1e-2, stages=4, factor=0.3, every=50, patience=4, tol=0.002, max_steps=20000,
          hours=9.0, p=None, kernel=False):
    t0 = time.time()
    mc = Machine(B)
    key = jax.random.PRNGKey(seed)
    key, k = jax.random.split(key)
    p = init(k, kernel) if p is None else p
    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    ema = p
    log = open(os.path.join(folder, name + ".jsonl"), "a")
    put = lambda d: (log.write(json.dumps(d) + "\n"), log.flush())
    val, cur = validate(mc, ema)
    best, best_p, stage, stale, lr = val, ema, 0, 0, lr0
    put(dict(step=0, lr=lr, stage=0, val=val.mean(1).tolist(), mean=float(val.mean()), sec=round(time.time() - t0, 1),
             curves=[[round(float(x), 3) for x in c] for c in cur]))
    run, step = [], 0
    while step < max_steps and time.time() - t0 < hours * 3600:
        step += 1
        key, k = jax.random.split(key)
        kind, mode, lo, hi, T = BANDS[step % len(BANDS)]
        side = -1.0 if (step // len(BANDS)) % 2 else 1.0
        l, g = mc.grad(p, k, kind, mode, T, side, (lo, hi))
        p, m, v, ema, gn = adam(p, m, v, ema, g, lr, step)
        run.append(l)
        if step % every == 0:
            val, cur = validate(mc, ema)
            d = (val - best).ravel()
            gain, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(d.size))
            if gain > 0:
                best, best_p = val, ema
            stale = 0 if gain + 1.96 * se > tol and gain > 0.25 * tol else stale + 1
            put(dict(step=step, lr=lr, stage=stage, train=-float(np.mean(run)), val=val.mean(1).tolist(), mean=float(val.mean()),
                     gain=gain, se=se, stale=stale, gn=float(gn), sec=round(time.time() - t0, 1),
                     curves=[[round(float(x), 3) for x in c] for c in cur]))
            run = []
            save(os.path.join(folder, name + ".npz"), best_p, dict(name=name, seed=seed, step=step, stage=stage, val=best.mean(1).tolist()))
            if stale >= patience:
                stage, stale, lr = stage + 1, 0, lr * factor
                p, ema = best_p, best_p
                if stage >= stages:
                    break
    put(dict(done=True, converged=stage >= stages, step=step, best=best.mean(1).tolist(), mean=float(best.mean()),
             sec=round(time.time() - t0, 1)))
    log.close()
    return best_p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kite")
    ap.add_argument("--folder", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--kernel", type=int, default=0)
    a = ap.parse_args()
    train(a.name, a.folder, a.seed, a.batch, a.lr, hours=a.hours, kernel=bool(a.kernel))
