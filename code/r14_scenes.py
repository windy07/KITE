import copy
import zlib

import numpy as np

import ps_core as pc
import r9_scenes as s9
import r11_scenes as s11
import r12_scenes as s12

DT = s9.DT
CODE = {"null": 0, "straight": 1, "turn": 2, "cross8": 3, "crossk": 4, "mixed": 5, "dense": 6, "dense8": 7, "stream": 8,
        **{m: 11 + q for q, m in enumerate(sorted(s9.MANOEUVRES))}}
STRONG = -30
RAY = np.sqrt(13 / 12)


def parse(family):
    base, _, cond = family.partition("@")
    kc = int(base[6:]) if base.startswith("crossk") else 0
    return ("crossk" if kc else base), kc, tuple(c for c in cond.split("+") if c)


HOLDOUT = 20261227

def rng_of(base, kc, i, role, *more):


    prefix = [14, HOLDOUT] if i < 100000 else [14]
    return np.random.default_rng(np.random.SeedSequence([*prefix, CODE[base], kc, i, role, *more]))


def dense_law(rng, pool, nfr):
    K = len(pool)
    snr = rng.permutation(pool)
    birth = np.r_[0, 0, rng.integers(1, nfr // 2 + 1, K - 2)]
    return snr, birth, np.minimum(nfr, birth + rng.integers(25, 46, K))


def stream_law(rng, nfr):
    birth = np.r_[0, 0, 1 + np.flatnonzero(rng.random(nfr - 1) < 3 / 35)]
    K = len(birth)
    return rng.choice(s11.DENSE_SNR, K), birth, np.minimum(nfr, birth + rng.integers(25, 46, K))


def arc_path(S, rng, birth, death, nfr):
    out = np.full((nfr, 4), np.nan)
    x0 = S.area * (2 * rng.random(2) - 1) * 0.6
    ang, sp = 2 * np.pi * rng.random(), 8 + 8 * rng.random()
    w = np.deg2rad(rng.choice([0.0, 0.0, 3.0, -3.0]))
    v0 = sp * np.array([np.cos(ang), np.sin(ang)])
    for k in range(birth, death):
        t = (k - (birth + death - 1) / 2) * DT
        if w == 0:
            out[k] = np.r_[x0 + v0 * t, v0]
        else:
            c, s = np.cos(w * t), np.sin(w * t)
            out[k] = np.r_[x0 + np.array([[s, -(1 - c)], [1 - c, s]]) @ v0 / w, np.array([[c, -s], [s, c]]) @ v0]
    return out


def manoeuvre_path(S, rng, kind, nfr):
    x = S.area * (2 * rng.random(2) - 1) * 0.5
    ang, sp = 2 * np.pi * rng.random(), 8 + 8 * rng.random()
    tr, sub, w, a = np.empty((nfr, 4)), 50, 0.0, 0.0
    plan = dict((k, (np.deg2rad(om), ac)) for k, om, ac in s9.MANOEUVRES[kind])
    for k in range(nfr):
        if k in plan:
            w, a = plan[k]
        tr[k] = [x[0], x[1], sp * np.cos(ang), sp * np.sin(ang)]
        for _ in range(sub):
            h = DT / sub
            x = x + h * sp * np.array([np.cos(ang), np.sin(ang)])
            ang += h * w
            sp = max(sp + h * a, 1.0)
    return tr


def layout(family, i, snr, nfr):
    base, kc, cond = parse(family)
    S = pc.Scenario()
    rng = rng_of(base, kc, i, 0)
    birth = death = None
    if base == "null":
        tr, s = np.empty((nfr, 0, 4)), np.empty(0)
    elif base in ("straight", "turn"):
        tr, s = s9.truth_path(S, rng, nfr, 3.0 if base == "turn" else 0.0)[:, None], np.array([snr])
    elif base in s9.MANOEUVRES:
        tr, s = manoeuvre_path(S, rng, base, nfr)[:, None], np.array([snr])
    elif base in ("crossk", "cross8", "mixed"):
        kc = kc or {"cross8": 4, "mixed": nfr // 2}[base]
        tr = np.array(s12.crossing_truth_at(S, rng, nfr, kc))
        s = np.array([STRONG, snr] if base == "mixed" else [snr, snr])
    elif base in ("dense", "dense8", "stream"):
        s, birth, death = stream_law(rng, nfr) if base == "stream" else dense_law(rng, s11.DENSE_SNR if base == "dense" else s12.DENSE8_SNR, nfr)
        tr = np.stack([arc_path(S, rng, b, d, nfr) for b, d in zip(birth, death)], 1)
    else:
        raise ValueError(family)
    if "late" in cond:
        b = int(rng_of(base, 0, i, 2, zlib.crc32(b"late")).integers(1, 31))
        tr = tr.copy()
        tr[:b] = np.nan
    if birth is None:
        on = ~np.isnan(tr[:, :, 0])
        birth = np.array([int(np.argmax(on[:, j])) for j in range(tr.shape[1])], int)
        death = np.array([int(nfr - np.argmax(on[::-1, j])) for j in range(tr.shape[1])], int)
    return tr, np.asarray(s, float), birth, death


def weakest(family, snr):
    base = parse(family)[0]
    return min({"dense": s11.DENSE_SNR, "stream": s11.DENSE_SNR, "dense8": s12.DENSE8_SNR}.get(base, (snr,)))


class Frames:

    def __init__(self, S, truth, snr, base, kc, i, nominal, cond, mute=False):
        self.S, self.truth, self.snr, self.cond, self.mute = S, truth, snr, cond, mute
        horizon = (len(truth),) if base == "null" and len(truth) != 30 else ()
        self.echo = rng_of(base, kc, i, 1, 1000 - int(round(10 * nominal)), *horizon)
        self.extra = {c: rng_of(base, kc, i, 2, zlib.crc32(c.encode())) for c in cond}
        self.n, self.k = len(truth), 0
        self.clutter = self.gain = self.ramp = None
        if "clut" in cond:
            e = self.extra["clut"]
            self.clutter, self.gain = s11._clutter(S, e), np.sqrt(10 ** (0.3 * e.random(S.L)))
        b = [c for c in cond if c.startswith("bias")]
        if b:
            self.bias = float(b[0][4:]) * self.extra[b[0]].standard_normal(S.L)
            self.ramp = np.exp(S.w[:, None] * self.bias[None, :])
        self.fade = next((float(c[4:]) / 100 for c in cond if c.startswith("fade")), 0.0)

    def __len__(self):
        return self.n

    def __iter__(self):
        return self

    def __next__(self):
        if self.k == self.n:
            raise StopIteration
        S, k, rng = self.S, self.k, self.echo
        self.k += 1
        K = self.truth.shape[1]
        Y = (rng.standard_normal((S.Nsc, S.P, S.L)) + 1j * rng.standard_normal((S.Nsc, S.P, S.L))) / np.sqrt(2)
        a = (0.5 + rng.random((K, S.L))) * np.exp(2j * np.pi * rng.random((K, S.L)))
        if "ray" in self.cond:
            e = self.extra["ray"]
            a = RAY * (e.standard_normal((K, S.L)) + 1j * e.standard_normal((K, S.L))) / np.sqrt(2)
        if self.fade:
            a = a * (self.extra[next(c for c in self.cond if c.startswith("fade"))].random((K, S.L)) >= self.fade)
        a = a * np.sqrt(S.N * 10 ** (self.snr / 10))[:, None]
        for j in range(K):
            if np.isfinite(self.truth[k, j, 0]) and not self.mute:
                for l in range(S.L):
                    Y[:, :, l] += a[j, l] * pc.atom(S, self.truth[k, j], l)
        if self.ramp is not None:
            Y *= self.ramp[:, None, :]
        if self.clutter is not None:
            t = k * DT + S.tp
            for l in range(S.L):
                R, v, c = self.clutter[l]
                for q in range(len(R)):
                    Y[:, :, l] += c[q] * np.exp(S.w[:, None] * (R[q] + v[q] * t)[None, :]) / np.sqrt(S.N)
            Y *= self.gain[None, None, :]
        return Y


def load(family, i, snr, nfr=30, mute=False):
    base, kc, cond = parse(family)
    S = pc.Scenario()
    if "geo" in cond:
        e = rng_of(base, kc, i, 2, zlib.crc32(b"geo"))
        S.tx, S.rx = S.tx + e.uniform(-300, 300, S.tx.shape), S.rx + e.uniform(-300, 300, S.rx.shape)
        S.T, S.Rx = np.ascontiguousarray(S.tx[S.pairs[:, 1]]), np.ascontiguousarray(S.rx[S.pairs[:, 0]])
        S.base = np.linalg.norm(S.T - S.Rx, axis=1)
    tr, s, _, _ = layout(family, i, snr, nfr)
    return S, tr, Frames(S, tr, s, base, kc, i, snr, cond, mute)


def prep(S, Y, family):
    if "clut" not in parse(family)[2]:
        return Y


    p = S.tp / np.abs(S.tp).max()
    E = np.linalg.qr(np.stack([p ** d for d in range(s11.NOTCH)], axis=1))[0]
    Y = Y - np.einsum("npl,pb,qb->nql", Y, E, E, optimize=True)
    d = np.exp(2j * np.pi * np.outer(np.arange(S.Pz), np.arange(S.P)) / S.Pz) / np.sqrt(S.P)
    share = np.clip(1.0 - (np.abs(d.conj() @ E) ** 2).sum(axis=1), 0.0, 1.0)
    F, keep = np.abs(pc.rd_complex(S, Y)) ** 2 / S.N, share > 0.9
    s2 = np.median((F[:, :, keep] / share[keep]).reshape(S.L, -1), axis=1) / np.log(2.0)
    return Y / np.sqrt(s2)[None, None, :]


def variable(family):
    base, _, cond = parse(family)
    return base in ("dense", "dense8", "stream") or "late" in cond


def crossing_frame(family, nfr):
    base, kc, _ = parse(family)
    return kc or {"cross8": 4, "mixed": nfr // 2}.get(base)


if __name__ == "__main__":

    for fam, snr, n in (("straight", -40, 30), ("turn", -40, 30), ("crossk16", -40, 30), ("cross8", -30, 8), ("mixed", -40, 30), ("dense", 0, 60),
                        ("dense8", 0, 60), ("stream", 0, 600), ("straight@late", -42, 60), ("accel", -40, 30), ("null", 0, 30)):
        S, tr, F = load(fam, 1, snr, n)
        Y = next(F)
        on = np.isfinite(tr[:, :, 0])
        v = np.hypot(tr[..., 2], tr[..., 3])
        print("%-14s targets %2d  alive per frame %.2f  speed %.1f-%.1f  largest coordinate %.0f  power %.3f  meets %s" % (
            fam, tr.shape[1], on.sum(1).mean() if on.size else 0, np.nanmin(v) if v.size else 0, np.nanmax(v) if v.size else 0,
            np.nanmax(np.abs(tr[..., :2])) if v.size else 0, np.mean(np.abs(Y) ** 2), crossing_frame(fam, n)))
    A, B = (next(load(f, 7, -30, 30)[2]) for f in ("straight", "straight@fade25"))
    S, tr, _ = load("straight", 7, -30, 30)
    d = A - B
    print("fade25 differs from the ideal scene on links", [l for l in range(8) if np.abs(d[:, :, l]).max() > 1e-9], "only by its echo:",
          all(abs(abs(np.vdot(pc.atom(S, tr[0, 0], l), d[:, :, l])) ** 2 - np.linalg.norm(d[:, :, l]) ** 2) < 1e-9 for l in range(8)))
    e = []
    for i in range(200):
        for fam in ("straight", "straight@ray"):
            S, tr, F = load(fam, i, -36, 1 if False else 30)
            Y = next(F)
            e.append(np.mean([abs(np.vdot(pc.atom(S, tr[0, 0], l), Y[:, :, l])) ** 2 - 1 for l in range(8)]))
    e = np.array(e).reshape(-1, 2)
    print("mean echo energy, uniform and Rayleigh law: %.2f %.2f (nominal %.2f)" % (*e.mean(0), 16384 * 10 ** -3.6 * 13 / 12))
    S, _, _ = load("straight@geo", 3, -36, 30)
    print("moved stations", S.tx.round(0).tolist(), S.rx.round(0).tolist())
