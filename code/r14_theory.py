import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.path.abspath(os.path.join(HERE, "..", "model"))
SNR = tuple(range(-30, -47, -2))
BUDGETS = {"kite": 1.0, "b4": 1 / 4, "b16": 1 / 16, "x4": 4.0}
LINKS = 8
FALSE = (0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)


def energy(snr):
    return 16384 * 10 ** (snr / 10)


def llr_uniform(e, p):
    import numpy as np
    from scipy.special import i0e
    x, w = np.polynomial.legendre.leggauss(16)
    out = 0.0
    for q, c in zip(1 + 0.5 * x, w / 2):
        s = 2 * np.sqrt(e * q * q * p)
        out = out + c * np.exp(s - e * q * q) * i0e(s)
    return np.log(out)


def llr_rayleigh(e, p):
    m = e * 13 / 12
    return p * m / (1 + m) - math.log1p(m)


def rates(snr, law=llr_uniform):
    import numpy as np
    e = energy(snr)
    if law is llr_rayleigh:
        m = e * 13 / 12
        return LINKS * (m - math.log1p(m)), LINKS * (math.log1p(m) - m / (1 + m)), math.sqrt(LINKS) * m, math.sqrt(LINKS) * m / (1 + m), 1.0
    top = (1.5 * math.sqrt(e) + 9) ** 2
    x, w = np.polynomial.legendre.leggauss(4000)
    p, w = 0.5 * top * (x + 1), 0.5 * top * w
    l = law(e, p)
    f0, f1 = np.exp(-p), np.exp(l - p)
    m1, m0 = (w * f1 * l).sum(), (w * f0 * l).sum()
    return LINKS * m1, -LINKS * m0, math.sqrt(LINKS * ((w * f1 * l * l).sum() - m1 ** 2)), math.sqrt(LINKS * ((w * f0 * l * l).sum() - m0 ** 2)), float((w * f1).sum())


def llr_table(e, law):
    import numpy as np
    s = np.linspace(0, 1.5 * math.sqrt(e) * (3 if law is llr_rayleigh else 1) + 12, 6000)
    return s, law(e, s * s)


def paths(snr, n, T, seed, law=llr_uniform, present=True):
    import numpy as np
    rng = np.random.default_rng(np.random.SeedSequence([14, 90, seed, -snr]))
    e = energy(snr)
    s, v = llr_table(e, law)
    out = np.empty((n, T))
    for t in range(T):
        z = (rng.standard_normal((n, LINKS)) + 1j * rng.standard_normal((n, LINKS))) / math.sqrt(2)
        if present:
            a = rng.uniform(0.5, 1.5, (n, LINKS)) if law is llr_uniform else math.sqrt(13 / 12) * (rng.standard_normal((n, LINKS)) + 1j * rng.standard_normal((n, LINKS))) / math.sqrt(2)
            z = z + math.sqrt(e) * a
        out[:, t] = np.interp(np.abs(z), s, v).sum(1)
    return out


def kappa(side=1200.0, v0=8.0, v1=16.0):
    import numpy as np
    from scipy.integrate import dblquad
    best = max(dblquad(lambda r, a: r / (2 * math.pi * (v1 - v0) * math.hypot(c + r * math.cos(a), r * math.sin(a))) *
                       (v0 <= math.hypot(c + r * math.cos(a), r * math.sin(a)) <= v1), 0, 2 * math.pi, 0, 1, epsabs=1e-5)[0] for c in np.arange(8.0, 10.01, 0.25))
    return math.pi * 100 / side ** 2 * best


def laws(out, n=20000):
    import numpy as np


    k = math.pi * 10**2 / 1200**2 / (2 * (16 - 8) * 8)
    price = math.log(20 * 60) + math.log(61288317 / 0.3)
    price30 = math.log(20 * 30) + math.log(61288317 / 0.3)
    res = dict(kappa=k, price60=price, price30=price30, uniform={}, rayleigh={},
               paths=n, kappa_method="support density envelope", mc_confidence=0.95)

    margin = math.sqrt(math.log(2 * 2 * len(SNR) * 60 / 0.05) / (2 * n))
    for name, law in (("uniform", llr_uniform), ("rayleigh", llr_rayleigh)):
        for snr in SNR:
            T = 60 if snr <= -44 else 30
            D1, D0, s1, s0, one = rates(snr, law)
            C = np.cumsum(paths(snr, n, T, 1, law), 1)
            M = np.sort(np.maximum.accumulate(C, 1), 0)
            row = dict(D1=D1, D0=D0, sd1=s1, sd0=s0, mass=one, frames=T)
            for r in FALSE:
                c = np.linspace(-4, 25, 581)
                b = np.array([min(1.0, float((np.exp(c) * k * r + 1 - np.searchsorted(M[:, t], c, "left") / n).min())) for t in range(T)])
                row["converse_%g" % r] = float(np.maximum(0., 1 - b - margin).sum())
                row["mc_%g" % r] = float((1 - b).sum())
                if r == 0.05:
                    row["bound_0.05"] = [round(float(x), 7) for x in np.minimum(1., b + margin)]
            g = np.maximum.accumulate(C, 1) >= (price if T == 60 else price30)
            row["genie"] = float(np.where(g.any(1), g.argmax(1), T).mean())

            d = paths(snr, n, 12, 2, law, present=False)
            alive = np.cumprod(3.5 + np.cumsum(d, 1) > 0, 1)
            row["tail"] = float(alive.sum(1).mean())
            res[name][snr] = row
    json.dump(res, open(os.path.join(out, "laws.json"), "w"), indent=1)
    print("prior probability of the states one report can match: %.3e (log %.2f); price of one hypothesis %.2f (30 frames %.2f) nats" % (k, math.log(k), price, price30))
    for name in ("uniform", "rayleigh"):
        print(name)
        for snr, r in res[name].items():
            print("  %d dB  D1 %8.3f  D0 %7.3f nats/frame   mean first right report: any tracker >= %5.2f   told the path %5.2f   tail %.3f" % (
                snr, r["D1"], r["D0"], r["converse_0.05"], r["genie"], r["tail"]))
    return res


def turn_of(tr, k):
    n = len(tr)
    a, b = (k, k + 1) if k + 1 < n and math.isfinite(tr[k + 1, 0]) else (k - 1, k)
    d = math.atan2(tr[b, 3], tr[b, 2]) - math.atan2(tr[a, 3], tr[a, 2])
    return ((d + math.pi) % (2 * math.pi) - math.pi) / 0.5


def cell_scores(E, Q, F, w0, a):
    import numpy as np
    import kite_encfit as ke
    import kite_encoder as kn
    s = E.K.scale[F]
    om = s["om"]
    c = np.r_[10 * np.round(a[:2] / 10), np.round(a[2:4]), om[np.argmin(np.abs(om - a[4]))]]
    nd = ke.nominal(c[None, 0], c[None, 1], c[None, 2], c[None, 3], c[None, 4], s["tau"])[0].astype(int)
    z = ke.nominal(c[None, 0], c[None, 1], c[None, 2], c[None, 3], c[None, 4], (0.0,))[0].astype(int)[:, 0]
    ii, jj = np.abs(np.arange(-2, 3)), np.abs(np.arange(-3, 4))
    full = first = 0.0

    def psi(f, l, i, j):
        p = Q[w0 + f, l][np.ix_((i + np.arange(-2, 3)) & 1023, (j + np.arange(-3, 4)) & 255)]
        return math.log(s["k0"] + float(np.einsum("eij,ei,ej->", s["lut"][:, p], s["hd"][:, ii], s["hv"][:, jj])))
    for l in range(LINKS):
        v = 0.0
        for f, tau in enumerate(s["tau"]):
            v += psi(f, l, nd[l, f, 0], nd[l, f, 1])
            if abs(tau) < 0.8:
                ub = z[l, 1] * ke.DNU / ke.FCC
                first += psi(f, l, z[l, 0] + int(math.floor(ub * tau / ke.DR + 0.5)), z[l, 1])
        full += max(min(int(v * kn.STEP), 127), -127) / kn.STEP if F > 2 else v
    return full, first


def noise_levels(E, folder):
    import numpy as np
    import arc_core as ac
    import kite_tracker as kk
    import r14_scenes as sc
    p = os.path.join(folder, "noise_levels.json")
    if os.path.exists(p):
        return {int(k): v for k, v in json.load(open(p)).items()}
    S, tr, F_ = sc.load("null", 950001, 0, 16)
    Q = np.stack([ac.quantise(ac.power_maps(S, y)) for y in F_])
    out = {F: float(np.mean([E.tokens(Q, list(range(w, w + F)), F, 1000, keep1=kk.OPTS["keep1"])[1]["thr1"] for w in range(0, 16 - F + 1, 4)])) for F in (4, 8)}
    json.dump(out, open(p + ".%d" % os.getpid(), "w"))
    os.replace(p + ".%d" % os.getpid(), p)
    return out


def certificate(E, tr, births, n):
    import numpy as np
    import kite_decoder as kd
    import kite_tracker as kk
    tot = np.full(n, -np.inf)
    for b in births:
        if not 0 <= b < n or not np.isfinite(tr[b, 0]):
            continue
        E.t = b
        keep, E.o["reread"] = E.o["reread"], False
        cells = E._birth_cells(np.r_[tr[b], turn_of(tr, b)], b)
        E.o["reread"] = keep
        if cells is None:
            continue
        A, K0, KD, LP, _ = cells
        ok = K0 == b
        A, KD, LP = A[ok], KD[ok], LP[ok]
        o = np.concatenate([np.flatnonzero(KD == q) for q in (0, 1)])
        tk = kd.join([E.confirm.fresh(A[KD == q], q, b * kk.DT) for q in (0, 1)])
        f = np.arange(b, n)


        inc = np.zeros((len(o), len(f)))
        kd.advance(E.Q, f, f * kk.DT, *kd._args(tk), np.ones(len(o), np.uint8),
                   1000., E.confirm.par, kd.BT_CERT, kd.SC, *E.geo, *kd.NONE, inc)
        c = np.cumsum(inc, 1) + LP[o][:, None]
        top = c.max(0)
        tot[b:] = np.logaddexp(tot[b:], top + np.log(np.exp(c - top).sum(0)))
    return tot


def one(job):
    folder, fam, snr, i, nfr = job
    path = os.path.join(folder, "clocks", "%s_%d_%05d.json" % (fam.replace("@", "+"), -snr, i))
    if os.path.exists(path):
        return path
    import numpy as np
    import arc_core as ac
    import kite_encfit as ke
    import kite_tracker as kk
    import r14_scenes as sc
    t0 = time.time()
    S, tr, frames = sc.load(fam, i, snr, nfr)
    ke.LT, ke.LR, ke.BASE = (np.asarray(x, float) for x in (S.T, S.Rx, S.base))
    tr = tr[:, 0]
    birth = int(np.argmax(np.isfinite(tr[:, 0])))
    o = kk.OPTS
    E = kk.Kite(S, MODEL, H=60 if nfr >= 60 else 30)
    levels = noise_levels(E.enc, folder)
    E.Q = np.zeros((nfr, S.L, 1024, 256), np.uint16)
    for k, Y in enumerate(frames):
        E.Q[k] = ac.quantise(ac.power_maps(S, sc.prep(S, Y, fam)))
    first_births = sorted({birth, birth + 1} | ({0} if birth == 0 else {birth - 1}))
    M = certificate(E, tr, [b for b in first_births if b >= birth], nfr)
    gate = E.gate
    first = lambda ok: int(np.argmax(ok)) if ok.any() else nfr
    te, late = first(M >= gate), {}

    def closed(w):
        if w not in late:
            late[w] = certificate(E, tr, [w, w + 1], nfr)
        return late[w]
    hits, w0s = {k: np.zeros(nfr, int) for k in BUDGETS}, {k: np.full(nfr, -1) for k in BUDGETS}
    for t in range(birth, nfr):
        for F, hop in o["hop"].items():
            w0 = t - F + 1
            if w0 < birth or not (t + 1 == F or (t + 1 > F and hop and (t + 1 - F) % hop == 0)):
                continue
            c = 0.5 * (w0 + t)
            a = np.r_[tr[w0], turn_of(tr, w0)]
            a = np.r_[ac.arc_states(a, (c - w0) * 0.5), a[4]]
            full, stage1 = cell_scores(E.enc, E.Q, F, w0, a)
            for k, share in BUDGETS.items():
                thr = math.log(E.enc.ncell * len(E.enc.K.scale[F]["om"]) / (o["kmax"][F] * share)) - 3.0
                if full >= thr and (F <= 2 or stage1 >= levels[F]):
                    hits[k][t] |= F
                    w0s[k][t] = w0 if w0s[k][t] < 0 else min(w0s[k][t], w0)
    res = {}
    for k in BUDGETS:
        ts = first(hits[k] > 0)

        ser = nfr
        for t in np.flatnonzero(hits[k]):
            if t >= ser:
                break
            ser = min(ser, first((closed(int(w0s[k][t])) >= gate) & (np.arange(nfr) >= t)))
        res[k] = dict(search=ts - birth, reread=first((M >= gate) & (np.arange(nfr) >= ts)) - birth if ts < nfr else nfr - birth, noreread=ser - birth)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = dict(family=fam, snr=snr, i=i, frames=nfr, birth=birth, evidence=te - birth, **res["kite"], budgets={k: v for k, v in res.items() if k != "kite"}, life=nfr - birth,
               logM=[float(v) if np.isfinite(v) else -99.0 for v in M], hits=hits["kite"].tolist(), seconds=round(time.time() - t0, 1))
    json.dump(row, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return path


def account_one(job):
    folder, fam, snr, i, nfr = job
    path = os.path.join(folder, "account", "%s_%d_%05d.npz" % (fam, -snr, i))
    if os.path.exists(path):
        return path
    import numpy as np
    import arc_core as ac
    import cmp_common as cc
    import cmp_shared as shared
    import kite_decoder as kd
    import kite_tracker as kk
    import ps_core as pc
    import r14_scenes as sc
    from cmp_member import MeMBerTBD as member
    from r14_mixture import Local
    S, tr, frames = sc.load(fam, i, snr, nfr)
    E = kk.Kite(S, MODEL, H=60 if nfr >= 60 else 30)
    seed = [14, 91, sc.CODE[fam], -snr, i]
    B = Local(S, tr[:, 0], lambda p: llr_uniform(energy(snr), p), E.lp, seed=seed)
    E.Q, P, N = np.zeros((nfr, S.L, 1024, 256), np.uint16), np.zeros((nfr, S.L)), np.zeros((nfr, S.L))

    published = [member(S, seed=1000 * i - snr, **kw) for kw in ({}, shared.published("member-w", snr)[1])]
    lo = np.zeros((2, nfr))
    for k, Y in enumerate(frames):
        E.Q[k] = ac.quantise(ac.power_maps(S, Y))
        B.add(k, Y)
        F = pc.rdmaps(S, Y)
        for m, U in enumerate(published):
            U.lo_prune = -1e9
            U.predict()
            if k == 0:
                U.birth(tr[0, 0][None], np.array([5.0, 5.0, 0.5, 0.5]))
            U.update(cc.read(S, F, U.X, nearest=True), suppress=False)
            lo[m, k] = U.lo[0] - U.lo_birth
        nd = kk.node_of(S, tr[k, 0])
        for l in range(S.L):
            P[k, l] = abs(np.vdot(pc.atom(S, tr[k, 0], l), Y[:, :, l])) ** 2
            N[k, l] = E.Q[k, l, int(math.floor(nd[l, 0] + 0.5)) & 1023, int(math.floor(nd[l, 1] + 0.5)) & 255] / 256.0
    e = energy(snr)
    exact, node = (np.cumsum(llr_uniform(e, p).sum(1)) for p in (P, N))
    a = np.r_[tr[0, 0], turn_of(tr[:, 0], 0)]
    tk = E.net.fresh(a[None], 0, 0.0)
    tk["P"][:] = np.diag([1e-4] * 5)
    f = np.arange(nfr)
    path_known = np.cumsum(kd.read(E.net, E.geo, E.Q, f, f * 0.5, tk)[0])
    M = certificate(E, tr[:, 0], [0, 1], nfr)

    from r14_theory import read_information
    F, T, Rx, J = read_information(snr), np.asarray(S.T, float), np.asarray(S.Rx, float), []
    for b in (0, 1):
        J.append(np.zeros((nfr, 5, 5)))
        for k in range(b, nfr):
            st, D = np.empty(4), np.empty((4, 5))
            kd._path(*tr[b, 0], a[4], (k - b) * 0.5, st, D)
            D = D * kd.SC
            d1, d2 = st[:2] - T, st[:2] - Rx
            g = d1 / np.linalg.norm(d1, axis=1)[:, None] + d2 / np.linalg.norm(d2, axis=1)[:, None]
            G = np.concatenate([g @ D[:2] / S.dR, S.fc / S.c * (g @ D[2:]) / S.dnu])
            J[b][k] = F * G.T @ G
        J[b] = np.cumsum(J[b], 0)
    P0 = np.diag(np.repeat(E.net.sd0[0], (2, 2, 1)) ** 2)
    cost = np.array([0.5 * np.linalg.slogdet(np.eye(5) + P0 @ j)[1] for j in J[0]])
    n = np.array([q for q in (4, 8, 12, 16, 20, 24, 28, 30, 34, 40, 46, 50, 60) if q <= nfr])
    best, draws = B.log(n, a, lambda b, q: J[b][q - 1])
    B.rng = np.random.default_rng([*seed, 2])
    repeat, ess = B.log([24], a, lambda b, q: J[b][q - 1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".tmp.npz", exact=exact, node=node, path=path_known, certificate=M, learning=cost, one=E.lp[1], gate=E.gate, member=lo[0], member_told=lo[1],
                        best_n=n, best=best, best_draws=draws, replicate24=repeat[0], replicate24_ess=ess[0])
    os.replace(path + ".tmp.npz", path)
    return path


def read_information(snr):
    import numpy as np
    from scipy.special import i0e, i1e
    p, w = np.polynomial.legendre.leggauss(400)
    a, wa = np.polynomial.legendre.leggauss(12)
    out = 0.0
    for q, c in zip(1.0 + 0.5 * a, 0.5 * wa):
        e = energy(snr) * q * q
        hi = (math.sqrt(e) + 7.0) ** 2
        x = 0.5 * hi * (p + 1)
        z = 2 * np.sqrt(e * x)
        f = 0.5 * hi * w * np.exp(z - x - e) * i0e(z)
        out += c * 2 * e * float((f * (i1e(z) / i0e(z)) ** 2).sum())
    return out * (2 * math.pi) ** 2 / 12 / 16


def table(folder):
    import numpy as np
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(folder, "clocks", "*.json")))]
    print("%-14s %5s %5s | %8s %8s %8s %10s" % ("family", "SNR", "n", "T_e", "T_s", "open", "closed"))
    for key in sorted({(r["family"], -r["snr"]) for r in rows}):
        g = [r for r in rows if (r["family"], -r["snr"]) == key]
        print("%-14s %5d %5d | %8.2f %8.2f %8.2f %10.2f" % (key[0], -key[1], len(g), *(np.mean([r[k] for r in g]) for k in ("evidence", "search", "reread", "noreread"))))
        for b in ("b16", "b4", "x4"):
            if all(b in r.get("budgets", {}) for r in g):
                print("%26s | %8s %8.2f %8.2f %10.2f" % (b, "", *(np.mean([r["budgets"][b][k] for r in g]) for k in ("search", "reread", "noreread"))))
    A = sorted(glob.glob(os.path.join(folder, "account", "*.npz")))
    for snr in sorted({os.path.basename(p).split("_")[1] for p in A}):
        z = [np.load(p) for p in A if os.path.basename(p).split("_")[1] == snr]
        f = lambda c: np.mean([(np.flatnonzero(x >= g)[0] if (x >= g).any() else len(x)) for x, g in c])
        print("account -%s dB, %d scenes: exact %.2f  node %.2f  strength unknown %.2f  path unknown %.2f frames" % (
            snr, len(z), f([(q["exact"] + q["one"], q["gate"]) for q in z]), f([(q["node"] + q["one"], q["gate"]) for q in z]),
            f([(q["path"] + q["one"], q["gate"]) for q in z]), f([(q["certificate"], q["gate"]) for q in z])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate information rates and trajectory-conditioned diagnostics.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "theory"))
    ap.add_argument("--what", choices=("laws", "clocks", "account", "table"), required=True)
    ap.add_argument("--plan", default="tier1")
    ap.add_argument("--blocks", default="")
    ap.add_argument("--ids", default="1:101")
    ap.add_argument("--snr", default="-40,-42,-44")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.what == "laws":
        laws(out)
    elif a.what == "table":
        table(out)
    else:
        os.environ["NUMBA_NUM_THREADS"] = "1"
        import r13_pool
        if a.what == "clocks":
            import r14_plan as rp
            import r14_scenes as sc
            import kite_tracker as kk
            import ps_core as pc
            if not os.path.isfile(os.path.join(out, "noise_levels.json")):
                noise_levels(kk.Kite(pc.Scenario(), MODEL, H=30).enc, out)
            only = set(filter(None, a.blocks.split(",")))
            jobs = sorted({(out, f, s, i, c[5]) for b, c in rp.PLANS[a.plan].items() if c[0] == "kite" and (not only or b in only) for f in c[1]
                           if sc.parse(f)[0] in ("straight", "turn", "turn1.5", "turn5") and not f.endswith("@bias10") for s in c[2] for i in range(*c[3])}, key=lambda j: (-j[4], j))
            fn = one
        else:
            lo, hi = (int(x) for x in a.ids.split(":"))
            jobs = [(out, f, int(s), i, 60 if int(s) <= -44 else 30) for s in a.snr.split(",") for i in range(lo, hi) for f in ("straight", "turn")]
            fn = account_one
        for n, p in enumerate(r13_pool.run(fn, jobs, a.workers), 1):
            if n % 50 == 0 or n == len(jobs):
                print(n, len(jobs), os.path.basename(p), flush=True)
        table(out)
