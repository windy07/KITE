import math
import time

import numpy as np

import arc_core as ac
import kite_decoder as kd
import motion13
import kite_encoder as ke
import ps_core as pc

DT = 0.5
OMS = np.deg2rad(np.arange(-6.0, 6.1, 2.0))
OPTS = dict(
    H=60, alpha=0.05,
    prior=(0.2, 0.3, 0.5),
    hop={1: 0, 2: 1, 4: 2, 8: 2},
    kmax={1: 1000, 2: 2000, 4: 4000, 8: 16000},
    keep1=0.04,
    k1=1000, drop=6.0, pool=1000, ncert=6,
    hazard=1 / 40, nhyp=8, qw=3.0, qv=0.4, qp=0.5,
    cap=3.5, dead=-12.0, dup_x=12.0, dup_v=1.2, dup_n=4,
    history=None,
    endless=False, reread=True, replay=True, share=True, remove_past=True,
    offset=None,
    search="net",
    enc="encoder.npz", dec="decoder.npz", confirm=None, continuation=None, exact_geometry=False, accel=False)


def atoms(S, st, l):
    A = pc.atom(S, st[:4], l)
    if len(st) > 4:
        A = A * np.exp(S.w * (st[4 + l] * S.dR))[:, None]
    k = S.k / math.sqrt(np.mean(S.k ** 2))
    t = S.tp / math.sqrt(np.mean(S.tp ** 2))
    return np.stack([A.ravel(), (k[:, None] * A).ravel(), (A * t[None, :]).ravel()], 1).astype(np.complex64)


def remove(S, Y, states):
    if not len(states):
        return Y
    Z = Y.copy()
    for l in range(S.L):
        B = np.concatenate([atoms(S, s, l) for s in states], 1)
        y = Y[:, :, l].ravel()
        G = B.conj().T @ B
        c = np.linalg.lstsq(G, B.conj().T @ y, rcond=1e-3)[0]
        Z[:, :, l] = (y - B @ c).reshape(S.Nsc, S.P)
    return Z


class Local:
    NR, NQ = 40, 96

    def __init__(self, S):
        self.S = S
        self.Er = np.exp(2j * np.pi * np.outer(np.arange(S.Kz), np.arange(S.Nsc)) / S.Kz).astype(np.complex64)
        self.Eq = np.exp(2j * np.pi * np.outer(np.arange(S.P), np.arange(S.Pz)) / S.Pz).astype(np.complex64)
        self.W = np.zeros((1, S.L, S.Kz, S.Pz), np.uint16)

    def put(self, y, l, node):
        i = (int(np.floor(node[0] + 0.5)) + np.arange(self.NR) - self.NR // 2) % self.S.Kz
        j = (int(np.floor(node[1] + 0.5)) + np.arange(self.NQ) - self.NQ // 2) % self.S.Pz
        z = self.Er[i] @ y @ self.Eq[:, j]
        self.W[0, l][np.ix_(i, j)] = np.minimum(np.floor((z.real ** 2 + z.imag ** 2) * (ac.QS / self.S.N)), 65535)
        return i, j


def node_of(S, st):
    d1, d2 = st[:2] - S.T, st[:2] - S.Rx
    r1, r2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1)
    g = d1 / r1[:, None] + d2 / r2[:, None]
    return np.column_stack([(r1 + r2 - S.base) / S.dR + (st[4:] if len(st) > 4 else 0.0), S.fc / S.c * (g @ st[2:4]) / S.dnu])


class Track:

    def __init__(self, label, tk, w, t, lm):
        self.label, self.tk, self.w, self.born = label, tk, np.asarray(w, float), t
        self.lo, self.lm, self.shown, self.states = 3.5, lm, True, {}

    def state(self, time_):
        a = kd.arcs(self.tk)
        X = np.stack([np.r_[ac.arc_states(a[i], time_ - self.tk["anc"][i]), a[i, 4]] for i in range(len(a))])
        b = int(np.argmax(self.w))
        ok = np.abs(X[:, :2] - X[b, :2]).max(1) < 15
        v = self.w * ok
        return (v[:, None] * X).sum(0) / v.sum()

    def spread(self, time_):
        b = int(np.argmax(self.w))
        st, D = np.empty(4), np.empty((4, 5))
        kd._path(*kd.arcs(self.tk)[b], time_ - self.tk["anc"][b], st, D)
        V = (D * kd.SC) @ self.tk["P"][b, :5, :5] @ (D * kd.SC).T
        return math.sqrt(V[0, 0] + V[1, 1]), math.sqrt(V[2, 2] + V[3, 3])

    def full(self, time_):
        u = self.tk["u"]
        x = self.state(time_)[:4]
        return x if u.shape[1] == 5 else np.r_[x, self.w @ u[:, 5:]]


class Kite:
    def __init__(self, S, folder, **kw):
        self.o = dict(OPTS)
        self.o.update(kw)
        self.S, self.geo = S, ac.geo(S)
        self.enc = ke.Encoder(S, folder + "/" + self.o["enc"])
        self.net = kd.Net(folder + "/" + self.o["dec"], self.o["exact_geometry"])
        self.confirm = self.net if not self.o["confirm"] else kd.Net(folder + "/" + self.o["confirm"], self.o["exact_geometry"])

        name = self.o["continuation"]
        self.continuation = self.confirm if name is None else kd.Net(folder + "/" + name, self.o["exact_geometry"])
        self.t = -1
        self.raw, self.Q = {}, None
        self.used, self.barrier = np.empty(0, np.int64), 0
        self.refused = 0
        self.pool, self.tracks, self.old = None, [], []
        H = self.o["H"]
        self.ring = max(H, 60)
        n = math.log(self.enc.ncell)
        p = self.o["prior"]
        if H <= 0 or min(p)<=0 or sum(p)>1.0 or not 0<self.o["alpha"]<1:
            raise ValueError("Invalid finite-horizon mass")
        self.lp = np.array([math.log(p[0]) - n, math.log(p[1]) - n, math.log(p[2] / 6) - n]) - math.log(H)
        self.gate = math.log(1 / self.o["alpha"])
        self.cap = self.o["history"] or H
        self.full = 0
        self.n_labels, self.log, self.dec, self.clock = 0, [], [], dict(map=0.0, enc=0.0, dec=0.0, cert=0.0, track=0.0)
        self.nul = np.full((self.ring, S.L, 12, 2), -1e6, np.float32)
        self.nn = np.zeros(self.ring, np.int64)
        self.cut = np.zeros(self.ring, np.int64)
        self.per_frame, self.track_rows = [], []
        self.loc = Local(S)
        assert self.o["offset"] in (None, kd.SYNC)
        self.offset = None if self.o["offset"] is None else (np.zeros(S.L), np.eye(S.L) * (self.o["offset"] / S.dR) ** 2)
        self.offset_prior = self.offset


    def _map(self, k, states):
        Z = remove(self.S, self.raw[k], states)
        r = k % self.Q.shape[0]
        self.enc.forget({k})
        self.Q[r] = ac.quantise(ac.power_maps(self.S, Z))
        self.cut[r] = len(states)
        self.nn[r] = min(len(states), self.nul.shape[2]) if self.o["share"] else 0
        for j, s in enumerate(states[: self.nn[r]]):
            self.nul[r, :, j] = node_of(self.S, s)
        for l in range(self.S.L if self.nn[r] else 0):
            kd.whiten(self.Q[r, l], self.nul[r, l], self.nn[r])

    def _taken(self, k):
        return [q.states[k] for q in self.tracks + self.old if k in q.states]


    def _decode(self, tk, w0, F, t):
        o = self.o
        ring = self.Q.shape[0]
        fr = w0 + kd.window_order(F)
        nul = (self.nul, self.nn)
        first = min(F, 4)
        kd.read(self.net, self.geo, self.Q, fr[:first] % ring, fr[:first] * DT, tk, nul=nul)
        if F > first:
            if len(tk["lz"]) > 2 * o["k1"]:
                tk = kd.take(tk, np.argsort(-tk["lz"])[: max(2 * o["k1"], len(tk["lz"]) // 3)])
            kd.read(self.net, self.geo, self.Q, fr[first:] % ring, fr[first:] * DT, tk, nul=nul)
        tk = kd.take(tk, np.argsort(-tk["lz"])[: o["k1"]])
        lo = np.full(len(tk["lz"]), w0, np.int64)
        kd.extend(self.Q, lo, max(0, t + 1 - self.cap) if o["reread"] else w0, DT, o["drop"], *kd._args(tk), np.ones(len(lo), np.uint8), 1000.0, self.net.par, kd.BT, kd.SC,
                  *self.geo, *nul)
        if t > w0 + F - 1:
            f = np.arange(w0 + F, t + 1)
            kd.read(self.net, self.geo, self.Q, f % ring, f * DT, tk, nul=nul)
        tk["lo"], tk["w0"], tk["F"] = lo, np.full(len(lo), w0), np.full(len(lo), F)
        return tk

    def _window(self, F):
        t = self.t
        w0 = t - F + 1
        ring = self.Q.shape[0]
        if w0 < self.barrier:
            return None
        t0 = time.time()
        H, inf = self.enc.tokens(self.Q, list(range(w0, w0 + F)), F, self.o["kmax"][F], keep1=self.o["keep1"])
        self.clock["enc"] += time.time() - t0
        self.full += int(inf["full"])
        self.log.append((t, F, inf["above"], inf["stage1"], float(H[0, 5]) if len(H) else 0.0))
        if not len(H):
            return None
        t0 = time.time()
        tk = self._decode(self.net.fresh(H[:, :5], 0 if F >= 4 else 1, (w0 + (F - 1) / 2) * DT, self.offset), w0, F, t)
        self.clock["dec"] += time.time() - t0
        return tk

    def _now(self, tk):
        a = kd.arcs(tk)
        return np.column_stack([ac.arc_states(a, self.t * DT - tk["anc"]), a[:, 4]])

    def _merge(self, parts):
        tk = kd.join([p for p in parts if p is not None and len(p["lz"])])
        keep = tk["lz"] > 0
        tk = kd.take(tk, keep)
        if not len(tk["lz"]):
            return None
        X = self._now(tk)
        order, seen, sel = np.argsort(-tk["lz"]), {}, []
        for i in order:
            x = X[i]
            c = (int(x[0] // 6), int(x[1] // 6), int(x[2] // 0.6), int(x[3] // 0.6))
            if c in seen:
                continue
            for d in np.ndindex(2, 2, 2, 2):
                e = tuple(c[j] + (d[j] if (x[j] / (6, 6, 0.6, 0.6)[j]) % 1 > 0.5 else -d[j]) for j in range(4))
                seen[e] = 1
            sel.append(i)
            if len(sel) >= self.o["pool"]:
                break
        return kd.take(tk, np.array(sel))


    def _birth_cells(self, arcs_now, b0):
        t = self.t
        births = {b0 - 1, b0, b0 + 1} | ({0} if b0 < 4 else set()) if self.o["reread"] else {b0, b0 + 1}
        births = sorted(b for b in births if b <= t and b > t - self.cap and b >= self.barrier)
        A, K0, KD, LP = [], [], [], []
        for b in births:
            s = np.r_[ac.arc_states(arcs_now, (b - t) * DT), arcs_now[4]]
            if max(abs(s[0]), abs(s[1])) > 1000 or np.hypot(s[2], s[3]) > self.enc.vmax:
                continue
            ax = [10 * np.floor(s[0] / 10) + np.array([0, 10.0]), 10 * np.floor(s[1] / 10) + np.array([0, 10.0]),
                  np.floor(s[2]) + np.array([0, 1.0]), np.floor(s[3]) + np.array([0, 1.0])]
            g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 4)
            i = np.clip(np.searchsorted(OMS, s[4]) - 1, 0, 5)
            for w in (OMS[i], OMS[i + 1]):
                A.append(np.column_stack([g, np.full(16, w)]))
                KD.append(np.zeros(16, np.int64))
                LP.append(np.full(16, self.lp[1] if abs(w) < 1e-9 else self.lp[2]))
            A.append(np.column_stack([g, np.zeros(16)]))
            KD.append(np.ones(16, np.int64))
            LP.append(np.full(16, self.lp[0]))
            K0.append(np.full(48, b))
        if not A:
            return None
        A, K0, KD, LP = np.concatenate(A), np.concatenate(K0), np.concatenate(KD), np.concatenate(LP)

        valid = ((np.max(np.abs(A[:, :2]), axis=1) <= self.S.area) &
                 ((A[:, 2]**2+A[:, 3]**2) <= self.enc.vmax**2))
        c = np.rint((A[:, :4] + (self.S.area, self.S.area, 22, 22)) / (10, 10, 1, 1)).astype(np.int64)
        w = np.where(KD == 1, 7, np.rint((A[:, 4] - OMS[0]) / (OMS[1] - OMS[0]))).astype(np.int64)
        key = (((((K0 + 0) * 8 + w) * 45 + c[:, 2]) * 45 + c[:, 3]) * 201 + c[:, 0]) * 201 + c[:, 1]
        if len(self.used):
            valid &= ~np.isin(key, self.used)
        if not valid.any():
            return None
        return A[valid], K0[valid], KD[valid], LP[valid], key[valid]

    def certify(self, arcs_now, b0):
        t = self.t
        cells = self._birth_cells(arcs_now, b0)
        if cells is None:
            return -np.inf, None, 0, -np.inf, None
        A, K0, KD, LP, key = cells
        tk = kd.join([self.confirm.fresh(A[KD == q], q, K0[KD == q] * DT, self.offset) for q in (0, 1)])
        o = np.concatenate([np.flatnonzero(KD == q) for q in (0, 1)])
        K0, LP = K0[o].astype(np.int64), LP[o]
        kd.causal(self.Q, K0, t, DT, *kd._args(tk), 1000.0, self.confirm.par, kd.BT_CERT, kd.SC, *self.geo, self.nul, self.nn)
        v = tk["lz"] + LP
        b = int(np.argmax(v))
        m = v[b] + math.log(np.exp(v - v[b]).sum())
        if m >= self.gate:
            q = self._plain(A[o], K0, KD[o], LP)
            self.refused += q < self.gate
            m = min(m, q)
        return m, kd.take(tk, np.array([b])), int(K0[b]), float(v[b]), key

    def _plain(self, A, K0, KD, LP):
        t, ring = self.t, self.Q.shape[0]
        ks = range(int(K0.min()), t + 1)
        if self.offset is self.offset_prior and not any(self.cut[k % ring] for k in ks):
            return np.inf
        Q = np.empty_like(self.Q)
        for k in ks:
            r = k % ring
            Q[r] = ac.quantise(ac.power_maps(self.S, self.raw[k])) if self.cut[r] else self.Q[r]


        tk = kd.join([self.confirm.fresh(A[KD == q], q, K0[KD == q] * DT, self.offset_prior) for q in (0, 1)])
        kd.causal(Q, K0, t, DT, *kd._args(tk), 1000.0, self.confirm.par, kd.BT_CERT, kd.SC, *self.geo, np.full_like(self.nul, -1e6), np.zeros_like(self.nn))
        v = tk["lz"] + LP
        return float(v.max() + math.log(np.exp(v - v.max()).sum()))

    def _declare(self):
        out = []
        while self.pool is not None and len(self.pool["lz"]):
            t0 = time.time()
            X = self._now(self.pool)
            best = None
            tried = []
            for i in np.argsort(-self.pool["lz"], kind="stable"):
                if len(tried) >= self.o["ncert"] or self.pool["lz"][i] < self.gate - self.lp[1] - 6.0:
                    break
                if any(abs(X[i, :2] - x[:2]).max() < 10 and abs(X[i, 2:4] - x[2:4]).max() < 1 for x in tried):
                    continue
                tried.append(X[i])
                m, tk, b, _, key = self.certify(X[i], int(self.pool["lo"][i]))
                if best is None or m > best[0]:
                    best = (m, tk, b, key)
            self.clock["cert"] += time.time() - t0
            self.top = max(self.top, best[0]) if best else self.top
            if best is None or best[0] < self.gate or len(out) >= 12:
                break
            m, tk, b, key = best
            self.used = np.union1d(self.used, key)
            self.n_labels += 1
            T = Track(self.n_labels, tk, [1.0], self.t, m)
            a, anc = kd.arcs(tk)[0], tk["anc"][0]
            for k in range(b, self.t + 1):
                s = ac.arc_states(a, k * DT - anc)
                if max(abs(s[0]), abs(s[1])) <= 1000:
                    T.states[k] = s if tk["u"].shape[1] == 5 else np.r_[s, tk["u"][0, 5:]]
            if self.o["accel"]:
                T.tk, T.w = motion13.initial(tk), np.array([.9, .1])
            self.tracks.append(T)
            out.append((self.t, T.label, m, b))
            self.dec.append((self.t, T.label, m, b, *ac.arc_states(a, self.t * DT - anc), a[4]))
            if self.offset is not None:
                self.offset = (tk["u"][0, 5:].copy(), tk["P"][0, 5:, 5:].copy())
            if not self.o["replay"]:
                self.barrier, self.pool = self.t + 1, None
                break
            t0 = time.time()


            first = max(b, self.t + 1 - self.cap) if self.o["remove_past"] else self.t
            for k in range(first, self.t + 1):
                self._map(k, self._taken(k))
            self.clock["map"] += time.time() - t0
            t0 = time.time()
            self._again()
            self.clock["dec"] += time.time() - t0
        return out

    def _again(self):
        p, parts = self.pool, []
        for w0, F in {(int(a), int(b)) for a, b in zip(p["w0"], p["F"])}:
            i = np.flatnonzero((p["w0"] == w0) & (p["F"] == F))
            kind = int(p["kind"][i[0]])
            tk = self.net.fresh(p["a0"][i], kind, p["anc"][i], self.offset)
            parts.append(self._decode(tk, w0, F, self.t))
        self.pool = self._merge(parts)


    def _spawn(self, T, time_):
        o = self.o
        b = int(np.argmax(T.w))
        tk = kd.take(T.tk, np.array([b]))
        a = kd.arcs(tk)[0]
        st, D = np.empty(4), np.empty((4, 5))
        kd._path(*a, time_ - tk["anc"][0], st, D)
        nx = tk["u"].shape[1]
        F = np.eye(nx)
        F[:4, :5] = D * kd.SC[None, :] / kd.SC[:4, None]
        P = F @ tk["P"][0] @ F.T
        P[:5, :5] += np.diag([(o["qp"] / 5) ** 2] * 2 + [(o["qv"] / 0.5) ** 2] * 2 + [o["qw"] ** 2])
        n = min(tk["n"][0], 64.0)
        u = np.zeros((1, nx))
        u[0, 5:] = tk["u"][0, 5:]
        return dict(a0=np.r_[st, np.clip(a[4], -OMS[-1], OMS[-1])][None], anc=np.array([time_]), u=u, P=P[None], Se=tk["Se"] * n / max(tk["n"][0], 1.0),
                    n=np.array([n]), lz=np.array([20.0]), kind=np.zeros(1, np.int64), e0=tk["e0"].copy())

    def _follow(self, Y):
        o, t = self.o, self.t
        S = self.S
        if o["accel"]:
            spawned = []
            for T in self.tracks:
                change = motion13.add_latent(self._spawn(T, (t-1)*DT), .5)
                motion13.predict(change, t*DT)
                spawned.append(change)
                motion13.predict(T.tk, t*DT)
        pred = [T.full(t * DT) for T in self.tracks]
        inside = [max(abs(p[0]), abs(p[1])) <= 1000 for p in pred]
        solid = [inside[j] and self.tracks[j].lo > -4 for j in range(len(pred))]
        B = {j: [atoms(S, pred[j], l) for l in range(S.L)] for j in range(len(pred)) if solid[j]} if len(pred) > 1 else {}
        for i, T in enumerate(self.tracks):
            if not inside[i]:
                T.lo = -1e9
                continue
            rest = [j for j in range(len(pred)) if j != i and solid[j]]
            own, used = node_of(S, pred[i]), []
            nul, nn = np.full((1, S.L, max(len(rest), 1), 2), -1e6, np.float32), np.array([len(rest) if o["share"] else 0])
            for q, j in enumerate(rest):
                nul[0, :, q] = node_of(S, pred[j])
            for l in range(S.L):
                y = Y[:, :, l]
                if rest:
                    b = np.concatenate([B[j][l] for j in rest], 1)
                    v = y.ravel()
                    c = np.linalg.lstsq(b.conj().T @ b, b.conj().T @ v, rcond=1e-3)[0]
                    y = (v - b @ c).reshape(S.Nsc, S.P)
                used.append(self.loc.put(y, l, own[l]))
                if nn[0]:
                    kd.whiten(self.loc.W[0, l], nul[0, l], nn[0])
            change = spawned[i] if o["accel"] else self._spawn(T, (t - 1) * DT)
            tk = kd.join([T.tk, change])
            if o["accel"]:
                condition = motion13.conditional(tk)
            w = np.r_[T.w * (1 - o["hazard"]), o["hazard"]]
            z = kd.read(self.continuation, self.geo, self.loc.W, [0], [t * DT], tk, nul=(nul, nn))[:, 0]
            if o["accel"]:
                motion13.update(tk, condition)
            for l, (a, b) in enumerate(used):
                self.loc.W[0, l][np.ix_(a, b)] = 0
            v = np.log(w) + z
            top = v.max()
            d = top + math.log(np.exp(v - top).sum())
            w = np.exp(v - d)
            keep = np.argsort(-w)[: o["nhyp"]]
            keep = keep[w[keep] > 1e-5]
            T.tk, T.w = kd.take(tk, keep), w[keep] / w[keep].sum()
            T.lo = min(T.lo, o["cap"]) + d
            T.lm += d
            T.states[t] = T.full(t * DT)
        if self.offset is not None and self.tracks:
            T = max(self.tracks, key=lambda q: q.lm)
            b = int(np.argmax(T.w))
            self.offset = (T.tk["u"][b, 5:].copy(), T.tk["P"][b, 5:, 5:].copy())

    def _tidy(self):
        o, t = self.o, self.t
        gone = {id(T) for T in self.tracks if T.lo < o["dead"]}
        L = sorted(self.tracks, key=lambda T: -T.lm)
        for i, A in enumerate(L):
            for B in L[i + 1:]:
                if id(A) in gone or id(B) in gone:
                    continue
                ks = [k for k in range(t, t - o["dup_n"], -1) if k in A.states and k in B.states]
                if len(ks) == o["dup_n"] and all(abs(A.states[k][:2] - B.states[k][:2]).max() < o["dup_x"] and
                                                 abs(A.states[k][2:4] - B.states[k][2:4]).max() < o["dup_v"] for k in ks):
                    gone.add(id(B))
        for T in self.tracks:
            if id(T) in gone:
                self.old.append(T)
        self.tracks = [T for T in self.tracks if id(T) not in gone]
        if o["endless"]:
            old = t - self.cap
            self.raw.pop(old, None)
            for T in self.tracks + self.old:
                T.states.pop(old, None)
            self.old = [T for T in self.old if T.states]
            self.used = self.used[self.used // (8 * 45 * 45 * 201 * 201) > old]


    def frame(self, Y, truth=None):
        if self.t + 1 >= self.o["H"] and not self.o["endless"]:
            raise ValueError("a scene of more than H frames needs endless=True")
        self.t += 1
        t, o = self.t, self.o
        if self.Q is None:
            self.Q = np.zeros((self.ring, self.S.L, 1024, 256), np.uint16)
        self.raw[t] = np.asarray(Y).astype(np.complex64)
        self.top = -np.inf
        t0 = time.time()
        self._follow(self.raw[t])
        self._tidy()
        self.clock["track"] += time.time() - t0
        t0 = time.time()
        self._map(t, self._taken(t))
        self.clock["map"] += time.time() - t0
        ring = self.Q.shape[0]
        parts = []
        if self.pool is not None and (o["endless"] or self.cap < o["H"]):
            valid = self.pool["lo"] >= t+1-self.cap
            self.pool = kd.take(self.pool,valid) if valid.any() else None
        if self.pool is not None:
            t0 = time.time()
            peak = self.pool["lz"].copy()
            kd.read(self.net, self.geo, self.Q, [t % ring], [t * DT], self.pool, nul=(self.nul, self.nn))
            parts.append(kd.take(self.pool, self.pool["lz"] > peak - o["drop"]))
            self.clock["dec"] += time.time() - t0
        if o["search"] == "net":
            for F, h in o["hop"].items():
                if t + 1 == F or (t + 1 > F and h and (t + 1 - F) % h == 0):
                    parts.append(self._window(F))
        elif truth is not None and t >= 1:
            for s, w in truth:
                c = np.r_[10 * np.round(s[:2] / 10), np.round(s[2:4]), OMS[np.argmin(np.abs(OMS - w))]]
                tk = self._decode(self.net.fresh(c[None], 0, t * DT), t, 1, t)
                parts.append(tk)
        parts = [p for p in parts if p is not None and len(p["lz"])]
        self.pool = self._merge(parts) if parts else None
        self._declare()
        rows = []
        for T in self.tracks:
            if t in T.states:
                self.track_rows.append(np.r_[t, T.label, T.states[t][:4], T.lo, T.lm, len(T.w), T.w.max(), *T.spread(t * DT)])
                if T.lo > 0:
                    rows.append(np.r_[T.label, T.states[t][:4], T.lm])
        self.per_frame.append((t, self.top, 0.0 if self.pool is None else self.pool["lz"].max(), 0 if self.pool is None else len(self.pool["lz"]), len(self.tracks)))
        return np.array(rows).reshape(-1, 6)

    def near(self, x, gate=(6.0, 6.0, 0.6, 0.6)):
        if self.pool is None:
            return -1, float("nan")
        i = np.flatnonzero((np.abs(self._now(self.pool)[:, :4] - x) < np.array(gate)).all(1))
        if not len(i):
            return -1, float("nan")
        v = self.pool["lz"][i].max()
        return int((self.pool["lz"] > v).sum()), float(v)
