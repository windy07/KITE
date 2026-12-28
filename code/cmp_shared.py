import importlib

import numpy as np

import arc_core as ac
import cmp_common as cc
import kite_decoder as kd
import kite_tracker as kk
import ps_core as pc

NONE4 = np.empty((0, 4))


class Tokens(kk.Kite):

    def _declare(self):
        return []

    def best(self, S, n, taken, rx=15.0, rv=1.5):
        if self.pool is None:
            return np.empty(0, int), NONE4
        o = np.argsort(-self.pool["lz"], kind="stable")
        X = self._now(self.pool)[o, :4]
        ok = (np.abs(X[:, :2]).max(1) <= S.area) & (np.hypot(X[:, 2], X[:, 3]) <= 22)
        o, X = o[ok], X[ok]
        keep = cc.keep_separate(np.ascontiguousarray(X), np.asarray(taken, float).reshape(-1, 4), n, rx, rv, True)
        return o[keep], X[keep]

    def proposals(self, S, n, taken, rx=15.0, rv=1.5):
        i, X = self.best(S, n, taken, rx, rv)
        return X, self.pool["lz"][i] if len(i) else np.empty(0)

    def beginnings(self, S, n, taken):
        i, _ = self.best(S, n, taken)
        if not len(i):
            return np.empty(0, int), NONE4
        a, b = kd.arcs(self.pool)[i], self.pool["lo"][i].astype(int)
        return b, ac.arc_states(a, b * kk.DT - self.pool["anc"][i])[:, :4]


class WithProposals:

    def __init__(self, S, cls, folder, H, seed, enc="encoder.npz", dec="decoder.npz", **kw):
        self.S, self.E = S, Tokens(S, folder, H=H, enc=enc, dec=dec)
        self.M = cls(S, seed=seed, **kw)
        self.lattice = cls.__name__ == "ExtendedPF"

    def births(self, S, F, n, taken=(), rx=15.0, rv=1.5):
        X, v = self.E.proposals(S, n, taken, rx, rv)
        if self.lattice and len(X):
            X = np.column_stack([np.clip(10 * np.round(X[:, :2] / 10), -S.area, S.area), np.clip(np.round(X[:, 2:]), -22, 22)])
            _, i = np.unique(X, axis=0, return_index=True)
            X, v = X[np.sort(i)], v[np.sort(i)]
        return X, v

    def frame(self, Y):
        self.E.frame(Y)
        own, cc.birth_cells = cc.birth_cells, self.births
        try:
            return self.M.frame(Y)
        finally:
            cc.birth_cells = own


class WithReplay:

    def __init__(self, S, cls, folder, H, seed, enc="encoder.npz", dec="decoder.npz", history=True, **kw):
        self.history = history
        if cls.__name__ != "MeMBerTBD":
            raise ValueError("reading back is written for the multi-Bernoulli filter")
        self.S, self.E, self.cls, self.seed, self.kw = S, Tokens(S, folder, H=H, enc=enc, dec=dec), cls, seed, kw
        self.M = cls(S, seed=seed, **kw)

    @staticmethod
    def _means(M):
        if not len(M.lo):
            return NONE4
        return np.add.reduceat(M.X, np.cumsum(M.sizes) - M.sizes, axis=0) / M.sizes[:, None]

    def _look_back(self, b, X):
        S, E, t = self.S, self.E, self.E.t
        F = self.cls(S, seed=[self.seed, t], **self.kw)
        for u in range(int(b.min()), t + 1):
            F.predict()
            F.birth(X[b == u], np.array([5.0, 5.0, 0.5, 0.5]))
            F.update(cc.read(S, pc._wrap(E.Q[u % E.Q.shape[0]] / 256.0), F.X, nearest=True), suppress=False)
        return F

    def frame(self, Y):
        M, E = self.M, self.E
        E.frame(Y)
        own, cc.birth_cells = cc.birth_cells, lambda S, F, n, taken=(), rx=15.0, rv=1.5: (NONE4, np.empty(0))
        try:
            rows = M.frame(Y)
        finally:
            cc.birth_cells = own
        if self.history:
            b, X = E.beginnings(self.S, M.n_birth, self._means(M))
        else:


            _, X = E.best(self.S, M.n_birth, self._means(M))
            b = np.full(len(X), E.t, int)
        if not len(b):
            return rows
        F = self._look_back(b, X)
        if not len(F.lo):
            return rows
        o = np.argsort(-F.lo, kind="stable")
        keep = o[cc.keep_separate(np.ascontiguousarray(self._means(F)[o]), self._means(M), len(o), 20.0, 1.5, True)]
        n = len(keep)
        if not n:
            return rows
        lab, mean, start = M.n_labels + 1 + np.arange(n), self._means(F)[keep], np.cumsum(F.sizes) - F.sizes
        M.n_labels += n
        M.X = np.concatenate([M.X] + [F.X[start[i]:start[i] + F.sizes[i]] for i in keep])
        M.sizes, M.lo, M.label = np.r_[M.sizes, F.sizes[keep]], np.r_[M.lo, F.lo[keep]], np.r_[M.label, lab]
        new = np.column_stack([lab, mean, F.lo[keep]])
        return np.concatenate([rows, new[new[:, 5] >= M.lo_out]])


PUBLISHED = {"bp": ("cmp_bp", "BPTBD"), "member": ("cmp_member", "MeMBerTBD"), "epf": ("cmp_epf", "ExtendedPF"), "dpa4": ("cmp_dpa", "FourPredecessor"),
             "plotdp": ("cmp_grossi", "PlotDP")}


def published(name, strength):
    name, _, told = name.partition("-")
    cls = getattr(importlib.import_module(PUBLISHED[name][0]), PUBLISHED[name][1])
    e = 16384 * 10 ** (strength / 10)
    return cls, {"member": dict(known_snr=e * 13 / 12), "bp": dict(g_max=4 * e)}[name] if told else {}


def build(arm, S, folder, H, seed, strength):
    name, _, part = arm.partition("+")
    cls, kw = published(name, strength)
    if not part:
        return cls(S, seed=seed, **kw)
    if part == "R0":
        return WithReplay(S, cls, folder, H, seed, history=False, **kw)
    return dict(P=WithProposals, R=WithReplay)[part](S, cls, folder, H, seed, **kw)
