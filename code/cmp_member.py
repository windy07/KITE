import numpy as np
from scipy.special import expit

import cmp_common as cc
import ps_core as pc


def log_lr_unknown(p, b1, b2):
    p = np.asarray(p, dtype=float)
    d = 1.0 / (1.0 + b1) - 1.0 / (1.0 + b2)
    a = p * d
    ratio = np.divide(-np.expm1(-a), a, out=np.ones_like(a), where=a != 0)
    return p * (b2 / (1.0 + b2)) + np.log(ratio) + np.log(d / np.log((1.0 + b2) / (1.0 + b1)))


def log_lr_known(p, b):
    return p * b / (1.0 + b) - np.log1p(b)


def white_acceleration(X, dt, q, rng):
    e = rng.standard_normal((len(X),4))
    dv = np.sqrt(dt * q) * e[:,:2]
    dx = 0.5 * dt * dv + np.sqrt(q * dt**3 / 12.) * e[:,2:]
    return np.column_stack((X[:,:2] + dt * X[:,2:] + dx, X[:,2:] + dv))


class MeMBerTBD:
    def __init__(self, S, n_birth=100, r_birth=None, p_surv=0.99, q=0.5, l_max=3000,
                 l_min=1000, t_prune=None, n_max=300, snr_db=(1.,16.), known_snr=None,
                 lo_out=-12., seed=0, dt=cc.DT):
        self.S, self.dt = S, dt
        if r_birth is None:
            r_birth = 1.0 / (30 * S.xgrid.size**2 * S.vgrid.size**2)
        self.lo_birth = cc.logit(r_birth)
        self.lo_prune = self.lo_birth - 8. if t_prune is None else cc.logit(t_prune)

        self.n_birth, self.p_surv, self.q = n_birth, p_surv, q
        self.l_max, self.l_min, self.n_max = l_max, l_min, n_max
        self.b = tuple(10 ** (np.array(snr_db) / 10) - 1)
        self.known, self.lo_out = known_snr, lo_out
        self.rng = np.random.default_rng(seed)
        self.X = np.empty((0,4))
        self.label = np.empty(0, int)
        self.lo = np.empty(0)
        self.sizes = np.empty(0, int)
        self.n_labels = 0
        self.expected_count = 0.

    def predict(self):
        if len(self.lo):
            self.lo += np.log(self.p_surv) - np.logaddexp(0., self.lo + np.log1p(-self.p_surv))
            self.X = white_acceleration(self.X,self.dt,self.q,self.rng)
        if not len(self.sizes):
            return np.empty((0,4))
        start = np.cumsum(self.sizes) - self.sizes
        return np.add.reduceat(self.X,start,axis=0) / self.sizes[:,None]

    def birth(self, means, std):
        n = len(means)
        if not n:
            return
        count = max(self.l_min, round(self.l_max * expit(self.lo_birth)))
        samples = np.repeat(means,count,axis=0) + self.rng.standard_normal((n*count,4)) * std
        self.X = np.concatenate((self.X,samples))
        self.sizes = np.r_[self.sizes,np.full(n,count,int)]
        self.lo = np.r_[self.lo,np.full(n,self.lo_birth)]
        self.label = np.r_[self.label,self.n_labels+1+np.arange(n)]
        self.n_labels += n

    def update(self, powers, suppress=True, observed=None):
        if not len(self.lo):
            self.expected_count = 0.
            return np.empty((0,6))
        ratios = (log_lr_known(powers,self.known) if self.known is not None
                  else log_lr_unknown(powers,*self.b))
        if observed is not None:
            ratios[~observed] = 0.
        logq = ratios.sum(axis=0)

        start = np.cumsum(self.sizes) - self.sizes
        top = np.maximum.reduceat(logq,start)
        scaled = np.exp(logq - np.repeat(top,self.sizes))
        totals = np.add.reduceat(scaled,start)
        self.lo += top + np.log(totals / self.sizes)
        weights = scaled / np.repeat(totals,self.sizes)
        means = np.add.reduceat(weights[:,None]*self.X,start,axis=0)
        ix = np.argsort(-self.lo,kind="stable")[:self.n_max]
        ix = ix[self.lo[ix] >= self.lo_prune]
        if suppress:

            pick = cc.keep_separate(means[ix],np.empty((0,4)),len(ix),20.,1.5,True)
            ix = ix[pick]
        self.expected_count = float(expit(self.lo[ix]).sum())
        rows = np.column_stack((self.label[ix],means[ix],self.lo[ix]))
        counts = np.maximum(self.l_min, np.floor(self.l_max*expit(self.lo[ix])).astype(int))
        samples = np.empty((counts.sum(),4))
        pos = 0
        for i,n in zip(ix,counts):
            at = start[i]
            pick = cc.systematic(weights[at:at+self.sizes[i]],n,self.rng)
            samples[pos:pos+n] = self.X[at+pick]
            pos += n
        self.X, self.sizes = samples, counts
        self.lo, self.label = self.lo[ix], self.label[ix]
        return rows[rows[:,5]>=self.lo_out]

    def frame(self, Y):

        predicted = self.predict()
        F = pc.rdmaps(self.S,Y)
        cells,_ = cc.birth_cells(self.S,F,self.n_birth,predicted)
        self.initial_proposals = cells
        self.birth(cells,np.array([5.,5.,.5,.5]))
        return self.update(cc.read(self.S,F,self.X,nearest=True))
