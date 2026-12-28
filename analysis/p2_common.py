import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
GX, GV = 10.0, 1.0


def match(X, R):
    if not len(X) or not len(R):
        return []
    dx = np.hypot(X[:, None, 0] - R[None, :, 0], X[:, None, 1] - R[None, :, 1])
    dv = np.hypot(X[:, None, 2] - R[None, :, 2], X[:, None, 3] - R[None, :, 3])
    ok = (dx < GX) & (dv < GV)
    if not ok.any():
        return []
    a, b = linear_sum_assignment(np.where(ok, dx / GX + dv / GV, 1000.0))
    return [(int(i), int(j)) for i, j in zip(a, b) if ok[i, j]]


def gospa(X, R, c=50.0):
    n, m = len(X), len(R)
    if not n or not m:
        return float(np.sqrt(0.5 * c * c * (n + m)))
    d2 = (X[:, None, 0] - R[None, :, 0]) ** 2 + (X[:, None, 1] - R[None, :, 1]) ** 2
    g = np.maximum(c * c - d2, 0.0)
    a, b = linear_sum_assignment(-g)
    return float(np.sqrt(max(0.5 * c * c * (n + m) - g[a, b].sum(), 0.0)))


def cap(rep, K):
    if K is None or not len(rep):
        return rep
    keep = []
    for t in np.unique(rep[:, 0]):
        idx = np.flatnonzero(rep[:, 0] == t)
        if len(idx) > K:
            idx = idx[np.argsort(-rep[idx, 6], kind='stable')[:K]]
        keep.extend(idx.tolist())
    return rep[sorted(keep)]


def score(truth, rep, kc=None):
    truth = np.asarray(truth, float)
    n, K = truth.shape[:2]
    rep = np.asarray(rep, float).reshape(-1, 7)
    on = np.isfinite(truth[:, :, 0])
    lab = np.full((n, K), -1, np.int64)
    g = np.zeros(n)
    count = np.zeros(n, int)
    extra = 0
    fr = rep[:, 0].astype(int)
    for k in range(n):
        R = rep[fr == k]
        idx = np.flatnonzero(on[k])
        X = truth[k, idx]
        pr = match(X, R[:, 2:6])
        for i, j in pr:
            lab[k, idx[i]] = int(R[j, 1])
        extra += len(R) - len(pr)
        count[k] = len(R)
        g[k] = gospa(X, R[:, 2:6])
    hit = lab >= 0
    out = dict(frames=n, targets=K, gospa=float(g.mean()), gospa_t=g, count_t=count, alive_t=on.sum(1), extra=int(extra),
               labels=int(len(set(rep[:, 1].astype(int)))), any_report=int(len(rep) > 0))
    delays, founds, first = [], [], []
    for j in range(K):
        life = np.flatnonzero(on[:, j])
        h = hit[life, j]
        d = int(np.argmax(h)) if h.any() else len(life)
        delays.append(d); founds.append(int(h.any()))
    out.update(delays=delays, founds=founds, delay=float(np.mean(delays)) if K else np.nan, found=float(np.mean(founds)) if K else np.nan,
               cover=float(hit[on].mean()) if K and on.any() else np.nan)
    if kc is not None and K == 2:
        both = hit.all(1)
        seg = lab[kc - 1:]
        out['through'] = int(both[kc - 1:].all() and (seg == seg[0]).all() and (count[kc - 1:] == 2).all())
        pre, post = np.flatnonzero(both[:kc]), kc + np.flatnonzero(both[kc:])
        out['swapped'] = int(len(pre) and len(post) and (lab[pre[-1]] == lab[post[0]][::-1]).all())
    return out


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return z['truth'], z['reports'], json.loads(str(z['summary']))


@lru_cache(maxsize=None)
def tau(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))['tau']


def view(meta, rep, rule, thresholds=DATA / 'thresholds.json'):
    if meta['level'] == 'kite':
        return rep
    if rule == 'own':
        return rep[rep[:, 6] > 0]
    key = meta['arm'] if meta.get('told_mean_db') is None else '%s@%s' % (meta['arm'], meta['told_mean_db'])
    return rep[rep[:, 6] > tau(thresholds)[key]]


def boot(x, strata=None, B=10000, seed=20261228, q=(2.5, 97.5)):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if strata is None:
        m = rng.choice(x, (B, len(x))).mean(1)
        return float(x.mean()), float(np.percentile(m, q[0])), float(np.percentile(m, q[1]))
    strata = np.asarray(strata)
    parts = [x[strata == s] for s in np.unique(strata)]
    m = np.mean([rng.choice(p, (B, len(p))).mean(1) for p in parts], 0)
    return float(np.mean([p.mean() for p in parts])), float(np.percentile(m, q[0])), float(np.percentile(m, q[1]))
