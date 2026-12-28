import numpy as np

import ps_core as pc


def exact_u(S, R, th):
    p = np.array([abs(np.vdot(pc.atom(S, th, l).ravel(), R[:, :, l].ravel())) ** 2 for l in range(S.L)])
    return float(p.sum()), p


def ml_refine(S, R, th0, prior=None, sig=(10.0, 2.0), maxit=12):
    th0 = np.array(th0, float).reshape(-1, 4)
    if len(th0) == 0:
        return th0
    pr = None
    if prior is not None:
        J = np.diag(np.tile([sig[0] ** -2, sig[0] ** -2, sig[1] ** -2, sig[1] ** -2], len(th0)))
        pr = (np.array(prior, float).reshape(-1, 4), J)
    return pc.slide(S, R, th0, prior=pr, maxit=maxit)[0]


def _basis(S, th, l, rank):
    A = pc.atom(S, th, l)
    if rank == 1:
        return A.reshape(-1, 1)
    kc = S.k - S.k.mean()
    tc = S.tp - S.tp.mean()
    return np.stack([A, A * (kc / np.sqrt(np.mean(kc ** 2)))[:, None], A * (tc / np.sqrt(np.mean(tc ** 2)))[None, :]],
                    axis=-1).reshape(S.N, 3)


def project(S, Y, TH, ranks, ridge=1e-9, each=True):
    TH = np.array(TH, float).reshape(-1, 4)
    K = len(TH)
    R = Y.copy()
    own = [Y.copy() for _ in range(K)] if each else []
    power = np.zeros((K, S.L))
    if K == 0:
        return R, own, power
    owner = np.concatenate([np.full(r, i) for i, r in enumerate(ranks)])
    first = np.concatenate([[0], np.cumsum(ranks)[:-1]])
    for l in range(S.L):
        B = np.concatenate([_basis(S, TH[i], l, ranks[i]) for i in range(K)], axis=1)
        y = Y[:, :, l].ravel()
        G = B.conj().T @ B
        c = B.conj().T @ y
        a = np.linalg.solve(G + ridge * np.eye(len(c)), c)
        R[:, :, l] = (y - B @ a).reshape(S.Nsc, S.P)
        power[:, l] = np.abs(a[first]) ** 2
        if each and K > 1:
            for i in range(K):
                q = owner != i
                ai = np.linalg.solve(G[np.ix_(q, q)] + ridge * np.eye(int(q.sum())), c[q])
                own[i][:, :, l] = (y - B[:, q] @ ai).reshape(S.Nsc, S.P)
    return R, own, power


def candidates(S, B, I, n=12):
    idx = np.argwhere(pc.regional_max(B) & (B > 0))
    o = np.argsort(-B[idx[:, 0], idx[:, 1]], kind="stable")[:n]
    nv = S.vgrid.size
    return np.array([[S.xgrid[idx[q, 0]], S.xgrid[idx[q, 1]], S.vgrid[I[idx[q, 0], idx[q, 1]] // nv],
                      S.vgrid[I[idx[q, 0], idx[q, 1]] % nv]] for q in o]).reshape(-1, 4)
