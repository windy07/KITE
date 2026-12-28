import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_X, GATE_V = 10.0, 1.0


def stack(seq):
    rows = [np.column_stack([np.full(len(a), k), a]) for k, a in enumerate(seq) if len(a)]
    return np.vstack(rows) if rows else np.empty((0, 7))


def match(X, R):
    if not len(X) or not len(R):
        return []
    dx = np.hypot(X[:, None, 0] - R[None, :, 0], X[:, None, 1] - R[None, :, 1])
    dv = np.hypot(X[:, None, 2] - R[None, :, 2], X[:, None, 3] - R[None, :, 3])
    ok = (dx < GATE_X) & (dv < GATE_V)
    if not ok.any():
        return []
    a, b = linear_sum_assignment(np.where(ok, dx / GATE_X + dv, 1000.0))
    return [(int(i), int(j)) for i, j in zip(a, b) if ok[i, j]]


def gospa(X, R, c):
    n, m = len(X), len(R)
    if not n or not m:
        return np.sqrt(0.5 * c * c * (n + m))
    d2 = (X[:, None, 0] - R[None, :, 0]) ** 2 + (X[:, None, 1] - R[None, :, 1]) ** 2
    g = np.maximum(c * c - d2, 0.0)
    a, b = linear_sum_assignment(-g)
    return float(np.sqrt(max(0.5 * c * c * (n + m) - g[a, b].sum(), 0.0)))


def score(truth, reports, kc=None):
    truth = np.asarray(truth, float)
    n, K = truth.shape[:2]
    reports = np.asarray(reports, float).reshape(-1, 7)
    on = np.isfinite(truth[:, :, 0])
    lab = np.full((n, K), -1, np.int64)
    g = np.zeros((n, 3))
    extra_rows, count = [], np.zeros(n, int)
    fr = reports[:, 0].astype(int)
    for k in range(n):
        R = reports[fr == k]
        if len(set(R[:, 1])) != len(R):
            raise ValueError("a label is used twice in one frame")
        idx = np.flatnonzero(on[k])
        X = truth[k, idx]
        pairs = match(X, R[:, 2:6])
        for i, j in pairs:
            lab[k, idx[i]] = int(R[j, 1])
        used = {j for _, j in pairs}
        extra_rows += [(k, int(R[j, 1])) for j in range(len(R)) if j not in used]
        count[k] = len(R)
        g[k] = [gospa(X, R[:, 2:6], c) for c in (50.0, 25.0, 10.0)]
    hit = lab >= 0
    all_labels = set(reports[:, 1].astype(int))
    right = set(lab[hit].tolist())
    out = dict(frames=n, targets=K, any_report=int(len(reports) > 0), reports=len(reports), gospa50=float(g[:, 0].mean()), gospa25=float(g[:, 1].mean()),
               gospa10=float(g[:, 2].mean()), extra=len(extra_rows), labels=len(all_labels), never_labels=len(all_labels - right),
               any_never=int(bool(all_labels - right)), first_report=int(fr.min()) if len(fr) else n)

    end = {j: int(np.flatnonzero(on[:, j])[-1]) for j in range(K) if on[:, j].any()}
    tail = never = 0
    for k, l in extra_rows:
        if l not in right:
            never += 1
            continue
        past = np.argwhere(lab[:k + 1] == l)
        if len(past) and end[int(past[-1][1])] < k:
            tail += 1
    out.update(extra_never=never, extra_tail=tail, extra_other=len(extra_rows) - never - tail)
    first_frame = {}
    for k, l in zip(fr, reports[:, 1].astype(int)):
        first_frame.setdefault(l, k)
    out["first_wrong"] = int(sum(not (lab[k] == l).any() for l, k in first_frame.items()))
    if K:
        delays, covers, founds, before, after, tails, switches = [], [], [], 0, 0, [], 0
        for j in range(K):
            life = np.flatnonzero(on[:, j])
            h = hit[life, j]
            d = int(np.argmax(h)) if h.any() else len(life)
            delays.append(d)
            covers.append(float(h.mean()) if len(life) else 0.0)
            founds.append(int(h.any()))
            before += d
            after += int(len(life) - d - h.sum())
            ls = lab[life, j][h]
            switches += int((np.diff(ls) != 0).sum())
            if h.any() and life[-1] + 1 < n:
                tails.append(int((fr[reports[:, 1] == ls[-1]] > life[-1]).sum()))
            else:
                tails.append(-1)
        out.update(delay=float(np.mean(delays)), cover=float(hit[on].mean()), found=float(np.mean(founds)), missed_before=int(before), missed_after=int(after),
                   target_frames=int(on.sum()), matched_frames=int(hit.sum()), switches=switches, count_error=float(np.abs(count - on.sum(1)).mean()),
                   clean_last=int(hit[-1][on[-1]].all() and count[-1] == on[-1].sum()), delays=delays, covers=[round(c, 4) for c in covers], founds=founds, tails=tails)
    if kc is not None and K == 2:
        both = hit.all(1)
        pre, post = np.flatnonzero(both[:kc]), kc + np.flatnonzero(both[kc:])
        seg = lab[kc - 1:]
        out.update(kc=int(kc), both_before=int(len(pre) > 0), both_at_meet=int(both[kc - 1]), first_both=int(np.argmax(both)) if both.any() else n,
                   through=int(both[kc - 1:].all() and (seg == seg[0]).all() and (count[kc - 1:] == 2).all()),
                   swapped=int(len(pre) and len(post) and (lab[pre[-1]] == lab[post[0]][::-1]).all()), kept=int(len(pre) and len(post) and (lab[pre[-1]] == lab[post[0]]).all()))
    return out


if __name__ == "__main__":

    import glob
    import json
    import os
    import sys
    old = dict(delay="delay_1", cover="cover_1", gospa50="gospa50", extra="extra", never_labels="never_right_labels", found="found_frac", clean_last="clean_last",
               through="through_kc", both_before="both_before", switches="id_changes")
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*.npz")))
    files = files[:: max(1, len(files) // int(sys.argv[2] if len(sys.argv) > 2 else 50))]
    bad = 0
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            s, tr, rep = json.loads(str(z["summary"])), z["truth"], z["reports"]
        m = score(tr, rep, s.get("kc"))
        d = {k: (m[k], s[v]) for k, v in old.items() if k in m and s.get(v) is not None and abs(m[k] - s[v]) > 1e-6}
        bad += bool(d)
        if d:
            print(os.path.basename(f), d)
    print(len(files), "files,", bad, "with a difference")
