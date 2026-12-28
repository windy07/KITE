import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def summary(p):
    import numpy as np
    with np.load(p, allow_pickle=False) as z:
        return json.loads(str(z["summary"]))


def align_births(births, labels, again, published):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    left = births[np.isin(births[:, 1], list(labels))]
    right = again[np.isin(again[:, 1], published)]
    if not len(left) or not len(right):
        return {}
    d = np.linalg.norm(left[:, None, 4:6] - right[None, :, 4:6], axis=2)
    ok = (d < 30) & (np.abs(left[:, None, 0] - right[None, :, 0]) <= 2)


    cost = np.where(ok, d, 30 * (min(d.shape) + 1))
    i, j = linear_sum_assignment(cost)
    return {int(left[u, 1]): right[v] for u, v in zip(i, j) if ok[u, v]}


def main():
    import numpy as np
    import r13_pool
    import r14_run as run
    import r14_scenes as sc
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    jobs = {}
    for p in sorted(glob.glob(os.path.join(out, "*", "*_kite.npz"))):
        b = os.path.basename(os.path.dirname(p))
        if b == "ORIGIN":
            continue
        s = summary(p)
        if s["level"] == "kite" and s["targets"] and s["never_labels"]:
            jobs[p] = (out, "ORIGIN", "kite", s["family"], s["snr"], s["i"], "kite", s["frames"], 1)
    os.environ["NUMBA_NUM_THREADS"] = "1"
    todo = [j for j in jobs.values() if not os.path.exists(run.name_of(*j[:2], *j[3:7]))]
    print(len(jobs), "scenes with a label that never matched,", len(todo), "to run", flush=True)
    for _ in r13_pool.run(run.one, todo, a.workers):
        pass
    rows = []
    for p, j in jobs.items():
        with np.load(p, allow_pickle=False) as z:
            rep, tr, births, s = z["reports"], z["truth"], z["births"], json.loads(str(z["summary"]))
        with np.load(run.name_of(*j[:2], *j[3:7]), allow_pickle=False) as z:
            again, published = z["births"], np.unique(z["reports"][:, 1])
        import r14_score as rs
        n = len(tr)
        right = set()
        for k in range(n):
            R = rep[rep[:, 0] == k]
            idx = np.flatnonzero(np.isfinite(tr[k, :, 0]))
            right |= {int(R[q, 1]) for _, q in rs.match(tr[k, idx], R[:, 2:6])}
        never = set(rep[:, 1].astype(int)) - right
        if len(never) != s["never_labels"]:
            raise ValueError("unmatched-label count differs from scene summary: " + p)
        matched = align_births(births, never, again, published)
        for l in sorted(never):
            b = births[births[:, 1] == l][0]
            same = matched.get(l)
            k = int(b[0])
            idx = np.flatnonzero(np.isfinite(tr[k, :, 0]))
            d = np.hypot(tr[k, idx, 0] - b[4], tr[k, idx, 1] - b[5]).min() if len(idx) else float("nan")
            rows.append(dict(block=s["block"], family=s["family"], snr=s["snr"], i=s["i"], frames=n, label=l, frame=k, birth=int(b[3]), log_m=round(float(b[2]), 3),
                             reports=int((rep[:, 1] == l).sum()), nearest_target_m=round(float(d), 1), origin="noise" if same is not None else "targets",
                             mute_label=int(same[1]) if same is not None else "",
                             log_m_noise_only=round(float(same[2]), 3) if same is not None else ""))
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    with open(os.path.join(out, "tables", "origin.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["block", "family", "snr", "i", "frames", "label", "frame", "birth", "log_m", "reports", "nearest_target_m", "origin", "mute_label", "log_m_noise_only"])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "labels:", sum(r["origin"] == "noise" for r in rows), "born of noise,", sum(r["origin"] == "targets" for r in rows), "need the targets")


if __name__ == "__main__":
    main()
