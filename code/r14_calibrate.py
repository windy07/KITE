import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = {"member": -3.7792284255806474, "bp": -4.366329757446478, "epf": 2.5602562875878587, "dpa4": -6.0824806372746485, "plotdp": 13.206194889407643}


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    a = ap.parse_args()
    path = os.path.join(a.out, "thresholds.json")
    tau, n_scenes, top = dict(FROZEN), {k: 600 for k in FROZEN}, {}
    for f in sorted(glob.glob(os.path.join(a.out, "CAL*", "null_*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        with np.load(f, allow_pickle=False) as z:
            s, score = json.loads(str(z["summary"])), z["reports"][:, 6]
        top.setdefault("%s@%d" % (s["arm"], s["snr"]) if s["snr"] else s["arm"], []).append(score)
    false = {}
    for k, v in sorted(top.items()):
        if len(v) < 20:
            print(k, "not calibrated:", len(v), "scenes")
            continue
        m = np.array([x.max(initial=-1e9) for x in v])
        tau[k], n_scenes[k] = float(np.sort(m)[::-1][int(0.05 * len(v))]), len(v)
        false[k] = float(np.mean([(x > tau[k]).sum() for x in v]))
        print("%-16s %d scenes, threshold %8.4f, %d scenes above it, %d above zero" % (k, len(v), tau[k], int((m > tau[k]).sum()), int((m > 0).sum())))
    if os.path.exists(path):
        old = json.load(open(path))["tau"]
        changed = [k for k in old if k in tau and abs(old[k] - tau[k]) > 1e-9]
        if changed:
            raise SystemExit("thresholds exist and differ (%s): use a fresh copy of the package" % ", ".join(changed))
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(dict(tau=tau, scenes=n_scenes, false_reports_per_scene=false,
                       rule="strict exceedance of descending order statistic floor(n*0.05)+1", frames=30), stream, indent=1)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
