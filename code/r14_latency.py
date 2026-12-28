import argparse
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def child(n, scenes):
    import numpy as np
    import kite_tracker as kk
    import r14_scenes as sc
    rows = []
    for i in range(700001, 700001 + scenes):
        S, tr, F = sc.load("dense", i, 0, 60)
        E = kk.Kite(S, os.path.join(HERE, "..", "model"), H=60)
        for k, Y in enumerate(F):
            Y = np.ascontiguousarray(Y)
            c = dict(E.clock)
            t = time.perf_counter()
            E.frame(Y)
            rows.append([i, k, time.perf_counter() - t] + [E.clock[q] - c[q] for q in ("map", "enc", "dec", "cert", "track")])
    print("ROWS " + json.dumps(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out", "latency.json"))
    ap.add_argument("--threads", default="1,2,4,8,16,32")
    ap.add_argument("--scenes", type=int, default=2)
    ap.add_argument("--child", type=int, default=0)
    a = ap.parse_args()
    if a.child:
        child(a.child, a.scenes)
        sys.exit()
    res = dict(columns=["scene", "frame", "seconds", "maps", "encoder", "decoder", "certificate", "tracks"], machine=platform.processor(), processors=os.cpu_count(), runs={})
    for n in [int(x) for x in a.threads.split(",")]:
        if n > (os.cpu_count() or 1):
            continue
        env = dict(os.environ, NUMBA_NUM_THREADS=str(n), OMP_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "--child", str(n), "--scenes", str(a.scenes)], env=env, cwd=HERE, capture_output=True, text=True)
        line = [q for q in r.stdout.splitlines() if q.startswith("ROWS ")]
        if r.returncode or not line:
            raise RuntimeError(f"{n} threads failed: {r.stderr[-1200:]}")
        rows = json.loads(line[0][5:])
        res["runs"][n] = rows
        t = sorted(x[2] for x in rows if x[1] >= 8)
        print("%3d threads: median %.3f s, 95 %% quantile %.3f s per frame" % (n, t[len(t) // 2], t[int(0.95 * len(t))]), flush=True)
    json.dump(res, open(a.out, "w"))
