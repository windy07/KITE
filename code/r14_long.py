import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.path.join(HERE, "..", "model")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def package_hashes():
    out = {}
    for d in ("code", "model"):
        for r, _, f in os.walk(os.path.join(HERE, "..", d)):
            for x in sorted(f):
                if "__pycache__" not in r and not x.endswith((".pyc", ".tmp")) and x != "thresholds.json":
                    p = os.path.join(r, x)
                    out[os.path.relpath(p, os.path.join(HERE, "..")).replace("\\", "/")] = sha(p)
    return out


def verify():
    import numpy as np
    import kite_tracker as kk
    import r14_run as run
    import r14_scenes as sc
    import r14_score as rs
    z = np.load(os.path.join(MODEL, "regression_r14.npz"), allow_pickle=False)
    bad = 0
    for q, (fam, snr, i, n, arm) in enumerate(json.loads(str(z["keys"]))):
        S, tr, F = sc.load(fam, i, snr, n)
        E = kk.Kite(S, os.path.abspath(MODEL), H=60 if n >= 60 else 30, **run.ARMS[arm])
        r, o = rs.stack([E.frame(np.ascontiguousarray(sc.prep(S, Y, fam))) for Y in F]), z["r%d" % q]
        same = r.shape == o.shape and np.array_equal(r[:, :2], o[:, :2]) and float(np.abs(r[:, 2:6] - o[:, 2:6]).max(initial=0)) < 0.05
        print("verify", fam, snr, i, arm, "same reports" if same else "DIFFERENT", r.shape, o.shape, flush=True)
        bad += not same
    return bad


def main(argv=None, host=None):
    ap = argparse.ArgumentParser(description="Run or resume the end-to-end CPU experiment.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--workers", type=int, default=max(1, int(0.73 * (os.cpu_count() or 1))))
    ap.add_argument("--tiers", default="1,2,3")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    import r14_plan as rp
    import r14_run as run
    if a.list:
        subprocess.run([sys.executable, "-B", "r14_plan.py"], cwd=HERE)
        return
    out = os.path.abspath(a.out)
    st, theory = os.path.join(out, "stages"), os.path.abspath(os.path.join(out, "..", "theory"))
    os.makedirs(st, exist_ok=True)
    os.makedirs(theory, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    done = lambda n: os.path.exists(os.path.join(st, n))

    def stamp(name, text=""):
        with open(os.path.join(st, name), "w", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")

    def call(args):
        print(time.strftime("[%m-%d %H:%M:%S] >"), " ".join(args), flush=True)
        if host:
            host.call(args, env)
        else:
            subprocess.run([sys.executable, "-B"] + args, cwd=HERE, env=env, check=True)

    h = package_hashes()
    if done("verify"):
        old = json.load(open(os.path.join(out, "package.json")))
        new = [k for k in old.keys() | h.keys() if old.get(k) != h.get(k)]
        if new:
            raise SystemExit("the package has changed since the run began: " + ", ".join(new[:8]) + " -- use a fresh --out")
    else:
        os.environ["NUMBA_NUM_THREADS"] = "4"
        bad = verify()
        if bad:
            raise SystemExit("the code does not reproduce the stored scenes")
        json.dump(h, open(os.path.join(out, "package.json"), "w"), indent=1)
        stamp("verify", "%d files, revision %s" % (len(h), run.REVISION))
    if not done("laws"):
        call(["r14_theory.py", "--out", theory, "--what", "laws"])
        stamp("laws")
    if not done("fair"):
        os.makedirs(os.path.join(out, "tables"), exist_ok=True)
        call(["r14_fair.py", "--out", os.path.join(out, "tables", "fair.json")] + (["--scenes", "2", "--tokens", "2000"] if a.smoke else ["--scenes", "40"]))
        stamp("fair")

    def blocks(plan, names, threads=1):
        if host:
            host.blocks(plan, names)
            return
        for b in names:
            if done("block_" + b):
                continue
            jobs = run.jobs_of({b: plan[b]}, out)
            call(["r14_run.py", "--plan", "small" if a.smoke else "long", "--only", b, "--out", out, "--workers", str(a.workers), "--threads", str(threads)])
            miss = [j for j in jobs if not os.path.exists(run.name_of(*j[:2], *j[3:7]))]
            if miss:
                raise SystemExit("block %s: %d scenes missing" % (b, len(miss)))
            stamp("block_" + b, "%d scenes" % len(jobs))

    plan = rp.SMALL if a.smoke else rp.LONG
    if not done("thresholds"):
        blocks(plan, [b for b in plan if b.startswith("CAL")])
        call(["r14_calibrate.py", "--out", out])
        stamp("thresholds")
    if not done("clocks"):
        if a.smoke:
            call(["r14_theory.py", "--out", theory, "--what", "clocks", "--plan", "small", "--workers", str(a.workers)])
        else:
            for t in ("tier1", "tier3"):
                call(["r14_theory.py", "--out", theory, "--what", "clocks", "--plan", t, "--workers", str(a.workers)])
        stamp("clocks", "predictions written before the runs")
    if a.smoke:
        blocks(plan, [b for b in plan if not b.startswith("CAL")])
    else:
        for t in [int(x) for x in a.tiers.split(",")]:
            blocks(plan, list(rp.TIER[t]))
            call(["r14_analyse.py", "--out", out, "--theory", theory])
            stamp("tier%d" % t)
            if host:
                host.tier_done(t)
        if set(a.tiers.split(",")) != {"1", "2", "3"}:
            print("tiers", a.tiers, "complete; run again without --tiers for the rest")
            return
    if not done("origin"):
        call(["r14_origin.py", "--out", out, "--workers", str(a.workers)])
        stamp("origin")
    if not done("account"):
        call(["r14_theory.py", "--out", theory, "--what", "account", "--workers", str(a.workers)] + (["--ids", "800001:800003", "--snr=-40"] if a.smoke else []))
        stamp("account")
    if not done("latency"):
        call(["r14_latency.py", "--out", os.path.join(out, "latency.json")] + (["--threads", "1,2", "--scenes", "1"] if a.smoke else []))
        stamp("latency")
    call(["r14_analyse.py", "--out", out, "--theory", theory])
    call(["r14_figdata.py", "--out", out, "--theory", theory])
    if host:
        host.collect()
    else:
        call(["r14_collect.py", "--out", out, "--theory", theory])
    stamp("complete")
    print("Tracking complete. Tables and diagnostics are ready.")


if __name__ == "__main__":
    main()
