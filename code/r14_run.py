import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.path.abspath(os.path.join(HERE, "..", "model"))
REVISION = "R14_review_1"

B16 = dict(kmax={1: 62, 2: 125, 4: 250, 8: 1000}, k1=62, pool=250)
B4 = dict(kmax={1: 250, 2: 500, 4: 1000, 8: 4000}, k1=250, pool=500)
X4 = dict(kmax={1: 4000, 2: 8000, 4: 16000, 8: 64000}, k1=4000, pool=2000)
HENC, HDEC = dict(enc="encoder_hand.npz"), dict(dec="decoder_init.npz")
ARMS = {
    "kite": {},
    "kite-cal": dict(alpha=0.60),

    "price-3": dict(alpha=0.05 * math.exp(3.0) if 0.05 * math.exp(3.0) < 1 else 0.999), "price+3": dict(alpha=0.05 * math.exp(-3.0)), "price+6": dict(alpha=0.05 * math.exp(-6.0)),

    "h8": dict(history=8), "h16": dict(history=16), "h24": dict(history=24), "noreread": dict(reread=False),
    "noreread-b4": dict(reread=False, **B4), "noreread-b16": dict(reread=False, **B16),

    "forward": dict(replay=False), "noshare": dict(share=False),
    "current": dict(remove_past=False),

    "hand": {**HENC, **HDEC}, "hand-dec": HDEC, "hand-enc": HENC,
    "b16": B16, "b4": B4, "x4": X4, "hand-enc-b16": {**HENC, **B16}, "hand-enc-b4": {**HENC, **B4},
    **{"seed%d" % s: dict(dec="r14/decoder_s%d.npz" % s) for s in range(5)},
    **{"random%d" % s: dict(dec="random/decoder_random%d.npz" % s) for s in range(3)},
    "r13": dict(dec="decoder_r13.npz"),

    "sync": dict(offset=10.0), "accel": dict(accel=True),
}


def name_of(out, block, fam, snr, i, arm):
    return os.path.join(out, block, "%s_%d_%05d_%s.npz" % (fam.replace("@", "+"), -snr, i, arm))


def jobs_of(plan, out, only=(), ids=None, threads=1, arms=()):
    jobs = []
    for block, (level, fams, snrs, rng, names, nfr) in plan.items():
        if only and block not in only:
            continue
        for i in range(*(ids or rng)):
            for snr in snrs:
                for fam in fams:
                    for arm in names:
                        if not arms or arm in arms:
                            jobs.append((out, block, level, fam, snr, i, arm, nfr, threads))
    return jobs


def readouts(reports, arm, strength, cuts):
    out = dict(own=reports[reports[:, 6] > 0])
    if cuts is not None and os.path.exists(cuts):
        with open(cuts, encoding="utf-8") as stream:
            tau = json.load(stream)["tau"]
        cut = tau.get(arm, tau.get("%s@%d" % (arm, strength)))
        if cut is not None:
            out["cal"] = reports[reports[:, 6] > cut]
    return out


def one(job):
    out, block, level, fam, snr, i, arm, nfr, threads = job
    path = name_of(out, block, fam, snr, i, arm)
    if os.path.exists(path):
        return path, 0.0
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    from hashlib import blake2b
    import numpy as np
    import r14_scenes as sc
    import r14_score as rs
    t0, cpu0 = time.time(), time.process_time()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mute = block == "ORIGIN"
    S, tr, frames = sc.load(fam, i, snr, nfr, mute)
    on = np.isfinite(tr[:, :, 0])
    H = 60 if nfr >= 60 else 30
    base = dict(block=block, level=level, family=fam, snr=snr, i=i, arm=arm, frames=nfr, revision=REVISION, threads=threads,
                holdout=sc.HOLDOUT if i < 100000 else None)
    h, kc, more = blake2b(digest_size=16), sc.crossing_frame(fam, nfr), {}
    sha = lambda Y: h.update(memoryview(Y).cast("B"))
    seq, used = [], 0.0
    if level == "kite":
        import kite_tracker as kk
        E = kk.Kite(S, MODEL, H=H, endless=nfr > 60, **ARMS[arm])
        near = np.full((nfr, tr.shape[1], 2), np.nan)
        for k, Y in enumerate(frames):
            Y = np.ascontiguousarray(sc.prep(S, Y, fam))
            sha(Y)
            a = time.process_time()
            seq.append(E.frame(Y))
            used += time.process_time() - a
            for j in np.flatnonzero(on[k]):
                near[k, j] = E.near(tr[k, j])
        reports = rs.stack(seq)
        m = rs.score(tr, reports, kc)
        pf = np.asarray(E.per_frame, float)
        m.update(max_stat=float(pf[:, 1].max()), pool_max=int(pf[:, 3].max()), overflows=int(E.full), refused=int(E.refused), clock=E.clock)
        more = dict(tracks=np.asarray(E.track_rows, np.float32).reshape(-1, 12), births=np.asarray(E.dec, float).reshape(-1, 9), frames=pf,
                    windows=np.asarray(E.log, np.float32).reshape(-1, 5), near=near.astype(np.float32), gate=E.gate, log_prior=E.lp)
    else:
        import cmp_shared
        weak = sc.weakest(fam, snr)
        base_fam, meeting, _ = sc.parse(fam)
        seed = int(np.random.SeedSequence([14, sc.CODE[base_fam], meeting, i, 3, -snr, nfr]).generate_state(1, dtype=np.uint64)[0])
        M = cmp_shared.build(arm, S, MODEL, H, seed, weak)
        base.update(particle_seed=seed, told_mean_db=int(weak) if "-w" in arm else None)
        for Y in frames:
            Y = np.ascontiguousarray(sc.prep(S, Y, fam))
            sha(Y)
            a = time.process_time()
            seq.append(M.frame(Y))
            used += time.process_time() - a
        reports = rs.stack(seq)
        m = {}
        cuts = None if block.startswith("CAL") else os.path.join(out, "thresholds.json")
        views = readouts(reports, arm, weak, cuts)
        if i < 50000 and cuts and "cal" not in views:
            raise ValueError(f"Missing calibration for {arm} at {weak} dB")
        for rule, r in views.items():
            m.update({"%s_%s" % (rule, k): v for k, v in rs.score(tr, r, kc).items()})
        m["top_score"] = float(reports[:, 6].max()) if len(reports) else None
        if arm in ("dpa4", "plotdp"):
            more = dict(read_cut=np.array(M.cut))
    summary = dict(base, input_id=h.hexdigest(), seconds=round(time.time() - t0, 2), cpu_seconds=round(time.process_time() - cpu0, 2), tracker_cpu=round(used, 2), **m)
    np.savez_compressed(path + ".tmp.npz", reports=reports, truth=tr, summary=json.dumps(summary), **more)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0


def main():
    import r14_plan as rp
    ap = argparse.ArgumentParser(description="Run selected tracking tasks with a fixed model.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=sorted(rp.PLANS), default="dev")
    ap.add_argument("--only", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--recycle", type=int, default=20)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    plan, only = rp.PLANS[a.plan], tuple(filter(None, a.only.split(",")))
    if set(only) - set(plan):
        ap.error("unknown blocks: " + ", ".join(sorted(set(only) - set(plan))))
    out = os.path.abspath(a.out)
    jobs = jobs_of(plan, out, only, tuple(int(x) for x in a.ids.split(":")) if a.ids else None, a.threads, tuple(filter(None, a.arms.split(","))))
    if a.list:
        rp.table(plan, jobs)
        return
    todo = [j for j in jobs if not os.path.exists(name_of(*j[:2], *j[3:7]))]
    todo.sort(key=lambda j: -rp.cost(j))
    print(len(jobs), "jobs,", len(todo), "to run ->", out, flush=True)
    t0 = time.time()
    if a.workers <= 1:
        for n, j in enumerate(todo, 1):
            print(n, len(todo), os.path.basename(one(j)[0]), round(time.time() - t0), flush=True)
        return
    import r13_pool
    for n, (p, sec) in enumerate(r13_pool.run(one, todo, a.workers, a.threads, a.recycle), 1):
        if n % 20 == 0 or n == len(todo):
            print(n, len(todo), "elapsed", round(time.time() - t0), os.path.relpath(p, out), flush=True)


if __name__ == "__main__":
    main()
