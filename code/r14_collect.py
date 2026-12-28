import argparse
import glob
import hashlib
import json
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    import numpy as np
    with np.load(p, allow_pickle=False) as z:
        return json.loads(str(z["summary"])), z["truth"], z["reports"]


def status(out, plan):
    import r14_run as run
    miss = {}
    for b, c in plan.items():
        jobs = run.jobs_of({b: c}, out)
        have = sum(os.path.exists(run.name_of(*j[:2], *j[3:7])) for j in jobs)
        print("%-8s %6d of %6d %s" % (b, have, len(jobs), "" if have == len(jobs) else "<-- incomplete"))
        if have < len(jobs):
            miss[b] = len(jobs) - have
    return miss


def check(out):
    ids, count, bad = {}, {}, []
    for p in sorted(glob.glob(os.path.join(out, "*", "*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        try:
            s, tr, rep = load(p)
        except Exception as e:
            bad.append((p, repr(e)))
            continue
        b = os.path.basename(os.path.dirname(p))
        count[b] = count.get(b, 0) + 1
        if b != "ORIGIN":
            key = (s["family"], s["snr"], s["i"], s["frames"])
            if ids.setdefault(key, s["input_id"]) != s["input_id"]:
                bad.append((p, "other samples than the first arm"))
    if len(set(ids.values())) != len(ids):
        bad.append(("", "two different scenes have the same samples"))
    return count, bad, len(ids)


def rescore(out, limit=0):
    import r14_run as run
    import r14_scenes as sc
    import r14_score as rs
    n = 0
    for p in sorted(glob.glob(os.path.join(out, "*", "*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        s, tr, rep = load(p)
        kc = sc.crossing_frame(s["family"], s["frames"])
        cuts = None if s["block"].startswith("CAL") else os.path.join(out, "thresholds.json")
        sets = {"": rep} if s["level"] == "kite" else {k + "_": r for k, r in run.readouts(rep, s["arm"], sc.weakest(s["family"], s["snr"]), cuts).items()}
        if s["level"] != "kite" and cuts and s["i"] < 50000 and "cal_" not in sets:
            raise ValueError("Missing readout threshold: " + p)
        for pre, r in sets.items():
            for k, v in rs.score(tr, r, kc).items():
                if pre + k not in s or v != s[pre + k]:
                    raise SystemExit("scores differ in %s: %s" % (p, pre + k))
        n += 1
        if limit and n >= limit:
            break
    return n


def pack(out, theory, home):
    os.makedirs(home, exist_ok=True)
    man = {}

    def put(name, files, root):
        q = os.path.join(home, name + ".zip")
        with zipfile.ZipFile(q + ".tmp", "w", zipfile.ZIP_STORED if name.startswith("block_") else zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, os.path.relpath(f, root).replace("\\", "/"))
        os.replace(q + ".tmp", q)
        man[name + ".zip"] = dict(files=len(files), bytes=os.path.getsize(q), sha256=sha(q))
        print("%-28s %6d files %8.1f MB" % (name, len(files), os.path.getsize(q) / 1e6), flush=True)
    for d in sorted(os.listdir(out)):
        f = [p for p in sorted(glob.glob(os.path.join(out, d, "*.npz"))) if not p.endswith(".tmp.npz")]
        if f:
            put("block_" + d, f, out)
    rest = [p for p in glob.glob(os.path.join(out, "**", "*"), recursive=True) if os.path.isfile(p) and not p.endswith((".npz", ".tmp"))]
    put("tables_and_logs", sorted(rest), out)
    put("theory", sorted(p for p in glob.glob(os.path.join(theory, "**", "*"), recursive=True) if os.path.isfile(p) and not p.endswith(".tmp")), theory)
    plots = os.path.join(out, "..", "plotdata")
    if os.path.isdir(plots):
        put("plotdata", sorted(glob.glob(os.path.join(plots, "*.csv"))), plots)
    json.dump(dict(made=time.strftime("%Y-%m-%d %H:%M:%S"), archives=man), open(os.path.join(home, "manifest.json"), "w"), indent=1)


def receive(folder, out, theory):
    man = json.load(open(os.path.join(folder, "manifest.json")))["archives"]
    for name, m in man.items():
        p = os.path.join(folder, name)
        if sha(p) != m["sha256"]:
            raise SystemExit("damaged archive: " + name)
        root = theory if name == "theory.zip" else os.path.join(out, "..", "plotdata") if name == "plotdata.zip" else out
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                q = os.path.abspath(os.path.join(root, n))
                if not q.startswith(os.path.abspath(root) + os.sep):
                    raise SystemExit("unexpected path in " + name)
                if not os.path.exists(q) or sha(q) != hashlib.sha256(z.read(n)).hexdigest():
                    os.makedirs(os.path.dirname(q), exist_ok=True)
                    with open(q, "wb") as f:
                        f.write(z.read(n))
        print("received", name, m["files"], "files", flush=True)


def main():
    import r14_plan as rp
    ap = argparse.ArgumentParser(description="Check, pack or restore the results of a run.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--theory", default=os.path.join(HERE, "..", "theory"))
    ap.add_argument("--receive", default="")
    ap.add_argument("--into", default="")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.into or a.out)
    if a.receive:
        receive(os.path.abspath(a.receive), out, os.path.abspath(a.theory))
    if a.status:
        status(out, rp.LONG)
        return
    count, bad, scenes = check(out)
    print(sum(count.values()), "scene files of", scenes, "different scenes,", len(bad), "problems")
    for p, e in bad[:20]:
        print("  ", p, e)
    if bad:
        raise SystemExit("results not packed")
    if a.receive:
        print(rescore(out), "scene files scored again: identical")
    else:
        pack(out, os.path.abspath(a.theory), os.path.join(out, "..", "transfer"))


if __name__ == "__main__":
    main()
