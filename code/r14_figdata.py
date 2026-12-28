import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r14_analyse as an
import r14_plan as rp

MODEL = os.path.abspath(os.path.join(HERE, "..", "model"))
S = ("straight", "turn")


def put(out, name, rows):
    if not rows:
        print("%-16s no data" % name)
        return
    bad = [v for r in rows for v in r.values() if isinstance(v, str) and ("," in v or '"' in v)]
    if bad:
        raise ValueError("%s: the MATLAB reader splits at commas: %s" % (name, bad[:3]))
    an.write(os.path.join(out, name + ".csv"), rows)
    print("%-16s %5d rows" % (name, len(rows)))


def cdf(x, n):
    x = np.asarray(x, float)
    return [float(np.mean(x <= t)) for t in range(n)]


def idea(D, laws, theory):
    import r14_theory as th
    import arc_core as ac
    import kite_tracker as kk
    import r14_scenes as sc
    C = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(theory, "clocks", "straight_44_*.json")))]
    C = [c for c in C if c["search"] + 4 <= c["evidence"] and c["noreread"] - c["evidence"] >= 4 and c["noreread"] < 58]
    if not C:
        return []
    loss = np.array([c["noreread"] - c["evidence"] for c in C])
    pick = C[int(np.argmin(np.abs(loss - loss.mean())))]
    Sx, tr, F = sc.load("straight", pick["i"], -44, 60)
    E = kk.Kite(Sx, MODEL, H=60)
    E.Q = np.stack([ac.quantise(ac.power_maps(Sx, Y)) for Y in F])
    hits = np.flatnonzero(pick["hits"])
    F1 = max(f for f in (1, 2, 4, 8) if pick["hits"][hits[0]] & f)
    w0 = int(hits[0]) - F1 + 1
    full = th.certificate(E, tr[:, 0], [0, 1], 60) - E.gate
    late = th.certificate(E, tr[:, 0], [w0, w0 + 1], 60) - E.gate
    rows = [dict(curve="all", frame=t, value=round(float(v), 3)) for t, v in enumerate(full)]
    rows += [dict(curve="window", frame=t, value=round(float(late[t]), 3)) for t in range(max(w0, 0), 60)]
    rows += [dict(curve="mark", frame=v, value=0, what=k) for k, v in (("search", pick["search"]), ("evidence", pick["evidence"]), ("noreread", pick["noreread"]), ("window", w0))]
    return rows


def scene(D, out):
    import ps_core as pc
    import r14_scenes as sc
    block = "D60"
    for i, r in sorted(D.get(block, ("dense",), 0)["dense"].items()):
        tr, snr, birth, death = sc.layout("dense", i, 0, r["frames"])
        if r["found"] == 1.0 and np.isfinite(tr[:, :, 0]).sum(1).max() >= 4:
            break
    else:
        return []
    with np.load(os.path.join(out, block, "dense_0_%05d_kite.npz" % i), allow_pickle=False) as z:
        rep = z["reports"]
    Q = pc.Scenario()
    rows = [dict(what="tx", x=x, y=y, frame=0, label=0, value=i) for x, y in Q.tx] + [dict(what="rx", x=x, y=y, frame=0, label=0, value=i) for x, y in Q.rx]
    for j in range(tr.shape[1]):
        rows += [dict(what="truth", x=round(tr[k, j, 0], 2), y=round(tr[k, j, 1], 2), frame=k, label=j + 1, value=snr[j]) for k in range(birth[j], death[j])]
    rows += [dict(what="report", x=round(q[2], 2), y=round(q[3], 2), frame=int(q[0]), label=int(q[1]), value=0) for q in rep]
    return rows


def account(theory, snr=-44):
    Z = [np.load(p) for p in sorted(glob.glob(os.path.join(theory, "account", "*_%d_*.npz" % -snr)))]
    if not Z:
        return []
    rows = []
    n = len(Z[0]["exact"])
    one, gate = float(Z[0]["one"]), float(Z[0]["gate"])
    C = dict(exact=[z["exact"] + one - gate for z in Z], node=[z["node"] + one - gate for z in Z], strength=[z["path"] + one - gate for z in Z],
             certificate=[z["certificate"] - gate for z in Z], member=[z["member"] + one - gate for z in Z], told=[z["member_told"] + one - gate for z in Z])
    for k, v in C.items():
        v = np.array(v)
        first = [int(np.argmax(x >= 0)) if (x >= 0).any() else n for x in v]
        for t in range(n):
            rows.append(dict(curve=k, frame=t, mean=round(float(v[:, t].mean()), 3), q25=round(float(np.quantile(v[:, t], 0.25)), 3), q75=round(float(np.quantile(v[:, t], 0.75)), 3),
                             first=round(float(np.mean(first)), 3), scenes=len(Z)))
    for k, t in enumerate(Z[0]["best_n"]):
        v = np.array([z["best"][k] - gate for z in Z])
        if np.quantile([z["best_draws"][k] for z in Z], 0.1) >= 200:
            rows.append(dict(curve="best", frame=int(t) - 1, mean=round(float(v.mean()), 3), q25=round(float(np.quantile(v, 0.25)), 3), q75=round(float(np.quantile(v, 0.75)), 3), first="", scenes=len(Z)))
    return rows


def delay(D, laws, clk):
    rows = []
    for snr in (-30, -34, -36, -38, -40, -42, -44, -46):
        b, bc = ("S30", "S30c") if snr > -44 else ("S60", "S60c") if snr == -44 else ("S60w", None)
        L = laws["uniform"][str(snr)]
        rows += [dict(curve="bound", snr=snr, value=L["converse_0.05"]), dict(curve="told", snr=snr, value=L["genie"])]
        for arm in ("kite",) + (rp.SIX if bc else ()):
            a = D.get(b if arm == "kite" else bc, S, snr, arm)
            if any(a.values()):
                m, lo, hi, n = an.mean_ci(an.strata(a, "delay"))
                rows.append(dict(curve=arm, snr=snr, value=m, lo=lo, hi=hi, n=n, frames=30 if snr > -44 else 60))
        for c in clk:
            if c["block"] == b and c["snr"] == snr and c["arm"] == "kite":
                rows.append(dict(curve="clock", snr=snr, value=c["predicted"]))
    return rows


def history(D, laws):
    rows = [dict(curve="bound", frame=t, share=v) for t, v in enumerate(laws["uniform"]["-44"]["bound_0.05"])]
    for arm, b in (("kite", "S60"), ("h24", "HIST"), ("h16", "HIST"), ("h8", "HIST"), ("noreread", "HIST")):
        a = {f: {i: r for i, r in q.items() if i <= 100 or i > 800000} for f, q in D.get(b, S, -44, arm).items()}
        x = [r["delay"] for q in a.values() for r in q.values()]
        if x:
            rows += [dict(curve=arm, frame=t, share=v, n=len(x)) for t, v in enumerate(cdf(x, 60))]
    return rows


def give(D):
    rows = []
    for snr in (-40, -42):
        for arm, b, rule in (("kite", "S30", "kite"), ("bp", "S30c", "cal"), ("member", "S30c", "cal"), ("member-w", "S30c", "cal"), ("member-w+P", "GIVE", "cal"), ("member-w+R", "GIVE", "cal")):
            a = {f: {i: r for i, r in q.items() if i <= 100 or i > 800000} for f, q in D.get(b, S, snr, arm, rule).items()}
            if any(a.values()):
                m, lo, hi, n = an.mean_ci(an.strata(a, "delay"))
                rows.append(dict(curve=arm, snr=snr, value=m, lo=lo, hi=hi, found=an.mean_ci(an.strata(a, "found"))[0], labels=an.mean_ci(an.strata(a, "labels"))[0], n=n))
    return rows


def validity(tab, D):
    rows = []
    T = {(r["block"], r["arm"], r["rule"]): r for r in csv.DictReader(open(os.path.join(tab, "noise.csv"), encoding="utf-8"))}
    add = lambda name, k, n, bound, cov: rows.append(dict(name=name, events=k, exposure=round(n, 1), rate=k / n, upper=an.upper_rate(k, n), bound=bound, covered=cov))
    for key, name in ((("N30", "kite", "kite"), "trained (30 frames)"), (("N60", "kite", "kite"), "trained (60 frames)"), (("NLONG", "kite", "kite"), "trained (600 frames)"),
                      (("RAND", "random0", "kite"), "random network 1"), (("RAND", "random1", "kite"), "random network 2"), (("RAND", "random2", "kite"), "random network 3")):
        if key in T:
            r = T[key]
            add(name, int(r["labels"]), int(r["scenes"]) * int(r["frames"]) / (60 if int(r["frames"]) >= 60 else 30), 0.05, 1)
    p = os.path.join(tab, "origin.csv")
    if os.path.exists(p):
        O = [r for r in csv.DictReader(open(p, encoding="utf-8")) if "@" not in r["family"]]
        ex = sum(r["frames"] / (60 if r["frames"] >= 60 else 30) for q in D.d for r in D.d[q].values() if q[3] == "kite" and q[4] == "kite" and r["targets"] and "@" not in q[1])
        add("reproduced without echoes", sum(r["origin"] == "noise" for r in O), ex, 0.05, 0)
        add("not reproduced", sum(r["origin"] == "targets" for r in O), ex, 0.05, 0)
    if ("N30k", "kite", "kite") in T:
        r = T[("N30k", "kite", "kite")]
        add("clutter without target", int(r["labels"]), int(r["scenes"]), 0.05, 0)
    return rows


def crossing(D):
    rows = []
    x = np.array([r["delay"] for q in D.get("S30", S, -40).values() for r in q.values()], float)
    for kc in range(2, 21):
        if len(x):
            rows.append(dict(curve="clocks", kc=kc, value=float(np.mean(x <= kc - 1)) ** 2))
    for fam, kc, b, arm in (("crossk6", 6, "TIME", "kite"), ("crossk10", 10, "TIME", "kite"), ("crossk16", 16, "X30", "kite"), ("crossk16", 16, "EXCLx", "forward"), ("crossk16", 16, "EXCLx", "noshare")):
        a = D.get(b, (fam,), -40, arm)
        if any(a.values()):
            for key in ("through", "both_at_meet"):
                m, lo, hi, n = an.mean_ci(an.strata(a, key))
                rows.append(dict(curve=arm + ("" if key == "through" else " meet"), kc=kc, value=m, lo=lo, hi=hi, n=n))
    return rows


def exits(D, laws):
    import r14_scenes as sc
    rows = [dict(curve="law", snr=int(s), value=r["tail"]) for s, r in laws["uniform"].items() if -44 <= int(s) <= -30]
    T = {}
    for b, fam, n in (("D60", "dense", 60), ("D8", "dense8", 60), ("LONG", "stream", 600)):
        for i, r in D.get(b, (fam,), 0)[fam].items():
            s = sc.layout(fam, i, 0, n)[1]
            for j, t in enumerate(r["tails"]):
                if t >= 0:
                    T.setdefault(int(s[j]), {}).setdefault((b, i), []).append(t)
    rng = np.random.default_rng(5)
    for s, clusters in sorted(T.items()):
        x = np.concatenate(list(clusters.values()))
        sums, counts = np.zeros(4000), np.zeros(4000)
        for block in sorted(set(k[0] for k in clusters)):
            v = [q for (group, i), q in clusters.items() if group == block]
            draw = rng.integers(0, len(v), (4000, len(v)))
            sums += np.array([sum(q) for q in v])[draw].sum(1)
            counts += np.array([len(q) for q in v])[draw].sum(1)
        b = sums / counts
        rows.append(dict(curve="kite", snr=s, value=x.mean(), lo=float(np.quantile(b, 0.025)), hi=float(np.quantile(b, 0.975)), n=len(x), none=float(np.mean(x == 0)), most=x.max()))
    return rows


def budget(D, clk):
    rows = []
    P = {(c["block"], c["arm"]): c["predicted_paired"] for c in clk if c["snr"] == -44}
    for group, arms in (("learned", (("b16", "BUDGET", 1 / 16), ("b4", "BUDGET", 1 / 4), ("kite", "S60", 1), ("x4", "BUDGET", 4))),
                        ("closed", (("noreread-b16", "BUDGET", 1 / 16), ("noreread-b4", "BUDGET", 1 / 4), ("noreread", "HIST", 1))),
                        ("hand", (("hand-enc-b16", "BUDGET", 1 / 16), ("hand-enc-b4", "BUDGET", 1 / 4), ("hand-enc", "LEARN", 1)))):
        for arm, b, k in arms:
            a = {f: {i: r for i, r in q.items() if i <= 100} for f, q in D.get(b, S, -44, arm).items()}
            if any(a.values()):
                m, lo, hi, n = an.mean_ci(an.strata(a, "delay"))
                rows.append(dict(encoder=group, budget=k, delay=m, lo=lo, hi=hi, predicted=P.get((b, arm), ""), found=an.mean_ci(an.strata(a, "found"))[0], cpu=np.mean([r["tracker_cpu"] / r["frames"] for q in a.values() for r in q.values()]), n=n))
    return rows


def scope(D, laws):
    rows = []
    for name, b, fams, arm in (("Rayleigh echoes", "RAY", ("straight@ray", "turn@ray"), "kite"), ("new station layouts", "GEO", ("straight@geo", "turn@geo"), "kite"),
                               ("unknown birth frame", "LATE", ("straight@late", "turn@late"), "kite"), ("clutter and direct path", "CLUT", ("straight@clut", "turn@clut"), "kite"),
                               ("25% of the echoes missing", "FADE", ("straight@fade25", "turn@fade25"), "kite"), ("10 m link offsets", "BIAS", ("straight@bias10",), "kite"),
                               ("10 m offsets (estimated)", "BIAS", ("straight@bias10",), "sync"), ("acceleration 0.3 m/s2", "MAN", ("accel",), "kite"),
                               ("acceleration in the state", "MAN", ("accel",), "accel"), ("turn of 5 deg/s", "T30", ("turn5",), "kite"), ("s-turn", "MAN", ("s-turn",), "kite"),
                               ("braking turn", "MAN", ("brake-turn",), "kite")):
        for snr in (-36, -40, -42):
            a, q = D.get(b, fams, snr, arm), D.get("S30", S, snr)
            if any(a.values()) and any(q.values()):
                r = dict(condition=name, snr=snr)
                for k in ("delay", "found", "cover", "gospa50", "extra"):
                    r[k], r[k + "_lo"], r[k + "_hi"], r["n"] = an.mean_ci(an.strata(a, k))
                    r[k + "_ideal"] = an.mean_ci(an.strata(q, k))[0]
                rows.append(r)
    return rows


def training():
    rows = []
    for p in sorted(glob.glob(os.path.join(MODEL, "r14", "decoder_s*_evals.jsonl"))):
        s = int(os.path.basename(p).split("_")[1][1:])
        for line in open(p):
            r = json.loads(line)
            rows.append(dict(seed=s, step=r["step"], curve="selection", loss=-r["mean"], stage=r["stage"], lr=r["lr"], gain=r.get("gain", ""), se=r.get("se", "")))
        q = list(csv.DictReader(open(p.replace("_evals.jsonl", "_steps.csv"))))
        for lo in range(0, len(q), 7):
            v = q[lo:lo + 7]
            if len(v) == 7:
                rows.append(dict(seed=s, step=np.mean([int(x["step"]) for x in v]), curve="training", loss=np.mean([float(x["loss"]) for x in v]), stage=v[0]["stage"], lr=v[0]["lr"],
                                 norm=np.mean([float(x["gradient_norm"]) for x in v])))
    return rows


def latency(out):
    p = os.path.join(out, "latency.json")
    if not os.path.exists(p):
        return []
    L = json.load(open(p))
    rows = []
    for n, r in L["runs"].items():
        x = np.array([q for q in r if q[1] >= 8], float)
        rows.append(dict(threads=int(n), median=np.median(x[:, 2]), q95=np.quantile(x[:, 2], 0.95), encoder=np.mean(x[:, 4]), rest=np.mean(x[:, 2] - x[:, 4])))
    return sorted(rows, key=lambda r: r["threads"])


def main():
    ap = argparse.ArgumentParser(description="Export diagnostic tables from archived tracking outputs.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--theory", default=os.path.join(HERE, "..", "theory"))
    ap.add_argument("--to", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out, tab = os.path.abspath(a.out), os.path.join(os.path.abspath(a.out), "tables")
    to = os.path.abspath(a.to or os.path.join(out, "..", "plotdata"))
    os.makedirs(to, exist_ok=True)
    laws = json.load(open(os.path.join(a.theory, "laws.json")))
    D = an.Data(an.read_all(out))
    clk = an.clocks(D, a.theory)[1]
    rd = lambda n: list(csv.DictReader(open(os.path.join(tab, n), encoding="utf-8"))) if os.path.exists(os.path.join(tab, n)) else []
    J = {1: ("fig01_idea", lambda: idea(D, laws, a.theory)), 2: ("fig02_scene", lambda: scene(D, out)), 3: ("fig03_account", lambda: account(a.theory)),
         4: ("fig04_delay", lambda: delay(D, laws, clk)), 5: ("fig05_history", lambda: history(D, laws)), 6: ("fig06_give", lambda: give(D)),
         7: ("fig07_price", lambda: rd("price.csv")), 8: ("fig08_validity", lambda: validity(tab, D)), 9: ("fig09_crossing", lambda: crossing(D)),
         10: ("fig10_exits", lambda: exits(D, laws)), 11: ("fig11_benchmark", lambda: [r for r in rd("external.csv") if r["rule"] == "either"]), 12: ("fig12_budget", lambda: budget(D, clk)),
         13: ("fig13_scope", lambda: scope(D, laws)), 14: ("fig14_training", training), 15: ("fig15_latency", lambda: latency(out))}
    only = {int(x) for x in a.only.split(",") if x}
    for k, (name, fn) in J.items():
        if not only or k in only:
            put(to, name, fn())


if __name__ == "__main__":
    main()
