import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r14_plan as rp

DRAWS = 10000
FIVE = rp.FIVE
NAMES = {"kite": "KITE", "bp": "BP-TBD", "member": "MeMBer-TBD", "epf": "EPF-TBD", "dpa4": "DP-TBD", "plotdp": "Plot-DP"}
TOLD = {"member": ("member", "member-w")}

MAIN = [("single %d" % s, "S30", "S30c", ("straight", "turn"), s) for s in (-30, -34, -36, -38, -40, -42)] + [
    ("single -44", "S60", "S60c", ("straight", "turn"), -44), ("fast crossing -30", "X8", "X8c", ("cross8",), -30),
    ("crossing -36", "X30", "X30c", ("crossk16",), -36), ("crossing -40", "X30", "X30c", ("crossk16",), -40),
    ("strong and weak -40", "M30", "M30c", ("mixed",), -40), ("strong and weak -42", "M30", "M30c", ("mixed",), -42),
    ("fast turn -40", "T30", "T30c", ("turn5",), -40), ("six targets", "D60", "D60c", ("dense",), 0)]


CLOCKED = {"kite": ("kite", "reread"), "noreread": ("kite", "noreread"), "b16": ("b16", "reread"), "b4": ("b4", "reread"), "x4": ("x4", "reread"),
           "noreread-b16": ("b16", "noreread"), "noreread-b4": ("b4", "noreread")}


def read_all(out):
    cache = os.path.join(out, "tables", "summaries.jsonl")
    rows, seen = [], {}
    if os.path.exists(cache):
        for line in open(cache, encoding="utf-8"):
            r = json.loads(line)
            seen[r.pop("_file")] = (r.pop("_stamp", None), r)
    new = 0
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "a", encoding="utf-8") as f:
        for p in sorted(glob.glob(os.path.join(out, "*", "*.npz"))):
            if p.endswith(".tmp.npz"):
                continue
            k = os.path.relpath(p, out).replace("\\", "/")
            stamp = os.stat(p).st_mtime_ns
            if k not in seen or seen[k][0] != stamp:
                with np.load(p, allow_pickle=False) as z:
                    seen[k] = (stamp, json.loads(str(z["summary"])))
                f.write(json.dumps(dict(seen[k][1], _file=k, _stamp=stamp)) + "\n")
                new += 1
            rows.append(seen[k][1])
    print(len(rows), "scene files,", new, "read for the first time", flush=True)
    flat = []
    for r in rows:
        if r["block"] == "ORIGIN":
            continue
        if r["level"] == "kite":
            if r["family"] == "mixed":
                r["weak_delay"] = r["delays"][1]
            flat.append(dict(r, rule="kite"))
            continue
        head = {k: v for k, v in r.items() if not k.startswith(("own_", "cal_"))}
        for rule in ("own", "cal"):
            m = {k[4:]: v for k, v in r.items() if k.startswith(rule + "_")}
            if m:
                flat.append(dict(head, rule=rule, **m))
    return flat


class Data:
    def __init__(self, rows):
        self.d = {}
        for r in rows:
            self.d.setdefault((r["block"], r["family"], r["snr"], r["arm"], r["rule"]), {})[r["i"]] = r

    def get(self, block, fams, snr, arm="kite", rule=None):
        rule = rule or ("kite" if rp.LONG.get(block, rp.SMALL.get(block, ("kite",)))[0] == "kite" else "cal")
        return {f: self.d.get((block, f, snr, arm, rule), {}) for f in fams}


def strata(a, key, ids=None):
    return [np.array([q[i][key] for i in (ids[f] if ids else sorted(q))], float) for f, q in a.items() if q]


def draws(sizes, seed=0, n=DRAWS):
    rng = np.random.default_rng(np.random.SeedSequence([14, 55, seed]))
    return [rng.integers(0, m, (n, m)) for m in sizes]


def mean_ci(xs, seed=0):
    xs = [x for x in xs if len(x)]
    if not xs:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(np.mean([x.mean() for x in xs]))
    b = np.mean([x[q].mean(1) for x, q in zip(xs, draws([len(x) for x in xs], seed))], 0)
    return m, float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), sum(map(len, xs))


def common(a, b):
    return {f: sorted(set(a[f]) & set(b[f])) for f in a if f in b and set(a[f]) & set(b[f])}


def paired(a, b, key, seed=0):
    ids = common(a, b)
    if not ids:
        return None
    for f in ids:
        for i in ids[f]:
            if a[f][i]["input_id"] != b[f][i]["input_id"]:
                raise ValueError("arms compared on different samples: %s %d" % (f, i))
    xs = [np.array([a[f][i][key] - b[f][i][key] for i in ids[f]], float) for f in ids]
    m, lo, hi, n = mean_ci(xs, seed)
    x = np.concatenate(xs)
    return dict(diff=m, lo=lo, hi=hi, n=n, below=int((x < -1e-9).sum()), equal=int((np.abs(x) <= 1e-9).sum()), above=int((x > 1e-9).sum()))


def upper(k, n, level=0.95):
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(level, k + 1, n - k))


def upper_rate(k, exposure, level=0.95):
    from scipy.stats import chi2
    return float(chi2.ppf(level, 2 * (k + 1)) / 2 / exposure)


def write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


METRICS = ("delay", "found", "cover", "gospa50", "extra", "extra_never", "extra_tail", "missed_before", "missed_after", "never_labels", "labels", "switches",
           "clean_last", "both_before", "both_at_meet", "through", "swapped", "kept", "count_error", "tracker_cpu", "any_report")


def table(rows):
    groups = {}
    for r in rows:
        fam = r["family"]
        g = "single" if fam.split("@")[0] in ("straight", "turn") else fam.split("@")[0]
        c = "@" + fam.split("@")[1] if "@" in fam else ""
        groups.setdefault((r["block"], g + c, r["snr"], r["frames"], r["arm"], r["rule"]), {}).setdefault(fam, []).append(r)
    out = []
    for k, fams in sorted(groups.items()):
        rec = dict(zip(("block", "family", "snr", "frames", "arm", "rule"), k), scenes=sum(map(len, fams.values())))
        for m in METRICS:
            xs = [np.array([r[m] for r in v if r.get(m) is not None], float) for v in fams.values()]
            if all(len(x) == len(v) for x, v in zip(xs, fams.values())):
                rec[m], rec[m + "_lo"], rec[m + "_hi"], _ = mean_ci(xs)
        out.append(rec)
    return out


def external(D):
    out = []
    for rule in ("either", "cal", "own"):
        for q, (name, bk, bc, fams, snr) in enumerate(MAIN):
            K = D.get(bk, fams, snr)
            J = [(m, a, r) for m in FIVE for a in (TOLD.get(m, (m,)) if rule == "either" else (m,)) for r in (("cal", "own") if rule == "either" else (rule,))]
            C = {j: D.get(bc, fams, snr, *j[1:]) for j in J}
            if not all(common(K, c) for j, c in C.items() if j[2] == "own" or j[1] == j[0]):
                continue
            J = [j for j in J if common(K, C[j])]
            ids = {f: sorted(set(K[f]).intersection(*(C[j][f] for j in J))) for f in fams}
            first, stop = rp.LONG[bc][3]
            full = all(ix == list(range(first, stop)) for ix in ids.values())
            fams = tuple(f for f in fams if ids[f])
            if not fams:
                continue
            for f in fams:
                for i in ids[f]:
                    if len({K[f][i]["input_id"], *(C[j][f][i]["input_id"] for j in J)}) != 1:
                        raise ValueError("methods compared on different samples")
            dr = draws([len(ids[f]) for f in fams], 100 + q)
            val = lambda a, key: [np.array([a[f][i][key] for i in ids[f]], float) for f in fams]
            avg = lambda xs: float(np.mean([x.mean() for x in xs]))
            boot = lambda xs: np.mean([x[d].mean(1) for x, d in zip(xs, dr)], 0)
            g = {j: val(C[j], "gospa50") for j in J}
            k = val(K, "gospa50")
            gain = np.min([boot(g[j]) for j in J], 0) - boot(k)
            pick = {m: min((j for j in J if j[0] == m), key=lambda j: avg(g[j])) for m in FIVE}
            best = min(FIVE, key=lambda m: avg(g[pick[m]]))
            km = avg(k)
            rec = dict(rule=rule, condition=name, snr=snr, scenes=sum(map(len, ids.values())), kite=km, best=best, best_rule=pick[best][2] + (" told" if pick[best][1] != best else ""), best_gospa=avg(g[pick[best]]))
            rec.update(complete=full, configurations=len(J), gain=rec["best_gospa"] - km, gain_lo95=float(np.quantile(gain, 0.05)), gain_lo_simultaneous=float(np.quantile(gain, 0.05 / len(MAIN))),
                       ratio=rec["best_gospa"] / km)
            for m in FIVE:
                rec[m], rec[m + "_rule"] = avg(g[pick[m]]), pick[m][2] + (" told" if pick[m][1] != m else "")
                for key in ("cover", "delay", "extra", "found"):
                    rec["%s_%s" % (m, key)] = avg(val(C[pick[m]], key))
            for key in ("cover", "delay", "extra", "found"):
                rec["kite_" + key] = avg(val(K, key))
            out.append(rec)
    return out


def noise(rows):
    out = []
    g = {}
    for r in rows:
        if r["family"].split("@")[0] == "null":
            g.setdefault((r["block"], r["family"], r["snr"], r["frames"], r["arm"], r["rule"]), []).append(r)
    for (b, fam, told, n, arm, rule), v in sorted(g.items()):
        k, lab = sum(r["any_report"] for r in v), sum(r["labels"] for r in v)
        alpha = 0.05 if rule == "kite" and arm != "kite-cal" and fam == "null" else float("nan")
        H = 60 if n >= 60 else 30
        out.append(dict(block=b, family=fam, told=told or "", frames=n, arm=arm, rule=rule, scenes=len(v), scenes_with_label=k, share=k / len(v), share_upper95=upper(k, len(v)), labels=lab,
                        labels_per_scene=lab / len(v), labels_per_scene_upper95=upper_rate(lab, len(v)), bound_per_scene=alpha * n / H,
                        labels_per_60_frames=lab / (len(v) * n / 60), reports=sum(r["reports"] for r in v)))
    return out


def false_rate(noi, arm, rule, frames, snr):
    for x in noi:
        if (x["block"].startswith("N") and x["family"] == "null" and
                (x["arm"], x["rule"], x["frames"]) == (arm, rule, frames) and
                ("-w" not in arm or x["told"] == snr)):
            return x["reports"] / x["scenes"]
    return None


def clocks(D, theory):
    rows = []
    P = {}
    for p in glob.glob(os.path.join(theory, "clocks", "*.json")):
        r = json.load(open(p))
        P[(r["family"], r["snr"], r["frames"], r["i"])] = r
    for (b, fam, snr, arm, rule), q in D.d.items():
        if arm not in CLOCKED or rule != "kite" or fam.split("@")[0] not in ("straight", "turn", "turn5"):
            continue
        for i, r in q.items():
            c = P.get((fam, snr, r["frames"], i))
            if c is None:
                continue
            budget, how = CLOCKED[arm]
            if budget != "kite" and budget not in c.get("budgets", {}):
                continue
            q_ = c if budget == "kite" else c["budgets"][budget]
            rows.append(dict(block=b, family=fam, snr=snr, frames=r["frames"], i=i, arm=arm, evidence=c["evidence"], search=q_["search"], predicted=q_[how], measured=r["delay"],
                             life=c["life"], found=r["found"]))
    out = []
    groups = {}
    for r in rows:
        base, sep, suffix = r["family"].partition("@")
        family = ("single" if base in ("straight", "turn") else base) + sep + suffix
        groups.setdefault((r["block"], family, r["snr"], r["arm"]), []).append(r)
    for (b, g, snr, arm), v in sorted(groups.items()):
        e = np.array([r["measured"] - r["predicted"] for r in v], float)
        matched = [r["predicted"] for r in v if r["i"] <= 100]
        out.append(dict(block=b, family=g, snr=snr, arm=arm, scenes=len(v), predicted_paired=np.mean(matched) if matched else None,
                        evidence=np.mean([r["evidence"] for r in v]), search=np.mean([r["search"] for r in v]),
                        predicted=np.mean([r["predicted"] for r in v]), measured=np.mean([r["measured"] for r in v]), error=e.mean(), abs_error=np.abs(e).mean(),
                        within1=np.mean(np.abs(e) <= 1), q95=np.quantile(np.abs(e), 0.95)))
    return rows, out


def price_curve(D, theory):
    out = []
    for snr, frames, base, block in ((-44, 60, "S60", "PRICE"), (-42, 30, "S30", "PRICEw")):
        L = [json.load(open(p)) for f in ("straight", "turn") for p in glob.glob(os.path.join(theory, "clocks", "%s_%d_*.json" % (f, -snr)))]
        L = [r for r in L if r["frames"] == frames and r["i"] <= 100]
        if not L:
            continue
        M = np.array([r["logM"] for r in L])
        s = np.array([r["search"] for r in L])
        for d in np.arange(-6, 9.01, 0.5):
            ok = M >= math.log(20) + d
            te = np.where(ok.any(1), ok.argmax(1), frames)
            joint = ok & (np.arange(frames) >= s[:, None])
            first = np.where(joint.any(1), joint.argmax(1), frames)
            out.append(dict(snr=snr, shift=d, kind="predicted", delay=float(first.mean()), evidence=float(te.mean()),
                            max_of_first_hits=float(np.maximum(te, s).mean()), recrossings=int((first > np.maximum(te, s)).sum()), n=len(L)))
        for arm, d in (("kite", 0.0), ("price-3", math.log(0.05 / 0.999)), ("price+3", 3.0), ("price+6", 6.0)):
            a = D.get(base if arm == "kite" else block, ("straight", "turn"), snr, arm)
            a = {f: {i: r for i, r in q.items() if i <= 100} for f, q in a.items()}
            if any(a.values()):
                m, lo, hi, n = mean_ci(strata(a, "delay"))
                out.append(dict(snr=snr, shift=d, kind="measured", delay=m, lo=lo, hi=hi, n=n, arm=arm))
    return out


def given(D):
    out = []
    for m in ("bp", "member", "epf"):
        for snr in (-38, -40, -42):
            a, b = D.get("GIVEp", ("straight", "turn"), snr, m + "+P", "cal"), D.get("S30c", ("straight", "turn"), snr, m, "cal")
            ids = common(a, b)
            if not ids:
                continue
            rec = dict(tracker=NAMES[m], snr=snr, scenes=sum(map(len, ids.values())))
            for key in ("delay", "found", "labels", "gospa50"):
                rec[key], rec[key + "_given"] = (mean_ci(strata({f: x[f] for f in ids}, key, ids))[0] for x in (b, a))
            p = paired(a, b, "delay")
            rec.update(change=p["diff"], change_lo=p["lo"], change_hi=p["hi"])
            out.append(rec)
    return out


def evidence(theory, n=24):
    A = [np.load(p) for p in sorted(glob.glob(os.path.join(theory, "account", "*_44_*.npz")))]
    if not A:
        return {}
    k = int(np.flatnonzero(A[0]["best_n"] == n)[0])
    one = float(A[0]["one"])
    return dict(exact=np.array([z["exact"][n - 1] for z in A]), known=np.array([z["path"][n - 1] for z in A]), best=np.array([z["best"][k] - one for z in A]),
                kite=np.array([z["certificate"][n - 1] - one for z in A]), kite30=np.array([z["certificate"][29] - one for z in A]),
                told30=np.array([z["member_told"][29] for z in A]), published30=np.array([z["member"][29] for z in A]))


def checks(D, rows, ext, noi, clk, pri, laws, origin, fair, evi, summary):
    out = []

    def add(no, claim, text, value, limit, ok):
        out.append(dict(check=no, claim=claim, statement=text, value=value, limit=limit, verdict="" if ok is None else "holds" if ok else "FAILS"))
    f3 = lambda x: "%.3f" % x
    S = ("straight", "turn")
    pair = lambda a, b, key, sa=0: paired(a, b, key, sa)
    clk_ = {(c["block"], c["snr"], c["arm"]): c for c in clk}


    for no, b, snr, lim, lim2 in (("R1a", "S60", -44, 1.5, 2.5), ("R1b", "S30", -42, 0.5, 0.5), ("R1c", "S30", -40, 0.5, 0.5)):
        c = clk_.get((b, snr, "kite"))
        if c:
            add(no, 1, "%d dB: error of the two-clock diagnostic using the true trajectory (mean, absolute mean error, frames)" % snr,
                "%.2f, %.2f" % (c["error"], c["abs_error"]), "|.| <= %.1f, %.1f" % (lim, lim2), abs(c["error"]) <= lim and c["abs_error"] <= lim2)
    if evi:
        g = evi["best"] - evi["kite"]
        m, h = g.mean(), 1.96 * g.std(ddof=1) / math.sqrt(len(g)) if len(g) > 1 else float("inf")
        add("R1d", 1, "-44 dB, 24 frames: local numerical mixture reference minus KITE's certificate (nat, %d scenes)" % len(g),
            "%.2f [%.2f, %.2f]" % (m, m - h, m + h), "above 0, below 2.5", m - h > 0 and m + h < 2.5)
    base = {f: {i: r for i, r in q.items() if i <= 100} for f, q in D.get("S60", S, -44).items()}
    share = {}
    for arm, lo, hi in (("h8", 0.0, 0.20), ("h16", 0.45, 0.75), ("h24", 0.85, 0.99)):
        a = D.get("HIST", S, -44, arm)
        if any(a.values()):
            share[arm] = mean_ci(strata(a, "found"))[0]
            add("R2" + {"h8": "a", "h16": "b", "h24": "c"}[arm], 1, "-44 dB: share of targets found within 60 frames when only %s frames can be read" % arm[1:], f3(share[arm]),
                "%.2f ... %.2f" % (lo, hi), lo <= share[arm] <= hi)
    a = D.get("HIST", S, -44, "noreread")
    p, c = pair(a, base, "delay") if any(a.values()) else None, clk_.get(("HIST", -44, "noreread"))
    if p and c:
        pred = c["predicted_paired"] - clk_[("S60", -44, "kite")]["predicted_paired"]
        add("R3a", 1, "-44 dB: closing the history before the nominating window delays the first right report (frames, 95 % interval)", "%.2f [%.2f, %.2f]" % (p["diff"], p["lo"], p["hi"]),
            "lower limit > 1", p["lo"] > 1)
        add("R3b", 1, "paired delay difference agrees with the truth-assisted clocks", "%.2f against %.2f" % (p["diff"], pred), "within 2.0", abs(p["diff"] - pred) <= 2.0)
    a, b = D.get("BUDGET", S, -44, "noreread-b16"), D.get("BUDGET", S, -44, "b16")
    if any(a.values()) and any(b.values()):
        p, ca, cb = pair(a, b, "delay"), clk_.get(("BUDGET", -44, "noreread-b16")), clk_.get(("BUDGET", -44, "b16"))
        pred = ca["predicted"] - cb["predicted"] if ca and cb else float("nan")
        add("R3c", 1, "-44 dB with one sixteenth of the search: the later the search, the more a closed past costs (frames; predicted before the run)",
            "%.2f [%.2f, %.2f] against %.2f" % (p["diff"], p["lo"], p["hi"], pred), "lower limit > 2; within 3.0 of the prediction", p["lo"] > 2 and abs(p["diff"] - pred) <= 3.0)
    for snr, no in ((-44, "a"), (-42, "b")):
        me = {q["shift"]: q["delay"] for q in pri if q["snr"] == snr and q["kind"] == "measured"}
        pr = {round(q["shift"], 2): q["delay"] for q in pri if q["snr"] == snr and q["kind"] == "predicted"}
        if 0.0 in me and 3.0 in me and 6.0 in me:
            e = [me[s] - me[0.0] - (pr[s] - pr[0.0]) for s in (3.0, 6.0)]
            add("R4" + no, 1, "%d dB: a price of 3 and 6 nats more costs the predicted number of frames (measured minus predicted)" % snr, "%.2f, %.2f" % tuple(e), "within 1.0", max(map(abs, e)) <= 1.0)
    worst = []
    for r in summary:
        rate = false_rate(noi, r["arm"], r["rule"], r["frames"], r["snr"]) if r["family"] == "single" and "delay" in r else None
        if rate is not None and str(r["snr"]) in laws["uniform"]:
            L = laws["uniform"][str(r["snr"])]
            grid = sorted(float(k.split("_")[1]) for k in L if k.startswith("converse_"))
            if L["frames"] != r["frames"] or rate > grid[-1]:
                print("R5 outside table", r["block"], r["arm"], r["snr"], r["rule"], rate)
                continue
            at = min(g for g in grid if g >= rate)
            if L["converse_%g" % at] > 0.1:
                worst.append((r["delay"] - L["converse_%g" % at], r["arm"], r["snr"], r["rule"], rate))
    if worst:
        w = min(worst)
        add("R5", 1, "smallest delay minus the numerical lower bound using held-out false reports at the same horizon (plug-in estimate, frames, %d cases)" % len(worst),
            "%.2f (%s, %s, %d dB, %.2f false reports)" % (w[0], w[1], w[3], w[2], w[4]), ">= 0", w[0] >= 0)
    for snr in (-42, -40):
        k = {f: {i: r for i, r in q.items() if i <= 100} for f, q in D.get("S30", S, snr).items()}
        P_, R_ = (D.get("GIVE", S, snr, "member-w+" + p, "cal") for p in "PR")
        if any(P_.values()) and any(R_.values()) and any(k.values()):
            a, b, c = pair(P_, k, "delay"), pair(P_, R_, "delay"), pair(R_, k, "delay")
            f = lambda x: "%.2f [%.2f, %.2f]" % (x["diff"], x["lo"], x["hi"])
            t = "%d dB, MeMBer told the strength: " % snr
            hard = snr == -42
            add("R6a" if hard else "R6d", 1, t + "with our candidates it still reports later than KITE (frames)", f(a), "lower limit > 2" if hard else "reported", a["lo"] > 2 if hard else None)
            add("R6b" if hard else "R6e", 1, t + "proposal-only versus replay pipeline, including birth and merge changes (frames)", f(b), "lower limit > 2" if hard else "reported", b["lo"] > 2 if hard else None)
            add("R6c" if hard else "R6f", 1, t + "with candidates and past, delay minus KITE (frames)", f(c), "upper limit < 2" if hard else "reported", c["hi"] < 2 if hard else None)


    for no, b in (("a", "N30"), ("b", "N60")):
        q = [x for x in noi if x["block"] == b and x["arm"] == "kite"]
        if q:
            add("R7" + no, 2, "%d noise scenes of %d frames: share with a label (95 %% upper limit)" % (q[0]["scenes"], q[0]["frames"]), "%.4f (%.4f)" % (q[0]["share"], q[0]["share_upper95"]),
                "< 0.05", q[0]["share_upper95"] < 0.05)
    q = [x for x in noi if x["block"] == "NLONG"]
    if q:
        lim = q[0]["labels_per_scene_upper95"] * 60 / q[0]["frames"]
        add("R7c", 2, "long noise records: labels per 60 frames (Poisson upper limit)", "%.4f (%.4f)" % (q[0]["labels_per_60_frames"], lim), "< 0.05", lim < 0.05)
    for x in noi:
        if x["block"] == "RAND":
            add("R8-" + x["arm"][-1], 2, "untrained random network %s: share of noise scenes with a label (95 %% upper limit)" % x["arm"][-1], "%.4f (%.4f)" % (x["share"], x["share_upper95"]), "< 0.05",
                x["share_upper95"] < 0.05)
    if fair:
        add("R8b", 2, "mean factor of a frame in noise, compiled decoder: trained, hand-set and random networks (95 % interval)",
            "; ".join("%s %.3f+-%.3f" % (k, v["mean"], 1.96 * v["se"]) for k, v in fair.items()), "lower limit <= 1", all(v["mean"] - 1.96 * v["se"] <= 1 for v in fair.values()))
    if origin is not None:
        tgt = [r for r in rows if r["level"] == "kite" and r["arm"] == "kite" and r["targets"] and "@" not in r["family"]]
        ex = sum(r["frames"] / (60 if r["frames"] >= 60 else 30) for r in tgt)
        k = sum(o["origin"] == "noise" and "@" not in o["family"] for o in origin)
        if ex:
            add("R9", 2, "with targets: labels reproduced without echoes per H frames (Poisson upper limit)", "%d in %.0f, %.4f (%.4f)" % (k, ex, k / ex, upper_rate(k, ex)), "< 0.05", upper_rate(k, ex) < 0.05)
    h = D.get("LEARN", S, -44, "hand")
    if any(h.values()):
        p = pair(h, base, "delay")
        add("R10a", 2, "-44 dB: training both networks brings the first right report forward (frames, 95 % interval)", "%.2f [%.2f, %.2f]" % (p["diff"], p["lo"], p["hi"]), "lower limit > 1", p["lo"] > 1)
        e = [pair(D.get("SEEDS", S, -44, s), base, "delay") for s in rp.SEEDS]
        e = [x["diff"] for x in e if x]
        if e:
            add("R10b", 2, "-44 dB: other training seeds minus the chosen one (frames)", ", ".join("%.2f" % x for x in e), "|.| <= 1", max(map(abs, e)) <= 1)


    X = D.get("X30", ("crossk16",), -40)
    fw = D.get("EXCLx", ("crossk16",), -40, "forward")
    if any(fw.values()):
        p, t = pair(fw, X, "delay"), pair(fw, X, "through")
        add("R11a", 3, "crossing, -40 dB: no replay, pool reset and one birth per frame increase delay (frames)", "%.2f [%.2f, %.2f]" % (p["diff"], p["lo"], p["hi"]), "lower limit > 1", p["lo"] > 1)
        add("R11b", 3, "... and fewer pairs come through", "%.3f [%.3f, %.3f]" % (t["diff"], t["lo"], t["hi"]), "upper limit < 0", t["hi"] < 0)
    a = D.get("GIVEx", ("crossk16",), -40, "member-w+R", "cal")
    if any(a.values()) and any(X.values()):
        t, e = pair(a, X, "through"), pair(a, X, "extra")
        add("R11c", 3, "crossing, -40 dB: MeMBer with strength, candidates and stored past, but without exclusive evidence: share of pairs that come through and surplus reports per scene, minus KITE",
            "%.2f [%.2f, %.2f]; %.2f [%.2f, %.2f]" % (t["diff"], t["lo"], t["hi"], e["diff"], e["lo"], e["hi"]), "reported", None)
    M = D.get("M30", ("mixed",), -42)
    ns = D.get("EXCL", ("mixed",), -42, "noshare")
    if any(ns.values()):
        p = pair(ns, M, "delay")
        add("R12", 3, "weak target beside a strong one, -42 dB: ignoring what a removal has left of an echo delays the pair (frames)", "%.2f [%.2f, %.2f]" % (p["diff"], p["lo"], p["hi"]), "lower limit > 0", p["lo"] > 0)
    for no, a, lim in (("R13a", X, 0.90), ("R13b", M, 0.60), ("R13c", D.get("X8", ("cross8",), -30), 0.98)):
        if any(a.values()):
            m = mean_ci(strata(a, "through"))
            add(no, 3, "pairs that come through: %s" % {"R13a": "-40 dB, 16 frames before they meet", "R13b": "-30 and -42 dB", "R13c": "-30 dB, 4 frames before they meet"}[no], f3(m[0]), ">= %.2f" % lim, m[0] >= lim)
    ts = {}
    for r in D.get("D60", ("dense",), 0)["dense"].values():
        import r14_scenes as sc
        s = sc.layout("dense", r["i"], 0, r["frames"])[1]
        for j, t in enumerate(r["tails"]):
            if t >= 0:
                ts.setdefault(int(s[j]), []).append(t)
    if ts:
        v = {s: float(np.mean(x)) for s, x in ts.items()}
        lim = {-30: 0.05, -34: 0.05, -36: 0.15, -38: 0.5, -40: 1.5}
        add("R14", 3, "frames a label outlives its target, by strength", "  ".join("%d dB %.2f" % (s, v[s]) for s in sorted(v, reverse=True)), "  ".join("%.2f" % lim[s] for s in sorted(v, reverse=True)),
            all(v[s] <= lim[s] for s in v))


    e = [x for x in ext if x["rule"] == "either"]
    if len(e) == len(MAIN) and all(x["complete"] and x["configurations"] == 12 for x in e):
        w = min(e, key=lambda x: x["gain_lo_simultaneous"])
        add("R15", 0, "lower GOSPA than the best of five published trackers, each with the better of its two read-outs, in every condition (smallest simultaneous 95 %% lower limit of the gain, m; %d conditions)" % len(e),
            "%.2f (%s)" % (w["gain_lo_simultaneous"], w["condition"]), "> 0", w["gain_lo_simultaneous"] > 0)

    v = []
    for snr in (-40, -42):
        a, q = D.get("RAY", ("straight@ray", "turn@ray"), snr), D.get("S30", S, snr)
        if any(a.values()) and any(q.values()):
            v.append((snr, mean_ci(strata(a, "delay"))[0] / mean_ci(strata(q, "delay"))[0], laws["rayleigh"][str(snr)]["genie"] / laws["uniform"][str(snr)]["genie"]))
    if v:
        add("R16", 0, "Rayleigh echoes, never trained on: delay relative to the training law, against the ratio of the information laws", "  ".join("%d dB %.2f (%.2f)" % x for x in v),
            "within 0.25", all(abs(r - t) <= 0.25 for _, r, t in v))
    v = [(c["block"], c["snr"], c["abs_error"]) for c in clk if c["block"] in ("GEO", "RAY") and c["arm"] == "kite" and c["snr"] in (-40, -42)]
    if v:
        add("R17", 0, "station layouts never seen (GEO) and Rayleigh echoes (RAY): the two clocks predict the first right report scene by scene (mean absolute error, frames)",
            "  ".join("%s %d dB %.2f" % x for x in v), "<= 0.5 at -40 dB, <= 1.0 at -42 dB", all(e <= (0.5 if s == -40 else 1.0) for _, s, e in v))
    a = D.get("LATE", ("straight@late", "turn@late"), -42)
    if any(a.values()):
        m, q = mean_ci(strata(a, "delay")), mean_ci(strata(D.get("S30", S, -42), "delay"))
        add("R18", 0, "unknown birth frame, -42 dB: delay from the birth against births at frame 0", "%.2f against %.2f" % (m[0], q[0]), "within 2.0", abs(m[0] - q[0]) <= 2.0)
    q = [x for x in noi if x["block"] == "N30k"]
    if q:
        add("R19", 0, "clutter without a target: share of scenes with a label (not covered by the bound)", "%.4f (%.4f)" % (q[0]["share"], q[0]["share_upper95"]), "reported", None)
    a, b = D.get("BIAS", ("straight@bias10",), -36, "sync"), D.get("BIAS", ("straight@bias10",), -36)
    if any(a.values()) and any(b.values()):
        p = pair(a, b, "gospa50")
        add("R20", 0, "10 m link offsets, -36 dB: estimating them lowers the GOSPA (m)", "%.2f [%.2f, %.2f]" % (p["diff"], p["lo"], p["hi"]), "upper limit < 0", p["hi"] < 0)
    return out


def minus(s):
    return s.replace("-", "$-$")


def tex(s):
    s = str(s).replace("%", "\\%").replace("|.|", "$|\\cdot|$").replace("...", "\\ldots{}").replace("+-", "$\\pm$")
    for a, b in ((" <= ", " $\\le$ "), (" >= ", " $\\ge$ "), ("<= ", "$\\le$ "), (">= ", "$\\ge$ "), ("< ", "$<$ "), ("> ", "$>$ ")):
        s = s.replace(a, b)
    return re.sub(r"(^|[\s\[(,])-(?=\d)", r"\1$-$", s)


def latex(folder, T, ext, noi, clk, laws, chk, pairs_, evi, giv=()):
    os.makedirs(folder, exist_ok=True)
    mac = {}
    if evi:
        v = {k: x.mean() for k, x in evi.items()}
        mac["account:-44:told:share"] = "%.0f\\,\\%%" % (100 * v["told30"] / v["kite30"])
        mac.update({"account:-44:path": "%.1f" % (v["exact"] - v["best"]), "account:-44:gap": "%.1f" % (v["best"] - v["kite"]), "account:-44:strength": "%.1f" % (v["exact"] - v["known"]),
                    "account:-44:gap:frames": "%.1f" % ((v["best"] - v["kite"]) / laws["uniform"]["-44"]["D1"])})
    for r in T:
        if r["arm"] == "kite" and r["rule"] == "kite":
            for m, f in (("delay", "%.2f"), ("found", "%.3f"), ("cover", "%.3f"), ("gospa50", "%.2f"), ("extra", "%.2f"), ("through", "%.3f"), ("scenes", "%d")):
                if m in r:
                    mac["%s:%d:%s" % (r["block"], r["snr"], m)] = f % r[m]
        if r["rule"] == "cal" and (r["block"] in ("GIVE", "GIVEx") or r["block"] in ("S30c", "X30c") and r["arm"] in ("bp", "member", "member-w")) and r["snr"] in (-40, -42):
            for m, f in (("delay", "%.2f"), ("found", "%.2f"), ("through", "%.2f"), ("labels", "%.1f")):
                if m in r:
                    mac["give:%s%d:%s:%s" % ("" if r["family"] == "single" else r["family"] + ":", r["snr"], r["arm"], m)] = f % r[m]
    for x in ext:
        if x["rule"] == "either":
            for k, f in (("kite", "%.2f"), ("best_gospa", "%.2f"), ("ratio", "%.1f"), ("gain", "%.2f"), ("gain_lo_simultaneous", "%.2f")):
                mac["main:%s:%s" % (x["condition"], k)] = f % x[k]
            mac["main:%s:best" % x["condition"]] = NAMES[x["best"]]
    q = [x for x in ext if x["rule"] == "either"]
    if q:
        mac["main:ratio:smallest"], mac["main:ratio:largest"] = ("%.1f" % f(x["ratio"] for x in q) for f in (min, max))
    for snr, r in laws["uniform"].items():
        for k, f in (("converse_0.05", "bound"), ("genie", "told"), ("D1", "rate"), ("D0", "noiserate")):
            mac["law:%s:%s" % (snr, f)] = "%.2f" % r[k]
    for x in noi:
        k = "noise:%s:%s:" % (x["block"], x["arm"] if x["rule"] == "kite" else "%s%s/%s" % (x["arm"], "@%d" % x["told"] if x["told"] else "", x["rule"]))
        mac.update({k + "count": "%d/%d" % (x["scenes_with_label"], x["scenes"]), k + "share": "%.4f" % x["share"], k + "upper": "%.4f" % x["share_upper95"]})
    for c in clk:
        k = "clock:%s:%d:%s:" % (c["block"], c["snr"], c["arm"])
        mac.update({k + m: "%.2f" % c[m] for m in ("evidence", "search", "predicted", "measured", "error", "abs_error")})
    for p in pairs_:
        mac["pair:" + p["name"]] = minus("%.2f" % p["diff"])
        mac["pair:" + p["name"] + ":ci"] = minus("[%.2f,\\,%.2f]" % (p["lo"], p["hi"]))
    for c in chk:
        mac["check:" + c["check"]] = c["verdict"] or c["value"]
    p = os.path.join(folder, "..", "..", "latency.json")
    if os.path.exists(p):
        x = np.array([q for q in json.load(open(p))["runs"].get("1", []) if q[1] >= 8], float)
        if len(x):
            mac["cpu:frame"], mac["cpu:search"] = "%.1f" % np.median(x[:, 2]), "%.0f" % (100 * x[:, 3:5].sum() / x[:, 2].sum())
    with open(os.path.join(folder, "values.tex"), "w", encoding="utf-8") as f:
        f.write("".join("\\setval{%s}{%s}\n" % kv for kv in sorted(mac.items())))
    e = [x for x in ext if x["rule"] == "either"]
    if e:
        L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule", "Condition & $n$ & KITE & " + " & ".join(NAMES[m] for m in FIVE) + " \\\\", "\\midrule"]
        for x in e:
            winners = min(x["kite"], x["best_gospa"])
            cells = []
            for m in ("kite",) + FIVE:
                s = "%.2f" % x[m]
                if m == x["best"]:
                    s = "\\underline{" + s + "}"
                if x[m] == winners:
                    s = "\\textbf{" + s + "}"
                cells.append(s)
            L.append("%s & %d & %s \\\\" % (minus(x["condition"]) + ("\\,dB" if x["snr"] else ""), x["scenes"], " & ".join(cells)))
        cpu = {r["arm"]: r["tracker_cpu"] / r["frames"] for r in T if r["block"] in ("S30", "S30c") and r["snr"] == -40 and r["rule"] in ("kite", "own")}
        if all(m in cpu for m in ("kite",) + FIVE):
            L.append("\\midrule Processor time per frame (s) & & %s \\\\" % " & ".join("%.2f" % cpu[m] for m in ("kite",) + FIVE))
        open(os.path.join(folder, "tab_main.tex"), "w").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")

    P = {p["name"]: p for p in pairs_ if p["metric"] == "delay"}
    L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{4.0cm}rr@{}}", "\\toprule", "Change & SNR (dB) & Delay (frames) \\\\"]
    for head, names in (("The past", ("h8", "h16", "h24", "noreread", "noreread b4", "noreread b16")), ("Search and learning", ("x4", "b4", "b16", "hand enc", "hand enc b16", "hand dec", "hand")),
                        ("Shared echoes", ("forward mixed", "forward cross", "forward dense", "noshare mixed", "noshare cross", "noshare dense"))):
        q = [P[k] for k in names if k in P]
        if q:
            L.append("\\midrule \\multicolumn{3}{@{}l}{\\emph{%s}}\\\\" % head)
        L += ["%s & %s & $%+.2f$ $[%.2f,\\,%.2f]$ \\\\" % (x["text"], minus(x["scenes"].replace(" dB", "")), x["diff"], x["lo"], x["hi"]) for x in q]
    open(os.path.join(folder, "tab_parts.tex"), "w", encoding="utf-8").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")

    G = {}
    for r in T:
        if (r["block"] in rp.TIER[3] or r["block"] == "S30" and r["snr"] in (-36, -40, -42)) and r["family"].split("@")[0] != "null" and "delay" in r and r["rule"] == "kite":
            G.setdefault((r["family"], r["arm"]), {})[r["snr"]] = r
    L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.95cm}rrrrr@{}}", "\\toprule", " & \\multicolumn{3}{c}{Delay (frames)} & Found & GOSPA\\\\ Condition & $-36$ & $-40$ & $-42$\\,dB & & (m)\\\\", "\\midrule"]
    for key in sorted(G, key=lambda k: (k != ("single", "kite"), list(SCOPE).index(k[0]) if k[0] in SCOPE else 99, k[1] != "kite")):
        g, (fam, arm) = G[key], key
        name = SCOPE.get(fam, fam) + {"kite": "", "sync": ", estimated" if "bias" in fam else ", offsets estimated", "accel": ", acceleration tracked"}.get(arm, ", " + arm)
        last = g[max(g)] if 0 in g else g.get(-40, g[min(g)])
        cells = "\\multicolumn{3}{c}{%.2f (mixed)}" % g[0]["delay"] if 0 in g else " & ".join("%.2f" % g[s]["delay"] if s in g else "" for s in (-36, -40, -42))
        L.append("%s & %s & %.3f & %.2f \\\\" % (name, cells, last["found"], last["gospa50"]))
    open(os.path.join(folder, "tab_scope.tex"), "w").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")

    rag = ">{\\raggedright\\arraybackslash}"
    L = ["\\begin{tabular}{@{}l%sp{7.6cm}%sp{5.0cm}%sp{2.7cm}l@{}}" % (rag, rag, rag), "\\toprule", "No. & Statement & Result & Limit & \\\\"]
    last = None
    for c in chk:
        if c["claim"] != last:
            last = c["claim"]
            L.append("\\midrule \\multicolumn{5}{@{}l}{\\emph{%s}}\\\\" % {1: "Evidence on demand", 2: "One budget", 3: "Exclusive evidence"}.get(int(last), "The whole tracker and its scope"))
        L.append("%s & %s & %s & %s & %s \\\\" % (c["check"], tex(c["statement"]), tex(c["value"]), tex(c["limit"]), {"holds": "holds", "FAILS": "\\textbf{fails}"}.get(c["verdict"], "")))
    open(os.path.join(folder, "tab_checks.tex"), "w", encoding="utf-8").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    if giv:
        L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule", "Tracker & SNR & \\multicolumn{2}{c}{Delay} & \\multicolumn{2}{c}{Found} & \\multicolumn{2}{c}{Labels}\\\\", "& (dB) & own & ours & own & ours & own & ours\\\\", "\\midrule"]
        for g in giv:
            L.append("%s & $%d$ & %.1f & %.1f & %.2f & %.2f & %.1f & %.1f \\\\" % (g["tracker"], g["snr"], g["delay"], g["delay_given"], g["found"], g["found_given"], g["labels"], g["labels_given"]))
        open(os.path.join(folder, "tab_given.tex"), "w").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    return len(mac)


SCOPE = {"single": "training model", "single@ray": "Rayleigh echoes", "single@geo": "new station layouts", "single@late": "unknown birth frame", "single@clut": "clutter and direct path",
         "single@fade25": "a quarter of the echoes missing", "single@bias10": "10\\,m link offsets", "accel": "acceleration 0.3\\,m/s$^2$", "brake-turn": "braking turn", "s-turn": "S-turn",
         "late-turn": "turn after a straight leg", "turn5": "turn of 5$^\\circ$/s", "dense8": "eight targets, 60 frames", "stream": "births and deaths over 600 frames"}
PAIRS = [
    ("current cross", "current-frame removal only, multiple births allowed", ("EXCLnow", ("crossk16",), -40, "current"), ("X30", "kite")),
    ("matched replay", "same MeMBer proposal and merge, no replay minus replay", ("GIVE0", ("straight", "turn"), -42, "member-w+R0"), ("GIVE", "member-w+R")),
    ("h8", "history limited to 8 frames", ("HIST", ("straight", "turn"), -44, "h8"), ("S60", "kite")),
    ("h16", "history limited to 16 frames", ("HIST", ("straight", "turn"), -44, "h16"), ("S60", "kite")),
    ("h24", "history limited to 24 frames", ("HIST", ("straight", "turn"), -44, "h24"), ("S60", "kite")),
    ("noreread", "no reading before the nominating window", ("HIST", ("straight", "turn"), -44, "noreread"), ("S60", "kite")),
    ("hand", "both set by hand", ("LEARN", ("straight", "turn"), -44, "hand"), ("S60", "kite")),
    ("hand dec", "decoder set by hand", ("LEARN", ("straight", "turn"), -44, "hand-dec"), ("S60", "kite")),
    ("hand enc", "encoder set by hand", ("LEARN", ("straight", "turn"), -44, "hand-enc"), ("S60", "kite")),
    ("noreread b16", "the same, one sixteenth of the search", ("BUDGET", ("straight", "turn"), -44, "noreread-b16"), ("BUDGET", "b16")),
    ("noreread b4", "the same, a quarter of the search", ("BUDGET", ("straight", "turn"), -44, "noreread-b4"), ("BUDGET", "b4")),
    ("b16", "one sixteenth of the search", ("BUDGET", ("straight", "turn"), -44, "b16"), ("S60", "kite")),
    ("b4", "a quarter of the search", ("BUDGET", ("straight", "turn"), -44, "b4"), ("S60", "kite")),
    ("x4", "four times the search", ("BUDGET", ("straight", "turn"), -44, "x4"), ("S60", "kite")),
    ("forward mixed", "declared echoes leave later frames only, strong and weak", ("EXCL", ("mixed",), -42, "forward"), ("M30", "kite")),
    ("forward cross", "declared echoes leave later frames only, crossing", ("EXCLx", ("crossk16",), -40, "forward"), ("X30", "kite")),
    ("forward dense", "declared echoes leave later frames only, six targets", ("EXCLd", ("dense",), 0, "forward"), ("D60", "kite")),
    ("noshare mixed", "remaining share of an echo ignored, strong and weak", ("EXCL", ("mixed",), -42, "noshare"), ("M30", "kite")),
    ("noshare cross", "remaining share of an echo ignored, crossing", ("EXCLx", ("crossk16",), -40, "noshare"), ("X30", "kite")),
    ("noshare dense", "remaining share of an echo ignored, six targets", ("EXCLd", ("dense",), 0, "noshare"), ("D60", "kite")),
    ("hand enc b16", "the same, one sixteenth of the search", ("BUDGET", ("straight", "turn"), -44, "hand-enc-b16"), ("BUDGET", "b16")),
    ("bias sync", "link offsets of 10 m estimated", ("BIAS", ("straight@bias10",), -36, "sync"), ("BIAS", "kite")),
]


def main():
    ap = argparse.ArgumentParser(description="Aggregate scene records and check the registered criteria.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--theory", default=os.path.join(HERE, "..", "theory"))
    a = ap.parse_args()
    out, tab = os.path.abspath(a.out), os.path.join(os.path.abspath(a.out), "tables")
    rows = read_all(out)
    D = Data(rows)
    laws = json.load(open(os.path.join(a.theory, "laws.json")))
    T = table(rows)
    write(os.path.join(tab, "table.csv"), T)
    write(os.path.join(tab, "scenes.csv"), [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows])
    ps = []
    for name, text, (b, fams, snr, arm), (b0, arm0) in PAIRS:
        x, y = D.get(b, fams, snr, arm), D.get(b0, fams, snr, arm0)
        for m in ("delay", "weak_delay", "found", "cover", "gospa50", "extra", "never_labels", "through", "both_at_meet", "tracker_cpu"):
            if any(x.values()) and any(y.values()) and all(m in r for q in (x, y) for v in q.values() for r in v.values()):
                p = paired(x, y, m)
                if p:
                    ps.append(dict(name=name if m == "delay" else name + " " + m, text=text, scenes="%d dB" % snr if snr else "mixed", metric=m, arm=arm, base=arm0, block=b, **p))
    write(os.path.join(tab, "pairs.csv"), ps)
    ext = external(D)
    write(os.path.join(tab, "external.csv"), ext)
    noi = noise(rows)
    write(os.path.join(tab, "noise.csv"), noi)
    cr, clk = clocks(D, a.theory)
    write(os.path.join(tab, "clocks.csv"), cr)
    write(os.path.join(tab, "clock_summary.csv"), clk)
    pri = price_curve(D, a.theory)
    write(os.path.join(tab, "price.csv"), pri)
    giv = given(D)
    write(os.path.join(tab, "given.csv"), giv)
    p = os.path.join(tab, "origin.csv")
    origin = list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else None
    p = os.path.join(tab, "fair.json")
    fair = json.load(open(p)) if os.path.exists(p) else {}
    evi = evidence(a.theory)
    chk = checks(D, rows, ext, noi, clk, pri, laws, origin, fair, evi, T)
    write(os.path.join(tab, "checks.csv"), chk, ["check", "claim", "statement", "value", "limit", "verdict"])
    n = latex(os.path.join(tab, "latex"), T, ext, noi, clk, laws, chk, ps, evi, giv)
    for c in chk:
        print("%-12s %-6s %s: %s (%s)" % (c["check"], c["verdict"], c["statement"], c["value"], c["limit"]))
    print(len(T), "rows in table.csv,", len(ps), "paired comparisons,", n, "values for the manuscript")


if __name__ == "__main__":
    main()
