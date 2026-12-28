import json
import os
import sys

K = ("kite",)
ST = ("straight", "turn")
FIVE = ("bp", "member", "epf", "dpa4", "plotdp")
SIX = FIVE + ("member-w",)
HAND = ("member-w+P", "member-w+R")
CAND = ("bp+P", "member+P", "epf+P")
RAND = tuple("random%d" % s for s in range(3))


def other_seeds():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "r14", "choice.json")
    c = json.load(open(p)) if os.path.exists(p) else dict(seed=-1, candidates=dict.fromkeys(map(str, range(5))))
    return tuple("seed%s" % s for s in sorted(c["candidates"]) if int(s) != c["seed"])


SEEDS = other_seeds()

TIER = {
    0: {
        "CALW": ("cmp", ("null",), (-30, -34, -36, -38, -40, -42, -44), (50001, 50301), ("member-w",), 30),
        "CALP": ("mix", ("null",), (-40, -42), (50001, 50301), HAND, 30),
        "CALQ": ("mix", ("null",), (0,), (50001, 50301), CAND, 30),
    },
    1: {
        "N30": ("kite", ("null",), (0,), (1, 3001), K, 30),
        "N30c": ("cmp", ("null",), (0,), (1, 301), FIVE, 30),
        "N30w": ("cmp", ("null",), (-40, -42), (1, 301), ("member-w",), 30),
        "N60": ("kite", ("null",), (0,), (1, 601), K, 60),
        "S30": ("kite", ST, (-30, -34, -36, -38, -40, -42), (1, 101), K, 30),
        "S30c": ("cmp", ST, (-30, -34, -36, -38, -40, -42), (1, 101), SIX, 30),
        "S30q": ("kite", ST, (-40, -42), (1, 101), ("kite-cal",), 30),
        "S60": ("kite", ST, (-44,), (1, 201), K, 60),
        "S60c": ("cmp", ST, (-44,), (1, 101), SIX, 60),
        "S60w": ("kite", ST, (-46,), (1, 101), K, 60),
        "X30": ("kite", ("crossk16",), (-36, -40), (1, 201), K, 30),
        "X30c": ("cmp", ("crossk16",), (-36, -40), (1, 201), SIX, 30),
        "X8": ("kite", ("cross8",), (-30,), (1, 301), K, 8),
        "X8c": ("cmp", ("cross8",), (-30,), (1, 301), SIX, 8),
        "M30": ("kite", ("mixed",), (-40, -42), (1, 201), K, 30),
        "M30c": ("cmp", ("mixed",), (-40, -42), (1, 201), SIX, 30),
        "D60": ("kite", ("dense",), (0,), (1, 201), K, 60),
        "D60c": ("cmp", ("dense",), (0,), (1, 101), SIX, 60),
        "T30": ("kite", ("turn5",), (-40,), (1, 201), K, 30),
        "T30c": ("cmp", ("turn5",), (-40,), (1, 201), SIX, 30),
    },
    2: {
        "HIST": ("kite", ST, (-44,), (1, 101), ("h8", "h16", "h24", "noreread"), 60),
        "PRICE": ("kite", ST, (-44,), (1, 101), ("price-3", "price+3", "price+6"), 60),
        "PRICEw": ("kite", ST, (-42,), (1, 101), ("price-3", "price+3", "price+6"), 30),
        "GIVE": ("mix", ST, (-40, -42), (1, 101), HAND, 30),
        "GIVEx": ("mix", ("crossk16",), (-40,), (1, 201), HAND, 30),
        "GIVEp": ("mix", ST, (-38, -40, -42), (1, 51), CAND, 30),
        "N30m": ("mix", ("null",), (-42,), (1, 301), HAND, 30),
        "EXCL": ("kite", ("mixed",), (-42,), (1, 201), ("forward", "noshare"), 30),
        "EXCLx": ("kite", ("crossk16",), (-40,), (1, 201), ("forward", "noshare"), 30),
        "EXCLd": ("kite", ("dense",), (0,), (1, 101), ("forward", "noshare"), 60),
        "TIME": ("kite", ("crossk6", "crossk10"), (-40,), (1, 201), K, 30),
        "RAND": ("kite", ("null",), (0,), (1, 501), RAND, 30),
        "LEARN": ("kite", ST, (-44,), (1, 101), ("hand", "hand-dec", "hand-enc"), 60),
        "SEEDS": ("kite", ST, (-44,), (1, 101), SEEDS, 60),
        "BUDGET": ("kite", ST, (-44,), (1, 101), ("b16", "b4", "x4", "noreread-b16", "noreread-b4", "hand-enc-b16", "hand-enc-b4"), 60),
    },
    3: {
        "RAY": ("kite", ("straight@ray", "turn@ray"), (-36, -40, -42), (1, 101), K, 30),
        "RAYc": ("cmp", ("straight@ray", "turn@ray"), (-36, -40, -42), (1, 101), ("bp", "member", "member-w"), 30),
        "GEO": ("kite", ("straight@geo", "turn@geo"), (-36, -40, -42), (1, 101), K, 30),
        "GEOc": ("cmp", ("straight@geo", "turn@geo"), (-36, -40, -42), (1, 101), ("bp", "member", "member-w"), 30),
        "LATE": ("kite", ("straight@late", "turn@late"), (-42,), (1, 101), K, 60),
        "CLUT": ("kite", ("straight@clut", "turn@clut"), (-36, -40), (1, 101), K, 30),
        "CLUTc": ("cmp", ("straight@clut", "turn@clut"), (-36, -40), (1, 101), ("bp", "member", "member-w"), 30),
        "N30k": ("kite", ("null@clut",), (0,), (1, 301), K, 30),
        "FADE": ("kite", ("straight@fade25", "turn@fade25"), (-40,), (1, 101), K, 30),
        "BIAS": ("kite", ("straight@bias10",), (-36, -40), (1, 201), ("kite", "sync"), 30),
        "BIAS0": ("kite", ("straight",), (-36, -40), (1, 101), ("sync",), 30),
        "MAN": ("kite", ("accel", "brake-turn", "s-turn", "late-turn"), (-40,), (1, 101), ("kite", "accel"), 30),
        "MAN5": ("kite", ("turn5",), (-40,), (1, 101), ("accel",), 30),
        "D8": ("kite", ("dense8",), (0,), (1, 101), K, 60),
        "LONG": ("kite", ("stream",), (0,), (1, 41), K, 600),
        "NLONG": ("kite", ("null",), (0,), (1, 41), K, 600),
    },
}

SMALL = {
    "CALW": ("cmp", ("null",), (-36, -40), (850001, 850003), ("member-w",), 30),
    "CALP": ("mix", ("null",), (-40,), (850001, 850003), HAND, 30),
    "N30": ("kite", ("null",), (0,), (800001, 800003), K, 30),
    "N30c": ("cmp", ("null",), (0,), (800001, 800002), FIVE, 30),
    "S30": ("kite", ("straight",), (-36, -40), (800001, 800002), K, 30),
    "S30c": ("cmp", ("straight",), (-36, -40), (800001, 800002), SIX, 30),
    "X8": ("kite", ("cross8",), (-30,), (800001, 800003), K, 8),
    "X8c": ("cmp", ("cross8",), (-30,), (800001, 800002), ("bp", "member"), 8),
    "GIVE": ("mix", ("straight",), (-40,), (800001, 800002), HAND, 30),
    "GIVEp": ("mix", ("straight",), (-40,), (800001, 800002), CAND, 30),
    "EXCL": ("kite", ("mixed",), (-40,), (800001, 800002), ("kite", "forward", "noshare"), 30),
    "RAND": ("kite", ("null",), (0,), (800001, 800002), ("random0",), 30),
    "GEO": ("kite", ("turn@geo", "straight@ray"), (-36,), (800001, 800002), K, 30),
    "D60": ("kite", ("dense",), (0,), (800001, 800002), K, 60),
}
DEV = {
    "DH": ("kite", ST, (-44,), (900001, 900009), ("kite", "noreread", "h24"), 60),
    "DP": ("kite", ST, (-42,), (900001, 900009), ("kite", "price-3", "price+3", "r13"), 30),
    "DX": ("kite", ("crossk16",), (-40,), (900001, 900013), ("kite", "forward", "noshare"), 30),
    "DM": ("kite", ("mixed",), (-42,), (900001, 900009), ("kite", "forward", "noshare"), 30),
    "DD": ("kite", ("dense",), (0,), (900001, 900004), ("kite", "forward", "noshare"), 60),
    "DG": ("kite", ("straight@geo", "turn@geo", "straight@ray", "turn@ray"), (-40,), (900001, 900005), K, 30),
    "DL": ("kite", ("straight@late",), (-42,), (900001, 900003), K, 60),
    "DQ": ("mix", ST, (-40, -42), (900001, 900017), HAND, 30),
    "DQc": ("cmp", ST, (-40, -42), (900001, 900017), ("bp", "member", "member-w"), 30),
    "DQk": ("kite", ST, (-40, -42), (900001, 900017), K, 30),
    "DQn": ("mix", ("null",), (-42,), (900001, 900041), HAND, 30),
    "DC": ("cmp", ("straight",), (-40,), (900001, 900003), FIVE, 30),
    "DB": ("kite", ST, (-44,), (900001, 900007), ("b16", "noreread-b16"), 60),
    "DR": ("kite", ("null",), (0,), (900001, 900003), RAND, 30),
    "DS": ("kite", ("stream",), (0,), (900001, 900002), K, 600),
}


REGISTERED = {b: c for t in TIER.values() for b, c in t.items()}
SUPPORT = {
    0: {"CALZ": ("mix", ("null",), (-42,), (50001, 50301), ("member-w+R0",), 30)},
    1: {
        "N30q": ("kite", ("null",), (0,), (1, 501), ("kite-cal",), 30),
        "N30t": ("cmp", ("null",), (-30, -34, -36, -38), (1, 101), ("member-w",), 30),
        "N60c": ("cmp", ("null",), (-44,), (1, 151), SIX, 60),
    },
    2: {
        "N30z": ("mix", ("null",), (-42,), (1, 301), ("member-w+R0",), 30),
        "GIVE0": ("mix", ST, (-42,), (1, 101), ("member-w+R0",), 30),
        "EXCLnow": ("kite", ("crossk16",), (-40,), (1, 201), ("current",), 30),
    },
    3: {"LATE0": ("kite", ("straight@early", "turn@early"), (-42,), (1, 101), K, 60)},
}
for tier, added in SUPPORT.items():
    TIER[tier].update(added)
SMALL.update({
    "CALZ": ("mix", ("null",), (-42,), (850001, 850002), ("member-w+R0",), 30),
    "GIVE0": ("mix", ("straight",), (-42,), (800001, 800002), ("member-w+R0",), 30),
    "EXCLnow": ("kite", ("crossk16",), (-40,), (800001, 800002), ("current",), 30),
    "LATE0": ("kite", ("straight@early",), (-42,), (800001, 800002), K, 60),
    "NLONG": ("kite", ("null",), (0,), (800001, 800002), K, 65),
})
LONG = {b: c for t in TIER.values() for b, c in t.items()}
PLANS = {**{"tier%d" % t: c for t, c in TIER.items()}, "long": LONG, "small": SMALL, "dev": DEV}


UNIT = dict(kite=85, bp=110, member=75, epf=50, dpa4=100, plotdp=45)
FACTOR = {"x4": 1.55, "b16": 0.8, "b4": 0.85, "noreread-b16": 0.8, "noreread-b4": 0.85, "hand-enc-b16": 0.8, "hand-enc-b4": 0.85, "accel": 1.1, "sync": 1.2}


def cost(job):
    _, _, level, fam, _, _, arm, nfr, _ = job
    n = nfr / 30
    if level == "kite":
        return UNIT["kite"] * n * FACTOR.get(arm, 1.0) * (0.8 if nfr == 8 else 1.05 if n > 1 else 1.0)
    if level == "mix":
        name, how = arm.split("+")
        return (UNIT["kite"] + UNIT[name.split("-")[0]]) * n + (how == "R") * 15 * n * n
    c = UNIT[arm.split("-")[0]] * n
    if fam.startswith("dense"):
        c *= 1.6 if arm == "bp" else 1.1
    return c * (2.0 if nfr == 8 and arm == "bp" else 1.0)


def table(plan, jobs, md=False):
    total = 0.0
    n_all = 0
    for b, c in plan.items():
        q = [j for j in jobs if j[1] == b]
        if not q:
            continue
        h = sum(map(cost, q)) / 3600
        total, n_all = total + h, n_all + len(q)
        row = (b, c[0], " ".join(c[1]), " ".join(map(str, c[2])), "%d-%d" % (c[3][0], c[3][1] - 1), " ".join(c[4]), c[5], len(q), h)
        print("| %s | %s | %s | %s | %s | %s | %d | %d | %.1f |" % row if md else "%-7s %-5s %-46s %-24s %-12s %-46s %4d %6d %7.1f h" % row)
    print("| 合计 | | | | | | | %d | %.0f |" % (n_all, total) if md else "total %d jobs, about %.0f processor hours" % (n_all, total))


if __name__ == "__main__":
    import r14_run as run
    md = "--md" in sys.argv
    for t in sorted(TIER):
        print("\n**第 %d 层**\n\n| 块 | 级 | 场景 | 信噪比 dB | 编号 | 臂 | 帧 | 任务 | CPU 小时 |\n|---|---|---|---|---|---|---|---|---|" % t if md else "tier %d" % t)
        table(TIER[t], run.jobs_of(TIER[t], ""), md)
    j = run.jobs_of(LONG, "")
    key = {(q[3], q[4], q[5], q[7]) for q in j}
    print("\nall tiers: %d jobs, %d different scenes, %d frames, about %.0f processor hours" % (len(j), len(key), sum(q[7] for q in j), sum(map(cost, j)) / 3600))
