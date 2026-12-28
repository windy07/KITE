import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / "model"
METHODS = ("kite", "bp", "member", "epf", "dpa4", "plotdp")


def check_weights():
    report = json.loads((MODEL / "r14/training_report.json").read_text(encoding="utf-8"))
    choice = json.loads((MODEL / "r14/choice.json").read_text(encoding="utf-8"))
    best = max((r for r in report["runs"] if r["converged"]), key=lambda r: r["mean"])
    if choice["seed"] != best["seed"]:
        raise ValueError("The recorded choice differs from the selection criterion.")
    for run in report["runs"]:
        path = MODEL / "r14" / f"decoder_s{run['seed']}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["sha256"]:
            raise ValueError(f"Checkpoint mismatch in {path.name}")
    for path in (MODEL / "decoder.npz", MODEL / "r14/decoder.npz"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != best["sha256"]:
            raise ValueError(f"Deployment copy differs from selected weights in {path}")
    print(f"Decoder    seed {best['seed']} | step {best['best_step']} | {best['parameters']} parameters")
    print(f"Verified   {len(report['runs'])} checkpoints and both deployment copies")


def show_table():
    groups = defaultdict(dict)
    with (DATA / "summary_methods.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["main"], row["cond"], row["snr"]
            groups[key][row["method"]] = row
    print("\nTable II    Mean position GOSPA in metres (lower is better)\n")
    labels = ("KITE", "BP", "MeMBer", "EPF", "DP", "Plot-DP")
    print(f"{'Block':<7}{'Scene':<12}{'dB':>6}{'N':>6}" + "".join(f"{m:>10}" for m in labels))
    for (block, scene, snr), rows in sorted(groups.items()):
        levels = "multi" if scene == "dense" else snr
        n = rows["kite"]["scenes"]
        values = [float(rows[m]["gospa"]) for m in METHODS]
        print(f"{block:<7}{scene:<12}{levels:>6}{n:>6}" + "".join(f"{v:10.2f}" for v in values))
    numbers = json.loads((DATA / "numbers.json").read_text(encoding="utf-8"))
    print(f"\nHistory replay at -44 dB, {numbers['h.n']} paired trials")
    print(f"Delay      {numbers['h.noreread.delay']} -> {numbers['h.full.delay']} frames")
    print(f"Recovered  {numbers['h.noreread.diff']} frames, 95% CI "
          f"[{numbers['h.noreread.lo']}, {numbers['h.noreread.hi']}]")
    print(f"\n90% initiation within 30 frames: {numbers['s.req.kite']} dB for KITE, "
          f"{numbers['s.req.best']} dB for {numbers['s.req.bestname']}")


if __name__ == "__main__":
    check_weights()
    show_table()
