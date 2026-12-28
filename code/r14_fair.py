import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.path.abspath(os.path.join(HERE, "..", "model"))
NETS = {"trained": "decoder.npz", "hand-set": "decoder_init.npz", "random 1": "random/decoder_random0.npz", "random 2": "random/decoder_random1.npz", "random 3": "random/decoder_random2.npz"}


def main():
    ap = argparse.ArgumentParser(description="Evaluate one-frame evidence factors on independent noise scenes.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--first", type=int, default=960001)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import arc_core as ac
    import kite_decoder as kd
    import kite_tracker as kk
    import r14_scenes as sc
    net = {k: kd.Net(os.path.join(MODEL, f)) for k, f in NETS.items()}
    sums = {k: [] for k in NETS}
    big = {k: 0.0 for k in NETS}
    for s in range(a.scenes):
        S, tr, F = sc.load("null", a.first + s, 0, 30)
        Q = np.stack([ac.quantise(ac.power_maps(S, Y)) for Y in F])
        geo, n = ac.geo(S), a.tokens
        rng = np.random.default_rng(np.random.SeedSequence([14, 77, s]))
        v, h = rng.uniform(8, 16, n), rng.uniform(0, 2 * math.pi, n)
        cell = np.column_stack([10 * np.round(rng.uniform(-60, 60, (n, 2))), np.round(v * np.cos(h)), np.round(v * np.sin(h)), rng.choice(kk.OMS, n)])
        kind = np.sort(rng.integers(0, 2, n))
        cell[kind == 1, 4] = 0
        k0 = 0
        for name, N in net.items():
            tk = kd.join([N.fresh(cell[kind == q], q, 0.0) for q in (0, 1)])
            f = np.arange(30)
            last = np.zeros((n, 30))
            kd.advance(Q, f, f * kk.DT, *kd._args(tk), np.ones(n, np.uint8), 1000.0, N.par, kd.BT_CERT, kd.SC, *geo, *kd.NONE, last)
            z = np.exp(last)
            sums[name] += z.mean(0).tolist()
            big[name] = max(big[name], float(z.max()))
    res = {}
    for k, v in sums.items():
        v = np.array(v)
        clusters = v.reshape(a.scenes, 30).mean(1)
        res[k] = dict(mean=float(v.mean()), se=float(clusters.std(ddof=1) / math.sqrt(a.scenes)),
                      frame_se=float(v.std(ddof=1) / math.sqrt(len(v))), scenes=a.scenes,
                      frames=len(v), hypotheses=a.tokens, largest=big[k], scene_means=clusters.tolist())
        print("%-10s mean factor %.5f +- %.5f over %d frames, largest single factor %.1f" % (k, res[k]["mean"], 1.96 * res[k]["se"], len(v), big[k]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
