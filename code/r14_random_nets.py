import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main(n=3):
    z = np.load(os.path.join(HERE, "..", "model", "decoder_init.npz"), allow_pickle=False)
    out = os.path.join(HERE, "..", "model", "random")
    os.makedirs(out, exist_ok=True)
    for s in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([14, 77, s]))
        p = {}
        for k in z.files:
            if k == "meta":
                continue
            v = np.asarray(z[k], float)
            if k in ("ls0", "le0"):
                p[k] = v + rng.uniform(-np.log(2), np.log(2), v.shape)
            elif k == "ba":
                p[k] = np.array([rng.uniform(-5, -1), rng.uniform(-0.5, 0.5)])
            else:
                p[k] = rng.standard_normal(v.shape)
        np.savez(os.path.join(out, "decoder_random%d.npz" % s), meta="{}", **p)
    print(n, "random networks ->", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
