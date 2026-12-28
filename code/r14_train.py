import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time

if __name__ == "__main__" and "--devices" in sys.argv:
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=%s" % sys.argv[sys.argv.index("--devices") + 1]

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAMILY = dict(train=1401, select=1402, test=1403, null=1404)


def bank_seed(role, *more):
    import numpy as np
    return np.random.SeedSequence([FAMILY[role], *more])


def key_of(role, *more):
    import jax
    k = jax.random.PRNGKey(FAMILY[role])
    for m in more:
        k = jax.random.fold_in(k, m)
    return k


class Set:

    def __init__(self, kt, mc, role, n):
        self.kt, self.mc, self.role, self.n = kt, mc, role, n
        self.bank = kt.replicate(kt.noise_bank(bank_seed(role)))

    def __call__(self, p):
        import jax.numpy as jnp
        import numpy as np
        kt, keep, out, cur = self.kt, self.mc.bank, [], []
        self.mc.bank = self.bank
        try:
            for q, (kind, mode, s, T) in enumerate(kt.VAL):
                lz = self.mc.run(p, key_of(self.role, q), kind, mode, T, -1.0, (s, s), self.n)[0]
                out.append(np.asarray(kt.score(jnp.asarray(lz), jnp.full(len(lz), s))))
                cur.append(np.cumsum(lz, 1).mean(0))
        finally:
            self.mc.bank = keep
        return np.array(out), cur


def paired(a, b):
    d = a - b
    return float(d.mean()), float(math.sqrt((d.var(axis=1, ddof=1) / d.shape[1]).sum()) / d.shape[0])


def train(a, seed, mc, select):
    import jax
    import numpy as np
    import kite_train as kt
    name = "decoder_s%d" % seed
    base = os.path.join(a.out, name)
    if os.path.exists(base + "_done.json"):
        return json.load(open(base + "_done.json"))
    t0 = time.time()
    p = kt.init(key_of("train", seed, 0))
    zero = lambda q: jax.tree_util.tree_map(lambda x: x * 0, q)
    m, v, ema = zero(p), zero(p), p
    steps = open(base + "_steps.csv", "w")
    steps.write("step,stage,lr,bank,kind,order,snr_low,snr_high,frames,side,loss,gradient_norm\n")
    evals = open(base + "_evals.jsonl", "w")

    def put(d):
        evals.write(json.dumps(d) + "\n")
        evals.flush()
    val, cur = select(ema)
    best, best_p, best_step, stage, stale, lr, run = val, ema, 0, 0, 0, a.lr, []
    put(dict(step=0, stage=0, lr=lr, select=val.mean(1).tolist(), mean=float(val.mean()), curves=[[round(float(x), 3) for x in c] for c in cur]))
    step, bank = 0, -1
    while step < a.max_steps and time.time() - t0 < a.hours * 3600 and stage < a.stages:
        if step // a.bank_steps != bank:
            bank = step // a.bank_steps
            mc.bank = kt.replicate(kt.noise_bank(bank_seed("train", seed, bank)))
        step += 1
        kind, mode, lo, hi, T = kt.BANDS[step % len(kt.BANDS)]
        side = -1.0 if (step // len(kt.BANDS)) % 2 else 1.0
        loss, g = mc.grad(p, key_of("train", seed, 1, step), kind, mode, T, side, (lo, hi))
        p, m, v, ema, gn = kt.adam(p, m, v, ema, g, lr, step)
        run.append(loss)
        steps.write("%d,%d,%.3e,%d,%d,%s,%.1f,%.1f,%d,%d,%.6f,%.6f\n" % (step, stage, lr, bank, kind, mode, lo, hi, T, side, loss, float(gn)))
        if step % a.every:
            continue
        steps.flush()
        val, cur = select(ema)
        gain, se = paired(val, best)
        if gain > 0:
            best, best_p, best_step = val, ema, step
        stale = 0 if gain + 1.96 * se > a.tol and gain > 0.25 * a.tol else stale + 1
        put(dict(step=step, stage=stage, lr=lr, train_loss=float(np.mean(run)), select=val.mean(1).tolist(), mean=float(val.mean()), gain=gain, se=se,
                 stale=stale, best_step=best_step, seconds=round(time.time() - t0, 1), curves=[[round(float(x), 3) for x in c] for c in cur]))
        print("seed %d step %5d stage %d lr %.1e  train %.4f  selection %.5f  gain %+.5f +- %.5f  stale %d" % (
            seed, step, stage, lr, np.mean(run), val.mean(), gain, 1.96 * se, stale), flush=True)
        run = []
        kt.save(base + ".npz", best_p, dict(name=name, seed=seed, best_step=best_step, protocol="r14", select=best.mean(1).tolist()))
        if stale >= a.patience:
            stage, stale, lr = stage + 1, 0, lr * a.factor
            p, ema = best_p, best_p
    steps.close()
    evals.close()
    out = dict(seed=seed, converged=stage >= a.stages, steps=step, best_step=best_step, stages=stage, select=best.mean(1).tolist(), mean=float(best.mean()),
               parameters=int(sum(np.asarray(x).size for x in jax.tree_util.tree_leaves(best_p))), noise_banks=bank + 1, seconds=round(time.time() - t0, 1),
               sha256=hashlib.sha256(open(base + ".npz", "rb").read()).hexdigest())
    json.dump(out, open(base + "_done.json", "w"), indent=1)
    return out


def null_check(mc, kt, p, n):
    import jax
    import numpy as np
    keep = mc.bank
    mc.bank = kt.replicate(kt.noise_bank(bank_seed("null")))
    out = []
    for q, (kind, mode) in enumerate(((0, "c"), (0, "s"), (1, "s"))):
        lz = mc.run(p, key_of("null", q), kind, mode, 8, -1.0, (-44.0, -30.0), n, present=0.0)[0]
        z = np.exp(lz)
        out.append(dict(kind=kind, order=mode, reads=int(z.size), mean=float(z.mean()), se=float(z.std(ddof=1) / math.sqrt(z.size)), worst_frame=float(z.mean(0).max())))
    mc.bank = keep
    return out


def main():
    ap = argparse.ArgumentParser(description="Train the decoder, select a checkpoint and evaluate held-out data.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "model", "r14"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--factor", type=float, default=0.3)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--bank-steps", type=int, default=100)
    ap.add_argument("--n-select", type=int, default=1024)
    ap.add_argument("--n-test", type=int, default=4096)
    ap.add_argument("--n-null", type=int, default=16384)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--only", action="store_true", help="train the seeds, leave selection and test to a later call")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    import platform
    import jax
    import numpy as np
    import kite_train as kt
    mc = kt.Machine(a.batch)
    select = Set(kt, mc, "select", a.n_select)
    seeds = [int(s) for s in a.seeds.split(",")]
    runs = []
    for s in seeds:
        done = os.path.join(a.out, "decoder_s%d_done.json" % s)
        if a.report and not os.path.exists(done):
            continue
        runs.append(train(a, s, mc, select))
    if a.only:
        return
    ok = [r for r in runs if r["converged"]]
    if not ok:
        raise SystemExit("no converged run")
    pick = max(ok, key=lambda r: r["mean"])
    choice = dict(rule="largest mean selection score among converged runs", seed=pick["seed"], mean=pick["mean"], candidates={r["seed"]: r["mean"] for r in runs})
    path = os.path.join(a.out, "choice.json")
    if os.path.exists(path):
        assert json.load(open(path))["seed"] == pick["seed"], "the choice was made before and differs"
    json.dump(choice, open(path, "w"), indent=1)
    shutil.copy(os.path.join(a.out, "decoder_s%d.npz" % pick["seed"]), os.path.join(a.out, "decoder.npz"))

    test = Set(kt, mc, "test", a.n_test)
    res, ref = {}, None
    for r in [pick] + [q for q in runs if q is not pick]:
        p = kt.load(os.path.join(a.out, "decoder_s%d.npz" % r["seed"]))[0]
        v, cur = test(p)
        ref = v if ref is None else ref
        g, se = paired(v, ref)
        res[r["seed"]] = dict(test=v.mean(1).tolist(), mean=float(v.mean()), minus_choice=g, se=se, curves=[[round(float(x), 3) for x in c] for c in cur])
    old = os.path.join(HERE, "..", "model", "decoder_r13.npz")
    if os.path.exists(old):
        v, _ = test(kt.load(old)[0])
        g, se = paired(v, ref)
        res["r13"] = dict(test=v.mean(1).tolist(), mean=float(v.mean()), minus_choice=g, se=se)
    sha = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() for f in ("kite_train.py", "r14_train.py")}
    rep = dict(arguments=vars(a), seed_families=FAMILY, versions=dict(python=sys.version.split()[0], numpy=np.__version__, jax=jax.__version__, system=platform.platform()),
               code=sha, conditions=[list(c) for c in kt.VAL], bands=[list(b) for b in kt.BANDS], runs=runs, choice=choice, test=res,
               null=null_check(mc, kt, kt.load(os.path.join(a.out, "decoder.npz"))[0], a.n_null))
    json.dump(rep, open(os.path.join(a.out, "training_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("choice", "null")}, indent=1))
    for k, r in res.items():
        print("test  %-4s %.5f  minus chosen %+.5f +- %.5f" % (k, r["mean"], r["minus_choice"], 1.96 * r["se"]))


if __name__ == "__main__":
    main()
