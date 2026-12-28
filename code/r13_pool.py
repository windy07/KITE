import gc
import os
import sys
import time

CAP = 60


def groups():
    if os.name != "nt":
        return [os.cpu_count() or 1]
    from ctypes import WinDLL, c_uint16
    k = WinDLL("kernel32", use_last_error=True)
    k.GetActiveProcessorCount.argtypes = [c_uint16]
    k.GetActiveProcessorGroupCount.restype = c_uint16
    return [k.GetActiveProcessorCount(g) for g in range(k.GetActiveProcessorGroupCount())]


def shards(workers):
    n = groups()
    out = []
    left, room = workers, sum(n)
    for g, c in enumerate(n):
        w = round(left * c / room) if room else 0
        left, room = left - w, room - c
        while w > 0:
            out.append((g if len(n) > 1 else None, min(w, CAP)))
            w -= CAP
    return out


def _start(group, threads):
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    if group is None or os.name != "nt":
        return
    from ctypes import Structure, WinDLL, WinError, byref, c_size_t, c_uint16, c_void_p, get_last_error

    class Affinity(Structure):
        _fields_ = [("mask", c_size_t), ("group", c_uint16), ("reserved", c_uint16 * 3)]

    k = WinDLL("kernel32", use_last_error=True)
    k.GetCurrentThread.restype = c_void_p
    k.GetActiveProcessorCount.argtypes = [c_uint16]
    a = Affinity((1 << k.GetActiveProcessorCount(group)) - 1, group)
    if not k.SetThreadGroupAffinity(c_void_p(k.GetCurrentThread()), byref(a), None):
        raise WinError(get_last_error())


def _work(fn, job):
    try:
        return fn(job)
    finally:
        gc.collect()


def run(fn, jobs, workers, threads=1, recycle=20, first=True):
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    jobs = list(jobs)
    ctx = mp.get_context("spawn")
    if first and len(jobs) > 1 and workers > 1:
        yield from run(fn, jobs[:1], 1, threads, recycle, False)
        jobs = jobs[1:]
    step = max(1, recycle) * max(1, workers)
    for lo in range(0, len(jobs), step):
        wave = jobs[lo:lo + step]
        pools = [(ProcessPoolExecutor(n, mp_context=ctx, initializer=_start, initargs=(g, threads)), n) for g, n in shards(min(workers, len(wave)))]
        busy, active, nxt = [0] * len(pools), {}, 0
        try:
            while nxt < len(wave) or active:
                while nxt < len(wave):
                    q = min(range(len(pools)), key=lambda k: busy[k] / pools[k][1])
                    if busy[q] >= pools[q][1]:
                        break
                    active[pools[q][0].submit(_work, fn, wave[nxt])] = q
                    busy[q] += 1
                    nxt += 1
                ended, _ = wait(active, return_when=FIRST_COMPLETED)
                for f in ended:
                    busy[active.pop(f)] -= 1
                    yield f.result()
        finally:
            for p, _ in pools:
                p.shutdown(wait=True, cancel_futures=True)


def _probe(s):
    time.sleep(s)
    return s, os.getpid()


if __name__ == "__main__":

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t = time.time()
    r = list(run(_probe, [0.2] * (3 * n), n, recycle=2))
    print("groups", groups(), "pools", shards(n), "jobs", len(r), "processes", len({p for _, p in r}), "%.1f s" % (time.time() - t))
