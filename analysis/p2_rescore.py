import argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import p2_common as pc

LIMIT = {'S30': 1, 'S60': 1, 'T30': 1, 'X8': 2, 'X30': 2, 'M30': 2, 'D60': 6}


def one(path):
    truth, rep, meta = pc.load(path)
    main = meta['block'].rstrip('c') if meta['block'].endswith('c') else meta['block']
    K = LIMIT[main]
    fam = meta['family'].split('@')[0]
    kc = 4 if fam == 'cross8' else (truth.shape[0] // 2 if fam == 'mixed' else (int(fam[6:]) if fam.startswith('crossk') else None))
    rows, series = [], []
    rules = ['kite'] if meta['level'] == 'kite' else ['own', 'cal']
    for rule in rules:
        r0 = pc.view(meta, rep, rule, path.parents[1] / 'thresholds.json')
        for capped, r in ((0, r0), (1, pc.cap(r0, K))):
            s = pc.score(truth, r, kc if truth.shape[1] == 2 else None)
            row = dict(block=meta['block'], main=main, family=meta['family'], snr=meta['snr'], i=meta['i'], arm=meta['arm'], rule=rule, capped=capped,
                       frames=s['frames'], targets=s['targets'], delay=s['delay'], found=s['found'], cover=s['cover'], gospa=s['gospa'], extra=s['extra'],
                       labels=s['labels'], through=s.get('through', -1), swapped=s.get('swapped', -1), reports=len(r),
                       delays=' '.join(map(str, s['delays'])), founds=' '.join(map(str, s['founds'])))
            rows.append(row)
            if main == 'D60' and capped == 1:
                series.append((meta['arm'], rule, meta['i'], s['gospa_t'], s['count_t'], s['alive_t']))
    return rows, series


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Rescore completed comparison blocks from a full run.')
    ap.add_argument('--run', type=Path, required=True, help='Directory containing out/ and plotdata/')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    folder = args.run.resolve() / 'out'
    files = []
    for main in LIMIT:
        for blk in (main, main + 'c'):
            batch = sorted(p for p in (folder / blk).glob('*.npz') if not p.name.endswith('.tmp.npz'))
            if not batch:
                ap.error(f'No completed records in {folder / blk}')
            files.extend(batch)
    print(len(files), 'files', flush=True)
    rows, series = [], []
    with Pool(args.workers) as pool:
        for k, (r, s) in enumerate(pool.imap(one, files, chunksize=64)):
            rows += r; series += s
            if k % 5000 == 0:
                print(k, flush=True)
    import pandas as pd
    out = args.run.resolve() / 'analysis'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'rescored_scenes.csv.gz', index=False)
    np.savez_compressed(out / 'dense_series.npz', arm=np.array([s[0] for s in series]), rule=np.array([s[1] for s in series]), i=np.array([s[2] for s in series]),
                        gospa=np.array([s[3] for s in series]), count=np.array([s[4] for s in series]), alive=np.array([s[5] for s in series]))
    print('rows', len(rows), 'series', len(series), flush=True)
