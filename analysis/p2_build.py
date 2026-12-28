import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.special import i0e

import p2_common as pc

ap = argparse.ArgumentParser(description='Rebuild the paper data and tables, including the ideal-path simulation.')
ap.add_argument('--run', type=Path, help='Completed run with out/, plotdata/ and analysis/')
ap.add_argument('--output', type=Path, default=pc.ROOT / 'build')
args = ap.parse_args()
if args.run:
    run = args.run.resolve()
    scenes = run / 'out/tables/scenes.csv'
    scores = run / 'analysis'
    diagnostic = run / 'plotdata'
    example = run / 'out/D60'
else:
    scenes = pc.DATA / 'scenes.csv.gz'
    scores = pc.DATA
    diagnostic = pc.DATA / 'diagnostics'
    example = pc.DATA / 'examples'
P2 = args.output.resolve().as_posix()
DATA = P2 + '/matlab/data'
for folder in ('matlab/data', 'paper/tables', 'analysis/out'):
    (args.output / folder).mkdir(parents=True, exist_ok=True)
NUM, LOG = {}, []
METH = ['kite', 'bp', 'member', 'epf', 'dpa4', 'plotdp']
NAME = {'kite': '所提方法', 'bp': 'BP-TBD', 'member': 'MeMBer-TBD', 'epf': 'EPF-TBD', 'dpa4': 'DP-TBD', 'plotdp': 'Plot-DP'}


def put(name, **d):
    m = {k: (np.asarray(v, float) if not isinstance(v, str) else v) for k, v in d.items()}
    savemat('%s/%s.mat' % (DATA, name), m)
    j = {k: (v if isinstance(v, str) else np.asarray(v, float).round(6).tolist()) for k, v in d.items()}
    text = json.dumps(j, ensure_ascii=False).replace('NaN', 'null')
    (Path(DATA) / (name + '.json')).write_text(text, encoding='utf-8')
    print('data', name, {k: (np.shape(v) if not isinstance(v, str) else 'str') for k, v in d.items()})


def num(key, val, fmt='%.2f'):
    NUM[key] = (fmt % val) if not isinstance(val, str) else val


sc = pd.read_csv(scenes, low_memory=False)
rs = pd.read_csv(scores / 'rescored_scenes.csv.gz', dtype={'delays': str, 'founds': str}, low_memory=False)


def arm(block, a, snr=None, rule='kite'):
    d = sc[(sc.block == block) & (sc.arm == a) & (sc.rule == rule)]
    if snr is not None:
        d = d[d.snr == snr]
    return d.set_index(['family', 'i']).sort_index()


def strata(ix):
    return np.array([f for f, _ in ix])


def pairdiff(a, b, col='delay'):
    j = a.index.intersection(b.index)
    return (len(j),) + pc.boot((a.loc[j, col] - b.loc[j, col]).values, strata(j))


c = rs[rs.capped == 1].copy()
c['cond'] = np.where(c.main.isin(['S30', 'S60']), 'single', c.family)
c['method'] = c.arm.str.replace('-w', '', regex=False)
c['config'] = c.arm + '/' + c.rule
dl = lambda s: [int(x) for x in str(s).split()]
rows, sel = [], {}
for (main, cond, snr), d in c.groupby(['main', 'cond', 'snr']):
    d = d[d.i.isin(set(d[d.arm != 'kite'].i.unique()))]
    for m in METH:
        g = d[d.method == m]
        bc = g.groupby('config').gospa.mean().idxmin()
        gb = g[g.config == bc]
        sel[(main, cond, snr, m)] = gb
        d30 = np.concatenate([dl(s) for s in gb.delays])
        th = gb.through[gb.through >= 0]
        rows.append(dict(main=main, cond=cond, snr=snr, method=m, config=bc, scenes=len(gb), found=gb.found.mean(), found30=(d30 < 30).mean(), delay=gb.delay.mean(),
                         gospa=gb.gospa.mean(), extra=gb.extra.mean(), through=th.mean() if len(th) else np.nan))
B = pd.DataFrame(rows)
B.to_csv(P2 + '/analysis/out/summary_methods.csv', index=False)
val = lambda main, cond, snr, m, col: float(B[(B.main == main) & (B.cond == cond) & (B.snr == snr) & (B.method == m)][col].iloc[0])
lowest = all(B[(B.main == a) & (B.cond == b) & (B.snr == s)].sort_values('gospa').method.iloc[0] == 'kite' for (a, b, s) in B[['main', 'cond', 'snr']].drop_duplicates().itertuples(index=False))
LOG.append('14 个条件中所提方法 GOSPA 最小的条件数：%d' % sum(B[(B.main == a) & (B.cond == b) & (B.snr == s)].sort_values('gospa').method.iloc[0] == 'kite'
                                                 for (a, b, s) in B[['main', 'cond', 'snr']].drop_duplicates().itertuples(index=False)))
if not args.run and not lowest:
    raise ValueError("Archived Table II differs from the supplied manuscript")


SNR7 = [-30, -34, -36, -38, -40, -42, -44]
f30 = {m: [val('S30' if s > -44 else 'S60', 'single', s, m, 'found30') for s in SNR7] for m in METH}
put('fig05_pinit', snr=SNR7, **f30)
SNR6 = SNR7[:6]
dly = {m: [val('S30', 'single', s, m, 'delay') for s in SNR6] for m in METH}


KQ, L, NC = 256 * 64, 8, 201 * 201 * 1517
ug = np.linspace(0.5, 1.5, 401); wg = np.ones_like(ug); wg[0] = wg[-1] = 0.5; wg /= wg.sum()


def llr_table(gam, smax):
    s = np.linspace(0, smax, 6001)
    e = KQ * gam * ug ** 2
    x = 2 * np.sqrt(e)[None, :] * s[:, None]
    a = -e[None, :] + np.log(i0e(x)) + x
    m = a.max(1, keepdims=True)
    return s, m[:, 0] + np.log((np.exp(a - m) * wg[None, :]).sum(1))


def draw(gam, n, rng):
    u = 0.5 + rng.random(n)
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    return np.abs(np.sqrt(KQ * gam) * u * np.exp(2j * np.pi * rng.random(n)) + w)


rng = np.random.default_rng(20261228)
TH = {}
for snr in SNR7:
    gam = 10 ** (snr / 10)
    sg, tab = llr_table(gam, 1.5 * np.sqrt(KQ * gam) + 8)
    f = lambda s: np.interp(s, sg, tab)
    ll = np.concatenate([f(draw(gam, 500000, rng)) for _ in range(8)])
    o = dict(D1=L * ll.mean(), D1se=L * ll.std() / np.sqrt(len(ll)))
    for H in (30, 60):
        Bth = np.log(H / 0.05) + np.log(NC) - np.log(0.3)
        first = np.concatenate([np.where((h := (f(draw(gam, 2000 * H * L, rng)).reshape(2000, H, L).sum(2).cumsum(1) >= Bth)).any(1), h.argmax(1), H) for _ in range(10)])
        o['ideal%d' % H], o['B%d' % H] = first.mean(), Bth
    TH[snr] = o
put('fig06_delay', snr=SNR6, ideal=[TH[s]['ideal30'] for s in SNR6], **dly)
for s in SNR7:
    num('t.D1.%d' % -s, TH[s]['D1'], '%.2f')
    num('t.post.%d' % -s, 10 * np.log10(KQ * 10 ** (s / 10)), '%.1f')
num('t.B30', TH[-40]['B30'], '%.1f'); num('t.B60', TH[-40]['B60'], '%.1f')
num('t.slope.44', 1 / TH[-44]['D1'], '%.2f'); num('t.slope.42', 1 / TH[-42]['D1'], '%.2f')
for s in SNR6:
    num('s.delay.kite.%d' % -s, dly['kite'][SNR6.index(s)]); num('s.ideal.%d' % -s, TH[s]['ideal30'])
num('s.ideal.44', TH[-44]['ideal60'])
num('s.ratio.40', dly['kite'][4] / TH[-40]['ideal30']); num('s.ratio.42', dly['kite'][5] / TH[-42]['ideal30'])
for m in METH:
    for s in (-38, -40, -42):
        num('s.found.%s.%d' % (m, -s), val('S30', 'single', s, m, 'found30'), '%.2f')
        num('s.delay.%s.%d' % (m, -s), val('S30', 'single', s, m, 'delay'), '%.1f')
    num('s.found30.%s.44' % m, val('S60', 'single', -44, m, 'found30'), '%.2f')
    num('s.found60.%s.44' % m, val('S60', 'single', -44, m, 'found'), '%.3f')
    num('s.delay.%s.44' % m, val('S60', 'single', -44, m, 'delay'), '%.1f')
num('s.maxdelaydiff.hi', max(dly['kite'][k] - min(dly[m][k] for m in METH[1:]) for k in range(3)), '%.2f')
num('s.maxdelay.36', max(dly[m][k] for m in METH for k in range(3)), '%.1f')
for s_ in (-40, -42):
    num('s.foundbest.%d' % -s_, max(val('S30', 'single', s_, m, 'found30') for m in METH[1:]), '%.2f')
num('s.foundbest30.44', max(val('S60', 'single', -44, m, 'found30') for m in METH[1:]), '%.2f')


def required(p, snr=SNR7, level=0.9):
    p = np.asarray(p, float)
    for k in range(len(snr) - 1):
        if p[k] >= level > p[k + 1]:
            return snr[k] + (snr[k + 1] - snr[k]) * (p[k] - level) / (p[k] - p[k + 1])
    return np.nan


req = {m: required(f30[m]) for m in METH}
per = {}
for m in METH:
    for s in SNR7:
        g = sel[('S30' if s > -44 else 'S60', 'single', s, m)]
        per[(m, s)] = pd.Series([int(dl(x)[0] < 30) for x in g.delays], index=pd.MultiIndex.from_arrays([g.family.str.split('@').str[0], g.i]))
ids = per[('kite', -40)].index
rngb = np.random.default_rng(7)
fam = np.array([a for a, _ in ids])
draws = {m: [] for m in METH}
for _ in range(2000):
    pick = np.concatenate([rngb.choice(np.flatnonzero(fam == f), (fam == f).sum()) for f in np.unique(fam)])
    for m in METH:
        draws[m].append(required([per[(m, s)].reindex(ids).values[pick].mean() for s in SNR7]))
bestc = min(METH[1:], key=lambda m: req[m])
gap = np.array(draws[bestc]) - np.array(draws['kite'])
num('s.req.kite', req['kite'], '%.1f'); num('s.req.best', req[bestc], '%.1f'); num('s.req.bestname', NAME[bestc]); num('s.req.gain', req[bestc] - req['kite'], '%.1f')
num('s.req.gain.lo', np.nanpercentile(gap, 2.5), '%.1f'); num('s.req.gain.hi', np.nanpercentile(gap, 97.5), '%.1f')
LOG.append('所需回波信噪比（起始概率 0.9）：' + ', '.join('%s %.2f' % (m, req[m]) for m in METH) + '；增益区间 [%.2f, %.2f]' % (np.nanpercentile(gap, 2.5), np.nanpercentile(gap, 97.5)))


CONDS = [('S30', 'single', -30, '单目标，$-30$\\dB'), ('S30', 'single', -34, '单目标，$-34$\\dB'), ('S30', 'single', -36, '单目标，$-36$\\dB'), ('S30', 'single', -38, '单目标，$-38$\\dB'),
         ('S30', 'single', -40, '单目标，$-40$\\dB'), ('S30', 'single', -42, '单目标，$-42$\\dB'), ('S60', 'single', -44, '单目标，$-44$\\dB'),
         ('T30', 'turn5', -40, '快速转弯，$-40$\\dB'), ('X8', 'cross8', -30, '短时交会，$-30$\\dB'), ('X30', 'crossk16', -36, '等强交会，$-36$\\dB'), ('X30', 'crossk16', -40, '等强交会，$-40$\\dB'),
         ('M30', 'mixed', -40, '强弱交会，$-30/{-40}$\\dB'), ('M30', 'mixed', -42, '强弱交会，$-30/{-42}$\\dB'), ('D60', 'dense', 0, '六目标生灭')]
lines = ['\\begin{tabular}{@{}l*{6}{r}@{}}', '\\toprule', '场景 & 所提方法 & BP-TBD & MeMBer-TBD & EPF-TBD & DP-TBD & Plot-DP\\\\', '\\midrule']
ratio = []
for main, cond, snr, label in CONDS:
    v = [val(main, cond, snr, m, 'gospa') for m in METH]
    ratio.append(min(v[1:]) / v[0])
    lines.append(label + ' & ' + ' & '.join(('\\textbf{%.2f}' if x == min(v) else '%.2f') % x for x in v) + '\\\\')
    if label.startswith('单目标，$-44') or label.startswith('快速'):
        lines.append('\\addlinespace[2pt]')
lines += ['\\bottomrule', '\\end{tabular}']
open(P2 + '/paper/tables/tab_gospa.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
num('g.ratio.min', min(ratio), '%.1f'); num('g.ratio.max', max(ratio), '%.1f')
for main, cond, snr, tag in [('S30', 'single', -40, 's40'), ('S30', 'single', -42, 's42'), ('S60', 'single', -44, 's44'), ('X8', 'cross8', -30, 'x8'), ('X30', 'crossk16', -40, 'x40'), ('X30', 'crossk16', -36, 'x36'),
                             ('M30', 'mixed', -40, 'm40'), ('M30', 'mixed', -42, 'm42'), ('D60', 'dense', 0, 'd6'), ('T30', 'turn5', -40, 't40'), ('S30', 'single', -30, 's30')]:
    v = {m: val(main, cond, snr, m, 'gospa') for m in METH}
    num('g.kite.' + tag, v['kite']); num('g.best.' + tag, min(v[m] for m in METH[1:]))
    num('g.bestname.' + tag, NAME[min(METH[1:], key=lambda m: v[m])])
    num('f.kite.' + tag, val(main, cond, snr, 'kite', 'found'), '%.2f'); num('f.best.' + tag, max(val(main, cond, snr, m, 'found') for m in METH[1:]), '%.2f')
    num('dl.kite.' + tag, val(main, cond, snr, 'kite', 'delay'), '%.1f'); num('dl.best.' + tag, min(val(main, cond, snr, m, 'delay') for m in METH[1:]), '%.1f')
    if cond in ('cross8', 'crossk16', 'mixed'):
        num('th.kite.' + tag, val(main, cond, snr, 'kite', 'through'), '%.2f'); num('th.best.' + tag, max(val(main, cond, snr, m, 'through') for m in METH[1:]), '%.2f')


weakfound = lambda g: float(np.mean([int(str(x).split()[1]) for x in g.founds]))
for snr_, tag in [(-40, 'm40'), (-42, 'm42')]:
    num('fw.kite.' + tag, weakfound(sel[('M30', 'mixed', snr_, 'kite')]), '%.2f')
    num('fw.best.' + tag, max(weakfound(sel[('M30', 'mixed', snr_, m)]) for m in METH[1:]), '%.2f')


cpu = {}
for m, a in [('kite', 'kite'), ('bp', 'bp'), ('member', 'member'), ('epf', 'epf'), ('dpa4', 'dpa4'), ('plotdp', 'plotdp')]:
    d = sc[(sc.block == ('S30' if m == 'kite' else 'S30c')) & (sc.arm == a) & (sc.rule == ('kite' if m == 'kite' else 'own'))]
    cpu[m] = d.tracker_cpu.mean() / 30
    num('cpu.' + m, cpu[m], '%.1f')


base = arm('S60', 'kite', -44)
allk = base.copy()
num('h.all.n', len(allk), '%d'); num('h.all.found', int(allk.found.sum()), '%d'); num('h.all.delay', allk.delay.mean(), '%.1f'); num('h.all.gospa', allk.gospa50.mean(), '%.1f')
H = {a: arm('HIST', a, -44) for a in ['noreread', 'h24', 'h16', 'h8']}
j = H['noreread'].index
H['full'] = base.loc[j]
fr = np.arange(60)
cdf = {a: [(H[a].delay.values <= k).mean() for k in fr] for a in H}
put('fig07_history', frame=fr, **cdf)
abl = []
for a in ['full', 'noreread', 'h24', 'h16', 'h8']:
    x = H[a]
    num('h.%s.found' % a, int(x.found.sum()), '%d'); num('h.%s.delay' % a, x.delay.mean(), '%.1f'); num('h.%s.pf' % a, x.found.mean(), '%.3f')
    if a != 'full':
        n, m, lo, hi = pairdiff(x, base)
        num('h.%s.diff' % a, m, '%.1f'); num('h.%s.lo' % a, lo, '%.1f'); num('h.%s.hi' % a, hi, '%.1f')
num('h.n', len(j), '%d')
num('h.sec', (H['noreread'].delay.mean() - H['full'].delay.mean()) * 0.5, '%.1f')
LRN = {a: arm('LEARN', a, -44) for a in ['hand', 'hand-dec', 'hand-enc']}
for a, x in LRN.items():
    n, m, lo, hi = pairdiff(x, base)
    k = a.replace('-', '')
    num('l.%s.found' % k, x.found.mean(), '%.3f'); num('l.%s.delay' % k, x.delay.mean(), '%.1f'); num('l.%s.diff' % k, m, '%.1f'); num('l.%s.lo' % k, lo, '%.1f'); num('l.%s.hi' % k, hi, '%.1f')
sd = [pairdiff(arm('SEEDS', a, -44), base)[1] for a in ['seed0', 'seed1', 'seed3', 'seed4']]
num('l.seeds.max', max(abs(v) for v in sd), '%.2f')
BUD = {a: arm('BUDGET', a, -44) for a in ['b4', 'b16', 'noreread-b4', 'noreread-b16', 'x4']}
for a, x in BUD.items():
    n, m, lo, hi = pairdiff(x, base)
    k = a.replace('-', '')
    num('b.%s.found' % k, x.found.mean(), '%.3f'); num('b.%s.delay' % k, x.delay.mean(), '%.1f'); num('b.%s.diff' % k, m, '%.1f'); num('b.%s.lo' % k, lo, '%.1f'); num('b.%s.hi' % k, hi, '%.1f')
num('b.gain.1', H['noreread'].delay.mean() - H['full'].delay.mean(), '%.1f')
num('b.gain.4', BUD['noreread-b4'].delay.mean() - BUD['b4'].delay.mean(), '%.1f'); num('b.gain.16', BUD['noreread-b16'].delay.mean() - BUD['b16'].delay.mean(), '%.1f')


m30 = arm('M30', 'kite', -42); ns = arm('EXCL', 'noshare', -42)
for col, k in [('weak_delay', 'weak'), ('found', 'found'), ('gospa50', 'gospa')]:
    n, m, lo, hi = pairdiff(ns, m30, col)
    num('x.m42.%s.full' % k, m30[col].mean(), '%.2f' if col == 'found' else '%.1f'); num('x.m42.%s.no' % k, ns.loc[m30.index.intersection(ns.index), col].mean(), '%.2f' if col == 'found' else '%.1f')
    num('x.m42.%s.diff' % k, m, '%.1f'); num('x.m42.%s.lo' % k, lo, '%.1f'); num('x.m42.%s.hi' % k, hi, '%.1f')
jm = m30.index.intersection(ns.index)
num('x.m42.weakfound.full', float((m30.loc[jm, 'weak_delay'] < 30).mean()), '%.2f'); num('x.m42.weakfound.no', float((ns.loc[jm, 'weak_delay'] < 30).mean()), '%.2f')
x30 = arm('X30', 'kite', -40); nx = arm('EXCLx', 'noshare', -40)
for col, k in [('delay', 'delay'), ('through', 'through'), ('gospa50', 'gospa')]:
    n, m, lo, hi = pairdiff(nx, x30, col)
    num('x.x40.%s.full' % k, x30[col].mean(), '%.2f' if col == 'through' else '%.1f'); num('x.x40.%s.no' % k, nx[col].mean(), '%.2f' if col == 'through' else '%.1f')
    num('x.x40.%s.diff' % k, m, '%.2f' if col == 'through' else '%.1f'); num('x.x40.%s.lo' % k, lo, '%.2f' if col == 'through' else '%.1f'); num('x.x40.%s.hi' % k, hi, '%.2f' if col == 'through' else '%.1f')


fa = []
for blk, Hd in [('N30', 30), ('N60', 60), ('NLONG', 60)]:
    d = sc[(sc.block == blk) & (sc.arm == 'kite')]
    nfr = int(d.frames.iloc[0]); units = len(d) * nfr / Hd
    fa.append((nfr, len(d), int((d.labels > 0).sum()), int(d.labels.sum()), d.labels.sum() / units))
    num('n.%s.scenes' % blk, len(d), '%d'); num('n.%s.with' % blk, int((d.labels > 0).sum()), '%d'); num('n.%s.labels' % blk, int(d.labels.sum()), '%d'); num('n.%s.rate' % blk, d.labels.sum() / units, '%.4f')
rnd = sc[sc.block == 'RAND']
num('n.rand.scenes', len(rnd), '%d'); num('n.rand.labels', int(rnd.labels.sum()), '%d')
lines = ['\\begin{tabular}{@{}rrrrr@{}}', '\\toprule', '记录长度 & 记录数 & 出现虚假航迹 & 虚假航迹 & 每 $H$ 帧的平均\\\\', '（帧） & & 的记录数 & 总数 & 虚假航迹数\\\\', '\\midrule']
for nfr, n, w, lab, rate in fa:
    lines.append('%d & %d & %d & %d & %.4f\\\\' % (nfr, n, w, lab, rate))
lines += ['\\bottomrule', '\\end{tabular}']
open(P2 + '/paper/tables/tab_fa.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


pr = {}
for blk, snr, bb in [('PRICE', -44, 'S60'), ('PRICEw', -42, 'S30')]:
    b0 = arm(bb, 'kite', snr)
    pts = []
    for sh, a in [(-3.0, 'price-3'), (0.0, None), (3.0, 'price+3'), (6.0, 'price+6')]:
        x = b0.loc[b0.index.intersection(arm(blk, 'price+3', snr).index)] if a is None else arm(blk, a, snr)
        m, lo, hi = pc.boot(x.delay.values, strata(x.index))
        pts.append((sh, m, lo, hi))
        if a is not None:
            n, dm, dlo, dhi = pairdiff(x, b0)
            num('p.%d.%s' % (-snr, a.replace('price', '').replace('+', 'p').replace('-', 'm')), dm, '%.1f')
    pr[snr] = np.array(pts)
    sl = np.polyfit(pr[snr][:, 0], pr[snr][:, 1], 1)[0]
    num('p.slope.%d' % -snr, sl, '%.2f')
xs = np.array([-3.0, 6.0])
put('fig09_threshold', shift=pr[-44][:, 0], d44=pr[-44][:, 1], lo44=pr[-44][:, 2], hi44=pr[-44][:, 3], d42=pr[-42][:, 1], lo42=pr[-42][:, 2], hi42=pr[-42][:, 3],
    xt=xs, t44=pr[-44][1, 1] + xs / TH[-44]['D1'], t42=pr[-42][1, 1] + xs / TH[-42]['D1'])


acc = pd.read_csv(diagnostic / 'fig03_account.csv')
ex, ce = acc[acc.curve == 'exact'].sort_values('frame'), acc[acc.curve == 'certificate'].sort_values('frame')
n = ex.frame.values
put('fig08_accum', frame=n, ideal=ex['mean'].values, ours=ce['mean'].values, ours_lo=ce.q25.values, ours_hi=ce.q75.values, theory=(n + 1) * TH[-44]['D1'] - TH[-44]['B60'])
num('a.first.ideal', float(ex['first'].iloc[0]), '%.1f'); num('a.first.ours', float(ce['first'].iloc[0]), '%.1f')
k0, k1 = 10, 59
rate = lambda d: (d['mean'].values[k1] - d['mean'].values[k0]) / (k1 - k0)
num('a.rate.ideal', rate(ex), '%.2f'); num('a.rate.ours', rate(ce), '%.2f'); num('a.rate.ratio', 100 * rate(ce) / rate(ex), '%.0f')
idea = pd.read_csv(diagnostic / 'fig01_idea.csv')
a_, w_ = idea[idea.curve == 'all'], idea[idea.curve == 'window']
mk = {r.what: int(r.frame) for r in idea[idea.curve == 'mark'].itertuples()}
put('fig04_backtrack', frame_all=a_.frame.values, llr_all=a_.value.values, frame_win=w_.frame.values, llr_win=w_.value.values, t_search=mk['search'], t_window=mk['window'], t_all=mk['evidence'], t_win=mk['noreread'])
for k, v in mk.items():
    num('i.' + k, v, '%d')
num('i.gain', mk['noreread'] - mk['evidence'], '%d')


z = np.load(scores / 'dense_series.npz', allow_pickle=False)
cfgD = {m: B[(B.main == 'D60') & (B.method == m)].config.iloc[0].split('/') for m in METH}
g, cnt = {}, {}
for m in METH:
    k = (z['arm'] == cfgD[m][0]) & (z['rule'] == cfgD[m][1]) & (z['i'] <= 100)
    g[m], cnt[m] = z['gospa'][k].mean(0), z['count'][k].mean(0)
alive = z['alive'][(z['arm'] == 'kite') & (z['i'] <= 100)].mean(0)
put('fig11_gospa_t', frame=np.arange(60), **g)
put('fig12_card_t', frame=np.arange(60), truth=alive, **cnt)
num('d.found.kite', val('D60', 'dense', 0, 'kite', 'found'), '%.2f'); num('d.found.best', max(val('D60', 'dense', 0, m, 'found') for m in METH[1:]), '%.2f')
num('d.delay.kite', val('D60', 'dense', 0, 'kite', 'delay'), '%.1f'); num('d.delay.best', min(val('D60', 'dense', 0, m, 'delay') for m in METH[1:]), '%.1f')
num('d.scenes', int(B[(B.main == 'D60') & (B.method == 'kite')].scenes.iloc[0]), '%d')
dk = rs[(rs.block == 'D60') & (rs.capped == 1) & (rs.i <= 100)]
pick = int(dk.iloc[(dk.gospa - dk.gospa.median()).abs().argsort().iloc[0]].i)
tr, rep, meta = pc.load(example / ('dense_0_%05d_kite.npz' % pick))
T = np.full((60, 6, 2), np.nan); T[:] = tr[:, :, :2]
labs = sorted(set(rep[:, 1].astype(int)))
E = np.full((60, len(labs), 2), np.nan)
for r in rep:
    E[int(r[0]), labs.index(int(r[1]))] = r[2:4]
put('fig10_tracks', tx=T[:, :, 0], ty=T[:, :, 1], ex=E[:, :, 0], ey=E[:, :, 1])
num('d.example', pick, '%d'); num('d.example.gospa', float(dk[dk.i == pick].gospa.iloc[0]), '%.1f')


rob = [('标称模型', sc[(sc.block == 'S30') & (sc.snr == -40) & (sc.arm == 'kite')]),
       ('瑞利起伏', sc[(sc.block == 'RAY') & (sc.snr == -40)]),
       ('站址改变', sc[(sc.block == 'GEO') & (sc.snr == -40)]),
       ('25\\,\\%的回波缺失', sc[(sc.block == 'FADE') & (sc.snr == -40)]),
       ('转弯角速度5$^\\circ$/s', sc[(sc.block == 'T30') & (sc.snr == -40) & (sc.arm == 'kite')]),
       ('加速0.3\\,m/s$^2$', sc[(sc.block == 'MAN') & (sc.family == 'accel') & (sc.arm == 'kite')]),
       ('减速转弯', sc[(sc.block == 'MAN') & (sc.family == 'brake-turn') & (sc.arm == 'kite')]),
       ('S形转弯', sc[(sc.block == 'MAN') & (sc.family == 's-turn') & (sc.arm == 'kite')]),
       ('直行后转弯', sc[(sc.block == 'MAN') & (sc.family == 'late-turn') & (sc.arm == 'kite')])]
lines = ['\\begin{tabular}{@{}lrrrr@{}}', '\\toprule', '条件 & 试验次数 & 起始概率 & 起始延迟 & GOSPA\\\\', ' & & & （帧） & （m）\\\\', '\\midrule']
for k, (label, d) in enumerate(rob):
    lines.append('%s & %d & %.2f & %.2f & %.2f\\\\' % (label, len(d), d.found.mean(), d.delay.mean(), d.gospa50.mean()))
    if k in (0, 3):
        lines.append('\\addlinespace[2pt]')
    num('r.%d.delay' % k, d.delay.mean(), '%.1f'); num('r.%d.found' % k, d.found.mean(), '%.2f'); num('r.%d.gospa' % k, d.gospa50.mean(), '%.1f')
lines += ['\\bottomrule', '\\end{tabular}']
open(P2 + '/paper/tables/tab_robust.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
num('r.minfound', min(d.found.mean() for _, d in rob), '%.2f'); num('r.maxdelay', max(d.delay.mean() for _, d in rob[1:]), '%.1f')
num('r.maxdelay.mismatch', max(d.delay.mean() for _, d in rob[1:3]), '%.1f'); num('r.maxdelay.motion', max(d.delay.mean() for _, d in rob[4:]), '%.1f')


tr_ = pd.read_csv(diagnostic / 'fig14_training.csv')
se = tr_[tr_.curve == 'selection']
steps = sorted(se.step.unique())
S = np.array([[float(-se[(se.seed == s) & (se.step == st)].loss.iloc[0]) if len(se[(se.seed == s) & (se.step == st)]) else np.nan for st in steps] for s in sorted(se.seed.unique())])
num('tr.final.min', float(np.nanmin(S[:, -1])), '%.3f'); num('tr.final.max', float(np.nanmax(S[:, -1])), '%.3f')
num('tr.final', float(np.nanmax(S[2])), '%.3f'); num('tr.spread', float(np.nanmax(S[:, -1]) - np.nanmin(S[:, -1])) if np.isfinite(S[:, -1]).all() else float(np.nanmax(np.nanmax(S, 1)) - np.nanmin(np.nanmax(S, 1))), '%.3f')


put('fig01_geometry', tx=np.array([[-1.8, 0.0], [1.8, 0.6]]), rx=np.array([[-0.9, -1.4], [0.9, -1.4], [-0.9, 1.4], [0.9, 1.4]]), roi=np.array([[-1.0, 1.0], [-1.0, 1.0]]))


def row(label, x, base_, col='delay', pf='found'):
    n, m, lo, hi = pairdiff(x, base_, col)
    return '%s & %.3f & %.1f & $+%.1f$ $[%.1f,\\,%.1f]$\\\\' % (label, x[pf].mean(), x[col].mean(), m, lo, hi)
lines = ['\\begin{tabular}{@{}lrrr@{}}', '\\toprule', '配置 & 起始概率 & 起始延迟 & 延迟增量及其95\\,\\%\\\\', ' & & （帧） & 置信区间（帧）\\\\', '\\midrule',
         '完整方法 & %.3f & %.1f & ---\\\\' % (H['full'].found.mean(), H['full'].delay.mean()), '\\addlinespace[2pt]',
         row('不回溯', H['noreread'], base), row('回溯至多24帧', H['h24'], base), row('回溯至多16帧', H['h16'], base), row('回溯至多8帧', H['h8'], base), '\\addlinespace[2pt]',
         row('混合参数取固定值', LRN['hand-dec'], base), '\\addlinespace[2pt]',
         row('候选数减为1/4', BUD['b4'], base), row('候选数减为1/4，不回溯', BUD['noreread-b4'], base), row('候选数减为1/16', BUD['b16'], base), row('候选数减为1/16，不回溯', BUD['noreread-b16'], base),
         '\\bottomrule', '\\end{tabular}']
open(P2 + '/paper/tables/tab_ablation.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


json.dump(NUM, open(P2 + '/analysis/out/numbers.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
with open(P2 + '/paper/numbers.tex', 'w', encoding='utf-8') as f:
    for k in sorted(NUM):
        f.write('\\defV{%s}{%s}\n' % (k, NUM[k]))
open(P2 + '/analysis/out/build_log.txt', 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
print(len(NUM), 'numbers'); print('\n'.join(LOG))
