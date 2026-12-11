# -*- coding: utf-8 -*-
"""Evaluate the Fourier band-stop score as a gate behind the re-implemented teammate rules.
Train gray: leave-one-group-out threshold (threshold picked on the other groups, applied to the held-out one).
Test gray: label-free shift checks only (no thresholds are tuned on test)."""
import os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
HG = ['G01', 'G02', 'G03', 'G04']


def load(split):
    a = pd.read_parquet(D + f'all_{split}.parquet'); f = pd.read_parquet(D + f'fourier_{split}.parquet')
    assert (a.key.values == f.key.values).all() and (a.obj.values == f.obj.values).all()
    for c in f.columns[2:]:
        a[c] = f[c].values
    return a


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def best_thr(s, y, cand, fn_extra=0):
    """threshold maximising F1 of (s >= thr) on candidates `cand`; hotspots outside cand count as FN."""
    sv = s[cand]; yv = y[cand]
    fn0 = int(y.sum() - yv.sum()) + fn_extra
    ths = np.unique(np.round(sv, 3)); best = (-1, None)
    for t in ths:
        p = sv >= t
        tp = int((p & yv).sum()); fp = int((p & ~yv).sum()); fn = int((~p & yv).sum()) + fn0
        v = f1(tp, fp, fn)
        if v > best[0]:
            best = (v, t)
    return best[1], best[0]


def logo(tr, cand, col, label=''):
    y = tr.hot.values; g = tr.group.values; s = tr[col].values
    TP = FP = FN = 0; rows = []
    for G in sorted(set(g)):
        ho = g == G
        t, _ = best_thr(s, y & ~ho, cand & ~ho)
        p = cand & ho & (s >= t)
        tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((ho & y & ~p).sum())
        TP += tp; FP += fp; FN += fn
        rows.append(dict(group=G, thr=t, TP=tp, FP=fp, FN=fn))
    T = pd.DataFrame(rows).set_index('group').T
    print(f'   [{label or col}] LOGO: TP {TP} FP {FP} FN {FN} F1 {f1(TP, FP, FN):.3f}')
    print(T.to_string())
    return f1(TP, FP, FN), TP, FP, FN


def main():
    tr = load('train'); te = load('test')
    y = tr.hot.values
    base = tr.base.values; flg = tr.Acr_any.values
    cand = base & ~flg
    print('train', len(tr), 'hot', int(y.sum()), '| test gray', len(te), 'hot(pred)', int(te.hot.sum()))
    for nm, m in (('base rule', base), ('base - 3 rules', cand)):
        tp = int((m & y).sum()); fp = int((m & ~y).sum()); fn = int((~m & y).sum())
        print(f'   {nm}: TP {tp} FP {fp} FN {fn} F1 {f1(tp, fp, fn):.3f}')
    print('   teammate: before gate F1 0.682 (FP 379) -> after 0.840 (FP 92), thr ~0.61 (0.60-0.66)')

    print('\n== literal fz as gate behind base - 3 rules')
    logo(tr, cand, 'fz')
    for t in (0.55, 0.61, 0.66):
        p = cand & (tr.fz.values >= t)
        tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((~p & y).sum())
        print(f'   fixed thr {t}: TP {tp} FP {fp} FN {fn} F1 {f1(tp, fp, fn):.3f} | per-group TP/FP/FN:',
              {G: (int((p & y & (tr.group == G)).sum()), int((p & ~y & (tr.group == G)).sum()), int((~p & y & (tr.group == G)).sum())) for G in sorted(tr.group.unique())
               if ((p | y) & (tr.group == G).values).any()})
    print('\n== gate behind the plain base rule (no 3 rules), and as a stand-alone detector')
    logo(tr, base, 'fz', 'fz | base')
    logo(tr, np.ones(len(tr), bool), 'fz', 'fz alone')

    print('\n== AUC / AP hot vs normal, per hot group (all modules | among base-3rules candidates)')
    cols = ['fz', 'f_snr', 'f_max', 'f_sig', 'f_rms', 'f_hf', 'dself', 'peak_z']
    rows = []
    for G in HG + ['ALL']:
        m = np.ones(len(tr), bool) if G == 'ALL' else (tr.group == G).values
        r = dict(group=G, n_hot=int((m & y).sum()))
        for c in cols:
            v = tr[c].values; ok = m & np.isfinite(v)
            r[c] = round(roc_auc_score(y[ok], v[ok]), 3)
            ok2 = ok & cand
            r[c + '|c'] = round(roc_auc_score(y[ok2], v[ok2]), 3) if 0 < y[ok2].sum() < ok2.sum() else np.nan
        rows.append(r)
    print(pd.DataFrame(rows).set_index('group').T.to_string())

    print('\n== share of NORMAL modules with fz >= 0.61 (teammate: train 6.7%, test 30%)')
    n = ~y
    print('   train all normal: %.1f%%' % (100 * (tr.fz[n] >= 0.61).mean()), '| per group:',
          (100 * (tr[n].fz >= 0.61).groupby(tr[n].group).mean()).round(1).to_dict())
    tn = ~te.hot.values
    print('   test predicted-normal: %.1f%%' % (100 * (te.fz[tn] >= 0.61).mean()),
          '| image-level mean share q[10,50,90]:', np.round(np.percentile((te[tn].fz >= 0.61).groupby(te[tn].key).mean() * 100, [10, 50, 90]), 1))
    print('   train image-level share q[10,50,90] per group:',
          {G: np.round(np.percentile((d.fz >= 0.61).groupby(d.key).mean() * 100, [10, 50, 90]), 1).tolist() for G, d in tr[n].groupby('group')})
    tb = te.base.values & ~te.Acr_any.values
    print(f'   among base-3rules candidates: train normal {100 * (tr.fz[cand & n] >= 0.61).mean():.1f}% (n {int((cand & n).sum())}) | '
          f'test predicted-normal {100 * (te.fz[tb & tn] >= 0.61).mean():.1f}% (n {int((tb & tn).sum())})')
    print('   quantiles of fz  train-normal vs test-pred-normal:')
    q = [5, 25, 50, 75, 90, 95, 99]
    print(pd.DataFrame({'train': np.percentile(tr.fz[n], q), 'test': np.percentile(te.fz[tn], q),
                        'train_snr': np.percentile(tr.f_snr[n], q), 'test_snr': np.percentile(te.f_snr[tn], q),
                        'train_sig': np.percentile(tr.f_sig[n], q), 'test_sig': np.percentile(te.f_sig[tn], q)}, index=q).round(3).T.to_string())
    print('\n== fz vs module size (short_px bins): normal share >= 0.61, train | test')
    bins = [0, 15, 25, 40, 60, 100, 160, 1e9]
    tr['sb'] = pd.cut(tr.short_px, bins); te['sb'] = pd.cut(te.short_px, bins)
    a = tr[n].groupby('sb', observed=False).fz.agg(n='size', share=lambda v: 100 * (v >= 0.61).mean(), med='median')
    b = te[tn].groupby('sb', observed=False).fz.agg(n='size', share=lambda v: 100 * (v >= 0.61).mean(), med='median')
    print(a.join(b, lsuffix='_tr', rsuffix='_te').round(2).to_string())
    hs = tr[y].groupby('sb', observed=False).fz.agg(n='size', recall061=lambda v: 100 * (v >= 0.61).mean(), med='median')
    print('   GT hot by size bin:'); print(hs.round(2).T.to_string())

    print('\n== test gray: our hot boxes by batch (FINAL file)')
    h = te[te.hot.values].copy()
    h['cand'] = h.base & ~h.Acr_any
    print(h.groupby('batch').agg(n=('fz', 'size'), fz_med=('fz', 'median'), ge061=('fz', lambda v: int((v >= 0.61).sum())),
                                 snr_med=('f_snr', 'median'), base=('base', 'sum'), cand=('cand', 'sum')).round(3).to_string())
    print('   test candidates (base - 3 rules):', int(tb.sum()), '| our hot among them:', int((tb & te.hot.values).sum()),
          '| with fz>=0.61:', int((tb & (te.fz.values >= 0.61)).sum()), '| of which our hot:', int((tb & (te.fz.values >= 0.61) & te.hot.values).sum()))


if __name__ == '__main__':
    main()
