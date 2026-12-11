# -*- coding: utf-8 -*-
"""Fourier band-stop score on the pseudo-colour test modules + the decoded-batch gate (label-free, no thresholds tuned).

Channels (each rectified to 100x60 like the gray lens): idx = v20 palette index (temperature rank), w = min(B,G,R)
(v20's whiteness), v = max(B,G,R), g = plain luminance.
Gate: the Public-decoded batches have known hit rates (write-up 6.2). A usable hotspot score has to order them, in
particular the three batches OUTSIDE the v20 top list: TM (42.8%) > V20b (17.0%) > X187 (8.4%).
Outputs <data>/fourier_color.parquet (one row per colour module of the reference box family)."""
import os, sys, json, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
cv2.setNumThreads(3)
HOME = os.path.expanduser('~')
sys.path.insert(0, f'{HOME}/aicup/plan_v2/src'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6v20_core as C
from g10_feats import order_quad, W, H
from g50_fourier import fourier_scores
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
D = f'{HOME}/aicup/plan_v2/hs_lab/gray/data/'
ROOT = f'{HOME}/aicup/shared_data'
OUT = D + 'fourier_color.parquet'
HIT = {'V992': 0.584, 'D120': 0.465, 'TMc': 0.428, 'V20b131': 0.170, 'X187': 0.084}


def build():
    u = pd.read_parquet(f'{HOME}/aicup/plan_v2/hs_lab/decode/universe_ref.parquet', columns=['key', 'obj', 'dom'])
    u = u[u.dom == 'col']
    sub = json.load(open(D + 'FINAL.json', encoding='utf-8'))
    pal = C.load_palette()
    rows, crops = [], {c: [] for c in 'iwvg'}
    t0 = time.time()
    for n, (key, d) in enumerate(u.groupby('key', sort=False)):
        bgr = cv2.imread(f'{ROOT}/{key}', cv2.IMREAD_COLOR)
        ch = dict(i=C.index_image(bgr, pal).astype(np.float32), w=bgr.min(2).astype(np.float32),
                  v=bgr.max(2).astype(np.float32), g=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        for obj in d.obj.values:
            q = order_quad(sub[key][int(obj)]['points'])
            M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
            for c, im in ch.items():
                crops[c].append(np.clip(np.round(cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_LINEAR)), 0, 255).astype(np.uint8))
            rows.append(dict(key=key, obj=int(obj), short_px=float(np.linalg.norm(q[3] - q[0])),
                             sat=float((crops['w'][-1][3:-3, 5:-5] >= 250).mean())))
        if n % 50 == 0: print(n, round(time.time() - t0, 1), flush=True)
    df = pd.DataFrame(rows)
    for c in 'iwvg':
        o = fourier_scores(np.stack(crops[c]))
        for k in ('fz', 'f_max', 'f_snr'):
            df[f'{k}_{c}'] = o[k]
    df.to_parquet(OUT, index=False)
    return df


def main():
    df = pd.read_parquet(OUT) if os.path.exists(OUT) and '--rebuild' not in sys.argv else build()
    u = pd.read_parquet(f'{HOME}/aicup/plan_v2/hs_lab/decode/universe_ref.parquet')
    u = u[u.dom == 'col'].merge(df, on=['key', 'obj'], how='left', validate='1:1')
    assert u.fz_i.notna().all()
    B = dict(V992=u.in_v20a, D120=u.in_v20a & ~u.in_tdem, TMc=u.in_final & ~u.in_v20a,
             V20b131=u.in_v20b & ~u.in_v20a, X187=u.in_n1100 & ~u.in_final)
    B = {k: v.values.astype(bool) for k, v in B.items()}
    print('colour modules', len(u), '| batch sizes', {k: int(v.sum()) for k, v in B.items()}, '| saturated(w>=250) share>1%:', round(float((u.sat > 0.01).mean()), 3))
    u['fz_max_iw'] = np.maximum(u.fz_i.rank(pct=True), u.fz_w.rank(pct=True))
    feats = ['v20_score', 'peak', 'wpeak', 'wpeak_k', 'fz_i', 'fz_w', 'fz_v', 'fz_g', 'f_max_i', 'f_max_w', 'f_snr_i', 'f_snr_w', 'fz_max_iw']
    P = {f: u[f].rank(pct=True).values for f in feats}
    rows = []
    out3 = ['TMc', 'V20b131', 'X187']
    for f in feats:
        r = dict(feat=f)
        for b in B:
            r[b] = round(float(np.nanmean(P[f][B[b]])), 3)
        r['rho5'] = round(spearmanr([HIT[b] for b in B], [r[b] for b in B])[0], 2)
        r['order_out3'] = bool(r['TMc'] > r['V20b131'] > r['X187'])
        m = B['TMc'] | B['X187']; ok = m & np.isfinite(u[f].values)
        r['auc_TM_vs_X'] = round(roc_auc_score(B['TMc'][ok], u[f].values[ok]), 3)
        m = B['TMc'] | B['V20b131']; ok = m & np.isfinite(u[f].values) & ~(B['TMc'] & B['V20b131'])
        r['auc_TM_vs_V20b'] = round(roc_auc_score(B['TMc'][ok], u[f].values[ok]), 3)
        m = B['V992'] | B['X187']; ok = m & np.isfinite(u[f].values)
        r['auc_V_vs_X'] = round(roc_auc_score(B['V992'][ok], u[f].values[ok]), 3)
        rows.append(r)
    print('\n== mean percentile (among all colour modules) per decoded batch; hit rates', HIT)
    print('   a perfect per-module score would give auc_TM_vs_X ~0.67, auc_TM_vs_V20b ~0.63, auc_V_vs_X ~0.75 (from the hit rates)')
    print(pd.DataFrame(rows).to_string(index=False))

    # within the v20 top list: does the Fourier score separate the 120 demoted (46.5%) from the rest (60.0%)? (weak, 1 contrast)
    v = B['V992']; rest = v & ~B['D120']
    print('\n== inside V992: D120 (46.5%) vs the other 872 (60.0%)  auc(rest > D120):',
          {f: round(roc_auc_score(rest[v], u[f].values[v]), 3) for f in ('v20_score', 'fz_i', 'fz_w', 'fz_g', 'f_snr_w')})
    # how much of the Fourier top list is new relative to v20
    for f in ('fz_i', 'fz_w', 'fz_g'):
        top = np.argsort(-u[f].values)[:850]; t = np.zeros(len(u), bool); t[top] = True
        print(f'   top-850 by {f}: in V992 {int((t & v).sum())}, in X187 {int((t & B["X187"]).sum())}, in V20b131 {int((t & B["V20b131"]).sum())}, '
              f'in TMc {int((t & B["TMc"]).sum())}, never a hotspot in FINAL/X/V20b {int((t & ~v & ~B["X187"] & ~B["V20b131"] & ~B["TMc"]).sum())}')
    print('   spearman fz_i vs v20_score', round(spearmanr(u.fz_i, u.v20_score)[0], 3), '| fz_w vs v20_score', round(spearmanr(u.fz_w, u.v20_score)[0], 3),
          '| fz_w vs wpeak', round(spearmanr(u.fz_w, u.wpeak, nan_policy='omit')[0], 3), '| fz_i vs peak', round(spearmanr(u.fz_i, u.peak, nan_policy='omit')[0], 3))


if __name__ == '__main__':
    main()
