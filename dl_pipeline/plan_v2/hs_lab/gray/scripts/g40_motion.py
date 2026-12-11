# -*- coding: utf-8 -*-
"""Moving-glare test.  For every linked pair of boxes (same physical module in two frames, strict edges only) the
halo centre of frame a is mapped with the pair homography into frame b and compared with the halo centre found in b:
   d    = |H(hc_a) - hc_b|                       (px in frame b)
   s    = |H(c_a) - c_a|                         (px: how far the module itself moved in the image between the frames)
   slip = d / s   (only pairs with s >= 8 px)    ~0 for heat fixed to the module, ~1 for a specular reflection that
                                                 stays put in the image while the panels slide underneath
Per box: median slip / median d_rel (= d / short side) over its pairs.  Output: motion_<split>.parquet"""
import os, json, argparse
import numpy as np, pandas as pd, cv2
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True); a = ap.parse_args()
adj = json.load(open(D + f'adj_{a.split}.json'))
Hs = {}
for e in adj['edges']:
    if e['H'] is None or e.get('ncc') is None or e.get('mask_iou') is None: continue
    if e['n_inliers'] >= 40 and e['ncc'] >= 0.6 and e['mask_iou'] >= 0.7:
        Hs[(e['a'], e['b'])] = np.array(e['H'], float)
for (ka, kb), Hm in list(Hs.items()):
    if (kb, ka) not in Hs:
        try: Hs[(kb, ka)] = np.linalg.inv(Hm)
        except np.linalg.LinAlgError: pass
F = pd.read_parquet(D + f'feats_{a.split}.parquet', columns=['key', 'obj', 'hx_r', 'hy_r', 'hx_i', 'hy_i', 'cx', 'cy', 'short_px', 'long_px', 'peak', 'med', 'bpeak', 'bmed'])
idx = {(k, o): n for n, (k, o) in enumerate(zip(F.key, F.obj))}
L = pd.read_parquet(D + f'links_{a.split}_wide.parquet')
hx, hy, cx, cy, sp = F.hx_r.values, F.hy_r.values, F.cx.values, F.cy.values, F.short_px.values
bcon = (F.bpeak - F.bmed).values
rows = []
def mp(Hm, x, y):
    p = cv2.perspectiveTransform(np.float64([[[x, y]]]), Hm)[0, 0]
    return p[0], p[1]
for ka, i, kb, j in zip(L.ka, L.i, L.kb, L.j):
    for (k1, o1, k2, o2) in ((ka, int(i), kb, int(j)), (kb, int(j), ka, int(i))):
        Hm = Hs.get((k1, k2))
        if Hm is None: continue
        n1, n2 = idx[(k1, o1)], idx[(k2, o2)]
        px, py = mp(Hm, hx[n1], hy[n1]); qx, qy = mp(Hm, cx[n1], cy[n1])
        d = float(np.hypot(px - hx[n2], py - hy[n2])); s = float(np.hypot(qx - cx[n1], qy - cy[n1]))
        rows.append((n1, n2, d, s, d / max(sp[n2], 1e-6)))
P = pd.DataFrame(rows, columns=['n1', 'n2', 'd', 's', 'd_rel'])
P['slip'] = P.d / P.s.clip(lower=1e-6)
P.to_parquet(D + f'motion_pairs_{a.split}.parquet', index=False)
mv = P[P.s >= 8]
g_all = P.groupby('n1'); g_mv = mv.groupby('n1')
out = F[['key', 'obj']].copy()
out['mo_pairs'] = g_all.size().reindex(range(len(F))).fillna(0).astype(int).values
out['mo_pairs_mv'] = g_mv.size().reindex(range(len(F))).fillna(0).astype(int).values
out['mo_drel_med'] = g_all.d_rel.median().reindex(range(len(F))).values
out['mo_slip_med'] = g_mv.slip.median().reindex(range(len(F))).values
out['mo_drel_mv_med'] = g_mv.d_rel.median().reindex(range(len(F))).values
out['mo_s_med'] = g_mv.s.median().reindex(range(len(F))).values
out['mo_fix_frac'] = g_mv.d_rel.apply(lambda v: float((v <= 0.15).mean())).reindex(range(len(F))).values   # share of moving pairs where the spot stayed put
out.to_parquet(D + f'motion_{a.split}.parquet', index=False)
print(a.split, 'pairs', len(P), 'moving pairs (s>=8px)', len(mv), '| boxes with moving pairs', int((out.mo_pairs_mv > 0).sum()), 'of', len(out))
print(out[['mo_drel_med', 'mo_slip_med', 'mo_fix_frac']].describe().round(3).T.to_string())
