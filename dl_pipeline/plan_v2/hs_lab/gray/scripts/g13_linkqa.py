# Link QA on train: label agreement of linked boxes (hot vs normal) by edge quality; conflicts by edge quality.
import os, json, collections
import numpy as np, pandas as pd
pd.set_option('display.width', 250)
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
for split in ('train', 'test'):
    adj = json.load(open(D + f'adj_{split}.json'))
    ed = {}
    for e in adj['edges']:
        if e['H'] is None: continue
        k = tuple(sorted((e['a'], e['b'])))
        if k not in ed or e['n_inliers'] > ed[k]['n_inliers']:
            ed[k] = e
    L = pd.read_parquet(D + f'links_{split}_wide.parquet')
    F = pd.read_parquet(D + f'feats_{split}.parquet', columns=['key', 'obj', 'label', 'peak_z', 'hu', 'hv', 'peak', 'med'])
    lab = {(k, o): l for k, o, l in zip(F.key, F.obj, F.label)}
    L['la'] = [lab[(k, i)] for k, i in zip(L.ka, L.i)]; L['lb'] = [lab[(k, j)] for k, j in zip(L.kb, L.j)]
    L['ncc'] = [ed[tuple(sorted((a, b)))]['ncc'] for a, b in zip(L.ka, L.kb)]
    L['inl'] = [ed[tuple(sorted((a, b)))]['n_inliers'] for a, b in zip(L.ka, L.kb)]
    L['miou'] = [ed[tuple(sorted((a, b)))]['mask_iou'] for a, b in zip(L.ka, L.kb)]
    L['shift'] = [ed[tuple(sorted((a, b)))].get('shift', np.nan) for a, b in zip(L.ka, L.kb)]
    L['anyhot'] = (L.la == 'hotspot') | (L.lb == 'hotspot'); L['agree'] = L.la == L.lb
    print(f'\n=== {split}: links {len(L)}, with a hotspot end {int(L.anyhot.sum())}, of which label-agree {L[L.anyhot].agree.mean():.4f}')
    L['nccb'] = pd.cut(L.ncc, [-1, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]); L['inlb'] = pd.cut(L.inl, [0, 30, 40, 60, 100, 2000])
    t = L[L.anyhot].groupby(['nccb', 'inlb'], observed=True).agree.agg(['size', 'mean']).round(3)
    print(t.to_string())
    # per-edge disagreement: edges where hot links mostly disagree = misaligned edges
    g = L[L.anyhot].groupby(['ka', 'kb']).agree.agg(['size', 'mean'])
    bad = g[(g['mean'] < 0.5)]
    print('edges with hot links:', len(g), '| edges where <50% of hot links agree:', len(bad))
    if split == 'train':
        be = [ed[tuple(sorted(k))] for k in bad.index]
        print('  bad edges ncc', np.round(np.percentile([e['ncc'] for e in be], [0, 25, 50, 75, 100]), 3) if be else None,
              'inl', np.percentile([e['n_inliers'] for e in be], [0, 25, 50, 75, 100]) if be else None,
              'miou', np.round(np.percentile([e['mask_iou'] for e in be], [0, 25, 50, 75, 100]), 3) if be else None)
        ge = [ed[tuple(sorted(k))] for k in g[g['mean'] >= 0.5].index]
        print('  good edges ncc', np.round(np.percentile([e['ncc'] for e in ge], [0, 5, 25, 50, 75, 100]), 3), 'inl', np.percentile([e['n_inliers'] for e in ge], [0, 5, 25, 50, 75, 100]),
              'miou', np.round(np.percentile([e['mask_iou'] for e in ge], [0, 5, 25, 50, 75, 100]), 3))
    L.to_parquet(D + f'linksq_{split}.parquet', index=False)
