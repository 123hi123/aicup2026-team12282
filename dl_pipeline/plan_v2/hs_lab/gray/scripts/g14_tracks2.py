# -*- coding: utf-8 -*-
"""Conflict-free physical-module tracks.  Links (mutual-best IoU >= 0.5 box correspondences of g12, mode wide) are kept
only on edges with n_inliers >= INL, ncc >= NCC, mask_iou >= 0.7, then merged in descending order of edge quality
(n_inliers, link IoU); a merge that would put two boxes of one image into the same track is refused (counted).
Output: tracks2_<split>.parquet [key,obj,track,scene,track_imgs,scene_imgs,...]"""
import os, json, argparse, collections
import numpy as np, pandas as pd
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True); ap.add_argument('--inl', type=int, default=40)
ap.add_argument('--ncc', type=float, default=0.6); ap.add_argument('--tag', default='')
a = ap.parse_args()
adj = json.load(open(D + f'adj_{a.split}.json'))
ed = {}
for e in adj['edges']:
    if e['H'] is None or e.get('ncc') is None: continue
    k = tuple(sorted((e['a'], e['b'])))
    if k not in ed or e['n_inliers'] > ed[k]['n_inliers']:
        ed[k] = e
L = pd.read_parquet(D + f'links_{a.split}_wide.parquet')
L['pair'] = [tuple(sorted((x, y))) for x, y in zip(L.ka, L.kb)]
L['inl'] = [ed[p]['n_inliers'] for p in L.pair]; L['ncc'] = [ed[p]['ncc'] for p in L.pair]; L['miou'] = [ed[p]['mask_iou'] for p in L.pair]
n0 = len(L)
L = L[(L.inl >= a.inl) & (L.ncc >= a.ncc) & (L.miou >= 0.7)].sort_values(['inl', 'iou'], ascending=False)
F = pd.read_parquet(D + f'feats_{a.split}.parquet', columns=['key', 'obj', 'label'])
par = {}; members = {}
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for k, o in zip(F.key, F.obj):
    n = (k, int(o)); par[n] = n; members[n] = {k}
refused = 0
for ka, i, kb, j in zip(L.ka, L.i, L.kb, L.j):
    ra, rb = find((ka, int(i))), find((kb, int(j)))
    if ra == rb: continue
    if members[ra] & members[rb]:
        refused += 1; continue
    if len(members[ra]) < len(members[rb]): ra, rb = rb, ra
    par[rb] = ra; members[ra] |= members[rb]; del members[rb]
keys = adj['keys']; sp = {k: k for k in keys}
def sfind(x):
    while sp[x] != x:
        sp[x] = sp[sp[x]]; x = sp[x]
    return x
for (x, y) in set(L.pair): sp[sfind(x)] = sfind(y)
sid = {r: n for n, r in enumerate(sorted({sfind(k) for k in keys}))}
roots = {}
F['track'] = [roots.setdefault(find((k, int(o))), len(roots)) for k, o in zip(F.key, F.obj)]
F['scene'] = [sid[sfind(k)] for k in F.key]
F['track_imgs'] = F.groupby('track').key.transform('nunique')
assert (F.groupby('track').size() == F.groupby('track').key.nunique()).all()
F['scene_imgs'] = F.groupby('scene').key.transform('nunique')
F.to_parquet(D + f'tracks2_{a.split}{a.tag}.parquet', index=False)
print(a.split, f'inl>={a.inl} ncc>={a.ncc}', 'links used', len(L), 'of', n0, 'refused merges', refused, '| tracks', F.track.nunique(), 'scenes', F.scene.nunique(),
      'singleton-scene images', int((F.drop_duplicates('key').scene_imgs == 1).sum()))
print('  tracks by #images:', F.drop_duplicates('track').track_imgs.value_counts().sort_index().to_dict())
print('  scene sizes:', sorted(F.drop_duplicates('scene').scene_imgs.tolist(), reverse=True)[:25])
if a.split == 'train':
    F['hot'] = F.label == 'hotspot'
    g = F.groupby('track').hot.agg(['sum', 'size'])
    mixed = g[(g['sum'] > 0) & (g['sum'] < g['size'])]
    pure = g[(g['sum'] == g['size'])]
    print(f'  tracks with a hotspot: {int((g["sum"]>0).sum())}  pure-hot: {len(pure)} ({int(pure["size"].sum())} boxes)  mixed: {len(mixed)} (hot {int(mixed["sum"].sum())} / boxes {int(mixed["size"].sum())})')
    print('  hot boxes: total', int(F.hot.sum()), '| in pure tracks', int(pure['sum'].sum()), '| singleton-track hot', int((g[(g['sum'] > 0)]['size'] == 1).sum()))
    hm = F[F.hot].merge(g, left_on='track', right_index=True)
    print('  hot-track size (imgs) distribution of hot boxes:', hm['size'].describe().round(1).to_dict())
    print('  distinct physical hot modules (tracks with >=1 hot):', int((g['sum'] > 0).sum()))
