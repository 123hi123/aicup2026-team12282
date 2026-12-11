# -*- coding: utf-8 -*-
"""Burst / physical-module structure of our gray hotspot boxes (FINAL file)."""
import os, json, collections, sys
import numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 400); pd.set_option('display.max_colwidth', 40)
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
tag = sys.argv[1] if len(sys.argv) > 1 else ''
T = pd.read_parquet(D + f'tracks2_test{tag}.parquet'); F = pd.read_parquet(D + 'feats_test.parquet')
assert (T.key.values == F.key.values).all()
B = json.load(open('/tmp/batches.json')); bat = {}
for name in ('rule_gray_159', 'model_gray_87', 'tmhot_121'):
    for k, idxs in B[name].items():
        for i in idxs: bat[(k, i)] = name.replace('tmhot_121', 'tm_gray_10')
T['batch'] = [bat.get((k, o), '') for k, o in zip(T.key, T.obj)]
T['hot'] = T.label == 'hotspot'
T['reason'] = F.reason.values
T['peak_z'] = F.peak_z.values; T['n_mod'] = F.n_mod.values
print('gray images', T.key.nunique(), 'scenes', T.scene.nunique(), 'tracks', T.track.nunique(), '| images in scenes of size 1:', int((T.drop_duplicates('key').scene_imgs == 1).sum()))
sc = T.drop_duplicates('key').groupby('scene').agg(imgs=('key', 'size'), n_mod=('n_mod', 'median'))
h = T[T.hot]
print('\n== hot boxes per batch: boxes / images / scenes / physical modules(tracks)')
for b, g in h.groupby('batch'):
    print(f'  {b:15s} boxes {len(g):4d} images {g.key.nunique():4d} scenes {g.scene.nunique():4d} tracks {g.track.nunique():4d}')
print(f'  {"ALL":15s} boxes {len(h):4d} images {h.key.nunique():4d} scenes {h.scene.nunique():4d} tracks {h.track.nunique():4d}')
# per scene: how many hot boxes per batch
ps = h.groupby(['scene', 'batch']).size().unstack(fill_value=0)
ps['total'] = ps.sum(1); ps = ps.join(sc)
ps = ps.sort_values('total', ascending=False)
print('\n== top scenes by number of gray hot boxes'); print(ps.head(25).to_string())
print('share of rule boxes in the top-3 scenes (write-up: 120 of 191 in 3 bursts):', int(ps.sort_values('rule_gray_159', ascending=False).rule_gray_159.head(3).sum()), '/', int(ps.rule_gray_159.sum()))
print('scenes holding hot boxes:', len(ps), '| scenes (>=2 imgs) with no hot box:', int(((sc.imgs >= 2) & ~sc.index.isin(ps.index)).sum()), '| singleton images with hot:', int((ps.imgs == 1).sum()), 'of', int((sc.imgs == 1).sum()))
# per physical module (track): frames flagged hot / frames in track
pt = T.groupby('track').agg(scene=('scene', 'first'), frames=('key', 'size'), hot=('hot', 'sum'),
                            rule=('batch', lambda s: int((s == 'rule_gray_159').sum())), model=('batch', lambda s: int((s == 'model_gray_87').sum())),
                            tm=('batch', lambda s: int((s == 'tm_gray_10').sum())))
pt = pt[pt.hot > 0].copy(); pt['cov'] = pt.hot / pt.frames
pt = pt.join(sc, on='scene')
print('\n== physical modules (tracks) with >=1 hot box:', len(pt), ' | frames hot', int(pt.hot.sum()), '| frames in those tracks', int(pt.frames.sum()))
print(pt.sort_values('hot', ascending=False).head(40).to_string())
print('\ncoverage distribution (hot frames / track frames):', pt.cov.describe().round(2).to_dict())
print('tracks by #hot frames:', pt.hot.value_counts().sort_index().to_dict())
print('tracks fully hot (cov==1):', int((pt.cov == 1).sum()), 'with boxes', int(pt[pt.cov == 1].hot.sum()), '| partially hot tracks:', int((pt.cov < 1).sum()), 'hot boxes', int(pt[pt.cov < 1].hot.sum()), 'non-hot frames', int((pt.frames - pt.hot)[pt.cov < 1].sum()))
h2 = h.merge(pt[['frames', 'hot', 'cov']].rename(columns={'hot': 'track_hot'}), left_on='track', right_index=True)
print('\n== per batch: boxes by track-level #hot frames')
h2['thb'] = pd.cut(h2.track_hot, [0, 1, 2, 5, 10, 20, 1000]).astype(str)
print(h2.groupby(['batch', 'thb']).size().unstack(fill_value=0).to_string())
# reasons x scenes
print('\n== reasons of gray hot boxes: boxes / scenes / tracks')
rr = h.groupby('reason').agg(boxes=('key', 'size'), images=('key', 'nunique'), scenes=('scene', 'nunique'), tracks=('track', 'nunique'),
                             rule=('batch', lambda s: int((s == 'rule_gray_159').sum())), model=('batch', lambda s: int((s == 'model_gray_87').sum())), tm=('batch', lambda s: int((s == 'tm_gray_10').sum())))
print(rr.sort_values('boxes', ascending=False).to_string())
h2[['key', 'obj', 'batch', 'reason', 'track', 'scene', 'frames', 'track_hot', 'cov', 'scene_imgs', 'peak_z', 'n_mod']].to_parquet(D + f'gray_hot_tracks{tag}.parquet', index=False)
pt.to_csv(D + f'gray_hot_track_table{tag}.csv')
