# -*- coding: utf-8 -*-
"""Physical-module tracks from the adjacency graph: a box of image a is mapped with the pair homography into image b and
linked to b's best-IoU box (IoU >= 0.5, mutual best).  Union-find over the links -> track_id; connected components of
the image graph -> scene_id ('burst' in the write-up).  Tracks holding two boxes of the same image are reported as
conflicts (alignment error indicator).  Output: <out>/tracks_<split>.parquet  [key, obj, track, scene, ...]"""
import os, sys, json, argparse, collections
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, cv2
from shapely.geometry import Polygon
from shapely import STRtree
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
ROOT = os.path.expanduser('~/aicup/shared_data')


def edge_ok(e, mode):
    if e['H'] is None or e.get('ncc') is None or e.get('mask_iou') is None:
        return False
    if mode == 'v20':
        return e['n_inliers'] >= 40
    strict = e['n_inliers'] >= 40 and e['ncc'] >= 0.6 and e['mask_iou'] >= 0.7
    if mode == 'strict':
        return strict
    if mode == 'wide':
        return strict or (e['n_inliers'] >= 20 and e['ncc'] >= 0.85 and e['mask_iou'] >= 0.9)
    raise ValueError(mode)


def poly_of(pts):
    p = np.asarray(pts, float).reshape(-1, 2)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def load_polys(split):
    out = {}
    if split == 'test':
        sub = json.load(open(D + 'FINAL.json'))
        return {k: [o['points'] for o in v] for k, v in sub.items()}
    for f in sorted(os.listdir(f'{ROOT}/train/IR/label')):
        d = json.load(open(f'{ROOT}/train/IR/label/{f}', encoding='utf-8'))
        sh = [x for x in d['shapes'] if x['label'] in ('solar_panel', 'hotspot') and len(x['points']) >= 2]
        out[f'train/IR/image/{f[:-5]}.jpg'] = [x['points'] for x in sh]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--mode', default='wide')
    ap.add_argument('--iou', type=float, default=0.5)
    a = ap.parse_args()
    adj = json.load(open(D + f'adj_{a.split}.json'))
    keys = adj['keys']
    feats = pd.read_parquet(D + f'feats_{a.split}.parquet', columns=['key', 'obj'])
    polys_all = load_polys(a.split)
    geoms = {k: [poly_of(p) for p in polys_all[k]] for k in keys}
    assert all(len(geoms[k]) == n for k, n in feats.groupby('key').size().items())
    trees = {k: STRtree(geoms[k]) if geoms[k] else None for k in keys}
    # directed homographies (use the inverse for the unverified direction)
    Hs = {}
    for e in adj['edges']:
        if edge_ok(e, a.mode):
            Hs[(e['a'], e['b'])] = np.array(e['H'], float)
    for (ka, kb), Hm in list(Hs.items()):
        if (kb, ka) not in Hs:
            try: Hs[(kb, ka)] = np.linalg.inv(Hm)
            except np.linalg.LinAlgError: pass

    def best_matches(ka, kb, Hm):
        out = {}
        if trees[kb] is None: return out
        for i, pts in enumerate(polys_all[ka]):
            p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
            if len(p) == 2:
                (x0, y0), (x1, y1) = p.reshape(2, 2)
                p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64).reshape(-1, 1, 2)
            t = cv2.perspectiveTransform(p, Hm).reshape(-1, 2)
            if not np.isfinite(t).all(): continue
            g = Polygon(t)
            if not g.is_valid: g = g.buffer(0)
            if g.is_empty or g.area <= 0: continue
            bi, bj = 0.0, -1
            for j in trees[kb].query(g):
                h = geoms[kb][int(j)]
                inter = g.intersection(h).area
                if inter <= 0: continue
                iou = inter / (g.area + h.area - inter)
                if iou > bi: bi, bj = iou, int(j)
            if bj >= 0: out[i] = (bj, bi)
        return out

    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    links = []
    done = set()
    for (ka, kb), Hm in Hs.items():
        if (kb, ka) in done: continue
        done.add((ka, kb))
        ab = best_matches(ka, kb, Hm)
        ba = best_matches(kb, ka, Hs[(kb, ka)]) if (kb, ka) in Hs else {}
        for i, (j, iou) in ab.items():
            if iou >= a.iou and j in ba and ba[j][0] == i and ba[j][1] >= a.iou:      # mutual best, both >= thr
                links.append((ka, i, kb, j, iou))
                par[find((ka, i))] = find((kb, j))
    # scenes
    sp = {k: k for k in keys}
    def sfind(x):
        while sp[x] != x:
            sp[x] = sp[sp[x]]; x = sp[x]
        return x
    for (ka, kb) in Hs: sp[sfind(ka)] = sfind(kb)
    scene_ids = {r: n for n, r in enumerate(sorted({sfind(k) for k in keys}))}
    roots = {}
    tr = []
    for k, o in zip(feats.key, feats.obj):
        r = find((k, int(o)))
        tr.append(roots.setdefault(r, len(roots)))
    feats['track'] = tr
    feats['scene'] = [scene_ids[sfind(k)] for k in feats.key]
    g = feats.groupby('track')
    feats['track_n'] = g.key.transform('size')
    feats['track_imgs'] = g.key.transform('nunique')
    feats['scene_imgs'] = feats.groupby('scene').key.transform('nunique')
    deg = collections.Counter(ka for (ka, kb) in Hs)
    feats['img_deg'] = [deg.get(k, 0) for k in feats.key]
    feats.to_parquet(D + f'tracks_{a.split}_{a.mode}.parquet', index=False)
    pd.DataFrame(links, columns=['ka', 'i', 'kb', 'j', 'iou']).to_parquet(D + f'links_{a.split}_{a.mode}.parquet', index=False)
    conf = feats[feats.track_n > feats.track_imgs]
    print(a.split, a.mode, 'pairs', len(done), 'links', len(links), '| modules', len(feats), 'tracks', feats.track.nunique(),
          'scenes', feats.scene.nunique(), '| modules in conflicting tracks', len(conf), 'conflict tracks', conf.track.nunique())
    print('  track_imgs distribution (tracks):', feats.drop_duplicates('track').track_imgs.value_counts().sort_index().head(12).to_dict(), ' max', int(feats.track_imgs.max()))
    print('  scene sizes (imgs):', sorted(feats.drop_duplicates('scene').scene_imgs.tolist(), reverse=True)[:20])


if __name__ == '__main__':
    main()
