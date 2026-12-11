# -*- coding: utf-8 -*-
"""Adjacent-frame graph (bursts) for gray IR images: thumbnail correlation -> top-K candidates -> ORB + RANSAC homography
(the v20 temporal settings: 1500 ORB features, >= 40 crossCheck matches, reproj 4.0, >= 40 inliers), plus two extra
verification numbers per pair (foreground-mask IoU and gray NCC after warping).  CPU, single process.
Output: <out>/adj_<split>.json  {keys, edges:[{a,b,ok,n_matches,n_inliers,H,mask_iou,ncc}]}"""
import os, sys, json, argparse, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2
cv2.setNumThreads(3)
ROOT = os.path.expanduser('~/aicup/shared_data')


def thumb(gray, wh=(48, 36)):
    t = cv2.resize(gray, wh, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    t = t - t.mean(); n = np.linalg.norm(t)
    return t / n if n > 0 else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'test'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', type=int, default=12)
    ap.add_argument('--min_inl', type=int, default=40)
    ap.add_argument('--min_match', type=int, default=40)
    a = ap.parse_args()
    import pandas as pd
    feats = pd.read_parquet(f'{a.out}/feats_{a.split}.parquet', columns=['key'])
    keys = sorted(feats.key.unique())
    t0 = time.time()
    gray = {k: cv2.imread(f'{ROOT}/{k}', cv2.IMREAD_GRAYSCALE) for k in keys}
    orb = cv2.ORB_create(nfeatures=1500)
    kp, des = {}, {}
    for k in keys:
        p, d = orb.detectAndCompute(gray[k], None)
        kp[k] = np.array([x.pt for x in p], np.float32).reshape(-1, 2); des[k] = d
    T = np.stack([thumb(gray[k]) for k in keys])
    corr = T @ T.T
    np.fill_diagonal(corr, -np.inf)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    edges = []
    for i, ka in enumerate(keys):
        order = np.argsort(-corr[i], kind='stable')[:a.topk]
        for j in order:
            kb = keys[int(j)]
            e = dict(a=ka, b=kb, corr=float(corr[i, j]), ok=False, n_matches=0, n_inliers=0, H=None, mask_iou=None, ncc=None)
            da, db = des[ka], des[kb]
            if da is not None and db is not None and len(da) and len(db):
                m = bf.match(da, db)
                e['n_matches'] = len(m)
                if len(m) >= a.min_match:
                    src = kp[ka][[x.queryIdx for x in m]].reshape(-1, 1, 2); dst = kp[kb][[x.trainIdx for x in m]].reshape(-1, 1, 2)
                    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                    if Hm is not None and inl is not None:
                        e['n_inliers'] = int(inl.sum()); e['H'] = Hm.tolist()
                        e['ok'] = e['n_inliers'] >= a.min_inl
                        ga, gb = gray[ka], gray[kb]
                        h, w = gb.shape
                        wa = cv2.warpPerspective(ga, Hm, (w, h), flags=cv2.INTER_LINEAR)
                        valid = cv2.warpPerspective(np.full(ga.shape, 255, np.uint8), Hm, (w, h), flags=cv2.INTER_NEAREST) > 0
                        if valid.sum() > 500:
                            fa = (wa > 20) & valid; fb = (gb > 20) & valid
                            u = (fa | fb).sum()
                            e['mask_iou'] = float((fa & fb).sum() / u) if u else None
                            both = fa & fb
                            if both.sum() > 500:
                                x = wa[both].astype(np.float64); y = gb[both].astype(np.float64)
                                x -= x.mean(); y -= y.mean()
                                den = np.sqrt((x * x).sum() * (y * y).sum())
                                e['ncc'] = float((x * y).sum() / den) if den > 0 else None
                            e['valid_frac'] = float(valid.mean())
                        # displacement of the image centre (px): how far the camera moved
                        c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), Hm)[0, 0]
                        e['shift'] = float(np.hypot(c[0] - w / 2, c[1] - h / 2))
            edges.append(e)
        if i % 100 == 0: print(i, len(keys), round(time.time() - t0, 1), flush=True)
    json.dump(dict(keys=keys, edges=edges, params=dict(topk=a.topk, min_inl=a.min_inl, min_match=a.min_match)), open(f'{a.out}/adj_{a.split}.json', 'w'))
    ok = [e for e in edges if e['ok']]
    pairs = {tuple(sorted((e['a'], e['b']))) for e in ok}
    print('done', a.split, 'images', len(keys), 'edges', len(edges), 'ok', len(ok), 'pairs', len(pairs), 'images with adj', len({k for p in pairs for k in p}), round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
