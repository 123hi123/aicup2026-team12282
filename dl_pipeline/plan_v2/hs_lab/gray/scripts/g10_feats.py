# -*- coding: utf-8 -*-
"""Per-module features on gray IR images (train GT modules / test boxes of the FINAL file).

Re-implements, from the written descriptions only (no teammate code is executed):
  * teammate R1 / R2 / R3 (hotspot_rules.py of the v46 package, re-typed from reading it)
  * the v59 note's hot-region geometry (crossbar / single-module reflection / shared halo) in several readings
  * quantities needed for the mask-and-recheck step
Outputs  <out>/feats_<split>.parquet  and  <out>/crops_<split>.npy  (uint8, N x 60 x 100, same row order).
CPU only, single process.
"""
import os, sys, json, argparse, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2, pandas as pd
cv2.setNumThreads(3)

W, H = 100, 60
ROOT = os.path.expanduser('~/aicup/shared_data')


def order_quad(p):
    p = np.asarray(p, np.float32)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1)[:, 0]
    q = np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[3] - q[0]):
        q = np.float32([q[1], q[2], q[3], q[0]])
    return q


def robust_z(v, cents, k):
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    if len(v) < 4:
        return out
    for i in range(len(v)):
        d = np.linalg.norm(cents - cents[i], axis=1)
        d[i] = np.inf
        nv = v[np.argsort(d)[:min(k, len(v) - 1)]]
        nv = nv[~np.isnan(nv)]
        if len(nv) < 3 or np.isnan(v[i]):
            continue
        m = np.median(nv)
        out[i] = (v[i] - m) / max(1.4826 * np.median(np.abs(nv - m)), 1.0)
    return out


def region_feats(t, mx, med, frac):
    """Hot region at threshold med + frac*(mx-med): component (8-conn) holding the brightest pixel + whole mask."""
    thr = med + frac * (mx - med)
    m = (t >= thr).astype(np.uint8)
    yx = np.unravel_index(int(np.argmax(t)), t.shape)
    if m[yx] == 0:            # happens when mx is a percentile below the true max? no: argmax >= thr unless mx<med
        m[yx] = 1
    n, lab = cv2.connectedComponents(m, connectivity=8)
    comp = lab == lab[yx]
    ys, xs = np.nonzero(comp)
    hh, ww = t.shape
    return comp, dict(h=(ys.max() - ys.min() + 1) / hh, w=(xs.max() - xs.min() + 1) / ww,
                      a=comp.sum() / comp.size, atot=m.sum() / m.size,
                      cy=ys.mean() / hh, cx=xs.mean() / ww, ncomp=n - 1)


def module_feats(g, gblur, pts):
    p = np.asarray(pts, np.float32)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = order_quad(p)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    c = cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_LINEAR)
    f = {}
    long_px = float(np.linalg.norm(q[1] - q[0])); short_px = float(np.linalg.norm(q[3] - q[0]))
    f['long_px'] = long_px; f['short_px'] = short_px
    f['cx'] = float(p[:, 0].mean()); f['cy'] = float(p[:, 1].mean())
    t = c[3:-3, 5:-5]
    f['peak'] = float(np.percentile(t, 99.5))                       # R1 raw peak
    f['med'] = float(np.median(t)); f['max'] = float(t.max())
    f['p20'] = float(np.percentile(t, 20)); f['p98'] = float(np.percentile(t, 98))
    f['mad'] = float(np.median(np.abs(t - f['med'])))
    # polygon mask stats (R2 / R3)
    m = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    x0 = max(int(np.floor(p[:, 0].min())) - 2, 0); x1 = min(int(np.ceil(p[:, 0].max())) + 3, g.shape[1])
    y0 = max(int(np.floor(p[:, 1].min())) - 2, 0); y1 = min(int(np.ceil(p[:, 1].max())) + 3, g.shape[0])
    f['black'] = float((g[m > 0] <= 20).mean()) if m.any() else 1.0
    f['n_px'] = int(m.sum())
    me = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    v = g[me]
    f['spread'] = float(np.percentile(v, 98) - np.percentile(v, 20)) if v.size >= 20 else np.nan
    # ---- hot regions; readings: A = trimmed crop + max, B = full crop + max, C = trimmed crop + p99.5 as "brightest"
    regs = {}
    for tag, arr, mx in (('A', t, f['max']), ('B', c, float(c.max())), ('C', t, f['peak'])):
        med = float(np.median(arr))
        for frac, nm in ((0.6, '06'), (0.3, '03')):
            comp, r = region_feats(arr, mx, med, frac)
            regs[(tag, nm)] = comp
            for k, val in r.items():
                f[f'{tag}{nm}_{k}'] = float(val)
    # ---- halo centre: blur sigma=3 in the rectified crop (r) and in the image (i)
    cb = cv2.GaussianBlur(c, (0, 0), 3)
    tb = cb[3:-3, 5:-5]
    yx = np.unravel_index(int(np.argmax(tb)), tb.shape)
    u, vv = yx[1] + 5 + 0.5, yx[0] + 3 + 0.5
    f['hu'] = u / W; f['hv'] = vv / H
    Minv = np.linalg.inv(M)
    pt = cv2.perspectiveTransform(np.float32([[[u, vv]]]), Minv)[0, 0]
    f['hx_r'] = float(pt[0]); f['hy_r'] = float(pt[1])
    # sharp (unblurred) argmax location too
    yx2 = np.unravel_index(int(np.argmax(t)), t.shape)
    f['pu'] = (yx2[1] + 5 + 0.5) / W; f['pv'] = (yx2[0] + 3 + 0.5) / H
    sub = gblur[y0:y1, x0:x1]; msub = me[y0:y1, x0:x1]
    if msub.any():
        tmp = np.where(msub, sub, -1)
        yy, xx = np.unravel_index(int(np.argmax(tmp)), tmp.shape)
        f['hx_i'] = float(xx + x0); f['hy_i'] = float(yy + y0)
    else:
        f['hx_i'] = f['cx']; f['hy_i'] = f['cy']
    # blurred-peak contrast (halo strength) and compactness
    f['bpeak'] = float(tb.max()); f['bmed'] = float(np.median(tb))
    # ---- mask-and-recheck quantities: remove the 0.3-threshold region dilated by 3 px, look at the rest
    for tag, arr in (('A', t), ('B', c)):
        comp = regs[(tag, '03')]
        dm = cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0   # 3 px outwards
        if tag == 'B':                                                          # evaluate on the trimmed part
            rest = arr[3:-3, 5:-5][~dm[3:-3, 5:-5]]
        else:
            rest = arr[~dm]
        f[f'{tag}_rest_n'] = int(rest.size)
        if rest.size >= 50:
            rm = float(np.median(rest))
            f[f'{tag}_rest_peak'] = float(np.percentile(rest, 99.5)); f[f'{tag}_rest_med'] = rm
            f[f'{tag}_rest_mad'] = float(np.median(np.abs(rest - rm))); f[f'{tag}_rest_std'] = float(rest.std())
            f[f'{tag}_rest_max'] = float(rest.max())
        else:
            for k in ('peak', 'med', 'mad', 'std', 'max'):
                f[f'{tag}_rest_{k}'] = np.nan
    return f, np.clip(np.round(c), 0, 255).astype(np.uint8)


def image_rows(key, path, polys, labels, extra=None):
    g8 = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g8 is None:
        raise RuntimeError('cannot read ' + path)
    g = g8.astype(np.float32)
    gblur = cv2.GaussianBlur(g, (0, 0), 3)
    rows, crops = [], []
    for i, (pts, lab) in enumerate(zip(polys, labels)):
        f, c = module_feats(g, gblur, pts)
        f.update(key=key, obj=i, label=lab, n_pts=len(pts))
        rows.append(f); crops.append(c)
    if not rows:
        return rows, crops
    cents = np.array([[r['cx'], r['cy']] for r in rows])
    pk = np.array([r['peak'] for r in rows]); sp = np.array([r['spread'] for r in rows])
    z16 = robust_z(pk, cents, 16); z8 = robust_z(pk, cents, 8); uz = robust_z(sp, cents, 8)
    dself = np.array([r['peak'] - r['med'] for r in rows])
    zd8 = robust_z(dself, cents, 8); zd16 = robust_z(dself, cents, 16)
    # neighbour stats needed for recheck R1 on the masked rest: median / MAD of the 16 nearest peaks
    for i, r in enumerate(rows):
        r['peak_z'] = z16[i]; r['peak_z8'] = z8[i]; r['uniform_z'] = uz[i]; r['dself_z8'] = zd8[i]; r['dself_z16'] = zd16[i]
        r['n_mod'] = len(rows)
        d = np.linalg.norm(cents - cents[i], axis=1); d[i] = np.inf
        nv = pk[np.argsort(d)[:min(16, len(rows) - 1)]]
        if len(rows) >= 4 and len(nv) >= 3:
            m = np.median(nv); r['nb_med'] = float(m); r['nb_scale'] = float(max(1.4826 * np.median(np.abs(nv - m)), 1.0))
        else:
            r['nb_med'] = np.nan; r['nb_scale'] = np.nan
    # image-level background stats
    fg = g8 > 20
    im_med = float(np.median(g8[fg])) if fg.any() else np.nan
    im_p99 = float(np.percentile(g8[fg], 99)) if fg.any() else np.nan
    for r in rows:
        r['im_med'] = im_med; r['im_p99'] = im_p99; r['im_fg'] = float(fg.mean())
        if extra:
            r.update(extra)
    return rows, crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'test'])
    ap.add_argument('--sub', default=None, help='submission json (test)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    all_rows, all_crops = [], []
    if a.split == 'train':
        import csv
        grp = {r['frame_id']: r['group'] for r in csv.DictReader(open(f'{ROOT}/supplement/train_groups.csv', encoding='utf-8-sig'))}
        stems = sorted(x[:-5] for x in os.listdir(f'{ROOT}/train/IR/label') if x.endswith('.json'))
        if a.limit: stems = stems[:a.limit]
        for n, s in enumerate(stems):
            d = json.load(open(f'{ROOT}/train/IR/label/{s}.json', encoding='utf-8'))
            sh = [x for x in d['shapes'] if x['label'] in ('solar_panel', 'hotspot') and len(x['points']) >= 2]
            rows, crops = image_rows(f'train/IR/image/{s}.jpg', f'{ROOT}/train/IR/image/{s}.jpg',
                                     [x['points'] for x in sh], [x['label'] for x in sh], dict(group=grp.get(s, '?')))
            for r, x in zip(rows, sh):
                r['reason'] = x.get('reason')
            all_rows += rows; all_crops += crops
            if n % 200 == 0: print(n, len(stems), round(time.time() - t0, 1), flush=True)
    else:
        sub = json.load(open(a.sub, encoding='utf-8'))
        keys = sorted(k for k in sub if '/IR/' in k)
        if a.limit: keys = keys[:a.limit]
        for n, k in enumerate(keys):
            path = f'{ROOT}/{k}'
            bgr = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.int16)
            chroma = float((bgr.max(2) - bgr.min(2)).mean())
            if chroma > 2.0:
                continue                      # pseudo-colour image: not in this lens
            objs = sub[k]
            rows, crops = image_rows(k, path, [o['points'] for o in objs], [o['label'] for o in objs], dict(chroma=chroma))
            for r, o in zip(rows, objs):
                r['reason'] = o.get('reason')
            all_rows += rows; all_crops += crops
            if n % 100 == 0: print(n, len(keys), round(time.time() - t0, 1), flush=True)
    df = pd.DataFrame(all_rows)
    df.to_parquet(f'{a.out}/feats_{a.split}.parquet', index=False)
    np.save(f'{a.out}/crops_{a.split}.npy', np.stack(all_crops) if all_crops else np.zeros((0, H, W), np.uint8))
    print('done', a.split, df.shape, 'images', df.key.nunique(), 'labels', df.label.value_counts().to_dict(), round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
