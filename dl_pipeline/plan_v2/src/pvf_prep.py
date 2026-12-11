# -*- coding: utf-8 -*-
"""PVF-10 transfer, step 1: module crops in the PVF-10 format (runs on biglaptop, CPU).

PVF-10 (Wang et al., Applied Energy 2024, 8 PV plants, 5,579 crops, 10 classes) ships single-module crops of
UAV thermal images in an ironbow-like pseudo-colour palette, black outside the module, not rectified. Every
module of ours is cut the same way: polygon bounding box, black outside the polygon, padded to a square, resized
to S x S RGB.

  PVF-10          : PVF_10_Ori/{train,test}/<NN><class name>/*  (class by NAME: train/test prefixes differ)
  train IR (gray) : doc-8.4 simulator = fg P1-P99 auto-level -> test palette (v20 cache) -> JPEG 95; one
                    deterministic eval copy for every GT module + N_AUG randomised copies (auto-level ends and
                    JPEG quality jittered) for the hotspots and a random share of the panels
  test IR         : every IR box of the base submission; pseudo-colour images cropped from the original RGB,
                    gray images through the deterministic simulator (same as the train eval copy)

Outputs (cache/pvf/): pvf.npz, train_eval.npz, train_aug.npz, test.npz (+ *_meta.json).
"""
import argparse
import csv
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

ROOT = '/home/joe/aicup'
PVF = f'{ROOT}/external/pvf10/data/PVF-10/PVF_10_Ori'
TRAIN = f'{ROOT}/shared_data/train/IR'
TEST = f'{ROOT}/shared_data'
GROUPS = f'{ROOT}/shared_data/supplement/train_groups.csv'
PALETTE = f'{ROOT}/plan_v2/cache/v20/palette_v20.json'
OUT = f'{ROOT}/plan_v2/cache/pvf'
CLASSES = ['bottom dirt', 'break', 'Debris cover', 'junction box heat', 'hot cell', 'shadow',
           'short circuit panel', 'string short circuit', 'substring open circuit', 'healthy panel']
S = 128
N_AUG = 2
NEG_AUG_SHARE = 0.25

PAL = None  # 256 x 3 BGR uint8


def init(pal):
    global PAL
    PAL = pal


def to_square(rgb, s=S):
    h, w = rgb.shape[:2]
    m = max(h, w)
    canvas = np.zeros((m, m, 3), np.uint8)
    y0, x0 = (m - h) // 2, (m - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = rgb
    interp = cv2.INTER_AREA if m > s else cv2.INTER_CUBIC
    return cv2.resize(canvas, (s, s), interpolation=interp)


def quad(points):
    p = np.asarray(points, float)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return p


def crop_module(rgb, points):
    p = quad(points)
    H, W = rgb.shape[:2]
    x0, y0 = np.floor(p.min(0)).astype(int) - 1
    x1, y1 = np.ceil(p.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return np.zeros((S, S, 3), np.uint8), False
    c = rgb[y0:y1, x0:x1].copy()
    m = np.zeros(c.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(p - [x0, y0]).astype(np.int32)], 1)
    c[m == 0] = 0
    return to_square(c), True


def simulate(gray, lo_q=1.0, hi_q=99.0, jpeg=95):
    """doc 8.4: fg P(lo)-P(hi) auto-level -> palette -> JPEG round trip. Returns RGB."""
    fg = gray > 14
    v = gray[fg] if fg.any() else gray.ravel()
    lo, hi = np.percentile(v, [lo_q, hi_q])
    g = np.clip((gray.astype(np.float64) - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).round().astype(np.uint8)
    bgr = PAL[g]
    bgr[~fg] = 0
    bgr = cv2.imdecode(cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])[1], cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def pvf_job(path):
    rgb = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return to_square(rgb)


def train_job(task):
    stem, group, seed = task
    js = json.load(open(f'{TRAIN}/label/{stem}.json', encoding='utf-8'))
    shapes = [s for s in js['shapes'] if len(s.get('points') or []) >= 2]
    gray = cv2.imread(f'{TRAIN}/image/{stem}.jpg', cv2.IMREAD_GRAYSCALE)
    rng = np.random.default_rng(seed)
    ev = simulate(gray)
    augs = [simulate(gray, rng.uniform(0.5, 2.0), rng.uniform(98.0, 99.5), int(rng.integers(85, 96))) for _ in range(N_AUG)]
    eval_rows, aug_rows = [], []
    for i, s in enumerate(shapes):
        hot = int(s['label'] == 'hotspot')
        c, ok = crop_module(ev, s['points'])
        eval_rows.append((c, stem, group, i, hot, ok))
        if hot or rng.random() < NEG_AUG_SHARE:
            for a in augs:
                ca, oka = crop_module(a, s['points'])
                if oka:
                    aug_rows.append((ca, stem, group, i, hot))
    return eval_rows, aug_rows


def test_job(task):
    key, objs, pseudo = task
    bgr = cv2.imread(f'{TEST}/{key}', cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if pseudo else simulate(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    rows = []
    for j, o in enumerate(objs):
        c, ok = crop_module(rgb, o['points'])
        rows.append((c, key, j, o['label'], ok))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='submission whose IR boxes are scored on test')
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pj = json.load(open(PALETTE))
    pal = np.asarray(pj['pal'], float).round().clip(0, 255).astype(np.uint8)
    pseudo_keys = set(pj['pseudo_keys'])
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(pal,)) as ex:
        # PVF-10
        paths, labels, splits = [], [], []
        for split in ('train', 'test'):
            for d in sorted(os.listdir(f'{PVF}/{split}')):
                name = d.lstrip('0123456789')
                ci = CLASSES.index(name)
                for f in sorted(glob.glob(f'{PVF}/{split}/{d}/*')):
                    paths.append(f); labels.append(ci); splits.append(split)
        X = np.stack(list(ex.map(pvf_job, paths, chunksize=64)))
        np.savez(f'{OUT}/pvf.npz', x=X, y=np.array(labels, np.int64), split=np.array(splits))
        json.dump({'classes': CLASSES, 'n': len(paths)}, open(f'{OUT}/pvf_meta.json', 'w'))
        print('pvf', X.shape, np.bincount(labels))
        # train
        groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(GROUPS, encoding='utf-8'))}
        stems = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{TRAIN}/label/*.json'))
        tasks = [(s, groups[s], 1000 + i) for i, s in enumerate(stems)]
        E, AU = [], []
        for ev, au in ex.map(train_job, tasks, chunksize=8):
            E += ev; AU += au
        np.savez(f'{OUT}/train_eval.npz', x=np.stack([r[0] for r in E]), stem=np.array([r[1] for r in E]),
                 group=np.array([r[2] for r in E]), idx=np.array([r[3] for r in E]), hot=np.array([r[4] for r in E]),
                 ok=np.array([r[5] for r in E]))
        np.savez(f'{OUT}/train_aug.npz', x=np.stack([r[0] for r in AU]), stem=np.array([r[1] for r in AU]),
                 group=np.array([r[2] for r in AU]), idx=np.array([r[3] for r in AU]), hot=np.array([r[4] for r in AU]))
        print('train eval', len(E), 'hot', sum(r[4] for r in E), '| aug', len(AU), 'hot', sum(r[4] for r in AU))
        # test
        sub = json.load(open(a.base, encoding='utf-8'))
        ttasks = [(k, v, k in pseudo_keys) for k, v in sorted(sub.items()) if '/IR/' in k]
        T = [r for rows in ex.map(test_job, ttasks, chunksize=4) for r in rows]
        np.savez(f'{OUT}/test.npz', x=np.stack([r[0] for r in T]), key=np.array([r[1] for r in T]),
                 obj=np.array([r[2] for r in T]), label=np.array([r[3] for r in T]), ok=np.array([r[4] for r in T]),
                 pseudo=np.array([r[1] in pseudo_keys for r in T]))
        json.dump({'base': a.base, 'n': len(T)}, open(f'{OUT}/test_meta.json', 'w'))
        print('test', len(T), 'pseudo', sum(r[1] in pseudo_keys for r in T))


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------------------------------------------------------
# step 1b: GRAY crops + image-level auto-level ends, so that the colour mapping can be randomised at train time
# (the camera's range also covers the cooler surroundings, which the doc-8.4 P1-P99 stretch over modules only
# does not: simulated modules come out yellow-white, real test modules purple-orange-yellow).
def gray_job(task):
    kind, key, path, objs, extra = task
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    fg = gray > 14
    lo, hi = np.percentile(gray[fg] if fg.any() else gray.ravel(), [1, 99])
    g3 = np.repeat(gray[:, :, None], 3, 2)
    rows = []
    for j, pts in enumerate(objs):
        c, ok = crop_module(g3, pts)
        rows.append((c[:, :, 0], key, j, float(lo), float(hi), ok) + tuple(extra[j]))
    return rows


def palette_index(rgb, pal_rgb):
    px = rgb.reshape(-1, 3).astype(np.int64)
    packed = (px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2]
    u, inv = np.unique(packed, return_inverse=True)
    ub = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], 1).astype(np.float32)
    best = np.empty(len(u), np.uint8)
    for s in range(0, len(u), 20000):
        d = ((ub[s:s + 20000, None, :] - pal_rgb[None].astype(np.float32)) ** 2).sum(2)
        best[s:s + 20000] = d.argmin(1)
    return best[inv.ravel()].reshape(rgb.shape[:2])


def main_gray():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    pj = json.load(open(PALETTE))
    pseudo_keys = set(pj['pseudo_keys'])
    groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(GROUPS, encoding='utf-8'))}
    tasks = []
    for p in sorted(glob.glob(f'{TRAIN}/label/*.json')):
        stem = os.path.basename(p)[:-5]
        sh = [s for s in json.load(open(p, encoding='utf-8'))['shapes'] if len(s.get('points') or []) >= 2]
        tasks.append(('train', stem, f'{TRAIN}/image/{stem}.jpg', [s['points'] for s in sh],
                      [(groups[stem], int(s['label'] == 'hotspot')) for s in sh]))
    sub = json.load(open(a.base, encoding='utf-8'))
    for k, v in sorted(sub.items()):
        if '/IR/' in k and k not in pseudo_keys:
            tasks.append(('test', k, f'{TEST}/{k}', [o['points'] for o in v], [(o['label'], 0) for o in v]))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(gray_job, tasks, chunksize=8))
    for kind in ('train', 'test'):
        R = [r for t, rows in zip(tasks, res) if t[0] == kind for r in rows]
        np.savez(f'{OUT}/{kind}_gray.npz', x=np.stack([r[0] for r in R]), key=np.array([r[1] for r in R]),
                 idx=np.array([r[2] for r in R]), lo=np.array([r[3] for r in R], np.float32),
                 hi=np.array([r[4] for r in R], np.float32), ok=np.array([r[5] for r in R]),
                 a=np.array([r[6] for r in R]), b=np.array([r[7] for r in R]))
        print(kind, 'gray crops', len(R))
