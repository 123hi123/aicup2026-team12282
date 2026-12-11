# Contact sheet for an explicit list of (key,obj) boxes (train or test): zoomed crops with the box outline.
import os, sys, json
import numpy as np, pandas as pd, cv2
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/'); ROOT = os.path.expanduser('~/aicup/shared_data')
OUT = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/sheets/'); os.makedirs(OUT, exist_ok=True)
def polys_of(k, cache={}):
    if k not in cache:
        if k.startswith('test'):
            if 'sub' not in cache: cache['sub'] = json.load(open(D + 'FINAL.json'))
            cache[k] = [(o['points'], o['label']) for o in cache['sub'][k]]
        else:
            mod = 'EO' if '/EO/' in k else 'IR'
            d = json.load(open(f'{ROOT}/train/{mod}/label/{os.path.basename(k)[:-4]}.json', encoding='utf-8'))
            if mod == 'IR':
                cache[k] = [(x['points'], x['label']) for x in d['shapes'] if x['label'] in ('solar_panel', 'hotspot') and len(x['points']) >= 2]
            else:
                cache[k] = [(x['points'], x['label']) for x in d['shapes'] if len(x['points']) >= 2]
    return cache[k]
def sheet(items, name, ncol=5, TW=384, TH=300, ctx=0.35, full=False):
    tiles = []
    for (k, o, txt) in items:
        img = cv2.imread(f'{ROOT}/{k}', cv2.IMREAD_GRAYSCALE if '/IR/' in k else cv2.IMREAD_COLOR)
        P = polys_of(k)
        p = np.round(np.asarray(P[o][0], float)).astype(np.int32)
        if full:
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
            for q, lab in P:
                qq = np.round(np.asarray(q, float)).astype(np.int32)
                if lab != 'solar_panel': cv2.polylines(vis, [qq], True, (0, 165, 255), 2)
            cv2.polylines(vis, [p], True, (0, 0, 255), 2)
            tile = cv2.resize(vis, (TW, TH))
        else:
            x0, y0 = p.min(0); x1, y1 = p.max(0); mx = int(ctx * (x1 - x0)) + 3; my = int(ctx * (y1 - y0)) + 3
            xa, ya, xb, yb = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, img.shape[1]), min(y1 + my, img.shape[0])
            crop = img[ya:yb, xa:xb]
            if crop.ndim == 2:
                fg = crop[crop > 20]
                lo, hi = (np.percentile(fg, 1), np.percentile(fg, 99.9)) if fg.size else (0, 255)
                crop = np.clip((crop.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            s = min(TW / crop.shape[1], (TH - 16) / crop.shape[0])
            crop = cv2.resize(crop, (max(int(crop.shape[1] * s), 1), max(int(crop.shape[0] * s), 1)), interpolation=cv2.INTER_NEAREST if s > 1.5 else cv2.INTER_AREA)
            cv2.polylines(crop, [np.round((p - [xa, ya]) * s).astype(np.int32)], True, (0, 0, 255), 1)
            tile = np.zeros((TH, TW, 3), np.uint8); tile[:crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(tile, txt, (3, TH - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        tiles.append(tile)
    while len(tiles) % ncol: tiles.append(np.zeros((TH, TW, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)]
    cv2.imwrite(OUT + name + '.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(OUT + name + '.jpg', np.vstack(rows).shape)
if __name__ == '__main__':
    mode = sys.argv[1]
    tr = pd.read_parquet(D + 'all_train.parquet')
    if mode == 'g01':
        g = tr[tr.group == 'G01']
        hot = g[g.hot]
        items = [(r.key, r.obj, f'{os.path.basename(r.key)[6:-4]} HOT z{r.peak_z:.1f} d{r.dself:.0f}') for r in hot.itertuples()]
        fp = g[~g.hot & g.base].sort_values('peak_z', ascending=False)
        fp = fp.drop_duplicates('track').head(13)
        items += [(r.key, r.obj, f'{os.path.basename(r.key)[6:-4]} norm z{r.peak_z:.1f} d{r.dself:.0f} t{r.track}') for r in fp.itertuples()]
        sheet(items, 'train_G01_hot_vs_fp')
    elif mode == 'g01eo':
        # EO crack modules of G01 + the IR frame of the same stem (full frames)
        import glob
        items = []
        stems = sorted(set(os.path.basename(k)[:-4] for k in tr[tr.group == 'G01'].key))
        n = 0
        for s in stems:
            d = json.load(open(f'{ROOT}/train/EO/label/{s}.json', encoding='utf-8'))
            sh = [x for x in d['shapes'] if len(x['points']) >= 2]
            ci = [i for i, x in enumerate(sh) if x['label'] == 'crack']
            if not ci: continue
            items.append((f'train/EO/image/{s}.jpg', ci[0], f'{s} EO crack: {(sh[ci[0]].get("reason") or "")[:0]}'))
            irp = polys_of(f'train/IR/image/{s}.jpg')
            hi = [i for i, (q, lab) in enumerate(irp) if lab == 'hotspot']
            items.append((f'train/IR/image/{s}.jpg', hi[0] if hi else 0, f'{s} IR ({"HOT gt" if hi else "no hot gt"}; box0 shown if none)'))
            n += 1
            if n >= 10: break
        sheet(items, 'train_G01_eo_crack_vs_ir', ncol=4, TW=480, TH=360, full=True)
