# Zoomed contact sheet: per track one row = [full frame with box] + 3 zoomed module crops (different frames).
import os, sys, json
import numpy as np, pandas as pd, cv2
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/'); ROOT = os.path.expanduser('~/aicup/shared_data')
OUT = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/sheets/'); os.makedirs(OUT, exist_ok=True)
split = sys.argv[3] if len(sys.argv) > 3 else 'test'
T = pd.read_parquet(D + f'tracks2_{split}.parquet')
if split == 'test':
    sub = json.load(open(D + 'FINAL.json')); polys = lambda k: [o['points'] for o in sub[k]]
else:
    def polys(k):
        d = json.load(open(f'{ROOT}/train/IR/label/{os.path.basename(k)[:-4]}.json', encoding='utf-8'))
        return [x['points'] for x in d['shapes'] if x['label'] in ('solar_panel', 'hotspot') and len(x['points']) >= 2]
T['hot'] = T.label == 'hotspot'
tracks = [int(x) for x in sys.argv[1].split(',')]; name = sys.argv[2]
TW, TH = 480, 384
rows = []
for t in tracks:
    g = T[T.track == t].sort_values('key')
    hot = g[g.hot]; non = g[~g.hot]
    pick = list(hot.iloc[np.linspace(0, len(hot) - 1, min(len(hot), 3)).astype(int)].itertuples())
    if len(non): pick += list(non.iloc[np.linspace(0, len(non) - 1, min(len(non), 3 - len(pick) + 1)).astype(int)].itertuples())
    pick = pick[:3]
    tiles = []
    for n, r in enumerate(pick):
        img = cv2.imread(f'{ROOT}/{r.key}', cv2.IMREAD_GRAYSCALE)
        P = polys(r.key)
        p = np.round(np.asarray(P[r.obj], float)).astype(np.int32)
        if n == 0:
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cv2.polylines(vis, [p], True, (0, 0, 255) if r.hot else (0, 255, 0), 2)
            vis = cv2.resize(vis, (TW, TH))
            cv2.putText(vis, f'{os.path.basename(r.key)[:-4]} track {t} frames {len(g)} hot {len(hot)}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            tiles.append(vis)
        x0, y0 = p.min(0); x1, y1 = p.max(0); mx = int(0.35 * (x1 - x0)) + 3; my = int(0.35 * (y1 - y0)) + 3
        xa, ya, xb, yb = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, img.shape[1]), min(y1 + my, img.shape[0])
        crop = img[ya:yb, xa:xb]
        # contrast stretch inside the crop for visibility (display only)
        fg = crop[crop > 20]
        lo, hi = (np.percentile(fg, 1), np.percentile(fg, 99.9)) if fg.size else (0, 255)
        cs = np.clip((crop.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        cs = cv2.cvtColor(cs, cv2.COLOR_GRAY2BGR)
        s = min(TW / cs.shape[1], TH / cs.shape[0])
        cs = cv2.resize(cs, (max(int(cs.shape[1] * s), 1), max(int(cs.shape[0] * s), 1)), interpolation=cv2.INTER_NEAREST)
        cv2.polylines(cs, [np.round((p - [xa, ya]) * s).astype(np.int32)], True, (0, 0, 255) if r.hot else (0, 255, 0), 1)
        tile = np.zeros((TH, TW, 3), np.uint8); tile[:cs.shape[0], :cs.shape[1]] = cs
        cv2.putText(tile, f'{os.path.basename(r.key)[:-4]} {"HOT" if r.hot else "panel"}', (4, TH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(tile)
    while len(tiles) < 4: tiles.append(np.zeros((TH, TW, 3), np.uint8))
    rows.append(np.hstack(tiles[:4]))
sheet = np.vstack(rows)
cv2.imwrite(OUT + name + '.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(sheet.shape, OUT + name + '.jpg')
