# Contact sheets of the largest gray hot tracks (understanding only; no per-module decisions are taken from them).
import os, sys, json
import numpy as np, pandas as pd, cv2
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/'); ROOT = os.path.expanduser('~/aicup/shared_data')
OUT = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/sheets/'); os.makedirs(OUT, exist_ok=True)
T = pd.read_parquet(D + 'tracks2_test.parquet'); sub = json.load(open(D + 'FINAL.json'))
T['hot'] = T.label == 'hotspot'
tracks = [int(x) for x in sys.argv[1].split(',')]
name = sys.argv[2]
nfr = 6
rows = []
for t in tracks:
    g = T[T.track == t].sort_values('key')
    hot = g[g.hot]; non = g[~g.hot]
    pick = list(hot.iloc[np.linspace(0, len(hot) - 1, min(len(hot), 4)).astype(int)].itertuples()) if len(hot) else []
    pick += list(non.iloc[np.linspace(0, len(non) - 1, min(len(non), nfr - len(pick))).astype(int)].itertuples()) if len(non) else []
    tiles = []
    for r in pick[:nfr]:
        img = cv2.imread(f'{ROOT}/{r.key}', cv2.IMREAD_GRAYSCALE)
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for i, o in enumerate(sub[r.key]):
            p = np.round(np.asarray(o['points'], float)).astype(np.int32)
            if len(p) == 2: p = np.array([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]])
            if o['label'] == 'hotspot': cv2.polylines(vis, [p], True, (0, 165, 255), 1)
        p = np.round(np.asarray(sub[r.key][r.obj]['points'], float)).astype(np.int32)
        cv2.polylines(vis, [p], True, (0, 0, 255) if r.hot else (0, 255, 0), 2)
        cv2.putText(vis, f'{r.key.split("/")[-1][:-4]} t{t} {"HOT" if r.hot else "pan"}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        # zoomed crop
        x0, y0 = p.min(0); x1, y1 = p.max(0); mx = int(0.6 * (x1 - x0)) + 4; my = int(0.6 * (y1 - y0)) + 4
        xa, ya, xb, yb = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, img.shape[1]), min(y1 + my, img.shape[0])
        crop = cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_GRAY2BGR)
        cv2.polylines(crop, [p - [xa, ya]], True, (0, 0, 255) if r.hot else (0, 255, 0), 1)
        s = min(256 / crop.shape[1], 205 / crop.shape[0])
        crop = cv2.resize(crop, (max(int(crop.shape[1] * s), 1), max(int(crop.shape[0] * s), 1)), interpolation=cv2.INTER_NEAREST if s > 2 else cv2.INTER_LINEAR)
        tile = np.zeros((205, 256 + 256, 3), np.uint8)
        tile[:205, :256] = cv2.resize(vis, (256, 205))
        tile[:crop.shape[0], 256:256 + crop.shape[1]] = crop
        tiles.append(tile)
    while len(tiles) < nfr: tiles.append(np.zeros((205, 512, 3), np.uint8))
    rows.append(np.hstack(tiles[:nfr]))
sheet = np.vstack(rows)
cv2.imwrite(OUT + name + '.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(sheet.shape, OUT + name + '.jpg')
