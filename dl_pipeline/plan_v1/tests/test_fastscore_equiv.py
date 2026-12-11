"""Check fastscore == work/score.py on perturbed GT (random drops, jitter, merges, duplicates)."""
import sys, random, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import common as C, fastscore as F
import score as S          # work/score.py (reference, passes kit examples)

random.seed(0); np.random.seed(0)
gt = C.load_gt()
keys = random.sample(sorted(gt), 120)
pred = {}
for k in keys:
    objs = []
    for o in gt[k]:
        r = random.random()
        if r < 0.1: continue
        pts = np.asarray(o["points"]) + np.random.normal(0, 3, (len(o["points"]), 2))
        lab = o["label"] if random.random() > 0.05 else "solar_panel"
        objs.append({"label": lab, "points": pts.tolist()})
        if r > 0.95: objs.append({"label": lab, "points": (C.scale_poly(pts, 1.3)).tolist()})
    if len(objs) > 2 and random.random() < 0.3:   # a merged box over two neighbours
        a = np.vstack([objs[0]["points"], objs[1]["points"]])
        objs.append({"label": "solar_panel", "points": C.poly_to_list(C.quad_from_points(a))})
    pred[k] = objs
sub_gt = {k: gt[k] for k in keys}
t = time.time(); ref = S.f1_tiou(pred, sub_gt); t1 = time.time() - t
t = time.time(); new = F.f1_tiou(pred, sub_gt, workers=8); t2 = time.time() - t
ok = True
for c in F.CLASSES:
    a, b = ref["per_class"][c]["F1_c"], new["per_class"][c]["F1_c"]
    print(c, round(a, 6), round(b, 6)); ok &= abs(a - b) < 1e-6
print("ref", t1, "s  fast", t2, "s  EQUIV", "PASS" if ok else "FAIL")
F._selftest()

# ---- brute-force literal transcription of kit §5 with shapely (no spatial index) ----
from shapely.ops import unary_union
def brute(pred, gt):
    tot = {c: [0, 0, 0, 0] for c in F.CLASSES}
    for k in set(pred) | set(gt):
        for c in F.CLASSES:
            G = [C.to_shapely(o["points"]) for o in gt.get(k, []) if o["label"] == c]
            P = [C.to_shapely(o["points"]) for o in pred.get(k, []) if o["label"] == c]
            tot[c][1] += len(G); tot[c][3] += len(P)
            for g in G:
                if g.area <= 0: continue
                ia = [g.intersection(p).area if p.area > 0 else 0 for p in P]
                if not ia or max(ia) <= 0: continue
                j = int(np.argmax(ia)); i = ia[j]
                tot[c][0] += i / (g.area + P[j].area - i) * i / g.area
            sv, asg = [0.0] * len(P), [-1] * len(P)
            for j, p in enumerate(P):
                if p.area <= 0: continue
                ia = [p.intersection(g).area if g.area > 0 else 0 for g in G]
                if not ia or max(ia) <= 0: continue
                gi = int(np.argmax(ia)); i = ia[gi]
                oth = [G[t] for t in range(len(G)) if t != gi and G[t].area > 0]
                o = p.intersection(unary_union(oth).difference(G[gi])).area / p.area if oth else 0
                sv[j] = i / (G[gi].area + p.area - i) * (1 - min(1, o)); asg[j] = gi
            best = {}
            for j in range(len(P)):
                if asg[j] >= 0 and (asg[j] not in best or sv[j] > sv[best[asg[j]]]): best[asg[j]] = j
            tot[c][2] += sum(sv[j] for j in best.values())
    out = {}
    for c in F.CLASSES:
        R = tot[c][0] / tot[c][1] if tot[c][1] else 0; P_ = tot[c][2] / tot[c][3] if tot[c][3] else 0
        out[c] = 2 * R * P_ / (R + P_) if R + P_ > 0 else 0
    return out
b = brute(pred, sub_gt)
ok2 = all(abs(b[c] - new["per_class"][c]["F1_c"]) < 1e-9 for c in F.CLASSES)
print("brute", {c: round(v, 6) for c, v in b.items()}, "FAST==BRUTE", "PASS" if ok2 else "FAIL")
