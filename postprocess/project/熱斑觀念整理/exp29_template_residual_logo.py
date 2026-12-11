"""Experiment 29: healthy-module template residual + small relative-feature classifiers, LOGO on train.

VALIDATION LOCK (written before any result was computed; not to be changed afterwards)
- Data: the same train set as exp26_validate_r45.py: every data/train/IR/label/*.json with >= 4
  solar_panel/hotspot shapes, image read with cv2.IMREAD_GRAYSCALE, groups from data/train_groups.csv.
  Ground truth = shape label; a module counts as predicted hotspot only if the decision is "hotspot"
  ("drop" and "solar_panel" are both non-hotspot). F1 = 2PR/(P+R) with P = TP/max(TP+FP,1),
  R = TP/max(N_hotspot,1), exactly as exp26. TRAIN ONLY, no test images touched.
- Split: leave-one-group-out over all groups present in exp26's pooled set (every module of a group is
  held out together). No random K-fold. Pooled F1 = sum of TP/FP over held-out predictions.
- Baseline: R1+R2+R3+R4+R5 = hotspot_rules.decide(module_scores(...), use_r45=True), recomputed here.
  Must reproduce exp26 pooled F1 0.638 within 0.01, otherwise the script stops.
- Candidates (only these):
  C1 = baseline AND (template-residual neighbour z >= t); t chosen per outer fold by best F1 on the
       training groups only.
  C2 = LogisticRegression (median impute + StandardScaler), C in {0.1,1,10} chosen by inner LOGO on the
       training groups (best inner out-of-fold F1); decision threshold = best F1 on inner OOF probabilities.
  C3 = HistGradientBoostingClassifier(max_depth=2, max_iter=100, lr 0.1), same features, threshold from
       inner LOGO OOF probabilities.
  Features (9): peak_z, self_z, uniform_z, black, bar, res_max, res_z, res_area, res_compact.
  R3 (black > 0.5 -> drop) stays a hard rule for C2/C3 (classifiers only see non-dropped modules).
- Pass rule: pooled LOGO F1 >= baseline + 0.05 AND no group's F1 worse than baseline by > 0.02
  (groups with >= 1 true hotspot) AND caught >= baseline caught - 5 -> PASS. Pooled F1 within
  +-0.01 otherwise -> NO CHANGE if not lower by >0.01, else WORSE.
  Bootstrap: 200 reps, seed 0, resampling images (and separately groups) for the F1 difference vs
  baseline, 2.5-97.5 percentile; if the range includes 0 -> "not distinguishable".
- Reported: how many baseline hotspots each candidate removes and how many of those were true hotspots.

Template residual: per module, the rectified 100x60 crop (inner [3:-3,5:-5]) minus its own median;
template = per-pixel median of its 16 nearest neighbours' crops (same normalisation); residual vs template
and vs 180-degree-rotated template, keep the one with smaller max. res_max = max positive residual,
res_z = robust z of res_max vs 16 neighbours, res_area = fraction of pixels > 0.5*res_max,
res_compact = area / bbox area of the connected blob containing the max.
Run: seed 0, CPU only. Outputs -> D:\\aicup_pv_baseline\\outputs\\exp29\\
"""
import csv, glob, json, os, sys, time
import cv2, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

sys.path.insert(0, r"D:\project\熱斑觀念整理")
import hotspot_rules as R

T0 = time.time()
np.random.seed(0)
os.chdir(r"D:\aicup_pv_baseline")
OUT = r"D:\aicup_pv_baseline\outputs\exp29"
os.makedirs(OUT, exist_ok=True)
FEATS = ["peak_z", "self_z", "uniform_z", "black", "bar", "res_max", "res_z", "res_area", "res_compact"]
K = 16


def crops_of(gray, quads):
    g = gray.astype(np.float32); cs, cents = [], []
    for pts in quads:
        p = np.asarray(pts, np.float32)
        if len(p) == 2:
            (x0, y0), (x1, y1) = p
            p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        q = R._order(p)
        M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [R.W, 0], [R.W, R.H], [0, R.H]]))
        c = cv2.warpPerspective(g, M, (R.W, R.H), flags=cv2.INTER_LINEAR)[3:-3, 5:-5]
        cs.append(c - np.median(c)); cents.append(p.mean(0))
    return np.array(cs), np.array(cents)


def residual_feats(cs, cents):
    n = len(cs); rmax, area, comp, flipped = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for i in range(n):
        d = np.linalg.norm(cents - cents[i], axis=1); d[i] = np.inf
        T = np.median(cs[np.argsort(d)[:min(K, n - 1)]], axis=0)
        r1, r2 = cs[i] - T, cs[i] - T[::-1, ::-1]
        r = r1 if r1.max() <= r2.max() else r2
        flipped[i] = r1.max() > r2.max()
        m = r.max(); rmax[i] = m
        if m <= 0:
            continue
        b = (r > 0.5 * m).astype(np.uint8); area[i] = b.mean()
        _, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
        y, x = np.unravel_index(np.argmax(r), r.shape); k = lab[y, x]
        comp[i] = st[k, cv2.CC_STAT_AREA] / max(st[k, cv2.CC_STAT_WIDTH] * st[k, cv2.CC_STAT_HEIGHT], 1)
    return rmax, R._robust_z(rmax, cents, K), area, comp, flipped


# ---------------- data (same loop as exp26) ----------------
cache = os.path.join(OUT, "features.npz")
grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open("data/train_groups.csv", encoding="utf-8"))}
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); D = {k: z[k] for k in z.files}
else:
    rows = {k: [] for k in ["img", "grp", "y", "base", "drop", "flip"] + FEATS}; ncol = 0; ii = 0
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        stem = os.path.splitext(os.path.basename(lp))[0]; G = grp.get(stem, "?")
        sh = [s for s in json.load(open(lp, encoding="utf-8"))["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        if len(sh) < 4: continue
        buf = np.fromfile(f"data/train/IR/image/{stem}.jpg", np.uint8)
        g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        col = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        ncol += int(np.abs(col.astype(int) - col[..., :1].astype(int)).max() > 10)
        quads = [x["points"] for x in sh]
        s = R.module_scores(g, quads); lab = R.decide(s, use_r45=True)
        cs, cents = crops_of(g, quads); rm, rz, ra, rc, fl = residual_feats(cs, cents)
        for j, x in enumerate(sh):
            rows["img"].append(ii); rows["grp"].append(G); rows["y"].append(x["label"] == "hotspot")
            rows["base"].append(lab[j] == "hotspot"); rows["drop"].append(lab[j] == "drop"); rows["flip"].append(fl[j])
            for f in ["peak_z", "self_z", "uniform_z", "black"]: rows[f].append(float(s[f][j]))
            rows["bar"].append(float(s["bar"][j])); rows["res_max"].append(rm[j]); rows["res_z"].append(rz[j])
            rows["res_area"].append(ra[j]); rows["res_compact"].append(rc[j])
        ii += 1
    D = {k: np.array(v) for k, v in rows.items()}; D["ncolour"] = np.array(ncol)
    np.savez(cache, **D)
print(f"images {D['img'].max()+1}, modules {len(D['y'])}, hotspots {D['y'].sum()}, colour-looking images {int(D['ncolour'])}")
y, img, G = D["y"].astype(bool), D["img"], D["grp"]; X = np.column_stack([D[f] for f in FEATS]).astype(float)
keep = ~D["drop"].astype(bool); base = D["base"].astype(bool)
groups = sorted(set(G))


def f1(pred, m=None):
    m = np.ones(len(y), bool) if m is None else m
    tp = int((pred & y & m).sum()); fp = int((pred & ~y & m).sum()); n = int((y & m).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(n, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9), tp, fp, n


def best_thr(score, yy, mask_pos=None):
    """threshold maximising F1 of (score >= t) on yy (all yy hotspots count as N). mask_pos: extra AND."""
    mp = np.ones(len(yy), bool) if mask_pos is None else mask_pos
    cand = np.unique(np.concatenate([[-np.inf], np.nanquantile(score[mp], np.linspace(0, 1, 201)) if mp.any() else []]))
    best = (-1, -np.inf); n = yy.sum()
    for t in cand:
        p = mp & (np.nan_to_num(score, nan=-np.inf) >= t)
        tp = (p & yy).sum(); fp = (p & ~yy).sum(); pr, rc = tp / max(tp + fp, 1), tp / max(n, 1)
        v = 2 * pr * rc / max(pr + rc, 1e-9)
        if v > best[0]: best = (v, t)
    return best


b_f1 = f1(base)
print(f"baseline pooled F1 {b_f1[0]:.3f} caught {b_f1[1]}/{b_f1[3]} FP {b_f1[2]}")
if abs(b_f1[0] - 0.638) > 0.01:
    print("BASELINE DOES NOT REPRODUCE 0.638 within 0.01 -> stop"); sys.exit(1)

# ---------------- C1 ----------------
c1 = np.zeros(len(y), bool); c1_thr = {}
for g in groups:
    te = G == g; tr = ~te
    _, t = best_thr(D["res_z"][tr], y[tr], base[tr]); c1_thr[g] = t
    c1[te] = base[te] & (np.nan_to_num(D["res_z"][te], nan=-np.inf) >= t)

# ---------------- C2 / C3 ----------------
def make(kind, C=1.0):
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    return HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.1, random_state=0)


def oof(kind, C, idx):
    p = np.full(len(y), np.nan); gg = sorted(set(G[idx]))
    for h in gg:
        te = idx & (G == h); tr = idx & (G != h)
        if y[tr].sum() == 0 or (~y[tr]).sum() == 0: continue
        p[te] = make(kind, C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def run(kind):
    pred = np.zeros(len(y), bool); info = {}
    for g in groups:
        te = (G == g) & keep; tr = (G != g) & keep
        best = None
        for C in ([0.1, 1, 10] if kind == "lr" else [None]):
            p = oof(kind, C, tr); ok = tr & ~np.isnan(p)
            # threshold judged against ALL training-group hotspots (dropped/missing count as misses)
            v, t = best_thr(np.where(ok, p, -np.inf)[(G != g)], y[G != g], ok[G != g])
            if best is None or v > best[0]: best = (v, t, C)
        m = make(kind, best[2]).fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1] >= best[1]
        info[g] = (best[2], round(float(best[1]), 3), round(best[0], 3))
    return pred, info


c2, c2_info = run("lr")
c3, c3_info = run("gb")


# ---------------- report ----------------
def per_img(pred):
    n = img.max() + 1
    return (np.bincount(img, pred & y, n), np.bincount(img, pred & ~y, n), np.bincount(img, y, n))


def f1c(tp, fp, n):
    pr, rc = tp / max(tp + fp, 1), tp / max(n, 1); return 2 * pr * rc / max(pr + rc, 1e-9)


rng = np.random.default_rng(0)
img_grp = np.array([G[img == i][0] for i in range(img.max() + 1)])
BI = [rng.integers(0, len(img_grp), len(img_grp)) for _ in range(200)]
BG = [rng.choice(groups, len(groups)) for _ in range(200)]
Bb = per_img(base)


def boot(pred):
    A = per_img(pred); di, dg = [], []
    for b in BI:
        di.append(f1c(*(a[b].sum() for a in A)) - f1c(*(a[b].sum() for a in Bb)))
    for b in BG:
        sel = np.concatenate([np.where(img_grp == g)[0] for g in b])
        dg.append(f1c(*(a[sel].sum() for a in A)) - f1c(*(a[sel].sum() for a in Bb)))
    return np.percentile(di, [2.5, 97.5]), np.percentile(dg, [2.5, 97.5])


hot_groups = [g for g in groups if (y & (G == g)).any()]
lines = []; res = {}
for name, pred in (("baseline", base), ("C1", c1), ("C2", c2), ("C3", c3)):
    F, tp, fp, n = f1(pred); pg = {g: f1(pred, G == g)[0] for g in hot_groups}
    res[name] = (F, tp, fp, pg)
    rem = base & ~pred; add = pred & ~base
    s = f"{name:8s} F1 {F:.3f} caught {tp}/{n} FP {fp} | " + " ".join(f"{g} {pg[g]:.3f}" for g in hot_groups)
    if name != "baseline":
        bi, bg = boot(pred); bF, btp = res["baseline"][0], res["baseline"][1]
        worst = min(pg[g] - res["baseline"][3][g] for g in hot_groups)
        if F >= bF + 0.05 and worst >= -0.02 and tp >= btp - 5: verdict = "PASS"
        elif F < bF - 0.01: verdict = "WORSE"
        else: verdict = "NO CHANGE"
        nd = "not distinguishable" if bi[0] <= 0 <= bi[1] else "distinguishable"
        s += (f"\n         dF1 {F-bF:+.3f} img-boot [{bi[0]:+.3f},{bi[1]:+.3f}] ({nd}) grp-boot [{bg[0]:+.3f},{bg[1]:+.3f}]"
              f" worst-group d {worst:+.3f} -> {verdict}\n         removes {rem.sum()} baseline hotspots ({(rem & y).sum()} true),"
              f" adds {add.sum()} ({(add & y).sum()} true)")
    lines.append(s)
lines.append(f"C1 thresholds per held-out group: { {g: round(float(t), 2) for g, t in c1_thr.items()} }")
lines.append(f"C2 (C, thr, innerF1) per fold: {c2_info}")
lines.append(f"C3 (thr, innerF1) per fold: { {g: v[1:] for g, v in c3_info.items()} }")
lr = make("lr", 1.0).fit(X[keep], y[keep]); coef = lr[-1].coef_[0]
lines.append("LR coef (C=1, all train, standardised): " + ", ".join(f"{f} {c:+.2f}" for f, c in sorted(zip(FEATS, coef), key=lambda t: -abs(t[1]))))
gb = make("gb").fit(X[keep], y[keep])
pi = permutation_importance(gb, X[keep], y[keep], scoring="average_precision", n_repeats=5, random_state=0)
lines.append("GB permutation importance (in-sample AP drop): " + ", ".join(f"{f} {v:.3f}" for f, v in sorted(zip(FEATS, pi.importances_mean), key=lambda t: -t[1])))
lines.append(f"flip chosen (residual vs 180-rotated template smaller): {D['flip'].mean():.1%} of modules; among true hotspots {D['flip'][y].mean():.1%}")
lines.append(f"res_z: true hotspots median {np.nanmedian(D['res_z'][y]):.2f}, baseline FP median {np.nanmedian(D['res_z'][base & ~y]):.2f}, baseline TP median {np.nanmedian(D['res_z'][base & y]):.2f}")
lines.append(f"run time {time.time()-T0:.0f}s, CPU only, seed 0")
txt = "\n".join(lines); print(txt)
open(os.path.join(OUT, "exp29_report.txt"), "w", encoding="utf-8").write(txt)
