"""實驗 95：不用訓練集、只用數學轉換（使用者：之前證明訓練集搬不到測試，那就用數學轉換）。
轉換（都不學任何參數，直接對每張彩色測試圖算；調色盤反查灰階，模組拉正 100×60、內框 [3:-3, 5:-5]，同 exp38 / 90）：
  T1 頂帽轉換（white top-hat，15×15 方形 ≈ 1.5 片電池）：只留下比 1.5 片電池小的亮點 → 每片模組 p99.5，和 16 片鄰居比的 robust z。
  T2 RPCA（低秩 + 稀疏，inexact ALM，λ = 1/√max(m,n)）：每張圖把所有模組攤成矩陣（一列一片模組），
     大家共有的樣子 → 低秩；只有自己有的亮點 → 稀疏。每片模組取稀疏部分正值的 p99.5，和鄰居比的 z。
  對照（現有、也不用訓練）：白點 self（v20）、R1 和鄰居比。
判斷：只用 Public 量過真熱斑比例的三批（用 F1 = 2TP/(P+G) 反推）：
  S1 彩色證實新增 128（約 44%）、F84 = v84 補的 120（約 20%）、S2 = v64 恢復的 47（約 10%）。
  好的分數 → 三批的排名中位數要照 S1 > F84 > S2 排，而且差距越大越好（差距 = S1 中位 − S2 中位）。
不建上傳檔；只新增 exp95 程式與 outputs/exp95。"""
import glob, json, os, sys, time
import cv2, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\project\熱斑觀念整理"); import hotspot_rules as R, exp81_common as C81
ns = {}; s44 = open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read()
exec(s44.split("# ---- 比對")[0], ns); iou = ns["iou"]
os.chdir(r"D:\aicup_pv_baseline"); sys.path.insert(0, "tools")
from ir_preprocess_view import is_color, read, estimate_palette, palette_gray
O95 = "outputs/exp95"; os.makedirs(O95, exist_ok=True); FT = O95 + "/colour_transforms.npz"; t0 = time.time()
v46 = json.load(open(r"D:\project\submissions\v46.json", encoding="utf-8")); PJ = lambda o: json.dumps(o["points"])
SE = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

def rpca(M, maxit=100, tol=1e-6):
    m, n = M.shape; lam = 1.0 / np.sqrt(max(m, n)); n2 = np.linalg.norm(M, 2)
    Y = M / max(n2, np.abs(M).max() / lam); mu, rho = 1.25 / n2, 1.5; S = np.zeros_like(M); nm = np.linalg.norm(M)
    for _ in range(maxit):
        U, s, Vt = np.linalg.svd(M - S + Y / mu, full_matrices=False); L = (U * np.maximum(s - 1 / mu, 0)) @ Vt
        T = M - L + Y / mu; S = np.sign(T) * np.maximum(np.abs(T) - lam / mu, 0); Z = M - L - S; Y += mu * Z; mu = min(mu * rho, 1e7)
        if np.linalg.norm(Z) / nm < tol: break
    return L, S

if not os.path.exists(FT):
    paths = sorted(glob.glob("data/test/IR/image/*.jpg")); col = [p for p in paths if is_color(read(p))]; pal = estimate_palette(col)
    acc = {k: [] for k in ("key", "pts", "TH", "RP", "THz", "RPz")}
    for p in col:
        k = "test/IR/image/" + os.path.basename(p); g = np.clip(palette_gray(read(p), pal), 0, 255).astype(np.float32)
        objs = [o for o in v46.get(k, []) if o["label"] in ("solar_panel", "hotspot")]
        if not objs: continue
        cr = [C81.crop(g, o["points"], R._order) for o in objs]; inner = np.array([c[3:-3, 5:-5] for c, _ in cr], np.float32); cents = np.array([ce for _, ce in cr])
        th = np.array([np.percentile(cv2.morphologyEx(c, cv2.MORPH_TOPHAT, SE)[3:-3, 5:-5], 99.5) for c, _ in cr])
        if len(objs) >= 4:
            M = inner.reshape(len(objs), -1).astype(np.float64); M = M - np.median(M); _, S = rpca(M)
            rp = np.percentile(np.maximum(S, 0), 99.5, axis=1); thz, rpz = C81.robust_z(th, cents), C81.robust_z(rp, cents)
        else:
            rp = thz = rpz = np.full(len(objs), np.nan)
        acc["TH"].append(th); acc["RP"].append(rp); acc["THz"].append(thz); acc["RPz"].append(rpz)
        acc["key"] += [k] * len(objs); acc["pts"] += [PJ(o) for o in objs]
    np.savez(FT, **{k: (np.array(v) if k in ("key", "pts") else np.concatenate(v)) for k, v in acc.items()}); print(f"轉換完成 {time.time() - t0:.0f}s", flush=True)
T = dict(np.load(FT)); n = len(T["key"])
E = np.load("outputs/exp20_color.npz"); A = E["A"].astype(bool); SELF = E["F"][:, 0]; assert len(A) == n
C90 = np.load("outputs/exp90/colour_feats.npz"); assert (C90["key"] == T["key"]).all()
idx = {}
for i, k in enumerate(T["key"]): idx.setdefault(k, []).append(i)
S_ = r"D:\project\submissions"
def toset(fa, fb):
    a = json.load(open(os.path.join(S_, fa), encoding="utf-8")); b = json.load(open(os.path.join(S_, fb), encoding="utf-8")); m = np.zeros(n, bool)
    for k in idx:
        for j, o in enumerate(a[k]):
            if o["label"] == "hotspot" and b[k][j]["label"] != "hotspot":
                best = max(((iou(o["points"], json.loads(T["pts"][i])), i) for i in idx[k]), default=(0, -1))
                if best[0] >= 0.5: m[best[1]] = True
    return m
S2 = toset("v64_noR2.json", "v63h_ours_full_protect.json"); F84 = toset("v84_track_fill_clean.json", "v80_v70_plus_v79.json")
SETS = (("S1 證實新增（44%）", A, 0.44), ("F84 v84 補的（20%）", F84, 0.20), ("S2 v64 恢復（10%）", S2, 0.10))
print(f"彩色模組 {n}；" + "、".join(f"{nm} {m.sum()} 個" for nm, m, _ in SETS))
rank = lambda v: np.nan_to_num(v, nan=-1e9).argsort().argsort() / len(v)
SC = {"白點 self（現有）": SELF, "R1 和鄰居比（現有）": C90["O_pz"], "T1 頂帽 原值": T["TH"], "T1 頂帽 和鄰居比": T["THz"],
      "T2 RPCA 稀疏 原值": T["RP"], "T2 RPCA 稀疏 和鄰居比": T["RPz"]}
print(f"\n{'分數':20s} | " + " | ".join(nm for nm, _, _ in SETS) + " | 順序對嗎 | 差距 S1−S2")
out = {}
for nm, s in SC.items():
    r = rank(s); med = [float(np.median(r[m])) for _, m, _ in SETS]; ok = med[0] > med[1] > med[2]
    out[nm] = dict(medians=med, order_ok=bool(ok), gap=med[0] - med[2])
    print(f"{nm:20s} | " + " | ".join(f"{v:.3f}" for v in med) + f" | {'對' if ok else '錯'} | {med[0] - med[2]:+.3f}")
json.dump(out, open(O95 + "/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"完成 {time.time() - t0:.0f}s")
