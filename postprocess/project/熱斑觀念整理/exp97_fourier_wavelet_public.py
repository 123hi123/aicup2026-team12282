"""實驗 97：使用者：傅立葉轉換和小波轉換都可以用，這是我找到的數學轉換公式 → 用 Public 量過的 4 批來檢查。
4 批（用 F1 = 2TP/(P+G) 反推的真熱斑比例）：S1 彩色證實新增 0.44、D83 = v83 降掉的 123 個 0.50、F84 = v84 補的 120 個 0.20、S2 = v64 恢復的 47 個 0.10。
分數（都是快取，不用訓練）：
  傅立葉頻段（實驗 68，彩色）：和鄰居比 R1、自己比 SELF、條狀 STRIPE，在 原圖 O / 低 L / 中 M / 高 H 頻段；相位對稱 ZE。
  小波（實驗 81，à trous）：ATW1–4 各尺度和鄰居比的 z、ATWC、LoG；傅立葉帶阻殘差 FOUR。
  對照：RPCA（實驗 95）、白點、頂帽。
做法（同實驗 95b，計算前固定）：p = sigmoid(a + b × 排名百分位)，找 a、b 讓 4 批平均 p 最接近 0.44 / 0.50 / 0.20 / 0.10；
  誤差（4 批的均方根）越小 = 越能解釋 Public；再看兩個分數的排名平均。
  用誤差最小、而且 b > 0 的分數，在候選池（v80 不是熱斑、兩套框都不均勻、不在 4 批裡）挑前 200，預測真熱斑比例。
只新增 exp97 程式與 outputs/exp97。"""
import glob, json, os, sys, time, itertools
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp95_math_transforms_public.py", encoding="utf-8").read()
exec(src.split('print(f"\\n{\'分數')[0])          # T、A、S2、F84、idx、iou、n、rank、toset、R
D83 = toset("v80_v70_plus_v79.json", "v83_track_demote_clean.json")
O97 = "outputs/exp97"; os.makedirs(O97, exist_ok=True)
F68 = np.load("outputs/exp68/feat_colour.npz"); W81 = np.load("outputs/exp81/real_colour.npz"); NM = C81.NAMES
assert len(F68["R1_O"]) == n and len(W81["z"]) == n
UZ = np.load("outputs/exp95/uniform_v46.npy")
SUB = r"D:\project\submissions"; v80 = json.load(open(os.path.join(SUB, "v80_v70_plus_v79.json"), encoding="utf-8"))
FM = O97 + "/map_v80.json"
if not os.path.exists(FM):
    m2b = {}
    for k in idx:
        for i in idx[k]:
            best = max(((iou(json.loads(T["pts"][i]), b["points"]), j) for j, b in enumerate(v80[k]) if b["label"] in ("solar_panel", "hotspot")), default=(0, -1))
            if best[0] >= 0.5: m2b[int(i)] = [k, best[1]]
    from ir_preprocess_view import estimate_palette, palette_gray
    pal = estimate_palette([p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]); uz80 = {}
    for k in sorted(idx):
        ix = [j for j, o in enumerate(v80[k]) if o["label"] in ("solar_panel", "hotspot")]
        if len(ix) < 4: continue
        s = R.module_scores(np.clip(palette_gray(read(os.path.join("data", *k.split("/"))), pal), 0, 255).astype(np.uint8), [v80[k][j]["points"] for j in ix])
        for jj, j in enumerate(ix): uz80[f"{k}|{j}"] = float(s["uniform_z"][jj])
    json.dump(dict(m2b=m2b, uz80=uz80), open(FM, "w", encoding="utf-8"))
MP = json.load(open(FM, encoding="utf-8")); m2b = {int(i): tuple(v) for i, v in MP["m2b"].items()}; uz80 = MP["uz80"]
hot = np.array([i in m2b and v80[m2b[i][0]][m2b[i][1]]["label"] == "hotspot" for i in range(n)])
uni80 = np.array([not (uz80.get(f"{m2b[i][0]}|{m2b[i][1]}", -9) >= 0.64) if i in m2b else True for i in range(n)])
pool = np.array([i in m2b for i in range(n)]) & ~hot & ~(UZ < 0.64) & ~uni80 & ~A & ~S2 & ~F84 & ~D83
SC = {}
for b in "OLMH":
    for f in ("R1", "SELF", "STRIPE"): SC[f"傅立葉 {f} {b}"] = F68[f"{f}_{b}"]
SC["相位對稱 ZE O"] = F68["ZE_O"]
for nm in ("ATW1", "ATW2", "ATW3", "ATW4", "ATWC", "LOG", "FOUR"): SC[f"小波 {nm}" if nm != "FOUR" else "傅立葉帶阻殘差"] = W81["z"][:, NM.index(nm)]
SC["RPCA（實驗 95）"] = T["RPz"]; SC["頂帽（實驗 95）"] = T["THz"]; SC["白點 self"] = np.load("outputs/exp20_color.npz")["F"][:, 0]
SETS = [(A, 0.44), (D83, 0.50), (F84, 0.20), (S2, 0.10)]
sig = lambda x: 1 / (1 + np.exp(-x)); AS, BS = np.linspace(-6, 2, 81), np.linspace(-4, 10, 71)
def fit(s):
    r = rank(s); best = (9, 0, 0)
    for a in AS:
        P = sig(a + BS[:, None] * r[None, :]); m = np.stack([P[:, M].mean(1) for M, _ in SETS], 1)
        e = np.sqrt(((m - [t for _, t in SETS]) ** 2).mean(1)); j = int(e.argmin())
        if e[j] < best[0]: best = (float(e[j]), float(a), float(BS[j]))
    e, a, b = best; p = sig(a + b * r); top = np.where(pool)[0][np.argsort(-r[pool])][:200]
    return dict(err=e, b=b, pred=[float(p[M].mean()) for M, _ in SETS], p200=float(p[top].mean()))
print(f"4 批：S1 {A.sum()}、D83 {D83.sum()}、F84 {F84.sum()}、S2 {S2.sum()}；候選池 {pool.sum()}")
res = {nm: fit(s) for nm, s in SC.items()}
best1 = sorted(res, key=lambda k: res[k]["err"])[:6]
for a_, b_ in itertools.combinations(best1, 2):
    res[f"{a_} + {b_}"] = fit(rank(SC[a_]) + rank(SC[b_]))
print(f"\n{'分數':30s} | 預測 S1 / D83 / F84 / S2（目標 0.44 / 0.50 / 0.20 / 0.10）| 誤差 | b | 候選池前 200 預測")
for nm in sorted(res, key=lambda k: res[k]["err"])[:20]:
    v = res[nm]; print(f"{nm:30s} | " + " / ".join(f"{x:.2f}" for x in v["pred"]) + f" | {v['err']:.3f} | {v['b']:+.1f} | {v['p200']:.2f}")
json.dump(res, open(O97 + "/fit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"完成 {time.time() - t0:.0f}s")
