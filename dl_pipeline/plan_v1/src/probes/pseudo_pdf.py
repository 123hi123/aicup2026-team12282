"""Review PDF for the 200 pseudo-colour test IR images (CPU). One page per image:
 ① raw  ② inverted gray  ③ rise channel | ④ detector (OBB hotspot conf)  ⑤ classifier p_anom  ⑥ primary final
 ⑦ probeC final  ⑧ official baseline | crops: classifier input for the 6 most suspicious modules (by OBB).
Output: diagnostics/pseudo_ir_review/pseudo_ir_review_part{1..4}.pdf
"""
import sys, json, os; sys.path.insert(0, "src")
import numpy as np, cv2, pandas as pd, common as C
from shapely.geometry import Polygon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors
from multiprocessing import Pool
plt.rcParams["font.family"] = "Noto Sans CJK TC"
OUT = C.DIAG / "pseudo_ir_review"; PAGES = OUT / "pages"; PAGES.mkdir(parents=True, exist_ok=True)
pal = json.load(open("cache/ir_palette_info.json"))
STEMS = [s for s in C.stems("test") if (pal.get(C.key_of("test", "IR", s)) or {}).get("pseudo")]
cand = pd.read_parquet("test_preds/candidates.parquet"); cand = cand[cand["mod"] == "IR"]
pp = pd.read_parquet("test_preds/crop_cls_probs.parquet"); pp = pp[pp.source == "cand"][["key", "cand_id", "p_anom"]]
cand = cand.merge(pp, on=["key", "cand_id"], how="left").fillna({"p_anom": 0.0})
SUB = {n: json.load(open(f"submissions/{f}")) for n, f in [("primary", "sub_v1_primary.json"), ("probeC", "sub_v1_probeC_irgray_v2.json"), ("baseline", "sub_v0_official_baseline.json")]}
CMAP = matplotlib.colormaps["RdYlGn_r"]; NORM = mcolors.Normalize(0, 1)

def hot_polys(name, key): return [np.asarray(o["points"], float) for o in SUB[name].get(key, []) if o["label"] == "hotspot"]
def draw_scores(base, quads, scores):
    im = (base.astype(np.float32) * 0.55).astype(np.uint8).copy()
    for q, s in sorted(zip(quads, scores), key=lambda t: t[1]):
        c = tuple(int(255 * v) for v in CMAP(NORM(s))[:3]); cv2.polylines(im, [q.astype(np.int32).reshape(-1, 1, 2)], True, c, 3 if s >= 0.5 else 1)
    return im
def draw_hot(raw, polys, color):
    im = raw.copy(); ov = im.copy()
    for q in polys: cv2.fillPoly(ov, [q.astype(np.int32).reshape(-1, 1, 2)], color)
    im = cv2.addWeighted(ov, 0.45, im, 0.55, 0)
    for q in polys: cv2.polylines(im, [q.astype(np.int32).reshape(-1, 1, 2)], True, color, 2)
    return im
def is_in(q, polys):
    P = Polygon(q)
    return any(P.intersection(Polygon(h)).area / max(P.union(Polygon(h)).area, 1e-9) >= 0.5 for h in polys)

def page(i_stem):
    i, s = i_stem; k = C.key_of("test", "IR", s)
    raw = cv2.cvtColor(cv2.imread(str(C.raw_path("test", "IR", s))), cv2.COLOR_BGR2RGB)
    gray = cv2.imread(str(C.CACHE / "ir_gray" / "test" / f"{s}.png"), 0); g3 = np.dstack([gray] * 3)
    rise = cv2.imread(str(C.norm_path("test", "IR", s)))[:, :, 1]
    d = cand[cand.key == k]; quads = [C.poly_from_json(p) for p in d.poly]
    hp, hc, hb = hot_polys("primary", k), hot_polys("probeC", k), hot_polys("baseline", k)
    fig = plt.figure(figsize=(8.27, 11.69)); gs = fig.add_gridspec(5, 6, height_ratios=[1, 1, 1, 0.62, 0.08], hspace=0.28, wspace=0.08, top=0.93, bottom=0.03, left=0.03, right=0.97)
    fig.suptitle(f"{s}（偽彩色 IR，{i + 1}/200）　模組 {len(d)}｜OBB≥0.5：{int((d.f_anom_obb >= 0.5).sum())}｜分類器≥0.5：{int((d.p_anom >= 0.5).sum())}｜熱斑輸出 primary {len(hp)} / probeC {len(hc)} / baseline {len(hb)}", fontsize=10.5)
    panels = [(raw, "① 原始偽彩色"), (g3, "② 前處理：轉回灰階"), (cv2.applyColorMap(rise, cv2.COLORMAP_MAGMA)[:, :, ::-1], "③ 前處理：相對全圖溫升通道"),
              (draw_scores(g3, quads, d.f_anom_obb.values), "④ 偵測器：所有模組框（OBB 熱斑信心）"), (draw_scores(g3, quads, d.p_anom.values), "⑤ 分類器：逐片異常機率"),
              (draw_hot(raw, hp, (255, 40, 40)), f"⑥ 最終裁決 primary（{len(hp)}）"), (draw_hot(raw, hc, (255, 40, 40)), f"⑦ 最終裁決 probeC（{len(hc)}）"),
              (draw_hot(raw, hb, (0, 230, 255)), f"⑧ 參考：官方 baseline（{len(hb)}）")]
    pos = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]
    for (r, c_), (im, t) in zip(pos, panels):
        ax = fig.add_subplot(gs[r, c_ * 2:(c_ + 1) * 2]); ax.imshow(im); ax.set_title(t, fontsize=8.5); ax.axis("off")
    ax = fig.add_subplot(gs[2, 4:6]); ax.axis("off")
    ax.text(0, 0.95, "顏色說明\n④⑤ 框色：綠＝低、黃＝中、紅＝高\n　　（≥0.5 畫粗線）\n⑥⑦ 紅色填色＝輸出為 hotspot\n⑧ 青色填色＝baseline 的 hotspot\n\n下排小圖：偵測器最懷疑的 6 片\n＝分類器實際看到的輸入\n（拉正＋放大到 256×256，灰階通道）\n有/無＝primary、probeC 是否輸出為熱斑", fontsize=7.5, va="top")
    top = d.sort_values("f_anom_obb", ascending=False).head(6)
    for j, r in enumerate(top.itertuples()):
        q = C.poly_from_json(r.poly); cr = C.rectify(g3, q, (256, 256))
        ax = fig.add_subplot(gs[3, j]); ax.imshow(cr); ax.axis("off")
        ax.set_title(f"OBB {r.f_anom_obb:.2f}｜分類 {r.p_anom:.2f}\nprimary:{'有' if is_in(q, hp) else '無'}　probeC:{'有' if is_in(q, hc) else '無'}", fontsize=7)
    cax = fig.add_subplot(gs[4, 1:5]); fig.colorbar(cm.ScalarMappable(NORM, CMAP), cax=cax, orientation="horizontal").ax.tick_params(labelsize=7)
    p = PAGES / f"{i:03d}_{s}.jpg"; fig.savefig(p, dpi=130, pil_kwargs={"quality": 80}); plt.close(fig)
    return dict(i=i, stem=s, modules=len(d), obb=int((d.f_anom_obb >= 0.5).sum()), cls=int((d.p_anom >= 0.5).sum()), primary=len(hp), probeC=len(hc), baseline=len(hb))

def text_page(lines, path, title):
    fig = plt.figure(figsize=(8.27, 11.69)); fig.text(0.06, 0.96, title, fontsize=15, va="top", weight="bold")
    fig.text(0.06, 0.92, "\n".join(lines), fontsize=8.6, va="top", family="Noto Sans CJK TC"); fig.savefig(path, dpi=130, pil_kwargs={"quality": 85}); plt.close(fig)

if __name__ == "__main__":
    with Pool(16) as pool: rows = pool.map(page, list(enumerate(STEMS)))
    from PIL import Image
    intro = ["用途：理解模型在偽彩色熱影像上錯在哪裡，以調整訓練策略。比賽規定提交必須由程式自動產生，",
             "　　　請勿用本文件逐張人工判定答案或修改提交。", "",
             "每頁一張測試集偽彩色 IR（共 200 張），版面：",
             "　① 原始偽彩色影像（相機輸出，Ironbow 色盤）",
             "　② 前處理：依 Ironbow 色盤反推回灰階（越亮越熱）",
             "　③ 前處理：『相對全圖中位數溫升』通道（給偵測器與分類器的三通道之一；疑似把整片暖區當熱斑）",
             "　④ 偵測器：融合 seg/OBB × 5 折 × 翻轉後的『所有模組框』，框色＝OBB 熱斑信心（5 折平均）",
             "　⑤ 分類器：同一批框，框色＝裁切分類器（ConvNeXt + Swin 平均）的異常機率",
             "　⑥ 最終裁決 primary：Stage 5 依權重 seg .08 / OBB .12 / ConvNeXt .16 / Swin .64、門檻 .68 輸出（線上熱斑 0.104）",
             "　⑦ 最終裁決 probeC：偽彩色上 OBB≥0.5 改為熱斑（＋灰階 v2 補救）；目前線上最佳 0.7906（熱斑 0.344）",
             "　⑧ 參考：官方 baseline 的熱斑（非正確答案）",
             "　下排：偵測器最懷疑的 6 片模組，經透視拉正、放大到 256×256 後就是分類器的輸入；",
             "　　　　標示 OBB 分數、分類器機率、primary(P)/probeC(C) 是否輸出熱斑。", "",
             "總計（200 張）：模組 %d｜OBB≥0.5 %d｜分類器≥0.5 %d｜熱斑輸出 primary %d / probeC %d / baseline %d" % tuple(sum(r[k] for r in rows) for k in ("modules", "obb", "cls", "primary", "probeC", "baseline"))]
    for part in range(4):
        sub = rows[part * 50:(part + 1) * 50]
        idx = [f"{'#':>3}  {'image':<9} {'modules':>7} {'OBB>=.5':>7} {'cls>=.5':>7} {'primary':>7} {'probeC':>6} {'baseline':>8}"]
        idx += [f"{r['i'] + 1:>3}  {r['stem']:<9} {r['modules']:>7} {r['obb']:>7} {r['cls']:>7} {r['primary']:>7} {r['probeC']:>6} {r['baseline']:>8}" for r in sub]
        text_page(intro, PAGES / f"_intro_{part}.jpg", f"偽彩色 IR 測試影像判讀資料（第 {part + 1}/4 冊）")
        fig = plt.figure(figsize=(8.27, 11.69)); fig.text(0.06, 0.96, f"本冊索引（第 {part * 50 + 1}～{part * 50 + len(sub)} 張）", fontsize=14, va="top", weight="bold")
        fig.text(0.06, 0.935, "欄位：modules＝候選模組數、OBB>=.5＝偵測器熱斑信心≥0.5 的模組數、cls>=.5＝分類器≥0.5 的模組數、primary/probeC/baseline＝各版本輸出的熱斑數", fontsize=7.5, va="top")
        fig.text(0.06, 0.91, "\n".join(idx), fontsize=7.6, va="top", family="monospace"); fig.savefig(PAGES / f"_index_{part}.jpg", dpi=130, pil_kwargs={"quality": 85}); plt.close(fig)
        files = [PAGES / f"_intro_{part}.jpg", PAGES / f"_index_{part}.jpg"] + [PAGES / f"{r['i']:03d}_{r['stem']}.jpg" for r in sub]
        ims = [Image.open(f).convert("RGB") for f in files]
        out = OUT / f"pseudo_ir_review_part{part + 1}.pdf"; ims[0].save(out, save_all=True, append_images=ims[1:], resolution=130, quality=80)
        print(out, round(out.stat().st_size / 1e6, 1), "MB")
