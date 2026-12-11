# -*- coding: utf-8 -*-
"""Stage 5c (PLAN.md 四 Stage 5.3 + 五): full diagnostic report of plan_v1.

    python src/stage5_report.py [--workers 12] [--n-worst 50]
    AICUP_SMOKE=1 AICUP_PLAN=$HOME/aicup/plan_v1_smoke_s5 python src/stage5_report.py

Reads diagnostics/stage5_search.json, oof/stage5_{pred,pred_meta,image_stats}_*, test_preds/{candidates,
crop_cls_probs}.parquet, test_preds/stage5_pred_meta_*.parquet, submissions/sub_v1_*.json,
diagnostics/stage5_submit_stats.json, the official-baseline train audit, diagnostics/folds_v1_report.json,
diagnostics/thermal_v2_validation.json (stage1b), cache/ir_palette_info.json, logs/timing.jsonl and
logs/gpu_monitor.csv (current tree + plan_v1 for earlier stages).
Writes diagnostics/v1_full_report.md (zh-TW) answering PLAN.md 五's four questions with numbers,
diagnostics/v1_report_data.json (all numbers behind the report) and diagnostics/worst_cases_vis/ (the n-worst OOF
images by estimated score loss, GT | prediction side by side).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import fastscore  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage5_decide as D  # noqa: E402
import stage5_engine as E  # noqa: E402

REPORT_MD = common.DIAG / "v1_full_report.md"
REPORT_DATA = common.DIAG / "v1_report_data.json"
VIS_DIR = common.DIAG / "worst_cases_vis"
SEARCH_JSON = common.DIAG / "stage5_search.json"
SUBMIT_JSON = common.DIAG / "stage5_submit_stats.json"
VARIANTS = ("primary", "conservative", "cliff_safe")
COLORS = {"solar_panel": (40, 200, 60), "crack": (255, 40, 40), "hotspot": (255, 170, 0)}   # RGB
FP_KINDS = {"fp_on_normal_panel", "fp_partial_panel", "fp_background", "fp_wrong_anomaly_class"}


# ----------------------------------------------------------------------------- small helpers
def f4(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def md_table(header, rows) -> str:
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def first_existing(*paths):
    for p in paths:
        if p is not None and Path(p).exists():
            return Path(p)
    return None


def main_or_local(rel: str):
    """Prefer the current tree, fall back to plan_v1 (smoke trees lack the Stage 0/1 artefacts)."""
    return first_existing(common.PLAN / rel, common.PLAN_MAIN / rel)


def _pool(workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))


# ----------------------------------------------------------------------------- residual analysis (worker)
def _geoms(objs):
    """Grader-equivalent geometries (common.to_shapely: 2 pts -> box, invalid -> buffer(0)) + areas."""
    import shapely
    G = np.empty(len(objs), dtype=object)
    G[:] = [common.to_shapely(o["points"]) for o in objs]
    return G, (shapely.area(G) if len(G) else np.zeros(0))


def residual_job(args):
    """Per-image localisation residual taxonomy (recall side per GT, precision side per prediction)."""
    import shapely
    key, preds, gt = args
    split, mod, stem = common.parse_key(key)
    mask = common.load_mask(split, mod, stem)
    small_side = 60.0 if mod == "EO" else 30.0
    dense = len(gt) >= 40
    out_g, out_p = [], []
    for c in fastscore.CLASSES:
        gs = [o for o in gt if o["label"] == c]
        ps = [o for o in preds if o["label"] == c]
        other_p = [o for o in preds if o["label"] != c]
        other_g = [o for o in gt if o["label"] != c]
        G, ga = _geoms(gs)
        P, pa = _geoms(ps)
        if len(gs) and len(ps):
            I = shapely.area(shapely.intersection(G[:, None], P[None, :]))
        else:
            I = np.zeros((len(gs), len(ps)))
        OP, opa = _geoms(other_p)
        # ---- recall side
        for i, g in enumerate(gs):
            q = np.asarray(g["points"], dtype=np.float64)
            q = q if len(q) == 4 else common.quad_from_points(q) if len(q) > 2 else np.array(
                [q[0], [q[1][0], q[0][1]], q[1], [q[0][0], q[1][1]]])
            L, S = D._sides(q)
            small = dense or S < small_side
            row = I[i] if len(ps) else np.zeros(0)
            if len(row) == 0 or row.max() <= 0:
                cat = "missed_dense_small" if small else "missed_large"
                if len(other_p):
                    io = shapely.area(shapely.intersection(G[i], OP))
                    iou_o = io / np.maximum(ga[i] + opa - io, 1e-9)
                    if iou_o.max() >= 0.5:
                        cat = "wrong_class"
                out_g.append((mod, c, cat, 1.0))
                continue
            j = int(np.argmax(row))
            inter = row[j]
            iou = inter / max(ga[i] + pa[j] - inter, 1e-9)
            r = iou * inter / max(ga[i], 1e-9)
            others = I[:, j].copy()
            others[i] = 0
            merged = bool(((others / np.maximum(ga, 1e-9)) > 0.5).any())
            n_cover = int(((row / max(ga[i], 1e-9)) > 0.2).sum())
            if merged:
                cat = "merged"
            elif n_cover >= 2:
                cat = "over_split"
            elif iou < 0.5:
                cat = "poor_overlap"
            else:
                cat = "corner_offset"
            out_g.append((mod, c, cat + ("_dense" if small and cat != "corner_offset" else ""), 1.0 - r))
        # ---- precision side (fastscore semantics for s and duplicates)
        if not ps:
            continue
        s_val, assigned = np.zeros(len(ps)), np.full(len(ps), -1)
        for j in range(len(ps)):
            col = I[:, j] if len(gs) else np.zeros(0)
            if len(col) == 0 or col.max() <= 0:
                continue
            i = int(np.argmax(col))
            iou = col[i] / max(ga[i] + pa[j] - col[i], 1e-9)
            oth = [G[k] for k in np.flatnonzero(col > 0) if k != i]
            o = 0.0
            if oth:
                Gu = shapely.union_all(np.array(oth, dtype=object)).difference(G[i])
                o = min(1.0, max(0.0, shapely.area(shapely.intersection(P[j], Gu)) / max(pa[j], 1e-9)))
            s_val[j], assigned[j] = iou * (1 - o), i
            if o > 0.2:
                assigned[j] = -2 - i                       # mark "covers other GTs"
        keep = {}
        for j in range(len(ps)):
            i = assigned[j] if assigned[j] >= 0 else (-assigned[j] - 2 if assigned[j] <= -2 else -1)
            if i < 0:
                continue
            if i not in keep or s_val[j] > s_val[keep[i]]:
                keep[i] = j
        kept = set(keep.values())
        for j, p in enumerate(ps):
            if assigned[j] == -1:
                q = np.asarray(p["points"], dtype=np.float64)
                mf = _mask_frac(q, mask)
                cat = "fp_background_black" if mf < 0.5 else "fp_foreground"
                if len(other_g):
                    OG, oga = _geoms(other_g)
                    io = shapely.area(shapely.intersection(P[j], OG))
                    if (io / np.maximum(pa[j] + oga - io, 1e-9)).max() >= 0.5:
                        cat = "fp_wrong_class"
                out_p.append((mod, c, cat, 1.0))
            elif j not in kept:
                out_p.append((mod, c, "duplicate", 1.0))
            elif assigned[j] <= -2:
                out_p.append((mod, c, "merged_over_gts", 1.0 - s_val[j]))
            else:
                out_p.append((mod, c, "offset", 1.0 - s_val[j]))
    # label-free quality: IoU(union of predicted quads, non-black mask)  (mask == GT union physically)
    can = np.zeros(mask.shape, dtype=np.uint8)
    for o in preds:
        D._fill(can, np.asarray(o["points"], dtype=np.float64), 1)
    u = can > 0
    inter, uni = float((u & mask).sum()), float((u | mask).sum())
    return key, out_g, out_p, (inter / uni if uni else 1.0)


def _mask_frac(q, mask) -> float:
    H, W = mask.shape
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    can = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    D._fill(can, q, 1, x0, y0)
    n = can.sum()
    return float((mask[y0:y1, x0:x1] & (can > 0)).sum() / n) if n else 0.0


def mask_iou_job(args):
    key, preds = args
    split, mod, stem = common.parse_key(key)
    mask = common.load_mask(split, mod, stem)
    can = np.zeros(mask.shape, dtype=np.uint8)
    for o in preds:
        D._fill(can, np.asarray(o["points"], dtype=np.float64), 1)
    u = can > 0
    uni = float((u | mask).sum())
    return key, (float((u & mask).sum()) / uni if uni else 1.0)


# ----------------------------------------------------------------------------- visualisation (worker)
def _font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Light.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def vis_job(args):
    import cv2
    from PIL import Image, ImageDraw
    rank, key, preds, gt, info, out_path = args
    split, mod, stem = common.parse_key(key)
    img = common.read_rgb(common.raw_path(split, mod, stem))
    scale = 1280.0 / img.shape[1]
    img = cv2.resize(img, (int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    panels = []
    for title, objs in (("GT", gt), ("V1 primary", preds)):
        im = img.copy()
        for o in objs:
            q = np.round(np.asarray(o["points"], dtype=np.float64) * scale).astype(np.int32).reshape(-1, 1, 2)
            th = 3 if o["label"] != "solar_panel" else 1
            cv2.polylines(im, [q], True, COLORS.get(o["label"], (255, 255, 255)), th, cv2.LINE_AA)
        panels.append((title, im))
    W = sum(p[1].shape[1] for p in panels) + 10
    H = panels[0][1].shape[0]
    head, foot = 56, 28 + 22 * max(1, min(8, info["n_lines"]))
    canvas = Image.new("RGB", (W, H + head + foot), (20, 20, 20))
    x = 0
    for _, im in panels:
        canvas.paste(Image.fromarray(im), (x, head))
        x += im.shape[1] + 10
    d = ImageDraw.Draw(canvas)
    f1, f2 = _font(20), _font(16)
    d.text((8, 4), f"#{rank:02d} {key}  group {info['group']}  fold {info['fold']}  est. loss {info['loss']:.5f}",
           fill=(255, 255, 255), font=f1)
    d.text((8, 30), "left: GT   right: V1 primary   " + "  ".join(
        f"{c} F1={info['f1'].get(c, '-')} (gt {info['ng'][c]}, pred {info['np'][c]})" for c in fastscore.CLASSES
        if info['ng'][c] or info['np'][c]), fill=(200, 200, 200), font=f2)
    y = head + H + 6
    for ln in info["lines"][:8]:
        d.text((8, y), ln, fill=(230, 230, 230), font=f2)
        y += 22
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)
    return str(out_path)


# ----------------------------------------------------------------------------- sections
def load_inputs():
    if not SEARCH_JSON.exists():
        raise SystemExit(f"{SEARCH_JSON} missing - run stage5_search.py first")
    S = common.read_json(SEARCH_JSON)
    sub = common.read_json(SUBMIT_JSON) if SUBMIT_JSON.exists() else None
    audit_p = main_or_local("diagnostics/official_baseline_train_audit.json")
    folds_p = main_or_local("diagnostics/folds_v1_report.json")
    return S, sub, (common.read_json(audit_p) if audit_p else None), (common.read_json(folds_p) if folds_p else None)


def load_thermal_v2_validation():
    p = main_or_local("diagnostics/thermal_v2_validation.json")
    return common.read_json(p) if p else None


# ----------------------------------------------------------------------------- 末端亮點 v2 / fusion / rescue section
TV_SCORES = (("v1_zglob", "v1（全圖 P99.5 z）"), ("v2_dself", "Δself"), ("v2_zknn", "kNN z"),
             ("v2_score", "v2_score"), ("v2_score_oof", "v2_score（fold-honest ECDF）"))


def _rare_names(d: dict) -> list:
    return [n for n in d if n != "all_hotspot"]


def _setting_str(st) -> str:
    if not st:
        return "關"
    rk = st["v2_rank_max"]
    return (f"u_zknn≥{st['v2_u_zknn_min']}、u_dself≥{st['v2_u_dself_min']}、圖內排名≤{rk if rk else '∞'}、"
            f"融合機率≥{st['v2_min_anom']}")


def v2_section(S: dict, sub: dict | None, tv: dict | None) -> list:
    """Markdown lines: thermal_v2 validation summary, anomaly-fusion weights, v2 rescue effect (PLAN 策略 1.2/3/5.4)."""
    L = []
    w = L.append
    w("## 2A. 末端亮點 v2、異常分數融合與 v2 救援（策略 1.2 / 3 / 5.4）")
    w("")
    # ---- validation summary
    w("### 2A.1 thermal_v2 驗證摘要（`diagnostics/thermal_v2_validation.json`，訓練集全部 IR GT 模組，與模型無關）")
    w("")
    if not tv:
        w("（找不到 thermal_v2_validation.json：先跑 `src/stage1b_thermal_v2.py`。）")
        w("")
    else:
        v = tv.get("validate") or {}
        nm = v.get("n_modules") or {}
        w(f"IR 模組 {nm.get('IR')}（hotspot {nm.get('IR_hotspot')}、panel {nm.get('IR_panel')}）、IR 影像 {nm.get('IR_images')}。"
          "`v2_score` = mean(ECDF(Δself), ECDF(kNN z)) + 0.5·飽和比（ECDF = 全訓練 GT、無標籤）。")
        w("")
        auc, tk, fpr, red = (v.get(k) or {} for k in ("auc_overall", "topk", "fp_at_recall", "fp_reduction_vs_v1"))
        rows = []
        for k, nmx in TV_SCORES:
            if k not in auc:
                continue
            t = tk.get(k) or {}
            rows.append([nmx, f4(auc.get(k)), f4((t.get("ALL") or {}).get("exact"), 3),
                         f4((t.get("G02") or {}).get("exact"), 3), (fpr.get(k) or {}).get("0.9", "–"),
                         pct((red.get(k) or {}).get("0.9"))])
        w(md_table(["分數", "AUC（hotspot vs panel）", "exact top-k（全部）", "exact top-k（G02）", "FP@recall 0.9",
                    "FP 變化 vs v1 @0.9"], rows))
        w("")
        pg = v.get("auc_per_group") or {}
        if pg:
            w(md_table(["group", "模組", "hotspot", "v1", "Δself", "kNN z", "v2_score"],
                       [[g, d.get("n"), d.get("n_hot"), f4(d.get("v1_zglob")), f4(d.get("v2_dself")),
                         f4(d.get("v2_zknn")), f4(d.get("v2_score"))] for g, d in sorted(pg.items())]))
            w("")
            w("Δself 單獨在 G04 崩（整片模組升溫），kNN z 在 G04 近 1.0 → 救援規則兩者都看（各自門檻可為 0）。")
            w("")
        rt = tv.get("roundtrip") or {}
        if rt:
            ra, rk_, ft = rt.get("auc") or {}, rt.get("topk_exact") or {}, rt.get("fixed_threshold_transfer") or {}
            rows = [[k, f4((ra.get(k) or {}).get("orig")), f4((ra.get(k) or {}).get("rt")),
                     f4((rk_.get(k) or {}).get("orig"), 3), f4((rk_.get(k) or {}).get("rt"), 3),
                     f4((rk_.get(k) or {}).get("rt_G02"), 3),
                     f"{f4((ft.get(k) or {}).get('orig_recall'), 2)} → {f4((ft.get(k) or {}).get('rt_recall'), 3)}"]
                    for k in ("v1_zglob", "v2_dself", "v2_zknn", "v2_score") if k in ra]
            w("**偽彩色往返模擬（train 灰階 → ironbow + AGC 截頂 + JPEG → 反演）= 測試集 200 張偽彩色 IR 的風險**")
            w("")
            w(md_table(["分數", "AUC 原始", "AUC 往返", "top-k 原始", "top-k 往返", "top-k 往返 G02",
                        "灰階定的門檻直接套用：recall 原始 → 往返"], rows))
            w("")
            sh = ((rt.get("shift") or {}).get("v2_dself") or {}).get("panel") or {}
            sc = rt.get("saturation_calibration") or {}
            w(f"往返後 panel 的 Δself 中位數 ×{f4(sh.get('median_ratio_rt/orig'), 2)}；hotspot 峰值飽和比例 "
              f"{pct(sc.get('rt_hotspot_peak>=254'))}（panel {pct(sc.get('rt_panel_peak>=254'))}）。"
              "→ **絕對灰階門檻不可轉移**；Stage 5 的 v2 救援門檻一律是「該影像所屬 IR 域」的 ECDF 分位數"
              "（灰階：訓練 GT ECDF；偽彩色：往返模擬 GT ECDF），再加圖內排名條件。")
            w("")
        geo = v.get("geometry_by_cause") or {}
        lr = (v.get("low_res_share") or {})
        if geo:
            w(f"**幾何 × 成因混淆（必讀）**：成因與 group 與尺寸完全綁定 {json.dumps(geo.get('cause_x_group'), ensure_ascii=False)}；"
              f"低解析（短邊 < 40px）比例 {json.dumps(geo.get('low_res_share'), ensure_ascii=False)}，全體 {f4(lr.get('overall'), 3)}。"
              "因此 `low_res_flag`／熱區幾何在 train 上等同 group 指示器；Stage 5 的救援**不使用** `low_res_flag` 與幾何特徵，"
              "只用 Δself 與 kNN z 的域內分位數與圖內排名。")
            w("")
    # ---- fusion weights
    fin = S.get("final") or {}
    w("### 2A.2 異常分數 = 分割 + OBB + 兩個融合 v2 特徵之分類器的加權融合（OOF 搜尋，無 z>5 硬覆寫）")
    w("")
    rows = []
    for n in VARIANTS:
        aw = (fin.get(n) or {}).get("anom_weights") or {}
        for m in ("EO", "IR"):
            x = aw.get(m)
            if x is None:
                continue
            if isinstance(x, dict):
                rows.append([n, m, *(f4(x.get(k), 3) for k in ("seg", "obb", "convnext", "swin")),
                             f4(x.get("f_max_anom"), 3) if "f_max_anom" in x else "–", "線性加權"])
            else:                                     # learned: logistic coefficients (raw feature units)
                cf = (((S.get("lr_models") or {}).get(m) or {}).get("anom") or {}).get("coef") or {}
                pa = cf.get("p_anom_f")
                rows.append([n, m, *(f"β {f4(cf.get(k), 2)}" if k in cf else "–" for k in ("f_anom_seg", "f_anom_obb")),
                             *(f"β {f4(cf.get(k, pa), 2)}" if (k in cf or pa is not None) else "–"
                               for k in ("p_cnx_f", "p_swin_f")),
                             f"β {f4(cf.get('f_max_anom'), 2)}" if "f_max_anom" in cf else "–",
                             "logistic（OOF 擬合，另含共識特徵）"])
    if rows:
        w(md_table(["變體", "模態", "w seg", "w obb", "w ConvNeXt", "w Swin", "w max(det)", "形式"], rows))
        w("")
        w("線性加權 = anom_w·[w_cls·p_ConvNeXt + (1−w_cls)·p_Swin] + (1−anom_w)·[w_seg·f_seg + (1−w_seg)·f_obb]，權重在 OOF 上搜尋；"
          "`learned` = 同四個輸入（+ Stage 2 共識特徵）的 logistic，係數為原始特徵單位（v2 特徵刻意不放入，因灰階/偽彩色域不可轉移）。")
        w("")
    ab = {a["id"]: a for a in (S.get("ablation") or [])}
    if "a_equal_anom_fusion" in ab:
        a = ab["a_equal_anom_fusion"]
        w(f"等權融合（各 0.25）消融：總分 {f4(a['objective'])}（Δ {a['delta']:+.4f}），F1 hotspot / crack "
          f"{f4(a['F1_c'].get('hotspot'))} / {f4(a['F1_c'].get('crack'))}。")
        w("")
    # ---- rescue
    rs = S.get("rescue") or {}
    w("### 2A.3 v2 救援（策略 5.4：高信心 v2 訊號保底稀有熱斑召回）")
    w("")
    if not rs or rs.get("skipped"):
        w(f"未執行：{(rs or {}).get('skipped', 'stage5_search 尚未跑 rescue 步驟')}。")
        w("")
        return L
    inp = S.get("inputs") or {}
    w(f"v2 特徵來源 `{inp.get('v2_source')}`（IR 候選覆蓋 {pct(inp.get('v2_coverage_ir'))}；Stage 3 提供 "
      f"{inp.get('v2_from_stage3')} 列、Stage 5 後備計算 {inp.get('v2_from_fallback')} 列），偽彩色參考 ECDF = "
      f"`{inp.get('v2_ref_pseudo')}`。規則：被保留（keep + NMS 後）且未達 t_anom 的 IR 候選，若 "
      "u_zknn、u_dself（域內 ECDF 分位數）皆超過門檻、在圖內 v2 排名前 r、且融合機率 ≥ 下限 → 升為 hotspot。"
      f"格點 {rs.get('n_grid')} 組（IR t_anom = {rs.get('t_anom_IR')}）。")
    w("")
    pr, cl, b = rs.get("primary") or {}, rs.get("cliff") or {}, rs.get("base") or {}
    w(f"- **primary**：{'啟用 ' + _setting_str(pr.get('setting')) if pr.get('enabled') else '不啟用'}"
      f"（規則：OOF 總分與 50% 子集 p10 都要進步；結果：{pr.get('why')}"
      + (f"，Δ總分 {pr['delta_objective']:+.5f}、Δp10 {pr['delta_subset_p10']:+.5f}" if pr.get("enabled") else "")
      + f"；檢查過 {len(pr.get('checked') or [])} 組）。")
    w(f"- **cliff_safe**：一律啟用 {_setting_str(cl.get('setting'))}（在總分損失 ≤ {pct(cl.get('max_rel_loss'))} 內取稀有群配對數最多、"
      f"G05~G12 誤報最少；{'可行' if cl.get('feasible') else '無可行點，取總分最高者'}）。")
    w("")
    eff = dict(rs.get("effect") or {})
    for n in VARIANTS:                                 # final variants (cliff_safe also lowers t_anom)
        e = (fin.get(n) or {}).get("rescue_effect")
        if e:
            eff[f"final_{n}"] = e
    names = {"best": "總分最佳格點（primary 幾何）", "cliff": "cliff 設定（primary 幾何）",
             **{f"final_{n}": f"最終 {n}" for n in VARIANTS}}
    rows = []
    for tag, nmx in names.items():
        e = eff.get(tag)
        if not e:
            continue
        rn = _rare_names(e["gt"])
        rows.append([nmx, _setting_str(e["setting"]), f"{e['delta_objective']:+.5f}", f"{e['delta_F1_hotspot']:+.4f}",
                     e["n_rescued"], e["rescued_tp"], e["rescued_fp"], e["fp_G05_G12"],
                     " / ".join(f"{e['gt'][n]['recovered']}" for n in rn), e["rare_recovered"]])
    if rows:
        rn = _rare_names(next(iter(eff.values()))["gt"])
        w(md_table(["設定", "門檻", "Δ總分", "ΔF1 hotspot", "救援數", "TP(IoU≥0.5)", "FP", "其中 G05~G12 FP",
                    "救回稀有 GT（" + " / ".join(rn) + "）", "救回稀有 GT 合計"], rows))
        w("")
        e = eff.get("final_cliff_safe") or eff.get("cliff") or eff.get("best")
        w(md_table(["GT 群", "GT 數", "配對（無救援）", "配對（cliff_safe 救援）", "救回", "失去"],
                   [[n, d["n_gt"], d["matched_off"], d["matched_on"], d["recovered"], d["lost"]]
                    for n, d in e["gt"].items()]))
        w("")
        w(f"無救援時：稀有群配對 {b.get('rare_matched')}、G05~G12 hotspot 預測 {b.get('fp_G05_G12')}；"
          f"救援 FP 依 group：{json.dumps(e.get('fp_by_group'), ensure_ascii=False)}；TP 依成因：{json.dumps(e.get('tp_by_cause'), ensure_ascii=False)}。"
          "（稀有群 crack_2 / hotspot_2 為同一批實體模組、各 fold 皆有 → OOF 配對偏樂觀。）")
        w("")
    dc = rs.get("gt_domain_check") or {}
    rows = []
    for tag, d in dc.items():
        if not d:
            continue
        for dom, nmx in (("gray", "灰階（OOF 條件）"), ("rt", f"偽彩色往返（{d.get('pseudo_ref')} 參考）"),
                         ("rt_noadapt", "偽彩色往返＋灰階門檻（不做域校正）")):
            x = d.get(dom)
            if not x:
                continue
            rows.append([tag, nmx, pct(x["tpr_hotspot"]),
                         " / ".join(pct(r["tpr"]) for r in x["rare"].values()), x["fp_panel"], pct(x["fpr_panel"]),
                         x["flags_G05_G12"]])
    if rows:
        rn = list(next(d for d in dc.values() if d)["gray"]["rare"])
        w("**域轉移檢查（全部訓練 IR GT 模組；只套規則的 v2 部分，未含融合機率下限 → 上界）**")
        w("")
        w(md_table(["設定", "域", "hotspot 命中率", "稀有群命中率（" + " / ".join(rn) + "）", "panel 誤標數", "panel 誤標率",
                    "G05~G12 誤標"], rows))
        w("")
    if sub:
        rows = []
        for n, d in sub.get("submissions", {}).items():
            r = d.get("v2_rescue") or {}
            for dom in ("gray", "pseudo"):
                x = (r.get("by_domain") or {}).get(dom)
                if x:
                    rows.append([n, "啟用" if r.get("enabled") else "關", dom, x["n_images"], x["n_hotspot"], x["n_rescued"],
                                 x["rescued_per_100_images"], x["n_images_with_rescue"]])
        if rows:
            w("**測試集救援數（依 IR 域）**：偽彩色的每百張救援數若遠高於灰階，代表域轉移出問題。")
            w("")
            w(md_table(["提交", "救援", "IR 域", "影像", "hotspot 輸出", "其中救援", "每百張救援", "有救援的影像"], rows))
            w("")
        cal = sub.get("v2_domain_calibration") or {}
        if cal:
            rows = [[nmx, d.get("n_images", "–"), d["n_cand"], f4(d.get("v2_dself_p50"), 1),
                     *(pct(d.get(f"frac_{c}_ge_{t}")) for c in ("dself", "zknn") for t in (0.98, 0.995))]
                    for k, nmx in (("gray", "灰階 IR（灰階參考）"), ("pseudo", "偽彩色 IR（往返參考）"),
                                   ("pseudo_gray_ref", "偽彩色 IR（灰階參考＝不做域校正）")) if (d := cal.get(k))]
            w("**測試 IR 候選的域校正檢查（無標籤）**：高分位數以上候選比例在兩域應同量級。")
            w("")
            w(md_table(["域", "影像", "候選", "Δself 中位數", "u_dself≥.98", "u_dself≥.995", "u_zknn≥.98",
                        "u_zknn≥.995"], rows))
            w("")
    return L


def per_image_loss(df):
    """Estimated objective loss attributable to each image: 0.7 * mean over used classes of the image's share of
    the class recall + precision deficit (normalised by class totals, so one anomaly weighs ~100 panels) +
    0.3 * mean over causes of the image's share of the per-cause text deficit."""
    tot = {c: (df[f"ng_{c}"].sum(), df[f"np_{c}"].sum()) for c in fastscore.CLASSES}
    used = [c for c in fastscore.CLASSES if tot[c][0] > 0 or tot[c][1] > 0]
    loc = np.zeros(len(df))
    for c in used:
        ng, npd = tot[c]
        rd = (df[f"ng_{c}"] - df[f"sr_{c}"]) / ng if ng else 0.0
        pdf = (df[f"np_{c}"] - df[f"ss_{c}"]) / npd if npd else 0.0
        loc += 0.5 * (rd + pdf) / len(used)
    causes = [c[3:] for c in df.columns if c.startswith("gt_") and df[c].sum() > 0]
    txt = np.zeros(len(df))
    for c in causes:
        txt += (df[f"gt_{c}"] - df[f"tsum_{c}"].fillna(0)) / df[f"gt_{c}"].sum() / max(1, len(causes))
    return 0.7 * loc + 0.3 * txt


def fp_analysis(preds: dict, gt: dict, keys: list) -> dict:
    """Official-baseline FP taxonomy (stage0_official_baseline._anomaly_pred_analysis) on V1 OOF predictions."""
    import stage0_official_baseline as S0
    grp = common.groups()
    rows = S0._anomaly_pred_analysis(preds, gt, keys, grp)
    normal = [r for r in rows if r["group"] in E.NORMAL_GROUPS]
    by = collections.defaultdict(collections.Counter)
    for r in normal:
        by[r["group"]][f"{r['label']}:{r['kind']}"] += 1
    is_fp = lambda r: r["kind"] in FP_KINDS or r["kind"] == "partial_same_class"  # noqa: E731  (== stage 0 audit)
    return {"n_anomaly_preds_G05_G12": len(normal),
            "n_false_positive_G05_G12": sum(is_fp(r) for r in normal),
            "fp_by_label_G05_G12": dict(collections.Counter(r["label"] for r in normal if is_fp(r))),
            "fp_by_group_label": {g: dict(collections.Counter(r["label"] for r in normal if r["group"] == g and is_fp(r)))
                                  for g in E.NORMAL_GROUPS},
            "by_group": {g: dict(v) for g, v in sorted(by.items())},
            "n_images_G05_G12": len({k for k in keys if grp[E.stem_of(k)] in E.NORMAL_GROUPS}),
            "fp_all_groups": sum(r["kind"] in FP_KINDS for r in rows), "n_anomaly_preds_all": len(rows)}


def runtime_section():
    """Wall time and peak GPU memory per stage from timing.jsonl (+ gpu_monitor.csv windows)."""
    recs, seen = [], set()
    for d in dict.fromkeys([common.LOGS, common.PLAN_MAIN / "logs"]):
        p = Path(d) / "timing.jsonl"
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            k = (r.get("name"), r.get("end"))
            if k in seen:
                continue
            seen.add(k)
            recs.append(r)
    gpu = []
    for d in dict.fromkeys([common.LOGS, common.PLAN_MAIN / "logs"]):
        p = Path(d) / "gpu_monitor.csv"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        t = datetime.strptime(row["timestamp"].strip()[:19], "%Y/%m/%d %H:%M:%S").timestamp()
                        gpu.append((t, float(row["mem_used_mib"]), float(row.get("util_gpu_pct") or 0),
                                    float(row.get("temp_c") or 0), float(row.get("power_w") or 0)))
                    except (KeyError, ValueError):
                        continue
    gpu.sort()
    gt_ = np.array([g[0] for g in gpu]) if gpu else np.zeros(0)
    stages, spans = {}, collections.defaultdict(list)
    for r in recs:
        m = re.match(r"^(stage\d+)", r.get("name", ""))
        st = m.group(1) if m else r.get("name", "?").split("/")[0].split(".")[0]
        try:
            end = datetime.strptime(r["end"], "%Y-%m-%d %H:%M:%S").timestamp()
        except (KeyError, ValueError):
            end = None
        sec = float(r.get("sec", 0) or 0)
        s = stages.setdefault(st, {"sec": 0.0, "n": 0, "peak_torch_gb": 0.0, "peak_smi_mib": 0.0, "top": []})
        s["n"] += 1
        s["top"].append((sec, r["name"]))
        s["peak_torch_gb"] = max(s["peak_torch_gb"], float(r.get("peak_gpu_gb") or 0))
        if end is not None:
            spans[st].append((end - sec, end))
            if len(gt_):
                lo, hi = np.searchsorted(gt_, end - sec), np.searchsorted(gt_, end, side="right")
                if hi > lo:
                    s["peak_smi_mib"] = max(s["peak_smi_mib"], max(g[1] for g in gpu[lo:hi]))
    for st, iv in spans.items():                  # wall time = union of logged intervals (nested blocks counted once)
        iv.sort()
        tot, cur_s, cur_e = 0.0, None, None
        for a, b in iv:
            if cur_e is None or a > cur_e:
                if cur_e is not None:
                    tot += cur_e - cur_s
                cur_s, cur_e = a, b
            else:
                cur_e = max(cur_e, b)
        if cur_e is not None:
            tot += cur_e - cur_s
        stages[st]["sec"] = tot
    for s in stages.values():
        s["top"] = [f"{n} ({sec:.0f}s)" for sec, n in sorted(s["top"], reverse=True)[:4]]
    summary = {"n_timing_records": len(recs), "n_gpu_samples": len(gpu),
               "gpu_peak_mib_overall": max((g[1] for g in gpu), default=None),
               "gpu_max_temp_c": max((g[3] for g in gpu), default=None),
               "gpu_max_power_w": max((g[4] for g in gpu), default=None)}
    infer = [r for r in recs if re.search(r"infer|predict|test", r.get("name", ""), re.I)]
    summary["inference_blocks"] = [{"name": r["name"], "sec": r["sec"], "peak_gpu_gb": r.get("peak_gpu_gb")}
                                   for r in infer[:30]]
    return stages, summary


def readiness_section(sub_meta, test_cand, test_cls, palette, test_mask_iou, oof_cand, oof_mask_iou, oof_img):
    """Pseudo-label readiness: consensus of kept test predictions (+ OOF calibration of the same signals)."""
    out = {}
    if test_cand is not None and sub_meta is not None and len(sub_meta):
        tc = test_cand.copy()
        for c in ("f_vote", "corner_std"):
            if c not in tc.columns:
                tc[c] = np.nan
        m = sub_meta.merge(tc[["key", "cand_id", "f_vote", "corner_std"]], on=["key", "cand_id"], how="left")
        m["mod"] = m["key"].map(lambda k: common.parse_key(k)[1])
        m["pseudo"] = m["key"].map(lambda k: bool(palette.get(k, {}).get("pseudo", False)))
        m["high"] = (m["f_vote"] >= 0.75) & (m["corner_std"] <= 0.05)
        grp = []
        for (mod, ps), g in m.groupby(["mod", "pseudo"]):
            fv = g["f_vote"].dropna()
            grp.append({"mod": mod, "ir_pseudo_colour": bool(ps), "n_obj": int(len(g)),
                        "f_vote_p10": float(fv.quantile(0.1)) if len(fv) else None,
                        "f_vote_p50": float(fv.median()) if len(fv) else None,
                        "frac_high_consensus": float(g["high"].mean()),
                        "frac_recovered": float((g["kind"] == "rec").mean())})
        out["test_objects"] = grp
        img = m.groupby("key").agg(frac_high=("high", "mean")).reset_index()
        img["mask_iou"] = img["key"].map(test_mask_iou)
        img["mod"] = img["key"].map(lambda k: common.parse_key(k)[1])
        img["pseudo"] = img["key"].map(lambda k: bool(palette.get(k, {}).get("pseudo", False)))
        img["ready"] = (img["frac_high"] >= 0.9) & (img["mask_iou"] >= 0.97)
        out["test_images"] = [{"mod": mod, "ir_pseudo_colour": bool(ps), "n_images": int(len(g)),
                               "mask_iou_p50": float(g["mask_iou"].median()),
                               "mask_iou_p10": float(g["mask_iou"].quantile(0.1)),
                               "n_ready": int(g["ready"].sum()), "frac_ready": float(g["ready"].mean())}
                              for (mod, ps), g in img.groupby(["mod", "pseudo"])]
        if test_cls is not None and {"p_anom_convnext", "p_anom_swin"} <= set(test_cls.columns):
            a = m[m["label"] != "solar_panel"].merge(test_cls[["key", "cand_id", "p_anom_convnext", "p_anom_swin"]],
                                                    on=["key", "cand_id"], how="left")
            dd = (a["p_anom_convnext"] - a["p_anom_swin"]).abs().dropna()
            out["test_anomaly_arch_disagreement"] = {"n": int(len(dd)), "p50": float(dd.median()) if len(dd) else None,
                                                     "p90": float(dd.quantile(0.9)) if len(dd) else None}
    if oof_cand is not None and "gt_iou" in oof_cand.columns:
        c = oof_cand.copy()
        c["ok"] = c["gt_iou"].fillna(0) >= 0.5
        c["bin"] = np.clip((c["f_vote"] * 4).round() / 4, 0, 1)
        out["oof_precision_by_f_vote"] = [{"f_vote": float(b), "n": int(len(g)), "frac_iou50": float(g["ok"].mean())}
                                          for b, g in c.groupby("bin")]
        hc = c[(c["f_vote"] >= 0.75) & (c["corner_std"] <= 0.05)]
        out["oof_high_consensus_precision"] = float(hc["ok"].mean()) if len(hc) else None
    if oof_mask_iou and oof_img is not None:
        d = oof_img.copy()
        d["mask_iou"] = d["key"].map(oof_mask_iou)
        R = d["sr_solar_panel"] / d["ng_solar_panel"].replace(0, np.nan)
        P = d["ss_solar_panel"] / d["np_solar_panel"].replace(0, np.nan)
        d["f1p"] = (2 * R * P / (R + P)).fillna(0)
        ok = d["ng_solar_panel"] > 0
        out["oof_mask_iou_vs_panel_f1_spearman"] = (float(d.loc[ok, ["mask_iou", "f1p"]].corr("spearman").iloc[0, 1])
                                                    if ok.sum() > 5 else None)
        hi = d[ok & (d["mask_iou"] >= 0.97)]
        out["oof_panel_f1_when_mask_iou_ge_097"] = {"n": int(len(hi)), "mean_f1": float(hi["f1p"].mean()) if len(hi) else None,
                                                    "mean_f1_all": float(d.loc[ok, "f1p"].mean())}
    return out


def baseline_fp_by_group_label(bfp: dict) -> dict:
    """{group: {label: n_fp}} from the Stage-0 audit's G05_G12.by_group ('label:kind' counters)."""
    out = {}
    for g, d in ((bfp or {}).get("by_group") or {}).items():
        c = collections.Counter()
        for k, n in d.items():
            lab, kind = k.split(":", 1)
            if kind in FP_KINDS or kind == "partial_same_class":
                c[lab] += int(n)
        out[g] = dict(c)
    return out


# ----------------------------------------------------------------------------- markdown
def build_markdown(S, sub, audit, folds, res_tab, fp, readiness, stages, rt, worst, vis_paths, extra, tv=None) -> str:
    V = S["text_score"]
    fin = S.get("final") or {}
    prim = fin.get("primary", {})
    L = []
    w = L.append
    w("# plan_v1 完整診斷報告（Stage 5：聯合校準、提交與檢討）")
    w("")
    w(f"> 產生時間 {time.strftime('%Y-%m-%d %H:%M:%S')}｜OOF folds {S['folds']}｜OOF 影像 {S['n_keys']} 張｜"
      f"文字評分變體（搜尋目標）`{V}`｜搜尋引擎 `{(S.get('search') or {}).get('engine', '–')}`")
    ts = S.get("text_settings") or {}
    if ts:
        s4 = ts.get("stage4") or {}
        w(">")
        w(f"> F1_TEXT 評分設定（與 Stage 4 相同）：`exact`=S（隱藏參考句=訓練句）、`robust`=S_loo（去掉最近參考句）、"
          f"`sub`=每群隨機半數成員為參考（{ts.get('sub_draws')} 次抽樣，frac {ts.get('sub_frac')}，seed {ts.get('seed')}）、"
          f"`blend`=λ·S+(1−λ)·S_loo（λ={ts.get('blend_lam')}，來源：{ts.get('blend_lam_source')}）、"
          f"`mean3`=exact/sub/robust 三者 F1_TEXT 平均（Stage 4 準則 `{s4.get('criterion')}`）。"
          f"決策函數內的 MBR 選句使用 Stage 4 的 λ={(ts.get('mbr_in_decide') or {}).get('blend')}"
          f"、成因權重={'有' if (ts.get('mbr_in_decide') or {}).get('cause_weights') else '無'}。")
    w(">")
    w("> 評分：PLAN.md 寫以 `work/score.py` 搜尋；實作改用 `fastscore`（與平台相同之 shapely 精確語意，逐圖充分統計可快取），"
      "因 `work/score.py` 在合併框上會略為高估 precision。最終參數另以 fastscore + reasonbank 獨立重算驗證（差 ≤ 1e-9）。")
    if S.get("smoke"):
        w("")
        if (common.DIAG / "stage2_report.json").exists() and (common.DIAG / "stage3_report.json").exists():
            # integrated run_v1.sh smoke: real (tiny) upstream models instead of the stage-5 fakes
            w("> ⚠️ **SMOKE 模式**：上游為 `run_v1.sh --smoke` 之真實但極小的模型（每折約 40 張影像、偵測器／分類器 1 epoch、"
              "VLM 3 步、僅 fold 0/1），**所有分數僅驗證端到端流程與資料契約正確性，不代表模型表現**。")
        else:
            w("> ⚠️ **SMOKE 模式**：本報告使用 `stage5_smoke_fake.py` 由 GT 合成之假 OOF / 測試表（抖動、重複、合併、黑底幻覺、"
              "漏檢、雜訊機率），**所有分數僅驗證流程正確性，不代表模型表現**。")
    w("")
    # ---------------- TL;DR
    w("## 0. 摘要")
    w("")
    rows = []
    for n in VARIANTS:
        f = fin.get(n)
        if not f:
            continue
        s = f["summary"][V]
        rows.append([n, f4(s["objective"]), f4(s["F1_TIoU"]), f4(s["F1_TEXT"]), f4(f["summary"]["exact"]["F1_TEXT"]),
                     f4(f["summary"]["sub"]["F1_TEXT"]), f4(f["summary"]["robust"]["F1_TEXT"]),
                     f4(f["summary"]["blend"]["F1_TEXT"]),
                     " / ".join(f4(s["F1_c"].get(c)) for c in fastscore.CLASSES),
                     f4(f["subsets"]["mean"]), f4(f["subsets"]["p10"]),
                     f"EO {f['t_anom']['EO']} / IR {f['t_anom']['IR']}"])
    w(md_table(["變體", "OOF 總分", "F1_TIoU", f"F1_TEXT({V})", "TEXT exact", "TEXT sub", "TEXT robust", "TEXT blend",
                "F1 panel / hotspot / crack", "50% 子集平均", "子集 p10", "t_anom"], rows))
    w("")
    if audit:
        o = audit["overall"]
        w(f"- 官方 Baseline 訓練集稽核（**in-sample、樂觀**：其偵測器在 train 上訓練）：F1_TIoU {f4(o['F1_TIoU'])}"
          f"（panel {f4(o['per_class']['solar_panel']['F1_c'])}、hotspot {f4(o['per_class']['hotspot']['F1_c'])}、"
          f"crack {f4(o['per_class']['crack']['F1_c'])}）；LB baseline 0.6523。V1 的數字是 **OOF**（每張圖由沒看過它的 fold 模型預測）。")
    if sub:
        for n, d in sub["submissions"].items():
            w(f"- `{Path(d['path']).name}`：{d['stats']['n_objects']} 物件 {d['stats']['objects_per_class']}，"
              f"`make_submission.py --check` {'通過' if d['check']['passed'] else '失敗'}，sha256 `{d['sha256'][:16]}…`")
    w("- 推薦上傳順序：`sub_v1_primary.json`（均衡）→ 視 LB 回饋改送 `conservative`（異常高精確率）或 `cliff_safe`"
      "（t_anom 往下 + v2 救援，提高稀有成因群的**配對**數以降低 F1_TEXT 歸零風險；成因句改寫只在不降低 OOF 總分與子集 p10 時保留，"
      "改寫本身無法產生配對，不構成歸零保證）。")
    w("- 「OOF 總分」是在同一批 OOF 影像上搜尋/選參後的值（tuned-on-OOF，偏樂觀）；學習式分數、Stage 4 融合與溫度校準已改為"
      "依 fold 交叉擬合，Stage 2/3 的 OOF 權重取固定排程的最後一個 epoch（fold-val 不參與選模）。")
    w("")
    # ---------------- OOF scores
    w("## 1. OOF 分數拆解（primary）")
    w("")
    if prim:
        s = prim["summary"][V]
        w("### 1.1 各類別")
        w("")
        w(md_table(["類別", "R", "P", "F1", "n_gt", "n_pred"],
                   [[c, f4(s["per_class"][c]["R_c"]), f4(s["per_class"][c]["P_c"]), f4(s["per_class"][c]["F1_c"]),
                     s["per_class"][c]["n_gt"], s["per_class"][c]["n_pred"]] for c in fastscore.CLASSES]))
        w("")
        w("### 1.2 各模態 / 各 fold")
        w("")
        rows = [[k, f4(v["objective"]), f4(v["F1_TIoU"]), f4(v["F1_TEXT"]),
                 " / ".join(f4(v["F1_c"].get(c)) for c in fastscore.CLASSES), v["n_images"], v.get("text_why") or ""]
                for k, v in list(prim["by_modality"].items()) + list(prim["by_fold"].items())]
        w(md_table(["切片", "總分", "F1_TIoU", "F1_TEXT", "F1 panel / hotspot / crack", "影像數", "F1_TEXT 備註"], rows))
        w("")
        w("> 單一模態的 F1_TIoU 只平均該模態出現的類別；F1_TEXT 在單一模態/單一 fold 內只計該切片出現的成因群（缺群即歸零）。")
        w("")
        w("### 1.3 各 group（V1 OOF vs 官方 baseline in-sample）")
        w("")
        rows = []
        for g, v in prim["by_group"].items():
            b = (audit or {}).get("by_group", {}).get(g, {}).get("all", {})
            rows.append([g, v["n_images"], f4(v["F1_TIoU"]), f4(b.get("F1_TIoU")),
                         " / ".join(f4(v["F1_c"].get(c)) for c in fastscore.CLASSES),
                         " / ".join(str(v["n_pred"][c]) for c in fastscore.CLASSES)])
        w(md_table(["group", "影像數", "V1 F1_TIoU", "baseline F1_TIoU (in-sample)", "V1 F1 panel / hotspot / crack",
                    "V1 n_pred panel / hotspot / crack"], rows))
        w("")
        w("### 1.4 各隱藏成因群（F1_TEXT 懸崖檢查）")
        w("")
        pc, pcr = prim["summary"][V]["per_cause"], prim["summary"]["robust"]["per_cause"]
        rows = [[c, d["n_gt"], d["n_matched"], pct(d["n_matched"] / d["n_gt"] if d["n_gt"] else None),
                 f4(d["mean_s"]), f4(pcr.get(c, {}).get("mean_s"))] for c, d in sorted(pc.items())]
        w(md_table(["成因群", "GT 數", "配對成功(IoU≥0.5)", "配對率", f"平均 s ({V})", "平均 s (robust)"], rows))
        w("")
        w(f"raw（調和平均）= {f4(prim['summary'][V]['raw'])}；robust raw = {f4(prim['summary']['robust']['raw'])}。"
          "`exact` 假設隱藏參考句 = 訓練句（自身也在參考內，偏樂觀）；`robust` 排除自身（偏悲觀）。")
        w("")
        w("### 1.5 Public / Private 穩健度（20 個隨機 50% 影像子集）")
        w("")
        rows = [[n, f4(fin[n]["subsets"]["mean"]), f4(fin[n]["subsets"]["p10"]), f4(fin[n]["subsets"]["min"]),
                 f4(fin[n]["subsets"]["std"])] for n in VARIANTS if n in fin]
        w(md_table(["變體", "平均", "p10", "最小", "標準差"], rows))
        w("")
        vr = S.get("variants") or {}
        for vn, desc in (("conservative", "t_anom 往上、在可行集內取異常 precision 最高"),
                         ("cliff_safe", "t_anom 往下、在可行集內取最小成因配對率最高")):
            d = vr.get(vn)
            if d:
                pk = d["pick"]
                w(f"- `{vn}`：{desc}；可行 = 懸崖守門通過、OOF 總分 ≥ primary×(1−{d['max_rel_loss']})、且 50% 子集 p10 ≥ "
                  f"primary p10×(1−{d['max_rel_loss']})（primary p10 = {f4(vr.get('base_subset_p10'))}）。選中 EO {pk['t_anom_EO']} / "
                  f"IR {pk['t_anom_IR']}（總分 {f4(pk['objective'])}、子集 p10 {f4(pk.get('subset_p10'))}、"
                  f"最小成因配對率 {f4(pk['min_cause_recall'], 3)}）；因子集不穩被拒 {len(d.get('rejected_unstable') or [])} 組"
                  f"{'（以上）' if len(d.get('rejected_unstable') or []) >= 20 else ''}；v2 救援："
                  f"{_setting_str(d.get('v2_rescue'))}。")
        if vr:
            w("")
        sel = S.get("select") or {}
        if sel.get("table"):
            w(f"選參規則：在最佳 OOF 總分 −{sel['tol']} 以內、通過懸崖守門的前 {len(sel['table'])} 組參數中取子集 p10 最高者"
              f"（選中第 {sel['chosen_rank']} 名）。")
            w("")
    # ---------------- ablation
    w("## 2. 各步驟貢獻（消融，固定其他參數不重調）")
    w("")
    ab = S.get("ablation") or []
    rows = [[a["id"], a["desc"], f4(a["objective"]), f"{a['delta']:+.4f}", f4(a["F1_TIoU"]), f4(a["F1_TEXT"]),
             f4(a["F1_TEXT_robust"]), " / ".join(f4(a["F1_c"][c]) for c in fastscore.CLASSES),
             " / ".join(str(a["n_pred"][c]) for c in fastscore.CLASSES), f4(a["subset_p10"]),
             "✓" if a["guard_ok"] else "✗"] for a in ab]
    w(md_table(["id", "說明", "總分", "Δ", "F1_TIoU", "F1_TEXT", "TEXT robust", "F1 p/h/c", "n_pred p/h/c",
                "子集 p10", "懸崖守門"], rows))
    w("")
    rs = (S.get("reason") or {}).get("table") or []
    if rs:
        w("**成因句選擇（reason_mode × MBR 候選池）**")
        w("")
        ch = (S.get("reason") or {}).get("chosen")
        w(md_table(["reason_mode", "pool", "MBR λ", "成因權重", "總分", "F1_TEXT",
                    "TEXT " + " / ".join(E.VARIANTS), "子集 p10", "選中"],
                   [[r["reason_mode"], r["mbr_pool"], "S" if r.get("mbr_blend") is None else r.get("mbr_blend"),
                     r.get("cause_weights") or "–", f4(r["objective"]), f4(r["F1_TEXT"]),
                     " / ".join(f4(r["F1_TEXT_by_variant"][v]) for v in E.VARIANTS), f4(r["subset_p10"]),
                     "★" if ch and [r["reason_mode"], r["mbr_pool"], r.get("mbr_blend"), r.get("cause_weights")] == ch
                     else ""] for r in rs]))
        w("")
    lr = S.get("lr_models") or {}
    if lr:
        rows = []
        for m, d in lr.items():
            for nm, v in d.items():
                if isinstance(v, dict) and "auc_in_sample" in v:
                    rows.append([m, nm, v["n"], v["pos"], f4(v["auc_in_sample"]), f4(v["auc_cross_fit"])])
        if rows:
            w("**學習式分數（logistic，於 OOF 候選擬合）樂觀度檢查**：in-sample vs 依 fold 交叉擬合 ROC-AUC")
            w("")
            w(md_table(["模態", "模型", "n", "正例", "AUC in-sample", "AUC cross-fit"], rows))
            w("")
    # ---------------- 末端亮點 v2 / fusion / rescue
    L.extend(v2_section(S, sub, tv))
    # ---------------- Q1
    w("## 3. 問題一：反光誤判是否歸零（G05~G12 純正常群組之異常誤報）")
    w("")
    bfp = ((audit or {}).get("anomaly_pred_analysis") or {}).get("G05_G12") or {}
    bfp_lab = baseline_fp_by_group_label(bfp)
    rows = []
    for n in VARIANTS:
        if n in fp:
            lab = fp[n].get("fp_by_label_G05_G12", {})
            rows.append([f"V1 {n} (OOF)", fp[n]["n_images_G05_G12"], fp[n]["n_anomaly_preds_G05_G12"],
                         fp[n]["n_false_positive_G05_G12"], lab.get("hotspot", 0), lab.get("crack", 0)])
    if bfp:
        tot = collections.Counter()
        for d in bfp_lab.values():
            tot.update(d)
        rows.append(["官方 baseline（in-sample）", "全部", bfp.get("n_anomaly_preds"), bfp.get("n_false_positive"),
                     tot.get("hotspot", 0), tot.get("crack", 0)])
    w(md_table(["模型", "G05~G12 影像數", "異常預測數", "誤報數", "其中 hotspot", "其中 crack"], rows))
    w("")
    if "primary" in fp:
        rows = []
        for g in E.NORMAL_GROUPS:
            v1 = fp["primary"].get("fp_by_group_label", {}).get(g, {})
            b = bfp_lab.get(g, {})
            rows.append([g, v1.get("hotspot", 0), v1.get("crack", 0), b.get("hotspot", 0), b.get("crack", 0)])
        w(md_table(["group", "V1 primary hotspot 誤報", "V1 primary crack 誤報", "baseline hotspot 誤報",
                    "baseline crack 誤報"], rows))
        w("")
    if "primary" in fp:
        w("V1 primary 各 group 明細：" + ("；".join(f"{g}: {d}" for g, d in fp["primary"]["by_group"].items())
                                         or "（無異常預測）"))
        w("")
        n1, nb = fp["primary"]["n_false_positive_G05_G12"], bfp.get("n_false_positive")
        verdict = ("已歸零" if n1 == 0 else
                   f"尚未歸零（{n1} 個）" + ("，但已低於 baseline" if nb is not None and n1 < nb else ""))
        w(f"**結論**：G05~G12 異常誤報 {verdict}。注意 baseline 為 in-sample（偵測器看過這些圖），V1 為 OOF，"
          "同數量下 V1 的泛化意義更強；若 plan_v2 仍見反光誤報集中於少數 group，才需要更強的偏振/高光修復網路。")
        w("")
    # ---------------- Q2
    w("## 4. 問題二：定位殘差來源（密集小 tile 漏檢 vs 角點偏移 → SAHI 或角點精修）")
    w("")
    w("Recall 側：每個 GT 的損失 = 1 − r(g)；Precision 側：每個預測的損失 = 1 − s(p)（重複框 s=0）。"
      "`_dense` = 位於 ≥40 個 GT 的密集影像或短邊 < 60px(EO)/30px(IR) 之小 tile。")
    w("")
    for side, title in (("recall", "Recall 損失分解"), ("precision", "Precision 損失分解")):
        tab = res_tab[side]
        rows = []
        for (mod, c), d in sorted(tab.items()):
            tot = sum(v["loss"] for v in d.values())
            for cat, v in sorted(d.items(), key=lambda t: -t[1]["loss"]):
                rows.append([mod, c, cat, v["n"], f4(v["loss"], 1), pct(v["loss"] / tot if tot else None)])
        w(f"**{title}**")
        w("")
        w(md_table(["模態", "類別", "類型", "件數", "損失和", "占該類損失"], rows))
        w("")
    dec = res_tab["decision"]
    w(f"**判定**（solar_panel recall 損失）：密集/小 tile 相關（漏檢+合併+過切）= {f4(dec['dense'], 1)}，"
      f"角點偏移/對位不佳 = {f4(dec['corner'], 1)}，大模組漏檢 = {f4(dec['missed_large'], 1)}。"
      f"→ plan_v2 建議：**{dec['recommendation']}**。")
    w("")
    # ---------------- Q3
    w("## 5. 問題三：跨場域偽標籤（Pseudo-Labeling）啟動條件")
    w("")
    w("無標註品質訊號：由於非黑遮罩 = GT 聯集（EO IoU 1.0000、IR 0.9992），**預測框聯集 vs 遮罩的 IoU** 可直接估計測試圖的定位品質；"
      "另以 5-fold × 雙架構 × TTA 的來源投票率 `f_vote` 與角點離散度 `corner_std` 衡量共識。")
    w("")
    r = readiness
    if r.get("test_images"):
        w(md_table(["模態", "IR 偽彩色", "影像數", "mask IoU p50", "mask IoU p10", "就緒影像數", "就緒比例"],
                   [[d["mod"], "是" if d["ir_pseudo_colour"] else "否", d["n_images"], f4(d["mask_iou_p50"]),
                     f4(d["mask_iou_p10"]), d["n_ready"], pct(d["frac_ready"])] for d in r["test_images"]]))
        w("")
        w("就緒 = 該圖 ≥90% 的輸出物件高共識（f_vote ≥ 0.75 且 corner_std ≤ 0.05）且 mask IoU ≥ 0.97。")
        w("")
    if r.get("test_objects"):
        w(md_table(["模態", "IR 偽彩色", "物件數", "f_vote p10", "f_vote p50", "高共識比例", "遮罩補回比例"],
                   [[d["mod"], "是" if d["ir_pseudo_colour"] else "否", d["n_obj"], f4(d["f_vote_p10"], 2),
                     f4(d["f_vote_p50"], 2), pct(d["frac_high_consensus"]), pct(d["frac_recovered"])]
                    for d in r["test_objects"]]))
        w("")
    if r.get("oof_precision_by_f_vote"):
        w("OOF 校準（候選框 gt_iou ≥ 0.5 的比例 vs f_vote）：" + "，".join(
            f"f_vote≈{d['f_vote']:.2f}: {pct(d['frac_iou50'])} (n={d['n']})" for d in r["oof_precision_by_f_vote"])
          + f"；高共識候選 precision = {pct(r.get('oof_high_consensus_precision'))}。")
        w("")
    if r.get("oof_mask_iou_vs_panel_f1_spearman") is not None:
        hi = r["oof_panel_f1_when_mask_iou_ge_097"]
        w(f"OOF 驗證此訊號：每圖 mask IoU 與 panel F1 的 Spearman = {f4(r['oof_mask_iou_vs_panel_f1_spearman'], 3)}；"
          f"mask IoU ≥ 0.97 的 {hi['n']} 張圖 panel F1 平均 {f4(hi['mean_f1'])}（全部 {f4(hi['mean_f1_all'])}）。")
        w("")
    if r.get("test_anomaly_arch_disagreement"):
        d = r["test_anomaly_arch_disagreement"]
        w(f"測試集輸出異常之 Stage-3 雙架構分歧 |p_convnext − p_swin|：p50 {f4(d['p50'], 3)}、p90 {f4(d['p90'], 3)}（n={d['n']}）。")
        w("")
    w("**建議**：plan_v2 自訓練只取「就緒」影像的全部框（panel）＋雙架構一致且 p_anom 高/低極端的異常（避免把不確定異常當負例），"
      "偽彩色 IR 若就緒比例明顯低於灰階，優先以這批補強場域落差。")
    w("")
    # ---------------- Q4
    w("## 6. 問題四：各階段耗時與峰值顯存（審查重現性）")
    w("")
    rows = [[st, d["n"], f4(d["sec"] / 60, 1), f4(d["peak_torch_gb"], 2), f4(d["peak_smi_mib"] / 1024, 2),
             "；".join(d["top"])] for st, d in sorted(stages.items())]
    w(md_table(["階段", "記錄數", "分鐘（記錄區間聯集）", "峰值 torch GB", "峰值 nvidia-smi GB（含其他程序）", "最耗時區塊"], rows))
    w("")
    w(f"GPU 監控：{rt['n_gpu_samples']} 筆取樣，整體峰值 {f4((rt['gpu_peak_mib_overall'] or 0) / 1024, 2)} GB，"
      f"最高溫 {rt['gpu_max_temp_c']} °C，最高功耗 {rt['gpu_max_power_w']} W。nvidia-smi 峰值包含同時執行之其他 agent/階段，"
      "torch 峰值才是單一程序需求。")
    w("")
    if rt.get("inference_blocks"):
        w("推論相關區塊（審查時需重現的部分）：" + "；".join(
            f"{d['name']} {d['sec']}s / {d.get('peak_gpu_gb') or 0} GB" for d in rt["inference_blocks"][:12]))
        w("")
    w("Stage 5 本身為純 CPU（決策函數 + 評分），不需 GPU；最終推論採逐模型載入/釋放，單程序峰值顯存 = 上表各推論區塊的最大值。")
    w("")
    # ---------------- submissions
    if sub:
        w("## 7. 提交檔統計（vs 官方 baseline 提交）")
        w("")
        rows = []
        for n, d in sub["submissions"].items():
            st = d["stats"]
            rows.append([n, st["n_objects"], st["objects_per_class"].get("solar_panel", 0),
                         st["objects_per_class"].get("hotspot", 0), st["objects_per_class"].get("crack", 0),
                         json.dumps(st["reason_cluster_hist"], ensure_ascii=False), d["bytes"]])
        if sub.get("baseline"):
            st = sub["baseline"]["stats"]
            rows.append(["official baseline", st["n_objects"], st["objects_per_class"].get("solar_panel", 0),
                         st["objects_per_class"].get("hotspot", 0), st["objects_per_class"].get("crack", 0),
                         json.dumps(st["reason_cluster_hist"], ensure_ascii=False), "–"])
        w(md_table(["提交", "物件", "panel", "hotspot", "crack", "成因群分布", "bytes"], rows))
        w("")
        cl = sub["submissions"].get("cliff_safe", {}).get("cliff")
        rw = ((S.get("variants") or {}).get("cliff_safe") or {}).get("reason_rewrite") or {}
        if cl:
            w(f"cliff_safe 成因句改寫（OOF 驗證後保留：總分 {f4(rw.get('objective_without'))} → {f4(rw.get('objective_with'))}、"
              f"p10 {f4(rw.get('subset_p10_without'))} → {f4(rw.get('subset_p10_with'))}）：目標每群 {cl['min_per_cause']} 個、"
              f"p(c) ≥ {cl.get('min_p')}，改寫 {cl['n_changes']} 個異常的成因句；"
              f"前 {json.dumps(cl['counts_before'])} → 後 {json.dumps(cl['counts_after'])}。")
            w("")
        elif rw:
            w(f"cliff_safe 成因句改寫未採用（OOF 改寫 {rw.get('n_changes_oof')} 句：總分 {f4(rw.get('objective_without'))} → "
              f"{f4(rw.get('objective_with'))}、p10 {f4(rw.get('subset_p10_without'))} → {f4(rw.get('subset_p10_with'))}）。")
            w("")
        if sub.get("inputs", {}).get("n_keys_used", 0) < 1392:
            w(f"（本次只對 {sub['inputs']['n_keys_used']} 張測試圖產生預測，其餘為空陣列。）")
            w("")
    # ---------------- caveats
    w("## 8. 已知限制與注意事項")
    w("")
    if folds:
        pg = folds.get("per_group", {})
        lk = folds.get("leakage", {})
        rare = "；".join(f"{g}: folds {pg[g]['folds_present']}、每 fold 影像 {pg[g]['images_per_fold']}"
                        for g in ("G03", "G04", "G07") if g in pg)
        w(f"- **Fold 洩漏（稀有實體模組）**：{rare}。crack_2（外力撞擊，G07）與 hotspot_2（旁路二極體，G03）各來自同一批實體模組，"
          f"出現在所有 fold → 這兩群的 OOF 配對率/文字分數偏樂觀；跨 fold 的近重複場景對（D<0.06）比例 "
          f"{(lk.get('close_pairs_cross_fold', {}).get('D<0.06', {}) or {}).get('frac')}，跨 fold 被切開的場景段 "
          f"{lk.get('segments_split_across_folds')}。")
    w("- 官方 baseline 稽核為 in-sample，與 V1 OOF 比較時 baseline 被高估。")
    w("- 評分以 `fastscore`（精確）取代 PLAN.md 的 `work/score.py`（合併框上 precision 略高估）。")
    w("- 偽彩色測試 IR（200/696）：OOF 全為灰階，無法直接量測救援/融合在偽彩色域的表現；v2 救援以域內 ECDF 分位數避免灰階門檻外推，"
      "第 2A.3 節的往返模擬檢查與測試集分域救援數是唯一佐證。")
    w("- 熱區幾何／`low_res_flag` 在訓練集與成因、group、尺寸完全混淆（見 2A.1）；Stage 5 救援刻意不使用它們。")
    w("- F1_TEXT 的隱藏參考句未知：`exact`（S，假設參考句 = 訓練句）偏樂觀、`robust`（S_loo）偏悲觀、`sub`（隨機半數參考）居中；"
      "搜尋目標與 Stage 4 一致（預設 `mean3`），三者差距即文字分數的不確定區間。")
    w("- 學習式分數模型（若被選用）：OOF 評估用「不含該 fold」擬合的係數（交叉擬合），測試集用全部 OOF 擬合的係數；AUC 對照見第 2 節。")
    w("- 子集穩健度以影像為單位隨機切半，平台的 Public/Private 實際切法未知。")
    if extra.get("n_keys_without_cand"):
        w(f"- {extra['n_keys_without_cand']} 張 OOF 影像沒有任何候選框（只能靠遮罩補回）。")
    w("")
    # ---------------- worst cases
    w(f"## 9. OOF 失分最多的 {len(worst)} 張（`diagnostics/worst_cases_vis/`）")
    w("")
    w("估計損失 = 0.7 × 該圖在各類別 recall/precision 缺口中的占比（依類別總量正規化，1 個異常 ≈ 100 片 panel）"
      "+ 0.3 × 該圖在各成因群文字缺口中的占比。左 GT、右 V1 primary；綠 panel、紅 crack、橘 hotspot。")
    w("")
    rows = [[i + 1, x["key"], x["group"], x["fold"], f4(x["loss"], 5),
             " / ".join(str(x["f1"].get(c, "–")) for c in fastscore.CLASSES),
             f"[img]({Path(vis_paths[i]).relative_to(common.DIAG)})" if i < len(vis_paths) else "–"]
            for i, x in enumerate(worst)]
    w(md_table(["#", "key", "group", "fold", "估計損失", "F1 panel / hotspot / crack", "圖"], rows))
    w("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def residual_tables(results) -> dict:
    rec = collections.defaultdict(lambda: collections.defaultdict(lambda: {"n": 0, "loss": 0.0}))
    prc = collections.defaultdict(lambda: collections.defaultdict(lambda: {"n": 0, "loss": 0.0}))
    for _, og, op, _ in results:
        for mod, c, cat, loss in og:
            if loss > 1e-9:
                d = rec[(mod, c)][cat]
                d["n"] += 1
                d["loss"] += loss
        for mod, c, cat, loss in op:
            if loss > 1e-9:
                d = prc[(mod, c)][cat]
                d["n"] += 1
                d["loss"] += loss
    pan = collections.Counter()
    for (mod, c), d in rec.items():
        if c != "solar_panel":
            continue
        for cat, v in d.items():
            pan[cat] += v["loss"]
    dense = sum(v for k, v in pan.items() if k.endswith("_dense") or k == "missed_dense_small")
    corner = pan["corner_offset"] + pan["poor_overlap"]
    missed_large = pan["missed_large"]
    if dense > 1.2 * corner and dense >= missed_large:
        recm = "SAHI 滑動視窗切片推論（密集小 tile 漏檢/沾黏為主）"
    elif corner > 1.2 * dense:
        recm = "角點關鍵點回歸精修（角點偏移為主）"
    else:
        recm = "兩者相當：先做成本較低的角點精修，再以 SAHI 處理密集圖"
    return {"recall": {k: dict(v) for k, v in rec.items()}, "precision": {k: dict(v) for k, v in prc.items()},
            "decision": {"dense": dense, "corner": corner, "missed_large": missed_large, "recommendation": recm,
                         "panel_recall_loss_by_cat": dict(pan)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-worst", type=int, default=50)
    args = ap.parse_args()
    t0 = time.time()
    workers = args.workers or min(16, int(E.s5()["workers"]))
    S, sub, audit, folds = load_inputs()
    gt_all = rb.gt_with_causes(common.load_gt())
    preds = {n: common.read_json(common.OOF / f"stage5_pred_{n}.json") for n in VARIANTS
             if (common.OOF / f"stage5_pred_{n}.json").exists()}
    if "primary" not in preds:
        raise SystemExit("oof/stage5_pred_primary.json missing - run stage5_search.py --steps final")
    keys = sorted(preds["primary"])
    gt = {k: gt_all[k] for k in keys}

    with common.timed("stage5_report/fp_analysis"):
        fp = {n: fp_analysis(p, gt, keys) for n, p in preds.items()}

    with common.timed("stage5_report/residuals"):
        with _pool(workers) as ex:
            res = list(ex.map(residual_job, [(k, preds["primary"][k], gt[k]) for k in keys], chunksize=8))
        res_tab = residual_tables(res)
        oof_mask_iou = {k: m for k, _, _, m in res}

    # pseudo-label readiness (test)
    test_cand = common.load_df(common.TEST_PREDS / "candidates.parquet") if (common.TEST_PREDS / "candidates.parquet").exists() else None
    test_cls = (common.load_df(common.TEST_PREDS / "crop_cls_probs.parquet")
                if (common.TEST_PREDS / "crop_cls_probs.parquet").exists() else None)
    if test_cls is not None and "source" in test_cls.columns:
        test_cls = test_cls[test_cls["source"] == "cand"]
    meta_p = common.TEST_PREDS / "stage5_pred_meta_primary.parquet"
    sub_meta = common.load_df(meta_p) if meta_p.exists() else None
    sub_primary = common.SUBS / "sub_v1_primary.json"
    test_mask_iou = {}
    if sub_primary.exists():
        sp = common.read_json(sub_primary)
        jobs = [(k, v) for k, v in sp.items() if v]
        with common.timed("stage5_report/test_mask_iou"):
            with _pool(workers) as ex:
                test_mask_iou = dict(ex.map(mask_iou_job, jobs, chunksize=8))
    pal_p = common.CACHE / "ir_palette_info.json"
    palette = common.read_json(pal_p) if pal_p.exists() else {}
    oof_cand = common.load_df(common.OOF / "candidates.parquet") if (common.OOF / "candidates.parquet").exists() else None
    if oof_cand is not None:
        oof_cand = oof_cand[oof_cand["key"].isin(set(keys))]
    img_df = common.load_df(common.OOF / "stage5_image_stats_primary.parquet")
    readiness = readiness_section(sub_meta, test_cand, test_cls, palette, test_mask_iou, oof_cand, oof_mask_iou, img_df)

    stages, rt = runtime_section()

    # worst cases
    img_df = img_df.copy()
    img_df["loss"] = per_image_loss(img_df)
    img_df = img_df.sort_values("loss", ascending=False)
    worst = []
    for _, r in img_df.head(args.n_worst).iterrows():
        f1 = {}
        for c in fastscore.CLASSES:
            ng, npd = r[f"ng_{c}"], r[f"np_{c}"]
            if ng or npd:
                R = r[f"sr_{c}"] / ng if ng else 0.0
                P = r[f"ss_{c}"] / npd if npd else 0.0
                f1[c] = round(2 * R * P / (R + P), 3) if R + P > 0 else 0.0
        worst.append({"key": r["key"], "group": r["group"], "fold": int(r["fold"]), "loss": float(r["loss"]), "f1": f1,
                      "ng": {c: int(r[f"ng_{c}"]) for c in fastscore.CLASSES},
                      "np": {c: int(r[f"np_{c}"]) for c in fastscore.CLASSES}})
    if VIS_DIR.exists():
        for p in VIS_DIR.glob("*.jpg"):
            p.unlink()
    jobs = []
    for i, x in enumerate(worst):
        k = x["key"]
        lines = []
        for o in gt[k]:
            if o["label"] != "solar_panel":
                lines.append(f"GT {o['label']} [{o.get('cause')}] {o.get('reason') or ''}")
        for o in preds["primary"][k]:
            if o["label"] != "solar_panel":
                lines.append(f"PRED {o['label']} [{D.cluster_of_sentence(o.get('reason', ''), o['label']) or 'non_bank'}] "
                             f"{o.get('reason') or ''}")
        info = {**x, "lines": lines, "n_lines": len(lines)}
        stem = common.parse_key(k)
        jobs.append((i + 1, k, preds["primary"][k], gt[k], info,
                     str(VIS_DIR / f"{i + 1:02d}_{stem[2]}_{stem[1]}.jpg")))
    with common.timed("stage5_report/worst_cases_vis"):
        with _pool(workers) as ex:
            vis_paths = list(ex.map(vis_job, jobs))

    extra = {"n_keys_without_cand": (S.get("inputs") or {}).get("n_keys_without_cand", 0)}
    tv = load_thermal_v2_validation()
    md = build_markdown(S, sub, audit, folds, res_tab, fp, readiness, stages, rt, worst, vis_paths, extra, tv)
    REPORT_MD.write_text(md, encoding="utf-8")
    data = {"fp_G05_G12": fp, "baseline_fp_G05_G12": ((audit or {}).get("anomaly_pred_analysis") or {}).get("G05_G12"),
            "residuals": {"recall": {f"{m}/{c}": v for (m, c), v in res_tab["recall"].items()},
                          "precision": {f"{m}/{c}": v for (m, c), v in res_tab["precision"].items()},
                          "decision": res_tab["decision"]},
            "readiness": readiness, "runtime": {"stages": stages, "summary": rt}, "worst": worst,
            "v2": {"rescue": S.get("rescue"), "inputs": {k: v for k, v in (S.get("inputs") or {}).items()
                                                         if str(k).startswith(("v2_", "has_v2", "n_ir"))},
                   "thermal_v2_validation": {k: (tv or {}).get("validate", {}).get(k)
                                             for k in ("auc_overall", "fp_at_recall", "auc_per_group")} if tv else None,
                   "roundtrip": (tv or {}).get("roundtrip")},
            "oof_mask_iou": {"p10": float(np.percentile(list(oof_mask_iou.values()), 10)),
                             "p50": float(np.median(list(oof_mask_iou.values())))}}
    common.write_json(REPORT_DATA, data)
    if (not common.SMOKE and common.is_done("STAGE_5_SEARCH") and common.is_done("STAGE_5_SUBMIT")):
        common.mark_done("STAGE_5_REPORT", {"report": str(REPORT_MD), "n_worst": len(vis_paths)})
        common.mark_done("STAGE_5", {"report": str(REPORT_MD),
                                     "submissions": [str(common.SUBS / f"sub_v1_{n}.json") for n in VARIANTS]})
    print(f"[stage5_report] {REPORT_MD} ({len(md)} chars), {len(vis_paths)} visualisations, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
