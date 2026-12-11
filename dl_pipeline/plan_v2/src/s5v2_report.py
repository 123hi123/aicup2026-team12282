# -*- coding: utf-8 -*-
"""Stage 5 full report (SCHEMAS_V2.md sections 9.7, 12, 14; step S5_report - the last step of Stage 5).

    python src/s5v2_report.py [--workers N] [--skip-residual]

Outputs: diagnostics/v2_full_report.md, diagnostics/v2_report_data.json, logs/STAGE_5.DONE.

Sections: acceptance table (section 14) | OOF A / B / B_all / mix per variant, per class, per strict fold, per group
(recomputed here with v1 fastscore from oof/stage5_pred_{variant}.json; the search's own objective is quoted next
to it) | v1 residual taxonomy for v2 and for the inherited v1 OOF predictions side by side | geometry split
(corner_px, area_ratio) -> acceptance 4 | decision parameters per domain | ablations | Stage 1-4 summaries |
submissions, guard, count guard | honesty table (section 12).

Core sections (scores, residuals, geometry, acceptance) abort the step when they fail; the summaries of other
packages' free-form diagnostics are best-effort: a failure there is printed, listed under "warnings" in both outputs
and does not stop the report.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import json
import sys
import time
import traceback

import numpy as np

import s5v2_guard as G
import s5v2_submit as SUB

C = V.C

REPORT_MD = V.DIAG / "v2_full_report.md"
REPORT_DATA = V.DIAG / "v2_report_data.json"
AUDIT_DIR = V.DIAG / "v1_vs_v2_test_audit"
VARIANTS = SUB.VARIANTS
PARAM_KEYS = ("geom_src", "w_seg", "w_obb", "w_obbg", "w_vis", "w_cls", "w_u3", "w_tab", "t_anom", "t_keep", "t_mask",
              "gate", "g_k", "g_t_det", "g_u", "rescue", "r_z", "r_d95n", "r_u", "r_rank", "r_det", "snap",
              "snap_span", "snap_cov", "snap_min_iou", "snap_dil", "snap_other", "off_px", "off_rel", "off_mask_px")
WARNINGS: list = []


def log(msg: str) -> None:
    print(f"[s5v2_report] {msg}", flush=True)


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    log(f"WARN {msg}")


def f4(x, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    if isinstance(x, bool):
        return "是" if x else "否"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.{nd}f}"
    return str(x)


def md_table(header: list, rows: list) -> list:
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(f4(c) if not isinstance(c, str) else c.replace("|", "\\|").replace("\n", " ")
                              for c in r) + " |" for r in rows]
    return out + [""]


def read_opt(path):
    """JSON of an optional diagnostics file; None (with a recorded warning) when it is missing."""
    if not path.exists():
        warn(f"{path} missing (step {V.producer_of(path)})")
        return None
    return V.read_json(path)


def short(v, n: int = 110) -> str:
    s = json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (dict, list)) else f4(v)
    return s if len(s) <= n else s[: n - 1] + "…"


# ----------------------------------------------------------------------------- OOF scores
def split_views(pred: dict) -> tuple:
    """oof/stage5_pred_*.json is keyed `key` (view orig) and `key#agc` (view agc) -> (orig, agc) keyed by key."""
    orig, agc = {}, {}
    for k, objs in pred.items():
        if k.endswith("#agc"):
            agc[k[:-4]] = objs
        else:
            orig[k] = objs
    return orig, agc


def gt_with_causes(gt: dict) -> dict:
    """GT copy whose anomaly objects carry `cause` (bank lookup only - never the live BERTScore path, R10)."""
    import stage5_decide as D
    out = {}
    for k, objs in gt.items():
        row = []
        for o in objs:
            o = dict(o)
            if o["label"] in ("crack", "hotspot"):
                o["cause"] = D.cluster_of_sentence(o.get("reason") or "", o["label"], allow_live=False)
            row.append(o)
        out[k] = row
    return out


def bank_sent_score():
    """sent_score(reason, cause) from the bank matrix S; non-bank sentences / unknown causes score 0 and are
    counted (the live scorer of reasonbank.make_sent_score would need the GPU, R10)."""
    import reasonbank as rb
    b = rb.load_bank()
    S, ci, ri = b["S"], b["cluster_index"], b["cand_index"]
    miss = collections.Counter()

    def fn(reason, cause) -> float:
        i, j = ri.get((reason or "").strip()), ci.get(cause)
        if i is None or j is None:
            miss["non_bank_sentence" if i is None else "unknown_cause"] += 1
            return 0.0
        return float(S[i, j])

    fn.miss = miss
    return fn


def image_stats_all(pred: dict, gt: dict, keys: list, pool) -> dict:
    import fastscore as FS
    jobs = [(k, pred.get(k, []), gt.get(k, [])) for k in keys]
    if pool is None or len(jobs) < 16:
        return dict(FS._stats_job(j) for j in jobs)
    return dict(pool.map(FS._stats_job, jobs, chunksize=max(1, len(jobs) // 64)))


def score_keys(stats: dict, pred: dict, gtc: dict, k_tiou: list, k_text: list, sent_score) -> dict:
    """Competition score on a key set: 0.7 F1_TIoU(k_tiou) + 0.3 F1_TEXT(k_text)."""
    import fastscore as FS
    agg = FS.aggregate(stats, k_tiou)
    t = FS.f1_text(pred, gtc, sent_score, sorted(k_text))
    return {"score": 0.7 * agg["F1_TIoU"] + 0.3 * t["F1_TEXT"], "F1_TIoU": agg["F1_TIoU"], "F1_TEXT": t["F1_TEXT"],
            "text_raw": t.get("raw"), "text_why": t.get("why"), "n_images": len(k_tiou),
            "per_class": {c: {k: v for k, v in d.items()} for c, d in agg["per_class"].items()},
            "per_cause": t.get("per_cause")}


def score_variant(pred: dict, gt: dict, gtc: dict, pool, cfg5: dict, sent_score) -> dict:
    """A (EO + IR_gray = orig view), B (EO + IR_pseudo = agc view; TIoU on array images, text on all), B_all, mix,
    plus the per-strict-fold and per-group split."""
    orig, agc = split_views(pred)
    keys = sorted(k for k in orig if k in gt)
    eo = [k for k in keys if C.parse_key(k)[1] == "EO"]
    ir = [k for k in keys if C.parse_key(k)[1] == "IR"]
    ir_agc = [k for k in ir if k in agc]
    st_o = image_stats_all(orig, gt, keys, pool)
    st_a = image_stats_all(agc, gt, ir_agc, pool)
    n_min = int(cfg5["pseudo_min_modules"])
    arr = [k for k in ir_agc if len(gt[k]) >= n_min]
    array_note = None
    if not any(o["label"] == "hotspot" for k in arr for o in gt[k]):
        array_note = f"no hotspot GT on array images (>= {n_min} modules) in this key set: array_only ignored"
        arr = list(ir_agc)
    predB = {**{k: orig[k] for k in eo}, **{k: agc[k] for k in ir_agc}}
    stB = {**{k: st_o[k] for k in eo}, **st_a}
    wg, wp = float(cfg5["objective"]["w_gray"]), float(cfg5["objective"]["w_pseudo"])

    def block(ks: set | None) -> dict:
        sel = (lambda L: L) if ks is None else (lambda L: [k for k in L if k in ks])
        A = score_keys(st_o, orig, gtc, sel(keys), sel(keys), sent_score)
        out = {"A": A}
        if ir_agc:
            B = score_keys(stB, predB, gtc, sel(eo + arr), sel(eo + ir_agc), sent_score)
            Ball = score_keys(stB, predB, gtc, sel(eo + ir_agc), sel(eo + ir_agc), sent_score)
            out.update(B=B, B_all=Ball, mix=(wg * A["score"] + wp * B["score"]) / (wg + wp))
        return out

    res = block(None)
    res.update(n_keys=len(keys), n_eo=len(eo), n_ir=len(ir), n_ir_agc=len(ir_agc), n_ir_array=len(arr),
               array_note=array_note)
    fo = V.fold_of()
    grp = C.groups()
    stem = lambda k: C.parse_key(k)[2]  # noqa: E731
    res["by_fold"] = {str(f): block({k for k in keys if fo.get(stem(k)) == f})
                      for f in sorted({fo.get(stem(k)) for k in keys} - {None})}
    res["by_group"] = {g: block({k for k in keys if grp.get(stem(k)) == g})
                       for g in sorted({grp.get(stem(k)) for k in keys} - {None})}
    return res


def strip_block(b: dict) -> dict:
    """Compact copy of a score block for the JSON output (per-cause detail dropped below the top level)."""
    out = {}
    for k, v in b.items():
        if isinstance(v, dict) and "score" in v:
            out[k] = {x: v[x] for x in ("score", "F1_TIoU", "F1_TEXT", "n_images", "text_why")}
            out[k]["F1_c"] = {c: d["F1_c"] for c, d in v["per_class"].items()}
        elif k in ("by_fold", "by_group"):
            out[k] = {g: strip_block(x) for g, x in v.items()}
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------- residual taxonomy / geometry
def residual_tables(pred: dict, gt: dict, keys: list, pool) -> dict:
    """v1 stage5_report.residual_job / residual_tables on the orig-view predictions."""
    import stage5_report as SR
    missing = [k for k in keys if not C.mask_path(*C.parse_key(k)).exists()]
    if missing:                                            # R6: v1 load_mask falls back silently, so assert first
        raise FileNotFoundError(f"{len(missing)} foreground masks missing under {V.V1_CACHE / 'masks'}, e.g. "
                                f"{C.mask_path(*C.parse_key(missing[0]))} (read-only v1 Stage-1 cache)")
    jobs = [(k, pred.get(k, []), gt[k]) for k in keys]
    res = [SR.residual_job(j) for j in jobs] if pool is None else pool.map(SR.residual_job, jobs, chunksize=8)
    tab = SR.residual_tables(res)
    flat = lambda d: {f"{m}:{c}": {cat: {"n": v["n"], "loss": float(v["loss"])} for cat, v in cats.items()}  # noqa
                      for (m, c), cats in d.items()}
    miou = [r[3] for r in res]
    return {"recall": flat(tab["recall"]), "precision": flat(tab["precision"]), "decision": tab["decision"],
            "mask_iou_mean": float(np.mean(miou)) if miou else None}


def corner_offset_sum(res: dict, mod: str) -> float:
    return float(sum(cats.get("corner_offset", {}).get("loss", 0.0)
                     for mc, cats in res["recall"].items() if mc.split(":")[0] == mod))


def geometry_split(pred: dict, gt: dict, keys: list, metrics_fn) -> dict:
    """Per mod / class, over every GT quad with a dominant same-class prediction (largest intersection) at
    IoU >= 0.5: corner_px (mean / p90 corner distance after cyclic alignment) and area_ratio (pred / GT)."""
    import shapely
    acc = collections.defaultdict(lambda: {"corner_px": [], "area_ratio": [], "n_gt": 0, "n_skip": 0, "n_deg": 0})
    for k in keys:
        mod = C.parse_key(k)[1]
        prs = pred.get(k, [])
        for c in ("solar_panel", "hotspot", "crack"):
            gs = [o for o in gt[k] if o["label"] == c]
            a = acc[(mod, c)]
            a["n_gt"] += len(gs)
            ps = [o for o in prs if o["label"] == c and len(o["points"]) == 4]
            if not gs or not ps:
                continue
            Gg = np.array([C.to_shapely(o["points"]) for o in gs], dtype=object)
            Pg = np.array([C.to_shapely(o["points"]) for o in ps], dtype=object)
            inter = shapely.area(shapely.intersection(Gg[:, None], Pg[None, :]))
            ga, pa = shapely.area(Gg), shapely.area(Pg)
            for i, g in enumerate(gs):
                if len(g["points"]) != 4:
                    a["n_skip"] += 1
                    continue
                j = int(np.argmax(inter[i]))
                iou = inter[i, j] / max(ga[i] + pa[j] - inter[i, j], 1e-9)
                if iou < 0.5:
                    continue
                m = metrics_fn(np.asarray(ps[j]["points"], dtype=np.float64),
                               np.asarray(g["points"], dtype=np.float64))
                cp_, ar_ = float(m["corner_px"]), float(m["area_ratio"])
                if not (np.isfinite(cp_) and np.isfinite(ar_)):      # degenerate quad: corner_metrics gives NaN
                    a["n_deg"] += 1
                    continue
                a["corner_px"].append(cp_)
                a["area_ratio"].append(ar_)
    out, per_mod = {}, collections.defaultdict(list)
    for (mod, c), a in sorted(acc.items()):
        if not a["n_gt"]:
            continue
        cp, ar = np.asarray(a["corner_px"]), np.asarray(a["area_ratio"])
        per_mod[mod] += a["corner_px"]
        out[f"{mod}:{c}"] = {"n_gt": a["n_gt"], "n_matched": int(len(cp)), "n_gt_not_quad": a["n_skip"],
                             "n_degenerate": a["n_deg"],
                             "corner_px_mean": float(cp.mean()) if len(cp) else None,
                             "corner_px_p90": float(np.percentile(cp, 90)) if len(cp) else None,
                             "area_ratio_mean": float(ar.mean()) if len(ar) else None,
                             "area_ratio_p50": float(np.median(ar)) if len(ar) else None}
    out["_mod"] = {m: {"n_matched": len(v), "corner_px_mean": float(np.mean(v)) if v else None}
                   for m, v in per_mod.items()}
    return out


def acceptance4(res_v2: dict, res_v1: dict, geo_v2: dict, geo_v1: dict, consensus: dict) -> dict:
    """Section 14 check 4: corner_offset recall-loss sum AND mean corner_px of v2 below v1 (EO like-for-like; IR
    flagged: different folds), + the OOF-vs-test label-free proxy of section 6.3."""
    out = {}
    for mod in ("EO", "IR"):
        e = {"corner_offset_v1": corner_offset_sum(res_v1, mod), "corner_offset_v2": corner_offset_sum(res_v2, mod),
             "corner_px_v1": geo_v1["_mod"].get(mod, {}).get("corner_px_mean"),
             "corner_px_v2": geo_v2["_mod"].get(mod, {}).get("corner_px_mean")}
        if e["corner_px_v1"] is None or e["corner_px_v2"] is None:
            # the two keys are dropped: `v2_run_stage.py check` compares them numerically when all four exist and
            # reports "not machine-readable" (WARN) otherwise
            e = {k: v for k, v in e.items() if k not in ("corner_px_v1", "corner_px_v2")}
            e["status"] = "INFO"
            e["note"] = "no matched GT quads for this modality in the evaluated key set"
        else:
            ok = e["corner_offset_v2"] < e["corner_offset_v1"] and e["corner_px_v2"] < e["corner_px_v1"]
            e["status"] = "PASS" if ok else "WARN"
        if mod == "IR":
            e["note"] = "; ".join(x for x in (e.get("note"), "different folds (v1 leaky folds vs v2 strict folds): "
                                                             "not like-for-like") if x)
        c = (consensus or {}).get(mod) or {}
        e["geom_src"] = c.get("geom_src")
        e["geom_allowed"] = c.get("geom_allowed")
        e["proxy_warnings"] = c.get("warnings")
        out[mod] = e
    return out


# ----------------------------------------------------------------------------- sections
def sec_scores(scores: dict, search_meta: dict) -> list:
    L = ["## 2. OOF 分數（strict folds；以 v1 fastscore 重新計分）", "",
         "A = EO + IR_gray（原圖）；B = 0.7·F1_TIoU(EO + IR_pseudo 陣列影像) + 0.3·F1_TEXT(EO + 全部 IR_pseudo)，"
         "IR_pseudo = 訓練 IR 的 AGC 模擬複本；B_all = 全部 agc 影像都計 TIoU；mix 依 `stage5.objective` 加權。"
         "文字分數用題庫矩陣 S（exact），非題庫句記 0。EO 的 OOF 來自 v1 洩漏 folds，屬樂觀值。", ""]
    rows = []
    for name, s in scores.items():
        for tag in ("A", "B", "B_all"):
            if tag in s:
                b = s[tag]
                pc = b["per_class"]
                rows.append([name, tag, b["score"], b["F1_TIoU"], b["F1_TEXT"], pc["solar_panel"]["F1_c"],
                             pc["hotspot"]["F1_c"], pc["crack"]["F1_c"], b["n_images"], b.get("text_why") or ""])
        if "mix" in s:
            rows.append([name, "mix", s["mix"], "", "", "", "", "", s["n_keys"], s.get("array_note") or ""])
    L += md_table(["variant", "目標", "score", "F1_TIoU", "F1_TEXT", "F1 panel", "F1 hotspot", "F1 crack", "影像數",
                   "備註"], rows)
    if search_meta:
        L += ["`s5v2_search` 自己記錄的目標值（`configs/stage5_v2*_params.json[\"meta\"]`，文字計分方式可能不同）：", ""]
        L += md_table(["variant", "meta"], [[n, short(m, 400)] for n, m in search_meta.items()])
    for name, s in scores.items():
        L += [f"### 2.{list(scores).index(name) + 1} {name}：各 strict fold", ""]
        rows = [[f, b["A"]["score"], b["A"]["F1_TIoU"], b["A"]["F1_TEXT"], b.get("B", {}).get("score"),
                 b.get("B", {}).get("F1_TIoU"), b.get("B", {}).get("F1_TEXT"), b["A"]["n_images"]]
                for f, b in s["by_fold"].items()]
        L += md_table(["fold", "A", "A TIoU", "A TEXT", "B", "B TIoU", "B TEXT", "影像數"], rows)
    if "primary" in scores:
        L += ["### primary：各 group（無異常 GT 的 group 文字分數為 0，請看 TIoU）", ""]
        rows = [[g, b["A"]["F1_TIoU"], b["A"]["per_class"]["solar_panel"]["F1_c"],
                 b["A"]["per_class"]["hotspot"]["F1_c"], b["A"]["per_class"]["crack"]["F1_c"],
                 b.get("B_all", {}).get("F1_TIoU"), b["A"]["n_images"]]
                for g, b in scores["primary"]["by_group"].items()]
        L += md_table(["group", "A TIoU", "F1 panel", "F1 hotspot", "F1 crack", "B_all TIoU", "影像數"], rows)
    return L


def sec_residual(res_v2: dict, res_v1: dict, n_keys: int) -> list:
    L = ["## 3. 定位殘差分類（v1 `residual_job`；v2 primary 與繼承的 v1 OOF 預測並列）", "",
         f"同一組 {n_keys} 張訓練影像、原圖視角。loss = 該類別流失的 recall（或 precision）量之和。"
         "IR 兩邊的 fold 不同（v1 洩漏 folds 對 v2 strict folds），不是同條件比較。", ""]
    for side, title in (("recall", "recall 側（每個 GT）"), ("precision", "precision 側（每個預測）")):
        rows = []
        for mc in sorted(set(res_v2[side]) | set(res_v1[side])):
            cats = sorted(set(res_v2[side].get(mc, {})) | set(res_v1[side].get(mc, {})))
            for cat in cats:
                a, b = res_v1[side].get(mc, {}).get(cat, {}), res_v2[side].get(mc, {}).get(cat, {})
                rows.append([mc, cat, a.get("n", 0), a.get("loss", 0.0), b.get("n", 0), b.get("loss", 0.0),
                             b.get("loss", 0.0) - a.get("loss", 0.0)])
        L += [f"### {title}", ""] + md_table(["mod:class", "類別", "v1 n", "v1 loss", "v2 n", "v2 loss", "v2 − v1"],
                                             rows)
    L += [f"遮罩 IoU（預測聯集對非黑遮罩）平均：v1 {f4(res_v1['mask_iou_mean'])}，v2 {f4(res_v2['mask_iou_mean'])}。", ""]
    return L


def sec_geometry(geo_v2: dict, geo_v1: dict, a4: dict, consensus: dict) -> list:
    L = ["## 4. 幾何：角點誤差與面積比（驗收 4）", "",
         "對每個有主導預測（同類別、交集最大、IoU >= 0.5）的 GT 四邊形：`corner_px` = 循環對齊後四角平均距離，"
         "`area_ratio` = 預測面積 / GT 面積。", ""]
    rows = []
    for mc in sorted(k for k in set(geo_v2) | set(geo_v1) if k != "_mod"):
        a, b = geo_v1.get(mc, {}), geo_v2.get(mc, {})
        rows.append([mc, b.get("n_gt", a.get("n_gt")), a.get("n_matched"), b.get("n_matched"),
                     a.get("corner_px_mean"), b.get("corner_px_mean"), a.get("corner_px_p90"),
                     b.get("corner_px_p90"), a.get("area_ratio_mean"), b.get("area_ratio_mean")])
    L += md_table(["mod:class", "GT", "v1 配對", "v2 配對", "v1 corner_px", "v2 corner_px", "v1 p90", "v2 p90",
                   "v1 area_ratio", "v2 area_ratio"], rows)
    rows = [[m, e["corner_offset_v1"], e["corner_offset_v2"], e.get("corner_px_v1"), e.get("corner_px_v2"), e["status"],
             short(e.get("geom_src")), short(e.get("geom_allowed")), e.get("note") or ""] for m, e in a4.items()]
    L += md_table(["mod", "corner_offset loss v1", "v2", "corner_px v1", "v2", "判定", "geom_src", "geom_allowed",
                   "備註"], rows)
    for mod, c in (consensus or {}).items():
        if not c:
            continue
        L += [f"### {mod} corner consensus（`consensus_{mod}.json`）", ""]
        rows = [[k, short(c.get(k), 200)] for k in ("geom_src", "geom_allowed", "mean_r_v1_mean", "mean_r_default",
                                                    "mean_r_best", "corner_px_default", "corner_px_best", "n",
                                                    "params", "warnings") if k in c]
        for which, d in (c.get("proxy") or {}).items():
            rows.append([f"proxy.{which}", short(d, 400)])
        L += md_table(["欄位", "值"], rows)
    return L


def sec_params(params: dict) -> list:
    L = ["## 5. 各 domain 的決策參數（融合權重、gate、rescue、幾何來源）", ""]
    try:
        import s5v2_decide as D2
        resolve = D2.resolve_params
    except ImportError as e:
        warn(f"s5v2_decide not importable ({e}): parameters shown unresolved")
        resolve = lambda p, d: dict(p.get("global", {}), **p.get(d, {}))  # noqa: E731
    data = {}
    for name, p in params.items():
        data[name] = {d: {k: resolve(p, d).get(k) for k in PARAM_KEYS if k in resolve(p, d)} for d in V.DOMAINS}
        L += [f"### {name}", ""]
        keys = [k for k in PARAM_KEYS if any(k in data[name][d] for d in V.DOMAINS)]
        L += md_table(["參數"] + list(V.DOMAINS), [[k] + [short(data[name][d].get(k)) for d in V.DOMAINS]
                                                  for k in keys])
    return L, data


def render_any(obj, max_rows: int = 60) -> list:
    """Best-effort markdown of a free-form diagnostics object (list of flat dicts / dict of dicts / scalars)."""
    if isinstance(obj, list) and obj and all(isinstance(r, dict) for r in obj):
        cols = list(collections.OrderedDict.fromkeys(k for r in obj for k in r))[:10]
        return md_table(cols, [[short(r.get(c), 60) for c in cols] for r in obj[:max_rows]])
    if isinstance(obj, dict) and obj and all(isinstance(v, dict) for v in obj.values()):
        cols = list(collections.OrderedDict.fromkeys(k for v in obj.values() for k in v))[:9]
        return md_table(["name"] + cols, [[n] + [short(v.get(c), 60) for c in cols]
                                          for n, v in list(obj.items())[:max_rows]])
    if isinstance(obj, dict):
        return md_table(["欄位", "值"], [[k, short(v, 300)] for k, v in list(obj.items())[:max_rows]])
    return [short(obj, 2000), ""]


def _is_domain_map(obj) -> bool:
    """{domain: block}; a map of plain scalars per domain stays one table row."""
    return (isinstance(obj, dict) and bool(obj) and set(obj) <= set(V.DOMAINS)
            and any(isinstance(v, (dict, list)) for v in obj.values()))


def _is_rows(v) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(r, dict) for r in v)


def _top_rows(rows: list, n: int) -> tuple:
    """First n rows of a grid table, best objective first when the rows carry one. -> (rows, note)."""
    if len(rows) <= n:
        return rows, ""
    if all(G.finite(r.get("objective")) for r in rows):
        rows = sorted(rows, key=lambda r: -float(r["objective"]))
        return rows[:n], f"（共 {len(rows)} 列，只列 objective 最高的 {n} 列。）"
    return rows[:n], f"（共 {len(rows)} 列，只列前 {n} 列。）"


def render_block(obj, title: str, max_rows: int = 20) -> list:
    """One block of the search diagnostics: its scalar / small fields as one table, then every list-of-rows field
    (grid tables) as its own table. A list of rows is rendered directly."""
    L = [f"#### {title}", ""]
    if _is_rows(obj):
        rows, note = _top_rows(obj, max_rows)
        return L + render_any(rows, max_rows) + ([note, ""] if note else [])
    if not isinstance(obj, dict):
        return L + [short(obj, 600), ""]
    flat = [[k, short(v, 300)] for k, v in obj.items() if not _is_rows(v)]
    if flat:
        L += md_table(["欄位", "值"], flat)
    for k, v in obj.items():
        if _is_rows(v):
            rows, note = _top_rows(v, max_rows)
            L += [f"`{k}`：", ""] + render_any(rows, max_rows) + ([note, ""] if note else [])
    return L


def render_search_key(name: str, obj) -> list:
    """`stage5_v2_search.json[name]`: per-domain blocks get one readable table per domain (a domain map rendered
    as ONE table squeezes each domain's whole grid into a truncated cell)."""
    if _is_domain_map(obj):
        L = []
        for d in V.DOMAINS:
            if d in obj:
                L += render_block(obj[d], f"{name} / {d}")
        return L
    if isinstance(obj, dict):
        L = []
        flat = [[k, short(v, 300)] for k, v in obj.items() if not (_is_domain_map(v) or _is_rows(v))]
        if flat:
            L += md_table(["欄位", "值"], flat)
        for k, v in obj.items():
            if _is_domain_map(v):
                L += render_search_key(f"{name}.{k}", v)
            elif _is_rows(v):
                L += render_block(v, f"{name}.{k}")
        return L
    return render_any(obj)


def sec_ablations(search: dict | None) -> list:
    L = ["## 6. 消融（`diagnostics/stage5_v2_search.json`；no gate / no rescue / snap off / geom_src / 僅偵測器 / "
         "僅分類器）", ""]
    if not search:
        return L + ["（找不到 `stage5_v2_search.json`。）", ""]
    found = False
    for k in ("ablations", "ablate", "ablation"):
        if k in search:
            L += ["`delta` = 該消融的 domain 目標值減去 primary（`full`）的目標值；負值代表該元件有貢獻。", ""]
            L += render_search_key(k, search[k])
            found = True
    for k in ("gate", "rescue", "variants", "select", "objective", "snap"):
        if k in search:
            L += [f"### search.{k}", ""] + render_search_key(k, search[k])
    if not found:
        L += [f"（檔案中沒有 `ablations` 鍵；現有頂層鍵：{', '.join(list(search)[:30])}。）", ""]
    return L


def gate_rows(d: dict | None) -> list:
    return [[g.get("gate"), g.get("level"), "PASS" if g.get("ok") else "FAIL", short(g.get("value"), 160),
             short(g.get("rule"), 160)] for g in (d or {}).get("gates", [])]


def sec_stages() -> tuple:
    """Stage 1-4 summaries from the other packages' diagnostics (best-effort renderers)."""
    L = ["## 7. Stage 1–4 摘要", ""]
    data = {}
    tv = read_opt(V.MAIN_DIAG / "thermal_v3_validation.json")
    dv = read_opt(V.MAIN_DIAG / "ir_detrend_validation.json")
    data["stage1"] = {"verdict": (tv or {}).get("verdict"), "hard_failed": (tv or {}).get("hard_failed"),
                      "warn_failed": (tv or {}).get("warn_failed"), "fallback": (tv or {}).get("fallback"),
                      "detrend_effective": (dv or {}).get("detrend_effective")}
    L += ["### Stage 1：IR 前處理與 thermal_v3 gates", "",
          f"verdict **{data['stage1']['verdict']}**；HARD 失敗 {short(data['stage1']['hard_failed'])}；"
          f"WARN 失敗 {short(data['stage1']['warn_failed'])}；`fallback` {short(data['stage1']['fallback'])}；"
          f"`detrend_effective` {f4(data['stage1']['detrend_effective'])}。", ""]
    rows, seen = [], set()
    for r in gate_rows(tv) + gate_rows(dv):                # the thermal validation repeats the detrend gates
        sig = json.dumps(r, sort_keys=True, default=str)
        if sig not in seen:
            seen.add(sig)
            rows.append(r)
    if rows:
        L += md_table(["gate", "level", "結果", "value", "rule"], rows)
    s2 = read_opt(V.DIAG / "stage2_v2_report.json")
    pl = read_opt(V.PL_DIR / "summary.json")
    data["stage2"] = {"r2_skip": (pl or {}).get("r2_skip")}
    L += ["### Stage 2：偵測器、候選框、pseudo-labels", "", f"`r2_skip` = {f4(data['stage2']['r2_skip'])}。", ""]
    if pl:
        L += md_table(["pseudo-label summary", "值"], [[k, short(v, 260)] for k, v in list(pl.items())[:30]])
    if s2:
        L += md_table(["stage2_v2_report", "值"], [[k, short(v, 260)] for k, v in list(s2.items())[:30]])
    s3 = read_opt(V.DIAG / "stage3_v2_ablation.json")
    L += ["### Stage 3：IR 分類器 v3", ""]
    if s3:
        L += md_table(["stage3_v2_ablation", "值"], [[k, short(v, 260)] for k, v in list(s3.items())[:30]])
    s4 = read_opt(V.DIAG / "stage4_v2_report.json")
    vp = read_opt(V.CKPT / "vlm_reason_v2" / "vlm_plan.json")
    mb = read_opt(V.CKPT / "vlm_reason_v2" / "mbr_params.json")
    data["stage4"] = {"vlm_plan": vp, "mbr_params": mb}
    L += ["### Stage 4：成因句", ""]
    for title, d in (("vlm_plan", vp), ("mbr_params", mb), ("stage4_v2_report", s4)):
        if d:
            L += md_table([title, "值"], [[k, short(v, 260)] for k, v in list(d.items())[:30]])
    return L, data


def sec_submissions(stats: dict | None, named: dict | None) -> list:
    L = ["## 8. 提交檔、cliff guard、count guard", ""]
    if not stats:
        return L + ["（找不到 `stage5_v2_submit_stats.json`。）", ""]
    files = stats.get("files", {})
    rows = []
    for n, f in files.items():
        d = f["domains"]
        rows.append([f"sub_v2_{n}", f.get("kind"), d["EO"]["cracks"], d["IR_gray"]["hotspots"],
                     d["IR_gray"]["verbatim_n"], d["IR_pseudo"]["hotspots"], d["IR_pseudo"]["images_with_hotspot"],
                     d["IR_gray"]["gate_n"] + d["IR_pseudo"]["gate_n"],
                     d["IR_gray"]["rescue_n"] + d["IR_pseudo"]["rescue_n"], f["hedge_n"], f["hedge_rate"],
                     f["vlm_cover"], f["xmc_n"], f["coverage_n"], f["contradictions"],
                     "PASS" if f["check"]["passed"] else "FAIL"])
    L += md_table(["檔案", "種類", "crack", "gray hotspot", "其中逐字保留", "pseudo hotspot", "pseudo 有 hotspot 影像",
                   "gate", "rescue", "hedge 數", "hedge 率", "vlm_cover", "xmc 改寫", "coverage 改寫", "矛盾",
                   "官方 --check"], rows)
    rows = []
    for n, f in files.items():
        for s, c in (f.get("guard_coverage") or {}).items():
            rows.append([f"sub_v2_{n}", s, c["n"], c["n_verbatim"], c["n_covered"], c["covered_share"]])
    L += ["### 保護集合覆蓋率（`probeC_gray` 必須 100 % 逐字；其餘集合只在該 variant 啟用時才會被補上）", ""]
    L += md_table(["檔案", "集合", "物件數", "逐字相同", "被 hotspot 覆蓋", "覆蓋率"], rows)
    rows = []
    for n, f in files.items():
        cg = f.get("count_guard")
        if cg:
            rows.append([n, f4(cg.get("enabled")), short(cg.get("range")), cg.get("before"), cg.get("after"),
                         len(cg.get("steps", [])), short(cg.get("params_after"), 200),
                         f4(cg.get("count_guard_unreachable"))])
    if rows:
        L += ["### count guard（IR_pseudo hotspot 數量先驗；先收緊 gate 再動 `t_anom`）", ""]
        L += md_table(["variant", "啟用", "範圍", "之前", "之後", "調整步數", "調整後參數", "無法達成"], rows)
    rows = [[f"sub_v2_{n}", short(f["sentences_per_cluster"]), short(f["reason_src_hist"], 200),
             f["verbatim_h0_n"], f["eo_hedge_n"], short(f.get("warnings"), 160)] for n, f in files.items()]
    L += ["### 成因句分布（每個 hotspot cluster 的輸出句數；`verbatim_h0_n` = 逐字保留物件中使用 H0 的數量）", ""]
    L += md_table(["檔案", "每 cluster 句數", "reason_src", "verbatim_h0_n", "eo_hedge_n", "warnings"], rows)
    L += [f"建議上傳順序：{' -> '.join(stats.get('upload_order', []))}。{stats.get('upload_rule', '')}", "",
          f"v1 參考（同一批測試影像）：{short(stats.get('reference'), 400)}", ""]
    if named:
        rows = [[s, e["rule"], e.get("domain"), short(e.get("counts"), 260),
                 "-" if e["rule"] == "vis" else "不在本次執行的影像中" if e.get("in_run") is False
                 else short({k: v for k, v in e.get("status", {}).items() if v != "PASS"} or "PASS")]
                for s, e in named.items()]
        L += ["### 指名影像（`v1_vs_v2_test_audit/named.json`）", ""]
        L += md_table(["影像", "規則", "domain", "各檔 hotspot 數", "v2 檔未通過者"], rows)
    return L


HONESTY = [
    ("IR 偵測器 r1 / r2、IR 候選框（兩個視角）", "strict",
     "對 GT 誠實（r2 由同一 fold 的 r1 權重微調；pseudo-label 只來自測試影像）"),
    ("pseudo-label 蒸餾", "—",
     "**間接洩漏，未消除**：round-1 測試候選框融合了全部 5 個 fold 模型，fold k 的 round-2 偵測器 / v3 分類器所用的 "
     "pseudo-label 因此帶有看過 fold k 驗證 GT 的其他模型的資訊；`crossfit` 只避免測試影像的自我預測。預期影響小，"
     "故 `stage2_v2_report.json` 的 R1 對 R2 OOF 差值是真實增益的上界"),
    ("IR 分類器 v3、`p_tab`、Platt 校準", "strict，cross-fit", "誠實（pseudo-label 列有同上的但書）"),
    ("IR 成因分類器、融合 `(a, g)`、跨模態表", "strict，cross-fit", "誠實，但 `xm_e` 使用 EO v1 OOF `p_anom`（洩漏、有標註）"),
    ("VLM（`reuse_v1`）", "v1 folds", "OOF 機率洩漏，只有 `b` 使用且上限 `b_max_leaky`；測試推論無洩漏"),
    ("EO 偵測器、EO 候選框、EO 分類器、EO 成因句", "v1 folds（166 個 segment 中 38 個被切開）",
     "**樂觀**；EO 決策門檻凍結為 v1 值，只搜尋 snap / offset 幾何；EO 列標記 `oof_leaky_v1` / `fold_src = v1`"),
    ("角點 consensus 參數、`geom_src`", "OOF cluster 有 4（EO）/ 6（IR）個來源，測試 cluster 為 20 / 30",
     "調參時的修剪情境與實際提交不同；以 label-free 的 OOF 對測試 proxy 與 `geom_allowed` 緩解，未消除"),
    ("Stage-5 IR_pseudo domain", "strict，在 AGC 複本上，TIoU 只計陣列影像（>= 28 片）",
     "對 fold 誠實，但這是偽彩色相機的**模擬**（ironbow + AGC + JPEG），不是真實偽彩色資料；測試的 `u3` 用測試自參考，"
     "OOF 用模擬參考"),
    ("pseudo-label 影像的測試列", "只用 held-out fold 模型（`pl_heldout`）", "異常證據沒有自我預測造成的膨脹"),
]
HONESTY_TAIL = ("strict folds 之下仍然存在的樂觀來源：hotspot 成因與 4 個 group（G01–G04）混淆；`hotspot_2`（G03）與 "
                "`crack_2`（G07）是同一片實體模組在多個 segment 中出現；不同 segment 之間仍有 D < 0.12 的跨 fold 影像對"
                "（segment 是 complete-linkage 聚類）。")


def sec_honesty(vlm_mode, r2_skip) -> list:
    L = ["## 9. 誠實評估聲明（合約第 12 節）", ""]
    L += md_table(["元件", "其 OOF 背後模型所用的 folds", "狀態"], [list(r) for r in HONESTY])
    L += [HONESTY_TAIL, "", f"本次執行：`stage4.vlm.mode` = {vlm_mode}；`r2_skip` = {f4(r2_skip)}；"
                            f"schedule = {V.cfg().get('schedule')}；smoke = {f4(V.SMOKE)}。", ""]
    return L


def build_acceptance(stats: dict | None, named: dict | None, a4: dict | None, cfg: dict) -> dict:
    """Machine-readable acceptance table of section 14 (keys "1".."6"); statuses PASS | WARN | FAIL | INFO."""
    files = (stats or {}).get("files", {})
    acc = {}
    lo, hi = cfg["check"]["pseudo_hotspots"]
    prim = files.get("primary")
    if prim:
        n = prim["domains"]["IR_pseudo"]["hotspots"]
        cg = prim.get("count_guard") or {}
        vis = {s: sorted(p.name for p in (AUDIT_DIR / "vis").glob(f"{s}_*.jpg"))
               for s in cfg["stage5"]["audit"]["named"].get("vis", [])}
        acc["1"] = {"status": "INFO" if V.SMOKE else ("PASS" if lo <= n <= hi and not
                                                      cg.get("count_guard_unreachable") else "WARN"),
                    "primary_ir_pseudo_hotspots": n, "range": [lo, hi], "count_guard": cg, "vis": vis,
                    "reference": (stats or {}).get("reference")}
    else:
        acc["1"] = {"status": "FAIL", "note": "sub_v2_primary not in stage5_v2_submit_stats.json"}
    if named:
        bad = {s: {f: st for f, st in e["status"].items() if st != "PASS"} for s, e in named.items()
               if e.get("in_run") and e["rule"] != "vis"}
        bad = {s: b for s, b in bad.items() if b}
        worst = "PASS"
        for s, b in bad.items():
            for f, st in b.items():
                is_variant = f.replace("v2_", "") in VARIANTS
                if st == "FAIL" and is_variant:
                    worst = "FAIL"
                elif worst != "FAIL":
                    worst = "WARN"
        acc["2"] = {"status": worst, "not_pass": bad,
                    "outside_run": [s for s, e in named.items() if not e.get("in_run")]}
    else:
        acc["2"] = {"status": "FAIL", "note": "v1_vs_v2_test_audit/named.json missing (run s5v2_audit.py)"}
    per = {n: {k: f[k] for k in ("hedge_n", "hedge_rate", "vlm_cover", "contradictions", "xmc_n", "coverage_n",
                                 "verbatim_n", "verbatim_h0_n", "eo_hedge_n", "nonverbatim_hotspots")}
           for n, f in files.items()}
    con = sum(v["contradictions"] for v in per.values())
    hedge = max((v["hedge_rate"] for v in per.values()), default=0.0)
    cover = min((v["vlm_cover"] for v in per.values()), default=1.0)
    acc["3"] = {"status": "FAIL" if (con or not per) else ("WARN" if hedge > float(cfg["check"]["max_hedge_rate"])
                                                           or cover < float(cfg["check"]["min_vlm_cover"]) else "PASS"),
                "files": per}
    acc["4"] = a4 if a4 is not None else {"status": "INFO", "note": "geometry sections skipped (--skip-residual)"}
    cov = {n: (f.get("guard_coverage") or {}).get(G.VERBATIM_SET) for n, f in files.items()}
    miss = {n: f.get("clusters_missing") for n, f in files.items() if f.get("clusters_missing")}
    full = bool(cov) and all(c and c["n_verbatim"] == c["n"] for c in cov.values())
    acc["5"] = {"status": "FAIL" if (not full or ("cliff_safe" in miss and not V.SMOKE)) else
                ("WARN" if miss else "PASS"),
                "probeC_gray": {n: (None if c is None else {"n": c["n"], "n_verbatim": c["n_verbatim"]})
                                for n, c in cov.items()}, "clusters_missing": miss}
    vl = V.VIOLATION_LOG
    dirty = vl.exists() and vl.stat().st_size > 0
    acc["6"] = {"status": "FAIL" if dirty else "INFO", "write_guard_violations": bool(dirty),
                "note": "the v1 manifest comparison is done by `v2_run_stage.py check` (step V_check, after this "
                        "report): see diagnostics/run_v2_check.json"}
    return acc


def sec_acceptance(acc: dict) -> list:
    desc = {"1": "偽彩色 hotspot 數量（primary IR_pseudo 嚴格介於 87 與 1091；count guard 範圍）",
            "2": "稀有灰階場景（test_612 / test_147 至少 1 個、test_413 為 0；test_017 僅 WARN）",
            "3": "成因句（非逐字 hotspot 的 hedge 率 0、vlm_cover 100 %、跨模態矛盾 0）",
            "4": "角點貼合（OOF `corner_offset` loss 與 `corner_px` 低於 v1；EO 為同條件比較）",
            "5": "cliff guard（`probeC_gray` 逐字覆蓋 100 %；cliff_safe 每個 hotspot cluster 至少 1 句）",
            "6": "隔離（plan_v1 未被改動、無 write guard 違規）"}
    rows = []
    for k in ("1", "2", "3", "4", "5", "6"):
        a = acc[k]
        if k == "4":
            status = " / ".join(f"{m}: {e.get('status')}" for m, e in a.items() if isinstance(e, dict)) or a.get("status")
            detail = short({m: {x: e.get(x) for x in ("corner_offset_v1", "corner_offset_v2", "corner_px_v1",
                                                      "corner_px_v2")} for m, e in a.items() if isinstance(e, dict)},
                           330)
        else:
            status = a["status"]
            detail = short({x: v for x, v in a.items() if x not in ("status", "count_guard", "vis", "reference")}, 330)
        rows.append([k, desc[k], status, detail])
    L = ["## 1. 驗收表（合約第 14 節）", "",
         "正式判定由 `v2_run_stage.py check` 產生（`diagnostics/run_v2_check.json`）；此表為同一批數字的摘要。"
         + ("**smoke 執行：數值僅供檢查流程，不具意義。**" if V.SMOKE else ""), ""]
    return L + md_table(["#", "檢查", "狀態", "數值"], rows)


# ----------------------------------------------------------------------------- main
def expected_files(cfg5: dict) -> list:
    names = list(VARIANTS)
    if cfg5.get("ladder", {}).get("enable", True):
        names += list(SUB.LADDER)
    return names


def best_effort(title: str, fn, *a):
    """Run a renderer over another package's free-form diagnostics; a failure is reported, never silent."""
    try:
        return fn(*a)
    except Exception as e:                                 # noqa: BLE001 - recorded in the report and on stderr
        tb = traceback.format_exc().strip().splitlines()[-3:]
        warn(f"section '{title}' failed: {type(e).__name__}: {e} | {' / '.join(tb)}")
        return [f"## {title}", "", f"（此節產生失敗：`{type(e).__name__}: {e}`，詳見 warnings。）", ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--skip-residual", action="store_true",
                    help="skip the residual taxonomy / geometry sections (debug; STAGE_5.DONE is then NOT written)")
    args = ap.parse_args()
    t0 = time.time()
    cfg = V.cfg()
    cfg5 = cfg["stage5"]
    workers = max(1, args.workers or int(cfg5.get("workers", 8)))
    data: dict = {"smoke": V.SMOKE, "schedule": cfg.get("schedule"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ---- inputs
    preds, params, search_meta = {}, {}, {}
    for name in VARIANTS:
        p = V.OOF / f"stage5_pred_{name}.json"
        if p.exists():
            preds[name] = V.read_json(p)
        else:
            warn(f"{p} missing (step S5_search): variant {name} is not scored")
        if SUB.PARAM_FILES[name].exists():
            params[name] = V.read_json(SUB.PARAM_FILES[name])
            search_meta[name] = params[name].get("meta")
    if "primary" not in preds:
        raise SystemExit(f"[s5v2_report] {V.OOF / 'stage5_pred_primary.json'} missing - run s5v2_search.py "
                         f"(step S5_search) first")
    gt_all = C.load_gt()
    keys_p = sorted(k for k in split_views(preds["primary"])[0] if k in gt_all)
    if not keys_p:
        raise SystemExit("[s5v2_report] oof/stage5_pred_primary.json has no train key")
    gt = {k: gt_all[k] for k in gt_all}
    gtc = gt_with_causes(gt)
    sent_score = bank_sent_score()
    pool = V.pool(workers) if workers > 1 else None
    try:
        # ---- OOF scores (core)
        scores = {}
        for name, pred in preds.items():
            with V.timed(f"s5v2_report/score/{name}"):
                scores[name] = score_variant(pred, gt, gtc, pool, cfg5, sent_score)
            s = scores[name]
            log(f"{name}: A {s['A']['score']:.4f}  B {s.get('B', {}).get('score', float('nan')):.4f}  "
                f"mix {s.get('mix', float('nan')):.4f}  ({s['n_keys']} keys)")
        if sent_score.miss:
            warn(f"text scoring: {dict(sent_score.miss)} look-ups scored 0 (non-bank sentence / unknown cause)")
        data["oof"] = {n: strip_block(s) for n, s in scores.items()}
        data["oof_search_meta"] = search_meta

        # ---- residual taxonomy + geometry (core)
        res_v2 = res_v1 = geo_v2 = geo_v1 = a4 = None
        consensus = {}
        for mod in ("EO", "IR"):
            p = V.CKPT / "corner_refiner" / f"consensus_{mod}.json"
            consensus[mod] = V.read_json(p) if p.exists() else None
            if consensus[mod] is None:
                warn(f"{p} missing (step S2_corner_study)")
        if not args.skip_residual:
            from v2_corner import corner_metrics            # WP-D
            v2o = split_views(preds["primary"])[0]
            v1o = V.read_json(V.inh("v1_stage5/oof_stage5_pred_primary.json"))
            keys = [k for k in keys_p if k in v1o]
            if len(keys) != len(keys_p):
                warn(f"residual comparison on {len(keys)} of {len(keys_p)} keys (not in the v1 OOF predictions)")
            with V.timed("s5v2_report/residual"):
                res_v2 = residual_tables(v2o, gt, keys, pool)
                res_v1 = residual_tables(v1o, gt, keys, pool)
            with V.timed("s5v2_report/geometry"):
                geo_v2 = geometry_split(v2o, gt, keys, corner_metrics)
                geo_v1 = geometry_split(v1o, gt, keys, corner_metrics)
            a4 = acceptance4(res_v2, res_v1, geo_v2, geo_v1, consensus)
            data.update(residual={"v2": res_v2, "v1": res_v1, "n_keys": len(keys)},
                        geometry={"v2": geo_v2, "v1": geo_v1})
            log(f"acceptance 4: {json.dumps({m: {k: e.get(k) for k in ('corner_offset_v1', 'corner_offset_v2', 'corner_px_v1', 'corner_px_v2', 'status')} for m, e in a4.items()})}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # ---- submissions / audit / acceptance (core)
    stats = read_opt(SUB.STATS_JSON)
    named = read_opt(AUDIT_DIR / "named.json")
    acc = build_acceptance(stats, named, a4, cfg)
    data["acceptance"] = acc

    # ---- markdown
    L = ["# plan_v2 完整報告", "",
         f"產生時間 {data['time']}；schedule `{cfg.get('schedule')}`；smoke = {f4(V.SMOKE)}；樹 `{V.V2}`。"
         "所有提交檔都不會被自動上傳。", ""]
    L += sec_acceptance(acc)
    L += sec_scores(scores, {n: m for n, m in search_meta.items() if m})
    if res_v2 is not None:
        L += sec_residual(res_v2, res_v1, data["residual"]["n_keys"])
        L += sec_geometry(geo_v2, geo_v1, a4, consensus)
    else:
        L += ["## 3–4. 殘差分類與幾何", "", "（以 `--skip-residual` 略過。）", ""]
    out = best_effort("5. 各 domain 的決策參數", sec_params, params)
    if isinstance(out, tuple):
        L += out[0]
        data["params"] = out[1]
    else:
        L += out
    search = read_opt(V.DIAG / "stage5_v2_search.json")
    L += best_effort("6. 消融", sec_ablations, search)
    out = best_effort("7. Stage 1–4 摘要", sec_stages)
    stage_data = {}
    if isinstance(out, tuple):
        L += out[0]
        stage_data = out[1]
    else:
        L += out
    data["stages"] = stage_data
    L += best_effort("8. 提交檔、cliff guard、count guard", sec_submissions, stats, named)
    L += sec_honesty(cfg["stage4"]["vlm"].get("mode"), (stage_data.get("stage2") or {}).get("r2_skip"))
    L += ["## 10. 本報告的 warnings", ""] + ([f"- {w}" for w in WARNINGS] or ["（無）"]) + [""]
    data["warnings"] = list(WARNINGS)
    data["runtime_sec"] = round(time.time() - t0, 1)
    G.write_text_atomic(REPORT_MD, "\n".join(L) + "\n")
    V.write_json(REPORT_DATA, data)
    log(f"report -> {REPORT_MD} ({REPORT_MD.stat().st_size} bytes), data -> {REPORT_DATA}  "
        f"[{data['runtime_sec']}s, {len(WARNINGS)} warnings]")

    # ---- stage flag: only for a complete Stage 5
    files = (stats or {}).get("files", {})
    missing = [n for n in expected_files(cfg5) if n not in files or not SUB.sub_path(n).exists()]
    if missing or args.skip_residual or set(preds) != set(VARIANTS):
        why = (f"submissions missing: {missing}" if missing else
               "--skip-residual" if args.skip_residual else f"OOF predictions of {sorted(set(VARIANTS) - set(preds))} missing")
        flag = C.done_flag("STAGE_5")
        if flag.exists() and (missing or set(preds) != set(VARIANTS)):   # a flag of an earlier, complete run must
            # not vouch for an incomplete Stage 5 (a --skip-residual debug run of a complete stage keeps it)
            V.guard_write(flag).unlink()
            log(f"stale {flag} removed")
        log(f"STAGE_5.DONE NOT written ({why})")
        raise SystemExit(3)
    V.mark_done("STAGE_5", {"submissions": {n: files[n]["sha256"] for n in expected_files(cfg5)},
                            "acceptance": {k: (v.get("status") if "status" in v else
                                               {m: e.get("status") for m, e in v.items() if isinstance(e, dict)})
                                           for k, v in acc.items()},
                            "oof": {n: {"A": s["A"]["score"], "B": s.get("B", {}).get("score"), "mix": s.get("mix")}
                                    for n, s in scores.items()}, "warnings": len(WARNINGS)})
    log("STAGE_5.DONE written")


if __name__ == "__main__":
    sys.exit(main())
