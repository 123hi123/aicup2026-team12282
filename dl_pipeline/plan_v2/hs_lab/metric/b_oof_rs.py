# -*- coding: utf-8 -*-
"""(b) Per-object r(g) / s(p) on the TRAIN out-of-fold predictions (oof/stage5_pred_cliff_safe.json).

Domains: EO (view orig), IR_gray (IR view orig), IR_pseudo (IR view '#agc' = simulated AGC/pseudo-colour copy; same GT).
Writes b_gt_detail.parquet / b_pred_detail.parquet (one row per GT / prediction) and prints the summary tables.
Cross-checks the totals against the team's verified scorer plan_v1/src/fastscore.py.  CPU only, read-only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlib as M  # noqa: E402

sys.path.insert(0, os.path.join(M.HOME, "aicup", "plan_v1", "src"))
import fastscore  # noqa: E402  (read-only import of the verified scorer)

OOF = os.path.join(M.PLAN2, "oof", "stage5_pred_cliff_safe.json")
pred = json.load(open(OOF, encoding="utf-8"))
gt = {}
gt.update(M.load_train_gt("EO"))
gt.update(M.load_train_gt("IR"))
grp = M.groups()


def domain_of(uid):
    if uid.endswith("#agc"):
        return "IR_pseudo"
    return "EO" if "/EO/" in uid else "IR_gray"


g_rows, p_rows = [], []
tot = {}
for uid, pobjs in pred.items():
    key = uid.split("#")[0]
    dom = domain_of(uid)
    gobjs = gt[key]
    for c in M.CLASSES:
        G = M.geoms_of(gobjs, c)
        P = M.geoms_of(pobjs, c)
        if not G and not P:
            continue
        r, r_pi, r_iou, r_cov, s, s_gi, s_iou, s_o, kept = M.class_detail(P, G)
        t = tot.setdefault((dom, c), [0.0, 0, 0.0, 0])
        t[0] += r.sum(); t[1] += len(G); t[2] += s.sum(); t[3] += len(P)
        st = M.stem_of(uid)
        for gi, g in enumerate(G):
            pa = P[r_pi[gi]].area if r_pi[gi] >= 0 else np.nan
            g_rows.append((dom, uid, grp[st], c, gi, g.area if g is not None else 0.0, r[gi], r_iou[gi], r_cov[gi],
                           int(r_pi[gi]), pa))
        for pi, p in enumerate(P):
            ga = G[s_gi[pi]].area if s_gi[pi] >= 0 else np.nan
            p_rows.append((dom, uid, grp[st], c, pi, p.area if p is not None else 0.0, s[pi], s_iou[pi], s_o[pi],
                           bool(kept[pi]), int(s_gi[pi]), ga))
gd = pd.DataFrame(g_rows, columns=["dom", "uid", "group", "cls", "gi", "area", "r", "iou", "cov", "pi", "p_area"])
pdf = pd.DataFrame(p_rows, columns=["dom", "uid", "group", "cls", "pi", "area", "s", "iou", "o", "kept", "gi", "g_area"])
gd.to_parquet(os.path.join(M.WS, "b_gt_detail.parquet"))
pdf.to_parquet(os.path.join(M.WS, "b_pred_detail.parquet"))

# ---- cross-check against fastscore (per domain)
print("== cross-check against plan_v1/src/fastscore.py")
for dom in ("EO", "IR_gray", "IR_pseudo"):
    sub_p = {u.split("#")[0]: v for u, v in pred.items() if domain_of(u) == dom}
    sub_g = {k: gt[k] for k in sub_p}
    ref = fastscore.f1_tiou(sub_p, sub_g, workers=3)["per_class"]
    for c in M.CLASSES:
        if (dom, c) not in tot:
            continue
        f, R, P_ = M.f1_from(*tot[(dom, c)])
        print(f"   {dom:9s} {c:11s} mine F1={f:.6f} R={R:.6f} P={P_:.6f} n_gt={tot[(dom, c)][1]} n_pred={tot[(dom, c)][3]}"
              f" | fastscore F1={ref[c]['F1_c']:.6f}  diff={f - ref[c]['F1_c']:+.2e}")

Q = [.05, .1, .25, .5, .75, .9]
summary = {}
print("\n== per-object quality.  TP prediction = kept by the duplicate rule AND IoU >= 0.5 with its GT (count-TP)")
for dom in ("IR_gray", "IR_pseudo", "EO"):
    for c in M.CLASSES:
        g = gd[(gd.dom == dom) & (gd.cls == c)]
        p = pdf[(pdf.dom == dom) & (pdf.cls == c)]
        if not len(g) and not len(p):
            continue
        tp_p = p[p.kept & (p.iou >= 0.5)]
        tp_g = g[g.iou >= 0.5]
        sr, ss = g.r.sum(), p.s.sum()
        f, R, P_ = M.f1_from(sr, len(g), ss, len(p))
        row = {"n_gt": int(len(g)), "n_pred": int(len(p)), "F1": f, "R": R, "P": P_, "sum_r": float(sr), "sum_s": float(ss),
               "n_tp_pred": int(len(tp_p)), "n_tp_gt": int(len(tp_g)),
               "mean_r_tp": float(tp_g.r.mean()) if len(tp_g) else None,
               "mean_s_tp": float(tp_p.s.mean()) if len(tp_p) else None,
               "mean_iou_tp": float(tp_p.iou.mean()) if len(tp_p) else None,
               "mean_cov_tp": float(tp_g["cov"].mean()) if len(tp_g) else None,
               "mean_o_tp": float(tp_p.o.mean()) if len(tp_p) else None,
               "rho_r_over_s": float(tp_g.r.mean() / tp_p.s.mean()) if len(tp_p) and len(tp_g) else None,
               "share_sum_r_from_nonTP": float(g[g.iou < 0.5].r.sum() / sr) if sr > 0 else None,
               "share_sum_s_from_nonTP": float(p[~(p.kept & (p.iou >= 0.5))].s.sum() / ss) if ss > 0 else None,
               "count_precision": float(len(tp_p) / len(p)) if len(p) else None,
               "count_recall": float(len(tp_g) / len(g)) if len(g) else None,
               "median_area_ratio_pred_over_gt_tp": float((tp_p.area / tp_p.g_area).median()) if len(tp_p) else None,
               "mean_area_ratio_pred_over_gt_tp": float((tp_p.area / tp_p.g_area).mean()) if len(tp_p) else None,
               "r_quantiles_tp": {str(q): float(v) for q, v in tp_g.r.quantile(Q).items()} if len(tp_g) else None,
               "s_quantiles_tp": {str(q): float(v) for q, v in tp_p.s.quantile(Q).items()} if len(tp_p) else None}
        summary[f"{dom}/{c}"] = row
        print(f"\n-- {dom} / {c}: n_gt={row['n_gt']} n_pred={row['n_pred']}  F1={f:.4f} R={R:.4f} P={P_:.4f}")
        if len(tp_p):
            print(f"   count-TP preds={row['n_tp_pred']} (count precision {row['count_precision']:.4f}), matched GT={row['n_tp_gt']}"
                  f" (count recall {row['count_recall']:.4f})")
            print(f"   mean r(TP GT)={row['mean_r_tp']:.4f}  mean s(TP pred)={row['mean_s_tp']:.4f}  mean IoU={row['mean_iou_tp']:.4f}"
                  f"  mean cover I/G={row['mean_cov_tp']:.4f}  mean o={row['mean_o_tp']:.5f}  rho=r/s={row['rho_r_over_s']:.4f}")
            print(f"   area(pred)/area(GT) on TP: median {row['median_area_ratio_pred_over_gt_tp']:.4f} mean {row['mean_area_ratio_pred_over_gt_tp']:.4f}")
            print(f"   r quantiles {[(q, round(v, 3)) for q, v in tp_g.r.quantile(Q).items()]}")
            print(f"   s quantiles {[(q, round(v, 3)) for q, v in tp_p.s.quantile(Q).items()]}")
            print(f"   partial credit from non-TP objects: {row['share_sum_r_from_nonTP']:.5f} of sum r, {row['share_sum_s_from_nonTP']:.5f} of sum s")

print("\n== by group (IR_gray and IR_pseudo), hotspot and panel: n_tp, mean r, mean s, mean IoU, median sqrt(GT area)")
for dom in ("IR_gray", "IR_pseudo"):
    for c in ("hotspot", "solar_panel"):
        g = gd[(gd.dom == dom) & (gd.cls == c) & (gd.iou >= 0.5)]
        p = pdf[(pdf.dom == dom) & (pdf.cls == c) & pdf.kept & (pdf.iou >= 0.5)]
        a = g.groupby("group").agg(n=("r", "size"), mean_r=("r", "mean"), mean_cov=("cov", "mean"),
                                   side=("area", lambda x: float(np.sqrt(x).median())))
        b = p.groupby("group").agg(mean_s=("s", "mean"), mean_iou=("iou", "mean"), mean_o=("o", "mean"),
                                   ar=("area", "size"))
        b["area_ratio"] = (p.area / p.g_area).groupby(p.group).median()
        print(f"\n-- {dom} / {c}")
        print(a.join(b.drop(columns=["ar"])).round(4).to_string())

print("\n== quality vs module size (sqrt of GT area, px), TP only: mean r / mean s / n")
bins = [0, 20, 30, 40, 55, 75, 110, 160, 240, 1e9]
for dom in ("IR_gray", "IR_pseudo", "EO"):
    for c in ("solar_panel", "hotspot", "crack"):
        g = gd[(gd.dom == dom) & (gd.cls == c) & (gd.iou >= 0.5)].copy()
        p = pdf[(pdf.dom == dom) & (pdf.cls == c) & pdf.kept & (pdf.iou >= 0.5)].copy()
        if len(g) < 5:
            continue
        g["b"] = pd.cut(np.sqrt(g.area), bins)
        p["b"] = pd.cut(np.sqrt(p.g_area), bins)
        t = pd.concat([g.groupby("b", observed=True).r.agg(["size", "mean"]).rename(columns={"size": "n_gt", "mean": "mean_r"}),
                       p.groupby("b", observed=True).s.mean().rename("mean_s"),
                       (p.area / p.g_area).groupby(p.b, observed=True).median().rename("area_ratio")], axis=1)
        print(f"\n-- {dom} / {c}")
        print(t.round(4).to_string())
        summary[f"{dom}/{c}/by_size"] = {str(k): {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()}
                                           for k, v in t.to_dict("index").items()}
json.dump(summary, open(os.path.join(M.WS, "b_summary.json"), "w"), indent=1)
print("\nsaved b_summary.json, b_gt_detail.parquet, b_pred_detail.parquet")
