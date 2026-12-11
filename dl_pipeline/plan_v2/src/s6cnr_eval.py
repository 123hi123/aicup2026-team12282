# -*- coding: utf-8 -*-
"""Step C_eval (CPU): the two gates of CNR, the trained challenger of the v20 formula -> diagnostics/cnr_gates.json
+ .md.
A submission (submissions/sub_v2_V20c_cnr.json, cnr.out) is written ONLY when both gates pass; otherwise the formula
stays and the report says so. Nothing is uploaded.

    python -B src/s6cnr_eval.py [--workers N] [--no-check]

G1 (true labels, leave-one-group-out): G01..G04 GT modules on the deterministic eval copy (= the doc-8.4 simulator;
    population and v20 computation exactly as V20_validate (a), pooled over the groups). Each module's CNR score comes
    from the run that never saw its group. Scores: peak, wpeak, mean(wpeak, wpeak_k), v20, CNR, CNR visual-only and
    blend_w = (1 - w) * pct(v20) + w * pct(CNR) (pct over the evaluated population), w in cnr.gate.blend_weights.
    Per-group AUC / AP, mean AP, worst-group AUC, pooled precision of the top 1.5 %. Pass: the best blend (max mean AP;
    ties: the smaller CNR weight) has mean AP >= v20 + g1_min_ap_gain AND worst-group AUC >= v20's - g1_max_auc_loss.
G2 (label-free, test): the pseudo-colour modules of paths.base; CNR from the cross-fit runs (each module scored by the
    model of its fold); temporal consistency (s6v20_validate.consistency over the temporal.search adjacency) of the
    top N = g2_tops. Pass: the G1-best blend's g2_rate at N = g2_n is not below v20's.
Both pass -> the s6v20_select replace procedure (doc 4.1 + 4.2, reasons as V20_select) with the blended ranking, top
n_select, official --check, SHA256SUMS.txt.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s6v20_core as K
import s6v20_select as S
import s6v20_validate as VAL
import s6cnr_data as D
import s6cnr_train as T

C = V.C
OUT_JSON = V.DIAG / "cnr_gates.json"
OUT_MD = V.DIAG / "cnr_gates.md"
STATS_JSON = D.CACHE / "select_stats_cnr.json"
BASE_COLS = ("peak", "wpeak", "mean_w", "v20")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [s6cnr_eval] {msg}", flush=True)


def bname(w: float, vis: bool = False) -> str:
    return f"blend{'vis' if vis else ''}_{float(w):g}"


def blend(v20, cnr, w: float, kind=None) -> np.ndarray:
    """(1 - w) * pct(v20) + w * pct(CNR), pct over the given population (doc-4 pct, NaN -> -inf)."""
    return (1.0 - float(w)) * K.pct(v20, kind) + float(w) * K.pct(cnr, kind)


def load_preds(runs: list, cc: dict | None = None) -> dict:
    """Predictions of every run; exit code 2 when a run is missing or was trained on other C_data products than the
    ones on disk now (data fingerprint of its DONE.json)."""
    out, missing, stale = {}, [], []
    fp = None
    for r in runs:
        p, d = T.pred_path(r), T.run_dir(r) / "DONE.json"
        if not p.exists() or not d.exists():
            missing.append(r)
            continue
        fp = fp or D.data_fingerprint(cc)
        if V.read_json(d).get("data_fingerprint") != fp:
            stale.append(r)
            continue
        out[r] = V.load_df(p)
    if missing:
        print(f"[s6cnr_eval] predictions missing for {missing}: run the GPU steps first (they need the user's "
              f"approval: {T.APPROVAL_ENV}=1 bash src/run_v20.sh --from C_logo_G01 --to C_eval)", flush=True)
        raise SystemExit(2)
    if stale:
        print(f"[s6cnr_eval] predictions of {stale} were made on other C_data products than the current ones (C_data "
              f"was re-run): retrain them (user approval needed: {T.APPROVAL_ENV}=1 bash src/run_v20.sh --from "
              f"C_logo_G01 --to C_cf_f4 --force, then C_eval)", flush=True)
        raise SystemExit(2)
    return out


# ----------------------------------------------------------------------------- G1
def g1_frame(sim: pd.DataFrame, preds: dict, c: dict) -> pd.DataFrame:
    cc = D.ccfg(c)
    groups = list(cc["runs"]["logo_groups"])
    rd, kind = c["neighbours"]["reading"], c["select"].get("argsort_kind")
    s = sim[sim["group"].isin(groups)].reset_index(drop=True)          # V20_validate's population and order
    d = pd.DataFrame({"row": s["row"], "key": s["key"], "group": s["group"], "obj": s["obj"], "hot": s["hot"],
                      "peak": s["peak_c0"], "wpeak": s["wpeak_c0"], f"wpeak_k_{rd}": s["wpeak_k_c0"]})
    d = VAL.add_scores(d, rd, kind)                                      # wpeak_k, mean_w, v20 (doc 4 on the pool)
    p = pd.concat([preds[f"logo_{g}"] for g in groups], ignore_index=True)
    if p["row"].duplicated().any():
        raise RuntimeError("a simulated module was scored by two LOGO runs")
    d = d.merge(p[["row", "run", "cnr", "cnr_vis"]], on="row", how="left", validate="one_to_one")
    if d["cnr"].isna().any():
        raise RuntimeError(f"{int(d['cnr'].isna().sum())} G01..G04 modules without a LOGO score")
    if not (d["run"] == "logo_" + d["group"]).all():
        raise RuntimeError("a module was scored by a LOGO run that trained on its group")
    for w in cc["gate"]["blend_weights"]:
        d[bname(w)] = blend(d["v20"], d["cnr"], w, kind)
        d[bname(w, True)] = blend(d["v20"], d["cnr_vis"], w, kind)
    return d


def g1_cols(cc: dict) -> list:
    ws = cc["gate"]["blend_weights"]
    return list(BASE_COLS) + ["cnr", "cnr_vis"] + [bname(w) for w in ws] + [bname(w, True) for w in ws]


def g1_metrics(d: pd.DataFrame, c: dict) -> dict:
    cc = D.ccfg(c)
    groups = list(cc["runs"]["logo_groups"])
    return {col: VAL.score_block(d, col, groups) for col in g1_cols(cc)}


def g1_decide(blocks: dict, cc: dict) -> dict:
    g = cc["gate"]
    v = blocks["v20"]
    cands = [(float(w), blocks[bname(w)]) for w in g["blend_weights"]]
    best_w, best = max(cands, key=lambda t: (t[1]["mean_ap"] if t[1]["mean_ap"] is not None else -1.0, -t[0]))
    need_ap = v["mean_ap"] + float(g["g1_min_ap_gain"])
    need_auc = v["worst_auc"] - float(g["g1_max_auc_loss"])
    ok_ap = best["mean_ap"] is not None and best["mean_ap"] >= need_ap
    ok_auc = best["worst_auc"] is not None and best["worst_auc"] >= need_auc
    return {"best_w": best_w, "best": bname(best_w), "best_mean_ap": best["mean_ap"],
            "best_worst_auc": best["worst_auc"], "v20_mean_ap": v["mean_ap"], "v20_worst_auc": v["worst_auc"],
            "need_mean_ap": need_ap, "need_worst_auc": need_auc, "pass_ap": bool(ok_ap), "pass_auc": bool(ok_auc),
            "pass": bool(ok_ap and ok_auc)}


def reproduction(blocks: dict, c: dict) -> dict:
    """Eval-copy baselines vs diagnostics/v20_validation.json (same simulator, population and formula -> identical)."""
    p = V.DIAG / "v20_validation.json"
    if not p.exists():
        return {"checked": False}
    rv = V.read_json(p)["a"]["readings"][c["neighbours"]["reading"]]
    dev = {}
    for col in BASE_COLS:
        a, b = blocks[col], rv[col]
        xs = [(a["group_auc"][g], b["group_auc"].get(g)) for g in a["group_auc"]]
        xs += [(a["mean_ap"], b["mean_ap"]), (a["overall_auc"], b["overall_auc"])]
        dev[col] = max((abs(x - y) for x, y in xs if x is not None and y is not None), default=None)
    return {"checked": True, "max_abs_dev": dev,
            "identical": all(v_ is not None and v_ < 1e-9 for v_ in dev.values())}


# ----------------------------------------------------------------------------- G2
def test_index(test: pd.DataFrame, c: dict) -> tuple:
    """(polys {key: [points]}, row {(key, position): row}) of the test modules, rebuilt from paths.base and checked
    against test_meta (same key / object order as C_data)."""
    base, _, _ = K.load_submission(K.resolve(c["paths"]["base"]))
    keys = list(dict.fromkeys(test["key"]))
    mods = K.pseudo_modules(base, keys)
    objs = [(k, int(j)) for k, ms in mods.items() for j, _, _ in ms]
    if objs != list(zip(test["key"], test["obj"].astype(int))):
        raise RuntimeError("test_meta does not match the base submission's pseudo-colour modules - re-run C_data")
    polys = {k: [m[1] for m in ms] for k, ms in mods.items()}
    row, a = {}, 0
    for k, ms in mods.items():
        for i in range(len(ms)):
            row[(k, i)] = a
            a += 1
    return polys, row


def g2_frame(test: pd.DataFrame, preds: dict, c: dict) -> pd.DataFrame:
    cc = D.ccfg(c)
    kind = c["select"].get("argsort_kind")
    nf = int(cc["folds"]["n"])
    p = pd.concat([preds[f"cf_f{k}"] for k in range(nf)], ignore_index=True)
    if p["row"].duplicated().any():
        raise RuntimeError("a test module was scored by two cross-fit runs")
    d = test[["row", "key", "obj", "fold", "pl", "score", "sel", "label"]].rename(columns={"score": "v20"})
    d = d.merge(p[["row", "run", "cnr", "cnr_vis"]], on="row", how="left", validate="one_to_one")
    if d["cnr"].isna().any():
        raise RuntimeError(f"{int(d['cnr'].isna().sum())} test modules without a cross-fit score")
    if not (d["run"] == "cf_f" + d["fold"].astype(str)).all():
        raise RuntimeError("a test module was scored by a cross-fit run of another fold")
    for w in cc["gate"]["blend_weights"]:
        d[bname(w)] = blend(d["v20"], d["cnr"], w, kind)
        d[bname(w, True)] = blend(d["v20"], d["cnr_vis"], w, kind)
    return d


def g2_metrics(d: pd.DataFrame, corr: list, row: dict, cc: dict) -> dict:
    cols = ["v20", "cnr", "cnr_vis"] + [x for w in cc["gate"]["blend_weights"] for x in (bname(w), bname(w, True))]
    return {col: {str(n): VAL.consistency(VAL.topk_mask(d[col].to_numpy(), int(n)), corr, row)
                  for n in cc["gate"]["g2_tops"]} for col in cols}


def g2_decide(cons: dict, best: str, cc: dict) -> dict:
    g = cc["gate"]
    n, rate = str(int(g["g2_n"])), str(g["g2_rate"])
    a, b = cons[best][n][rate], cons["v20"][n][rate]
    ok = a is not None and b is not None and a >= b
    return {"blend": best, "n": int(n), "rate": rate, "blend_value": a, "v20_value": b, "pass": bool(ok)}


def selection_shift(d: pd.DataFrame, col: str, n: int) -> dict:
    """How the blended top n differs from the v20 top n (per fold: a calibration check of the cross-fit models)."""
    a = VAL.topk_mask(d["v20"].to_numpy(), n)
    b = VAL.topk_mask(d[col].to_numpy(), n)
    f = d["fold"].to_numpy()
    return {"overlap": int((a & b).sum()), "n": int(n),
            "per_fold": {str(k): {"v20": int((a & (f == k)).sum()), col: int((b & (f == k)).sum()),
                                  "modules": int((f == k).sum())} for k in sorted(set(f.tolist()))}}


def decide(g1: dict, g2: dict) -> dict:
    ok = bool(g1["pass"] and g2["pass"])
    return {"adopt": ok, "why": "G1 and G2 pass" if ok else
            "; ".join(x for x, p in (("G1 failed", g1["pass"]), ("G2 failed", g2["pass"])) if not p)}


# ----------------------------------------------------------------------------- submission (both gates pass only)
def write_submission(d: pd.DataFrame, col: str, c: dict, check: bool) -> dict:
    cc = D.ccfg(c)
    n = int(cc["gate"]["n_select"])
    base_path = K.resolve(c["paths"]["base"])
    base, raw, compact = K.load_submission(base_path)
    if not compact:
        raise SystemExit(f"{base_path}: not in the compact serialisation of write_submission")
    pseudo = set(K.pseudo_test_keys())
    keys = [k for k in base if k in pseudo]
    top = VAL.topk_mask(d[col].to_numpy(), n)
    sel = {(k, int(j)): bool(s) for k, j, s in zip(d["key"], d["obj"], top)}
    h2, _, _ = K.load_submission(K.resolve(c["paths"]["h2"]))
    h2map, fixed, _ = S.reason_sources(c, base, keys, h2)              # reasons exactly as V20_select (doc 4.1)
    adjf = K.adjacent_frames(K.load_adjacency())
    new, st = S.apply_v20(base, keys, sel, "replace", adjf, h2map, fixed, float(c["temporal"]["iou_same"]))
    S.verify(new, base, keys)
    out = K.resolve(cc["out"])
    st["domains"] = S.domain_counts(new, pseudo)
    st["file"] = S.write_checked(out, new, check)
    st["verify"] = S.verify_bytes(out, raw, keys)
    if check:
        S.update_sums([out])
    st.update({"ranking": col, "n": n, "base": str(base_path)})
    V.write_json(STATS_JSON, K.nan_to_none(st))
    return st


# ----------------------------------------------------------------------------- report
def f3(x, nd=3) -> str:
    return VAL.f3(x, nd)


def render_md(res: dict) -> str:
    cc = res["config"]
    groups = cc["runs"]["logo_groups"]
    g1, g2, dec = res["g1"], res["g2"], res["decision"]
    L = ["# CNR gates: trained challenger vs the v20 formula\n",
         f"Generated by `src/s6cnr_eval.py` on {res['time']}. Config `configs/v20.yaml` `cnr:`; model "
         f"`{cc['model']['timm']}`, tabular branch {cc['tab'].get('enabled', True)}.\n",
         f"**Decision: {'ADOPT the blend ' + g1['decide']['best'] if dec['adopt'] else 'KEEP the v20 formula'}** "
         f"({dec['why']}). " + (f"Submission: `{res['submission']['file']['path']}` (official --check "
                                f"{res['submission']['file']['check'].get('passed')})." if res.get("submission") else
                                "No submission was written."), "",
         "## G1: leave-one-group-out, deterministic eval copy (doc-8.4 simulator), true labels\n",
         "| score | " + " | ".join(f"{g} AUC" for g in groups)
         + " | overall AUC | mean AP | worst AUC | top-1.5 % prec |",
         "|---|" + "---|" * (len(groups) + 4)]
    for col, b in g1["blocks"].items():
        L.append(f"| {col} | " + " | ".join(f3(b["group_auc"].get(g)) for g in groups) +
                 f" | {f3(b['overall_auc'])} | {f3(b['mean_ap'])} | {f3(b['worst_auc'])} | {f3(b['top1.5'], 2)} |")
    gd = g1["decide"]
    L += ["", f"blend_w = (1 - w) pct(v20) + w pct(CNR); blendvis = with the visual-only CNR (tabular input nulled).",
          f"G1: best blend `{gd['best']}` mean AP {f3(gd['best_mean_ap'])} (needs >= {f3(gd['need_mean_ap'])}: "
          f"{'pass' if gd['pass_ap'] else 'FAIL'}), worst-group AUC {f3(gd['best_worst_auc'])} (needs >= "
          f"{f3(gd['need_worst_auc'])}: {'pass' if gd['pass_auc'] else 'FAIL'}) -> "
          f"**{'PASS' if gd['pass'] else 'FAIL'}**.",
          f"Eval-copy baselines vs `diagnostics/v20_validation.json`: {g1['reproduction']}.\n",
          f"## G2: temporal consistency on the test pseudo-colour modules (label-free, cross-fit CNR)\n",
          f"Rate `{g2['decide']['rate']}` (others in the json) of the top N; adjacency `{res['adjacency']}`.\n",
          "| score | " + " | ".join(f"N={n}" for n in cc["gate"]["g2_tops"]) + " |",
          "|---|" + "---|" * len(cc["gate"]["g2_tops"])]
    for col, v in g2["consistency"].items():
        L.append(f"| {col} | " + " | ".join(f3(v[str(n)][g2['decide']['rate']]) for n in cc["gate"]["g2_tops"]) + " |")
    dd = g2["decide"]
    L += ["", f"G2: `{dd['blend']}` {f3(dd['blend_value'])} vs v20 {f3(dd['v20_value'])} at N = {dd['n']} -> "
          f"**{'PASS' if dd['pass'] else 'FAIL'}**. Top-{dd['n']} overlap with v20: {g2['shift']['overlap']}; per fold "
          f"(v20 / blend / modules): " + ", ".join(f"f{k} {v['v20']}/{v[dd['blend']]}/{v['modules']}"
                                                   for k, v in g2["shift"]["per_fold"].items()) + ".\n",
          "## Runs\n",
          "| run | sim pos/neg | pl pos/neg | scored | epochs x steps | final loss | train s | img/s | peak GB |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r, x in res["runs"].items():
        p_ = x["pool"]
        L.append(f"| {r} | {p_['sim_pos']}/{p_['sim_neg']} | {p_['pl_pos']}/{p_['pl_neg']} | {x['n_scored']} | "
                 f"{x['epochs']} x {x['steps'] // max(x['epochs'], 1)} | {f3(x['history'][-1]['loss'], 4)} | "
                 f"{x['sec_train']} | {x['history'][-1]['img_s']} | {x['peak_gb']} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-check", action="store_true", help="skip the official --check of a written submission")
    a = ap.parse_args()
    t0 = time.time()
    c = K.cfg()
    cc = D.ccfg(c)
    sim, test, _ = D.load_meta()
    man = V.read_json(D.MANIFEST)
    base_path = K.resolve(c["paths"]["base"])
    if D.sha256_file(base_path) != man["test"]["base_sha256"]:
        raise SystemExit(f"{base_path} changed since C_data - re-run C_data (and the GPU steps)")
    runs = D.run_ids(cc)
    preds = load_preds(runs, cc)
    d1 = g1_frame(sim, preds, c)
    blocks = g1_metrics(d1, c)
    g1 = {"blocks": blocks, "decide": g1_decide(blocks, cc), "reproduction": reproduction(blocks, c),
          "n_modules": int(len(d1)), "n_hot": int(d1["hot"].sum())}
    log(f"G1: {g1['decide']}")
    d2 = g2_frame(test, preds, c)
    polys, row = test_index(test, c)
    corr = K.correspondences(polys, K.adjacent_frames(K.load_adjacency()), float(c["temporal"]["iou_same"]))
    cons = g2_metrics(d2, corr, row, cc)
    best = g1["decide"]["best"]
    g2 = {"consistency": cons, "decide": g2_decide(cons, best, cc), "n_correspondences": len(corr),
          "shift": selection_shift(d2, best, int(cc["gate"]["n_select"]))}
    log(f"G2: {g2['decide']}")
    dec = decide(g1["decide"], g2["decide"])
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cc, "adjacency": c["temporal"]["search"],
           "g1": g1, "g2": g2, "decision": dec,
           "runs": {r: V.read_json(T.run_dir(r) / "DONE.json") for r in runs}, "submission": None}
    out = K.resolve(cc["out"])
    if dec["adopt"]:
        res["submission"] = write_submission(d2, best, c, not a.no_check)
        log(f"submission -> {res['submission']['file']['path']} (pseudo-colour hotspots "
            f"{res['submission']['pseudo_hotspots']}, check {res['submission']['file']['check'].get('passed')})")
    else:
        log(f"no submission: {dec['why']} - the v20 formula stays")
        if out.exists():
            res["stale_submission_warning"] = f"{out} exists from an earlier evaluation and is NOT endorsed by this one"
    res["sec"] = round(time.time() - t0, 1)
    V.write_json(OUT_JSON, K.nan_to_none(res))
    md = render_md(res) + (f"\n**Warning:** {res['stale_submission_warning']}\n" if res.get("stale_submission_warning")
                           else "")
    V.guard_write(OUT_MD).parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_MD.with_name(f".{OUT_MD.name}.tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(OUT_MD)
    print(md, flush=True)
    log(f"-> {OUT_MD}, {OUT_JSON} [{res['sec']}s]")


if __name__ == "__main__":
    main()
