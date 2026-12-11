# -*- coding: utf-8 -*-
"""run_v1.sh helpers: remaining-time estimate and the end-to-end contract check of a plan tree.

    python src/run_stage.py eta [--mode full|smoke] [--from S --to S] [--print]   # -> <PLAN>/logs/ETA.txt
    python src/run_stage.py check [--folds 0,1,2,3,4] [--strict]                  # -> <PLAN>/diagnostics/run_v1_check.json
    python src/run_stage.py vlm --fold K [--n-folds 5] [--steps train,infer]      # stage4_vlm.py with a budgeted infer_min_p
    AICUP_SMOKE=1 AICUP_PLAN=~/aicup/plan_v1_smoke python src/run_stage.py check --folds 0,1

eta    reads the step plan written by run_v1.sh (logs/run_v1_plan.tsv: id, stage, est_min, kind, cmd) and the per-step
       flags (logs/run_v1/<id>.DONE: measured sec) and writes logs/ETA.txt: remaining time from the build agents'
       estimates, the same scaled by the measured/estimated ratio of the steps finished so far (clamped to
       [0.5, 2]), the next step, per-stage remaining time and the expected finish time.
vlm    runs `stage4_vlm.py --folds K --steps train,infer` with `--set infer_min_p=t`, t = the smallest threshold
       (>= stage4.vlm.min_p_anom) whose estimated VLM inference time over all folds fits AICUP_VLM_INFER_BUDGET_H
       (default 2.5 h, AICUP_VLM_S_PER_ROW default 0.5 s); decision + row table -> logs/run_v1_vlm_budget.json.
check  verifies the inter-stage data contract (src/SCHEMAS.md) on the tables of the current tree (common.PLAN):
         * every table exists and has the SCHEMAS.md columns (exact set for det_raw_polys / reason_mbr, required
           subset for candidates / crop_cls_probs which may carry documented extra columns);
         * no NaN / inf in required numeric columns (documented exceptions: raw_poly / gt_* nulls, f_arch_iou,
           ctx_* of the other modality); probabilities in [0, 1]; cause-probability JSON over clusters_for(label);
         * every polygon is a finite, non-degenerate, order_quad-ordered 4-point quad; raw / candidate quads overshooting
           the image are reported as warnings (Stage 5 clips them), submission polygons must lie inside (+-2 px);
         * fold hygiene: OOF detector rows come from the image's own fold model (fold == fold_of(stem)), OOF stems
           are validation stems of the run folds, stage-3 per-fold OOF predictions only contain that fold's images,
           stage-4 classifier OOF rows carry the image fold;
         * test rows are pooled over all run folds: det_raw_polys has every (model, fold) part, candidates have
           n_src_total = folds x archs x TTAs, stage-3 test p_anom_{arch} == mean of the per-fold predictions;
         * row coverage across stages (crop_cls_probs <-> candidates, reason_mbr <-> crop_cls_probs p_anom >=
           stage4.vlm.min_p_anom, OOF GT rows for every GT object of the validation stems);
         * the three submissions: keys == eval_kit/test_images.csv (same order), labels per modality, 4-point
           in-bounds polygons, non-empty reasons on anomalies, official make_submission.py --check, SHA256SUMS;
         * the Stage-5 report and worst-case visualisations exist;
         * fold comparability: OOF f_fold_frac == 1 / f_vote_fold == f_vote, OOF vs test quantiles of the Stage-5
           candidate features (WARN on a > 1.5x shift; diagnostics/run_v1_feature_shift.json), and the per-fold test
           embeddings of stage 3 (one row per test crop row and fold, fold mean == crop_cls_probs emb_*).
       Exit code 1 if any check FAILs (warnings do not fail).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = Path(os.environ.get("AICUP_PLAN", HERE.parent))
LOGS = PLAN / "logs"
STAGE_ORDER = ["0", "1", "2", "1b", "3", "4", "5", "V"]


# ============================================================================ ETA
def _fmt_h(minutes: float) -> str:
    m = int(round(minutes))
    return f"{m // 60}h{m % 60:02d}m"


def eta(mode: str, frm: str, to: str, show: bool) -> str:
    plan_p = LOGS / "run_v1_plan.tsv"
    if not plan_p.exists():
        return ""
    steps = []
    for ln in plan_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        sid, st, est, kind, cmd = (ln.split("\t") + [""] * 5)[:5]
        steps.append({"id": sid, "stage": st, "est": float(est or 0), "kind": kind, "cmd": cmd})
    lo, hi = STAGE_ORDER.index(frm if frm in STAGE_ORDER else "0"), STAGE_ORDER.index(to if to in STAGE_ORDER else "V")
    steps = [s for s in steps if lo <= STAGE_ORDER.index(s["stage"]) <= hi]
    stage_flag = {"0": "STAGE_0", "1": "STAGE_1", "1b": "STAGE_1B_THERMAL_V2", "2": "STAGE_2", "3": "STAGE_3",
                  "4": "STAGE_4", "5": "STAGE_5"}
    done_est = done_sec = 0.0
    remaining = []
    for s in steps:
        f = LOGS / "run_v1" / f"{s['id']}.DONE"
        if f.exists():
            try:
                d = json.loads(f.read_text())
                if d.get("sec", 0) >= 1:
                    done_sec += float(d["sec"])
                    done_est += s["est"] * 60.0
            except Exception:
                pass
            continue
        if mode == "full" and s["stage"] in stage_flag and (LOGS / f"{stage_flag[s['stage']]}.DONE").exists():
            continue
        remaining.append(s)
    ratio = done_sec / done_est if done_est > 60 else 1.0
    ratio_c = min(2.0, max(0.5, ratio))
    rem = sum(s["est"] for s in remaining)
    now = time.time()
    per_stage = {}
    for s in remaining:
        per_stage[s["stage"]] = per_stage.get(s["stage"], 0.0) + s["est"]
    lines = [f"run_v1 ETA  (updated {time.strftime('%Y-%m-%d %H:%M:%S')}, mode={mode}, PLAN={PLAN})",
             f"steps: {len(steps) - len(remaining)}/{len(steps)} done; measured time of finished steps "
             f"{_fmt_h(done_sec / 60)} (plan estimate for them {_fmt_h(done_est / 60)}, ratio {ratio:.2f})",
             f"remaining (plan estimates)      : {_fmt_h(rem)}  -> finish ~ "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(now + rem * 60))}",
             f"remaining (x measured ratio {ratio_c:.2f}): {_fmt_h(rem * ratio_c)}  -> finish ~ "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(now + rem * ratio_c * 60))}",
             "per stage remaining: " + " | ".join(f"S{k} {_fmt_h(v)}" for k, v in per_stage.items())]
    if remaining:
        nx = remaining[0]
        lines.append(f"next: {nx['id']} ({nx['kind']}, est {nx['est']:g} min): {nx['cmd']}")
    else:
        lines.append("next: - (all steps done)")
    if mode == "smoke":
        lines.append("note: smoke estimates are rough; full-run estimates are in the full plan "
                     "(bash src/run_v1.sh --dry-run)")
    txt = "\n".join(lines) + "\n"
    (LOGS / "ETA.txt").write_text(txt, encoding="utf-8")
    if show:
        print(txt, end="")
    return txt


# ============================================================================ VLM inference budget
VLM_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)


def vlm_budget(n_folds: int) -> dict:
    """Choose stage4.vlm.infer_min_p so that the VLM inference of the whole stage fits the budget.

    Stage 4 runs the 7B VLM on every OOF candidate (once, by its fold adapter) and every test candidate (once per fold
    adapter) with stage-3 p_anom >= infer_min_p (default = min_p_anom 0.05) plus every OOF anomaly GT row; rows below
    the threshold get the classifier-only calibrated fusion of stage4_mbr (softmax(a_clf log p_clf + g_clf log
    prior), fitted separately on the OOF GT rows - not the a / g of the joint VLM fusion).  Focal-loss crop
    classifiers trained on balanced batches are not calibrated to the ~0.6 % anomaly prevalence, so the share of
    candidates above 0.05 is unknown before Stage 3 has run (smoke: ~99 %); at ~0.5 s/row an unbounded threshold could
    add many hours.  Smallest grid threshold whose estimated time <= AICUP_VLM_INFER_BUDGET_H (default 2.5 h; Stage 4's
    own estimate was 1.6 h).  The decision is persisted (logs/run_v1_vlm_budget.json) and reused for every fold as
    long as the stage-4 feature tables are unchanged, so all folds use the same threshold."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(HERE))
    import common as C
    import stage4_common as S4
    sig = {k: [p.stat().st_size, p.stat().st_mtime_ns] for k, p in S4.FEAT.items()}
    out_p = LOGS / "run_v1_vlm_budget.json"
    if out_p.exists():
        old = json.loads(out_p.read_text(encoding="utf-8"))
        if old.get("signature") == sig:
            return old
    v = S4.s4()["vlm"]
    min_p = float(v.get("min_p_anom", 0.05))
    budget_h = float(os.environ.get("AICUP_VLM_INFER_BUDGET_H", "2.5"))
    s_row = float(os.environ.get("AICUP_VLM_S_PER_ROW", "0.5"))       # measured 0.48-0.51 s/row at batch 8
    oof = pd.read_parquet(S4.FEAT["oof"], columns=["source", "p_anom"])
    test = pd.read_parquet(S4.FEAT["test"], columns=["source", "p_anom"])
    n_gt = int((oof["source"] == "gt").sum())
    po = oof.loc[oof["source"] != "gt", "p_anom"].to_numpy(np.float64)
    pt = test["p_anom"].to_numpy(np.float64)
    table = []
    for t in sorted({min_p, *[g for g in VLM_GRID if g >= min_p]}):
        n_o, n_t = int((po >= t).sum()) + n_gt, int((pt >= t).sum())
        table.append({"t": t, "oof_rows": n_o, "test_rows": n_t,
                      "est_h": round(s_row * (n_o + n_folds * n_t) / 3600.0, 2)})
    fit = [r for r in table if r["est_h"] <= budget_h]
    pick = fit[0] if fit else table[-1]
    res = {"infer_min_p": pick["t"], "min_p_anom": min_p, "est_h": pick["est_h"], "budget_h": budget_h,
           "s_per_row": s_row, "n_folds": n_folds, "within_budget": bool(fit), "table": table, "signature": sig,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": C.SMOKE}
    C.write_json(out_p, res)
    return res


def run_vlm(fold: int, n_folds: int, steps: str) -> int:
    """stage4_vlm.py for one fold with the budgeted infer_min_p (see vlm_budget)."""
    import subprocess
    b = vlm_budget(n_folds)
    print(f"[run_stage vlm] infer_min_p={b['infer_min_p']} (min_p_anom {b['min_p_anom']}): est. VLM inference "
          f"{b['est_h']} h of budget {b['budget_h']} h ({'ok' if b['within_budget'] else 'OVER BUDGET at the grid max'})",
          flush=True)
    for r in b["table"]:
        print(f"    t={r['t']:<5g} oof rows {r['oof_rows']:>7d}  test rows {r['test_rows']:>7d}  est {r['est_h']:6.2f} h")
    cmd = [sys.executable, str(HERE / "stage4_vlm.py"), "--folds", str(fold), "--steps", steps]
    if b["infer_min_p"] > b["min_p_anom"]:
        cmd += ["--set", f"infer_min_p={b['infer_min_p']}"]
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(HERE.parent)).returncode


# ============================================================================ CHECK
class Checker:
    def __init__(self):
        self.results = []          # (status, name, detail)

    def ok(self, name, detail=""):
        self.results.append(("PASS", name, str(detail)))

    def fail(self, name, detail=""):
        self.results.append(("FAIL", name, str(detail)))

    def warn(self, name, detail=""):
        self.results.append(("WARN", name, str(detail)))

    def expect(self, cond, name, detail=""):
        (self.ok if cond else self.fail)(name, detail)
        return bool(cond)

    def guard(self, name, fn, *a, **k):
        """Run one check group; an exception is a FAIL of that group, not a crash of the whole check."""
        try:
            return fn(*a, **k)
        except Exception as e:                       # noqa: BLE001 - report and continue
            import traceback
            self.fail(name, f"exception {e!r}: {traceback.format_exc(limit=3)[-600:]}")
            return None


def _quads_ok(polys, mods) -> dict:
    """Quad validation -> {'bad': #structurally invalid (not a finite non-degenerate order_quad-ordered 4x2 quad),
    'oob': #quads reaching > 2 px outside the image, 'max_out': largest overshoot (px), first examples}.
    Raw detector / fused candidate quads of edge modules may legitimately overshoot the frame (Stage 5 clips to the
    image), so callers treat 'oob' as a warning there and as a failure only for submissions.
    Vectorised (the full test det_raw_polys has millions of rows); the ordering test re-implements common.order_quad
    (clockwise by angle about the centroid, starting at min x+y) on the whole array."""
    import numpy as np
    import common as C
    polys, mods = list(polys), np.asarray(list(mods))
    out = {"bad": 0, "oob": 0, "max_out": 0.0, "ex_bad": None, "ex_oob": None}
    if not polys:
        return out
    Q = np.full((len(polys), 4, 2), np.nan)
    for i, p in enumerate(polys):
        try:
            q = np.asarray(json.loads(p), dtype=np.float64)
            if q.shape == (4, 2):
                Q[i] = q
        except Exception:
            pass
    fin = np.isfinite(Q).all(axis=(1, 2))
    Qf = np.where(fin[:, None, None], Q, 0.0)
    x, y = Qf[..., 0], Qf[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))
    c = Qf.mean(axis=1, keepdims=True)
    ang = np.arctan2(Qf[..., 1] - c[..., 1], Qf[..., 0] - c[..., 0])
    P = np.take_along_axis(Qf, np.argsort(ang, axis=1, kind="stable")[..., None], axis=1)
    st = np.argmin(P.sum(axis=2), axis=1)
    R = P[np.arange(len(P))[:, None], (np.arange(4)[None, :] + st[:, None]) % 4]
    ordered = np.isclose(R, Qf, rtol=1e-5, atol=1e-6).all(axis=(1, 2))
    good = fin & (area > 0.5) & ordered
    out["bad"] = int((~good).sum())
    if out["bad"]:
        out["ex_bad"] = polys[int(np.nonzero(~good)[0][0])]
    WH = np.array([C.IMG_WH[m] for m in mods], dtype=np.float64)
    over = np.maximum.reduce([-Qf[..., 0].min(1), -Qf[..., 1].min(1), Qf[..., 0].max(1) - WH[:, 0],
                              Qf[..., 1].max(1) - WH[:, 1], np.zeros(len(Qf))])
    oob = good & (over > 2.0)
    out["oob"] = int(oob.sum())
    if out["oob"]:
        out["max_out"] = round(float(over[oob].max()), 1)
        out["ex_oob"] = polys[int(np.nonzero(oob)[0][0])]
    return out


def _report_quads(ck, name, polys, mods):
    r = _quads_ok(polys, mods)
    ck.expect(r["bad"] == 0, f"{name}: valid ordered 4-point quads", f"{r['bad']} bad, e.g. {r['ex_bad']}")
    if r["oob"]:
        ck.warn(f"{name}: quads overshooting the image (clipped by Stage 5)",
                f"{r['oob']}/{len(polys)} quads, max {r['max_out']} px outside, e.g. {r['ex_oob']}")


def _nan_cols(df, cols) -> dict:
    import numpy as np
    out = {}
    for c in cols:
        if c not in df.columns:
            continue
        v = df[c]
        if v.dtype.kind in "fc":
            n = int((~np.isfinite(v.to_numpy(np.float64))).sum())
        else:
            n = int(v.isna().sum())
        if n:
            out[c] = n
    return out


def run_check(folds: list, strict: bool) -> int:
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(HERE))
    import common as C
    import reasonbank as RB
    import stage2_data as D2
    import thermal_v2 as TV

    ck = Checker()
    t0 = time.time()
    fo = C.fold_of()
    n_tta = 2 if (C.cfg().get("stage2", {}) or {}).get("tta_hflip", True) else 1
    if C.SMOKE:
        val_stems = {f: set(D2.smoke_lists(f)["val"]) for f in folds}
        test_stems = set(D2.smoke_lists(folds[0])["test"])
    else:
        val_stems = {f: set(C.fold_stems(f, "val")) for f in folds}
        test_stems = set(C.stems("test"))
    all_val = set().union(*val_stems.values())
    gt = RB.gt_with_causes(C.load_gt())
    ck.ok("scope", f"PLAN={C.PLAN} SMOKE={C.SMOKE} folds={folds} val_stems={len(all_val)} test_stems={len(test_stems)}")
    T = {}

    def load(which, name):
        p = (C.OOF if which == "oof" else C.TEST_PREDS) / f"{name}.parquet"
        if not p.exists():
            ck.fail(f"{which}/{name}: exists", str(p))
            return None
        df = pd.read_parquet(p)
        ck.ok(f"{which}/{name}: exists", f"{len(df)} rows")
        T[(which, name)] = df
        return df

    def common_ids(which, name, df, allow_split=None):
        sp = "train" if which == "oof" else "test"
        ck.expect((df["split"] == sp).all(), f"{which}/{name}: split == {sp}")
        keys_ok = all(k == C.key_of(s, m, t) for k, s, m, t in zip(df["key"], df["split"], df["mod"], df["stem"]))
        ck.expect(keys_ok, f"{which}/{name}: key == key_of(split, mod, stem)")
        stems = set(df["stem"])
        scope = all_val if which == "oof" else test_stems
        extra = stems - scope
        ck.expect(not extra, f"{which}/{name}: stems within the run's {'validation' if which == 'oof' else 'test'} "
                  f"stems", f"{len(stems)} stems, {len(extra)} outside" + (f" e.g. {sorted(extra)[:3]}" if extra else ""))

    # ------------------------------------------------------------------ Stage 2: det_raw_polys
    RAW = ["key", "split", "mod", "stem", "fold", "arch", "tta", "label", "conf", "poly", "raw_poly"]

    def chk_raw(which):
        df = load(which, "det_raw_polys")
        if df is None:
            return
        ck.expect(sorted(df.columns) == sorted(RAW), f"{which}/det_raw_polys: columns == SCHEMAS",
                  sorted(set(df.columns) ^ set(RAW)))
        common_ids(which, "det_raw_polys", df)
        ck.expect(not _nan_cols(df, RAW[:-1]), f"{which}/det_raw_polys: no NaN (raw_poly may be null)",
                  _nan_cols(df, RAW[:-1]))
        lab_ok = all(lb in C.CLASS_NAMES[m] for lb, m in zip(df["label"], df["mod"]))
        ck.expect(lab_ok, f"{which}/det_raw_polys: label in the modality's classes")
        ck.expect(set(df["arch"]) <= {"seg", "obb"} and set(df["tta"]) <= {"none", "hflip"},
                  f"{which}/det_raw_polys: arch / tta values", f"{set(df['arch'])} {set(df['tta'])}")
        ck.expect(df["conf"].between(0, 1).all(), f"{which}/det_raw_polys: conf in [0,1]")
        ck.expect(df.loc[df["arch"] == "obb", "raw_poly"].isna().all(), f"{which}/det_raw_polys: obb raw_poly null")
        _report_quads(ck, f"{which}/det_raw_polys", df["poly"], df["mod"])
        if which == "oof":
            own = (df["fold"].astype(int) == df["stem"].map(fo).astype(int)).all()
            ck.expect(own, "oof/det_raw_polys: fold == image fold (held-out model only)")
        else:
            have = df.groupby(["mod", "arch"])["fold"].apply(lambda s: sorted(set(int(x) for x in s))).to_dict()
            want = sorted(folds)
            ok = all(have.get((m, a)) == want for m in C.MODS for a in ("seg", "obb"))
            ck.expect(ok, "test/det_raw_polys: every (mod, arch) has predictions of every run fold", have)

    # ------------------------------------------------------------------ Stage 2: candidates
    CAND = ["key", "split", "mod", "stem", "cand_id", "poly", "n_src", "n_src_total", "f_vote", "f_panel_seg",
            "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_max_panel", "f_max_anom", "area", "aspect", "rel_area",
            "mask_frac", "corner_std"]
    CAND_OOF = ["gt_idx", "gt_iou", "gt_label", "gt_cause"]

    def chk_cand(which):
        df = load(which, "candidates")
        if df is None:
            return
        need = CAND + (CAND_OOF if which == "oof" else [])
        miss = [c for c in need if c not in df.columns]
        ck.expect(not miss, f"{which}/candidates: SCHEMAS columns present", miss)
        if which == "test":
            ck.expect(not [c for c in CAND_OOF if c in df.columns], "test/candidates: no GT columns on test")
        extra = [c for c in df.columns if c not in need]
        ck.expect(all(c.startswith("f_") for c in extra), f"{which}/candidates: extra columns are f_* only", extra)
        common_ids(which, "candidates", df)
        nn = _nan_cols(df, [c for c in CAND if c != "poly"] + [c for c in extra if c != "f_arch_iou"]
                       + (["gt_idx", "gt_iou"] if which == "oof" else []))
        ck.expect(not nn, f"{which}/candidates: no NaN in numeric columns (f_arch_iou exempt)", nn)
        ck.expect(not df.duplicated(["key", "cand_id"]).any(), f"{which}/candidates: cand_id unique per key")
        n_tot = n_tta * 2 * (1 if which == "oof" else len(folds))
        ck.expect((df["n_src_total"] == n_tot).all(), f"{which}/candidates: n_src_total == {n_tot}",
                  df["n_src_total"].value_counts().to_dict())
        ck.expect(np.allclose(df["f_vote"], df["n_src"] / df["n_src_total"]) and df["f_vote"].between(0, 1).all(),
                  f"{which}/candidates: f_vote == n_src / n_src_total in [0,1]")
        pc = ["f_panel_seg", "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_max_panel", "f_max_anom", "mask_frac"]
        ck.expect(all(df[c].between(-1e-9, 1 + 1e-9).all() for c in pc), f"{which}/candidates: scores in [0,1]")
        _report_quads(ck, f"{which}/candidates", df["poly"], df["mod"])
        if which == "oof":
            okl = True
            for k, gi, gl in zip(df["key"], df["gt_idx"], df["gt_label"]):
                if gi >= 0 and (gi >= len(gt[k]) or gt[k][gi]["label"] != gl):
                    okl = False
                    break
            ck.expect(okl, "oof/candidates: gt_idx / gt_label consistent with GT")
            ca = df[(df["gt_idx"] >= 0) & df["gt_label"].isin(["crack", "hotspot"])]
            okc = all(gt[k][int(i)].get("cause") == c for k, i, c in zip(ca["key"], ca["gt_idx"], ca["gt_cause"]))
            ck.expect(okc, "oof/candidates: gt_cause == reasonbank cluster of the matched anomaly GT")

    # ------------------------------------------------------------------ OOF vs test feature distributions
    SHIFT_FEATS = ["f_panel_seg", "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_vote", "f_max_panel", "f_max_anom",
                   "corner_std", "rel_area", "f_conf_max", "f_panel_mean", "f_anom_mean", "f_anom_ratio",
                   "f_mean_iou", "f_arch_iou", "f_overlap_max", "f_cover_hi", "f_conf_rank"]

    def chk_shift():
        """Stage-5 inputs must have comparable scales on OOF (one fold model per image) and test (pooled over the fold
        models): Stage-5 thresholds / logistic scorers are tuned on OOF.  Per modality and feature, candidates with
        mask_frac >= 0.5: p50 / p90 / p99 of both; WARN if a test quantile is outside [OOF/1.5 - 0.02, OOF*1.5 + 0.02]
        (smoke: tiny fold models, informative only).  Also the fold-comparability columns on OOF."""
        o, t = T.get(("oof", "candidates")), T.get(("test", "candidates"))
        if o is None or t is None:
            return
        if {"f_fold_frac", "f_vote_fold"} <= set(o.columns):
            ck.expect(np.allclose(o["f_fold_frac"], 1.0) and np.allclose(o["f_vote_fold"], o["f_vote"]),
                      "oof/candidates: f_fold_frac == 1 and f_vote_fold == f_vote (one fold model per OOF image)")
        if "f_fold_frac" in t.columns:
            ck.expect(t["f_fold_frac"].between(0, 1).all() and t["f_vote_fold"].between(0, 1).all(),
                      "test/candidates: f_fold_frac / f_vote_fold in [0,1]",
                      t["f_fold_frac"].value_counts().head(6).to_dict())
        details = {}
        for m in C.MODS:
            om, tm = o[(o["mod"] == m) & (o["mask_frac"] >= 0.5)], t[(t["mod"] == m) & (t["mask_frac"] >= 0.5)]
            if not len(om) or not len(tm):
                continue
            off = []
            for c in SHIFT_FEATS + [x for x in ("p_anom",) if x in om.columns]:
                if c not in om.columns or c not in tm.columns:
                    continue
                qo = np.nanquantile(om[c].to_numpy(np.float64), [0.5, 0.9, 0.99])
                qt = np.nanquantile(tm[c].to_numpy(np.float64), [0.5, 0.9, 0.99])
                details[f"{m}/{c}"] = {"oof": np.round(qo, 4).tolist(), "test": np.round(qt, 4).tolist()}
                bad = [(qv, ov) for qv, ov in zip(qt, qo) if np.isfinite(qv) and np.isfinite(ov)
                       and not (ov / 1.5 - 0.02 <= qv <= ov * 1.5 + 0.02)]
                if bad:
                    off.append(f"{c} test {np.round(qt, 3).tolist()} vs oof {np.round(qo, 3).tolist()}")
            co, ct = T.get(("oof", "crop_cls_probs")), T.get(("test", "crop_cls_probs"))
            if co is not None and ct is not None:            # Stage-3 probabilities of the candidate rows
                co = co[(co["mod"] == m) & (co["source"] == "cand")]
                ct = ct[(ct["mod"] == m) & (ct["source"] == "cand")]
                for c in ("p_anom", "p_anom_convnext", "p_anom_swin"):
                    if c in co.columns and c in ct.columns and len(co) and len(ct):
                        qo = np.nanquantile(co[c].to_numpy(np.float64), [0.5, 0.9, 0.99])
                        qt = np.nanquantile(ct[c].to_numpy(np.float64), [0.5, 0.9, 0.99])
                        details[f"{m}/{c}"] = {"oof": np.round(qo, 4).tolist(), "test": np.round(qt, 4).tolist()}
                        if any(not (ov / 1.5 - 0.02 <= qv <= ov * 1.5 + 0.02) for qv, ov in zip(qt, qo)):
                            off.append(f"{c} test {np.round(qt, 3).tolist()} vs oof {np.round(qo, 3).tolist()}")
            if off:
                ck.warn(f"candidates {m}: OOF vs test quantile shift of Stage-5 input features", "; ".join(off))
            else:
                ck.ok(f"candidates {m}: OOF vs test quantiles of Stage-5 input features comparable")
        C.write_json(C.DIAG / "run_v1_feature_shift.json", details)

    # ------------------------------------------------------------------ Stage 3: crop_cls_probs
    def chk_crop(which):
        df = load(which, "crop_cls_probs")
        if df is None:
            return
        emb = [f"emb_{i}" for i in range(32)]
        need = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "p_anom_convnext", "p_anom_swin",
                "p_anom", "cause_probs", "p_vis", "p_tab", "tv_mode", "tv_n_set", "v2_score"] + emb \
            + list(TV.FEATURE_COLS_IR) + list(TV.FEATURE_COLS_EO)
        miss = [c for c in need if c not in df.columns]
        ck.expect(not miss, f"{which}/crop_cls_probs: SCHEMAS columns present", miss)
        ctx = [c for c in df.columns if c.startswith("ctx_")]
        ck.expect(len(ctx) > 0, f"{which}/crop_cls_probs: ctx_* columns present", len(ctx))
        common_ids(which, "crop_cls_probs", df)
        num = [c for c in need if c not in ("key", "split", "mod", "stem", "source", "cause_probs", "tv_mode")]
        nn = _nan_cols(df, num)
        ck.expect(not nn, f"{which}/crop_cls_probs: no NaN in probabilities / embeddings / v2 columns", nn)
        for m in C.MODS:          # ctx_* must be finite on the row's own modality (NaN allowed for the other one)
            sub = df[df["mod"] == m]
            own = [c for c in ctx if sub[c].notna().any()]
            nn = _nan_cols(sub, own)
            if nn:
                ck.warn(f"{which}/crop_cls_probs: {m} ctx_* NaNs", nn)
        p = ["p_anom_convnext", "p_anom_swin", "p_anom", "p_vis", "p_tab"]
        ck.expect(all(df[c].between(0, 1).all() for c in p), f"{which}/crop_cls_probs: probabilities in [0,1]")
        ck.expect(np.allclose(df["p_anom"], (df["p_anom_convnext"] + df["p_anom_swin"]) / 2, atol=1e-5),
                  f"{which}/crop_cls_probs: p_anom == mean of the two archs")
        eo, ir = df["mod"] == "EO", df["mod"] == "IR"
        z1 = (df.loc[eo, list(TV.FEATURE_COLS_IR) + ["v2_score"]] == 0).all().all()
        z2 = (df.loc[ir, list(TV.FEATURE_COLS_EO)] == 0).all().all()
        ck.expect(z1 and z2, f"{which}/crop_cls_probs: thermal_v2 columns 0.0 on the other modality")
        ck.expect(set(df["tv_mode"]) <= {"base", "replace", "add", "gt_fallback"},
                  f"{which}/crop_cls_probs: tv_mode values", df["tv_mode"].value_counts().to_dict())
        okc, ex = True, None
        for m, s in zip(df["mod"], df["cause_probs"]):
            d = json.loads(s)
            cids = RB.clusters_for(C.ANOM[m])
            if sorted(d) != sorted(cids) or abs(sum(d.values()) - 1) > 1e-3:
                okc, ex = False, s
                break
        ck.expect(okc, f"{which}/crop_cls_probs: cause_probs over clusters_for(label), sums to 1", ex)
        cands = T.get((which, "candidates"))
        if cands is not None:
            cr = df[df["source"] == "cand"]
            a = set(zip(cr["key"], cr["cand_id"]))
            b = set(zip(cands["key"], cands["cand_id"]))
            ck.expect(a == b, f"{which}/crop_cls_probs: one row per Stage-2 candidate",
                      f"{len(a)} rows vs {len(b)} candidates; missing {len(b - a)}, extra {len(a - b)}")
            ck.expect((cr["gt_idx"] == -1).all(), f"{which}/crop_cls_probs: candidate rows have gt_idx -1")
        if which == "oof":
            g = df[df["source"] == "gt"]
            want = {(C.key_of("train", m, s), i) for m in C.MODS for s in all_val
                    for i in range(len(gt[C.key_of("train", m, s)]))}
            have = set(zip(g["key"], g["gt_idx"]))
            ck.expect(have == want, "oof/crop_cls_probs: one GT row per GT object of the validation stems",
                      f"{len(have)} vs {len(want)}; missing {len(want - have)}, extra {len(have - want)}")
            ck.expect((g["cand_id"] == -1).all(), "oof/crop_cls_probs: GT rows have cand_id -1")
        else:
            ck.expect((df["source"] == "cand").all(), "test/crop_cls_probs: only candidate rows")

    def chk_s3_folds():
        """Per-fold stage-3 prediction files: OOF parts only hold the fold's own validation images; test p_anom per
        arch == mean over the run folds' test predictions."""
        import stage3_common as S3
        for mod in C.MODS:
            idx = {s: S3.load_index(s, mod) for s in ("gt", "oof", "test")}
            stem_of = {s: (d.set_index("row")["stem"] if d is not None else None) for s, d in idx.items()}
            for arch in S3.s3()["archs"]:
                acc, cnt = {}, {}
                for f in folds:
                    po, pt = S3.pred_path(mod, arch, f, "oof"), S3.pred_path(mod, arch, f, "test")
                    if not (po.exists() and pt.exists()):
                        ck.fail(f"stage3 preds {mod}/{arch}/fold{f}: OOF + test files exist", f"{po} {pt}")
                        continue
                    z = np.load(po)
                    st = [stem_of[s][int(r)] for s, r in zip(z["set"], z["row"])]
                    bad = [s for s in st if fo[s] != f]
                    ck.expect(not bad, f"stage3 preds {mod}/{arch}/fold{f}: OOF rows only from fold-{f} images",
                              f"{len(st)} rows, {len(bad)} from other folds")
                    z = np.load(pt)
                    for s, r, p in zip(z["set"], z["row"], z["p"]):
                        k = (str(s), int(r))
                        acc[k] = acc.get(k, 0.0) + float(p)
                        cnt[k] = cnt.get(k, 0) + 1
                ct = T.get(("test", "crop_cls_probs"))
                if ct is None or not acc or idx["test"] is None:
                    continue
                ti = idx["test"].set_index("row")
                ok_n = all(c == len(folds) for c in cnt.values())
                ck.expect(ok_n, f"stage3 test {mod}/{arch}: every test row predicted by all {len(folds)} folds",
                          f"counts {sorted(set(cnt.values()))}")
                look = ct[ct["mod"] == mod].set_index(["key", "cand_id"])[f"p_anom_{arch}"]
                diffs = []
                for (s, r), v in acc.items():
                    kk = (ti.at[r, "key"], int(ti.at[r, "cand_id"]))
                    if kk in look.index:
                        diffs.append(abs(float(look.loc[kk]) - v / cnt[(s, r)]))
                mx = max(diffs) if diffs else float("nan")
                ck.expect(diffs and mx < 1e-4, f"stage3 test {mod}/{arch}: p_anom_{arch} == mean over folds",
                          f"{len(diffs)} rows, max |diff| {mx:.2e}")

    # ------------------------------------------------------------------ Stage 4: reason_mbr
    MBR = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "label", "clf_cause_probs",
           "vlm_cause_probs", "cause_probs", "reason", "exp_score", "argmax_cause"]

    def chk_mbr(which):
        df = load(which, "reason_mbr")
        if df is None:
            return
        ck.expect(sorted(df.columns) == sorted(MBR), f"{which}/reason_mbr: columns == SCHEMAS",
                  sorted(set(df.columns) ^ set(MBR)))
        common_ids(which, "reason_mbr", df)
        ck.expect(all(lb == C.ANOM[m] for lb, m in zip(df["label"], df["mod"])), f"{which}/reason_mbr: label")
        ck.expect(df["reason"].map(lambda r: isinstance(r, str) and len(r.strip()) > 0).all(),
                  f"{which}/reason_mbr: non-empty reasons")
        ck.expect(np.isfinite(df["exp_score"].to_numpy(np.float64)).all(), f"{which}/reason_mbr: exp_score finite")
        okc, ex = True, None
        for lb, s, am in zip(df["label"], df["cause_probs"], df["argmax_cause"]):
            d = json.loads(s)
            if not d or not set(d) <= set(RB.clusters_for(lb)) or max(d, key=d.get) != am:
                okc, ex = False, (s, am)
                break
        ck.expect(okc, f"{which}/reason_mbr: cause_probs over clusters_for(label), argmax_cause consistent", ex)
        bank = set(RB.load_bank()["cand_index"])
        nb = int((~df["reason"].isin(bank)).sum())
        ck.expect(nb == 0, f"{which}/reason_mbr: reasons are bank sentences", f"{nb} not in the bank")
        crop = T.get((which, "crop_cls_probs"))
        if crop is not None:
            import stage4_common as S4
            mp = float(S4.s4()["vlm"]["min_p_anom"])
            cr = crop[(crop["source"] == "cand") & (crop["p_anom"] >= mp)]
            want = set(zip(cr["key"], cr["cand_id"]))
            mc = df[df["source"] == "cand"]
            have = set(zip(mc["key"], mc["cand_id"]))
            ck.expect(want <= have, f"{which}/reason_mbr: every candidate with p_anom >= {mp} has a reason",
                      f"{len(have)} rows, {len(want - have)} missing")
        if which == "oof":
            g = df[df["source"] == "gt"]
            want = {(C.key_of("train", m, s), i) for m in C.MODS for s in all_val
                    for i, o in enumerate(gt[C.key_of("train", m, s)]) if o["label"] == C.ANOM[m]}
            have = set(zip(g["key"], g["gt_idx"]))
            ck.expect(want <= have, "oof/reason_mbr: a reason row for every anomaly GT of the validation stems",
                      f"{len(have)} vs {len(want)}; missing {len(want - have)}")

    def chk_s4_folds():
        p = C.OOF / "stage4_clf_probs.parquet"
        if not p.exists():
            ck.fail("oof/stage4_clf_probs: exists", str(p))
            return
        df = pd.read_parquet(p)
        if "fold" in df.columns:
            ok = (df["fold"].astype(int) == df["stem"].map(fo).astype(int)).all()
            ck.expect(ok, "oof/stage4_clf_probs: predicted by the image's own fold model")
        else:
            ck.warn("oof/stage4_clf_probs: no fold column")
        import stage4_common as S4
        for m in C.MODS:          # test cause probabilities = mean over the run folds' classifiers
            cp = S4.CKPT_DIR / f"cause_clf_{m}_calib.json"
            if ck.expect(cp.exists(), f"stage4 cause_clf_{m}_calib.json exists"):
                fl = sorted(int(f) for f in C.read_json(cp).get("folds", []))
                ck.expect(fl == sorted(folds), f"stage4 {m} cause classifier: test = mean over the run folds", fl)
        p = C.OOF / "stage4_vlm_probs.parquet"
        if p.exists():
            v = pd.read_parquet(p)
            if "vlm_fold" in v.columns:
                ok = (v["vlm_fold"].astype(int) == v["stem"].map(fo).astype(int)).all()
                ck.expect(ok, "oof/stage4_vlm_probs: VLM adapter of the image's own fold")
        p = C.TEST_PREDS / "stage4_vlm_probs.parquet"
        if p.exists():
            v = pd.read_parquet(p)
            nf = v["n_folds"].value_counts().to_dict() if "n_folds" in v.columns else {}
            if C.SMOKE:           # smoke caps VLM rows per (fold, split) with different random subsets
                ck.ok("test/stage4_vlm_probs: #fold adapters per row (smoke: capped subsets)", nf)
            else:
                ck.expect(set(nf) == {len(folds)}, f"test/stage4_vlm_probs: every row averaged over {len(folds)} "
                          "fold adapters", nf)

    # ------------------------------------------------------------------ Stage 5: submissions + report
    def chk_subs():
        import hashlib
        import stage5_submit as SB
        keys = C.test_keys()
        names = ["sub_v1_primary.json", "sub_v1_conservative.json", "sub_v1_cliff_safe.json"]
        sums = {}
        sp = C.SUBS / "SHA256SUMS.txt"
        if sp.exists():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    h, n = ln.split()
                    sums[n] = h
        for n in names:
            p = C.SUBS / n
            if not ck.expect(p.exists(), f"submission {n}: exists", str(p)):
                continue
            raw = p.read_bytes()
            ck.expect(not raw.startswith(b"\xef\xbb\xbf"), f"submission {n}: UTF-8 without BOM")
            sub = json.loads(raw.decode("utf-8"))
            ck.expect(list(sub) == keys, f"submission {n}: keys == test_images.csv (same order)",
                      f"{len(sub)} vs {len(keys)}")
            bad, nobj, n_anom, per = [], 0, 0, {}
            for k, objs in sub.items():
                _, m, stem = C.parse_key(k)
                W, H = C.IMG_WH[m]
                if objs and stem not in test_stems:
                    bad.append(f"{k}: predictions outside the run's test stems")
                for o in objs:
                    nobj += 1
                    per[o.get("label")] = per.get(o.get("label"), 0) + 1
                    q = np.asarray(o.get("points"), dtype=np.float64)
                    if o.get("label") not in C.CLASS_NAMES[m]:
                        bad.append(f"{k}: label {o.get('label')}")
                    if q.shape != (4, 2) or not np.isfinite(q).all() or C.poly_area(q) <= 0.5 or \
                            q[:, 0].min() < -2 or q[:, 1].min() < -2 or q[:, 0].max() > W + 2 or q[:, 1].max() > H + 2:
                        bad.append(f"{k}: points {o.get('points')}")
                    if o.get("label") != "solar_panel":
                        n_anom += 1
                        if not (isinstance(o.get("reason"), str) and o["reason"].strip()):
                            bad.append(f"{k}: anomaly without reason")
            ck.expect(not bad, f"submission {n}: labels / quads / reasons valid", f"{len(bad)} bad {bad[:3]}")
            ck.ok(f"submission {n}: content", f"{nobj} objects {per}, {n_anom} anomalies")
            chk = SB.official_check(p)
            ck.expect(chk["passed"], f"submission {n}: official make_submission.py --check", chk["tail"][-2:])
            h = hashlib.sha256(raw).hexdigest()
            ck.expect(sums.get(n) == h, f"submission {n}: SHA256SUMS.txt entry matches")
        rep = C.DIAG / "v1_full_report.md"
        ck.expect(rep.exists() and rep.stat().st_size > 1000, "diagnostics/v1_full_report.md written",
                  rep.stat().st_size if rep.exists() else "missing")
        vis = list((C.DIAG / "worst_cases_vis").glob("*")) if (C.DIAG / "worst_cases_vis").exists() else []
        ck.expect(len(vis) > 0, "diagnostics/worst_cases_vis has images", len(vis))
        for n in ("stage5_best_params.json", "stage5_conservative_params.json", "stage5_cliff_safe_params.json"):
            ck.expect((C.CONFIGS / n).exists(), f"configs/{n} written")

    def chk_emb_folds():
        """test_preds/crop_cls_emb_folds.parquet: one row per (test crop row, stage-3 fold model); the fold mean equals
        the emb_* of crop_cls_probs (same PCA) - Stage 4 averages its predictions over the fold embeddings."""
        p = C.TEST_PREDS / "crop_cls_emb_folds.parquet"
        t = T.get(("test", "crop_cls_probs"))
        if not ck.expect(p.exists(), "test/crop_cls_emb_folds: exists", str(p)) or t is None:
            return
        e = pd.read_parquet(p)
        emb = [f"emb_{i}" for i in range(32)]
        ids = ["key", "source", "cand_id", "gt_idx"]
        ck.expect(sorted(set(e["s3_fold"].astype(int))) == sorted(folds), "test/crop_cls_emb_folds: every run fold",
                  sorted(set(e["s3_fold"].astype(int))))
        cnt = e.groupby(ids).size()
        ck.expect(len(cnt) == len(t) and (cnt == len(folds)).all(),
                  "test/crop_cls_emb_folds: every test crop row once per fold", f"{len(cnt)} ids vs {len(t)} rows")
        mean = e.groupby(ids)[emb].mean().reset_index()
        mm = t[ids + emb].merge(mean, on=ids, suffixes=("", "_m"))
        d = float(np.abs(mm[emb].to_numpy() - mm[[f"{c}_m" for c in emb]].to_numpy()).max()) if len(mm) else 0.0
        ck.expect(d < 1e-3, "test/crop_cls_emb_folds: fold mean == crop_cls_probs emb_*", f"max |diff| {d:.2e}")
        so = T.get(("oof", "crop_cls_probs"))
        if so is not None and len(so):
            r = [float(e[emb[:8]].std().mean()), float(t[emb[:8]].std().mean()), float(so[emb[:8]].std().mean())]
            ck.ok("test emb std (first 8 dims): single fold / fold mean / OOF", np.round(r, 4).tolist())

    for which in ("oof", "test"):
        ck.guard(f"{which}/det_raw_polys", chk_raw, which)
        ck.guard(f"{which}/candidates", chk_cand, which)
        ck.guard(f"{which}/crop_cls_probs", chk_crop, which)
    ck.guard("OOF vs test feature shift", chk_shift)
    ck.guard("stage3 fold files", chk_s3_folds)
    ck.guard("stage3 per-fold test embeddings", chk_emb_folds)
    for which in ("oof", "test"):
        ck.guard(f"{which}/reason_mbr", chk_mbr, which)
    ck.guard("stage4 folds", chk_s4_folds)
    ck.guard("submissions", chk_subs)

    n_fail = sum(r[0] == "FAIL" for r in ck.results)
    n_warn = sum(r[0] == "WARN" for r in ck.results)
    for st, name, det in ck.results:
        print(f"[{st}] {name}" + (f"  -- {det}" if det else ""))
    print(f"\nrun_v1 check: {len(ck.results)} checks, {n_fail} FAIL, {n_warn} WARN ({time.time() - t0:.0f}s)")
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": str(C.PLAN), "smoke": C.SMOKE, "folds": folds,
           "n_fail": n_fail, "n_warn": n_warn,
           "results": [{"status": s, "name": n, "detail": d} for s, n, d in ck.results],
           "table_rows": {f"{w}/{n}": int(len(d)) for (w, n), d in T.items()}}
    C.write_json(C.DIAG / "run_v1_check.json", out)
    return 1 if n_fail or (strict and n_warn) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eta")
    e.add_argument("--mode", default="smoke" if os.environ.get("AICUP_SMOKE") == "1" else "full")
    e.add_argument("--from", dest="frm", default="0")
    e.add_argument("--to", default="V")
    e.add_argument("--print", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--folds", default=None, help="default: smoke 0,1 / full 0..4")
    c.add_argument("--strict", action="store_true", help="warnings fail too")
    v = sub.add_parser("vlm", help="stage4_vlm.py for one fold with the budgeted infer_min_p")
    v.add_argument("--fold", type=int, required=True)
    v.add_argument("--n-folds", type=int, default=None, help="folds whose adapters infer the test set "
                   "(default: smoke 2 / full 5)")
    v.add_argument("--steps", default="train,infer")
    a = ap.parse_args()
    smoke = os.environ.get("AICUP_SMOKE", "0") == "1"
    if a.cmd == "eta":
        eta(a.mode, a.frm, a.to, a.print)
        return 0
    if a.cmd == "vlm":
        return run_vlm(a.fold, a.n_folds or (2 if smoke else 5), a.steps)
    folds = [int(x) for x in (a.folds or ("0,1" if smoke else "0,1,2,3,4")).split(",") if x.strip()]
    return run_check(folds, a.strict)


if __name__ == "__main__":
    sys.exit(main())
