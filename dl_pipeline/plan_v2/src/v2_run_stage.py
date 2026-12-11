# -*- coding: utf-8 -*-
"""run_v2.sh helpers (SCHEMAS_V2.md section 10): step-plan variables, remaining-time estimate, end-to-end check.

    python src/v2_run_stage.py plan-vars                                # shell assignments for run_v2.sh (cfg-driven)
    python src/v2_run_stage.py eta [--mode full|smoke] [--from S --to S] [--print]   # -> <PLAN>/logs/ETA.txt
    python src/v2_run_stage.py check [--strict]                         # -> <PLAN>/diagnostics/run_v2_check.json
    AICUP_SMOKE=1 AICUP_PLAN=~/aicup/plan_v2_smoke python src/v2_run_stage.py check

plan-vars  prints `PV_NAME=value` lines evaluated by run_v2.sh: schedule, VLM mode / test adapters, fold lists,
           driver defaults (run.*) and the per-step time estimates that depend on the schedule (epochs).
eta        fork of v1 run_stage.eta on logs/run_v2_plan.tsv + logs/run_v2/<id>.DONE (stage flags of the shared
           stages 0 / 1 are read from ROOT/plan_v2/logs).
check      fork of v1 run_stage.run_check / Checker for the v2 contract: table schemas / dtypes / NaNs / quads /
           uniqueness, strict-fold hygiene, dataset val lists, EO inheritance, submissions (official --check, probeC
           verbatim coverage, contradictions, hedge rate, VLM cover, named images, pseudo hotspot count, cause
           coverage), Stage-1 gates and the plan_v1 isolation manifest. Exit code 1 if any check FAILs; --strict
           turns the hedge-rate WARN into a FAIL. Each check group is isolated: an exception inside one group is a
           FAIL of that group, the others still run.
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (must be the first project import, rule R2)

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

C = V.C
LOGS = V.LOGS
STAGE_ORDER = ["0", "1", "2", "3", "4", "5", "V"]
STAGE_FLAG = {"0": "STAGE_0", "1": "STAGE_1", "2": "STAGE_2", "3": "STAGE_3", "4": "STAGE_4", "5": "STAGE_5"}
SHARED_STAGES = ("0", "1")                               # their flags live in ROOT/plan_v2/logs (section 1.1)
VARIANTS = ("primary", "high_prec", "cliff_safe")
LADDER = ("L1_pseudo_only", "L2", "L3")

# measured v1 timings (v2.yaml header): seconds per epoch on the 1511-image v1 IR set, start-up minutes per run
S_EPOCH = {"seg": 93.0, "obb": 67.0, "obbg": 67.0}
SET_SCALE = {1: 1.08, 2: 1.45}                           # round-1 set ~1631 imgs; round 2 with pseudo-labels + twins
STARTUP_MIN = 1.5


def stage_flag_path(stage: str) -> Path:
    base = V.MAIN_LOGS if stage in SHARED_STAGES else LOGS
    return base / f"{STAGE_FLAG[stage]}.DONE"


# ============================================================================ plan-vars
def plan_vars() -> dict:
    c = V.cfg()
    run = c.get("run", {})
    mode = "smoke" if V.SMOKE else "full"
    s2, s3, vlm = c["stage2"], c["stage3"], c["stage4"]["vlm"]
    out = {
        "PV_SCHEDULE": c["schedule"],
        "PV_R2_MODE": s2["r2"]["mode"],
        "PV_VLM_MODE": vlm["mode"],
        "PV_TEST_ADAPTERS": " ".join(str(int(j)) for j in vlm["test_adapters"]),
        "PV_FOLDS": ",".join(str(f) for f in V.run_folds()),
        "PV_N_FOLDS": V.n_folds(),
        "PV_WORKERS": int(run.get("workers", 16)),
        "PV_RETRIES": int(run.get("retries", {}).get(mode, 2 if mode == "full" else 1)),
        "PV_RETRY_WAIT": int(run.get("retry_wait_s", {}).get(mode, 90 if mode == "full" else 20)),
        "PV_GPU_WAIT_MB": int(run.get("gpu_wait_mb", 1024)),
        "PV_GPU_WAIT_MAX_MIN": int(run.get("gpu_wait_max_min", {}).get(mode, 30 if mode == "full" else 5)),
        "PV_GPU_LOCK": str(run.get("gpu_lock", V.GPU_LOCK_FILE)),
    }
    for b in V.BRANCHES:                                 # full-mode estimates (minutes) from the schedule's epochs
        e1 = float(s2["r1"]["epochs"][b])
        out[f"PV_EST_R1_{b}"] = round(STARTUP_MIN + e1 * S_EPOCH[b] * SET_SCALE[1] / 60.0)
        e2 = float(s2["r2"]["epochs"][b])
        out[f"PV_EST_R2_{b}"] = round(STARTUP_MIN + e2 * S_EPOCH[b] * SET_SCALE[2] / 60.0)
    k3 = float(s3["epochs"]) * float(s3["normals_per_epoch"]) / (6.0 * 4000.0)   # reduced profile = 1.0
    out["PV_EST_S3_convnext"] = round(6.0 * k3)
    out["PV_EST_S3_swin"] = round(18.0 * k3)
    n_ad = max(1, len(vlm["test_adapters"]))
    out["PV_EST_VLM_A"] = round(float(vlm["infer_budget_h"]) * 60.0 / n_ad + 2.0)
    out["PV_EST_FILL"] = round(float(vlm["fill_max_rows"]) * float(vlm["s_per_row"]) * n_ad / 60.0 + 1.5 * n_ad)
    return out


def print_plan_vars() -> int:
    import shlex
    for k, v in plan_vars().items():
        print(f"{k}={shlex.quote(str(v))}")
    return 0


# ============================================================================ ETA
def _fmt_h(minutes: float) -> str:
    m = int(round(minutes))
    return f"{m // 60}h{m % 60:02d}m"


def eta(mode: str, frm: str, to: str, show: bool) -> str:
    plan_p = LOGS / "run_v2_plan.tsv"
    if not plan_p.exists():
        if show:
            print(f"v2_run_stage eta: {plan_p} missing (run_v2.sh writes it)")
        return ""
    steps = []
    for ln in plan_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        sid, st, est, kind, cmd = (ln.split("\t") + [""] * 5)[:5]
        steps.append({"id": sid, "stage": st, "est": float(est or 0), "kind": kind, "cmd": cmd})
    lo = STAGE_ORDER.index(frm if frm in STAGE_ORDER else "0")
    hi = STAGE_ORDER.index(to if to in STAGE_ORDER else "V")
    steps = [s for s in steps if s["stage"] in STAGE_ORDER and lo <= STAGE_ORDER.index(s["stage"]) <= hi]
    done_est = done_sec = 0.0
    remaining = []
    for s in steps:
        f = LOGS / "run_v2" / f"{s['id']}.DONE"
        if f.exists():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                print(f"v2_run_stage eta: unreadable step flag {f}: {e!r} (counted as done, not timed)",
                      file=sys.stderr)
                d = {}
            if float(d.get("sec", 0) or 0) >= 1:
                done_sec += float(d["sec"])
                done_est += s["est"] * 60.0
            continue
        if mode == "full" and s["stage"] in STAGE_FLAG and stage_flag_path(s["stage"]).exists():
            continue
        remaining.append(s)
    ratio = done_sec / done_est if done_est >= 1800 else 1.0   # < 30 planned minutes measured: not informative
    ratio_c = min(2.0, max(0.5, ratio))
    rem = sum(s["est"] for s in remaining)
    rem_gpu = sum(s["est"] for s in remaining if s["kind"] == "gpu")
    now = time.time()
    per_stage: dict = {}
    for s in remaining:
        per_stage[s["stage"]] = per_stage.get(s["stage"], 0.0) + s["est"]
    lines = [f"run_v2 ETA  (updated {time.strftime('%Y-%m-%d %H:%M:%S')}, mode={mode}, PLAN={V.V2}, "
             f"schedule={os.environ.get('AICUP_V2_SCHEDULE') or 'v2.yaml'})",
             f"steps: {len(steps) - len(remaining)}/{len(steps)} done; measured time of finished steps "
             f"{_fmt_h(done_sec / 60)} (plan estimate for them {_fmt_h(done_est / 60)}, ratio {ratio:.2f})",
             f"remaining (plan estimates)      : {_fmt_h(rem)} (GPU {_fmt_h(rem_gpu)})  -> finish ~ "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(now + rem * 60))}",
             f"remaining (x measured ratio {ratio_c:.2f}): {_fmt_h(rem * ratio_c)}  -> finish ~ "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(now + rem * ratio_c * 60))}",
             "per stage remaining: " + (" | ".join(f"S{k} {_fmt_h(v)}" for k, v in per_stage.items()) or "-")]
    if remaining:
        nx = remaining[0]
        lines.append(f"next: {nx['id']} ({nx['kind']}, est {nx['est']:g} min): {nx['cmd']}")
    else:
        lines.append("next: - (all steps done)")
    if mode == "smoke":
        lines.append("note: smoke estimates are rough; full-run estimates are in the full plan "
                     "(bash src/run_v2.sh --dry-run)")
    txt = "\n".join(lines) + "\n"
    tmp = LOGS / f".ETA.txt.{os.getpid()}.tmp"
    LOGS.mkdir(parents=True, exist_ok=True)
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, LOGS / "ETA.txt")
    if show:
        print(txt, end="")
    return txt


# ============================================================================ CHECK
class Checker:
    def __init__(self):
        self.results = []                                # (status, name, detail)

    def ok(self, name, detail=""):
        self.results.append(("PASS", name, str(detail)))

    def fail(self, name, detail=""):
        self.results.append(("FAIL", name, str(detail)))

    def warn(self, name, detail=""):
        self.results.append(("WARN", name, str(detail)))

    def info(self, name, detail=""):
        self.results.append(("INFO", name, str(detail)))

    def expect(self, cond, name, detail="", level="FAIL"):
        if cond:
            self.ok(name, detail)
        elif level == "WARN":
            self.warn(name, detail)
        else:
            self.fail(name, detail)
        return bool(cond)

    def guard(self, name, fn, *a, **k):
        """Run one check group; an exception is a FAIL of that group, not a crash of the whole check."""
        try:
            return fn(*a, **k)
        except Exception as e:                           # noqa: BLE001 - reported as a FAIL, the check continues
            import traceback
            self.fail(name, f"exception {e!r}: {traceback.format_exc(limit=4)[-900:]}")
            return None


FEATURE_COLS_V3 = ["v3_d99_n", "v3_d95_n", "v3_d90_n", "v3_d80_n", "v3_zknn_d99", "v3_zknn_d95", "v3_zknn_d90",
                   "v3_zknn_d80", "v3_zglob_d90", "v3_hot_excess", "v3_zknn_hot", "v3_white_excess", "g3_axis_ratio",
                   "g3_through_long", "g3_through_short", "g3_n_blobs_norm"]
AUX_COLS_V3 = ["v3_n_px", "v3_p50", "v3_d99", "v3_d95", "v3_d90", "v3_d80", "v3_hot_frac", "v3_white_frac", "v3_n_nb",
               "v3_scale", "v3_thr", "v3_zmax"]
LEGACY_COLS = ["v2_zknn", "v2_dself", "v2_dself_n", "v2_zglob", "v2_sat_frac", "geo_hot_area_frac", "low_res_flag"]
U3_COLS = ["u3_d99", "u3_z95", "u3_hot", "u3_raw", "u_v2", "u3", "v3_score"]
ID_COLS = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx"]

_S, _I, _F, _B, _N, _A = "str", "int", "float", "bool", "num", "any"
RAW_SPEC = {"key": _S, "split": _S, "mod": _S, "stem": _S, "fold": _I, "arch": _S, "tta": _A, "label": _S,
            "conf": _F, "poly": _S, "raw_poly": _A, "branch": _S, "round": _I, "view": _S}
CAND_SPEC = {
    "key": _S, "split": _S, "mod": _S, "stem": _S, "view": _S, "domain": _S, "cand_id": _I, "fold": _I,
    "fold_src": _S, "poly": _S, "poly_mean": _S, "poly_er": _S, "er_shift": _F, "geom_fallback": _B, "n_src": _I,
    "n_src_total": _I, "f_vote": _F, "f_vote_fold": _F, "f_fold_frac": _F,
    **{f"f_{a}_{b}": _F for a in ("panel", "anom", "src") for b in V.BRANCHES},
    "f_max_panel": _F, "f_max_anom": _F, "f_det_n": _F, "f_arch_iou": _F, "f_gray_iou": _F,
    **{c: _N for c in ("area", "aspect", "rel_area", "mask_frac", "corner_std", "f_conf_max", "f_panel_mean",
                       "f_anom_mean", "f_anom_ratio", "f_n_raw", "f_mean_iou", "f_overlap_max", "f_cover_hi",
                       "f_conf_rank", "f_n_cand_img")},
    "corner_mad_px": _F, "n_trim": _I, "pl_heldout": _B, "round": _I}
CAND_OOF_SPEC = {"gt_idx": _N, "gt_iou": _N, "gt_label": _A, "gt_cause": _A}
CAND_NONAN = ["key", "split", "mod", "stem", "view", "domain", "cand_id", "fold", "fold_src", "poly", "poly_mean",
              "poly_er", "f_vote", "f_max_panel", "f_max_anom"] + [f"f_{a}_{b}" for a in ("panel", "anom")
                                                                    for b in V.BRANCHES]
CROP_SPEC = {
    "key": _S, "split": _S, "mod": _S, "stem": _S, "source": _S, "view": _S, "domain": _S, "cand_id": _I,
    "gt_idx": _I, "p_anom_convnext": _F, "p_anom_swin": _F, "p_anom": _F, "p_vis": _F, "p_tab": _F,
    "p_anom_cal": _F, "p_vis_cal": _F, "p_tab_cal": _F, "cause_probs": _A,
    **{f"emb_{i}": _F for i in range(32)}, "tv_mode": _A, "tv_n_set": _N, "n_modules": _N,
    **{c: _F for c in FEATURE_COLS_V3 + AUX_COLS_V3 + LEGACY_COLS + U3_COLS},
    **{c: _F for c in ("eo_rel_L", "eo_rel_L_z", "eo_rel_contrast", "eo_highlight_frac")},
    "pl_heldout": _B, "oof_leaky_v1": _B}
CROP_NONAN = ["key", "split", "mod", "stem", "source", "view", "domain", "cand_id", "gt_idx", "p_anom",
              "p_anom_cal", "p_vis_cal", "p_tab_cal"]
MBR_SPEC = {
    "key": _S, "split": _S, "mod": _S, "stem": _S, "source": _S, "cand_id": _I, "gt_idx": _I, "label": _S,
    "clf_cause_probs": _A, "vlm_cause_probs": _A, "cause_probs": _S, "reason": _S, "exp_score": _N,
    "argmax_cause": _S, "view": _S, "domain": _S, "cause_probs_pre": _A, "xm_e": _B, "xm_e_mod": _B,
    "xm_shift": _N, "pair_eo_crack_p": _N, "pool_reason": _A, "vlm_src": _A, "reason_src": _S, "filled": _B,
    "fill_id": _I}
MBR_NONAN = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "label", "cause_probs", "reason",
             "view", "domain", "reason_src", "fill_id"]
S4F_REQ = ID_COLS + ["view", "domain", "poly", "cause", "gt_iou", "fold", "pool_reason", "vlm_priority"]
CLF_REQ = ID_COLS + ["view", "domain", "clf_cause_probs"]
VLM_REQ = ["key", "source", "cand_id", "gt_idx", "view", "vlm_src"]
PL_REQ = ["key", "stem", "domain", "pl_fold", "cand_id_r1", "poly", "label", "pl_kind", "image_ready", "used_det",
          "v0_hit", "probeb_hit", "f_vote", "f_anom_seg", "f_anom_obb", "f_anom_obbg", "u3", "v3_score", "v3_rank",
          "v3_zmax", "v3_zknn_d99", "v3_zknn_d90", "v3_d95_n", "v3_d99_n", "v3_hot_excess"]
PL_IMG_REQ = ["key", "stem", "domain", "pl_fold", "ready", "used_det", "n_modules", "n_pos", "n_pos_v0", "n_hardneg",
              "n_amb", "cover_iou", "mean_vote", "priority"]
DETREND_REQ = ["key", "split", "stem", "view", "n_quads", "short_med", "long_med", "scale_src", "sigma_px",
               "sigma_rel", "iqr", "s_norm", "gain_ch0", "lo", "hi", "d_open", "d_tophat", "ch1_p999", "ch2_p99",
               "mm_std_pre", "mm_std_post"]
AGC_REQ = ["stem", "n_modules", "k", "k_lo", "k2", "iqr_target", "iqr_pre", "iqr_post", "clip_frac", "frac240_pre",
           "frac240", "frac245", "frac250", "palette", "quality", "pal_err"]
TV3_GT_REQ = ["key", "stem", "view", "domain", "gt_idx", "label", "cause", "group", "fold", "segment", "n_modules"]
TV3_TEST_REQ = ["key", "stem", "domain", "quad_idx", "f_anom_obb_v1"]


def _kind_ok(dtype, kind: str) -> bool:
    if kind == _A:
        return True
    k = getattr(dtype, "kind", "O")
    name = str(dtype).lower()
    if kind == _S:
        return k in "OSU" or name.startswith("string") or name.startswith("large_string")
    if kind == _I:
        return k in "iu"
    if kind == _F:
        return k == "f"
    if kind == _B:
        return k == "b" or name.startswith("bool")
    if kind == _N:
        return k in "iuf"
    raise ValueError(kind)


def _nan_cols(df, cols) -> dict:
    import numpy as np
    out = {}
    for c in cols:
        if c not in df.columns:
            continue
        v = df[c]
        n = int((~np.isfinite(v.to_numpy(np.float64))).sum()) if v.dtype.kind in "fc" else int(v.isna().sum())
        if n:
            out[c] = n
    return out


def _schema(ck: Checker, name: str, df, spec: dict, nonan=(), level="FAIL") -> bool:
    missing = [c for c in spec if c not in df.columns]
    ok = ck.expect(not missing, f"{name}: columns", f"missing {missing}" if missing else f"{len(df.columns)} cols",
                   level)
    bad = {c: str(df[c].dtype) for c, k in spec.items() if c in df.columns and not _kind_ok(df[c].dtype, k)}
    # an all-null object column of an empty / tiny table has no usable dtype: only judge non-empty tables
    if len(df):
        ok &= ck.expect(not bad, f"{name}: dtypes", f"unexpected {bad}" if bad else "", level)
    nn = _nan_cols(df, nonan)
    ok &= ck.expect(not nn, f"{name}: no NaN / null in key and probability columns", nn if nn else "", level)
    return ok


def _require(ck: Checker, name: str, df, cols, level="FAIL") -> bool:
    missing = [c for c in cols if c not in df.columns]
    return ck.expect(not missing, f"{name}: columns", f"missing {missing}" if missing else f"{len(df)} rows", level)


def _quads(polys, mods=None, min_area: float = 1.0) -> dict:
    """Vectorised quad validation (fork of v1 run_stage._quads_ok): 'bad' = not a finite 4x2 quad with area >=
    min_area; 'oob' = reaching > 2 px outside the image (reported only; Stage 5 clips)."""
    import numpy as np
    polys = list(polys)
    out = {"n": len(polys), "bad": 0, "oob": 0, "max_out": 0.0, "ex_bad": None}
    if not polys:
        return out
    Q = np.full((len(polys), 4, 2), np.nan)
    for i, p in enumerate(polys):
        try:
            q = np.asarray(json.loads(p), dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if q.shape == (4, 2):
            Q[i] = q
    fin = np.isfinite(Q).all(axis=(1, 2))
    Qf = np.where(fin[:, None, None], Q, 0.0)
    x, y = Qf[..., 0], Qf[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))
    good = fin & (area >= min_area)
    out["bad"] = int((~good).sum())
    if out["bad"]:
        out["ex_bad"] = str(polys[int(np.nonzero(~good)[0][0])])[:160]
    if mods is not None:
        WH = np.array([C.IMG_WH[m] for m in mods], dtype=np.float64)
        over = np.maximum.reduce([-x.min(1), -y.min(1), x.max(1) - WH[:, 0], y.max(1) - WH[:, 1], np.zeros(len(Qf))])
        oob = good & (over > 2.0)
        out["oob"] = int(oob.sum())
        out["max_out"] = round(float(over[oob].max()), 1) if out["oob"] else 0.0
    return out


def _find_values(node, key: str, skip=()) -> list:
    """Every value stored under `key` anywhere inside a nested dict / list. Sub-trees stored under a key listed in
    `skip` are not descended into (e.g. the per-domain "EO" block of the submit stats: the hedge-rate / VLM-cover
    rules are about IR hotspots only, section 8.4)."""
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k in skip:
                continue
            if k == key:
                out.append(v)
            out += _find_values(v, key, skip)
    elif isinstance(node, list):
        for v in node:
            out += _find_values(v, key, skip)
    return out


def _file_node(stats: dict, name: str):
    """The sub-tree of stage5_v2_submit_stats.json that describes submission `name` (e.g. 'primary')."""
    for root in (stats, stats.get("files") if isinstance(stats, dict) else None,
                 stats.get("submissions") if isinstance(stats, dict) else None):
        if not isinstance(root, dict):
            continue
        for k in (name, f"sub_v2_{name}", f"sub_v2_{name}.json"):
            if isinstance(root.get(k), dict):
                return root[k]
    return None


def _nums(vals, skip=()) -> list:
    """Finite numbers among `vals` (dict values are flattened, keys in `skip` dropped; None / NaN = not reported)."""
    out = []
    for v in vals:
        if isinstance(v, bool):
            out.append(float(v))
        elif isinstance(v, (int, float)):
            if v == v and abs(v) != float("inf"):
                out.append(float(v))
        elif isinstance(v, dict):
            out += _nums([x for k, x in v.items() if k not in skip], skip)
    return out


def sub_path(name: str) -> Path:
    return V.SUBS / f"sub_v2_{name}.json"


def protected_probeC_gray(test_stems: set) -> list:
    """[(key, points, reason)] of the probeC hotspots on gray IR test images (the verbatim cliff-guard set)."""
    sub = V.read_json(V.inh("v1_subs/probeC.json"))
    out = []
    for key, objs in sub.items():
        sp, mod, stem = C.parse_key(key)
        if mod != "IR" or stem not in test_stems or V.is_pseudo(key):
            continue
        for o in objs:
            if o.get("label") == "hotspot":
                out.append((key, o["points"], o.get("reason")))
    return out


def run_check(strict: bool) -> int:
    import numpy as np
    import pandas as pd

    ck = Checker()
    t0 = time.time()
    cfg = V.cfg()
    folds = V.run_folds()
    all_test = set(C.stems("test"))
    run_test = set(V.test_stems())
    T: dict = {}
    ck.info("scope", f"PLAN={V.V2} SMOKE={V.SMOKE} schedule={cfg['schedule']} folds={folds} "
                     f"test_stems={len(run_test)}/{len(all_test)}")

    def load(which: str, name: str, rnd=None, level="FAIL"):
        p = V.tbl(which, name, rnd)
        tag = f"{which}/{'r%d/' % rnd if rnd is not None else ''}{name}"
        if not p.exists():
            (ck.fail if level == "FAIL" else ck.warn)(f"{tag}: exists", f"{p} (step {V.producer_of(p)})")
            return None
        df = pd.read_parquet(p)
        ck.ok(f"{tag}: exists", f"{len(df)} rows")
        T[tag] = df
        return df

    def ids_ok(tag: str, which: str, df):
        sp = "train" if which == "oof" else "test"
        ck.expect(bool((df["split"] == sp).all()), f"{tag}: split == {sp}")
        exp = [C.key_of(s, m, t) for s, m, t in zip(df["split"], df["mod"], df["stem"])]
        ck.expect(bool((df["key"].to_numpy() == np.array(exp, dtype=object)).all()) if len(df) else True,
                  f"{tag}: key == key_of(split, mod, stem)")
        if "domain" in df.columns and "view" in df.columns and len(df):
            u = df[["key", "view"]].drop_duplicates()
            dom = {(k, v): V.domain_of(k, v) for k, v in zip(u["key"], u["view"])}
            exp_d = np.array([dom[(k, v)] for k, v in zip(df["key"], df["view"])], dtype=object)
            n_bad = int((df["domain"].to_numpy() != exp_d).sum())
            ck.expect(n_bad == 0, f"{tag}: domain == V.domain_of(key, view)", f"{n_bad} rows differ")
            if which == "test":
                ck.expect(bool((df["view"] == "orig").all()), f"{tag}: test rows are view 'orig'")
            eo_agc = int(((df["mod"] == "EO") & (df["view"] != "orig")).sum()) if "mod" in df.columns else 0
            ck.expect(eo_agc == 0, f"{tag}: EO rows are view 'orig'", f"{eo_agc} rows")

    # ------------------------------------------------------------------ shared Stage 0 / 1 products
    def chk_shared():
        for st in SHARED_STAGES:
            ck.expect(stage_flag_path(st).exists(), f"{STAGE_FLAG[st]}.DONE (shared, {V.MAIN_LOGS})",
                      "Stage-1 HARD gates passed" if st == "1" else "")
        fo = V.fold_of()
        seg = V.segment_of()
        split = {}
        for s, f in fo.items():
            split.setdefault(seg[s], set()).add(f)
        n_split = sum(len(v) > 1 for v in split.values())
        ck.expect(n_split == 0, "strict folds: 0 segments split across folds", f"{n_split}/{len(split)}")
        ck.expect(set(fo) == set(C.stems("train")), "strict folds: cover every train stem", len(fo))
        for p, req in ((V.V2_CACHE / "ir_detrend_info.parquet", DETREND_REQ),
                       (V.V2_CACHE / "ir_agc" / "agc_info.parquet", AGC_REQ),
                       (V.V2_CACHE / "thermal_v3_train_gt.parquet", TV3_GT_REQ + FEATURE_COLS_V3),
                       (V.V2_CACHE / "thermal_v3_test_ref.parquet", TV3_TEST_REQ + FEATURE_COLS_V3)):
            if ck.expect(p.exists(), f"cache/{p.name}: exists", str(p)):
                _require(ck, f"cache/{p.name}", pd.read_parquet(p), req)
        ep = V.V2_CACHE / "thermal_v3_ecdf.json"
        if ck.expect(ep.exists(), "cache/thermal_v3_ecdf.json: exists", str(ep)):
            e = V.read_json(ep)
            refs = set(e.get("refs", {}))
            ck.expect({"IR_gray", "IR_pseudo", "IR_pseudo_test"} <= refs, "thermal_v3_ecdf: three references", refs)
            ck.info("thermal_v3 fallback (u3 = max(u3_raw, u_v2))", e.get("fallback"))
        for n in ("thermal_v3_validation.json", "ir_detrend_validation.json"):
            p = V.MAIN_DIAG / n
            if ck.expect(p.exists(), f"diagnostics/{n}: exists", str(p)) and n.startswith("ir_detrend"):
                ck.info("detrend_effective (D16)", _find_values(V.read_json(p), "detrend_effective"))

    # ------------------------------------------------------------------ Stage 2
    def chk_raw(which: str):
        df = load(which, "det_raw_polys")
        if df is None:
            return
        tag = f"{which}/det_raw_polys"
        if not _schema(ck, tag, df, RAW_SPEC, ["key", "stem", "fold", "branch", "round", "view", "label", "conf",
                                                 "poly"]):
            return
        ck.expect(bool((df["mod"] == "IR").all()), f"{tag}: IR rows only (EO stays in inherited/)")
        ck.expect(bool((df["round"] == 2).all()), f"{tag}: round-2 rows only")
        ck.expect(set(df["branch"]) <= set(V.BRANCHES), f"{tag}: branches", sorted(set(df["branch"])))
        ck.expect(bool(((df["conf"] >= 0) & (df["conf"] <= 1)).all()), f"{tag}: conf in [0, 1]")
        q = _quads(df["poly"], df["mod"])
        (ck.warn if q["bad"] else ck.ok)(f"{tag}: degenerate raw quads (counted, dropped by the fusion)",
                                         f"{q['bad']}/{q['n']}" + (f", e.g. {q['ex_bad']}" if q["bad"] else ""))
        if which == "oof":
            fo = V.fold_of()
            own = df["stem"].map(fo)
            ck.expect(bool((df["fold"] == own).all()), f"{tag}: rows come from the image's strict-fold model",
                      f"{int((df['fold'] != own).sum())} rows differ")
            ck.expect(set(df["view"]) == set(V.VIEWS), f"{tag}: both views present", sorted(set(df["view"])))
            cnt = df.groupby(["branch", "view"])["fold"].nunique()
            ck.expect(bool((cnt == len(folds)).all()), f"{tag}: every (branch, view) has {len(folds)} folds",
                      cnt.to_dict())
        else:
            ck.expect(set(df["stem"]) <= run_test, f"{tag}: stems within the run's test stems")
            cnt = df.groupby("branch")["fold"].nunique()
            ck.expect(len(cnt) == len(V.BRANCHES) and bool((cnt == len(folds)).all()),
                      f"{tag}: {len(V.BRANCHES)} branches x {len(folds)} fold models", cnt.to_dict())

    def chk_cand(which: str, rnd=None):
        df = load(which, "candidates", rnd)
        if df is None:
            return
        tag = f"{which}/{'r%d/' % rnd if rnd is not None else ''}candidates"
        spec = dict(CAND_SPEC, **(CAND_OOF_SPEC if which == "oof" else {}))
        if not _schema(ck, tag, df, spec, CAND_NONAN):
            return
        ids_ok(tag, which, df)
        dup = int(df.duplicated(["key", "view", "cand_id"]).sum())
        ck.expect(dup == 0, f"{tag}: (key, view, cand_id) unique", f"{dup} duplicates")
        for col in ("poly", "poly_mean", "poly_er"):
            q = _quads(df[col], df["mod"])
            ck.expect(q["bad"] == 0, f"{tag}: {col} quads valid (area >= 1)",
                      f"{q['bad']}/{q['n']} bad" + (f", e.g. {q['ex_bad']}" if q["bad"] else ""))
            if q["oob"]:
                ck.info(f"{tag}: {col} quads overshooting the image (clipped by Stage 5)",
                        f"{q['oob']}/{q['n']}, max {q['max_out']} px")
        for c in ["f_vote"] + [f"f_{a}_{b}" for a in ("panel", "anom") for b in V.BRANCHES]:
            v = df[c].to_numpy(np.float64)
            ck.expect(bool(((v >= -1e-6) & (v <= 1 + 1e-6)).all()), f"{tag}: {c} in [0, 1]",
                      f"min {v.min() if len(v) else 0:.4g} max {v.max() if len(v) else 0:.4g}")
        ir, eo = df[df["mod"] == "IR"], df[df["mod"] == "EO"]
        ck.expect(bool((ir["fold_src"] == "strict").all()), f"{tag}: IR rows fold_src == 'strict'")
        if rnd is not None:
            ck.expect(len(eo) == 0, f"{tag}: round-{rnd} table is IR only", f"{len(eo)} EO rows")
            ck.expect(bool((df["round"] == rnd).all()), f"{tag}: round == {rnd}")
        else:
            ck.expect(bool((eo["fold_src"] == "v1").all()) and len(eo) > 0, f"{tag}: EO rows fold_src == 'v1'",
                      f"{len(eo)} EO rows")
            ck.expect(bool((ir["round"] == 2).all()) and bool((eo["round"] == 0).all()),
                      f"{tag}: round == 2 (IR) / 0 (EO)")
        if which == "oof":
            own = ir["stem"].map(V.fold_of())
            ck.expect(bool((ir["fold"] == own).all()), f"{tag}: IR fold == V.fold_of()[stem] (strict folds)",
                      f"{int((ir['fold'] != own).sum())} rows differ")
            if len(eo):
                own1 = eo["stem"].map(V.v1_fold_of())
                ck.expect(bool((eo["fold"] == own1).all()), f"{tag}: EO fold == v1 fold of the stem",
                          f"{int((eo['fold'] != own1).sum())} rows differ")
            if rnd is None:
                ck.expect(set(ir["view"]) == set(V.VIEWS), f"{tag}: IR rows in both views", sorted(set(ir["view"])))
            val = set().union(*(set(V.fold_lists(f)[1]) for f in folds))
            extra = set(ir["stem"]) - val
            ck.expect(not extra, f"{tag}: IR stems within the run's strict validation stems",
                      f"{len(extra)} outside, e.g. {sorted(extra)[:3]}")
        else:
            ck.expect(bool((df["fold"] == -1).all()), f"{tag}: test rows fold == -1")
            ck.expect(set(ir["stem"]) <= run_test, f"{tag}: IR stems within the run's test stems")
        if rnd is None and len(eo):                      # EO inheritance (section 6.3)
            v1c = pd.read_parquet(V.inh(f"v1_eo_det_oof/{which}_candidates.parquet"), columns=["key", "mod", "cand_id"])
            v1c = v1c[v1c["mod"] == "EO"]
            if V.SMOKE:
                v1c = v1c[v1c["key"].isin(set(eo["key"]))]
            a = set(zip(eo["key"], eo["cand_id"].astype(int)))
            b = set(zip(v1c["key"], v1c["cand_id"].astype(int)))
            ck.expect(a == b, f"{tag}: EO cand_id set == v1 EO cand_id set",
                      f"v2 {len(a)} v1 {len(b)}; only v2 {len(a - b)}, only v1 {len(b - a)}")
            share = float(eo.groupby("key")["geom_fallback"].any().mean())
            lim = float(cfg["stage2"]["candidates"]["eo_fallback_max"])
            ck.expect(share <= lim, f"{tag}: EO geom_fallback image share <= {lim}", f"{share:.4f}")

    def chk_datasets():
        import yaml
        root = V.SCRATCH / "yolo"
        ymls = sorted(root.glob("IR_*_r*/fold*/data.yaml")) if root.exists() else []
        if not ck.expect(len(ymls) > 0, "datasets: data.yaml files found", f"{len(ymls)} under {root}"):
            return
        fo = V.fold_of()
        bad = []
        n_val = 0
        for y in ymls:
            d = yaml.safe_load(y.read_text(encoding="utf-8"))
            k = int(y.parent.name.replace("fold", ""))
            base = Path(d.get("path", y.parent))
            vals = d["val"] if isinstance(d["val"], list) else [d["val"]]
            names = []
            for v in vals:
                p = Path(v) if os.path.isabs(str(v)) else base / str(v)
                if p.is_dir():
                    names += [q.stem for q in p.iterdir()]
                elif p.is_file():
                    names += [Path(ln.strip()).stem for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                else:
                    bad.append(f"{y}: val entry {v} not found")
            n_val += len(names)
            for n in names:
                if n.startswith("pl__") or n.split("__")[0] in all_test:
                    bad.append(f"{y.parent.parent.name}/{y.parent.name}: test / pseudo-label item {n} in val")
                elif fo.get(n) != k:
                    bad.append(f"{y.parent.parent.name}/{y.parent.name}: val item {n} is not a strict fold-{k} stem")
        ck.expect(not bad, "datasets: val lists = strict fold-val originals only (no test stem, no pl__ item)",
                  f"{len(ymls)} data.yaml, {n_val} val items; {len(bad)} bad {bad[:3]}")

    def chk_pseudo():
        d = V.PL_DIR                                     # run-specific: never the main tree's set in a smoke run
        p, pi, ps = d / "pseudo_labels_ir.parquet", d / "images.parquet", d / "summary.json"
        if not ck.expect(p.exists() and pi.exists() and ps.exists(), "pseudo_labels_ir: tables exist", str(d)):
            return
        pl, im = pd.read_parquet(p), pd.read_parquet(pi)
        _require(ck, "pseudo_labels_ir", pl, PL_REQ)
        _require(ck, "pseudo_labels_ir/images", im, PL_IMG_REQ)
        stems = set(pl["stem"]) | set(im["stem"])
        ck.expect(stems <= all_test and all(str(k).startswith("test/") for k in pl["key"]),
                  "pseudo-labelled stems are test stems", f"{len(stems)} stems, {len(stems - all_test)} outside")
        if len(pl) and "pl_fold" in pl.columns:
            exp = pl["stem"].map(V.pl_fold)
            ck.expect(bool((pl["pl_fold"] == exp).all()), "pseudo_labels_ir: pl_fold == V.pl_fold(stem)")
        s = V.read_json(ps)
        ck.info("pseudo-labels r2_skip", s.get("r2_skip"))
        ck.info("pseudo-labels used_det images", int(im["used_det"].sum()) if "used_det" in im.columns else "?")

    def chk_corner():
        for mod in C.MODS:
            p = V.CKPT / "corner_refiner" / f"consensus_{mod}.json"
            if not ck.expect(p.exists(), f"corner_refiner/consensus_{mod}.json: exists", str(p)):
                continue
            j = V.read_json(p)
            ck.expect("geom_src" in j and "mean" in j.get("geom_allowed", []),
                      f"consensus_{mod}: geom_src / geom_allowed", f"{j.get('geom_src')} of {j.get('geom_allowed')}")
            w = [x for x in j.get("warnings", []) if "geom_direction_mismatch" in str(x)]
            if w:
                ck.warn(f"consensus_{mod}: geom_direction_mismatch (acceptance 4)", w[:2])

    # ------------------------------------------------------------------ Stage 3
    def chk_crop(which: str):
        df = load(which, "crop_cls_probs")
        if df is None:
            return
        tag = f"{which}/crop_cls_probs"
        if not _schema(ck, tag, df, CROP_SPEC, CROP_NONAN):
            return
        ids_ok(tag, which, df)
        dup = int(df.duplicated(["key", "view", "source", "cand_id", "gt_idx"]).sum())
        ck.expect(dup == 0, f"{tag}: (key, view, source, cand_id, gt_idx) unique", f"{dup} duplicates")
        for c in ("p_anom", "p_vis", "p_tab", "p_anom_cal", "p_vis_cal", "p_tab_cal"):
            v = df[c].to_numpy(np.float64)
            v = v[np.isfinite(v)]
            ck.expect(bool(((v >= -1e-6) & (v <= 1 + 1e-6)).all()), f"{tag}: {c} in [0, 1]")
        eo = df[df["mod"] == "EO"]
        ck.expect(bool((eo["oof_leaky_v1"] == (eo["split"] == "train")).all())
                  and not bool(df.loc[df["mod"] == "IR", "oof_leaky_v1"].any()),
                  f"{tag}: oof_leaky_v1 set exactly on EO train rows")
        cand = T.get(f"{which}/candidates")
        if cand is not None:
            cc = df[df["source"] == "cand"]
            a = set(zip(cc["key"], cc["view"], cc["cand_id"].astype(int)))
            b = set(zip(cand["key"], cand["view"], cand["cand_id"].astype(int)))
            miss = b - a
            ck.expect(a <= b, f"{tag}: every cand row has a candidate", f"{len(a - b)} rows without candidate")
            ck.expect(not miss, f"{tag}: every candidate has a classifier row", f"{len(miss)}/{len(b)} missing",
                      level="WARN")
        if which == "test":
            p = V.TEST / "crop_cls_emb_folds.parquet"
            if ck.expect(p.exists(), "test/crop_cls_emb_folds: exists", str(p)):
                e = pd.read_parquet(p)
                _require(ck, "test/crop_cls_emb_folds", e, ID_COLS + ["s3_fold", "view", "domain", "emb_0", "emb_31"])

    # ------------------------------------------------------------------ Stage 4
    def chk_s4(which: str):
        for name, req in (("stage4_features", S4F_REQ), ("stage4_clf_probs", CLF_REQ), ("stage4_vlm_probs", VLM_REQ)):
            df = load(which, name)
            if df is not None:
                _require(ck, f"{which}/{name}", df, req)
        df = load(which, "reason_mbr")
        if df is None:
            return
        tag = f"{which}/reason_mbr"
        if not _schema(ck, tag, df, MBR_SPEC, MBR_NONAN):
            return
        ids_ok(tag, which, df)
        norm = df[df["fill_id"] < 0]
        dup = int(norm.duplicated(["key", "view", "source", "cand_id", "gt_idx"]).sum())
        ck.expect(dup == 0, f"{tag}: (key, view, source, cand_id, gt_idx) unique", f"{dup} duplicates")
        fil = df[df["fill_id"] >= 0]
        ck.expect(int(fil.duplicated(["key", "fill_id"]).sum()) == 0, f"{tag}: (key, fill_id) unique",
                  f"{len(fil)} filled polygon rows")
        ck.expect(bool(df["reason"].astype(str).str.strip().ne("").all()), f"{tag}: non-empty reason")
        eo, ir = df[df["mod"] == "EO"], df[df["mod"] == "IR"]
        ck.expect(bool((eo["reason_src"] == "v1").all()), f"{tag}: EO rows reason_src == 'v1'", f"{len(eo)} rows")
        ck.expect(bool(ir["reason_src"].isin(["vlm+clf+xm", "clf+xm"]).all()),
                  f"{tag}: IR rows reason_src in {{vlm+clf+xm, clf+xm}}", ir["reason_src"].value_counts().to_dict())
        ck.expect(bool(ir["vlm_src"].isin(["v2_infer", "v1_cache", "v1_oof_leaky", "none"]).all()),
                  f"{tag}: IR vlm_src values", ir["vlm_src"].value_counts().to_dict())
        bad = 0
        for s in ir["cause_probs"].head(20000):
            try:
                d = json.loads(s)
                tot = sum(float(v) for v in d.values())
                bad += not (abs(tot - 1.0) < 1e-3 and all(0.0 <= float(v) <= 1.0 + 1e-9 for v in d.values()))
            except (TypeError, ValueError, AttributeError):
                bad += 1
        ck.expect(bad == 0, f"{tag}: IR cause_probs are JSON distributions", f"{bad} bad rows")

    # ------------------------------------------------------------------ Stage 5: submissions
    def sub_names() -> list:
        names = [(v, "variant") for v in VARIANTS]
        if cfg["stage5"].get("ladder", {}).get("enable", True):
            names += [(n, "ladder") for n in LADDER]
        return names

    SUBS: dict = {}

    def chk_subs():
        keys = C.test_keys()
        sums = {}
        sp = V.SUBS / "SHA256SUMS.txt"
        if sp.exists():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    h, n = ln.split()[:2]
                    sums[n.lstrip("*")] = h
        for name, kind in sub_names():
            p = sub_path(name)
            if not ck.expect(p.exists(), f"submission {p.name}: exists", str(p)):
                continue
            raw = p.read_bytes()
            ck.expect(not raw.startswith(b"\xef\xbb\xbf"), f"submission {p.name}: UTF-8 without BOM")
            sub = json.loads(raw.decode("utf-8"))
            SUBS[name] = sub
            ck.expect(list(sub) == keys, f"submission {p.name}: keys == test_images.csv (same order)",
                      f"{len(sub)} vs {len(keys)}")
            bad, nobj, per = [], 0, {}
            for k, objs in sub.items():
                _, m, stem = C.parse_key(k)
                W, H = C.IMG_WH[m]
                if objs and stem not in run_test:
                    bad.append(f"{k}: predictions outside the run's test stems")
                for o in objs:
                    nobj += 1
                    per[o.get("label")] = per.get(o.get("label"), 0) + 1
                    q = np.asarray(o.get("points"), dtype=np.float64)
                    if o.get("label") not in C.CLASS_NAMES[m]:
                        bad.append(f"{k}: label {o.get('label')}")
                    if q.shape != (4, 2) or not np.isfinite(q).all() or C.poly_area(q) < 1.0 or \
                            q[:, 0].min() < -2 or q[:, 1].min() < -2 or q[:, 0].max() > W + 2 or q[:, 1].max() > H + 2:
                        bad.append(f"{k}: points {o.get('points')}")
                    if o.get("label") != "solar_panel" and not (isinstance(o.get("reason"), str)
                                                                and o["reason"].strip()):
                        bad.append(f"{k}: anomaly without reason")
            ck.expect(not bad, f"submission {p.name}: labels / quads / reasons valid", f"{len(bad)} bad {bad[:3]}")
            ck.info(f"submission {p.name}: content", f"{nobj} objects {per}")
            cmd = [sys.executable, "-B", str(C.EVAL_KIT / "make_submission.py"), "--check", str(p),
                   "--test-images", str(C.EVAL_KIT / "test_images.csv")]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               cwd=str(V.SCRATCH))
            tail = (r.stdout + r.stderr).strip().splitlines()[-2:]
            ck.expect(r.returncode == 0, f"submission {p.name}: official make_submission.py --check", tail)
            ck.expect(sums.get(p.name) == hashlib.sha256(raw).hexdigest(),
                      f"submission {p.name}: SHA256SUMS.txt entry matches")
        for n in ("stage5_v2_params.json", "stage5_v2_high_prec_params.json", "stage5_v2_cliff_safe_params.json"):
            ck.expect((V.CONFIGS / n).exists(), f"configs/{n} written")
        rep = V.DIAG / "v2_full_report.md"
        ck.expect(rep.exists() and rep.stat().st_size > 1000, "diagnostics/v2_full_report.md written",
                  rep.stat().st_size if rep.exists() else "missing")

    def ir_hotspots(sub: dict, pseudo=None) -> list:
        out = []
        for k, objs in sub.items():
            if C.parse_key(k)[1] != "IR":
                continue
            if pseudo is not None and V.is_pseudo(k) != pseudo:
                continue
            out += [(k, o) for o in objs if o.get("label") == "hotspot"]
        return out

    def chk_guard():
        prot = protected_probeC_gray(run_test)
        ck.info("probeC_gray protected set", f"{len(prot)} hotspots (179 in a full run)")
        if not V.SMOKE:
            ck.expect(len(prot) == 179, "probeC_gray: 179 protected hotspots", len(prot), level="WARN")
        for name, _ in sub_names():
            sub = SUBS.get(name)
            if sub is None:
                continue
            miss = []
            for key, pts, reason in prot:
                p0 = np.asarray(pts, dtype=np.float64)
                hit = False
                for o in sub.get(key, []):
                    q = np.asarray(o.get("points"), dtype=np.float64)
                    if o.get("label") == "hotspot" and q.shape == p0.shape and np.allclose(q, p0, atol=1e-6) \
                            and o.get("reason") == reason:
                        hit = True
                        break
                if not hit:
                    miss.append(key)
            ck.expect(not miss, f"submission sub_v2_{name}: probeC_gray verbatim coverage 100 % (acceptance 5)",
                      f"{len(prot) - len(miss)}/{len(prot)} present" + (f", missing on {sorted(set(miss))[:4]}"
                                                                         if miss else ""))

    def chk_stats():
        import stage5_decide as SD
        import reasonbank as RB
        sp = V.DIAG / "stage5_v2_submit_stats.json"
        stats = V.read_json(sp) if ck.expect(sp.exists(), "diagnostics/stage5_v2_submit_stats.json: exists",
                                             str(sp)) else {}
        clusters = RB.clusters_for("hotspot")
        max_hedge = float(cfg["check"]["max_hedge_rate"])
        min_cover = float(cfg["check"]["min_vlm_cover"])
        for name, kind in sub_names():
            node = _file_node(stats, name)
            tag = f"submission sub_v2_{name}"
            # acceptance 3: contradictions (stats + independent recomputation from the written meta table)
            if node is None:
                ck.fail(f"{tag}: entry in stage5_v2_submit_stats.json", "no per-file node found")
            else:
                con = _nums(_find_values(node, "contradictions"))
                ck.expect(bool(con) and max(con) == 0, f"{tag}: cross-modal contradictions == 0 (acceptance 3)",
                          con if con else "'contradictions' not reported")
                hr = _nums(_find_values(node, "hedge_rate", skip=("EO",)), skip=("EO",))
                ck.expect(bool(hr) and max(hr) <= max_hedge + 1e-12,
                          f"{tag}: IR hedge rate <= {max_hedge} (non-verbatim hotspots)",
                          f"{hr if hr else 'hedge_rate not reported'}; hedge_n {_find_values(node, 'hedge_n')[:3]}, "
                          f"eo_hedge_n {_find_values(node, 'eo_hedge_n')[:1]}", level="FAIL" if strict else "WARN")
                vc = _nums(_find_values(node, "vlm_cover", skip=("EO",)), skip=("EO",))
                ck.expect(bool(vc) and min(vc) >= min_cover - 1e-12, f"{tag}: vlm_cover >= {min_cover}",
                          vc if vc else "vlm_cover not reported", level="WARN")
                flagged = [v for v in _find_values(node, "count_guard_unreachable") if v]
                if flagged or "count_guard_unreachable" in json.dumps(_find_values(node, "warnings")):
                    ck.warn(f"{tag}: count_guard_unreachable (acceptance 1)", flagged[:2])
            mp = V.TEST / f"stage5_pred_meta_{name}.parquet"
            if ck.expect(mp.exists(), f"test/stage5_pred_meta_{name}: exists", str(mp)):
                m = pd.read_parquet(mp)
                need = {"label", "reason", "reason_src", "xm_e"}
                if need <= set(m.columns):
                    hs = m[(m["label"] == "hotspot") & (m["reason_src"] != "guard_v1_verbatim")
                           & m["xm_e"].fillna(False).astype(bool)]
                    n_con = sum(SD.cluster_of_sentence(r, "hotspot", allow_live=False) == "hotspot_1"
                                for r in hs["reason"])
                    ck.expect(n_con == 0, f"{tag}: contradictions recomputed from the meta table == 0",
                              f"{n_con} of {len(hs)} xm_e hotspots emit a hotspot_1 sentence")
                else:
                    ck.info(f"{tag}: contradictions not recomputed", f"meta lacks {sorted(need - set(m.columns))}")
            # acceptance 5: every hotspot cluster emitted at least once over IR
            sub = SUBS.get(name)
            if sub is not None:
                seen: dict = {}
                for _, o in ir_hotspots(sub):
                    c = SD.cluster_of_sentence(o.get("reason") or "", "hotspot", allow_live=False)
                    seen[c] = seen.get(c, 0) + 1
                missing = [c for c in clusters if not seen.get(c)]
                level = "FAIL" if (name == "cliff_safe" and not V.SMOKE) else "WARN"
                ck.expect(not missing, f"{tag}: every hotspot cluster has >= 1 emitted sentence over IR",
                          f"per cluster {seen}" + (f"; missing {missing}" if missing else ""), level=level)

    def chk_named():
        named = cfg["stage5"]["audit"]["named"]
        nj = V.DIAG / "v1_vs_v2_test_audit" / "named.json"
        ck.expect(nj.exists(), "v1_vs_v2_test_audit/named.json: exists", str(nj))
        if "primary" in SUBS:                            # acceptance 1
            lo, hi = cfg["check"]["pseudo_hotspots"]
            n = len(ir_hotspots(SUBS["primary"], pseudo=True))
            if V.SMOKE:
                ck.info("primary IR_pseudo hotspot count (smoke: not judged)", n)
            else:
                ck.expect(lo <= n <= hi, f"primary IR_pseudo hotspot count inside [{lo}, {hi}] (acceptance 1)", n,
                          level="WARN")
        for name, kind in sub_names():
            sub = SUBS.get(name)
            if sub is None:
                continue
            for rule, stems in (("must_hit", named.get("must_hit", [])), ("must_be_empty", named.get("must_be_empty", [])),
                                ("warn_only", named.get("warn_only", []))):
                for stem in stems:
                    if stem not in run_test:
                        ck.info(f"sub_v2_{name}: named image {stem} ({rule})", "outside the run's test stems")
                        continue
                    n = sum(o.get("label") == "hotspot" for o in sub.get(C.key_of("test", "IR", stem), []))
                    good = (n == 0) if rule == "must_be_empty" else (n >= 1)
                    level = "FAIL" if (rule != "warn_only" and kind == "variant") else "WARN"
                    ck.expect(good, f"sub_v2_{name}: {stem} {rule} (acceptance 2)", f"{n} hotspots", level=level)

    def chk_accept4():
        p = V.DIAG / "v2_report_data.json"
        if not ck.expect(p.exists(), "diagnostics/v2_report_data.json: exists", str(p), level="WARN"):
            return
        d = V.read_json(p)
        acc = d.get("acceptance", {})
        a4 = acc.get("4") if isinstance(acc, dict) else None
        if a4 is None and isinstance(acc, dict):
            a4 = acc.get(4) or acc.get("corner_fit")
        eo = a4.get("EO") if isinstance(a4, dict) else None
        if not isinstance(eo, dict) or not {"corner_offset_v1", "corner_offset_v2", "corner_px_v1",
                                            "corner_px_v2"} <= set(eo):
            ck.warn("acceptance 4 (EO corner fit) not machine-readable",
                    "expected v2_report_data.json['acceptance']['4']['EO'] = {corner_offset_v1, corner_offset_v2, "
                    "corner_px_v1, corner_px_v2}; read v2_full_report.md §geometry")
            return
        ck.expect(eo["corner_offset_v2"] < eo["corner_offset_v1"] and eo["corner_px_v2"] < eo["corner_px_v1"],
                  "acceptance 4: EO corner_offset loss sum and mean corner_px below v1", eo, level="WARN")

    # ------------------------------------------------------------------ isolation (acceptance 6)
    def chk_isolation():
        import s0v2_setup as S0
        if V.VIOLATION_LOG.exists() and V.VIOLATION_LOG.stat().st_size > 0:
            lines = V.VIOLATION_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
            ck.fail("write guard: no violation logged", f"{len(lines)} line(s) in {V.VIOLATION_LOG}; last: {lines[-1]}")
        else:
            ck.ok("write guard: no violation logged", str(V.VIOLATION_LOG))
        if not ck.expect(S0.MANIFEST_JSON.exists(), "v1 manifest baseline exists", str(S0.MANIFEST_JSON)):
            return
        old = V.read_json(S0.MANIFEST_JSON)
        d = S0.diff_manifest(old, S0.build_manifest())
        fl = {k: v[:20] for k, v in d["fail"].items() if v}
        sr = {k: v[:20] for k, v in d["src"].items() if v}
        ck.expect(not fl, f"plan_v1 files read by v2 unchanged since {old.get('time')} "
                          f"({old.get('n_fail_files')} files)", fl if fl else "")
        ck.expect(not sr, f"plan_v1/src/*.py hashes unchanged ({len(old.get('src_sha256', {}))} files)",
                  sr if sr else "")
        if d["n_warn"]:
            ck.warn("plan_v1 warn scope changed (other jobs' outputs; none written by v2)",
                    {k: (len(v), v[:15]) for k, v in d["warn"].items() if v})
        else:
            ck.ok("plan_v1 warn scope unchanged", f"{old.get('n_warn_files')} files")

    def chk_flags():
        for st in ("2", "3", "4", "5"):
            ck.expect(stage_flag_path(st).exists(), f"{STAGE_FLAG[st]}.DONE", str(stage_flag_path(st)), level="WARN")

    ck.guard("shared Stage 0 / 1 products", chk_shared)
    for which in ("oof", "test"):
        ck.guard(f"{which}/det_raw_polys", chk_raw, which)
        ck.guard(f"{which}/r1/candidates", chk_cand, which, 1)
        ck.guard(f"{which}/candidates", chk_cand, which)
    ck.guard("datasets", chk_datasets)
    ck.guard("pseudo-labels", chk_pseudo)
    ck.guard("corner consensus", chk_corner)
    for which in ("oof", "test"):
        ck.guard(f"{which}/crop_cls_probs", chk_crop, which)
    for which in ("oof", "test"):
        ck.guard(f"{which}/stage 4 tables", chk_s4, which)
    ck.guard("submissions", chk_subs)
    ck.guard("cliff guard (probeC_gray verbatim)", chk_guard)
    ck.guard("submission statistics", chk_stats)
    ck.guard("named images / counts", chk_named)
    ck.guard("acceptance 4", chk_accept4)
    ck.guard("stage flags", chk_flags)
    ck.guard("plan_v1 isolation", chk_isolation)

    n_fail = sum(r[0] == "FAIL" for r in ck.results)
    n_warn = sum(r[0] == "WARN" for r in ck.results)
    for st, name, det in ck.results:
        print(f"[{st}] {name}" + (f"  -- {det}" if det else ""))
    print(f"\nrun_v2 check: {len(ck.results)} checks, {n_fail} FAIL, {n_warn} WARN ({time.time() - t0:.0f}s)")
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": str(V.V2), "smoke": V.SMOKE, "folds": folds,
           "schedule": cfg["schedule"], "strict": strict, "n_fail": n_fail, "n_warn": n_warn,
           "results": [{"status": s, "name": n, "detail": d} for s, n, d in ck.results],
           "table_rows": {k: int(len(d)) for k, d in T.items()}}
    V.write_json(V.DIAG / "run_v2_check.json", out)
    return 1 if n_fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan-vars")
    e = sub.add_parser("eta")
    e.add_argument("--mode", default="smoke" if V.SMOKE else "full")
    e.add_argument("--from", dest="frm", default="0")
    e.add_argument("--to", default="V")
    e.add_argument("--print", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--strict", action="store_true", help="the IR hedge-rate WARN becomes a FAIL")
    a = ap.parse_args()
    if a.cmd == "plan-vars":
        return print_plan_vars()
    if a.cmd == "eta":
        eta(a.mode, a.frm, a.to, a.print)
        return 0
    return run_check(a.strict)


if __name__ == "__main__":
    sys.exit(main())
