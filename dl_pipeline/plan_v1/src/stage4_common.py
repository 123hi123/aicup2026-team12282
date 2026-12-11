# -*- coding: utf-8 -*-
"""Stage 4 shared helpers (PLAN.md strategy 5): config with defaults, paths, smoke subsets, upstream tables,
probability-dict JSON I/O.  Imported by stage4_features / stage4_clf / stage4_vlm / stage4_mbr.

Instance rows (the unit of stage 4) are identified by
    key, split, mod, stem, source ('gt' | 'cand'), cand_id (-1 for gt), gt_idx (-1 for cand)
exactly as in SCHEMAS.md; `label` is always the modality's anomaly class (EO crack / IR hotspot).

thermal_v2 (PLAN 策略 1.2 / 3 / 5.3, src/thermal_v2.py): instance rows carry FEATURE_COLS_IR (IR) / FEATURE_COLS_EO (EO)
from crop_cls_probs (or recomputed with the same neighbour-set rule, stage4_features), the paired modality's v2 maxima,
and the cause classifier trains with IR round-trip twins (FEAT_RT) - see stage4_features / stage4_clf docstrings.

Config: configs/v1.yaml `stage4:` deep-merged over DEFAULTS below (SMOKE_DEFAULTS in between when AICUP_SMOKE=1).
Keys not present in v1.yaml are documented in DEFAULTS and listed in diagnostics/stage4_report.json['config'].
"""
from __future__ import annotations

import json
import math
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

import common as C

# ----------------------------------------------------------------------------- config
DEFAULTS = {
    "features": {
        "module_thr": 0.4,        # candidate counts as a module if objectness >= this (see module_score)
        "anom_thr": 0.5,          # "anomaly candidate" threshold on stage-3 p_anom (counts, paired evidence)
        "pair_cause_min_p": 0.2,  # paired-modality cause mix is the p_anom-weighted mean over cands above this
        "self_iou": 0.3,          # candidates with IoU >= this vs the instance quad are "itself"
        "hot_k": 3.0,             # IR hot pixel: rise > module median + max(hot_k * MAD, hot_min)  (IQR units)
        "hot_min": 0.75,
        "dark_k": 3.0,            # EO dark/bright pixel: |L - module median| > max(dark_k * MAD, dark_min) (0-255)
        "dark_min": 12.0,
        "edge_thr": 120.0,        # EO edge pixel: 3x3 Sobel gradient magnitude > this (0-255 luminance scale)
        "ir_rect_wh": [120, 72],  # rectified module (long x short) for the IR thermal descriptor
        "eo_rect_wh": [240, 144],
        "cell_grid": [6, 10],     # (short, long) cells of a standard 60-cell module
        "workers": 12,
        # ---- thermal_v2 (末端亮點 v2 + scale-free hot geometry + EO relative brightness), PLAN 策略 1.2 / 3 / 5.3
        "v2_source": "auto",      # auto: crop_cls_probs columns if stage 3 delivered them, else compute | crop | compute
                                  # (compute = the stage-3 module-set rule, stage3_v2 / stage3.v2 config)
        "anom_nms_iou": 0.3,      # de-duplicated anomaly set (counts / VLM drawing): greedy by p_anom (> anom_thr),
        "dedup_cover": 0.7,       #   duplicate if IoU >= anom_nms_iou or inter / min(area) >= dedup_cover
        "v2_check_images": 40,    # crop path: recompute this many images with the stage-3 rule and report the diff
    },
    "clf": {
        "model": "hgb",           # hgb (LR fallback per fold if a class is tiny) | lr | blend | auto (best OOF NLL)
        "min_class_hgb": 5,       # fold-train GT instances of the rarest cause below this -> LR for that fold
        "cand_weight": 0.5,       # sample weight of matched OOF candidate rows relative to GT rows
        "cand_min_iou": 0.5,      # candidate inherits the GT cause if IoU >= this (same as the text matching rule)
        "hgb": {"learning_rate": 0.05, "max_iter": 250, "max_leaf_nodes": 15, "min_samples_leaf": 8,
                "l2_regularization": 1.0, "max_features": 0.5},
        "lr_C": 0.3,
        "eps": 1e-4,
        "n_threads": 4,           # OpenMP/BLAS threads for HGB / LR (the PC is shared with GPU jobs' dataloaders)
        "drop_features": [],      # names / prefixes excluded from the production model (e.g. ["low_res_flag"])
        "rt_twin_weight": 0.5,    # IR GT train rows are duplicated with their test-like pseudo-colour round-trip v2 +
                                  # t_* features (oof/stage4_features_rt.parquet) at this weight; 0 disables
        # report-only refits (per-cluster recall overall / by low-res group / in the round-trip domain);
        # entries: name -> {"drop": [names or prefixes], "rt_twins": bool}
        "ablations": {
            "no_low_res_flag": {"drop": ["low_res_flag"]},
            "no_v2_geo": {"drop": ["geo_", "low_res_flag"]},
            "no_abs_size": {"drop": ["g_log_area", "g_log_long", "g_log_short", "g_rel_area", "low_res_flag",
                                     "ctx_rel_area"]},
            "no_geometry": {"drop": ["geo_", "low_res_flag", "g_", "t_n_blobs", "t_blob", "t_ext", "t_elong",
                                     "t_pca", "t_axis", "t_hot_cells", "t_run", "t_band", "e_n_dark", "e_blob",
                                     "e_ext", "e_elong", "ctx_rel_area", "ctx_aspect", "ctx_hot_elong",
                                     "ctx_hotl_frac", "ctx_hot_blob_frac"]},
            "no_v2": {"drop": ["v2_", "geo_", "low_res_flag", "eo_", "pair_v2_", "pair_eo_"]},
            "no_rt_twins": {"drop": [], "rt_twins": False},
        },
    },
    "vlm": {
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "epochs": 2, "lr": 1.0e-4, "grad_accum": 8, "warmup": 0.05, "weight_decay": 0.0, "max_grad_norm": 1.0,
        "max_steps": None,        # optimizer-step cap (smoke)
        "crop_px": 448, "full_px": 640, "paired_px": None,   # None -> full_px
        "crop_margin": 0.08,      # rectified crop = quad scaled by (1 + margin) about its centre
        "min_p_anom": 0.05,
        "infer_min_p": None,      # VLM only on candidates with p_anom >= this (None -> min_p_anom); others: clf only
        "code_loss_w": 1.0,       # loss = code_w * CE(code token) + sent_w * mean CE(reason tokens)
        "sent_loss_w": 0.5,
        "rare_power": 0.5,        # repeat factor of cause c = min(cap, (n_max / n_c) ** power) within the label
        "rare_cap": 4.0,
        "jitter": 0.03,           # train-time quad corner noise (x short side), scale +-5 %, shift 2 %
        "count_noise": 0.1,       # module count multiplicative noise (+-1 additive)
        "flip_paired": 0.1,       # probability of flipping the paired-modality anomaly status
        "infer_bs": 4,
        "workers": 4,
        "attn": "sdpa",
        "tiebreak_margin": 0.0,   # >0: re-score top-2 codes with their medoid sentences when p1 - p2 < margin
        "tiebreak_w": 1.0,
        "max_infer_rows": None,   # smoke cap per (fold, split)
        "seed_offset": 0,
        "rt_prob": 0.3,           # train: P(an IR frame is shown / featurised after the test-like ironbow round
                                  # trip); 200/696 test IR are pseudo-colour (v2 numbers inflate there)
        "pair_v2_noise": 0.15,    # train: lognormal sigma on the paired-modality v2 maxima in the text
    },
    "mbr": {
        "blend": "auto",          # float lam (lam*S + (1-lam)*S_loo) or 'auto' (chosen on OOF, see stage4_mbr)
        "lambdas": [0.0, 0.25, 0.5, 0.75, 1.0],
        "cw_betas": [0.0, 0.5, 1.0, 2.0],   # cause_weights = (mean m / m_c) ** beta, harmonic-mean protection
        "fuse_prior": True,       # fusion logit += g * log prior(c) (corrects class-balanced training)
        "sub_frac": 0.5,          # 'sub' truth: hidden refs = random half of each cluster's members
        "sub_draws": 20,
        "criterion": "mean_f1",   # mean_f1 over truths (tie -> mean raw) | min_raw
        "pool": "all",
    },
}
SMOKE_DEFAULTS = {
    "vlm": {"max_steps": 3, "max_infer_rows": 12, "tiebreak_margin": 1.0, "workers": 2},
    "mbr": {"sub_draws": 4},
    "features": {"workers": 6},
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@lru_cache(maxsize=1)
def s4() -> dict:
    c = DEFAULTS
    if C.SMOKE:
        c = _merge(c, SMOKE_DEFAULTS)
    return _merge(c, C.cfg().get("stage4") or {})


def seed() -> int:
    return int(C.cfg().get("seed", 2026))


# ----------------------------------------------------------------------------- paths
S4_SCRATCH = C.SCRATCH / "stage4"
CKPT_DIR = C.CKPT / "vlm_reason"
UP = {  # upstream contract (SCHEMAS.md)
    ("oof", "cand"): C.OOF / "candidates.parquet",
    ("test", "cand"): C.TEST_PREDS / "candidates.parquet",
    ("oof", "crop"): C.OOF / "crop_cls_probs.parquet",
    ("test", "crop"): C.TEST_PREDS / "crop_cls_probs.parquet",
    # test rows' Stage-3 embeddings under each Stage-3 fold model (stage3_infer; ids + s3_fold + emb_*)
    ("test", "crop_emb_folds"): C.TEST_PREDS / "crop_cls_emb_folds.parquet",
}
FEAT = {"oof": C.OOF / "stage4_features.parquet", "test": C.TEST_PREDS / "stage4_features.parquet"}
CLF = {"oof": C.OOF / "stage4_clf_probs.parquet", "test": C.TEST_PREDS / "stage4_clf_probs.parquet"}
VLM = {"oof": C.OOF / "stage4_vlm_probs.parquet", "test": C.TEST_PREDS / "stage4_vlm_probs.parquet"}
MBR = {"oof": C.OOF / "reason_mbr.parquet", "test": C.TEST_PREDS / "reason_mbr.parquet"}
REPORT = C.DIAG / "stage4_report.json"
FEAT_RT = C.OOF / "stage4_features_rt.parquet"          # IR GT anomaly rows on the test-like round trip (twins)
for _d in (S4_SCRATCH, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ID_COLS = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx"]


def clf_path(mod: str, fold: int) -> Path:
    return CKPT_DIR / f"cause_clf_{mod}_fold{fold}.pkl"


def vlm_dir(fold: int) -> Path:
    return CKPT_DIR / f"fold{fold}"


def other(mod: str) -> str:
    return "IR" if mod == "EO" else "EO"


def report_update(section: str, obj):
    """Merge one section into diagnostics/stage4_report.json (each step owns its section)."""
    rep = C.read_json(REPORT) if REPORT.exists() else {}
    rep[section] = obj
    C.write_json(REPORT, rep)


def done_flag(name: str):
    """Per-sub-step DONE flags (logs/STAGE_4_<name>.DONE) so an orchestrator can resume mid-stage.
    Smoke runs write them into their own PLAN tree, never into plan_v1/logs."""
    return f"STAGE_4_{name}"


# ----------------------------------------------------------------------------- folds / smoke subsets
@lru_cache(maxsize=1)
def _stem_causes() -> dict:
    """stem -> set of anomaly cause ids (both modalities); used to make smoke subsets cover every cause."""
    import reasonbank as rb
    gt = rb.gt_with_causes(C.load_gt())
    out: dict = {}
    for k, objs in gt.items():
        _, _, stem = C.parse_key(k)
        for o in objs:
            if o.get("cause"):
                out.setdefault(stem, set()).add(o["cause"])
    return out


def smoke_subset(stems, salt: str, n: int | None = None) -> list:
    """Full run: sorted(stems). SMOKE: a deterministic subset of cfg()['smoke_fold_stems'] stems; half of the budget
    is spent round-robin over anomaly causes (rarest first) so that every cause is represented when possible."""
    stems = sorted(stems)
    if not C.SMOKE:
        return stems
    n = int(n or C.cfg().get("smoke_fold_stems", 40))
    if len(stems) <= n:
        return stems
    rng = np.random.default_rng(seed() + zlib.crc32(salt.encode()))
    order = [stems[i] for i in rng.permutation(len(stems))]
    sc = _stem_causes()
    by_cause: dict = {}
    for s in order:
        for c in sorted(sc.get(s, ())):
            by_cause.setdefault(c, []).append(s)
    chosen: list = []
    budget = n // 2
    causes = sorted(by_cause, key=lambda c: len(by_cause[c]))
    while len(chosen) < budget and any(by_cause[c] for c in causes):
        for c in causes:
            while by_cause[c] and by_cause[c][0] in chosen:
                by_cause[c].pop(0)
            if by_cause[c] and len(chosen) < budget:
                chosen.append(by_cause[c].pop(0))
    for s in order:
        if len(chosen) >= n:
            break
        if s not in chosen:
            chosen.append(s)
    return sorted(chosen)


def _pipeline_smoke() -> bool:
    """SMOKE inside the integrated pipeline (run_v1.sh): use stage2_data.smoke_lists so stage 4 works on exactly the
    images that carry real Stage-2/3 OOF / test rows.  AICUP_S4_OWN_SMOKE=1 restores the stand-alone cause-covering
    selection (used with stage4_smoke_fake.py)."""
    import os
    return C.SMOKE and os.environ.get("AICUP_S4_OWN_SMOKE", "0") != "1"


def fold_train_stems(fold: int) -> list:
    if _pipeline_smoke():
        import stage2_data as D2
        return D2.smoke_lists(fold)["train"]
    return smoke_subset(C.fold_stems(fold, "train"), f"train{fold}")


def fold_val_stems(fold: int) -> list:
    if _pipeline_smoke():
        import stage2_data as D2
        return D2.smoke_lists(fold)["val"]
    return smoke_subset(C.fold_stems(fold, "val"), f"val{fold}")


def test_stems() -> list:
    if _pipeline_smoke():
        import stage2_data as D2
        return D2.smoke_lists(0)["test"]
    return smoke_subset(C.stems("test"), "test")


def parse_folds(s: str | None) -> list:
    if s is None or s == "" or s == "all":
        return list(range(int(C.cfg().get("n_folds", C.N_FOLDS))))
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


# ----------------------------------------------------------------------------- prob dict JSON
def pjson(d: dict | None) -> str:
    if not d:
        return "{}"
    return json.dumps({k: round(float(v), 6) for k, v in d.items()}, ensure_ascii=False)


def pload(s) -> dict:
    if s is None or (isinstance(s, float) and math.isnan(s)) or s == "":
        return {}
    return {k: float(v) for k, v in json.loads(s).items()}


def pvec(s_or_d, cids: list, eps: float = 0.0) -> np.ndarray:
    """JSON/dict over cluster ids -> probability vector in `cids` order (renormalised; empty -> NaNs)."""
    d = pload(s_or_d) if not isinstance(s_or_d, dict) else s_or_d
    if not d:
        return np.full(len(cids), np.nan)
    v = np.array([max(0.0, float(d.get(c, 0.0))) for c in cids]) + eps
    t = v.sum()
    return v / t if t > 0 else np.full(len(cids), 1.0 / len(cids))


def vdict(v, cids: list) -> dict:
    return {c: float(x) for c, x in zip(cids, v)}


# ----------------------------------------------------------------------------- upstream tables
def module_score(df) -> np.ndarray:
    """Objectness of a stage-2 candidate in [0, 1]: mean over the two detector archs of the per-arch average
    confidence summed over classes (f_panel_* + f_anom_*), clipped. Model-only (never uses GT)."""
    seg = (df["f_panel_seg"].fillna(0) + df["f_anom_seg"].fillna(0)).clip(0, 1)
    obb = (df["f_panel_obb"].fillna(0) + df["f_anom_obb"].fillna(0)).clip(0, 1)
    return ((seg + obb) / 2.0).to_numpy(dtype=np.float64)


def load_upstream(kind: str):
    """-> (candidates df, crop_cls_probs df) for kind 'oof' | 'test'. Raises with a clear message if missing."""
    pc, pp = UP[(kind, "cand")], UP[(kind, "crop")]
    miss = [str(p) for p in (pc, pp) if not p.exists()]
    if miss:
        raise FileNotFoundError(f"stage-4 needs stage-2/3 outputs: missing {miss}. In smoke runs create them with "
                                f"`python src/stage4_smoke_fake.py`.")
    return C.load_df(pc), C.load_df(pp)


def stems_in_scope(kind: str, folds: list | None = None) -> set | None:
    """SMOKE: restrict stage-4 rows to the smoke stems of the requested folds (train+val) / the smoke test stems.
    Full run: None (= no restriction)."""
    if not C.SMOKE:
        return None
    if kind == "test":
        return set(test_stems())
    out: set = set()
    for f in (folds if folds is not None else parse_folds(None)):
        out |= set(fold_train_stems(f)) | set(fold_val_stems(f))
    return out
