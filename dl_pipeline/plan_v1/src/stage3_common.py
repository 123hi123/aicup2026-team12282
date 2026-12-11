# -*- coding: utf-8 -*-
"""Stage 3 shared helpers (PLAN.md strategy 3: perspective-rectified module-level anomaly classifiers).

torch-free: configuration, paths, smoke stem selection, padded rectification + geometric jitter, per-module
statistics and the cross-module *context* features ("跨模組相對脈絡特徵注入"), crop-set IO, metrics.
Imported by stage3_crops.py (CPU), stage3_model.py / stage3_train.py / stage3_infer.py (GPU).

Crop storage (common.SCRATCH/crops/):
  {set}_{MOD}.npy     uint8 (N, P, P, 3) np.lib.format memmap, P = S + 2*pad.  The module quad is rectified
                      (common.rectify convention: long side horizontal) onto the central S x S core; the pad
                      ring holds real image context so training can re-rectify a perturbed quad (detector-like
                      geometry jitter) without touching the full image again.  core == common.rectify(img, quad, (S,S)).
  {set}_{MOD}.parquet one row per crop (see CROP_INDEX_DOC)
  {set}_{MOD}.json    meta; written last = per-set done flag
  {set}_{MOD}.v2.parquet / .v2.json   thermal_v2 tabular features of the same rows (`row` key), written by the
                      stage3_crops 'v2' step once Stage-2 candidates exist (module-set definition: stage3_v2.py);
                      merged into the crop table by load_crop_table(v2=True)
  sets: gt (all train GT objects), rt (IR only: GT objects of a colormap-round-tripped copy of every train IR image),
        glare (EO only: synthetic specular glare painted on a subset of normal train modules = hard negatives),
        oof (Stage-2 OOF candidates of train images), test (Stage-2 test candidates)

Context features (ctx_*): per-module in-quad statistics (EO luma of the glare-normalised crop + raw-image glare
fraction; IR gray channel, relative-rise channel stats, hot-pixel fraction, hot-blob elongation) expressed
relative to the median of the same statistic over all modules of the same image and set (GT objects for GT rows,
candidates for candidate rows): '_d' = difference, '_r' / rel_area = ratio; plus a few absolute values.

Tabular-Visual Late Fusion input (TAB_COLS[mod]) = CTX_COLS[mod] + thermal_v2 FEATURE_COLS_{IR,EO} (stage3_v2.FEAT_COLS),
with a per-column transform TAB_TF (0 identity, 1 log, 2 signed log1p for the heavy-tailed z / peak columns) applied
inside the model before the robust (median / IQR) train-fold standardisation stored in the checkpoint.

Config: configs/v1.yaml `stage3:` merged over S3_DEFAULTS below (keys absent from v1.yaml are documented there).
"""
from __future__ import annotations

import json
import os
import zlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import common as C
import stage3_v2 as V2

STAGE = "STAGE_3"
NORMAL_GROUPS = tuple(f"G{i:02d}" for i in range(5, 13))        # G05..G12: no hotspot GT, only G07 has 8 cracks

# ----------------------------------------------------------------------------- config
S3_DEFAULTS = {
    "crop_size": {"EO": 384, "IR": 256},
    "crop_margin": 0.0625,          # * pad ring = round(S * margin) px per side (EO 24, IR 16) for jitter re-warp
    "normals_per_epoch": 6000,
    "anomaly_repeat": 4,
    "hardneg_weight": 3.0,
    "epochs": 8,
    "lr": 1.0e-4,
    "wd": 0.05,
    "loss": "focal",                # focal | asl
    "focal_gamma": 2.0,             # *
    "focal_alpha": -1.0,            # * <0 = no alpha balancing (sampling already balances classes)
    "asl": {"gamma_neg": 4.0, "gamma_pos": 0.0, "clip": 0.05},     # *
    "cause_weight": 0.5,            # * weight of the cause CE (anomaly samples only)
    "cause_beta": 0.999,            # * class-balanced (effective number) beta for the cause CE
    "head_lr_mult": 10.0,           # * head lr = lr * mult (backbone lr = lr)
    "warmup_frac": 0.06,            # *
    "min_lr_frac": 0.02,            # * cosine floor
    "drop_path": 0.2,               # *
    "dropout": 0.2,                 # *
    "hidden": 512,                  # * penultimate (fused) width -> PCA-32 embeddings
    "tab_hidden": 64,               # * width of the tabular (ctx_* + thermal_v2) MLP branch
    "tab_drop": 0.15,               # * prob. of replacing a sample's tabular embedding by the learned null embedding
                                    #   (regulariser + makes the 'visual-only' ablation p_vis meaningful)
    "tab_soft_clip": 5.0,           # * standardised tabular inputs -> c*tanh(z/c) (monotone soft clip)
    "tab_aux_weight": 0.3,          # * weight of the auxiliary tab-only binary loss (deep supervision of the branch)
    "v2": dict(V2.V2_DEFAULTS),     # * module-set definition for the thermal_v2 features (see stage3_v2.py)
    "rt": {"p_clip": 0.5, "p_ironbow": 0.5},   # * colormap round trip of the IR 'rt' set (preproc.random_colormap);
                                    #   p_clip 1.0 = always AGC-clipped like the pseudo-colour test IR
    "tab_hgb": {"max_iter": 250, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 40,
                "l2_regularization": 1.0, "max_normals": 60000, "threads": 8},   # * tabular-only HGB baseline
    "grad_clip": 2.0,               # *
    "workers": 8,                   # * DataLoader workers (CPU is shared with other stages)
    "crop_workers": 16,             # * stage3_crops process pool
    "jitter": {"frac": 0.04, "scale": 0.03, "p_gt": 0.9, "p_cand": 0.3},       # *
    "aug": {"p_flip": 0.5, "p_rot90": 0.5, "color": 0.10, "p_glare": 0.10, "p_rt": 0.35},  # *
    "glare_crops": 3000,            # * size of the precomputed EO synthetic-glare hard-negative set
    "glare_per_image": 4,           # *
    "glare_min_area": 300.0,        # * min module area (px^2) to receive synthetic glare
    "hardneg_det_conf": 0.05,       # * normal candidate with f_max_anom >= this = detector false positive (hard)
    "hardneg_glare_q": 0.85,        # * EO normals with raw glare fraction above this quantile are hard
    "ambiguous_iou": 0.1,           # * candidate with anomaly IoU in [this, 0.5) is ignored for training/metrics
    "val_max_normals": 6000,        # * per-epoch validation subset: all anomalies + this many normals
    "anchor_normals": 3000,         # * anchor set (cross-fold feature alignment) = all GT anomalies + N normals
    "pca_dim": 32,
    "ctx": {"hot_rise_iqr": 2.0, "local_hot_k": 2.0, "local_hot_min": 6.0, "raw_glare_thr": 240,
            "raw_core": 128},       # *
    "archs": {
        "convnext": {"timm": "convnext_large.fb_in22k_ft_in1k_384", "input": {"EO": 384, "IR": 256}, "batch": 32},
        "swin": {"timm": "swin_large_patch4_window12_384.ms_in22k_ft_in1k", "input": {"EO": 384, "IR": 384},
                 "batch": 24},
    },
    # per-arch optional keys: infer_batch (default 2*batch), grad_ckpt (auto|true|false, default auto = enable on OOM)
    "tta": ["none", "hflip", "vflip"],
    "ckpt_select": "last",          # * checkpoint used for OOF / test inference: 'last' = final epoch of the fixed
                                    #   schedule (fold-val images never take part in model selection -> honest OOF);
                                    #   'best' = epoch with the best fold-val fused AUPRC (optimistic OOF)
}
SMOKE_DEFAULTS = {"val_max_normals": 400, "glare_crops": 60, "anchor_normals": 200}

# Compute profiles (applied after configs/v1.yaml stage3, before smoke overrides).  Select with
# `stage3.profile: <name>` in v1.yaml or env AICUP_S3_PROFILE=<name> (env wins); default "full" = v1.yaml as is.
# "reduced" brings the full 2 mods x 2 archs x 5 folds run (train + OOF/test inference) under ~7 h on the
# RTX 5090 Laptop (measured by `stage3_train.py --probe`, see diagnostics/stage3_probe.json):
#   swin batch 24 + grad checkpointing (35 img/s) -> batch 16 without checkpointing (47 img/s, 16.7 GB peak);
#   6 epochs x (anomalies x 4 + 4000 normals) instead of 8 x (... + 6000); 3000 validation normals;
#   2-view TTA (none, hflip) for OOF and test (test inference = 5 folds x all candidates dominates).
PROFILES = {
    "full": {},
    "reduced": {
        "epochs": 6,
        "normals_per_epoch": 4000,
        "val_max_normals": 3000,
        "anchor_normals": 1500,
        "tta": ["none", "hflip"],
        "archs": {"swin": {"batch": 16}},
    },
    # reduced + single-view inference (no TTA): ~-1.9 h of inference
    "fast": {
        "epochs": 6,
        "normals_per_epoch": 4000,
        "val_max_normals": 3000,
        "anchor_normals": 1500,
        "tta": ["none"],
        "archs": {"swin": {"batch": 16}},
    },
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def profile_name(yaml_s3: dict | None = None) -> str:
    y = yaml_s3 if yaml_s3 is not None else (C.cfg().get("stage3", {}) or {})
    name = os.environ.get("AICUP_S3_PROFILE") or y.get("profile") or "full"
    if name not in PROFILES:
        raise KeyError(f"unknown stage3 profile {name!r} (known: {sorted(PROFILES)})")
    return name


@lru_cache(maxsize=1)
def s3() -> dict:
    """Effective stage-3 config: S3_DEFAULTS <- v1.yaml stage3 <- profile <- (smoke defaults + yaml smoke.stage3)."""
    c = C.cfg()
    y = c.get("stage3", {}) or {}
    prof = profile_name(y)
    out = _merge(_merge(S3_DEFAULTS, y), PROFILES[prof])
    if C.SMOKE:
        out = _merge(_merge(out, SMOKE_DEFAULTS), (c.get("smoke", {}) or {}).get("stage3", {}) or {})
    out["profile"] = prof
    return out


def s3_full(profile: str | None = None) -> dict:
    """Non-smoke effective config (used to extrapolate full-run time from a smoke-tree probe)."""
    import yaml
    y = (yaml.safe_load((C.PLAN_MAIN / "configs" / "v1.yaml").read_text(encoding="utf-8")) or {}).get("stage3", {}) or {}
    prof = profile or profile_name(y)
    out = _merge(_merge(S3_DEFAULTS, y), PROFILES[prof])
    out["profile"] = prof
    return out


def seed() -> int:
    return int(C.cfg().get("seed", 2026))


def crop_geom(mod: str) -> tuple:
    """(S core size, pad, P padded size)."""
    S = int(s3()["crop_size"][mod])
    pad = int(round(S * float(s3()["crop_margin"])))
    return S, pad, S + 2 * pad


def stable_hash(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------- paths
CROPS = C.SCRATCH / "crops"
PREDS = C.SCRATCH / "stage3_preds"
OOF_CANDS = C.OOF / "candidates.parquet"
TEST_CANDS = C.TEST_PREDS / "candidates.parquet"
OUT_OOF = C.OOF / "crop_cls_probs.parquet"
OUT_TEST = C.TEST_PREDS / "crop_cls_probs.parquet"
OUT_TEST_EMB = C.TEST_PREDS / "crop_cls_emb_folds.parquet"     # test embeddings under every fold model (Stage 4)
REPORT = C.DIAG / "stage3_report.json"
PROBE = C.DIAG / "stage3_probe.json"
for _d in (CROPS, PREDS):
    _d.mkdir(parents=True, exist_ok=True)


def crop_paths(set_name: str, mod: str) -> dict:
    b = CROPS / f"{set_name}_{mod}"
    return {"npy": b.with_suffix(".npy"), "index": b.with_suffix(".parquet"), "meta": b.with_suffix(".json"),
            "v2": CROPS / f"{set_name}_{mod}.v2.parquet", "v2meta": CROPS / f"{set_name}_{mod}.v2.json"}


def file_sig(path: Path) -> list | None:
    """(size, mtime_ns) of a file (staleness key of derived tables), None if missing."""
    try:
        st = Path(path).stat()
    except FileNotFoundError:
        return None
    return [int(st.st_size), int(st.st_mtime_ns)]


def cands_path_for(set_name: str) -> Path:
    """Stage-2 candidates that define the thermal_v2 module set of a crop set's images."""
    return TEST_CANDS if set_name == "test" else OOF_CANDS


def v2_signature(set_name: str, mod: str) -> dict:
    """Everything the v2 table of a crop set depends on semantically: the crop set itself, the Stage-2 candidates,
    the module-set config and the thermal_v2 parameters / feature lists.  (Source edits of thermal_v2.py /
    stage3_v2.py are tracked separately by v2_src_md5 and only warned about: a cosmetic edit must not invalidate
    tables that trained checkpoints were fitted on.)"""
    import thermal_v2 as TV
    meta = json.loads(crop_paths(set_name, mod)["meta"].read_text())
    return {"crop_time": meta.get("time"), "crop_n": meta.get("n"), "cands": file_sig(cands_path_for(set_name)),
            "v2_cfg": s3()["v2"], "rt_cfg": s3()["rt"] if set_name == "rt" else None,
            "tv_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TV.PARAMS.items()},
            "feat_cols": FEAT_COLS[mod]}


def v2_src_md5() -> str:
    import hashlib
    src = Path(__file__).resolve().parent
    h = hashlib.md5()
    for f in ("thermal_v2.py", "stage3_v2.py"):
        h.update((src / f).read_bytes())
    return h.hexdigest()


def v2_done(set_name: str, mod: str, check_sig: bool = True) -> bool:
    p = crop_paths(set_name, mod)
    if not (set_done(set_name, mod) and p["v2"].exists() and p["v2meta"].exists()):
        return False
    if not check_sig:
        return True
    meta = json.loads(p["v2meta"].read_text())
    if meta.get("signature") != json.loads(jdump(v2_signature(set_name, mod))):
        return False
    if meta.get("src_md5") != v2_src_md5() and not _V2_WARNED.get((set_name, mod)):
        _V2_WARNED[(set_name, mod)] = True
        print(f"   [warn] {p['v2']} was computed with other thermal_v2.py / stage3_v2.py sources (parameters "
              "unchanged); rerun `stage3_crops.py --steps v2 --force` before training if the edit changes values")
    return True


_V2_WARNED = {}


def set_done(set_name: str, mod: str) -> bool:
    p = crop_paths(set_name, mod)
    return p["meta"].exists() and p["index"].exists() and p["npy"].exists()


def ckpt_dir(mod: str, arch: str, fold: int) -> Path:
    return C.CKPT / f"cls_{mod.lower()}_crop" / arch / f"fold{fold}"


def model_done(mod: str, arch: str, fold: int) -> bool:
    d = ckpt_dir(mod, arch, fold)
    return (d / "best.pt").exists() and (d / "DONE.json").exists()


def pred_path(mod: str, arch: str, fold: int, part: str) -> Path:
    return PREDS / f"{mod}_{arch}_fold{fold}_{part}.npz"


def sets_for(mod: str) -> list:
    return ["gt", "rt", "oof", "test"] if mod == "IR" else ["gt", "glare", "oof", "test"]


# ----------------------------------------------------------------------------- stems (smoke restriction)
@lru_cache(maxsize=1)
def _anomaly_stems() -> frozenset:
    gt = C.load_gt()
    out = set()
    for k, objs in gt.items():
        if any(o["label"] in ("crack", "hotspot") for o in objs):
            out.add(C.parse_key(k)[2])
    return frozenset(out)


def _smoke_pick(stem_list, n: int, rng: np.random.Generator) -> list:
    """Half anomaly-containing stems, half normal ones (incl. G05-G12 hard negatives when available)."""
    an = _anomaly_stems()
    G = C.groups()
    a = [s for s in stem_list if s in an]
    hard = [s for s in stem_list if s not in an and G.get(s) in NORMAL_GROUPS]
    na = min(len(a), n // 2)
    nh = min(len(hard), (n - na) // 2)
    pick = list(rng.choice(a, na, replace=False)) if na else []
    pick += list(rng.choice(hard, nh, replace=False)) if nh else []
    rest = [s for s in stem_list if s not in set(pick)]
    no = min(len(rest), n - len(pick))
    pick += list(rng.choice(rest, no, replace=False)) if no else []
    return sorted(str(s) for s in pick)


@lru_cache(maxsize=16)
def fold_lists(fold: int) -> dict:
    """{'train': stems, 'val': stems, 'test': stems} for a fold; restricted to cfg smoke_fold_stems in SMOKE.
    SMOKE (run_v1.sh integration): the pipeline-wide lists of stage2_data.smoke_lists, so the crop sets / OOF rows
    are exactly the images that carry real Stage-2 candidates (the older stand-alone selection `_smoke_pick` is
    kept for AICUP_S3_OWN_SMOKE=1 runs on fake candidates)."""
    tr, va, te = C.fold_stems(fold, "train"), C.fold_stems(fold, "val"), list(C.stems("test"))
    if not C.SMOKE:
        return {"train": tr, "val": va, "test": te}
    if os.environ.get("AICUP_S3_OWN_SMOKE", "0") != "1":
        import stage2_data as D2
        return D2.smoke_lists(fold)
    n = int(C.cfg().get("smoke_fold_stems", 40))
    rng = np.random.default_rng(seed() + 101 * fold)
    rt = np.random.default_rng(seed() + 7)                     # same test subset for every fold
    return {"train": _smoke_pick(tr, n, rng), "val": _smoke_pick(va, n, rng),
            "test": sorted(str(s) for s in rt.choice(te, min(n, len(te)), replace=False))}


def stems_needed(folds) -> dict:
    """Union of stems needed by `folds` -> {'train': [...], 'test': [...]} (all stems in a full run)."""
    if not C.SMOKE:
        return {"train": list(C.stems("train")), "test": list(C.stems("test"))}
    tr, te = set(), set()
    for f in folds:
        L = fold_lists(f)
        tr |= set(L["train"]) | set(L["val"])
        te |= set(L["test"])
    return {"train": sorted(tr), "test": sorted(te)}


# ----------------------------------------------------------------------------- geometry
def _dst(S: int, pad: int) -> np.ndarray:
    return np.array([[pad, pad], [pad + S - 1, pad], [pad + S - 1, pad + S - 1], [pad, pad + S - 1]], np.float32)


def canonical_quad(quad) -> np.ndarray:
    """common.rectify corner convention: order_quad, then roll so the long edge maps to the horizontal axis."""
    q = C.order_quad(quad).astype(np.float32)
    if np.linalg.norm(q[3] - q[0]) > np.linalg.norm(q[1] - q[0]):
        q = np.roll(q, -1, axis=0)
    return q


def quad_ok(quad) -> bool:
    q = np.asarray(quad, np.float64).reshape(-1, 2)
    return len(q) == 4 and np.isfinite(q).all() and C.poly_area(q) >= 2.0


def rectify_padded(img: np.ndarray, quad, S: int, pad: int) -> np.ndarray:
    """Rectify quad onto the S x S core of a (S+2pad)^2 canvas (pad ring = surrounding image)."""
    P = S + 2 * pad
    shape = (P, P) + img.shape[2:]
    if not quad_ok(quad):
        return np.zeros(shape, img.dtype)
    M = cv2.getPerspectiveTransform(canonical_quad(quad), _dst(S, pad))
    return cv2.warpPerspective(img, M, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)


def core_of(padded: np.ndarray, S: int, pad: int) -> np.ndarray:
    return np.ascontiguousarray(padded[pad:pad + S, pad:pad + S])


def jitter_warp(padded: np.ndarray, S: int, pad: int, rng: np.random.Generator, frac: float,
                scale: float) -> np.ndarray:
    """Re-rectify a perturbed quad from the padded crop: every core corner moves by U(-frac, frac)*S per axis
    plus a global scale U(1-scale, 1+scale) about the centre (== rectifying a jittered quad in the image)."""
    P = S + 2 * pad
    c0 = _dst(S, pad).astype(np.float64)
    ctr = c0.mean(axis=0)
    c = ctr + (c0 - ctr) * rng.uniform(1.0 - scale, 1.0 + scale) + rng.uniform(-frac, frac, size=(4, 2)) * S
    c = np.clip(c, 0, P - 1).astype(np.float32)
    M = cv2.getPerspectiveTransform(c, _dst(S, 0))
    return cv2.warpPerspective(padded, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)


def quad_aspect(quad) -> float:
    q = np.asarray(quad, np.float64).reshape(-1, 2)
    if len(q) != 4:
        return 1.0
    a = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    b = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    return float(max(a, b) / max(min(a, b), 1e-6))


# ----------------------------------------------------------------------------- module statistics / context
STAT_KEYS = {
    "EO": ["area", "aspect", "fg_frac", "mean", "std", "p05", "p95", "grad", "dark_frac", "glare_raw"],
    "IR": ["area", "aspect", "fg_frac", "mean", "std", "p95", "rise_max", "rise_p95", "hot_frac", "hotl_frac",
           "hot_elong", "hot_blob_frac"],
}
# (ctx column, kind, stat, scale-or-eps).  kind: abs -> stat*scale ; diff -> (stat - median)*scale ;
# ratio -> (stat + eps) / (median + eps)
CTX_DEF = {
    "EO": [("ctx_rel_area", "ratio", "area", 1.0), ("ctx_aspect", "abs", "aspect", 1.0),
           ("ctx_fg_frac", "abs", "fg_frac", 1.0), ("ctx_y_mean", "abs", "mean", 1 / 255),
           ("ctx_y_mean_d", "diff", "mean", 1 / 255), ("ctx_y_std_r", "ratio", "std", 1.0),
           ("ctx_y_p95_d", "diff", "p95", 1 / 255), ("ctx_y_p05_d", "diff", "p05", 1 / 255),
           ("ctx_grad", "abs", "grad", 1 / 255), ("ctx_grad_r", "ratio", "grad", 0.5),
           ("ctx_dark_frac", "abs", "dark_frac", 1.0), ("ctx_glare_raw", "abs", "glare_raw", 1.0),
           ("ctx_glare_raw_d", "diff", "glare_raw", 1.0)],
    "IR": [("ctx_rel_area", "ratio", "area", 1.0), ("ctx_aspect", "abs", "aspect", 1.0),
           ("ctx_fg_frac", "abs", "fg_frac", 1.0), ("ctx_g_mean", "abs", "mean", 1 / 255),
           ("ctx_g_mean_d", "diff", "mean", 1 / 255), ("ctx_g_std_r", "ratio", "std", 1.0),
           ("ctx_g_p95_d", "diff", "p95", 1 / 255), ("ctx_rise_max", "abs", "rise_max", 1 / 255),
           ("ctx_rise_max_d", "diff", "rise_max", 1 / 255), ("ctx_rise_p95_d", "diff", "rise_p95", 1 / 255),
           ("ctx_hot_frac", "abs", "hot_frac", 1.0), ("ctx_hot_frac_d", "diff", "hot_frac", 1.0),
           ("ctx_hotl_frac", "abs", "hotl_frac", 1.0), ("ctx_hot_elong", "abs", "hot_elong", 1.0),
           ("ctx_hot_blob_frac", "abs", "hot_blob_frac", 1.0)],
}
MED_KEYS = {m: sorted({st for _, kind, st, _ in CTX_DEF[m] if kind != "abs"}) for m in C.MODS}
CTX_COLS = {m: [c for c, *_ in CTX_DEF[m]] for m in C.MODS}
# columns fed to the network through log() (positive ratios / elongations)
CTX_LOG = {m: [c for c, kind, st, _ in CTX_DEF[m] if kind == "ratio" or st in ("aspect", "hot_elong")]
           for m in C.MODS}
ALL_CTX_COLS = sorted(set(CTX_COLS["EO"]) | set(CTX_COLS["IR"]))

# thermal_v2 model-input columns (IR 末端亮點 v2 + hot-region geometry | EO relative brightness / highlight)
FEAT_COLS = V2.FEAT_COLS
ALL_FEAT_COLS = V2.ALL_FEAT_COLS
# heavy-tailed signed columns (robust z's up to |z| ~ 1e2, peak rises, EO relative L) -> sign(x) * log1p(|x|)
SLOG_COLS = {"v2_dself", "v2_dself_n", "v2_zknn", "v2_zknn_dself", "v2_zglob", "v2_zglob_dself", "eo_rel_L",
             "eo_rel_L_z", "eo_rel_contrast"}
TAB_COLS = {m: CTX_COLS[m] + FEAT_COLS[m] for m in C.MODS}
TAB_TF = {m: [1 if c in set(CTX_LOG[m]) else (2 if c in SLOG_COLS else 0) for c in TAB_COLS[m]] for m in C.MODS}


@lru_cache(maxsize=1)
def _ir_hot_thr() -> float:
    import preproc as P
    rs = float(P.stage1_params()["ir_thermal"]["rise_scale"])
    return 128.0 + rs * float(s3()["ctx"]["hot_rise_iqr"])


def module_stats(core: np.ndarray, mod: str) -> dict:
    """In-quad statistics of one rectified core crop (S x S x 3 uint8). 'area', 'aspect', 'glare_raw' are
    geometry / raw-image stats filled in by the caller."""
    cc = s3()["ctx"]
    if mod == "EO":
        y = cv2.cvtColor(core, cv2.COLOR_RGB2GRAY)
        fg = core.max(axis=2) > C.BLACK_THR
    else:
        y = np.ascontiguousarray(core[..., 0])
        fg = y > C.BLACK_THR
    nfg = int(fg.sum())
    st = {"fg_frac": nfg / fg.size}
    if nfg < 0.05 * fg.size:                       # (almost) empty quad: fall back to all pixels
        fg = np.ones_like(fg)
        nfg = fg.size
    v = y[fg].astype(np.float32)
    p05, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    st.update(mean=float(v.mean()), std=float(v.std()), p05=float(p05), p95=float(p95))
    if mod == "EO":
        yf = y.astype(np.float32)
        g = cv2.magnitude(cv2.Sobel(yf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(yf, cv2.CV_32F, 0, 1, ksize=3))
        ero = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        st["grad"] = float(g[ero].mean()) if ero.any() else float(g[fg].mean())
        st["dark_frac"] = float((v < 0.6 * max(p50, 1.0)).mean())
        return st
    r = np.ascontiguousarray(core[..., 1])
    rv = cv2.medianBlur(r, 3)[fg].astype(np.float32)
    st.update(rise_max=float(rv.max()), rise_p95=float(np.percentile(rv, 95)),
              hot_frac=float((r[fg] >= _ir_hot_thr()).mean()))
    thr = p50 + max(float(cc["local_hot_min"]), float(cc["local_hot_k"]) * float(p75 - p25))
    hot = fg & (cv2.medianBlur(y, 3) > thr)
    st["hotl_frac"] = float(hot[fg].mean())
    elong, blob = 1.0, 0.0
    if hot.any():
        n, lab, sts, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
        if n > 1:
            j = 1 + int(np.argmax(sts[1:, cv2.CC_STAT_AREA]))
            area_j = int(sts[j, cv2.CC_STAT_AREA])
            if area_j >= max(20, int(0.002 * nfg)):       # ignore JPEG / upsampling speckle
                blob = float(area_j) / nfg
                ys, xs = np.nonzero(lab == j)
                ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)) + 1e-9 * np.eye(2))
                elong = float(np.sqrt(max(ev[1], 0.25) / max(ev[0], 0.25)))
    st.update(hot_elong=elong, hot_blob_frac=blob)
    return st


def raw_glare_frac(raw_rgb: np.ndarray, quad) -> float:
    """Fraction of in-quad foreground pixels of the RAW EO image with luma >= raw_glare_thr (specular glare)."""
    cc = s3()["ctx"]
    S = int(cc["raw_core"])
    core = core_of(rectify_padded(raw_rgb, quad, S, 0), S, 0)
    fg = core.max(axis=2) > C.BLACK_THR
    if fg.sum() < 4:
        return 0.0
    y = cv2.cvtColor(core, cv2.COLOR_RGB2GRAY)
    return float((y[fg] >= int(cc["raw_glare_thr"])).mean())


def ctx_vector(mod: str, st: dict, med: dict) -> np.ndarray:
    """CTX_COLS[mod]-ordered context features from module stats + per-image medians."""
    out = np.empty(len(CTX_DEF[mod]), np.float32)
    for i, (_, kind, k, a) in enumerate(CTX_DEF[mod]):
        x = float(st[k])
        if kind == "abs":
            out[i] = x * a
        elif kind == "diff":
            out[i] = (x - float(med[k])) * a
        else:
            out[i] = (x + a) / (float(med[k]) + a)
    return out


def add_ctx_columns(df, mod: str, group_cols=("key",), med_from=None):
    """Adds med_* (per-image median over the rows of the same image) and ctx_* columns to a stats frame with
    st_* columns.  med_from: optional frame (key + med_*) providing the medians instead (glare set)."""
    import pandas as pd
    st_cols = {k: f"st_{k}" for k in STAT_KEYS[mod]}
    if med_from is None:
        med = df.groupby(list(group_cols))[[st_cols[k] for k in MED_KEYS[mod]]].median()
        med.columns = [f"med_{c[3:]}" for c in med.columns]
        df = df.drop(columns=[c for c in df.columns if c.startswith("med_")]).merge(
            med.reset_index(), on=list(group_cols), how="left")
    else:
        mcols = [f"med_{k}" for k in MED_KEYS[mod]]
        df = df.drop(columns=[c for c in df.columns if c.startswith("med_")]).merge(
            med_from[list(group_cols) + mcols].drop_duplicates(list(group_cols)), on=list(group_cols), how="left")
    stv = df[[st_cols[k] for k in STAT_KEYS[mod]]].to_numpy(np.float64)
    mdv = df[[f"med_{k}" for k in MED_KEYS[mod]]].to_numpy(np.float64)
    si = {k: i for i, k in enumerate(STAT_KEYS[mod])}
    mi = {k: i for i, k in enumerate(MED_KEYS[mod])}
    ctx = {}
    for col, kind, k, a in CTX_DEF[mod]:
        x = stv[:, si[k]]
        if kind == "abs":
            ctx[col] = x * a
        elif kind == "diff":
            ctx[col] = (x - mdv[:, mi[k]]) * a
        else:
            ctx[col] = (x + a) / (mdv[:, mi[k]] + a)
    return pd.concat([df.drop(columns=[c for c in df.columns if c in ctx]),
                      pd.DataFrame(ctx, index=df.index).astype(np.float32)], axis=1)


# ----------------------------------------------------------------------------- crop-set IO
def load_index(set_name: str, mod: str, v2: bool = False):
    """Crop index of a finished set (None if missing).  v2=True merges the thermal_v2 table (stage3_crops 'v2' step;
    raises if missing or stale - the features must describe exactly these rows)."""
    import pandas as pd
    p = crop_paths(set_name, mod)
    if not set_done(set_name, mod):
        return None
    df = pd.read_parquet(p["index"])
    df["set"] = set_name
    if v2:
        if not v2_done(set_name, mod, check_sig=False):
            raise FileNotFoundError(f"{p['v2']} missing - run `python src/stage3_crops.py --steps v2` "
                                    "(needs the Stage-2 candidates)")
        if not v2_done(set_name, mod):
            raise RuntimeError(f"{p['v2']} is stale (crop set / candidates / config / thermal_v2 changed) - rerun "
                               "`python src/stage3_crops.py --steps v2`")
        t = pd.read_parquet(p["v2"])
        df = df.drop(columns=[c for c in t.columns if c != "row" and c in df.columns])
        df = df.merge(t, on="row", how="left", validate="one_to_one")
        if df[FEAT_COLS[mod]].isna().any().any():
            raise RuntimeError(f"{p['v2']}: thermal_v2 features missing for some rows of {set_name}_{mod}")
    return df


def load_crop_table(mod: str, sets=None, v2: bool = True):
    """Concatenated index of all finished crop sets of a modality -> (df with 'set_id', {set_id: npy path}).
    v2=True (training / inference): every set must carry its thermal_v2 feature table."""
    import pandas as pd
    sets = sets or sets_for(mod)
    frames, paths = [], {}
    for sid, name in enumerate(sets):
        df = load_index(name, mod, v2=v2)
        if df is None or not len(df):
            continue
        df["set_id"] = sid
        frames.append(df)
        paths[sid] = str(crop_paths(name, mod)["npy"])
    if not frames:
        raise FileNotFoundError(f"no crop sets for {mod} under {CROPS} - run stage3_crops.py")
    return pd.concat(frames, ignore_index=True, sort=False), paths


class CropStore:
    """Lazily opened read-only memmaps of the crop sets (safe to pickle into DataLoader workers)."""

    def __init__(self, paths: dict):
        self.paths = dict(paths)
        self._mm = {}

    def __getstate__(self):
        return {"paths": self.paths, "_mm": {}}

    def get(self, set_id: int, row: int) -> np.ndarray:
        mm = self._mm.get(set_id)
        if mm is None:
            mm = self._mm[set_id] = np.load(self.paths[set_id], mmap_mode="r")
        return np.asarray(mm[row])


# ----------------------------------------------------------------------------- metrics
def bin_metrics(y, p) -> dict:
    """AUPRC / AUROC / best-F1 (+ threshold) for binary targets (None where undefined)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    y = np.asarray(y).astype(int)
    p = np.asarray(p, np.float64)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "auprc": None, "auroc": None, "best_f1": None, "thr": None,
           "prec_at_thr": None, "rec_at_thr": None}
    if len(y) == 0 or y.min() == y.max():
        return out
    out["auprc"] = float(average_precision_score(y, p))
    out["auroc"] = float(roc_auc_score(y, p))
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    i = int(np.argmax(f1))
    out.update(best_f1=float(f1[i]), thr=float(th[i]), prec_at_thr=float(pr[i]), rec_at_thr=float(rc[i]))
    return out


def cause_metrics(y_true, P, cids) -> dict:
    """Accuracy / macro-F1 (over causes present in y_true) / per-cause recall of argmax(P)."""
    from sklearn.metrics import f1_score
    y = np.asarray(y_true, int)
    if len(y) == 0:
        return {"n": 0, "acc": None, "macro_f1": None, "recall": {}}
    pred = np.asarray(P).argmax(axis=1)
    present = sorted(set(y.tolist()))
    rec = {cids[c]: float((pred[y == c] == c).mean()) for c in present}
    return {"n": int(len(y)), "acc": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
            "recall": rec, "support": {cids[c]: int((y == c).sum()) for c in present}}


def jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=C._json_default)


def env_info() -> dict:
    return {"smoke": C.SMOKE, "plan": str(C.PLAN), "pid": os.getpid()}
