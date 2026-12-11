# -*- coding: utf-8 -*-
"""Stage 4 (reasons, WP-F) shared helpers - contract: SCHEMAS_V2.md sections 1.3 and 8.

  * p4(sect)        effective Stage-4 parameters: the v1 dict (stage4_common.s4()[sect], stage4_vlm.vcfg() for `vlm`)
                    deep-merged with v2.yaml `stage4.<sect>`  (v1 Stage-4 functions index their params directly);
  * paths           FEAT / CLF / VLM / MBR tables of the RUN tree, CKPT_DIR = CKPT/vlm_reason_v2, scratch files;
  * v1 patch        stage4_common.CKPT_DIR -> CKPT/vlm_reason_v2 (v1 train_adapter / clf_path / vlm_dir write there);
                    the empty CKPT/vlm_reason directory the v1 import created inside the v2 tree is removed;
  * row identity    ROW_ID = (key, view, source, cand_id, gt_idx); filled polygons are keyed by (key, fill_id);
  * GT causes       bank lookup only (never the live BERTScore path, rule R10).

IR only: EO reasons are inherited verbatim from plan_v1 (s4v2_mbr appends them with reason_src = 'v1').
Lazy re-exports (so WP-G / WP-H can import everything from one place without import cycles):
    pool_mask, pool_reasons, image_context (s4v2_features); fuse_v2, xmodal_table, ReasonLookup (s4v2_mbr);
    build_ctx_v2, prompt_text_v2, fill (s4v2_vlm).
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (MUST be the first project import, rule R2)

import copy
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import reasonbank as rb  # noqa: E402  (v1, bank lookups only)
import stage4_common as S4  # noqa: E402  (v1)

C = V.C
MOD = "IR"
LABEL = "hotspot"

# ----------------------------------------------------------------------------- v1 path patch (section 1.3)
CKPT_DIR = V.CKPT / "vlm_reason_v2"
V.guard_write(CKPT_DIR)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
S4.CKPT_DIR = CKPT_DIR                                   # v1 clf_path / vlm_dir / train_adapter resolve it at call time
_v1_dir = V.CKPT / "vlm_reason"
try:                                                     # created (empty) by the v1 import inside the v2 tree
    if _v1_dir.is_dir() and not _v1_dir.is_symlink():
        os.rmdir(_v1_dir)
except OSError:                                          # not empty, or a concurrent process removed it first
    pass

S4_SCRATCH = V.SCRATCH / "stage4"
S5_SCRATCH = V.SCRATCH / "stage5"
FEAT = {"oof": V.tbl("oof", "stage4_features"), "test": V.tbl("test", "stage4_features")}
CLF = {"oof": V.tbl("oof", "stage4_clf_probs"), "test": V.tbl("test", "stage4_clf_probs")}
VLM = {"oof": V.tbl("oof", "stage4_vlm_probs"), "test": V.tbl("test", "stage4_vlm_probs")}
MBR = {"oof": V.tbl("oof", "reason_mbr"), "test": V.tbl("test", "reason_mbr")}
REPORT = V.DIAG / "stage4_v2_report.json"
PLAN_JSON = CKPT_DIR / "vlm_plan.json"
PLAN_ROWS = S4_SCRATCH / "vlm_plan_rows.parquet"         # per-row plan behind vlm_plan.json (infer / merge read it)
XMODAL_JSON = CKPT_DIR / "xmodal.json"
MBR_PARAMS = CKPT_DIR / "mbr_params.json"
CLF_CALIB = CKPT_DIR / "cause_clf_IR_calib.json"
FILL_REQUEST = S5_SCRATCH / "fill_request.parquet"       # written by s5v2_submit --steps plan
FILL_RESULT = S5_SCRATCH / "fill_result.parquet"         # request rows + fill_id + reason (written by S5_fill)

ID_COLS = list(S4.ID_COLS)                               # key, split, mod, stem, source, cand_id, gt_idx
ROW_ID = ["key", "view", "source", "cand_id", "gt_idx"]  # identity of a non-filled Stage-4 row
VLM_SRCS = ("v2_infer", "v1_cache", "v1_oof_leaky", "none")
VLM_REAL = ("v2_infer", "v1_cache")                      # sources that count for vlm_cover
REQUEST_COLS = ["key", "view", "cand_id", "poly", "origin", "variants", "n_variants"]


def clf_path(fold: int) -> Path:
    return CKPT_DIR / f"cause_clf_{MOD}_fold{int(fold)}.pkl"


def seed() -> int:
    return int(V.cfg().get("seed", 2026))


def cids() -> list:
    """Hotspot cause cluster ids, bank order (hotspot_0 .. hotspot_3)."""
    return rb.clusters_for(LABEL)


def prior_vec() -> np.ndarray:
    pr = rb.prior(LABEL)
    return np.array([pr[c] for c in cids()], dtype=np.float64)


# ----------------------------------------------------------------------------- config
@lru_cache(maxsize=None)
def _p4(sect: str) -> dict:
    over = (V.cfg().get("stage4") or {}).get(sect) or {}
    if sect == "vlm":
        import stage4_vlm as SV                          # heavy (cv2, pandas): only when the VLM params are needed
        base = SV.vcfg()
    elif sect in ("features", "clf", "mbr"):
        base = S4.s4()[sect]
    elif sect in ("pool", "xmodal"):                     # v2-only sections
        base = {}
    else:
        raise KeyError(f"p4: unknown stage4 section {sect!r} (features | clf | mbr | vlm | pool | xmodal)")
    out = V.deep_merge(copy.deepcopy(base), over)
    if sect == "vlm":
        out["paired_px"] = out.get("paired_px") or out["full_px"]
        out["infer_min_p"] = float(out.get("infer_min_p") or out["min_p_anom"])
        if out.get("mode") not in ("reuse_v1", "retrain"):
            raise ValueError(f"stage4.vlm.mode must be reuse_v1 | retrain, got {out.get('mode')!r}")
        out["test_adapters"] = [int(j) for j in out.get("test_adapters") or []]
        if not out["test_adapters"]:
            raise ValueError("stage4.vlm.test_adapters is empty")
    return out


def p4(sect: str) -> dict:
    """Effective parameters of one Stage-4 section (a private deep copy: v1 code may be handed the dict)."""
    return copy.deepcopy(_p4(sect))


# ----------------------------------------------------------------------------- report
def report_update(section: str, obj) -> None:
    """Merge one section into diagnostics/stage4_v2_report.json (each step owns its section)."""
    rep = V.read_json(REPORT) if REPORT.exists() else {}
    rep[section] = obj
    V.write_json(REPORT, rep)


def report_section(section: str) -> dict:
    return (V.read_json(REPORT).get(section) or {}) if REPORT.exists() else {}


# ----------------------------------------------------------------------------- step resumability
# The driver never passes --force to Stage 4, and the Stage-5 search state is keyed on the mtime of the Stage-4
# tables: a step whose inputs did not change must leave its outputs untouched. Every step that rewrites tables
# (S4_clf, S4_vlm_merge, S4_mbr) records `{"sig": <identity of its inputs>, "run_id": <time_ns of the run>}` in
# SCRATCH/stage4/{step}.done.json; a downstream step puts the upstream `run_id` in its own signature, so a redone
# upstream step invalidates it, while S5_fill (which upserts into the TEST tables only) invalidates nothing.
def stamp(p) -> list | None:
    """[size, mtime_ns] of a file, None when it is absent."""
    p = Path(p)
    if not p.exists():
        return None
    st = p.stat()
    return [int(st.st_size), int(st.st_mtime_ns)]


def cfg_hash(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def done_path(step: str) -> Path:
    return S4_SCRATCH / f"{step}.done.json"


def done_read(step: str) -> dict:
    """The record of the last completed run of `step` ({} when there is none or it is unreadable)."""
    p = done_path(step)
    if not p.exists():
        return {}
    try:
        d = V.read_json(p)
    except (OSError, ValueError) as e:
        print(f"[s4v2] WARN {p} is unreadable ({type(e).__name__}: {e}) -> the step is redone", flush=True)
        return {}
    return d if isinstance(d, dict) else {}


def run_id(step: str):
    """Identity of the last completed run of an upstream step (None = never completed)."""
    return done_read(step).get("run_id")


def done_current(step: str, sig: dict, outputs) -> bool:
    """True when `step` completed with exactly this input signature and all its outputs still exist."""
    d = done_read(step)
    return bool(d) and d.get("sig") == jclean(sig) and all(Path(o).exists() for o in outputs)


def done_clear(step: str) -> None:
    """Called BEFORE a step rewrites its outputs: a run killed half-way must not look complete."""
    p = V.guard_write(done_path(step))
    if p.exists():
        p.unlink()


def done_write(step: str, sig: dict, **extra) -> None:
    V.write_json(done_path(step), jclean({"sig": sig, "run_id": time.time_ns(), **extra}))


def feature_build(kind: str):
    """Identity of the current build of {kind} stage4_features: the signature file s4v2_features writes after the
    table (content + mtime). S5_fill appends rows to the test table without touching it."""
    p = S4_SCRATCH / f"features_{kind}.sig.json"
    return [stamp(p), V.read_json(p)] if p.exists() else None


# ----------------------------------------------------------------------------- GT causes (bank lookup, R10)
def cause_of(reason, label: str = LABEL):
    """Cluster id of a GT reason sentence by bank lookup only: exact train sentence, else the cluster a bank
    candidate scores best on, else None. Never the live BERTScore path (it defaults to cuda)."""
    r = (reason or "").strip() if isinstance(reason, str) else ""
    if not r:
        return None
    b = rb.load_bank()
    i = b["sent_index"].get(r)
    if i is not None and b["labels"][i] == label:
        return b["sent_cluster"][i]
    j = b["cand_index"].get(r)
    if j is None or b["cand_label"][j] != label:
        return None
    ids = rb.clusters_for(label)
    cols = [b["cluster_index"][c] for c in ids]
    return ids[int(np.argmax(b["S"][j, cols]))]


@lru_cache(maxsize=1)
def hotspot_gt() -> dict:
    """key -> [(gt_idx, ordered quad (4,2), cause | None, reason)] of every train IR hotspot GT object."""
    import stage4_features as SF
    out: dict = {}
    for key, objs in C.load_gt(MOD).items():
        rows = []
        for gi, o in enumerate(objs):
            if o["label"] != LABEL:
                continue
            reason = (o.get("reason") or "").strip()
            rows.append((gi, SF.gt_quad(o["points"]), cause_of(reason), reason))
        if rows:
            out[key] = rows
    return out


# ----------------------------------------------------------------------------- probability / frame helpers
pjson, pload, pvec, vdict = S4.pjson, S4.pload, S4.pvec, S4.vdict


def pmat(col, eps: float = 0.0) -> np.ndarray:
    """Series / list of probability JSON strings -> (n, K) matrix in cids() order; empty / missing -> NaN row."""
    ids = cids()
    vals = list(col)
    if not vals:
        return np.zeros((0, len(ids)))
    return np.stack([pvec(s, ids, eps) for s in vals])


def pjson_rows(P: np.ndarray) -> list:
    ids = cids()
    return [pjson(vdict(p, ids)) for p in np.asarray(P)]


def with_fill_cols(df):
    """Every Stage-4 table carries filled (bool) / fill_id (int64, -1 unless a filled polygon without candidate)."""
    df = df.copy()
    if "filled" not in df.columns:
        df["filled"] = False
    if "fill_id" not in df.columns:
        df["fill_id"] = -1
    df["filled"] = df["filled"].fillna(False).astype(bool)
    df["fill_id"] = df["fill_id"].fillna(-1).astype(np.int64)
    return df


def row_key(df) -> list:
    """Hashable identity per row: (key, view, source, cand_id, gt_idx) or ('fill', key, fill_id)."""
    fid = df["fill_id"].to_numpy() if "fill_id" in df.columns else np.full(len(df), -1)
    return [("fill", k, int(f)) if f >= 0 else (k, v, s, int(c), int(g))
            for k, v, s, c, g, f in zip(df["key"], df["view"], df["source"], df["cand_id"], df["gt_idx"], fid)]


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def jclean(obj):
    """Plain-python copy of a report object (numpy scalars / arrays / NaN-free keys) for V.write_json."""
    return json.loads(json.dumps(obj, default=json_default))


# ----------------------------------------------------------------------------- lazy re-exports
_LAZY = {"pool_mask": "s4v2_features", "pool_reasons": "s4v2_features", "image_context": "s4v2_features",
         "fuse_v2": "s4v2_mbr", "xmodal_table": "s4v2_mbr", "ReasonLookup": "s4v2_mbr",
         "build_ctx_v2": "s4v2_vlm", "prompt_text_v2": "s4v2_vlm", "fill": "s4v2_vlm"}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
