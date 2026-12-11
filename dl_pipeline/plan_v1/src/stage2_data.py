# -*- coding: utf-8 -*-
"""Stage 2a (PLAN.md strategy 2): per (modality, architecture, fold) Ultralytics datasets for the localisers.

    python src/stage2_data.py --mod EO,IR --arch seg,obb --folds 0,1,2,3,4 [--force] [--workers 16]

Layout (all under common.SCRATCH = <PLAN>/cache/scratch, i.e. private to a smoke tree):
    yolo/{MOD}_extras/fold{k}/images/*.png      augmented extra training images (written once per mod/fold,
                             /manifest.json      shared by the seg and obb datasets) + their label objects
    yolo/{MOD}_{arch}/fold{k}/images/{train,val}/*.png   symlinks (originals, oversampling duplicates, extras)
                             /labels/{train,val}/*.txt    seg: "cls x1 y1 ... xn yn" (GT polygon, normalised)
                                                          obb: "cls x1 y1 x2 y2 x3 y3 x4 y4" (quad_from_points(GT))
                             /data.yaml, DONE.json
Inputs are the stage-1 normalised images (EO: cache/eo_glare_norm RGB, IR: cache/ir_thermal_norm [gray, rise, grad]).
Classes: EO {0: solar_panel, 1: crack}, IR {0: solar_panel, 1: hotspot}.

Train split = fold-train stems, val = fold-val stems.  Extras are generated ONLY from fold-train images:
  paste     (EO crack / IR hotspot) module swap: an anomaly GT module of image A is perspective-warped
            (homography quad->quad, side correspondence chosen so the long sides match) into the quad of a
            solar_panel GT of another fold-train image B with a similar aspect ratio and size, photometrically
            re-levelled (source pixel relative to its own image median, gain = image-IQR ratio, placed on the
            target module's median -> hotspot "rise" / crack contrast is preserved while the module adopts the
            target scene's level), feather-blended INSIDE the target quad only (and only on fg pixels of both),
            and B's GT is relabelled as the anomaly.  Done on the RAW image (EO raw RGB, IR inverted gray =
            cache/ir_gray) and then pushed through the same stage-1 transform (preproc.eo_glare_norm /
            preproc.ir_thermal3 with the cleaned mask).  Targets are sampled preferring normal images of the
            pure-normal groups G05..G12 (new contexts); sources are sampled with weight n_cause^-1/2 so rare
            causes (crack_2 external impact, hotspot_2 bypass diode) are pasted more often.  1-3 swaps / image.
            IR paste extras additionally get a colormap round trip with prob. stage2.aug.paste_colormap_p.
  glare     (EO) preproc.synth_glare on the raw RGB of normal (crack-free) images, weighted towards G05..G12 and
            glare-heavy images (stage1_image_stats eo_glare_frac) -> eo_glare_norm.  Labels unchanged.
  colormap  (IR) preproc.colormap_roundtrip(gray, mask, rng) (random palette + AGC clip + JPEG + inversion)
            -> ir_thermal3, weighted x3 towards hotspot images.  Labels unchanged.
  dup       anomaly-containing originals repeated stage2.aug.anomaly_oversample times in total (distinct
            symlink names "{stem}__dup{r}.png").
Everything is deterministic: planning uses rng([seed, fold, mod, kind]), each task rng([seed, fold, mod, kind, j]).

SMOKE (AICUP_SMOKE=1): train/val/test stem lists are restricted to cfg smoke_fold_stems stems (deterministic,
keeping ~1/4 crack and ~1/4 hotspot images so every augmentation path is exercised); see `fold_lists`.

Config keys (configs/v1.yaml `stage2.aug`, defaults in brackets, * = not in v1.yaml):
  crack_paste_imgs [160], hotspot_paste_imgs [120], glare_imgs [120], colormap_imgs [200], anomaly_oversample [2],
  paste_colormap_p* [0.25], max_swaps* [3], vis_per_kind* [2]
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import preproc as P  # noqa: E402

MOD_ID = {"EO": 1, "IR": 2}
KIND_ID = {"paste": 1, "glare": 2, "colormap": 3}
NORMAL_GROUPS = {f"G{i:02d}" for i in range(5, 13)}      # pure-normal groups (G07 has 8 external-impact cracks)
ARCHS = ("seg", "obb")
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 3]
VIS_DIR = C.DIAG / "stage2_aug_vis"


# ============================================================================ config / stem lists
def aug_cfg() -> dict:
    a = dict(C.cfg().get("stage2", {}).get("aug", {}) or {})
    for k, v in {"crack_paste_imgs": 160, "hotspot_paste_imgs": 120, "glare_imgs": 120, "colormap_imgs": 200,
                 "anomaly_oversample": 2, "paste_colormap_p": 0.25, "max_swaps": 3, "vis_per_kind": 2}.items():
        a.setdefault(k, v)
    return a


def seed() -> int:
    return int(C.cfg().get("seed", 2026))


def smoke_n():
    return int(C.cfg().get("smoke_fold_stems", 40)) if C.SMOKE else None


def _anomaly_counts() -> dict:
    """stem -> (n_crack in EO, n_hotspot in IR) for train stems."""
    gt = C.load_gt()
    out = {}
    for s in C.stems("train"):
        out[s] = (sum(o["label"] == "crack" for o in gt[C.key_of("train", "EO", s)]),
                  sum(o["label"] == "hotspot" for o in gt[C.key_of("train", "IR", s)]))
    return out


def _smoke_pick(stem_list, n, salt: int, anomaly_aware: bool = True) -> list:
    """Deterministic subset of n stems: ~n/4 crack images + ~n/4 hotspot images + random rest."""
    stem_list = sorted(stem_list)
    if n is None or len(stem_list) <= n:
        return stem_list
    rng = np.random.default_rng([seed(), 777, salt])
    pick: list = []
    if anomaly_aware:
        cnt = _anomaly_counts()
        for j in (0, 1):
            pool = [s for s in stem_list if cnt[s][j] > 0 and s not in pick]
            take = min(len(pool), n // 4)
            pick += [pool[i] for i in rng.permutation(len(pool))[:take]]
    rest = [s for s in stem_list if s not in pick]
    pick += [rest[i] for i in rng.permutation(len(rest))[:max(0, n - len(pick))]]
    return sorted(pick)


def fold_lists(fold: int):
    """(train_stems, val_stems) of a fold (smoke-restricted in SMOKE mode)."""
    tr, va = C.fold_stems(fold, "train"), C.fold_stems(fold, "val")
    n = smoke_n()
    if n is not None:
        tr, va = _smoke_pick(tr, n, 10 + fold), _smoke_pick(va, n, 20 + fold)
    return tr, va


def test_stems() -> list:
    st = list(C.stems("test"))
    n = smoke_n()
    return _smoke_pick(st, n, 99, anomaly_aware=False) if n is not None else st


_SMOKE_LISTS: dict = {}


def smoke_lists(fold: int) -> dict:
    """Pipeline-wide SMOKE stem lists (run_v1.sh integration; stages 3-5 import this so every stage of one smoke
    tree works on the same images).  Stage 2 is the most upstream producer, so its choice is authoritative:
      val   = Stage-2 smoke val list of the fold (the only train images with OOF detector candidates),
      train = union of the OTHER folds' Stage-2 smoke val lists (fold-train images that can carry OOF candidates /
              crop-classifier probabilities when those folds are run; disjoint from val by construction),
      test  = Stage-2 smoke test list (identical for every fold).
    Full runs never call this (all stems, common.fold_stems)."""
    if fold not in _SMOKE_LISTS:
        vals = {j: fold_lists(j)[1] for j in range(C.N_FOLDS)}
        tr = sorted(set().union(*(set(v) for j, v in vals.items() if j != fold)))
        _SMOKE_LISTS[fold] = {"train": tr, "val": list(vals[fold]), "test": test_stems()}
    return {k: list(v) for k, v in _SMOKE_LISTS[fold].items()}


# ============================================================================ paths
def extras_dir(mod: str, fold: int) -> Path:
    return C.SCRATCH / "yolo" / f"{mod}_extras" / f"fold{fold}"


def dataset_dir(mod: str, arch: str, fold: int) -> Path:
    return C.SCRATCH / "yolo" / f"{mod}_{arch}" / f"fold{fold}"


def data_yaml(mod: str, arch: str, fold: int) -> Path:
    return dataset_dir(mod, arch, fold) / "data.yaml"


def spawn_pool(workers: int) -> ProcessPoolExecutor:
    """Process pool with the 'spawn' start method: forking a parent that already ran OpenCV's thread pool (or
    initialised CUDA) deadlocks the children (observed: IR extras hung after the EO extras/vis in one process)."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


@contextmanager
def file_lock(path: Path):
    """Inter-process exclusive lock (seg/obb data builds of the same mod/fold may run concurrently)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def imwrite_atomic(path: Path, img: np.ndarray):
    """PNG write via tmp + rename; RGB arrays are converted to BGR (cv2) like stage 1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    arr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    if not cv2.imwrite(str(tmp), arr, PNG_PARAMS):
        raise IOError(tmp)
    os.replace(tmp, path)


# ============================================================================ raw IO
def load_raw(mod: str, stem: str) -> np.ndarray:
    """Raw training input of the stage-1 transform: EO raw RGB uint8; IR gray uint8 (cache/ir_gray)."""
    if mod == "EO":
        return C.read_rgb(C.raw_path("train", "EO", stem))
    from stage1_folds_preproc import ir_gray_path
    g = cv2.imread(str(ir_gray_path("train", stem)), cv2.IMREAD_GRAYSCALE)
    if g is None:                                      # cache miss: same path as stage 1
        g, _ = P.ir_to_gray(C.read_rgb(C.raw_path("train", "IR", stem)), C.load_mask("train", "IR", stem))
    return g


def stage1_transform(mod: str, raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return P.eo_glare_norm(raw, mask) if mod == "EO" else P.ir_thermal3(raw, mask)


# ============================================================================ geometry helpers
def quad_stats(q: np.ndarray):
    """(area, aspect=long/short mean side, side lengths) of an ordered quad."""
    s = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    a, b = (s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0
    return C.poly_area(q), max(a, b) / max(min(a, b), 1e-6), s


def _obj_quads(objs) -> list:
    out = []
    for o in objs:
        pts = np.asarray(o["points"], dtype=np.float64)
        if len(pts) == 2:            # grader converts 2 points to an axis-aligned rectangle
            (x0, y0), (x1, y1) = pts
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        out.append(C.quad_from_points(pts))
    return out


# ============================================================================ module swap (copy-paste)
def _robust_stats(v: np.ndarray):
    """median and IQR (floored) along axis 0 of an (N, C) array."""
    q25, med, q75 = np.percentile(v, [25, 50, 75], axis=0)
    return med, np.maximum(q75 - q25, 2.0)


def module_swap(dst: np.ndarray, dmask: np.ndarray, dquad: np.ndarray, src: np.ndarray, smask: np.ndarray,
                squad: np.ndarray, rng: np.random.Generator, src_img_stats, dst_img_stats) -> bool:
    """Warp the src module (quad squad) into dst's quad dquad in place. Returns False if too little was pasted.

    dst/src: EO RGB uint8 (H,W,3) or IR gray uint8 (H,W).  *_img_stats = (median, IQR) of in-mask pixels per
    channel (IR: 1 channel) of the whole image.  Photometric model:
        out = med_dst_module + gain * (src - med_src_image),  gain = clip(IQR_dst_img / IQR_src_img, 0.67, 1.5)
    (gain from luma/gray only, so EO colours are not distorted) i.e. a pixel at its own image's typical level lands
    on the target module's level and the anomaly's relative contrast/rise survives.
    """
    H, W = dst.shape[:2]
    s = C.order_quad(squad).astype(np.float64)
    d = C.order_quad(dquad).astype(np.float64)
    ls = np.linalg.norm(np.roll(s, -1, axis=0) - s, axis=1)
    ld = np.linalg.norm(np.roll(d, -1, axis=0) - d, axis=1)
    cost = np.array([np.abs(np.log(np.maximum(ls, 1e-3) / np.maximum(np.roll(ld, -k), 1e-3))).sum()
                     for k in range(4)])
    ok_k = np.nonzero(cost <= cost.min() + 0.15)[0]      # rectangles: k and k+2 (180 deg) both fit
    k = int(ok_k[rng.integers(len(ok_k))])
    dd = np.roll(d, -k, axis=0)
    x0, y0 = max(int(np.floor(d[:, 0].min())) - 2, 0), max(int(np.floor(d[:, 1].min())) - 2, 0)
    x1, y1 = min(int(np.ceil(d[:, 0].max())) + 3, W), min(int(np.ceil(d[:, 1].max())) + 3, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return False
    M = cv2.getPerspectiveTransform(s.astype(np.float32), (dd - [x0, y0]).astype(np.float32))
    cw, ch = x1 - x0, y1 - y0
    warped = cv2.warpPerspective(src, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    wvalid = cv2.warpPerspective(smask.astype(np.uint8) * 255, M, (cw, ch), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT) > 127
    region = np.zeros((ch, cw), np.uint8)
    cv2.fillPoly(region, [np.round((d - [x0, y0]) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    dm = dmask[y0:y1, x0:x1]
    paste = (region > 0) & wvalid & dm
    if paste.sum() < 0.5 * max(int(((region > 0) & dm).sum()), 1) or paste.sum() < 6:
        return False
    # feathered alpha inside the target quad only
    area = C.poly_area(d)
    feather = float(np.clip(0.04 * math.sqrt(max(area, 1.0)), 1.0, 6.0))
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 3)
    alpha = np.clip((dist - 0.5) / feather, 0.0, 1.0) * paste
    # photometric re-levelling
    crop = dst[y0:y1, x0:x1].astype(np.float32)
    wf = warped.astype(np.float32)
    s_med, s_iqr = src_img_stats
    d_med, d_iqr = dst_img_stats
    if dst.ndim == 3:
        luma_w = np.array([0.299, 0.587, 0.114], np.float32)
        gain = float(np.clip((d_iqr @ luma_w) / max(float(s_iqr @ luma_w), 1e-3), 0.67, 1.5))
        mod_med = np.median(crop[paste], axis=0)
        matched = mod_med[None, None, :] + gain * (wf - s_med[None, None, :])
        a = alpha[..., None]
    else:
        gain = float(np.clip(float(d_iqr[0]) / max(float(s_iqr[0]), 1e-3), 0.67, 1.5))
        mod_med = float(np.median(crop[paste]))
        matched = mod_med + gain * (wf - float(s_med[0]))
        a = alpha
    out = a * matched + (1.0 - a) * crop
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    # keep the fg/bg canvas exactly as before: bg untouched, fg stays > BLACK_THR
    if out.ndim == 3:
        dark = dm & (out.max(axis=2) <= C.BLACK_THR)
        out[dark] = dst[y0:y1, x0:x1][dark]
        out[~dm] = dst[y0:y1, x0:x1][~dm]
    else:
        out[dm] = np.maximum(out[dm], C.BLACK_THR + 1)
        out[~dm] = dst[y0:y1, x0:x1][~dm]
    dst[y0:y1, x0:x1] = out
    return True


def _img_stats(img: np.ndarray, mask: np.ndarray):
    v = img[mask].astype(np.float32)
    if v.ndim == 1:
        v = v[:, None]
    if len(v) == 0:
        c = 1 if img.ndim == 2 else img.shape[2]
        return np.zeros(c, np.float32), np.full(c, 2.0, np.float32)
    return _robust_stats(v)


# ============================================================================ planning
def _weighted_cycle(weights: np.ndarray, n: int, rng: np.random.Generator) -> list:
    """n indices: weighted sampling without replacement, restarting a new round when exhausted."""
    out = []
    w = np.asarray(weights, dtype=np.float64)
    if len(w) == 0 or w.sum() <= 0:
        return out
    while len(out) < n:
        m = min(n - len(out), int((w > 0).sum()))
        out += list(rng.choice(len(w), size=m, replace=False, p=w / w.sum()))
    return out


def plan_extras(mod: str, fold: int, train_stems: list) -> list:
    """Deterministic list of extra-image tasks for one (mod, fold)."""
    import reasonbank as RB
    a = aug_cfg()
    gt = C.load_gt(mod)
    G = C.groups()
    anom = C.ANOM[mod]
    tasks = []
    objs = {s: gt[C.key_of("train", mod, s)] for s in train_stems}
    has_anom = {s: any(o["label"] == anom for o in objs[s]) for s in train_stems}

    # ---- a) module swap ---------------------------------------------------------------------------
    n_paste = int(a["crack_paste_imgs"] if mod == "EO" else a["hotspot_paste_imgs"])
    rng = np.random.default_rng([seed(), fold, MOD_ID[mod], KIND_ID["paste"]])
    sources = []
    for s in train_stems:
        qs = _obj_quads(objs[s])
        for i, o in enumerate(objs[s]):
            if o["label"] == anom:
                ar, asp, _ = quad_stats(qs[i])
                if ar >= 16:
                    sources.append({"stem": s, "idx": i, "area": ar, "aspect": asp,
                                    "cause": RB.cause_of_reason(o.get("reason") or "", anom) or "unknown"})
    targets = []
    for s in train_stems:
        qs = _obj_quads(objs[s])
        panels = []
        for i, o in enumerate(objs[s]):
            if o["label"] == "solar_panel":
                ar, asp, _ = quad_stats(qs[i])
                if ar >= 16:
                    panels.append((i, ar, asp))
        if panels:
            w = 0.5 if has_anom[s] else (3.0 if G.get(s) in NORMAL_GROUPS else 1.5)
            targets.append((s, panels, w))
    if sources and targets and n_paste > 0:
        cc = {}
        for src in sources:
            cc[src["cause"]] = cc.get(src["cause"], 0) + 1
        sw = np.array([cc[src["cause"]] ** -0.5 for src in sources])
        sw /= sw.sum()
        s_area = np.array([src["area"] for src in sources])
        s_asp = np.array([src["aspect"] for src in sources])
        seq = _weighted_cycle(np.array([t[2] for t in targets]), 4 * n_paste, rng)
        n_swap_p = np.array([0.5, 0.3, 0.2])[:int(a["max_swaps"])]
        j = 0
        for ti in seq:
            if len(tasks) >= n_paste:
                break
            tstem, panels, _ = targets[ti]
            n_swap = min(int(rng.choice(len(n_swap_p), p=n_swap_p / n_swap_p.sum())) + 1, len(panels))
            used, swaps = set(), []
            p_area = np.array([p[1] for p in panels])
            p_asp = np.array([p[2] for p in panels])
            for _ in range(n_swap):
                for attempt in range(12):
                    relax = attempt >= 6
                    si = int(rng.choice(len(sources), p=sw))
                    if sources[si]["stem"] == tstem:
                        continue
                    ok = (np.abs(np.log(p_asp / s_asp[si])) <= math.log(1.35 if relax else 1.2)) & \
                         (np.abs(np.log(p_area / s_area[si])) <= math.log(4.0 if relax else 2.0))
                    ok &= np.array([p[0] not in used for p in panels])
                    cand = np.nonzero(ok)[0]
                    if len(cand):
                        pi = int(cand[rng.integers(len(cand))])
                        used.add(panels[pi][0])
                        swaps.append({"src": sources[si]["stem"], "src_idx": sources[si]["idx"],
                                      "dst_idx": panels[pi][0], "cause": sources[si]["cause"]})
                        break
            if swaps:
                tasks.append({"kind": "paste", "mod": mod, "fold": fold, "j": j, "dst": tstem, "swaps": swaps,
                              "name": f"{tstem}__paste{j:03d}"})
                j += 1

    # ---- b) EO synthetic glare --------------------------------------------------------------------
    if mod == "EO" and int(a["glare_imgs"]) > 0:
        import pandas as pd
        rng = np.random.default_rng([seed(), fold, MOD_ID[mod], KIND_ID["glare"]])
        pool = [s for s in train_stems if not has_anom[s]]
        try:
            st = pd.read_parquet(C.CACHE / "stage1_image_stats.parquet")
            gf = dict(zip(st.loc[st.split == "train", "stem"], st.loc[st.split == "train", "eo_glare_frac"]))
        except Exception:
            gf = {}
        g = np.array([gf.get(s, 0.0) for s in pool], dtype=np.float64)
        rank = (np.argsort(np.argsort(g)) + 0.5) / max(len(g), 1)
        w = np.array([3.0 if G.get(s) in NORMAL_GROUPS else 1.0 for s in pool]) * (0.25 + rank)
        for j, i in enumerate(_weighted_cycle(w, int(a["glare_imgs"]), rng)):
            tasks.append({"kind": "glare", "mod": mod, "fold": fold, "j": j, "dst": pool[i],
                          "name": f"{pool[i]}__glare{j:03d}"})

    # ---- c) IR colormap round trip ----------------------------------------------------------------
    if mod == "IR" and int(a["colormap_imgs"]) > 0:
        rng = np.random.default_rng([seed(), fold, MOD_ID[mod], KIND_ID["colormap"]])
        pool = list(train_stems)
        w = np.array([3.0 if has_anom[s] else 1.0 for s in pool])
        for j, i in enumerate(_weighted_cycle(w, int(a["colormap_imgs"]), rng)):
            tasks.append({"kind": "colormap", "mod": mod, "fold": fold, "j": j, "dst": pool[i],
                          "name": f"{pool[i]}__cmap{j:03d}"})
    return tasks


# ============================================================================ execution
def exec_task(task: dict) -> dict:
    """Generate one extra image (idempotent) -> manifest record {name, kind, base, objects, info}."""
    cv2.setNumThreads(1)
    mod, kind = task["mod"], task["kind"]
    out_path = extras_dir(mod, task["fold"]) / "images" / f"{task['name']}.png"
    rec = {"name": task["name"], "kind": kind, "base": task["dst"], "path": str(out_path)}
    rng = np.random.default_rng([seed(), task["fold"], MOD_ID[mod], KIND_ID[kind], task["j"]])
    objs = [dict(o) for o in C.load_gt(mod)[C.key_of("train", mod, task["dst"])]]
    dmask = C.load_mask("train", mod, task["dst"])
    info = {}
    if kind == "paste":
        dst = load_raw(mod, task["dst"])
        d_stats = _img_stats(dst, dmask)
        dq = _obj_quads(objs)
        done = []
        for sw in task["swaps"]:
            src = load_raw(mod, sw["src"])
            smask = C.load_mask("train", mod, sw["src"])
            sobj = C.load_gt(mod)[C.key_of("train", mod, sw["src"])][sw["src_idx"]]
            sq = _obj_quads([sobj])[0]
            if module_swap(dst, dmask, dq[sw["dst_idx"]], src, smask, sq, rng, _img_stats(src, smask), d_stats):
                objs[sw["dst_idx"]]["label"] = C.ANOM[mod]
                objs[sw["dst_idx"]]["reason"] = sobj.get("reason")
                done.append(sw)
        info["swaps"] = done
        if mod == "IR" and rng.random() < float(aug_cfg()["paste_colormap_p"]):
            dst = P.colormap_roundtrip(dst, dmask, rng)
            info["colormap"] = True
        img = stage1_transform(mod, dst, dmask)
        rec["n_swaps"] = len(done)
    elif kind == "glare":
        img = P.eo_glare_norm(P.synth_glare(load_raw("EO", task["dst"]), dmask, rng), dmask)
    elif kind == "colormap":
        img = P.ir_thermal3(P.colormap_roundtrip(load_raw("IR", task["dst"]), dmask, rng), dmask)
    else:
        raise ValueError(kind)
    imwrite_atomic(out_path, img)
    rec["objects"] = [{"label": o["label"], "points": o["points"]} for o in objs]
    rec["info"] = info
    return rec


def ensure_extras(mod: str, fold: int, workers: int = 12, force: bool = False) -> list:
    """Build (once) the extra images of (mod, fold); returns the manifest records."""
    ed = extras_dir(mod, fold)
    man = ed / "manifest.json"
    with file_lock(ed.parent / f".fold{fold}.lock"):
        if man.exists() and not force:
            return C.read_json(man)["records"]
        if ed.exists():
            shutil.rmtree(ed)
        (ed / "images").mkdir(parents=True, exist_ok=True)
        train_stems, _ = fold_lists(fold)
        tasks = plan_extras(mod, fold, train_stems)
        with C.timed(f"stage2/data/extras {mod} f{fold} ({len(tasks)} imgs)"):
            if workers > 1 and len(tasks) > 4:
                with spawn_pool(workers) as ex:
                    recs = list(ex.map(exec_task, tasks, chunksize=2))
            else:
                recs = [exec_task(t) for t in tasks]
        recs = [r for r in recs if r["kind"] != "paste" or r.get("n_swaps", 0) > 0]
        counts = {}
        for r in recs:
            counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        C.write_json(man, {"mod": mod, "fold": fold, "smoke": C.SMOKE, "counts": counts,
                           "n_swaps": int(sum(r.get("n_swaps", 0) for r in recs)),
                           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "records": recs})
        try:
            save_vis(mod, fold, recs)
        except Exception as e:                     # visualisation must never break the data build
            print(f"[stage2_data] vis failed: {e!r}")
        return recs


# ============================================================================ labels / dataset
def _norm_pts(pts, wh) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    p = p / np.array(wh, dtype=np.float64)
    return np.clip(p, 0.0, 1.0)


def label_lines(objs, mod: str, arch: str) -> list:
    names = C.CLASS_NAMES[mod]
    wh = C.IMG_WH[mod]
    lines = []
    for o in objs:
        if o["label"] not in names:
            continue
        cls = names.index(o["label"])
        if arch == "seg":
            p = _norm_pts(o["points"], wh)
            if len(p) < 3 or C.poly_area(p * np.array(wh)) < 1.0:
                continue
        else:
            q = _obj_quads([o])[0]
            if C.poly_area(q) < 1.0:
                continue
            p = _norm_pts(q, wh)
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in p.reshape(-1)))
    return lines


def _link(dst: Path, src: Path):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.abspath(src), dst)


def build_dataset(mod: str, arch: str, fold: int, workers: int = 12, force: bool = False,
                  force_extras: bool | None = None) -> Path:
    """Create (idempotently) the Ultralytics dataset of (mod, arch, fold); returns data.yaml.
    force rebuilds the symlink/label tree; force_extras (default = force) also regenerates the shared extras."""
    dd = dataset_dir(mod, arch, fold)
    flag = dd / "DONE.json"
    if flag.exists() and not force:
        return data_yaml(mod, arch, fold)
    recs = ensure_extras(mod, fold, workers=workers, force=force if force_extras is None else force_extras)
    train_stems, val_stems = fold_lists(fold)
    gt = C.load_gt(mod)
    anom = C.ANOM[mod]
    rep = int(aug_cfg()["anomaly_oversample"])
    with C.timed(f"stage2/data/build {mod}_{arch} f{fold}"):
        for sub in ("images", "labels"):
            if (dd / sub).exists():
                shutil.rmtree(dd / sub)
        items = {"train": [], "val": []}
        for s in train_stems:
            objs = gt[C.key_of("train", mod, s)]
            items["train"].append((s, C.norm_path("train", mod, s), objs))
            if any(o["label"] == anom for o in objs):
                for r in range(1, max(rep, 1)):
                    items["train"].append((f"{s}__dup{r}", C.norm_path("train", mod, s), objs))
        for r in recs:
            items["train"].append((r["name"], Path(r["path"]), r["objects"]))
        for s in val_stems:
            items["val"].append((s, C.norm_path("train", mod, s), gt[C.key_of("train", mod, s)]))
        stats = {}
        for split, lst in items.items():
            idir, ldir = dd / "images" / split, dd / "labels" / split
            idir.mkdir(parents=True, exist_ok=True)
            ldir.mkdir(parents=True, exist_ok=True)
            n_obj = {n: 0 for n in C.CLASS_NAMES[mod]}
            for name, src, objs in lst:
                if not Path(src).exists():
                    raise FileNotFoundError(src)
                _link(idir / f"{name}.png", Path(src))
                lines = label_lines(objs, mod, arch)
                (ldir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                for ln in lines:
                    n_obj[C.CLASS_NAMES[mod][int(ln.split(" ", 1)[0])]] += 1
            stats[split] = {"images": len(lst), "objects": n_obj}
        names = {i: n for i, n in enumerate(C.CLASS_NAMES[mod])}
        y = (f"# plan_v1 stage2 {mod} {arch} fold {fold} (generated by stage2_data.py)\n"
             f"path: {dd}\ntrain: images/train\nval: images/val\n"
             f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items()))
        data_yaml(mod, arch, fold).write_text(y, encoding="utf-8")
        kinds = {}
        for r in recs:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        C.write_json(flag, {"mod": mod, "arch": arch, "fold": fold, "smoke": C.SMOKE, "stats": stats,
                            "extras": kinds, "oversample": rep, "n_train_stems": len(train_stems),
                            "n_val_stems": len(val_stems), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"[stage2_data] {mod}_{arch} f{fold}: {json.dumps(stats)} extras={kinds}")
    return data_yaml(mod, arch, fold)


# ============================================================================ visualisation
def _draw(img_rgb: np.ndarray, objs, hl=()) -> np.ndarray:
    out = img_rgb.copy()
    t = max(1, round(out.shape[1] / 640))
    for i, o in enumerate(objs):
        p = np.round(np.asarray(_obj_quads([o])[0])).astype(np.int32)
        col = (255, 40, 40) if i in hl else ((255, 160, 0) if o["label"] != "solar_panel" else (60, 220, 60))
        cv2.polylines(out, [p], True, col, t + (1 if i in hl else 0))
    return out


def save_vis(mod: str, fold: int, recs: list):
    """A few before/after sheets per kind: [original norm | augmented norm] + zoom on the first swapped module."""
    n_per = int(aug_cfg()["vis_per_kind"])
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    seen = {}
    for r in recs:
        k = r["kind"]
        if seen.get(k, 0) >= n_per:
            continue
        seen[k] = seen.get(k, 0) + 1
        base = C.load_norm("train", mod, r["base"])
        aug = C.read_rgb(r["path"])
        objs0 = C.load_gt(mod)[C.key_of("train", mod, r["base"])]
        hl = [sw["dst_idx"] for sw in r.get("info", {}).get("swaps", [])]
        left, right = _draw(base, objs0), _draw(aug, r["objects"], hl)
        sheet = np.concatenate([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right], axis=1)
        if hl:
            q = _obj_quads([r["objects"][hl[0]]])[0]
            x0, y0 = np.floor(q.min(0)).astype(int) - 12
            x1, y1 = np.ceil(q.max(0)).astype(int) + 12
            x0, y0 = max(x0, 0), max(y0, 0)
            zs = [cv2.resize(im[y0:y1, x0:x1], None, fx=1, fy=1) for im in (base, aug)]
            sw = r["info"]["swaps"][0]
            src_img = C.load_norm("train", mod, sw["src"])
            sq = _obj_quads([C.load_gt(mod)[C.key_of("train", mod, sw["src"])][sw["src_idx"]]])[0]
            a0, b0 = np.floor(sq.min(0)).astype(int) - 12
            a1, b1 = np.ceil(sq.max(0)).astype(int) + 12
            zs.append(src_img[max(b0, 0):b1, max(a0, 0):a1])
            hgt = sheet.shape[0] // 2
            zs = [cv2.resize(z, (max(1, int(z.shape[1] * hgt / max(z.shape[0], 1))), hgt)) for z in zs if z.size]
            row = np.concatenate(sum([[z, np.full((hgt, 8, 3), 255, np.uint8)] for z in zs], []), axis=1)
            if row.shape[1] < sheet.shape[1]:
                row = np.concatenate([row, np.zeros((hgt, sheet.shape[1] - row.shape[1], 3), np.uint8)], axis=1)
            else:
                row = cv2.resize(row, (sheet.shape[1], int(hgt * sheet.shape[1] / row.shape[1])))
            sheet = np.concatenate([sheet, np.full((8, sheet.shape[1], 3), 255, np.uint8), row], axis=0)
        scale = min(1.0, 2400 / sheet.shape[1])
        if scale < 1:
            sheet = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        C.write_rgb(VIS_DIR / f"{mod}_f{fold}_{k}_{seen[k]}.jpg", sheet, quality=88)


# ============================================================================ CLI
def _parse_list(s: str, allowed=None) -> list:
    out = [x.strip() for x in s.split(",") if x.strip()]
    if allowed is not None:
        bad = [x for x in out if x not in allowed]
        if bad:
            raise SystemExit(f"invalid values {bad}; allowed {allowed}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mod", default="EO,IR")
    ap.add_argument("--arch", default="seg,obb")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for f in [int(x) for x in _parse_list(args.folds)]:
        for mod in _parse_list(args.mod, C.MODS):
            for i, arch in enumerate(_parse_list(args.arch, ARCHS)):     # extras are shared: force them once
                build_dataset(mod, arch, f, workers=args.workers, force=args.force,
                              force_extras=args.force and i == 0)


if __name__ == "__main__":
    main()
