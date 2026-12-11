# -*- coding: utf-8 -*-
"""Stage 1a of plan_v2 (contract: SCHEMAS_V2.md sections 5.1-5.3, WP-B): IR image caches and the AGC eval copies.

    python src/s1v2_cache.py [--steps gray,detrend,agc] [--splits train,test] [--workers N] [--limit N] [--force]

Writes, under V2_MAIN/cache (the SHARED v2 cache):
    gray     ir_pure_gray/{train,test}/{stem}.png           v1 ir_gray replicated to 3 channels, background 0
    detrend  ir_detrend3/{train,test}/{stem}.png            v2_preproc.ir_detrend3 of the original image
    agc      ir_agc/gray/train/{stem}.png, ir_agc/rgb/train/{stem}.jpg     THE deterministic AGC copy (view "agc")
             ir_detrend3_agc/train/{stem}.png, ir_pure_gray_agc/train/{stem}.png   (train only)
    ir_detrend_info.parquet   one row per image and view    ir_agc/agc_info.parquet   one row per train stem
    scratch/s1v2/cache_done.json    completion marker read by s1v2_thermal.py (rows, parameter hash)

Resumable per chunk of images: the info rows of a finished chunk are kept in scratch/s1v2/parts/, and a chunk whose
part exists is skipped. The parts are dropped (everything is rebuilt) with --force or when the parameters
(cfg.seed, cfg.stage1.detrend, cfg.stage1.agc) or v2_preproc.py changed since they were written, so a stale cache
can never be mistaken for a finished one. Images are written atomically.

`--limit N` (smoke of the code path): the first N train stems and N//2 gray + N//2 pseudo-colour test stems, written
under V.SCRATCH/s1_limit/ instead of the shared cache. Full runs refuse AICUP_SMOKE=1 / a non-main AICUP_PLAN.
CPU only (~4 min with 24 workers).
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (must be the first project import, rule R2)

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import v2_preproc as VP

C = V.C
STEPS = ("gray", "detrend", "agc")
CHUNK = 16
INFO_COLS = ["key", "split", "stem", "view"] + VP.DETREND_INFO_COLS
AGC_COLS = ["stem", "n_modules"] + VP.AGC_INFO_COLS
AGC_EXTRA = ["median_pre", "median_target", "pal_method"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] s1v2_cache: {msg}", flush=True)


# ----------------------------------------------------------------------------- locations (shared with s1v2_thermal)
def limit_root() -> Path:
    return V.SCRATCH / "s1_limit"


def cache_root(limit: int) -> Path:
    """Root that mirrors V2_CACHE: the shared cache, or V.SCRATCH/s1_limit for --limit runs."""
    return limit_root() if limit else V.V2_CACHE


def work_dir(limit: int) -> Path:
    return (limit_root() if limit else V.V2_CACHE / "scratch") / "s1v2"


def cache_path(kind: str, split: str, stem: str, root: Path | None = None) -> Path:
    """V.ir_path(kind, ...) re-rooted under `root` (kinds of the v2 cache only; the v1 gray is never re-rooted)."""
    p = V.ir_path(kind, split, stem)
    if root is None or kind == "gray":
        return p
    return Path(root) / p.relative_to(V.V2_CACHE)


def detrend_info_path(limit: int) -> Path:
    return cache_root(limit) / "ir_detrend_info.parquet"


def agc_info_path(limit: int) -> Path:
    return cache_root(limit) / "ir_agc" / "agc_info.parquet"


def done_path(limit: int) -> Path:
    return work_dir(limit) / "cache_done.json"


def stems_of(split: str, limit: int) -> list:
    """Stems of a split. --limit N: the first N train stems; N//2 gray + N//2 pseudo-colour test stems."""
    st = list(C.stems(split))
    if not limit:
        return st
    if split == "train":
        return st[:limit]
    h = max(limit // 2, 1)
    pseudo = [s for s in st if V.is_pseudo(C.key_of("test", "IR", s))]
    gray = [s for s in st if not V.is_pseudo(C.key_of("test", "IR", s))]
    return sorted(gray[:h] + pseudo[:h])


def params_hash() -> str:
    """Hash of everything the cached images depend on (config sections + the preprocessing code)."""
    c = V.cfg()
    blob = json.dumps({"seed": c["seed"], "detrend": c["stage1"]["detrend"], "agc": c["stage1"]["agc"]},
                      sort_keys=True, default=str)
    h = hashlib.sha256(blob.encode("utf-8"))
    h.update(Path(VP.__file__).read_bytes())
    return h.hexdigest()[:16]


def require_main_tree(script: str, limit: int) -> None:
    """Stage 1 builds SHARED products: full runs only in the main tree (section 1.1); --limit runs are exempt."""
    if limit:
        return
    if V.SMOKE or V.V2.resolve() != V.V2_MAIN.resolve():
        raise SystemExit(f"{script}: Stage 1 builds SHARED products and only runs in the main tree: AICUP_SMOKE must "
                         f"be unset and AICUP_PLAN must be {V.V2_MAIN} (got AICUP_SMOKE={int(V.SMOKE)}, "
                         f"AICUP_PLAN={V.V2}). Run it as: env -u AICUP_SMOKE -u AICUP_PLAN python src/{script}, or "
                         f"with --limit N for a smoke of the code path.")


# ----------------------------------------------------------------------------- worker
def _n_modules() -> dict:
    gt = C.load_gt("IR")
    return {s: len(gt[C.key_of("train", "IR", s)]) for s in C.stems("train")}


def _work(task) -> dict:
    """One chunk: (split, ci, stems, steps, root or None, force) -> {"split", "ci", "detrend": rows, "agc": rows,
    "n_gray": int}. Every image of the chunk is on disk when this returns."""
    split, ci, stems, steps, root, force = task
    root = Path(root) if root else None
    out = {"split": split, "ci": ci, "detrend": None, "agc": None, "n_gray": 0}
    do_d, do_a = "detrend" in steps, "agc" in steps and split == "train"
    if do_d:
        out["detrend"] = []
    if do_a:
        out["agc"] = []
        nmod = _n_modules()
    for stem in stems:
        gray = V.load_ir("gray", split, stem)
        mask = V.load_mask(split, "IR", stem)
        if mask.shape != gray.shape:
            raise ValueError(f"{split}/{stem}: v1 mask {mask.shape} and ir_gray {gray.shape} differ")
        key = C.key_of(split, "IR", stem)
        if "gray" in steps:
            p = cache_path("pure_gray", split, stem, root)
            if force or not p.exists():
                g0 = np.where(mask, gray, 0).astype(np.uint8)
                V.imwrite(p, np.repeat(g0[..., None], 3, axis=2))
                out["n_gray"] += 1
        if not (do_d or do_a):
            continue
        quads = VP.scale_quads(split, stem)
        scale = VP.module_scale(mask, quads)
        if do_d:
            d3, info = VP.ir_detrend3(gray, mask, scale, return_info=True, quads=quads)
            V.imwrite(cache_path("detrend3", split, stem, root), d3)
            out["detrend"].append({"key": key, "split": split, "stem": stem, "view": "orig", **info})
        if do_a:
            g_rt, rgb, ai = VP.eval_copy(stem, gray, mask)
            V.imwrite(cache_path("agc_gray", split, stem, root), g_rt)
            # the decoded JPEG is re-encoded at its own quality (near-idempotent), so the file is "the" JPEG
            V.imwrite(cache_path("agc_rgb", split, stem, root), rgb, quality=int(ai["quality"]))
            d3, info = VP.ir_detrend3(g_rt, mask, scale, return_info=True, quads=quads)
            V.imwrite(cache_path("detrend3_agc", split, stem, root), d3)
            V.imwrite(cache_path("pure_gray_agc", split, stem, root), np.repeat(g_rt[..., None], 3, axis=2))
            row = {"stem": stem, "n_modules": int(nmod[stem])}
            row.update({k: ai[k] for k in VP.AGC_INFO_COLS + AGC_EXTRA})
            row.update({f"d__{k}": v for k, v in {"key": key, "split": split, "stem": stem, "view": "agc",
                                                  **info}.items()})
            out["agc"].append(row)
    return out


# ----------------------------------------------------------------------------- driver
def _part(wd: Path, step: str, split: str, ci: int) -> Path:
    return wd / "parts" / step / f"{split}_{ci:03d}.parquet"


def _chunks(split: str, limit: int) -> list:
    st = stems_of(split, limit)
    return [st[i:i + CHUNK] for i in range(0, len(st), CHUNK)]


STEP_KINDS = {"gray": ("pure_gray",), "detrend": ("detrend3",),
              "agc": ("agc_gray", "agc_rgb", "detrend3_agc", "pure_gray_agc")}


def chunk_files(step: str, split: str, stems: list, root: Path | None) -> list:
    """Image files the step `step` writes for the stems of one chunk (agc: train only)."""
    if step == "agc" and split != "train":
        return []
    return [cache_path(k, split, s, root) for s in stems for k in STEP_KINDS[step]]


def chunk_todo(wd: Path, split: str, ci: int, stems: list, steps: list, root: Path | None, rebuild: bool) -> list:
    """Steps of `steps` that still have work in chunk `ci`: `gray` when forced or an image is missing; `detrend` /
    `agc` when the chunk's info part is missing OR one of its images is (a part without its images - a deleted or
    half-copied cache directory - must be recomputed, not reported as "incomplete" for ever)."""
    todo = []
    for st in steps:
        files = chunk_files(st, split, stems, root)
        if not files:
            continue
        if st == "gray":
            if rebuild or any(not f.exists() for f in files):
                todo.append(st)
        elif not _part(wd, st, split, ci).exists() or any(not f.exists() for f in files):
            todo.append(st)
    return todo


def stage_flag() -> Path:
    return V.MAIN_LOGS / "STAGE_1.DONE"


def invalidate_stage_flag(limit: int, why: str) -> None:
    """A full run that is about to rebuild a shared Stage-1 product removes logs/STAGE_1.DONE FIRST: the flag makes
    run_v2.sh skip the stage and lets smoke / later stages start, so it must never survive next to half-rebuilt
    caches (crash, kill, HARD gate). s1v2_thermal.py writes it again once everything is current."""
    if limit:
        return
    f = stage_flag()
    if f.exists():
        V.guard_write(f).unlink()
        log(f"removed {f} ({why}); s1v2_thermal.py marks the stage again when every product is current")


def _reset_parts(wd: Path, why: str) -> None:
    n = 0
    for p in sorted((wd / "parts").glob("*/*.parquet")):
        V.guard_write(p)
        p.unlink()
        n += 1
    dp = wd / "cache_done.json"
    if dp.exists():
        V.guard_write(dp)
        dp.unlink()
    log(f"{why}: dropped {n} chunk part(s); the selected steps rebuild their images")


def _expected_files(limit: int) -> list:
    root = limit_root() if limit else None
    out = []
    for sp in C.SPLIT_NAMES:
        for s in stems_of(sp, limit):
            out += [cache_path("pure_gray", sp, s, root), cache_path("detrend3", sp, s, root)]
            if sp == "train":
                out += [cache_path(k, sp, s, root) for k in ("agc_gray", "agc_rgb", "detrend3_agc", "pure_gray_agc")]
    return out


def finalize(limit: int, phash: str) -> bool:
    """Merge the chunk parts into the two info tables and write the completion marker. Returns False (and removes a
    stale marker) while a chunk part or an image is still missing."""
    wd = work_dir(limit)
    dp = done_path(limit)
    miss, d_parts, a_parts = [], [], []
    for sp in C.SPLIT_NAMES:
        for ci in range(len(_chunks(sp, limit))):
            p = _part(wd, "detrend", sp, ci)
            (d_parts if p.exists() else miss).append(p)
            if sp == "train":
                p = _part(wd, "agc", sp, ci)
                (a_parts if p.exists() else miss).append(p)
    files_missing = [p for p in _expected_files(limit) if not p.exists()]
    if miss or files_missing:
        if dp.exists():
            V.guard_write(dp).unlink()
        log(f"not complete yet: {len(miss)} chunk part(s) and {len(files_missing)} image(s) missing "
            f"(e.g. {[str(p) for p in (miss + files_missing)[:2]]}); run the remaining steps / splits")
        return False
    det = pd.concat([pd.read_parquet(p) for p in d_parts], ignore_index=True)
    agc = pd.concat([pd.read_parquet(p) for p in a_parts], ignore_index=True)
    dcols = [c for c in agc.columns if c.startswith("d__")]
    det_agc = agc[dcols].rename(columns=lambda c: c[3:])
    det = pd.concat([det[INFO_COLS], det_agc[INFO_COLS]], ignore_index=True)
    det = det.sort_values(["split", "stem", "view"], kind="stable", ascending=[False, True, False]).reset_index(drop=True)
    agc = agc[AGC_COLS + AGC_EXTRA].sort_values("stem", kind="stable").reset_index(drop=True)
    for c in ("n_quads", "d_open", "d_tophat"):
        det[c] = det[c].astype("int64")
    n_tr, n_te = len(stems_of("train", limit)), len(stems_of("test", limit))
    if len(det) != 2 * n_tr + n_te or det.duplicated(["key", "view"]).any():
        raise RuntimeError(f"ir_detrend_info: {len(det)} rows, expected {2 * n_tr + n_te} unique (key, view)")
    if len(agc) != n_tr or agc["stem"].duplicated().any():
        raise RuntimeError(f"agc_info: {len(agc)} rows, expected {n_tr} unique stems")
    V.save_df(det, detrend_info_path(limit))
    V.save_df(agc, agc_info_path(limit))
    V.write_json(dp, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "params_hash": phash, "limit": int(limit),
                      "n_detrend_rows": int(len(det)), "n_agc_rows": int(len(agc)), "n_train": n_tr, "n_test": n_te})
    arr = agc[agc["n_modules"] >= int(V.cfg()["stage1"]["validate"]["array_min_modules"])]
    log(f"wrote {detrend_info_path(limit)} ({len(det)} rows) and {agc_info_path(limit)} ({len(agc)} rows)")
    log(f"AGC eval copies: median iqr_post {agc['iqr_post'].median():.1f} (arrays: "
        f"{arr['iqr_post'].median() if len(arr) else float('nan'):.1f}), mean frac240 {agc['frac240'].mean():.4f}, "
        f"frac250 {agc['frac250'].mean():.4f}, forced palette inversions "
        f"{int(agc['pal_method'].str.startswith('forced').sum())}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--splits", default=",".join(C.SPLIT_NAMES))
    ap.add_argument("--workers", type=int, default=None, help="default: stage1.workers of v2.yaml")
    ap.add_argument("--limit", type=int, default=0, help="smoke of the code path: N images per split, written under "
                                                         "V.SCRATCH/s1_limit")
    ap.add_argument("--force", action="store_true", help="rebuild the outputs of the selected steps")
    a = ap.parse_args()
    steps = [s for s in a.steps.split(",") if s]
    splits = [s for s in a.splits.split(",") if s]
    bad = [s for s in steps if s not in STEPS] + [s for s in splits if s not in C.SPLIT_NAMES]
    if bad or not steps or not splits or a.limit < 0:
        ap.error(f"unknown step / split {bad} (steps: {STEPS}; splits: {C.SPLIT_NAMES}); --limit must be >= 0")
    require_main_tree("s1v2_cache.py", a.limit)
    workers = a.workers or int(V.cfg()["stage1"].get("workers", 16))
    workers = max(1, min(workers, os.cpu_count() or 1))
    wd = work_dir(a.limit)
    root = str(limit_root()) if a.limit else None
    phash = params_hash()
    meta_p = wd / "parts" / "meta.json"
    old = V.read_json(meta_p).get("params_hash") if meta_p.exists() else None
    rebuild = bool(a.force)
    if a.force or (old is not None and old != phash):
        invalidate_stage_flag(a.limit, "--force" if a.force else "parameters / v2_preproc.py changed")
    if old is not None and old != phash:
        _reset_parts(wd, f"parameters / v2_preproc.py changed since the cached chunks were written ({old} -> {phash})")
        rebuild = True                      # images of every selected step are stale too
        if set(steps) != set(STEPS) or set(splits) != set(C.SPLIT_NAMES):
            log("WARN: only a subset of steps / splits was selected; the others still hold images of the OLD "
                "parameters - run without --steps / --splits to rebuild them")
    elif a.force:
        for st in steps:
            for sp in splits:
                for ci in range(len(_chunks(sp, a.limit))):
                    p = _part(wd, st, sp, ci)
                    if p.exists():
                        V.guard_write(p).unlink()
        if done_path(a.limit).exists():
            V.guard_write(done_path(a.limit)).unlink()
    V.write_json(meta_p, {"params_hash": phash, "time": time.strftime("%Y-%m-%d %H:%M:%S")})

    tasks = []
    img_root = limit_root() if a.limit else None
    for sp in splits:
        for ci, ch in enumerate(_chunks(sp, a.limit)):
            todo = chunk_todo(wd, sp, ci, ch, steps, img_root, rebuild)
            if todo:
                tasks.append((sp, ci, ch, tuple(todo), root, rebuild))
    if tasks:
        invalidate_stage_flag(a.limit, f"{len(tasks)} chunk(s) to (re)build")
    n_img = sum(len(t[2]) for t in tasks)
    log(f"steps {steps} splits {splits} limit {a.limit or '-'}: {len(tasks)} chunk(s) / {n_img} image(s) to do, "
        f"{workers} workers, root {cache_root(a.limit)}")
    t0 = time.time()
    if tasks:
        with V.timed(f"S1_cache ({n_img} images, {workers} workers)"):
            with V.pool(min(workers, len(tasks))) as pool:
                done = 0
                for res in pool.imap_unordered(_work, tasks):
                    if res["detrend"] is not None:
                        V.save_df(pd.DataFrame(res["detrend"]), _part(wd, "detrend", res["split"], res["ci"]))
                    if res["agc"] is not None:
                        V.save_df(pd.DataFrame(res["agc"]), _part(wd, "agc", res["split"], res["ci"]))
                    done += 1
                    if done % 20 == 0 or done == len(tasks):
                        log(f"   {done}/{len(tasks)} chunks  {time.time() - t0:.0f}s")
    else:
        log("every selected chunk is already cached -> nothing to compute")
        dp = done_path(a.limit)
        if dp.exists() and V.read_json(dp).get("params_hash") == phash and detrend_info_path(a.limit).exists() \
                and agc_info_path(a.limit).exists():
            log(f"complete for the current parameters ({dp}); tables left untouched")
            return 0
    ok = finalize(a.limit, phash)
    full = set(steps) == set(STEPS) and set(splits) == set(C.SPLIT_NAMES)
    log(f"done in {time.time() - t0:.0f}s ({'complete' if ok else 'INCOMPLETE: other steps / splits still to run'})")
    if not ok:
        invalidate_stage_flag(a.limit, "the IR caches are incomplete")
        if full:                            # every step and split was selected: nothing is left to run, so this is
            print("s1v2_cache: the caches are still incomplete after a run of every step and split (see the "
                  "'not complete yet' line above) - a file vanished while the step ran?", file=sys.stderr)
            return 1                        # an error (rc 1 is retried by the driver), never a silent success
    return 0


if __name__ == "__main__":
    sys.exit(main())
