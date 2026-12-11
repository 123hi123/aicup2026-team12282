# plan_v2 implementation contract (SCHEMAS_V2)

Plays the role `plan_v1/src/SCHEMAS.md` plays in v1, plus architecture, work packages, the `run_v2.sh` step registry
and the deviations from `plan_v2/PLAN.md`. Everything not restated here follows `plan_v1/src/SCHEMAS.md`.
Config keys are written `stage2.corner.trim_k` and live in `plan_v2/configs/v2.yaml`.

Conventions: tables are parquet written with `v2common.save_df`; polygons are JSON strings of 4 `[x, y]` points in
ORIGINAL image pixels ordered with `common.order_quad`; `key = common.key_of(split, mod, stem)`; probability dicts are
JSON strings (`stage4_common.pjson`). "v1 `X`" means the object `X` imported from `plan_v1/src`.

---------------------------------------------------------------------------------------------------------------------
## 0. Hard rules (every package)

R1. `plan_v1/` (local and remote) is read-only. No v2 code path may create, modify, rename or delete anything in it.
R2. Every v2 entry point starts with `import v2common as V` BEFORE importing any v1 module. Never `import common`
    first, never launch a v1 script as a subprocess, never call a v1 `main()`, `step_folds`, `step_images`,
    `stage1b_*`, `stage0_*`, never run `plan_v1/tests/bench_yolo.py`, never call v1 `stage4_vlm.build_ctx` /
    `stage4_common.load_upstream` (they read `C.OOF` / `C.TEST_PREDS`, which are the v2 tables in a v2 process).
R3. No v2 module may have the same file name as a v1 module. v2 modules are named `v2*.py`, `thermal_v3.py`,
    `s0v2_*.py` ... `s5v2_*.py`.
R4. GPU work happens only inside steps the driver marks `gpu` (the driver holds `flock /tmp/aicup_gpu.lock` and
    exports `AICUP_GPU_LOCK_HELD=1`). A GPU script started by hand must be wrapped:
    `flock /tmp/aicup_gpu.lock env AICUP_GPU_LOCK_HELD=1 python ...`. GPU scripts call `V.require_gpu_lock()` first.
R5. Multiprocessing: use `V.pool(workers)` (spawn context, initializer `V.bootstrap`) so workers get the strict
    folds and the write guard. Never `fork` after OpenCV/CUDA use.
R6. Readers of image caches fail loudly (`V.load_ir` raises `FileNotFoundError`); v1 `load_norm` / `norm_path` are
    forbidden in v2 code (they fall back silently to raw images). v1 `load_mask` is allowed only through
    `V.load_mask`, which asserts the mask file exists.
R7. No training or heavy compute on the local machine. Nothing is uploaded anywhere. Nobody calls tg-notify.
R8. Folds: the only fold source is `V.fold_of()` / `V.fold_lists()` (strict folds). Pseudo-labelled test images are
    appended to training lists only, never to a validation list, never to an OOF table. The single exception is the
    inherited EO re-fusion (section 6.3), which must use the v1 fold of each EO raw-poly part (`V.v1_fold_of()`).
R9. No bytecode: importing a v1 module must not write `plan_v1/src/__pycache__/*.pyc`. `v2common` sets
    `sys.dont_write_bytecode = True` and `os.environ["PYTHONDONTWRITEBYTECODE"] = "1"` BEFORE touching `sys.path`
    (the env var is inherited by spawn workers); `run_v2.sh`, `tests/_env.py` and every hand-typed command of
    section 11 export `PYTHONDONTWRITEBYTECODE=1` as well. Ad-hoc probes against plan_v1 follow the same rule.
R10. CPU steps never touch the GPU: `run_v2.sh` runs every `cpu` step with `CUDA_VISIBLE_DEVICES=""`, and v2 code
    always calls v1 `stage5_decide.cluster_of_sentence(sentence, label, allow_live=False)` (never the live
    BERTScore path of `reasonbank.cause_of_reason`, whose scorer defaults to cuda).

---------------------------------------------------------------------------------------------------------------------
## 1. Architecture

### 1.1 Roots

| name | value | meaning |
|---|---|---|
| `V.ROOT` | `$AICUP_ROOT` or `~/aicup` | data root (`shared_data`, `models`, `.venv`) |
| `V.V2_CODE` | `Path(v2common.__file__).parents[1]` | code + `configs/v2.yaml` (remote = `ROOT/plan_v2`) |
| `V.V1` | `common.PLAN_MAIN` = `ROOT/plan_v1` | READ root of every v1 asset |
| `V.V1_SRC` | `$AICUP_V1_SRC` or `V2_CODE.parent/plan_v1/src` | put on `sys.path` after `V2_CODE/src` |
| `V.V2_MAIN` | `ROOT/plan_v2` | owner of the shared v2 caches / splits / inherited links |
| `V.V2` | `$AICUP_PLAN`, else `V2_MAIN` (with `AICUP_SMOKE=1`: else `ROOT/plan_v2_smoke`) (= `common.PLAN`) | WRITE root of the run |

Resolution of the "PLAN is both read root and write root" problem: v1 `common.PLAN` is used ONLY as the v2 write
root; v1 assets are never reached through `common.OOF/TEST_PREDS/CKPT/SUBS/CONFIGS` but through the explicit `V.V1_*`
constants or `V.INH`; v2 shared caches are never reached through `common.CACHE/SPLITS` (pinned to v1) but through
`V.V2_CACHE/V2_SPLITS`.

Derived paths (all `pathlib.Path`):

```
V.V2_CACHE  = V2_MAIN/"cache"      V.V2_SPLITS = V2_MAIN/"splits"     V.INH = V2_MAIN/"inherited"
V.SCRATCH   = V2/"cache"/"scratch" V.CKPT = V2/"checkpoints"          V.OOF = V2/"oof"   V.TEST = V2/"test_preds"
V.DIAG      = V2/"diagnostics"     V.SUBS = V2/"submissions"          V.LOGS = V2/"logs" V.CONFIGS = V2/"configs"
V.MAIN_DIAG = V2_MAIN/"diagnostics"                                   V.MAIN_LOGS = V2_MAIN/"logs"
V.PL_DIR    = V2/"cache"/"pseudo_labels_ir"   # run-specific (section 6.4): under the WRITE root, NOT under V2_CACHE
V.V1_CACHE  = V1/"cache"  V.V1_OOF = V1/"oof"  V.V1_TEST = V1/"test_preds"  V.V1_CKPT = V1/"checkpoints"
V.V1_SUBS   = V1/"submissions"     V.V1_SCRATCH = V1/"cache"/"scratch"      V.V1_CONFIGS = V1/"configs"
```

`V.CONFIGS` holds PRODUCED json (stage-5 params); the yaml is always `V2_CODE/configs/v2.yaml`.

**Shared Stage 0 / Stage 1 products** (strict folds, `inherited/`, IR caches, `thermal_v3_*`, `folds_v2_audit.json`,
`v1_tree_manifest.json`, `ir_detrend_validation.json`, `thermal_v3_validation.*`, `STAGE_0.DONE`, `STAGE_1.DONE`)
are ALWAYS read and written under `V2_MAIN` (`V2_CACHE`, `V2_SPLITS`, `INH`, `MAIN_DIAG`, `MAIN_LOGS`), never under
`V.V2`, so a smoke tree (`V.V2 = plan_v2_smoke`) finds them. Stage 0 / Stage 1 entry points raise if `V.SMOKE` or
`V.V2 != V.V2_MAIN` (exception: `--limit` runs of the Stage-1 scripts, which write only under `V.SCRATCH/s1_limit`).

### 1.2 `v2common.py` public API (WP-A; everybody depends on it)

Import-time behaviour, in this order:
0. `sys.dont_write_bytecode = True`; `os.environ["PYTHONDONTWRITEBYTECODE"] = "1"` (R9).
1. `os.environ.setdefault("AICUP_PLAN", str(ROOT/"plan_v2"))` (with `AICUP_SMOKE=1`: default `ROOT/"plan_v2_smoke"`, so a
   hand-typed smoke command that forgets `AICUP_PLAN` cannot write into the main tree); `setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")`; `setdefault("HF_HUB_OFFLINE", "1")`.
2. Refuse (`RuntimeError`) if `Path(AICUP_PLAN).resolve() == (ROOT/"plan_v1").resolve()`, or if `AICUP_SMOKE=1` and
   `AICUP_PLAN` resolves to `ROOT/"plan_v2"` (1-epoch smoke outputs would be taken for finished work by the resumable
   full run; unit tests with `AICUP_ALLOW_EMPTY_V1 == "1"` and their temp root are exempt), or if
   `ROOT/"plan_v1"/"cache"` does not exist and `AICUP_ALLOW_EMPTY_V1 != "1"` (v1 `common` would `mkdir` inside a
   v1 tree at import; on biglaptop those dirs exist so the mkdir is a no-op; unit tests use a temp `AICUP_ROOT`:
   with `AICUP_ALLOW_EMPTY_V1 == "1"` v2common itself creates `plan_v1/{cache,splits}` HERE, before the guard).
3. `install_write_guard()` (BEFORE any v1 import, so that even import-time writes are caught).
4. `sys.path`: insert `V2_CODE/src` at 0, append `V1_SRC`. `import common as C`.
5. `bootstrap()`.

```python
C: module                                  # v1 common, re-exported (geometry, key_of, parse_key, load_gt, ...)
DOMAINS  = ("EO", "IR_gray", "IR_pseudo")
VIEWS    = ("orig", "agc")
BRANCHES = ("seg", "obb", "obbg")          # seg/obb on ir_detrend3, obbg on ir_pure_gray
IR_KINDS = ("gray", "detrend3", "pure_gray", "agc_gray", "agc_rgb", "detrend3_agc", "pure_gray_agc")
SMOKE: bool

def bootstrap() -> None
    """Idempotent. (a) C.folds_path = folds_path; C.fold_of.cache_clear()  (C.fold_of / C.fold_stems now read the
    strict folds in this process); (b) install_write_guard() (idempotent); (c) cv2.setNumThreads(1) in pool
    workers."""
def cfg() -> dict
    """V2_CODE/configs/v2.yaml (lru_cache). Layers, IN THIS ORDER: file -> `smoke:` section deep-merged (when SMOKE;
    this also replaces entries of `schedules`) -> schedules[<schedule>] expansion -> $AICUP_V2_SET (JSON dict,
    deep-merged last). Schedule expansion: stage2.r1.epochs, stage2.r2.{mode,epochs}, stage3.{epochs,
    normals_per_epoch}, stage3.archs.swin.batch, stage4.vlm.{mode,test_adapters} are overwritten from
    schedules[cfg.schedule] (env AICUP_V2_SCHEDULE overrides `schedule`). SMOKE with a schedule other than
    `reduced` raises ValueError (only `smoke.schedules.reduced` exists)."""
def deep_merge(a: dict, b: dict) -> dict
def pool(workers: int)                     # multiprocessing.get_context("spawn").Pool(workers, initializer=bootstrap)
def under_v1(path) -> bool                 # Path(path).resolve().is_relative_to(V1.resolve())  (NEVER a string
                                           # prefix test: plan_v1_smoke* siblings exist on biglaptop)
def install_write_guard() -> None
    """sys.addaudithook, idempotent. Raises PermissionError (and appends one line to
    MAIN_LOGS/write_guard_violations.log) when the target is under_v1 (protected roots: V1, plus the plan_v1
    code tree `V1_SRC.parent` when it is another directory, i.e. the local repo) for:
      * `open` (args path, mode, flags): mode is a str containing any of "wax+", OR mode is None and
        flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC) != 0   (importlib's pyc writer
        and os.open callers arrive with mode None);
      * `os.mkdir` ONLY when the directory does not exist yet (v1 code does mkdir(exist_ok=True) everywhere);
      * `os.rename` (either end), `os.remove`, `os.rmdir`, `os.truncate`, `os.chmod` / `chown` / `utime`,
        `os.link`, `shutil.*` destinations. rename / remove / rmdir / mkdir are judged on the LOCATION of the
        directory entry (parent resolved; a relative path with `dir_fd` is resolved against that directory), so an
        `inherited/*` link itself can be replaced or removed;
      * `os.symlink(src, dst)`: the check is on the LOCATION of the link `dst` (parent resolved), never on the
        link target `src` — S0 creates `inherited/*` links that point INTO plan_v1.
    Paths reached through a symlink (e.g. INH/...) resolve into V1 and are therefore protected too. C-level
    writers (cv2.imwrite, pyarrow, torch.save, ultralytics) are not audited: they go through guard_write.
    Not audited either (CPython passes no usable argument / raises no event): `os.open(rel, ..., dir_fd=fd)`,
    `os.mkfifo`, `os.mknod`, child processes. The manifest of section 4.3 is the backstop for all of these."""
def guard_write(path) -> Path              # raise PermissionError if under_v1(path); returns Path(path)
def save_df(df, path) -> None              # guard_write + C.save_df (atomic)                 [same order as v1]
def load_df(path) -> "pd.DataFrame"        # raises FileNotFoundError with the producing step in the message
def producer_of(path) -> str               # the run_v2.sh step that writes `path` (used in error messages)
def write_json(path, obj) -> None          # guard_write + C.write_json(path, obj)            [same order as v1]
def read_json(path)                        # C.read_json
def imwrite(path, arr_rgb_or_gray, quality=95) -> None   # guard_write + atomic PNG write (.jpg: JPEG at `quality`),
                                           # temp name includes os.getpid()
def require_gpu_lock() -> None             # raise unless AICUP_GPU_LOCK_HELD == "1"
# folds ---------------------------------------------------------------------------------------------------
def folds_path() -> Path                   # V2_SPLITS/"folds_v2_strict.json"
def fold_of() -> dict                      # stem -> 0..4 (lru_cache)
def v1_fold_of() -> dict                   # stem -> 0..4 of INH/"v1_folds.json" (ONLY for the EO re-fusion, R8)
def segment_of() -> dict                   # stem -> "Gxx_sNNN"
def fold_lists(fold: int) -> tuple[list, list]   # (train_stems, val_stems); SMOKE: each cut to smoke_fold_stems
                                                 # with v1 stage2_data._smoke_pick: anomaly stems first (up to n//4
                                                 # crack + n//4 hotspot images), the rest drawn at random (seeded)
def test_stems() -> list                   # SMOKE: first smoke_fold_stems//2 gray + smoke_fold_stems//2 pseudo stems
def run_folds() -> list[int]               # [0..4]; SMOKE: cfg.smoke_folds
def pl_fold(stem: str) -> int              # zlib.crc32(stem.encode()) % n_folds  (pseudo-label cross-fit fold)
# domains -------------------------------------------------------------------------------------------------
def is_pseudo(key: str) -> bool            # V1_CACHE/"ir_palette_info.json"[key]["pseudo"] (lru_cache); EO -> False
def domain_of(key: str, view: str = "orig") -> str
    """EO key -> "EO". IR key: view == "agc" -> "IR_pseudo"; else is_pseudo(key) -> "IR_pseudo" else "IR_gray".
    (train IR has 0 pseudo images, so train/orig is always IR_gray and train/agc is always IR_pseudo)."""
def mod_of(domain: str) -> str             # "EO" | "IR"
# images --------------------------------------------------------------------------------------------------
def ir_path(kind: str, split: str, stem: str) -> Path
    """gray          -> V1_CACHE/ir_gray/{split}/{stem}.png            (1ch, = PLAN's ir_base_gray)
       detrend3      -> V2_CACHE/ir_detrend3/{split}/{stem}.png        (3ch)
       pure_gray     -> V2_CACHE/ir_pure_gray/{split}/{stem}.png       (3ch replicated)
       agc_gray      -> V2_CACHE/ir_agc/gray/train/{stem}.png          (1ch, round-tripped AGC copy; train only)
       agc_rgb       -> V2_CACHE/ir_agc/rgb/train/{stem}.jpg           (the pseudo-colour JPEG of the copy)
       detrend3_agc  -> V2_CACHE/ir_detrend3_agc/train/{stem}.png
       pure_gray_agc -> V2_CACHE/ir_pure_gray_agc/train/{stem}.png"""
def view_kind(base: str, view: str) -> str # ("gray","agc") -> "agc_gray"; ("detrend3","agc") -> "detrend3_agc"; ...
def load_ir(kind, split, stem) -> np.ndarray   # 1ch kinds: HxW uint8; 3ch kinds: HxWx3 in STORED channel order
                                               # (cv2.imread, no conversion); raises FileNotFoundError
def load_ir_rgb(split, stem, view="orig") -> np.ndarray  # RGB for the white-core feature: orig -> C.read_rgb(raw
                                               # IR jpg); agc -> agc_rgb
def load_mask(split, mod, stem) -> np.ndarray  # bool; asserts C.mask_path exists, then C.load_mask
# tables --------------------------------------------------------------------------------------------------
def tbl(which: str, name: str, round: int | None = None) -> Path
    """which in {"oof","test"}; -> (OOF|TEST)/[f"r{round}"/]f"{name}.parquet"."""
def inh(name: str) -> Path                 # INH/<name>; raises if the link target is missing
def timed(name) / mark_done(stage, info) / is_done(stage)   # re-exports of C.* (write under V2/logs)
```

`tests/_env.py` (WP-A): `setup()` sets `sys.dont_write_bytecode = True` and `PYTHONDONTWRITEBYTECODE=1`, creates a
temp dir, sets `AICUP_ROOT`, `AICUP_PLAN=<tmp>/plan_v2` (`<tmp>/plan_v2_smoke` in a smoke child process),
`AICUP_ALLOW_EMPTY_V1=1`, `AICUP_V1_SRC=<repo>/plan_v1/src`, inserts `<repo>/plan_v2/src` in `sys.path`. Every CPU
unit test starts with `import _env; _env.setup(); import v2common as V`. Tests are plain `assert` scripts with a
`if __name__ == "__main__":` runner (also collectable by pytest) and use synthetic arrays only (no dataset).

### 1.3 Module map (reuse by import vs fork)

| v2 module | WP | imports from v1 unchanged | forks |
|---|---|---|---|
| `v2common.py` | A | `common` | paths, cfg, folds, norm-image access |
| `s0v2_setup.py` | A | `stage1_folds_preproc.{train_table, build_scenes, assign_folds, fold_table, leakage_report, s1}` | `step_folds` |
| `v2_run_stage.py` | A | — | `run_stage.{eta, run_check, Checker}` |
| `v2_preproc.py` | B | `preproc.{palette_lut, _jpeg_roundtrip, ir_to_gray, _invert_palette, AUG_PALETTES, BLACK_THR}`, `thermal_v2.{module_sides, module_pixels}` | `ir_thermal3` -> `ir_detrend3`, `agc_clip` -> `agc_gain` / `agc_sim` |
| `thermal_v3.py` | B | `thermal_v2.{inset_for, inset_polygon, module_pixels, module_sides, _centroid, knn_robust_z, robust_z, rectified_hot, hot_geometry, build_ecdf, ecdf_transform, ir_module_features}` | feature set |
| `s1v2_cache.py`, `s1v2_thermal.py` | B | `thermal_v2.{build_ecdf, v2_score}`, `stage5_decide.cluster_of_sentence` (GT cause, bank lookup only) | `step_images`, `stage1b_thermal_v2` |
| `s2v2_data.py` | C | `stage2_data.{module_swap, plan_extras, _img_stats, _obj_quads, quad_stats, label_lines, _link, file_lock, _weighted_cycle, NORMAL_GROUPS}` | `build_dataset`, `exec_task`, `load_raw` |
| `s2v2_detect.py` | C | `stage2_detect.{results_summary, per_class_metrics, _read_results, simplify_contour, _seg_post, _flip_quads, _box_quad, _rows_to_df, RAW_COLS}`; `train_args` only as the BASE dict of `v2_train_args` (section 6.2) | `train`, `infer`, `merge_parts`, paths (`run_dir`, `ckpt_dir`, `part_path`), `model_cfg`, `train_args` overrides, `_run_complete` -> `run_complete`, `multilabel_nms` -> `nms_settings` |
| `v2_corner.py`, `s2v2_candidates.py` | D | `stage2_candidates.{fuse, align_to, iou_1n, iou_pairs, _hulls, _mask_frac}` | `available_sources`, `build_jobs`, `process_image`, `_fold_feats`, `report` |
| `s2v2_pseudo.py` | D | `stage3_v2.base_set` | new |
| `s3v2_common.py`, `s3v2_crops.py`, `s3v2_train.py`, `s3v2_infer.py` | E | `stage3_common.{rectify_padded, core_of, jitter_warp, CropStore, bin_metrics, cause_metrics}`, `stage3_model.{CropClassifier, build_model, load_checkpoint, focal_loss, asl_loss, binary_loss_fn, class_balanced_weights, collate, PlanSampler, cosine_lambda, param_groups, predict}`, `stage3_v2.{base_set, resolve_base, cand_arrays}`, `stage3_infer.{gpa, _map}` | config, TAB cols, `render`, tables, `stage3_model.{CropDataset, table_arrays, make_loader}` -> `CropDatasetV3` etc. (v1 `CropDataset` hard-wires `S.module_stats`, `S.ctx_vector`, `S.STAT_KEYS`, `S.FEAT_COLS`, `S.s3()`), `stage3_train.fold_tables`, `assemble_mod`, `tab_baseline` |
| `s4v2_common.py`, `s4v2_features.py`, `s4v2_clf.py`, `s4v2_vlm.py`, `s4v2_mbr.py` | F | `reasonbank.*`, `stage4_common.{pvec, pjson, pload, vdict, ID_COLS, s4, module_score}`, `stage4_features.{quad_geom, thermal_descriptor, ImageContext (incl. its methods image_feats, paired_feats, paired_anomaly_quads, module_quads), v2_instance, greedy_set}`, `stage4_clf.{FoldModel, fit_temperature, temper, cls_metrics}`, `stage4_vlm.{Builder, prompt_text, vcfg, load_base, infer, code_ids, train_adapter}`, `stage4_mbr.{Evaluator, grid_search, matrices}` | `build`, clf driver, `stage4_vlm.{fold_records, build_ctx, prompt_text -> prompt_text_v2}`, `fuse`, `apply_fusion` |
| `s5v2_decide.py`, `s5v2_engine.py`, `s5v2_search.py` | G | `fastscore.*`, `stage5_decide.{MaskInfo, _nms, _coverage, _recover, _rec_conflict, _split_strip, _offset, _quad_area, _polys, finalize_quad, _round_pts, choose_reason, const_reason, cluster_of_sentence, v2_rank}`, `stage5_engine.{build_text_tables, sent_score_fn, image_text_entries, gt_cause_counts, ModResult, summarize, breakdown, compact, json_hash}`, `stage5_search.{Spec, space}` | `compute_scores`, rescue, `_snap`, `decide`, `Evaluator`, search, `subset_stats` (segment-grouped), `stage5_search.{meta_frame, image_stats_frame}` (v2 columns) |
| `s5v2_guard.py`, `s5v2_submit.py`, `s5v2_report.py`, `s5v2_audit.py` | H | `stage5_submit.{validate, write_submission, official_check, sha256, sub_stats}`, `stage5_report.{residual_job, residual_tables}`, `stage5_decide.{enforce_cause_coverage, cluster_of_sentence, best_sentence}`, `probes/probeD.relabel` (logic, re-implemented as a function; the script itself is never imported) | guard, names, report |

v1 functions that read `C.cfg()` / `S.s3()` / `S.s4()` get v1.yaml values; v2 code must pass explicit params to them
(e.g. `preproc.ir_to_gray(rgb, mask, params=None)` is fine: v1 stage-1 params are intentionally unchanged).
Exact v1 signatures that differ from what one would guess: `thermal_v2.inset_polygon(pts, d)`,
`thermal_v2.module_pixels(shape, mask, poly)`, `thermal_v2.knn_robust_z(x, cen, k, floor)`,
`thermal_v2.rectified_hot(gray32, poly, thr) -> (R, R > thr)` (v3 thresholds with `>=` on the returned `R`),
`thermal_v2.build_ecdf(df, cols) -> {col: {"levels", "values", "n"}}` (1451 levels),
`common.write_json(path, obj)`, `stage5_decide.enforce_cause_coverage(preds, metas, min_per_cause, min_p) -> dict`
(use `["preds"]`), `run_stage.run_check(folds, strict)`.

**Stage-4 config and paths (WP-F)**: v1 Stage-4 functions index their params dict directly, so
`s4v2_common.p4(sect)` = `V.deep_merge(base, V.cfg()["stage4"][sect])` with `base = stage4_common.s4()[sect]` for
`features | clf | mbr`, `stage4_vlm.vcfg()` for `vlm` and `{}` for the v2-only sections `pool | xmodal` (so `clf.{hgb, lr_C, eps, min_class_hgb}`,
`mbr.{lambdas, cw_betas, blend, criterion, sub_frac, sub_draws}`, `vlm.{crop_px, full_px, paired_px, crop_margin,
workers, attn, ...}` exist). `s4v2_common` also sets, right after importing `stage4_common as S4`:
`S4.CKPT_DIR = V.CKPT / "vlm_reason_v2"` (v1 `train_adapter` / `clf_path` / `vlm_dir` write there) and removes the
empty `V.CKPT/"vlm_reason"` directory that the v1 import created inside the v2 tree. In a smoke run v1
`stage4_common.SMOKE_DEFAULTS` still apply underneath (`mbr.sub_draws 4`, `vlm.{workers 2, max_steps 3, max_infer_rows
12}`); `stage4.vlm.tiebreak_margin` is pinned to 0.0 in `v2.yaml` (the v1 smoke default 1.0 would re-score every row).

---------------------------------------------------------------------------------------------------------------------
## 2. Directory tree

```
plan_v2/
  PLAN.md  configs/v2.yaml  src/  tests/
  configs/stage5_v2_params.json                  # produced (S5); also stage5_v2_{high_prec,cliff_safe}_params.json
  inherited/                                     # symlinks into plan_v1 (S0_setup), never written through
    v1_eo_det_oof/{oof_parts, test_parts, oof_det_raw_polys.parquet, test_det_raw_polys.parquet,
                   oof_candidates.parquet, test_candidates.parquet, ckpt_seg, ckpt_obb}
    v1_eo_cls_ckpts/{cls_eo_crop, oof_crop_cls_probs.parquet, test_crop_cls_probs.parquet,
                     test_crop_cls_emb_folds.parquet}
    v1_bertbank/{sentence_bank.json, sentence_bank.npz, bertscore_129x129.npz, bertscore_hedges.npz}
    v0_official_sub.json                         # -> plan_v1/submissions/sub_v0_official_baseline.json
    v1_stage4/{oof_reason_mbr.parquet, test_reason_mbr.parquet, oof_stage4_vlm_probs.parquet,
               test_stage4_vlm_probs.parquet, test_stage4_features.parquet, vlm_reason, vlm_scratch}
    v1_stage5/{stage5_best_params.json, oof_stage5_pred_primary.json}
    v1_subs/{primary.json, probeB.json, probeC.json}
    v1_folds.json  v1_cache
  splits/folds_v2_strict.{json,csv}
  cache/
    ir_pure_gray/{train,test}/{stem}.png  ir_detrend3/{train,test}/{stem}.png
    ir_agc/{gray,rgb}/train/{stem}.{png,jpg}  ir_agc/agc_info.parquet
    ir_detrend3_agc/train/  ir_pure_gray_agc/train/
    ir_detrend_info.parquet  thermal_v3_train_gt.parquet  thermal_v3_test_ref.parquet  thermal_v3_ecdf.json
    pseudo_labels_ir/{pseudo_labels_ir.parquet, images.parquet, summary.json, vis/}   # = V.PL_DIR: in a smoke run
                                                   # under plan_v2_smoke/cache/, never in the main tree
    scratch/{yolo, runs, crops, stage3_preds, stage4, stage5}
  checkpoints/
    det_ir_detrend_r1/{seg,obb}/fold{k}/   det_ir_puregray_r1/obbg/fold{k}/
    det_ir_selftrain_r2/{seg,obb,obbg}/fold{k}/      # each: best.pt, results.csv, args.yaml, train_info.json
    corner_refiner/consensus_{EO,IR}.json
    cls_ir_v3/{convnext,swin}/fold{k}/{best.pt, DONE.json}  cls_ir_v3/{pca_IR.npz, calib_IR.json}
    vlm_reason_v2/{cause_clf_IR_fold{k}.pkl, cause_clf_IR_calib.json, xmodal.json, mbr_params.json, vlm_plan.json}
    vlm_reason_v2/fold{k}/adapter/                   # only with stage4.vlm.mode = retrain
  oof/  test_preds/  diagnostics/  submissions/  logs/
```

`inherited/` link targets (S0): `oof_parts -> plan_v1/oof/parts/det_raw_polys`, `test_parts -> plan_v1/test_preds/
parts/det_raw_polys`, `{oof,test}_det_raw_polys.parquet -> plan_v1/{oof,test_preds}/det_raw_polys.parquet`,
`*_candidates.parquet -> plan_v1/{oof,test_preds}/candidates.parquet`, `ckpt_* ->
plan_v1/checkpoints/det_eo_*`, `cls_eo_crop -> plan_v1/checkpoints/cls_eo_crop`, `vlm_reason ->
plan_v1/checkpoints/vlm_reason`, `vlm_scratch -> plan_v1/cache/scratch/stage4`, `v1_subs/{primary,probeB,probeC}.json
-> plan_v1/submissions/sub_v1_{primary,probeB_ircolor_obb,probeC_irgray_v2}.json`, `v1_cache -> plan_v1/cache`,
`v1_folds.json -> plan_v1/splits/folds_v1.json`, `v1_stage4/* -> plan_v1/{oof,test_preds}/{reason_mbr,
stage4_vlm_probs, stage4_features}.parquet`, `v1_stage5/stage5_best_params.json -> plan_v1/configs/...`,
`v1_stage5/oof_stage5_pred_primary.json -> plan_v1/oof/stage5_pred_primary.json`, `v1_eo_cls_ckpts/{oof,test}_* ->
plan_v1/{oof,test_preds}/{crop_cls_probs, crop_cls_emb_folds}.parquet`.

---------------------------------------------------------------------------------------------------------------------
## 3. Keys, views, domains

* `key` is unchanged (`{split}/{mod}/image/{stem}.jpg`). The AGC copy of a train IR image does NOT get a new key.
* Every v2 table has a `view` column: `orig` (the real image) or `agc` (the deterministic AGC + ironbow + JPEG
  round-trip copy of a TRAIN IR image, section 5.3). EO rows and test rows are always `orig`.
* Row identity is `(key, view, cand_id)` for candidates and `(key, view, source, cand_id, gt_idx)` for
  classifier / reason rows. `cand_id` is unique within `(key, view)`. The two views of an image share mask and GT.
* Every v2 table also has `domain = V.domain_of(key, view)`.
* Counts: test IR_gray 496 images, IR_pseudo 200; train orig = IR_gray 1046, train agc = IR_pseudo 1046.

---------------------------------------------------------------------------------------------------------------------
## 4. Stage 0 — setup, inheritance, strict folds (WP-A, `s0v2_setup.py`)

CLI: `python src/s0v2_setup.py [--steps links,folds,audit,manifest] [--force] [--workers N]`. CPU, ~3 min
(measured 22 s). Writes `MAIN_LOGS/STAGE_0.DONE`; the scene distance matrices are cached in
`V2_CACHE/scratch/s0v2/scene_dist.npz` for the audit. Every step skips when its output exists (`manifest` keeps
its baseline; only `--force` re-baselines it, and when fail-scope files changed since the old baseline the old
file is kept as `v1_tree_manifest.prev_<timestamp>.json` and a WARN lists the changes). Refuses to run under `AICUP_SMOKE=1` or with `AICUP_PLAN` != `ROOT/plan_v2` (section 1.1).

### 4.1 Strict folds
1. `ex, rows... = stage1_folds_preproc.build_scenes(...)` with the v1 thresholds (`stage0.folds.scene_*`): gives
   `segment_of`, per-group distance matrices `Dg`, unit link matrix `L`, `unit_of`.
2. If the recomputed `segment_of` differs from `folds_v1.json["meta"]["segment_of"]` and
   `assert_same_segments_as_v1`: use v1's `segment_of` (log a WARN) — the 166 segment ids are the contract.
3. Atomic units = the 166 segments. `unit_rows[seg]` = the `train_table()` rows of its stems.
   `L_seg[a, b] = sum(L[u, v] for u in units(a), v in units(b))`, diagonal 0.
4. `fold_of_seg = assign_folds(units=sorted(segments), unit_rows, F=5, seed=cfg.seed, restarts=stage0.folds.restarts,
   ex=ex, L=L_seg, leak_w=stage0.folds.leak_weight)` (same `FoldObjective`: hard penalty 100 per fold lacking a
   crack or a hotspot image). `fold_of[stem] = fold_of_seg[segment_of[stem]]`.
5. Hard asserts: 0 segments span two folds; every fold has >= 1 crack image and >= 1 hotspot image; 1046 stems.

`splits/folds_v2_strict.json` = `{"fold_of": {stem: int}, "meta": {seed, n_folds, atomic_unit, n_segments,
segment_size_hist, per_group, per_fold, optimizer, leakage, "scene_of": {stem: unit}, "segment_of": {stem: seg},
"v1_fold_of": {stem: int}}}` (same top-level schema as `folds_v1.json`). `.csv`: `stem, group, scene, segment, fold,
v1_fold, n_panel_eo, n_crack, n_panel_ir, n_hotspot`.

### 4.2 `MAIN_DIAG/folds_v2_audit.json`
`{segments_split_across_folds: "0/166", units_split: "0/340", fold_sizes, per_fold: {images, n_panel_eo, n_crack,
n_panel_ir, n_hotspot, groups}, cross_fold_pairs: {"0.03": {v1: [n_cross, n_pairs], v2: [...]}, "0.06": ...,
"0.12": ...}, single_link: {n_components, max_component_images, cross_fold_pairs_if_atomic: 0},
moved_from_v1: n_stems_with_fold_change, hotspot_segments_per_fold, cause_per_fold: {cluster: [n per fold]},
single_fold_causes: [...]}` (+ `cross_fold_pair_rate`, `crack_segments_per_fold`, `acceptance`,
`single_link.{threshold, components_split_by_strict_folds}`; `per_fold` is keyed by the fold id).
Acceptance (WARN, not FAIL): cross-fold pair rate at D < 0.06 below v1's 7.54 % (measured: 3.24 %).

### 4.3 `MAIN_DIAG/v1_tree_manifest.json`
Built with `os.walk` + `os.stat` only (no file is opened, except the sha256 of `src/*.py`); every `__pycache__`
directory is skipped. Two scopes (`stage0.manifest`):
* **fail scope** = what v2 actually reads: every file reachable through the `inherited/` links (link targets walked
  recursively, EXCEPT the catch-all `v1_cache` link), plus `stage0.manifest.fail_paths` under plan_v1
  (`cache/masks`, `cache/ir_gray`, `cache/ir_thermal_norm`, `cache/ir_palette_info.json`,
  `cache/stage1_image_stats.parquet`, `cache/sentence_bank.json`, `cache/sentence_bank.npz`,
  `cache/bertscore_129x129.npz`, `cache/bertscore_hedges.npz`, `splits`, `configs`). Stored per file:
  `{rel_path: [size, mtime_ns]}`; plus `src_sha256: {name.py: sha256}` for `plan_v1/src/*.py` (top level only).
* **warn scope** = `stage0.manifest.warn_dirs` (`diagnostics`, `src/probes`, `logs`, `submissions`, `oof`,
  `test_preds`, `checkpoints`, minus files already in the fail scope): `{dir: {n_files, total_bytes, max_mtime}}`
  under `warn`, plus `warn_files: {rel_path: [size, mtime_ns]}` (needed to LIST the changed files).
`v2_run_stage.py check` recomputes both: any added / removed / changed fail-scope file or `src/*.py` hash -> FAIL
(with the file list); warn-scope changes -> WARN listing the changed files (other jobs legitimately write probe
outputs there); a non-empty `MAIN_LOGS/write_guard_violations.log` -> FAIL. There is no separate "newer than
`STAGE_0.DONE`" test (the per-file mtime comparison subsumes it).

---------------------------------------------------------------------------------------------------------------------
## 5. Stage 1 — IR caches, AGC copies, thermal_v3 (WP-B)

### 5.1 CLIs
* `python src/s1v2_cache.py [--steps gray,detrend,agc] [--splits train,test] [--workers N] [--limit N] [--force]`
  writes the image caches of section 2, `cache/ir_detrend_info.parquet` (one row per image and view: `key, split,
  stem, view, n_quads, short_med, long_med, scale_src (quads|mask), sigma_px, sigma_rel (= sigma_px / short_med),
  iqr, s_norm, gain_ch0, lo, hi, d_open, d_tophat, ch1_p999, ch2_p99, mm_std_pre, mm_std_post`) and
  `cache/ir_agc/agc_info.parquet` (`stem, n_modules, k, k_lo, k2, iqr_target, iqr_pre, iqr_post, clip_frac,
  frac240_pre, frac240, frac245, frac250, palette, quality, pal_err` + `median_pre, median_target, pal_method`).
  Measured: 82 s with 16 workers. Resumable per chunk of 16 images (info rows of finished chunks in
  `cache/scratch/s1v2/parts/`); the parts are dropped and everything is rebuilt with `--force` or when
  `cfg.seed`, `cfg.stage1.{detrend,agc}` or `v2_preproc.py` changed (hash in `parts/meta.json`); a chunk is also
  redone when its part exists but one of its images is missing. When every chunk
  and image exists it writes the two tables and the completion marker `cache/scratch/s1v2/cache_done.json`
  (`params_hash`, row counts) that `s1v2_thermal.py` requires; a run of every step and split that still ends
  incomplete exits 1. Both Stage-1 scripts remove `MAIN_LOGS/STAGE_1.DONE` BEFORE a full run rebuilds any shared
  product (`s1v2_cache.invalidate_stage_flag`), so the flag never survives next to half-rebuilt caches. `--limit N` = the first N train stems and N//2 gray
  + N//2 pseudo-colour test stems.
* `python src/s1v2_thermal.py [--steps features,ecdf,validate,vis] [--workers N] [--limit N]` writes
  `cache/thermal_v3_train_gt.parquet`, `cache/thermal_v3_test_ref.parquet`, `cache/thermal_v3_ecdf.json`,
  `MAIN_DIAG/thermal_v3_validation.{md,json}`, `MAIN_DIAG/ir_detrend_validation.json`,
  `MAIN_DIAG/vis_detrend_vs_v1/*.jpg`; marks `MAIN_LOGS/STAGE_1.DONE` when both scripts completed without `--limit`
  AND no hard gate of section 5.5 failed (a failed gate also removes an older flag). Measured: 17 s. No `--force`:
  a product is rebuilt when missing or when its inputs changed (the `cache_done.json` hash, `cfg.stage1.
  {thermal_v3,validate}`, `agc.accept`, `thermal_v3.py`, the script itself; hashes in
  `cache/scratch/s1v2/thermal_meta.json`). Exit codes: 2 = the S1_cache products are missing / stale, 3 = HARD gate.

`ir_pure_gray` = v1 `cache/ir_gray` replicated to 3 channels, background 0. No other processing.

### 5.2 `v2_preproc.ir_detrend3`

```python
def scale_quads(split: str, stem: str) -> list[np.ndarray]
    """Module quads used ONLY to estimate the module size of an IR image: IR rows of the inherited v1 candidates
    (V.inh("v1_eo_det_oof/{oof|test}_candidates.parquet"), split train -> oof) with f_vote >= detrend.scale_min_vote
    and mask_frac >= 0.5. Label-free; the same estimator for train and test. (lru_cache per split.)"""
def module_scale(mask: np.ndarray, quads: list | None = None, params: dict | None = None) -> dict
    """-> {"short_med", "long_med", "n_quads", "scale_src"}. quads with len >= detrend.scale_min_quads: medians of
    the short / long side (thermal_v2.module_sides) -> scale_src "quads". Otherwise the mask fallback below."""
def scale_quads_info(split: str, stem: str) -> tuple[list, np.ndarray, np.ndarray]   # + f_anom_obb, v1 cand_id
def load_scale(split: str, stem: str) -> dict   # the row of cache/ir_detrend_info.parquet (view orig); for twins
def ir_detrend3(gray: np.ndarray, mask: np.ndarray, scale: dict | None = None, params: dict | None = None,
                return_info: bool = False, quads: list | None = None) -> np.ndarray | tuple[np.ndarray, dict]
    """HxWx3 uint8, background 0 in every channel; channel order [ch0, ch1, ch2]. params = cfg.stage1.detrend.
    scale=None -> module_scale(mask, None). AGC copies / training twins / pl_agc twins pass the ORIG image's scale
    (the geometry is unchanged), so both views of an image share sigma and the structuring elements.
    quads (diagnostics only, never changes the image): the scale quads, for mm_std_pre / mm_std_post of the info."""
```

Notation: `g` = gray as float32, `M` = bool mask, `q_p(x)` = in-mask percentile.

* **Module scale**: `short_med`, `long_med` from `scale_quads` (measured on v1 masks: a mask component is a whole
  array, not a module — pseudo images have a median of 7 components for 91 modules — so the mask alone cannot
  give the module size). **Mask fallback** (fewer than `scale_min_quads` quads): 8-connected components of `M` with
  area >= `comp_min_area` and >= `comp_min_rel` x the largest; `DT = cv2.distanceTransform(M, DIST_L2, 5)`;
  `short_med = clip(area-weighted median of 2 * max(DT in component), scale_min_px, scale_max_px)`,
  `long_med = 1.5 * short_med`, `scale_src = "mask"`. No component -> `short_med = scale_min_px`.
* **Gain proxy** `iqr = max(q_75(g) - q_25(g), iqr_floor)`; `s_norm = clip(iqr / 1.349, s_norm_min, s_norm_max)`.
  The rise / blob channels are normalised by `s_norm` (camera gain), NOT by the robust scale of the residual: the
  latter is scene-texture dependent (measured: 14.5 on train G02, 16.5 on its AGC copy, 39.8 on real test pseudo,
  i.e. a x2.4 amplitude mismatch between training and the pseudo-colour test images).
* **ch0** — `stage1.detrend.ch0_mode` (default `raw`): `raw` = `clip(g, 15, 255)` in `M`, `gain_ch0 = 1` (no
  global tone change on IR: the team's validation A/B measured -0.10 hotspot F1 for a full-image stretch and -0.17
  for CLAHE; camera-gain invariance comes from the AGC augmentation and from `s_norm` in ch1/ch2 instead);
  `align` = the original **quantile-aligned gray**: `lo = q_10(g)`, `hi = q_98(g)`,
  `a = clip((t_hi - t_lo) / max(hi - lo, span_min), gain_min, gain_max)`,
  `ch0 = clip(rint(t_lo + a * (g - lo)), 15, 255)` in `M`.
* **ch1 (local detrended rise)**: `sigma = clip(sigma_mult * short_med, sigma_min_px, sigma_max_px)` with
  `sigma_mult = 1.0` (ONE module width). Measured on the 200 pseudo-colour test images, median `mm_std_post /
  mm_std_pre`: 0.92 at 1.75 x `long_med` (the first draft), 0.82 at 1.75 x `short_med` (PLAN's 1.5–2 widths), 0.55
  at 1.0 x `short_med`, 0.40 at 0.75; module-level AUROC of the P99 rise on train arrays 0.979 / 0.988 / 0.995 /
  0.997, on non-array images 0.955 / 0.953 / 0.940 / 0.934. The warm zone of `test_330` is a column-scale (1–2
  module widths) structure, so a wider kernel keeps it.
  `B = G_sigma(g * M) / max(G_sigma(M), 1e-3)` (normalised convolution, `cv2.GaussianBlur`, `BORDER_REFLECT`; for
  `sigma >= 24 px` evaluated on an `INTER_AREA` grid reduced by `sigma // 12`);
  `R = g - B`; `ch1 = clip(rint(128 + rise_scale * R / s_norm), 1, 255)` in `M` (`rise_scale = 40`: test pseudo
  median `ch1_p999` 204; the draft value 14 gave 156, i.e. a channel that used a quarter of its range).
* **ch2 (blobness)**: `g_f = g` with background replaced by `median(g[M])`;
  `d1 = odd(clip(round(open_rel * short_med), 3, open_max_px))` (junction-box removal; capped at `open_max_px = 5`
  because G02 hotspots are only ≈ 8 px wide), `d2 = odd(max(7, round(tophat_rel * short_med)))` (elliptical SEs);
  `g_o = close(open(g_f, d1), d_c)` with `d_c = odd(clip(round(gap_close_rel * short_med), 3, gap_close_max_px))`
  (the closing fills the dark inter-module gaps: without it every module is a bright rectangle on a dark grid and
  the round SE lights up its four corners, which then set the channel's P99);
  `TH = g_o - open(g_o, d2)` (>= 0); `ch2 = clip(rint(blob_scale * TH / s_norm), 0, 255)` in `M`.
* Info (-> `ir_detrend_info`): the scale dict, `sigma_px, sigma_rel, iqr, s_norm, gain_ch0, lo, hi, d_open,
  d_tophat`, `ch1_p999 = q_99.9(ch1)`, `ch2_p99 = q_99(ch2)` (both on the clipped channel BEFORE the uint8
  rounding), and the warm-zone diagnostics `mm_std_pre` / `mm_std_post` = std over the scale quads (the `quads`
  argument) of the per-module median of `g` / of `R` (NaN without quads).
* Stored with `V.imwrite(path, arr)` treating `arr` as RGB (so the PNG is BGR on disk, like v1); the detector reads it
  with `cv2.imread` — training and inference use the same reader, so the order is consistent. Crops (Stage 3) read
  with `V.load_ir` and get `[ch2, ch1, ch0]`; `s3v2_common.CH = {"gray": 2, "rise": 1, "blob": 0}` documents it.

### 5.3 `v2_preproc.agc_sim` (AGC clipping simulation)

```python
def agc_gain(gray, mask, iqr_target: float, clip_frac: float, lo_ratio: float, params=None,
             median_target: float | None = None) -> tuple[np.ndarray, dict]
def agc_sim(gray: np.ndarray, mask: np.ndarray, rng: np.random.Generator, params: dict | None = None,
            p_clip: float = 1.0, p_ironbow: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]
    """-> (gray_rt uint8 HxW, rgb uint8 HxWx3 (the pseudo-colour JPEG, decoded), info). params = cfg.stage1.agc."""
def eval_copy_rng(stem: str) -> np.random.Generator      # raises for stems not named *NNNN
def eval_copy(stem: str, gray, mask, params=None) -> tuple   # agc_sim with the eval_copy settings
```

The simulation matches the contrast, the median and the saturation of the real pseudo-colour camera (measured
in-mask: train gray IQR 35, p95 208, p99 215; test pseudo IQR 57, p95 241, p99 252, `>=240` 5.95 %, `>=250` 2.10 %).
Matching only the saturated fraction (the first draft) left the copies at IQR ≈ 29 on array images.

Measured in-mask profile (median over images of `(q - q_50) / IQR` at q = 1, 5, 25, 75, 95, 99): test pseudo
−1.49 −1.14 −0.54 +0.46 +1.26 +1.44 with `q_50` = 165 (P10–P90 160–184); train arrays (>= 28 modules) −2.80 −1.61
−0.52 +0.48 +1.30 +1.72 with `q_50` = 196, IQR 24. So the real camera is an affine gain about a median near 165
with a compressed cold tail and clipping at white; a gain about the image's OWN median (the first formula) put
`q_90` of the array copies at 253 and 14 % of their pixels at >= 240.

1. `v = g[M]`, `p = median(v)`, `x_lo = quantile(v, lo_knee_q)`, `iqr = max(q_75 - q_25, 2)`. With prob `p_clip`:
   a. **Contrast gain and median shift**: `T ~ U(iqr_target)`, `k = clip(T / iqr, 1.0, k_max)` (never compresses:
      images whose IQR already exceeds the target, e.g. G03 / G06, keep `k = 1`), `k_lo = k * U(lo_gain_ratio)`,
      `P ~ U(median_target)` (`median_target: null` keeps `P = p`);
      `out = P + k * (g - p)` where `g >= x_lo`, `P + k * (x_lo - p) + k_lo * (g - x_lo)` below (`lo_knee_q <= 0.25`,
      so the IQR is exactly `k * iqr`).
   b. **Saturation knee**: `f ~ U(clip_frac)`, `top = quantile(out[M], 1 - f)`, `q_k = quantile(out[M], knee_q)`.
      If `q_k < sat_level`: `k2 = clip((sat_level - q_k) / max(top - q_k, 1), k2_min, k2_max)` and
      `out = q_k + k2 * (out - q_k)` where `out > q_k` (the IQR is untouched because `knee_q >= 0.75`; `k2 < 1`
      pulls an over-saturated tail back so that the saturated share is `f` on both sides: the real images have a
      narrow share, mean 5.95 %, std 1.9 %). Else `k2 = 1`.
   c. `out = clip(rint(out), 15, 255)` in `M`.
   Otherwise (`1 - p_clip`) `out = g`.
   The eight random numbers (clip, `T`, lo ratio, `f`, `P`, palette choice, palette index, quality) are drawn in
   this fixed order whatever the branches taken (`P` is drawn only when `median_target` is configured).
2. Palette: ironbow with prob `p_ironbow` else uniform over the other `palettes`; `rgb = palette_lut(name)[out]`,
   background 0; JPEG round trip with quality `~ U{jpeg_quality}`.
3. `gray_rt, pinfo = preproc.ir_to_gray(rgb, mask=M)`; background 0. (`ir_to_gray` keeps in-mask values >= 15, so
   the mask is unchanged.) If `ir_to_gray` rejects the palette (`bt601_fallback`: JPEG chroma error above v1's
   `palette_max_err` on tiny-foreground images at high gain; 14 / 1046 eval copies) the KNOWN palette is inverted
   with `preproc._invert_palette` instead and `pal_method = "forced_*"`.
4. `info = {k, k_lo, k2, iqr_target, iqr_pre, iqr_post, clip_frac, palette, quality, frac240_pre, frac240, frac245,
   frac250, pal_err}` (+ `clipped, median_pre, median_target, pal_found, pal_method, frac245_pre, frac250_pre`;
   fractions are in-mask, `_pre` before the palette round trip, the others and `iqr_post` on `gray_rt`).

Measured on the 1046 eval copies: arrays median `iqr_post` 56.0 (real 57.5), quantiles 59 98 139 168 196 242 252
(real 71.5 87.5 134 165 192 240 252); all copies mean `frac240` 0.0601 / `frac245` 0.0398 / `frac250` 0.0253 (real
0.0595 / 0.0410 / 0.0210).

**Eval copy** (`view='agc'`): one per train stem, `rng = default_rng([cfg.seed, int(stem[-4:]), eval_copy.seed_tag])`,
`p_clip = 1`, `p_ironbow = 1`; written as `agc_gray`, `agc_rgb`, then `detrend3_agc = ir_detrend3(agc_gray, mask,
scale = <orig scale>)` and `pure_gray_agc`. `agc_info.n_modules` = number of IR GT objects of the image.
**Training twins** (Stage 2) are generated on the fly with other seeds (section 6.1).

### 5.4 `thermal_v3.py`

```python
PARAMS: dict                                # defaults = cfg.stage1.thermal_v3 + thermal_v2.PARAMS inset rule
FEATURE_COLS_V3: list[str]                  # the 16 classifier inputs below, in this order
AUX_COLS_V3: list[str]
LEGACY_COLS: list[str] = ["v2_zknn", "v2_dself", "v2_dself_n", "v2_zglob", "v2_sat_frac", "geo_hot_area_frac",
                          "low_res_flag"]   # v1 thermal_v2 columns: probeC rule + v1 VLM prompt ONLY
SLOG_COLS_V3: set[str]                      # v3_d*_n, v3_zknn_*, v3_zglob_d90 -> sign(x) * log1p(|x|) in the tab net
LEVEL_COLS: list[str] = ["u3_d99", "u3_z95", "u3_hot", "u3_raw", "u_v2", "u3", "v3_score"]   # ecdf_levels output
def score_cols() -> list[str]               # cfg.stage1.thermal_v3.score_cols (exactly 3)
def level_cols() -> list[str]               # cfg.stage1.thermal_v3.level_cols
def ecdf_cols() -> list[str]                # score_cols + level_cols + ["v2_dself", "v2_zknn"], no duplicates
def build_reference(df: pd.DataFrame) -> dict   # one reference: build_ecdf over ecdf_cols + "u3_mean", "u_v2_mean"
def ir_module_features_v3(gray: np.ndarray, quads: list, mask=None, rgb: np.ndarray | None = None,
                          params: dict | None = None, legacy: bool = True) -> pd.DataFrame
    """One row per quad, in input order. Columns FEATURE_COLS_V3 + AUX_COLS_V3 (+ LEGACY_COLS). The module set of
    the call is `quads` (neighbours = the other quads). rgb=None -> white-core columns from gray (R=G=B=gray)."""
def features_for_set(split: str, stem: str, view: str, quads: list, params=None) -> pd.DataFrame
    """Loads V.load_ir(view_kind('gray', view)), V.load_mask, V.load_ir_rgb and calls ir_module_features_v3."""
def load_ecdf() -> dict                     # cache/thermal_v3_ecdf.json
def ecdf_ref(domain: str, split: str) -> str
    """Reference name: IR_gray -> "IR_gray" (train orig GT modules); IR_pseudo & split == "train" -> "IR_pseudo"
    (train AGC-copy GT modules); IR_pseudo & split == "test" -> "IR_pseudo_test" (the real pseudo-colour test
    modules themselves, label-free)."""
def ecdf_levels(df: pd.DataFrame, domain: str, split: str, ecdf: dict | None = None) -> pd.DataFrame
    """-> columns u3_d99, u3_z95, u3_hot (ECDF levels in [0,1] of the three `score_cols` v3_d99_n, v3_zknn_d95,
    v3_hot_excess in the reference ecdf_ref(domain, split)), u3_raw = the reference level ("u3_mean" ECDF) of the
    MEAN level of `level_cols` (v2_dself, v2_zknn, v3_zknn_d95, v3_hot_excess, v2_sat_frac), u_v2 = the reference
    level ("u_v2_mean" ECDF) of the mean level of the legacy v2_dself and v2_zknn, u3 = max(u3_raw, u_v2) if
    ecdf["fallback"][ref] else u3_raw, v3_score = u3. Input: FEATURE/AUX + LEGACY columns (legacy=True)."""
```

**Why `level_cols` and a second-stage ECDF** (measured on the train GT modules, AUROC / exact / top-k recall as
defined in 5.5; orig view, then AGC copy): mean level of the three `score_cols` 0.981 / 0.930 / 0.966 and 0.966 /
0.825 / 0.905; v1 `u_v2` 0.995 / 0.993 / 0.998 and 0.954 / 0.778 / 0.894; `level_cols` (two peak statistics, one
neighbour-relative rise, one area excess, one saturation share) 0.995 / 0.977 / 1.000 and 0.988 / 0.921 / 0.960.
A mean of five levels is not a level: `>= 0.95` held for 0.00 % of the test pseudo modules, which would have
disabled every `u3 >= g_u` rule of sections 6.4 and 9. `build_reference` therefore stores, per reference, the ECDF
of that mean among the reference modules themselves, and `u3_raw` / `u_v2` are levels again: in the
`IR_pseudo_test` self-reference `u3 >= 0.95` is exactly 5.0 % of the test pseudo modules (9.6 % under the simulated
`IR_pseudo` reference, 3.6 % of the test gray modules under `IR_gray`).

Per module `m` with pixel set `Ω_m` = `thermal_v2.module_pixels(gray.shape, mask, thermal_v2.inset_polygon(quad, d))`
(v2 inset rule for `d`) on the row's own gray `I`, intersected with the mask. If `|Ω_m| < 2` (off-mask / off-image
quad; v1 `module_pixels` would fall back to the whole polygon or the centroid pixel, and one stray in-mask pixel
among background zeros then reads as a huge rise): `Ω_m` is empty, `v3_n_px = 0`, all features 0 including the
`LEGACY_COLS` (except the geometric `low_res_flag`), and the module is nobody's neighbour (`n`, `N_m` and `v3_n_nb`
below count the modules with a pixel set).

* `P50, P80, P90, P95, P99` = `np.percentile(I[Ω_m], ·)`; `dXX = PXX - P50`.
* Image scale `S_img = max(q_75(I[M]) - q_25(I[M]), iqr_floor)` (in-mask IQR; gain proxy: 35 on train gray, 57 on
  test pseudo). `v3_dXX_n = dXX / S_img` for XX in 99, 95, 90, 80.
* Neighbours: `N_m` = the `min(knn_k, n - 1)` nearest module centroids. `n_nb = |N_m|`.
  `v3_zknn_dXX = thermal_v2.knn_robust_z(dXX, centroids, knn_k, floor = max(mad_floor_abs, mad_floor_rel *
  S_img))` for XX in 99, 95, 90, 80; forced to 0 when `n_nb < knn_min_n` (degenerate 2-module images, cf. test_413).
  `v3_zglob_d90 = robust_z(d90 over all modules, floor)` with the same floor (0 when `n < 3`).
  `v3_zmax = max(v3_zknn_d99, v3_zknn_d95)` (AUX; the "neighbour-relative heat" used by pseudo-labels and rescue).
* Hot threshold = a rise over the module's OWN median: `rise_m = median_{j in N_m}(P99_j - P50_j) +
  max(hot_margin_abs, hot_margin_rel * S_img)`, `T_m = min(P50_m + rise_m, hot_cap)` (`hot_ref_q = 99`,
  `hot_margin_rel = 0.25`). A threshold on the absolute level (neighbours' P99 + margin, the second draft) fires
  on uniformly warmer modules — the warm zone — and ranks the small G02 hotspots (2–4 % of the module) below
  them: measured top-k recall of `v3_hot_excess` on G02 0.32, on non-array images 0.84; with the own-median rise
  0.72 and 0.98. Without neighbours `T_m = min(P50_m + 1.5 * S_img, hot_cap)`.
  `hot_frac_m = mean(I[Ω_m] >= T_m)`; `nb_hot_m = median_{j in N_m} mean(I[Ω_j] >= min(P50_j + rise_m, hot_cap))`
  (0 without neighbours);
  `v3_hot_excess = max(hot_frac_m - nb_hot_m, 0)`;
  `v3_zknn_hot = knn_robust_z(hot_frac evaluated at each module's own T, centroids, knn_k, hot_z_mad_floor)`
  (0 when `n_nb < knn_min_n`).
* White core (on `rgb`): `white_frac_m = mean(R > 240 & G > 240 & B > 180 over Ω_m)`;
  `v3_white_excess = white_frac_m - median_{j in N_m}(white_frac_j)` (`= white_frac_m` without neighbours).
* Shape: `R_m, _ = thermal_v2.rectified_hot(gray32, quad, T_m)`; hot region = `R_m >= T_m` (every v3 threshold is
  `>=`; the v1 boolean, which uses `>`, is ignored); `thermal_v2.hot_geometry(hot)` -> `g3_axis_ratio,
  g3_through_long, g3_through_short, g3_n_blobs_norm`; all 0 when the hot region has fewer than `blob_min_px`
  pixels. No `low_res_flag`, no zeroing by absolute module size.

`FEATURE_COLS_V3 = [v3_d99_n, v3_d95_n, v3_d90_n, v3_d80_n, v3_zknn_d99, v3_zknn_d95, v3_zknn_d90, v3_zknn_d80,
v3_zglob_d90, v3_hot_excess, v3_zknn_hot, v3_white_excess, g3_axis_ratio, g3_through_long, g3_through_short,
g3_n_blobs_norm]`
`AUX_COLS_V3 = [v3_n_px, v3_p50, v3_d99, v3_d95, v3_d90, v3_d80, v3_hot_frac, v3_white_frac, v3_n_nb, v3_scale,
v3_thr, v3_zmax]` (never classifier inputs: absolute levels / counts are scene shortcuts; `v3_zmax` is redundant).
`LEGACY_COLS` = the columns of `thermal_v2.ir_module_features(gray, quads, mask)` of the same call listed above
(needed by the probeC guard rule, the `u_v2` fallback and the v1 VLM prompt; never classifier inputs).

`cache/thermal_v3_train_gt.parquet`: one row per train IR GT object and view: `key, stem, view, domain, gt_idx,
label, cause, group, fold, segment, n_modules` + all v3 / legacy columns (module set = the image's GT quads).
`cache/thermal_v3_test_ref.parquet`: one row per `scale_quads("test", stem)` quad of every test IR image: `key,
stem, domain, quad_idx, f_anom_obb_v1` + all v3 / legacy columns (module set = those quads). Label-free.
`cache/thermal_v3_ecdf.json`: `{"refs": {"IR_gray": {col: {"levels", "values", "n"}, "u3_mean": {...},
"u_v2_mean": {...}}, "IR_pseudo": {...}, "IR_pseudo_test": {...}}, "cols": ecdf_cols(), "score_cols": [...],
"level_cols": [...], "fallback": {"IR_gray": bool, "IR_pseudo": bool, "IR_pseudo_test": bool}}` — each ref built
with `thermal_v3.build_reference(df)` (`thermal_v2.build_ecdf`'s native 1451-level dicts, consumed by
`thermal_v2.ecdf_transform(x, ref[col])`) over ALL modules (label-free) of: train GT `orig` rows /
train GT `agc` rows / `thermal_v3_test_ref` rows of pseudo images. Why a test self-reference: v1's simulated
reference was mis-calibrated on real pseudo-colour (`u_zknn >= .98` on 0.1 % of pseudo modules vs 1.9 % on gray,
`v1_full_report.md` §2A.3); with a self-reference `u3 >= g_u` is a bounded share of the test modules by
construction. `fallback` is written by `validate` (section 5.5); `fallback["IR_pseudo_test"] = fallback["IR_pseudo"]`.

### 5.5 Stage-1 validation and gates (`s1v2_thermal.py --steps validate,vis`)

`MAIN_DIAG/thermal_v3_validation.{json,md}` per domain (orig, agc), overall, per group G01–G04 and for array images
(`n_modules >= 28`): AUROC and top-k (`validate.top_k`) recall of `v3_score` (= `u3_raw`), each `FEATURE_COLS_V3`
column, and (reference) `v2_score`, `v2_zknn`, `u_v2`, plus the final `u3`. Per score three ranking statistics
over the images with h >= 1 hotspots (ties pessimistic): `exact` = share of images whose h top-scored modules are
exactly the h hotspots (v1's "top-k": the 0.769 / 0.479 quoted in v2.yaml), `recall_at_k` = hotspots among the h
top-scored modules, `topk_recall` = hotspots among the `max(h, validate.top_k)` top-scored modules — the "top-k
recall" of the AUTO and target gates. Fraction of hotspot / panel modules with `v2_zknn == 0`;
the AGC calibration table; test-domain marginals (median of each feature on test gray / test pseudo from
`thermal_v3_test_ref` vs the train orig / agc reference); share of test pseudo modules with `u3 >= 0.95` under the
`IR_pseudo` and the `IR_pseudo_test` reference. `MAIN_DIAG/ir_detrend_validation.json`: per domain (train orig,
train agc, test gray, test pseudo) the distributions (P10/P50/P90) of `sigma_rel`, `s_norm`, `ch1_p999`, `ch2_p99`,
share of `scale_src == "mask"`, share of `sigma_px == sigma_max_px`, and the warm-zone block
`{mm_std_ratio_p50 (= median of mm_std_post / mm_std_pre), obb_hit_pct (= mean in-image percentile of the module
median gray of v1 candidates with f_anom_obb >= 0.5), detrend_effective: mm_std_ratio_p50 <= validate.warm_ratio_max}`
on test pseudo. `vis_detrend_vs_v1/{stem}.jpg`: for `stage1.vis_stems_test` + `vis_n_random` train stems (seeded;
a quarter hotspot array images, half hotspot images) one JPEG each: raw (train: GT hotspots outlined) | v1
`ir_thermal_norm` ch1 | detrend3 ch0 | ch1 | ch2 (train stems: plus the row AGC JPEG | AGC gray | ch0 | ch1 | ch2).

| gate (`stage1.validate`, `stage1.agc.accept`) | level | rule | on failure |
|---|---|---|---|
| AGC contrast | HARD | eval copies with `n_modules >= 28`: median `iqr_post` in `accept.iqr_array` [50, 65] | exit 3, tune `agc.iqr_target` |
| AGC saturation | HARD | all eval copies: mean `frac240` in `accept.frac240`, mean `frac250` in `accept.frac250` | exit 3, tune `agc.clip_frac` / `k2_max` |
| channel amplitude match | HARD | train agc copies with `n_modules >= 28`: median `ch1_p999` within `validate.amp_match_tol` (15 %) of the test-pseudo median AND median `ch2_p99` within the same tolerance of the median of their gray ORIGINALS (gain invariance) | exit 3, tune `detrend.s_norm_*` / `agc` |
| ch2 content | WARN | median `ch2_p99` of those copies within `amp_match_tol` of the test-pseudo median | reported: the top-hat P99 is set by the scene texture (measured: train arrays 30.4 on originals AND on copies, test-gray arrays 39.1, test pseudo 58.9), not by the gain, so no parameter of the simulation can or should close it |
| ch1 head-room | WARN | test pseudo median `ch1_p999 >= validate.ch1_p999_min` (200) | tune `detrend.rise_scale` |
| sigma | WARN | per domain, >= 90 % of `scale_src == "quads"` images have `sigma_rel` in `validate.sigma_rel_range` ([0.9, 1.1]) | reported |
| thermal_v3 vs v2 | AUTO | on the agc view: if top-k recall of `u3_raw` < top-k recall of `u_v2` − `validate.fallback_tol` (0.01; overall OR on G02) -> `fallback["IR_pseudo"] = true`; same test on the orig view for `IR_gray` | `u3 = max(u3_raw, u_v2)` in that reference |
| thermal_v3 targets | WARN | `validate.accept_auc_pseudo`, `validate.accept_topk_pseudo` | reported |
| warm zone | WARN | `detrend_effective` | reported in `v2_full_report.md`; see D16 — NO downstream rule assumes that ch1 removed the warm zone |

Measured (final parameters, 2026-11-19): AGC contrast 56.0; saturation 0.0601 / 0.0253; `ch1_p999` 190.3 vs 203.6
(6.6 %), `ch2_p99` 30.35 vs 30.35 on the originals; ch2 content 30.4 vs 58.9 (WARN); head-room 203.6; sigma 100 % in
range in the four domains; warm zone ratio 0.547 (`detrend_effective = true`); AGC copy `u3_raw` AUROC 0.988,
top-k recall 0.960, exact 0.921 (`v2_score` 0.984 / 0.969 / 0.881, `u_v2` 0.954 / 0.894 / 0.778); orig view 0.995 /
1.000 / 0.977 (`u_v2` 0.995 / 0.998 / 0.993); `fallback` false in the three references.

HARD gates are evaluated only when `stage1.validate.hard` (default true) and never in a `--limit` run; exit code 3
is not retried by the driver.
Stage 1 costs ≈ 12 min of CPU, so the calibration loop (`bash src/run_v2.sh --to 1`, read the two validation jsons,
adjust v2.yaml, `--only 1 --force`) is run by the integrator BEFORE the long GPU run is launched.

---------------------------------------------------------------------------------------------------------------------
## 6. Stage 2 — IR detectors (two rounds), candidates, corner consensus, pseudo-labels

### 6.1 Datasets (WP-C, `s2v2_data.py`)

CLI: `python src/s2v2_data.py --round {1,2} [--branches seg,obb,obbg] [--folds 0,..] [--workers 12] [--force]`. CPU.

```python
def extras_dir(round: int, fold: int) -> Path          # SCRATCH/yolo/IR_extras/r{round}/fold{k}
def dataset_dir(round: int, branch: str, fold: int) -> Path   # SCRATCH/yolo/IR_{branch}_r{round}/fold{k}
def data_yaml(round, branch, fold) -> Path
def ensure_extras(round: int, fold: int, workers: int = 12, force: bool = False, plan: dict | None = None) -> dict   # manifest
def build_dataset(round: int, branch: str, fold: int, workers: int = 12, force: bool = False,
                  force_extras: bool | None = None) -> Path      # force_extras defaults to force
def fold_plan(round: int, fold: int) -> dict           # plan_items on the real strict fold (+ hash, pl_rows, warnings)
def load_pl() -> tuple                                 # (images records, {stem: rows}) of V.PL_DIR; raises if absent
def branch_image(branch: str, gray: np.ndarray, mask: np.ndarray, scale: dict) -> np.ndarray
    # detrend3 (v2_preproc.ir_detrend3 with the ORIG image's scale = v2_preproc.load_scale(split, stem)) or
    # replicated gray
def blackout(img: np.ndarray, quads: list, dilate_px: float) -> np.ndarray   # zero every channel inside the quads
def plan_items(round, fold, train_stems, val_stems, anomaly_stems, groups, pl_images, cfg) -> dict   # pure
    # -> {train: [item], val: [item], counts: {kind: n}, agc_share, pseudo_share, n_train, n_val};
    # item = {name, kind, base, split, agc[, idx]}; `paste` items are SLOTS (swaps attached by ensure_extras from
    # the v1 plan; unfilled / unsuccessful slots are dropped); `cfg` = the whole v2 config; raises ValueError on
    # any train/val overlap or a pseudo-labelled stem that is a fold stem
```

Extras are generated ONCE per (round, fold) as gray images (`IR_extras/r{r}/fold{k}/gray/{name}.png` +
`manifest.json` with `records: [{name, kind, base, objects, info}]`) and rendered per branch with `branch_image`
into `IR_extras/r{r}/fold{k}/{detrend3,pure_gray}/{name}.png` (both input kinds are rendered in the same pass,
whatever `--branches`). Deterministic: planning `rng([seed, round, fold, KIND_ID])`, image `i` of a kind
`rng([seed, round, fold, KIND_ID, i])`, `KIND_ID = {agc_anom: 1, agc_extra: 2, paste: 3, pl: 4, pl_agc: 5}`
(so the round-2 twins of an image are a different AGC realisation than its round-1 twins). Images are written with
`V.imwrite` (channels `[ch0, ch1, ch2]` stored BGR, exactly like the Stage-1 caches; `branch_image` of an unmodified
gray is byte-identical to the cache). The paste plan is v1 `plan_extras` called with `aug_cfg` / `seed` patched to
the v2 values (no colormap extras, seed derived from `[seed, round]`) and `reasonbank.cause_of_reason` patched to
the bank-only `cluster_of_sentence(..., allow_live=False)` (R10) for the duration of the call.
Resumability: `manifest.json["hash"]` / `DONE.json["hash"]` cover the config (`stage2.aug`, `stage1.agc`,
`stage1.detrend`, seed), the fold-train list and, in round 2, the CONTENT hash of the two `V.PL_DIR` tables (`summary.json` must exist but is
not hashed: its timestamp would invalidate the datasets on every identical re-run of `S2_pseudo`); a
manifest / dataset whose hash differs is rebuilt instead of reused. Sheets of `aug.vis_per_kind` extras per kind go to
`diagnostics/stage2_v2_aug_vis/`.

Train items of fold k (val = fold-val originals only, labels from GT, images = symlinks to
`V.ir_path(detrend3|pure_gray, "train", stem)`):

| kind | count | image |
|---|---|---|
| `orig` | every fold-train stem | cached `detrend3` / `pure_gray` |
| `agc_anom` | every fold-train stem with a hotspot (this replaces v1's plain oversample duplicate; `anomaly_oversample - 1` twins each) | `agc_sim(gray, mask, rng, p_clip=aug.twin_p_clip)` -> `branch_image` |
| `agc_extra` | `aug.agc_extra_imgs` fold-train stems without hotspot, sampled without replacement with weight 3 for `NORMAL_GROUPS` (G05–G12), 1 otherwise | same |
| `paste` | `aug.hotspot_paste_imgs` (v1 `plan_extras` paste tasks + `module_swap` on gray) | with prob `aug.paste_agc_p` `agc_sim`, then `branch_image` |
| `pl` (round 2 only) | every row of `pseudo_labels_ir/images.parquet` with `used_det` and (`crossfit`: `pl_fold != k`); images with `n_hardneg > 0` are listed `pseudo.hardneg_repeat` times | test `detrend3` / `pure_gray` with every `amb` module blacked out (`blackout(img, amb quads, pseudo.amb_dilate_px)`; rendered once into `IR_extras/r2/pl/{detrend3,pure_gray}/{stem}.png`, shared by all folds; images without `amb` are symlinks to the cache); labels = that image's `pseudo_labels_ir` rows with `pl_kind != 'amb'` (`solar_panel` / `hotspot` quads) |
| `pl_agc` (round 2 only) | each `pl` image of domain IR_gray with prob `aug.pl_gray_agc_p` | `agc_sim` of the test gray -> `branch_image` -> `blackout` |

Blacked-out modules look like the black background every image of this dataset already has, so an unlabeled
`amb` module is neither a positive nor a "background" negative for the detector.
Expected fold-0 size: round 1 = 832 + 371 + 320 + 120 = 1643 images (45.8 % AGC, see D17; the other folds 1587–1643, 42.9–45.2 %), round 2 ≈ +260–730 (the budget of section 10 assumes x1.45 of the v1 set).
Labels: v1 `label_lines(objs, "IR", arch)`. Item names: `{stem}`, `{stem}__agc` (`{stem}__agc{j}`, j >= 2, for the
further twins when `anomaly_oversample > 2`), `{stem}__agcx`, `paste_{i:04d}`,
`pl__{stem}`, `pl__{stem}__r{j}`, `pl__{stem}__agc`. `DONE.json` records counts per kind (`kinds`), the AGC share
(`agc_share`; `pseudo_share` adds the real pseudo-colour `pl` images) and `hash`. `blackout` rasterises the quads like
the v1 paste region (`fillPoly`, 1/16 px) and grows them by a Euclidean `dilate_px`; the shared `pl` images are the
cached test images with the `amb` quads zeroed (`IR_extras/r2/pl/manifest.json` keeps their label objects).
An empty pseudo-label set must not fail round 2 (dataset = round-1 composition, WARN).

### 6.2 Train / infer (WP-C, `s2v2_detect.py`)

CLI: `python src/s2v2_detect.py --round {1,2} [--branch {seg,obb,obbg}] --folds k[,k] --steps
data,train,infer_oof,infer_agc,infer_test,merge [--force] [--epochs N] [--stop-after N] [--workers N]`
(`merge` needs no `--branch`).

```python
def ckpt_dir(round: int, branch: str, fold: int) -> Path
    # r1: CKPT/det_ir_detrend_r1/{seg|obb}/fold{k}, CKPT/det_ir_puregray_r1/obbg/fold{k}
    # r2: CKPT/det_ir_selftrain_r2/{branch}/fold{k}
def run_dir(round, branch, fold) -> Path                 # SCRATCH/runs/det_ir_{branch}_r{round}/fold{k}
def part_path(which: str, round: int, branch: str, fold: int, view: str = "orig") -> Path
    # (OOF|TEST)/parts/det_raw_polys/IR_{branch}_r{round}_f{k}[_agc].parquet
def v2_train_args(round: int, branch: str, fold: int, data_yaml: Path, epochs: int) -> dict
def train(round, branch, fold, args) -> dict             # train_info
def infer(round, branch, fold, which: str, view: str, args) -> Path
def merge_parts(which: str, round: int = 2) -> Path      # fork of v1 merge_parts over the round's IR parts (both views)
```

* **`v2_train_args`** (v1 `train_args` cannot be used as is: it takes `project/name` from v1
  `run_dir("IR", arch, fold)` and `imgsz/batch/workers/cache/close_mosaic/epochs` from v1.yaml `stage2.models.ir_*`,
  so `obb` and `obbg`, and round 1 and round 2, would share ONE Ultralytics run directory with `exist_ok=True`, and
  `_run_complete` / the `last.pt` resume would mistake one for the other):
  `b = cfg.stage2.branches[branch]; a = stage2_detect.train_args("IR", b["arch"], fold, data_yaml, epochs)`, then
  ALWAYS overwrite `data, epochs, imgsz = b.imgsz, batch = b.batch, workers = b.workers, cache = b.cache,
  close_mosaic, project = str(run_dir(round, branch, fold).parent), name = run_dir(round, branch, fold).name,
  seed = cfg.seed + fold, patience = max(epochs, 100)`, then `a.update(cfg.stage2.r{round}.overrides)` and, for
  round-2 fine-tuning, `a.update(cfg.stage2.r2.finetune)`; finally force `hsv_h = hsv_s = hsv_v = bgr = 0`. The
  augmentation defaults of v1 (fliplr/flipud .5, mosaic 1, scale .3, translate .1) are kept. The resume logic
  (skip on DONE + `best.pt`; finalize if `run_complete(run_dir, epochs)` — the highest `epoch` of results.csv,
  not v1's row count: a run killed between the csv row and `last.pt` repeats that epoch and leaves a duplicate
  row; resume from `run_dir/weights/last.pt`; else fresh; a forced / redone training removes the old DONE flag
  first, and a skipped model whose `data_hash` differs from the current dataset logs a WARNING) is forked and only ever looks at the v2 `run_dir(round, branch, fold)`. Finalize / resume additionally
  require `run_dir/v2_run.json` (written at the fresh start: data.yaml, dataset hash, epochs, imgsz, batch,
  close_mosaic, seed, init weights + their size / mtime) to equal the current values; otherwise the run directory is
  deleted and training starts fresh. `v2_train_args(..., epochs=None)` takes the schedule's epochs; an override that
  changes `project` / `name` raises. `mode: scratch` uses `stage2.r1.close_mosaic[branch]`.
* Round 1: pretrained `MODELS/<weights>`, `epochs = stage2.r1.epochs[branch]`,
  `close_mosaic = stage2.r1.close_mosaic[branch]`.
* Round 2, `mode: finetune`: init from `ckpt_dir(1, branch, fold)/best.pt` (same strict fold, so fold-val images
  are still unseen), `epochs = stage2.r2.epochs[branch]`, `stage2.r2.finetune` optimizer overrides (they must keep
  `warmup_bias_lr: 0.0`: with an explicit `optimizer` Ultralytics does not zero it, and its default 0.1 starts
  the bias groups of the converged round-1 model at 500 x `lr0`),
  `close_mosaic = stage2.r2.close_mosaic`. `mode: scratch`: as round 1 on the round-2 dataset.
  **Round-2 skip**: if `pseudo_labels_ir/summary.json["r2_skip"]` is true (section 6.4), `train` does not train:
  `ckpt_dir(2, ...)/best.pt` becomes a symlink to the round-1 `best.pt`, `train_info.json = {"skipped": true,
  "reason": ...}`, the DONE flag is written (≈ 3 h saved); round-2 inference still runs (it adds the agc view).
  The link step is filesystem-only (no GPU lock, no torch). A finished round-2 model whose `train_info.skipped`
  disagrees with the current `r2_skip` is redone (link <-> training); a later training replaces the link itself and
  never writes through it. A missing `summary.json` is an error in round 2.
* Flags: `LOGS/STAGE_2_IR_{branch}_r{round}_f{k}.DONE` (train) and `..._f{k}_{oof,agc,test}.DONE` (inference parts;
  each records `weights_sig`, and a part whose checkpoint changed is recomputed). `best.pt` = `last.pt`
  (`ckpt_select: last`).
* Inference reads `cv2.imread(V.ir_path(V.view_kind(<input kind>, view), split, stem))`; `infer_oof` = fold-val stems
  `orig`; `infer_agc` = fold-val stems `agc`; `infer_test` = `V.test_stems()`. TTA none + hflip, multi-label NMS,
  `conf_raw`, seg post-processing exactly as v1 — except the NMS wrapper: `nms_settings` also passes
  `max_time_img = 60` s. Ultralytics aborts the NMS of a batch after `2 + 0.05 * batch` s and returns NO detection
  for the images not reached; the first rotated NMS of a process is slow, so with the v1 wrapper the first batch of
  every obb inference lost the `none`-TTA detections of 15 of 16 images (v1 logs `S2_oof_{EO,IR}_obb_f{1..4}`:
  `NMS time limit 2.800s exceeded`; the inherited v1 EO OOF raw polygons keep that defect).

`det_raw_polys` part schema = v1 `RAW_COLS` + `branch` (str: seg|obb|obbg), `round` (int), `view` (str). `arch` =
`seg|obb`, `mod = "IR"`, `fold` = model fold. Merged tables (step `S2_r2_merge`): `oof/det_raw_polys.parquet`,
`test_preds/det_raw_polys.parquet` hold the ROUND-2 IR rows only, both views (EO raw polys stay in `inherited/`).
Round-1 parts are not merged (by the driver; `merge_parts(which, 1)` would write `{oof,test_preds}/r1/
det_raw_polys.parquet`). `merge_parts` needs EVERY part of `V.run_folds()` x 3 branches (x 2 views for OOF round 2):
a missing part raises `FileNotFoundError`, a part whose `branch / round / fold / view` columns (or, for OOF, strict
fold of its stems) contradict its file name raises `ValueError`; the CLI refuses `--steps merge` with a fold subset.
Helpers: `part_name`, `parse_part(name) -> {branch, round, fold, view}` (`PART_RE`), `expected_parts(which, round)`,
`write_part(df, path)` (typed schema also for 0 rows), `infer_stage`, `merged_path`. Without `--steps` the CLI runs
`data,train,infer_oof[,infer_agc in round 2],infer_test`.

### 6.3 Candidates and corner consensus (WP-D)

`v2_corner.py`:

```python
def consensus(aligned: np.ndarray, conf: np.ndarray, src: np.ndarray, branch: np.ndarray, ref: np.ndarray,
              p: dict) -> tuple[np.ndarray, dict]
    """aligned (N,4,2) member quads already cyclically aligned to ref (v1 align_to), conf (N,), src (N,) int source
    id, branch (N,) str, ref (4,2) = v1 online fused quad. -> (quad (4,2) ordered with C.order_quad, info
    {n_src, n_trim, used_ref: bool, corner_mad_px})."""
def edge_refine(quad: np.ndarray, img_gray: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]
    """-> (quad', shifts (4,) px, positive = outward)."""
def corner_metrics(pred_quad, gt_quad) -> dict   # {corner_px, corner_px_max, area_ratio, iou, r}
def load_params(mod: str) -> dict                # CKPT/corner_refiner/consensus_{MOD}.json or cfg.stage2.corner
```

**Consensus algorithm** (params `stage2.corner`):
1. Drop members that are non-finite or have `poly_area < candidates.min_member_area`.
2. `rep_per_source`: per source id keep the row with the highest conf (multi-label NMS emits the same quad twice).
3. `w_i = conf_i ** weight_pow * arch_w[branch_i]`. `n` = remaining members.
4. For each corner `j`: `m_j` = component-wise weighted median of `aligned[:, j]`; `d_i = ||aligned[i, j] - m_j||`;
   `tau_j = max(1.4826 * weighted_median(d), tau_floor_rel * sqrt(area(ref)), tau_floor_px)`;
   keep `K_j = {i: d_i <= trim_k * tau_j}`; if the dropped weight share exceeds `trim_max_frac`, re-admit the nearest
   dropped members until it does not; if `n < min_n_trim` or `trim_k == inf`, `K_j` = all.
   `corner_j = sum_{i in K_j} w_i * aligned[i, j] / sum_{i in K_j} w_i`.
5. `Q = C.order_quad(corners)`. If `Q` is not a valid convex polygon with area >= 1 or `IoU(Q, ref) < min_iou_ref`,
   `Q = ref` (`used_ref = True`).

**Edge refinement** (`stage2.edge_refine`, section-3 strategy 5 "seam-gradient fine-tuning"): for each edge with
length >= `min_side_px`, outward unit normal `n`, sample points `p_s` along the edge excluding `end_trim` at both
ends (`max(8, len/2)` points). For shift `t` in `[-max_px, max_px]` step `step_px`:
`Resp(t) = mean_s[E(p_s + (t - inner_px) n) - E(p_s + (t + outer_px) n)]` (bilinear; `E` = image gray: IR = the
view's gray, EO = BT.601 luma of the raw image). `t* = argmax(Resp(t) - lambda_px * |t|)`; accepted only if
`Resp(t*) - Resp(0) >= min_gain`, else 0. The new corners are the intersections of the shifted edge lines; if the
result is invalid or its IoU with the input is < 0.8, the input is kept.

`s2v2_candidates.py` CLI: `python src/s2v2_candidates.py --round {1,2} [--mods EO,IR] [--which oof,test]
[--views orig,agc] [--steps study,fuse,report] [--workers N] [--force] [--selftest]`.
Resumable: every (which, mod, view) is fused into a part `{oof,test_preds}/parts/candidates/r{round}_{MOD}_{view}
.parquet` + `.json` holding a signature (source files, parameters, image list, held-out map, code version); an
up-to-date part / study is reused, `--force` recomputes. `fuse` then merges the parts of the round into the table
(a table that is not older than its parts is NOT rewritten: Stage 3 keys its own resume on that file's size / mtime)
and exits 1 when a part of the round is missing or stale (round 1: IR orig; round 2: EO orig, IR orig, OOF IR agc),
and raises when any raw-polygon part of a fold model is missing. Rebuilding a round-2 part / the study / the
pseudo-labels deletes an existing `STAGE_2.DONE` first.

```python
def available_sources(which: str, mod: str, round: int, view: str) -> list[tuple[int, str, Path]]   # (fold, branch, path)
def build_jobs(which, mod, round, view, corner=None, edge=None, keys=None, with_gt=None) -> list
def process_image(job) -> list[dict]
def fuse_table(which, mod, round, view, workers, corner=None, edge=None) -> pd.DataFrame   # writes nothing
def study(mod: str, workers: int, force: bool = False) -> dict   # writes CKPT/corner_refiner/consensus_{MOD}.json
def clean_module_proxy(which: str, mod: str, view: str = "orig", df=None, workers=None) -> dict   # label-free
                                                          # geometry proxy (below); df=None -> the written table
def eo_refuse_image(rows, v1_cands, cfg, img_gray=None, corner=None) -> (df, fallback: bool)
def decide_geometry(gain_consensus, oof_tab, proxy, cfg_corner, edge_enabled) -> dict   # pure: geom_allowed, ...
```

* **IR**: sources = (fold, branch, tta): OOF 6 per image (its strict-fold model), test 30. Rows with
  `conf < min_score` are dropped FIRST, then membership = v1 `fuse(quads, conf, fuse_iou)`; geometry = `consensus`;
  then `edge_refine`. Clusters are ordered by `f_conf_max` desc -> `cand_id` (v1 rule). Features as v1 `_fold_feats`
  generalised to three branches (per fold model, then averaged with the v1 `_MEAN_ALL` / `_MEAN_PRESENT` rules).
  `fold = V.fold_of()[stem]` (OOF) / -1 (test), `fold_src = "strict"`.
* **EO**: inherited, reproduced EXACTLY as v1 `process_image` did (`stage2_candidates.py:284-292`), which differs
  from the IR rule above:
  1. Rows = `inherited/v1_eo_det_oof/{oof,test}_det_raw_polys.parquet` filtered to `mod == "EO"`, in FILE ORDER
     (v1 `fuse` uses a stable argsort, so ties depend on the input order; the merged table has obb rows before seg
     rows — concatenating parts in another order changes 2 of 3451 clusters). Sources as v1 `build_jobs`: OOF uses
     only the rows of the image's v1 fold model, `fold == V.v1_fold_of()[stem]` (NOT the strict fold — `C.fold_of`
     is patched in a v2 process, so v1 `build_jobs` must not be called); test uses all 5 folds.
  2. `fuse` over ALL rows (no `min_score` pre-filter; `conf_raw` is 0.01), THEN drop every cluster with
     `conf[members].max() < min_score` (0.02).
  3. Assert the number of remaining clusters equals the number of v1 candidates of the image, and match clusters
     to v1 candidates by IoU >= 0.9 between `C.order_quad(fused[k])` and the v1 `poly` (one-to-one).
  4. Matched image: every v1 column is copied VERBATIM (`cand_id`, all `f_*`, `area`, `aspect`, `rel_area`,
     `mask_frac`, `corner_std`, OOF `gt_idx / gt_iou / gt_label / gt_cause` — i.e. still measured on the v1 quad);
     `poly_mean` = v1 `poly`; `poly` = `consensus(...)`; `poly_er` = `edge_refine(poly)`; `f_*_obbg = 0.0`;
     `fold = V.v1_fold_of()[stem]` (OOF) / -1, `fold_src = "v1"`.
  5. Any mismatch in an image -> the whole image keeps `poly = poly_er = poly_mean` (`geom_fallback = True`).
     The share of `geom_fallback` EO images must be <= `candidates.eo_fallback_max` (1 %): above it `fuse` exits 1
     (measured with the exact rule: 0 of 120 images). EO `cand_id`s therefore join to every inherited v1 EO table.
* **Held-out scoring** (`pseudo.heldout_scoring`, round 2, test images with `used_det` or classifier pseudo-labels):
  geometry (membership, consensus) uses all 30 sources, but the anomaly features (`f_anom_*`, `f_max_anom`,
  `f_anom_mean`, `f_anom_ratio`) are computed from the fold model `g = pl_fold(stem)` only (the one model that did
  not train on the image). `pl_heldout = True` on those rows. Not applied (all fold models, `pl_heldout = False`)
  when `summary.json["r2_skip"]` is true (no detector trained on a test image) or when the fold model `g` is not
  among the image's sources (smoke: `smoke_folds` is a subset). `f_det_n` is held-out as well.
* **Study** (`--steps study`, round 2, OOF `orig`): for each grid point of `stage2.corner.study`, mean
  `r = IoU(Q, g) * |g ∩ Q| / |g|` over candidates with `gt_iou >= 0.5`; the defaults are replaced only if the best
  point gains >= `study.min_gain`.
* **OOF/test source-count gap and the label-free proxy.** OOF clusters have 4 (EO) / 6 (IR) sources, test clusters
  20 / 30, so the trimming behaviour tuned on OOF is not the one applied on test (with `trim_max_frac = 0.4`, 4
  members lose at most 1). `clean_module_proxy` measures geometry WITHOUT labels on both: for every candidate that
  alone covers one mask component (>= 95 % of its mask pixels on one component, covering >= 0.9 of it, other
  candidates with `f_vote >= 0.5` covering <= 0.03 of it), `ref = C.quad_from_mask(component)`; report, for
  `poly_mean`, `poly`, `poly_er`: mean IoU with `ref`, mean `corner_px` to `ref`, plus P1 / P5 / P50 of
  `IoU(poly, poly_mean)` and the share of clusters with `n_trim > 0`.
  Decision written to `consensus_{MOD}.json["geom_allowed"]` (subset of `["mean", "consensus", "edge"]`, `mean`
  always allowed) and `["geom_src"]` (the default the decision engine starts from):
  `consensus` is allowed iff (a) the OOF study gain of the chosen params over `poly_mean` is >= `study.min_gain`
  AND (b) on TEST the proxy IoU of `poly` is not below that of `poly_mean` by more than `corner.proxy_tol` AND
  (c) test P5 of `IoU(poly, poly_mean)` >= OOF P5 − `corner.p5_drop_max` (0.02). `edge` is allowed iff `consensus`
  is and conditions (a)–(b) hold for `poly_er`. `geom_src` = the best allowed source by OOF mean `r`. When the OOF
  and the test proxy disagree on the direction (one says better than `poly_mean`, the other worse) a WARN
  `geom_direction_mismatch` is recorded. EO: Stage 5 uses `geom_src` as is (not searched); IR: Stage 5 searches
  `geom_src` within `geom_allowed`. The `study` step runs the fusion in memory (OOF grid first, then the proxy
  on OOF and test with the chosen params); `fuse` afterwards writes the tables with those params.
  `consensus_{MOD}.json` = `{params, grid: [...], mean_r_default, mean_r_best, mean_r_v1_mean, corner_px_default,
  corner_px_best, n, proxy: {oof: {...}, test: {...}}, geom_allowed, geom_src, warnings}` (+ `signature`,
  `defaults_replaced`, `corner_px_v1_mean`, `oof_table` = per-geometry `mean_r / mean_iou / corner_px / area_ratio`,
  `decision` = the measured terms of (a)–(c), `edge`, `eo_fallback`). JSON has no infinity: `params.trim_k` is the
  string `"inf"` when trimming is off — read the parameters only through `v2_corner.load_params(mod)`. The two
  tables the study builds are kept as the `orig` fuse parts, so `S2_cands` only adds the OOF `agc` part.
  Measured on a dry run (real inherited EO sources; IR = the v1 IR detectors relabelled as three branches, 2026-11-22):
  EO consensus mean r 0.9450 -> 0.9475, `corner_px` 1.84 -> 1.79, test proxy IoU +0.0027 -> allowed; IR consensus
  mean r 0.9293 -> 0.9326 but `corner_px` 1.12 -> 1.28 (the gain comes from slightly larger quads); `poly_er`
  LOSES 0.022 (EO) / 0.025 (IR) mean r (`area_ratio` 1.02 -> 1.07: with `inner_px 2.0 / outer_px 0.5` the response
  peaks ≈ 0.75 px outside a blurred edge; symmetric variants 0.5–1.5 px lose 0.013–0.07 too), so `edge` is expected
  to be excluded from `geom_allowed` in both modalities and `poly_er` to stay a diagnostic column.

#### Schema: `oof/candidates.parquet`, `test_preds/candidates.parquet` (final, round 2 + EO) and `{oof,test_preds}/r1/candidates.parquet` (round 1, IR only)

| col | type | note |
|---|---|---|
| key, split, mod, stem | str | |
| view, domain | str | section 3 |
| cand_id | int64 | unique within (key, view); EO = v1 cand_id |
| fold, fold_src | int64, str | fold of the model(s) behind an OOF row (test: -1); `strict` (IR) or `v1` (EO) |
| poly | str | corner-consensus quad |
| poly_mean | str | v1 geometry: conf-weighted online mean (`fuse` output; EO = v1 `poly`) |
| poly_er | str | edge-refined consensus quad (= `poly` when `edge_refine.enable` is false) |
| er_shift | float | mean \|shift\| of the 4 edges (px) |
| geom_fallback | bool | IR: consensus fell back to the reference quad; EO: the image's re-fusion did not reproduce v1 (an EO row whose own consensus fell back keeps the v1 `poly` string, flag false) |
| n_src, n_src_total | int | IR OOF total 6, IR test 30, EO as v1 (4 / 20) |
| f_vote, f_vote_fold, f_fold_frac | float | as v1 |
| f_panel_seg, f_panel_obb, f_panel_obbg | float | per-branch panel support (v1 definition per branch); EO `f_panel_obbg` = 0.0 |
| f_anom_seg, f_anom_obb, f_anom_obbg | float | per-branch anomaly support; EO `f_anom_obbg` = 0.0 |
| f_src_seg, f_src_obb, f_src_obbg | float | |
| f_max_panel, f_max_anom | float | max conf over the sources of one fold model (all branches), mean over models |
| f_det_n | float | mean over fold models of #branches whose per-branch anomaly support >= 0.25 (0..3; EO: seg / obb, 0..2, recomputed from the inherited raw polygons; fallback images: from the fold-averaged v1 `f_anom_*`) |
| f_arch_iou, f_gray_iou | float | IoU of seg-only vs obb-only fused quad; of obbg-only vs (seg+obb) fused quad (NaN when a side is absent) |
| area, aspect, rel_area, mask_frac, corner_std, f_conf_max, f_panel_mean, f_anom_mean, f_anom_ratio, f_mean_iou, f_overlap_max, f_cover_hi, f_conf_rank | float | IR: as v1, computed on `poly` — except the disagreement features `corner_std`, `f_mean_iou`, `f_arch_iou`, `f_gray_iou`, whose reference quad is the fold model's conf-weighted MEAN quad (v1 rule; OOF: `poly_mean`), the same reference on OOF and test; EO: v1 values verbatim (computed on `poly_mean`) |
| f_n_raw, f_n_cand_img | int64 | as v1 (raw polygons of the cluster; candidates of the image) |
| corner_mad_px, n_trim | float, int | consensus diagnostics |
| pl_heldout | bool | test rows scored with the held-out fold model only |
| round | int | 1 or 2 (EO: 0) |
| **OOF only:** gt_idx, gt_iou, gt_label, gt_cause | | IR: as v1 (computed on `poly`), for both views; EO: v1 values verbatim |

`diagnostics/stage2_v2_report.json`: per round / branch / fold val metrics (`results_summary`), GT recall per domain
view (orig, agc) and class at IoU 0.5, hotspot candidates per image per domain on test, R1 vs R2 comparison
(or `r2_skipped`), corner study, the OOF-vs-test proxy tables and `geom_allowed` per mod, EO `geom_fallback` image
share, per-corner metrics (`corner_px`, `area_ratio`) for `poly_mean` / `poly` / `poly_er` per mod.
`STAGE_2.DONE` is written by `--steps report` of round 2 when all parts exist AND are consistent: a candidates part
whose signature no longer matches its inputs, or a merged table older than one of its parts (study / fuse redone
afterwards), makes the report exit 1 without the flag (`stale_outputs()`).

### 6.4 Pseudo-labels (WP-D, `s2v2_pseudo.py`)

CLI: `python src/s2v2_pseudo.py [--force] [--workers N]`. CPU, ~3 min (measured 8 s on 696 images). Resumable:
skipped when `summary.json["signature"]` (candidates table, ECDF file, v0 / probeB files, `stage2.pseudo`,
`stage1.thermal_v3`, test image list) is unchanged; `summary.json` is deleted first and written last. Inputs: `test_preds/r1/candidates.parquet`
(IR, view orig), `thermal_v3.features_for_set` on the base set of each test image, `inherited/v0_official_sub.json`,
`inherited/v1_subs/probeB.json`, masks. Only test images are touched. All thresholds: `stage2.pseudo`.

Per test IR image:
1. Module set `K` = v1 `stage3_v2.base_set` of the round-1 candidates with `min_vote = 0.5`, `min_fold_frac = 0.5`,
   `min_mask_frac = ready.min_mask_frac`, NMS IoU 0.3. v3 features + `ecdf_levels(domain, "test")` are computed on
   `K`. `det = max(f_anom_seg, f_anom_obb, f_anom_obbg)`; `v0_hit` = a v0 hotspot with IoU >= 0.5; `probeb_hit` =
   a probeB hotspot with IoU >= `neg.probeb_iou`.
2. **Ready** iff `IoU(union(K), mask) >= ready.mask_iou` AND `mean(f_vote over K) >= ready.mean_vote` AND
   `min(f_vote over K) >= ready.min_vote` AND no candidate outside `K` with `f_vote` in `ready.amb_vote`,
   `mask_frac >= 0.5` and IoU < 0.3 with every member of `K`.
3. Module kinds (first match):
   * `pos`: `f_anom_obb >= pos.t_obb` AND `f_anom_seg >= pos.t_seg` AND `f_anom_obbg >= pos.t_gray` (the three
     PLAN gates: detrend localisers, pure-gray localiser, ...) AND `v0_hit` when `pos.require_v0[domain]` (v0
     cross-check: required on IR_pseudo, recorded only on IR_gray, see D18) AND heat: rank of `v3_score` in the
     image (`v3_rank`, 1 = hottest, ties share the best rank) `<= max(pos.rank_max, ceil(pos.rank_rel * |K|))` AND `v3_zmax >= pos.z_min` AND
     `v3_d95_n >= pos.d95n_min`. (The first draft required `v3_zknn_d90 >= 4`, which excludes 52 % of the G02
     train hotspots and 80 % of them after AGC; `v3_zmax` uses the d99 / d95 tails.)
   * `hardneg`: domain IR_pseudo AND `probeb_hit` AND `det <= neg.t_det_max` AND `v3_zmax <= neg.z_max` AND
     `v3_zknn_d90 <= neg.z_max` AND `v3_hot_excess <= neg.hot_excess_max` AND `v3_d99_n <=` the median `v3_d99_n`
     of `K` AND `u3 < amb.u_min` (no heat evidence at any quantile: a module in the top `1 - amb.u_min` of the
     reference is `amb`, never a hard negative).
   * `amb`: not `pos` and (`det >= amb.t_det` OR `u3 >= amb.u_min` OR `v3_zknn_d99 >= amb.z99_min`). Covers both
     "the detectors fire but the consensus is incomplete" and "the detectors are silent but the module is hot" —
     without the heat clause the `panel` class would absorb exactly the hot modules the v2 detectors still miss.
   * `panel`: everything else.
4. `used_det` (image usable as detector training data) iff ready AND `n_amb / |K| <= amb.max_frac`. An `amb`
   module does NOT void the image (on pseudo-colour images ≈ 18 candidates per image carry some detector signal, so
   that rule would leave almost no pseudo image): it is blacked out in the training image and gets no label
   (section 6.1). Labels: `hotspot` for `pos`, `solar_panel` for `panel` and `hardneg`. Selection under
   `max_images` / `max_images_domain`, priority = lexicographic (`n_pos_v0` desc, `n_pos` desc, `n_hardneg` desc,
   mean `f_vote` desc), where `n_pos_v0` = number of `pos` modules with `v0_hit`.
5. Classifier pseudo-labels (Stage 3) are row-level and independent of `used_det`: every `pos` and `hardneg`
   module of any test image.
6. `pl_fold = V.pl_fold(stem)`.
7. **Round-2 switch**: `summary.json["r2_skip"] = (number of IR_pseudo images with used_det) < pseudo.min_images_pseudo`
   (40). When true, round 2 keeps the round-1 detector weights (section 6.2): a fine-tune that barely sees the
   pseudo-colour domain cannot fix the domain gap and is not worth ≈ 3 h.

All three files and `vis/` live in `V.PL_DIR` (= `V.V2/cache/pseudo_labels_ir`, section 1.1: the run's own tree, so
a smoke run never overwrites the pseudo-labels of the full run); every reader (WP-C, WP-D, WP-E, WP-H) uses `V.PL_DIR`.
`cache/pseudo_labels_ir/pseudo_labels_ir.parquet` (one row per module of `K` of every READY image, plus every
`pos` / `hardneg` module of non-ready images):
`key, stem, domain, pl_fold, cand_id_r1, poly, label, pl_kind (panel|pos|hardneg|amb), image_ready, used_det, v0_hit,
probeb_hit, f_vote, f_anom_seg, f_anom_obb, f_anom_obbg, u3, v3_score, v3_rank, v3_zmax, v3_zknn_d99, v3_zknn_d90,
v3_d95_n, v3_d99_n, v3_hot_excess` (`label` is null for `amb`).
`images.parquet` (one row per test IR image of the run, also those without candidates): `key, stem, domain, pl_fold,
ready, used_det, n_modules, n_pos, n_pos_v0, n_hardneg, n_amb, cover_iou, mean_vote, priority` (`priority` = 0-based
rank among the eligible images, -1 otherwise) + `eligible` (ready AND amb share <= `amb.max_frac`), `amb_frac`,
`n_cands`, `n_pos_v0_required`, `n_pos_v0_ignored` (n_pos with the v0 requirement forced on / off). `summary.json`: counts per domain / kind, ready rates, `used_det` images per
domain (`used_det_images`), `n_pos` per domain with and without the v0 requirement (`n_pos_by_domain`), thresholds,
`r2_skip`, `signature`, `warnings` (WARN when `n_pos < min_pos_warn`, no `used_det` image, `r2_skip`).
Dry run on the v1 round-0 detectors (obbg := obb; NOT the v2 detectors): ready 282 / 496 gray and 80 / 200
pseudo images (pseudo median `cover_iou` 0.969 sits ON `ready.mask_iou` 0.97), `used_det` 160 + 53, `n_pos` 39 + 29
— `min_images_pseudo` 40 is close: check `summary.json` after `S2_pseudo` before trusting round 2. `vis/`: `vis_n` overlays (pos red, hardneg blue, panel green, amb grey).

---------------------------------------------------------------------------------------------------------------------
## 7. Stage 3 — IR module classifier v3 (WP-E)

EO is NOT retrained: EO rows are copied from `inherited/v1_eo_cls_ckpts/*` (section 7.5).

### 7.1 `s3v2_common.py`

```python
def s3() -> dict                                  # V.cfg()["stage3"] deep-merged over the v1 `S3_DEFAULTS` values
                                                  # of the keys v2.yaml does not list (losses, widths, `jitter.{frac,
                                                  # scale}`, `aug.{p_flip, p_rot90}`, `workers`, `hardneg_det_conf`,
                                                  # `val_max_normals` 3000, `tab_hgb.threads` 8)
CH = {"gray": 2, "rise": 1, "blob": 0}            # channel index inside V.load_ir("detrend3", ...) (section 5.2)
CTX_DEF_V3: list[tuple]                           # below
CTX_COLS_V3, FEAT_COLS_V3 (= thermal_v3.FEATURE_COLS_V3), TAB_COLS_V3 (= CTX + FEAT, 9 + 16 = 25 cols), TAB_TF_V3
def module_stats_v3(core: np.ndarray) -> dict     # stats of one rectified crop (S x S x 3, stored channel order)
def ckpt_dir(arch: str, fold: int) -> Path        # CKPT/cls_ir_v3/{arch}/fold{k}
def crop_paths(set_name: str) -> dict             # SCRATCH/crops/{set}_IR.{npy,parquet,json,v3.parquet,v3.json}
def load_crop_table(set_name: str) -> pd.DataFrame
```

`module_stats_v3` (in-mask pixels of the crop core; `gray` = ch0-aligned gray / 255, `rise` = (ch1 - 128) / 127,
`blob` = ch2 / 255): `fg_frac, g_mean, g_std, g_p95, dr_p95, dr_max, blob_frac (= mean(blob > 0.25)), blob_max,
blob_elong` (elongation of the `blob > 0.25` region, 1.0 when empty).

`CTX_DEF_V3` (kind as v1: `abs` = stat, `diff` = stat − image median over the module set, `ratio` = (stat + eps) /
(median + eps)): `ctx_fg_frac abs`, `ctx_g_mean_d diff g_mean`, `ctx_g_std_r ratio g_std`, `ctx_g_p95_d diff g_p95`,
`ctx_dr_p95_d diff dr_p95`, `ctx_dr_max_d diff dr_max`, `ctx_blob_frac_d diff blob_frac`, `ctx_blob_max_d diff
blob_max`, `ctx_blob_elong abs`. REMOVED vs v1 (scene shortcuts): `ctx_rel_area`, `ctx_aspect`, `ctx_g_mean`,
`ctx_rise_max`, `ctx_hot_frac`, `ctx_hotl_frac`, everything read from the global-median channel, `low_res_flag`,
`v2_dself`, `v2_sat_frac`, all `v2_peak`-based z's. `TAB_TF_V3`: 1 (log) for `ctx_g_std_r`, `ctx_blob_elong`,
`g3_axis_ratio`; 2 (signed log1p) for `thermal_v3.SLOG_COLS_V3`; else 0.

### 7.2 Crops (`s3v2_crops.py`, CPU)

CLI: `python src/s3v2_crops.py [--steps gt,oof,test,v3] [--folds ..] [--workers N] [--force]`.
Geometry: S = 256, pad = 16, P = 288 (v1 `rectify_padded`). Pixels: `V.load_ir(view_kind("detrend3", view))`.
v3 features: `thermal_v3` on the view's gray with the v1 module-set rule V(row) (`stage3.v2set`; base set from the
candidates of the same `(key, view)`; `tv_mode` in base|replace|add|gt_fallback).

| set | rows | view |
|---|---|---|
| `gt` | every train IR GT object (`source='gt'`) | orig |
| `gtagc` | the same GT objects cut from the AGC copy | agc |
| `oof` | every OOF IR candidate (`source='cand'`) | orig |
| `oofagc` | every OOF IR candidate of the agc view | agc |
| `test` | every test IR candidate | orig |

Row table (`{set}_IR.parquet`): `row, key, split, stem, view, domain, source, cand_id, gt_idx, label, target, cause,
group, fold, segment, poly, best_iou, match_gt_idx, pl_kind, pl_fold, twin_row, st_*, ctx_*` (+ `mod`, `anom_iou`,
`pl_image`, `med_*` = per-image medians of the `st_*` stats, and on candidate rows the Stage-2 columns `f_vote,
f_vote_fold, f_fold_frac, f_max_anom, f_max_panel, f_anom_seg, f_anom_obb, f_anom_obbg, mask_frac`). A set is
rebuilt when its signature changes (stems, strict-folds file, candidates file, pseudo-label files, `agc_info`,
config) or with `--force`; step
`gt` builds `gt` + `gtagc`, step `oof` builds `oof` + `oofagc`. The `v3` step needs the candidates table (it raises
without it) and computes each non-base row with its own `thermal_v3.ir_module_features_v3` call (`v2set.verify`
is unused); the v3 table also carries `tv_rep_iou`.
* `pl_image` (test rows): the image is pseudo-labelled = `images.used_det` OR it has a `pos` / `hardneg` module —
  the images some fold model was trained on (section 7.4 held-out scoring). `pl_fold = V.pl_fold(stem)` on every
  test row, −1 on train rows.
* `target`: GT rows 1/0; candidate rows 1 if IoU with an anomaly GT >= `cand_pos_iou`, −1 if in
  [`cand_amb_iou`, `cand_pos_iou`), else 0. Test rows: `target = -2` unless pseudo-labelled (`pl_kind` pos -> 1,
  hardneg -> 0; matched to `pseudo_labels_ir` by IoU >= `pl.match_iou`).
* `twin_row`: `gt` row -> the `gtagc` row of the same `(key, gt_idx)`; `oof` row -> the `oofagc` row of the same key
  with max IoU >= `twin_iou` (−1 when none). This is the fix of root cause B: candidate rows have AGC twins.
* `{set}_IR.v3.parquet`: `row` + `FEATURE_COLS_V3 + AUX_COLS_V3 + LEGACY_COLS + u3_d99, u3_z95, u3_hot, u3_raw, u_v2,
  u3, v3_score, tv_mode, tv_n_set` (levels from `thermal_v3.ecdf_levels(df, domain, split)`), and `n_modules`
  (image-level: number of IR GT objects of the image for train rows — the same number for both views and equal to
  `agc_info.n_modules` — and the size of the image's base set for test rows; used by the array-image filters of
  7.4 / 9.1).

### 7.3 Training (`s3v2_train.py`, GPU)

CLI: `python src/s3v2_train.py --folds k --archs convnext|swin [--force] [--probe N] [--batch N]`.
Model = v1 `CropClassifier` (generic over `tab_cols` / `tab_tf`) with `tab_cols = TAB_COLS_V3`, `tab_drop =
stage3.tab_drop` (0.40). The dataset is a FORK: `s3v2_train.CropDatasetV3` / `table_arrays_v3` / `make_loader_v3`
(v1 `CropDataset` recomputes the tab vector after jitter with `S.module_stats` + `S.ctx_vector`, i.e. the 15 v1
`CTX_DEF` columns read from the global-median channel, and reads `S.s3()["jitter"/"aug"]` of v1.yaml): after jitter
it recomputes `module_stats_v3` + the `CTX_DEF_V3` vector (9 cols) and appends the row's stored 16 v3 features;
its `rt_alt` array is `twin_row` (set for gt AND cand rows); aug params come from `stage3.aug`. Fold-k train pool
(strict folds, `V.fold_lists(k)[0]`):
* anomalies: `target == 1` rows of `gt`, `gtagc`, `oof`, `oofagc` (+ test `pl_kind == 'pos'` rows with
  `pl_fold != k`, weight `pl.pos_weight` = repeated `max(1, round(anomaly_repeat * pl.pos_weight))` times per
  epoch instead of `anomaly_repeat`; they carry no cause label);
* normals: `target == 0` rows of the four train sets; hard negatives (x `hardneg_weight`): groups G05–G12, all
  `agc`-view rows, candidates with `f_max_anom >= 0.05`, and test `pl_kind == 'hardneg'` rows with `pl_fold != k`;
* `target == -1` rows are never used.
Epoch plan = v1 (`anomaly_repeat`, `normals_per_epoch`) built over ORIG-view rows + pseudo-label rows + agc rows
without an orig twin; each sampled orig row is swapped for `twin_row` with prob `aug.p_rt` (0.5) — for `gt` AND
`cand` rows alike. A twin whose `target` differs from the orig row's (an AGC candidate that drifted into the
ambiguous IoU band) is not used as a twin; that agc row then counts as "without an orig twin". Jitter / flips /
losses / optimizer as v1; DataLoader workers are spawned (R5), not forked. Extra flags: `--grad-ckpt`, `--workers`;
`--probe` writes `diagnostics/stage3_v2_probe.json`. Output `CKPT/cls_ir_v3/{arch}/fold{k}/{best.pt,
DONE.json}`, flag `LOGS/STAGE_3_TRAIN_IR_{arch}_f{k}.DONE` (re-written when a finished model is skipped and the
flag is missing; a skipped model whose crop sets were rebuilt since is kept, with a WARN).

### 7.4 Inference and assembly (`s3v2_infer.py`)

CLI: `python src/s3v2_infer.py --steps predict,assemble,ablation [--folds ..] [--archs ..] [--parts
oof,oofagc,test,anchor] [--force] [--allow-partial]`.
* `predict` (GPU) -> `SCRATCH/stage3_preds/IR_{arch}_fold{k}_{part}.npz` (v1 keys). `oof` = fold-val rows of `gt` +
  `oof`; `oofagc` = fold-val rows of `gtagc` + `oofagc`; `test` = all test rows under every fold model; `anchor` =
  all `gt` anomalies + `anchor_normals` `gt` normals (fold alignment). Each file also stores `model_time` (the
  `DONE.json` time of its checkpoint) and `crop_sig` (build time, row count and v3-table time of the crop sets
  the part reads): a part is recomputed when its rows, its checkpoint or the build of its crop sets changed (a set
  rebuilt with the same row ids — other consensus geometry, pseudo-labels or v3 table — is NOT the same input),
  `assemble` refuses parts of another checkpoint or another crop build, and a missing model is an error (not a skip).
* `assemble` (CPU): per-arch mean over TTA; `p_anom` = mean of the two archs; `p_vis` = null-tab ablation; `p_tab` =
  per-fold HGB (`stage3.tab_hgb`) on `TAB_COLS_V3` trained on the fold-train rows of all four train sets (+ the
  fold's pseudo-label rows); embeddings: v1 `gpa` + PCA-32 refit on train `gt` rows (`CKPT/cls_ir_v3/pca_IR.npz`).
  Test rows: mean over the 5 fold models, EXCEPT rows of pseudo-labelled test images (`pl_image` of section 7.2:
  image `used_det` or carrying a `pos` / `hardneg` module) when `pseudo.heldout_scoring`: fold model
  `pl_fold(stem)` only (`pl_heldout = True`); if that fold model is not part of the run (smoke, `--folds` subset)
  the row keeps the mean and `pl_heldout = False`. `assemble` also writes `diagnostics/stage3_v2_report.json` and
  `SCRATCH/stage3_preds/assemble_state_IR.parquet` (per-row scores read by `ablation`; both are deleted when `assemble` starts), deletes a stale
  `STAGE_3.DONE` first, and needs every requested fold (`--allow-partial` to override). An assembly whose inputs
  are unchanged is NOT redone (`--force` overrides): the report stores a signature of the requested archs / folds,
  every prediction file and checkpoint, the crop builds, the strict-folds file, the inherited EO tables and the
  config keys `assemble` reads, plus the size / mtime of every output; when both still match, the tables are kept
  as they are — Stage 4 / 5 key their own resume on the size / mtime of `crop_cls_probs.parquet`.
* Calibration (`stage3.calibrate: platt`): for each of `p_anom, p_vis, p_tab` and each IR domain, a logistic
  `sigmoid(a * logit(p) + b)` fitted on OOF candidate rows of that domain (`target` in {0, 1}), cross-fitted over
  the strict folds for OOF rows, fitted on all OOF rows for test rows -> `p_anom_cal, p_vis_cal, p_tab_cal`;
  parameters in `CKPT/cls_ir_v3/calib_IR.json`. **IR_pseudo fit set**: only agc-view rows of images with
  `n_modules >= stage5.pseudo_min_modules` (28) — every real pseudo-colour test image is an array of 28–112
  modules, while 251 of the 444 train hotspots sit on images with fewer (G04 / G01 / G03); if that subset has fewer
  than `stage3.calib_min_pos` (30) positives the fit falls back to all agc rows (`calib_IR.json["IR_pseudo"]
  ["fit_set"]` records which). The fitted map is applied to all IR_pseudo rows.
* `ablation` -> `diagnostics/stage3_v2_ablation.json`: per domain view (orig = IR_gray, agc = IR_pseudo), for gt and
  cand rows: AUPRC / AUROC of `p_anom`, `p_vis`, `p_tab`, each arch, `v3_score`, `v2_zknn`; per strict fold, per
  group and for array images (`n_modules >= 28`) only; tab-column-group ablations of the HGB (`v3 only`, `ctx only`); median `p_anom` of test candidates with
  `f_anom_obb >= 0.5` per domain (v1: 0.02 on pseudo). `STAGE_3.DONE` is written by the `ablation` step (the last
  step of `S3_assemble`) when all archs x folds are assembled in a non-smoke run.

### 7.5 Schema: `oof/crop_cls_probs.parquet`, `test_preds/crop_cls_probs.parquet`

Rows: IR v3 rows (train: `source` gt|cand, `view` orig|agc; test: cand/orig) + inherited EO rows (all v1 EO rows,
`view = 'orig'`, `domain = 'EO'`).

| col | type | note |
|---|---|---|
| key, split, mod, stem, source, view, domain | str | |
| cand_id, gt_idx | int64 | |
| p_anom_convnext, p_anom_swin, p_anom, p_vis, p_tab | float32 | IR: v3 models; EO: v1 values |
| p_anom_cal, p_vis_cal, p_tab_cal | float32 | IR: Platt-calibrated per domain; EO: = raw |
| cause_probs | str | JSON |
| emb_0..emb_31 | float32 | IR: v3 PCA space; EO: v1 PCA space |
| tv_mode, tv_n_set, n_modules | str, int, int | `n_modules`: section 7.2 (EO rows: 0) |
| ctx_* | float32 | `CTX_COLS_V3` on IR rows; v1 EO `ctx_*` on EO rows; NaN elsewhere |
| `FEATURE_COLS_V3`, `AUX_COLS_V3`, `LEGACY_COLS`, u3_d99, u3_z95, u3_hot, u3_raw, u_v2, u3, v3_score | float32 | IR rows; 0.0 on EO rows |
| eo_rel_L, eo_rel_L_z, eo_rel_contrast, eo_highlight_frac | float32 | EO rows (v1); 0.0 on IR rows |
| pl_heldout | bool | |
| oof_leaky_v1 | bool | True on EO train rows (v1 leaky folds), False elsewhere |

`test_preds/crop_cls_emb_folds.parquet`: v1 schema + `view, domain`; IR from v3 models, EO inherited.
The v1-only IR columns (`v2_score`, `v2_zknn_dself`, `v2_zglob_dself`, `geo_axis_ratio`, `geo_through_*`,
`geo_n_blobs_norm`, the v1 IR `ctx_*`) are not carried over. OOF IR rows exist only for rows a fold model predicted
(train stems of the run's fold-val lists). SMOKE: the inherited EO rows are cut to the EO keys of the run's
candidates table, and IR `s3_fold` covers the smoke folds only.

---------------------------------------------------------------------------------------------------------------------
## 8. Stage 4 — reasons (WP-F)

EO reasons are inherited verbatim (`inherited/v1_stage4/*_reason_mbr.parquet`, EO rows, `reason_src = 'v1'`). v2
computes IR only.

### 8.1 Pool (union gate)
An IR candidate gets a Stage-4 row iff `max(f_anom_seg, f_anom_obb, f_anom_obbg, f_max_anom) >= pool.t_det` OR
`p_anom >= pool.t_p_anom` OR its `v3_score` rank within `(key, view)` is `<= pool.rank_max`. OOF additionally: every
hotspot GT row (`source='gt'`), both views. `pool_reason` records which condition(s) fired (`det|cls|rank`, joined
with `+`). Boxes that Stage 5 emits from outside the pool (or guard polygons without a candidate) get their rows
later through `S5_fill` (section 8.3), so the pool is a cost control, not a coverage limit.

### 8.2 Features and cause classifier
`s4v2_features.py` (`--kinds oof,test [--force] [--workers N]`; a table is reused only while its input signature
`SCRATCH/stage4/features_{kind}.sig.json` — Stage-2/3 tables, strict folds, stage4 pool / features / xmodal config —
is unchanged, since the driver passes no `--force` to Stage 4) -> `{oof,test_preds}/stage4_features.parquet`: `ID_COLS + view,
domain, label, poly, cause, gt_iou, fold, pool_reason (`gt` on GT rows, `fill` on S5_fill rows), vlm_priority, filled,
fill_id, pair_eo_crack_p, xm_e, xm_e_mod` + feature columns built with the v1 primitives
(`quad_geom`, `ImageContext` and its methods `image_feats` / `paired_feats`) on v2 tables, with thermal_v3 columns
(`v3_*`, `g3_*`, `u3*`) instead of `t_*` / `v2_*`.

**One `ImageContext` per view.** v1 `ImageContext(cand, crop)` merges on `["key", "cand_id"]` and groups by `key`
only, while v2 `cand_id` is unique only within `(key, view)` and a train IR key has two views: feeding both views
at once produces a cartesian product and mixes the two candidate sets silently. Therefore
`s4v2_features.image_context(view: str, kind: str) -> ImageContext` builds, for `view` in `orig`, `agc`:
`ImageContext(v1_view(cand_v), crop_v)` where `cand_v` = the IR candidate rows of that view + ALL EO rows (always
`orig`), `crop_v` likewise (`source == 'cand'`), and `v1_view` keeps the v1 column names the class reads (`key,
cand_id, poly, f_vote, f_vote_fold, f_fold_frac, mask_frac, f_panel_seg, f_panel_obb, f_anom_seg, f_anom_obb,
f_max_panel, f_max_anom`; `poly` = the consensus quad). IR rows of view `v` take `i_*`, `pair_*`, `pc_*`, `g_rel_area`
from the context of view `v` (the paired EO image is the same in both).

**Cross-modal evidence.** `pair_eo_crack_p` = max EO `p_anom` over the paired EO image's candidates (EO OOF for
train, EO test for test; `oof_leaky_v1`); `xm_e = pair_eo_crack_p >= xmodal.t_e` (IMAGE level: this is the level at
which the train statistic of 8.4 was measured). `xm_e_mod` (reported, not used by default): the same test
restricted to EO candidates whose centre, normalised to the bounding box of the EO foreground mask, lies within
`xmodal.match_tol` (L∞) of the IR module's centre normalised to the IR mask bounding box. v1 has no EO↔IR
registration, so `xm_e_mod` is an unvalidated approximation; `xmodal.level: image|module` selects the evidence
(default `image`), and `stage4_v2_report.json` reports the fused OOF accuracy under both.

**VLM prompt inputs.** The table also carries the `vp_*` columns = the exact inputs v1 `stage4_vlm.prompt_text` /
`_is_low_res` / `Builder.build` read: `n_mod_text, i_n_mod, g_rel_area, g_aspect, g_cx, g_cy, g_log_area (read by
`Builder.noisy` in retrain mode), v2_dself, v2_zknn, v2_zglob, v2_sat_frac, low_res_flag, geo_{hot_area_frac,
axis_ratio, through_long, through_short, n_blobs_norm}, t_base, t_hot_cells, x_ir_pseudo, pair_max_p, pair_n_mod,
pair_eo_absz_max, pair_eo_highlight_max` (`s4v2_features.VP_COLS`), computed with v1 definitions (v1
`stage3_v2.resolve_base` + `image_rows` on v1 `cache/ir_gray` = the code behind `SF.v2_instance`,
`SF.thermal_descriptor` on the read-only v1 `cache/ir_thermal_norm`, counts from the row's `ImageContext`) for
EVERY row of view orig (test rows, OOF GT rows and OOF candidates; `vp_t_base` / `vp_t_hot_cells` are NaN, as in
v1, where less than 10 % of the rectified quad lies inside the mask — the prompt prints "未知"); NaN on agc rows (never sent to the VLM). `low_res_flag` matters: 91.6 % of the v1 IR test Stage-4 rows (98 % of the pseudo ones) took the
low-resolution prompt branch the adapters were trained with. `pair_n_anom_text` / `pair_max_p_text` are NOT stored:
`Builder.build` overwrites them from `ctx` and `pair_max_p`. The `vp_` prefix is stripped (`{c[3:]: v}`) before a
row dict is handed to `Builder`; `vp_*` columns are used ONLY to build VLM prompts, never as classifier features.

`s4v2_clf.py` (`--folds .. [--force] [--skip-ablations]`; a no-op while the two feature builds, the strict folds
and the clf config are unchanged — "Step records" in 8.4): v1 `FoldModel` (HGB) per strict fold on fold-train GT rows (both
views; agc rows weight `clf.twin_weight`) + matched OOF candidates (`gt_iou >= clf.cand_min_iou`, weight
`clf.cand_weight`). Fold-train rows of fold k = the OOF rows whose strict `fold` column (`V.fold_of()[stem]`) is
not k — identical to `V.fold_lists(k)[0]` in a full run, while in SMOKE the cut train list of `V.fold_lists` shares
almost no stem with the images that carry OOF rows (every smoke fold model would be constant); the VLM `retrain`
records use the same rule. Fold models are written atomically (tmp + `os.replace`) and an unreadable pickle is
refitted; features = `SF.feature_columns`-style prefix selection minus `clf.drop_features` (names or
prefixes: module-count, absolute-size, embedding and `t_` columns). Temperature cross-fitted per fold. Test = mean
over fold models x Stage-3 fold embeddings is NOT needed (embeddings are dropped) -> mean over fold models.
-> `{oof,test_preds}/stage4_clf_probs.parquet` (`ID_COLS + view, domain, label, fold, cause, clf_cause_probs,
clf_hgb, clf_lr, filled, fill_id`),
`CKPT/vlm_reason_v2/cause_clf_IR_fold{k}.pkl`, `cause_clf_IR_calib.json`, and `diagnostics/stage4_v2_report.json`
(accuracy / macro-F1 / per-cause recall per view, per strict fold and per ablation in `clf.ablations`; the count of
rows with `xm_e` and clf argmax `hotspot_1`; after `s4v2_mbr` also the **count-shortcut diagnostic**: on test rows
with `vp_n_mod_text >= 28`, the share whose argmax is `hotspot_1` for the VLM alone, the classifier alone and the
fused posterior, and the `image` vs `module` cross-modal comparison). Params: `s4v2_common.p4("clf")` (section 1.3).

### 8.3 VLM (`s4v2_vlm.py`, GPU)
CLI: `python src/s4v2_vlm.py --steps plan,train,infer,merge,fill [--adapter j] [--fold k] [--force] [--dry
[--limit N]]`. `--dry` (CPU, no model, no GPU lock): `infer` / `fill` build every prompt and the three images with
the v1 `Builder` and write uniform probabilities under `SCRATCH/stage4/dry/` / `SCRATCH/stage5/fill_dry/` (never
merged, the test tables are not touched); `--limit` is refused without `--dry`.
Params: `v = s4v2_common.p4("vlm")` (v1 `vcfg()` deep-merged with `stage4.vlm`).

```python
def build_ctx_v2(keys: set, kind: str) -> dict
    """Fork of v1 build_ctx (which must not be called, R2). For an IR row the Builder looks up the PAIRED EO key:
    ctx[eo_key] = {"anoms": ic.paired_anomaly_quads(eo_key), "mods": ic.module_quads(eo_key)[:300]} with
    ic = v1 ImageContext built from the INHERITED v1 EO tables only (V.inh("v1_eo_det_oof/{oof|test}_candidates
    .parquet") and V.inh("v1_eo_cls_ckpts/{oof|test}_crop_cls_probs.parquet"), mod == "EO") — exactly the sets the
    v1 adapters saw during training. Missing key -> {"anoms": [], "mods": []} (Builder default)."""
def prompt_text_v2(r: dict, codes: list) -> str     # retrain mode only, see below
def fill(request: pd.DataFrame) -> pd.DataFrame     # S5_fill, see below
```

* `mode: reuse_v1` (default): adapters = `inherited/v1_stage4/vlm_reason/fold{j}/adapter` for `j` in
  `vlm.test_adapters`; test rows only (v1 adapters never saw test data, so this is leak-free). Prompts are built
  with v1 `Builder` / `prompt_text` UNCHANGED on the `vp_*` columns (crop from v1 `ir_gray`, as the adapters were
  trained) — including the two "約 N 片模組" lines, see D19.
  `plan` -> `CKPT/vlm_reason_v2/vlm_plan.json`: (a) **cache reuse**: a v2 IR test row whose box has IoU >=
  `vlm.reuse_iou` with a row of the v1 test cache (`inherited/v1_stage4/vlm_scratch/vlm_fold{j}_test.parquet` joined
  to `inherited/v1_stage4/test_stage4_features.parquet` for `poly`, same key) copies that row's output
  (`vlm_src = 'v1_cache'`); (b) the remaining rows are sorted by `vlm_priority = max(f_max_anom, p_anom_cal,
  p_vis_cal, u3 if rank<=pool.rank_max and v3_d95_n>=0.5 else 0)` desc and inferred until the budget
  `vlm.infer_budget_h * 3600 / (vlm.s_per_row * len(test_adapters))` rows is exhausted (`vlm_src = 'v2_infer'`);
  (c) the rest get no VLM output (`vlm_src = 'none'`, classifier-only fusion; `S5_fill` revisits the emitted ones).
  `vlm_plan.json` records `n_pool`, `n_cache`, `n_budget`, `n_infer`, `n_none` per domain (expected from v1
  signals: pool ≈ 7,260 rows, 5,522 of them pseudo, budget ≈ 3,670 at the measured `s_per_row` 0.49); the per-row plan (`key, view, cand_id, domain,
  vlm_priority, vlm_src, v1_cand_id, v1_iou, order`) is `SCRATCH/stage4/vlm_plan_rows.parquet`; `infer` / `merge`
  refuse a plan built from other non-filled test feature rows.
  `infer --adapter j` -> `SCRATCH/stage4/vlm_a{j}_test.parquet` (v1 cache schema + `view, fill_id, row_sig`;
  resumable in chunks of 512 rows, a row is reused only when its `row_sig` = hash of poly + `vp_*` is unchanged).
  `merge [--force]` (a no-op while the plan signature, the adapter part files and the OOF feature build are
  unchanged — see "Step records" in 8.4; an `infer` call with nothing to do leaves its part file untouched)
  -> `test_preds/stage4_vlm_probs.parquet` (mean over adapters; `n_adapters`, `vlm_src`) and
  `oof/stage4_vlm_probs.parquet` = the v1 OOF VLM rows of IR GT objects (`source='gt'`, joined on `(key, gt_idx)`,
  `view='orig'`, `vlm_src = 'v1_oof_leaky'`).
* `mode: retrain` (`--steps train --fold k`): v1 `train_adapter` per strict fold; because `S4.CKPT_DIR` is patched
  (section 1.3) the adapter lands in `CKPT/vlm_reason_v2/fold{k}/adapter`. Records = fork of v1 `fold_records`
  on the v2 tables; prompts via `prompt_text_v2` (`stage4_vlm.prompt_text` is monkey-patched to it for BOTH
  training and inference in this mode): the v1 text minus the "影像中偵測到約 N 片太陽能模組" line, minus the
  "共約 N 片模組" paired-count clause and minus the `low_res_flag` narrative (the hot-area share is always
  described) — these are the "module count = G02 = 隱裂" shortcut carriers. Honest strict-fold OOF inference,
  test with `test_adapters` (steps `S4_vlm_train_f{k}` appear in the registry only in this mode).
* `fill` (step `S5_fill`): input `SCRATCH/stage5/fill_request.parquet` written by `s5v2_submit --steps plan`
  (section 9.7): `key, view, cand_id (int, -1 for a polygon without candidate), poly, origin (v2|guard:<set>),
  variants (str, comma-joined), n_variants` = every IR hotspot of every planned submission (three variants +
  ladder files) that is neither a verbatim guard object nor already covered by a `reason_mbr` row with
  `vlm_src in {v2_infer, v1_cache}`. For each request row: (1) `cand_id >= 0` and a Stage-4 row exists -> reuse
  its features / clf probabilities; otherwise build the Stage-4 feature row for the polygon (the polygon is
  treated as a module of the image's `ImageContext`; `vp_*` and v3 features computed on it) and run the fold
  classifiers; (2) run the test adapters on the rows ordered by `n_variants` desc, up to `vlm.fill_max_rows`
  (rows beyond the cap keep `vlm_src = 'none'`); (3) fusion + cross-modal term + MBR for ALL request rows;
  (4) UPSERT into `test_preds/{stage4_features, stage4_clf_probs, stage4_vlm_probs, reason_mbr}.parquet` with
  `filled = True` (a row whose identity `(key, view, source, cand_id, gt_idx)` already exists is replaced, never
  duplicated); rows with `cand_id = -1` get `fill_id` (running int, stable across re-runs for the same polygon)
  and are keyed by `(key, fill_id)`. The result per request row (`request columns + fill_id, reason, reason_src,
  vlm_src, cause_probs, xm_e`) is `SCRATCH/stage5/fill_result.parquet`; adapter outputs are cached in
  `SCRATCH/stage5/fill_vlm_a{j}.parquet`. The request is de-duplicated on `(key, view, cand_id, polygon)`.
  Consequently EVERY non-verbatim IR hotspot of every submission has a `reason_mbr` row (hedge rate 0 by
  construction); the cap only lowers `vlm_cover`.

### 8.4 Fusion, cross-modal correction, MBR (`s4v2_mbr.py`, CPU)
For a row with classifier probabilities `p_clf`, VLM probabilities `p_vlm` (may be missing), prior `π` (bank
prior) and paired-EO evidence `e = xm_e` (or `xm_e_mod` when `xmodal.level: module`):

```
log p(c) ∝ a·log p_clf(c) + b·log p_vlm(c) + g·log π(c) + [e = 1]·w_e1·ℓ1(c) + [e = 0]·w_e0·ℓ0(c)
ℓ1(c) = clip(log P(e=1 | c), -max_abs_log, 0)      ℓ0(c) = clip(log P(e=0 | c), -max_abs_log, 0)
P(e=1 | c) = (n[c, e=1] + alpha) / (n[c] + 2·alpha)
```

`n[c, e]` counts train hotspot GT objects of cause `c` by `xm_e` of their image (EO OOF predictions, not EO GT),
cross-fitted: OOF rows of fold k use the counts of the other folds; test rows use all. Stored in
`CKPT/vlm_reason_v2/xmodal.json` (`alpha, level, t_e, counts, P_e1, by_fold: {k: {counts, P_e1}}` for the active
level, plus `levels: {image, module}` and `reference_v1_oof`). Reference values measured on v1 OOF
(`[n[c, e=1], n[c]]` with `xm_e = EO OOF p_anom >= 0.5`), keyed by cause id:
`{"hotspot_0": [199, 199], "hotspot_1": [2, 197], "hotspot_2": [0, 31], "hotspot_3": [17, 17]}` (the EO-GT version
is `[198, 199], [0, 197], [0, 31], [17, 17]`). Defaults `w_e1 = 0.5`, `w_e0 = 0`: tempered (with `max_abs_log = 4`
the `hotspot_1` posterior is multiplied by ≈ e^-2 = 0.135 when `e = 1`, not by 0.018) and one-directional (a missed
EO crack never vetoes `hotspot_0`) — probe D3 gave no LB evidence for the correction and all positives come from
one site (G04). Rows without VLM use `(a_clf, g_clf)`. `(a, g, a_clf, g_clf)` are cross-fitted on strict OOF GT rows
(view orig) as v1 `fit_fusion`; `b` is fitted the same way in `mode: retrain`; in `mode: reuse_v1` the OOF VLM
probabilities are leaky, so `b = min(b_fit, vlm.b_max_leaky)` and `vlm_oof_leaky: true` is recorded. MBR: v1
`mbr_select_batch` with `(lam, beta)` from v1 `grid_search(ev, P_by_lab, causes_by_lab, p4("mbr"))` (keys
`lambdas`, `cw_betas`, `blend`, `criterion`). -> `CKPT/vlm_reason_v2/mbr_params.json`.
The fusion alone does not guarantee acceptance check 3 (a confident classifier can still output `hotspot_1` with
`e = 1`); the zero-contradiction guarantee is the final sentence constraint of section 9.7.

#### Schema: `oof/reason_mbr.parquet`, `test_preds/reason_mbr.parquet`
v1 columns (`key, split, mod, stem, source, cand_id, gt_idx, label, clf_cause_probs, vlm_cause_probs, cause_probs,
reason, exp_score, argmax_cause`) + `view, domain`, `cause_probs_pre` (before the cross-modal term), `xm_e` (bool),
`xm_e_mod` (bool), `xm_shift` (float, total variation between pre and post), `pair_eo_crack_p` (float),
`pool_reason` (str), `vlm_src` (`v2_infer|v1_cache|v1_oof_leaky|none`; `v1` on the inherited EO rows), `reason_src` (`v1` for EO rows;
`vlm+clf+xm`, `clf+xm` for IR), `filled` (bool), `fill_id` (int, -1 unless a filled polygon without candidate).
OOF IR rows exist for both views (agc rows: `vlm_src = 'none'`).

**Definitions used by acceptance check 3** (computed over the emitted IR hotspots of a submission; `reason_src`
values are those of the Stage-5 meta table, section 9.7):
* **hedge** = an emitted IR hotspot whose sentence did not come from a v2 `reason_mbr` row, a deliberate coverage
  rewrite, or a verbatim guard object — i.e. `reason_src in {stage3_mbr, prior, guard_v1_hedge}`. Verbatim
  `probeC_gray` objects (`reason_src = 'guard_v1_verbatim'`) are EXCLUDED from numerator and denominator and
  reported separately (88 of the 179 carry the v1 uniform hedge sentence
  `H0 = reasonbank.mbr_select({c: 1/4 for c in clusters_for("hotspot")}, "hotspot")[0]`
  = "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。", kept on purpose: it is part of the configuration that
  scored F1_TEXT 0.9656). EO cracks are inherited from v1 (`reason_src = 'v1'`; v1 primary had 2 of 41 with
  `stage3_mbr`): reported as `eo_hedge_n`, never part of the check.
* `vlm_cover` = share of the same denominator with `vlm_src in {v2_infer, v1_cache}`.
* **cross-modal contradiction** = an emitted, non-verbatim IR hotspot with `xm_e` whose OUTPUT sentence satisfies
  `cluster_of_sentence(reason, "hotspot", allow_live=False) == "hotspot_1"` (the emitted sentence, not
  `argmax_cause`: MBR may pick a sentence of another cluster than the argmax).
`STAGE_4.DONE` after `s4v2_mbr [--force]` (which, when it recomputes, first deletes a stale flag and rewrites it
only when the classifier covers the run's folds and both VLM tables exist).

**Step records (resumability).** The driver passes no `--force` to Stage 4 and the Stage-5 search state is keyed on
the mtime of `oof/reason_mbr.parquet` and `mbr_params.json`, so a step whose inputs are unchanged must not touch its
outputs. `S4_clf`, `S4_vlm_merge` and `S4_mbr` each write `SCRATCH/stage4/{clf,vlm_merge,mbr}.done.json` =
`{"sig": <identity of the inputs>, "run_id": <time_ns>}` AFTER their outputs (and delete it BEFORE rewriting them, so
a killed run never looks complete). Signatures: clf = the two feature builds (`features_{kind}.sig.json` content +
mtime), the strict-folds file, the folds, the clf config; merge = the plan signature, the stat of the adapter part
files, the OOF feature build, mode and adapters; mbr = the `run_id` of the clf and merge records, the stat of the
two OOF probability tables, the feature builds, the folds file and the mbr / xmodal / vlm-mode config. A redone
upstream step therefore invalidates the steps behind it, while `S5_fill` — which only upserts rows into the TEST
tables with the stored models and parameters — invalidates nothing and its rows survive a Stage-4 re-run (they are
dropped only when `stage4_features` itself is rebuilt).

---------------------------------------------------------------------------------------------------------------------
## 9. Stage 5 — three-domain decision, guard, submissions (WP-G, WP-H)

### 9.1 Engine (`s5v2_engine.py`)
```python
def load_split(split: str, keys=None, workers=0) -> pd.DataFrame   # candidates ⟕ crop_cls_probs(source='cand') ⟕ reason_mbr
                                                                   # on (key, view, cand_id); keeps ALL signal columns of 9.2
class Evaluator:                                                   # fork of v1 Evaluator, cache key = domain|params_signature
    def __init__(self, keys, cands, gt=None, tabs=None, cause_ids=None, workers=1, cache_entries=600,
                 n_modules=None, array_min=None, masks=None)
        # keys: {uid: domain} (units_for(split, stems)) or a list of keys / uids (domain = unit_domain(uid): the v1
        # calling convention, used by s5v2_submit); uid = key (view orig) | key + "#agc"; cands: {uid: Cands2}
        # (cands_by_uid = cands_by_key) or the load_split DataFrame; n_modules {uid: int} + array_min -> array flags
    def eval_domain(self, params: dict, domain: str, array_only: bool = False) -> DomResult   # ModResult + .array
        # images: EO -> EO keys; IR_gray -> IR keys view orig; IR_pseudo -> IR keys view agc (OOF) / pseudo keys (test);
        # array_only (IR_pseudo, OOF): only images with n_modules >= stage5.pseudo_min_modules
    def evaluate(self, params: dict, domains=DOMAINS) -> dict      # {domain: DomResult} (full, not array-filtered)
    def predict(self, params: dict, domains=DOMAINS) -> dict       # {(key, view): (objs, meta)}; meta has view, domain
def test_evaluator(workers=None, df=None) -> Evaluator             # predict-only evaluator over the run's test images
def meta_frame_v2(preds: dict, metas: dict) -> pd.DataFrame        # fork of v1 meta_frame with the v2 columns (9.5);
                                                                   # dicts keyed by (key, view) or by uid
def objective(res: dict, variant: str, cause_ids, keyset=None, weights=None) -> dict
    """A = summarize(EO + IR_gray). B = 0.7·F1_TIoU(EO + IR_pseudo ARRAY images) + 0.3·F1_TEXT(EO + ALL IR_pseudo
    images), with the v1 text guard (objective − 1 if any cause has no matched GT) evaluated on ALL IR_pseudo images.
    B_all (TIoU on all agc images) is returned for the report only. mix = (w_gray·A + w_pseudo·B) / (w_gray +
    w_pseudo). The two IR views are never summed into one score (hotspot GT would be double-counted).
    Keys: A, B, B_all, mix, A_g, B_g, mix_g (guarded), guard_A, guard_B, sum_A, sum_B_text, sum_B_array (v1
    summarize dicts). `res` = Evaluator.evaluate (the array rule is applied here); keyset = uids of a subset."""
```
Why `array_only`: real pseudo-colour test images have 28–112 modules, while 251 of the 444 train hotspot GT sit on
images with fewer than 28 (G04 / G01 / G03); thresholds tuned on those scenes do not describe the pseudo test
domain. Text needs all images because the array subset does not contain every cause. If the array subset has no
hotspot GT in the evaluated key set (smoke), `array_only` is ignored with a WARN.
Fold-dependent pieces (subset bootstraps, by-fold report) use the strict folds: the subset bootstraps draw whole
strict-fold scene segments (`V.segment_of()`), so near-duplicate frames and the views / modalities of a stem stay
together. Masks: `V.load_mask` (same mask for both views). Train `n_modules` = number of IR GT objects of the image.
`load_split` requires all three tables and returns the coverage report in `df.attrs["info"]`.

### 9.2 Parameters (`s5v2_decide.py`)
`params = {"version": 2, "global": {...}, "EO": {...}, "IR_gray": {...}, "IR_pseudo": {...}}`;
`resolve_params(params, domain)` layers v1 `DEFAULT_GLOBAL`, v1 `DEFAULT_MOD`, v1 `MOD_OVERRIDES[mod_of(domain)]`,
`V2_DEFAULTS[domain]`, `params["global"]`, `params[domain]`.
`decide(image_df | Cands, mask, params, domain, return_meta=False)` — pure, one `(key, view)`; pipeline order as v1
(scores -> keep -> dedupe -> snap -> labels/gate -> rescue -> recover -> dilate -> reasons -> finalize).

New per-domain parameters (IR domains; EO uses v1 `compute_scores` unchanged):

| param | default | searched | meaning |
|---|---|---|---|
| `geom_src` | `consensus_{MOD}.json["geom_src"]` | IR: within `geom_allowed`; EO: NOT searched | candidate geometry column: `mean` = `poly_mean`, `consensus` = `poly`, `edge` = `poly_er` (section 6.3) |
| `w_seg, w_obb, w_obbg, w_vis, w_cls, w_u3, w_tab` | .15 .2 .2 .15 .15 .15 0 | 0–1 step .05 each | simplex weights (normalised to sum 1) of `x = [f_anom_seg, f_anom_obb, f_anom_obbg, p_vis_cal, p_anom_cal, u3, p_tab_cal]` |
| `t_anom` | 0.5 | .05–.95 step .01 | anomaly iff `s_fuse >= t_anom` OR gate OR rescue |
| `gate` | True | bool | anti-veto gate on/off |
| `g_k` | 2 | `stage5.gate.k` | min #localisers in {seg, obb, obbg} with `f_anom_* >= g_t_det` |
| `g_t_det` | 0.25 | `stage5.gate.t_det` | |
| `g_u` | 0.95 | `stage5.gate.u_min` | min thermal_v3 level `u3` |
| `rescue` | False | bool | dual-condition rescue on/off |
| `r_z, r_d95n, r_u, r_rank, r_det` | 8, .75, .98, 2, 0 | `stage5.rescue.*` | see 9.4 (`r_min_nb` = `stage5.rescue.min_nb`, not searched; `r_rank = 0` = no rank limit) |
| `snap_span` | 0.95 | {.90, .95, .98} | min share of the quad's mask pixels on one component (v1 hard-coded 0.95) |
| `snap_dil, snap_other` | v1 | {1,2,3,4}, {.01,.03,.06} | now searched |
| v1 keys (`t_keep, t_mask, t_nms, t_contain, t_union, snap_cov, snap_min_iou, recover, rec_*, off_px, off_rel, off_mask_px, t_excl, w_panel_*, w_vote, w_max_panel`) | v1 | v1 spaces (`w_panel_obbg` added) | |

`u3` on test IR_pseudo rows is the level in the `IR_pseudo_test` self-reference (section 5.4), on OOF agc rows in
the simulated `IR_pseudo` reference.
`resolve_params` replaces `geom_src: None` by `consensus_{MOD}.json["geom_src"]` and RAISES when `geom_src` is not in
`geom_allowed` (`global.geom_strict: false` lifts this for the report ablations only); a v1 parameter set (key `IR`)
is rejected. `w_panel_obbg` defaults to 1.0 on IR (0 on EO). The v1 keys `score_mode, w_anom_seg, use_cls, anom_w,
w_cls_convnext, anom_mode, v2_*` have no effect in an IR domain. EO parameter sets carry the frozen v1 reason
settings (`reason_mode, mbr_pool, mbr_blend, mbr_cause_weights`) inside `params["EO"]`; `params["global"]` holds
the v2 ones (`mbr_blend` / `mbr_cause_weights` of `vlm_reason_v2/mbr_params.json`).

### 9.3 Fusion and anti-veto gate
`s_fuse = Σ_i w_i·x_i / Σ_i w_i` over the available signals (a candidate without a classifier row drops `x4, x5,
x7` — and `u3`, which is read from the same Stage-3 row, so its gate cannot fire — and renormalises). `n_det = #{f_anom_seg >= g_t_det, f_anom_obb >= g_t_det, f_anom_obbg >= g_t_det}`.
`gate_fire = gate AND n_det >= g_k AND u3 >= g_u` — no classifier term, so a single classifier cannot veto a
candidate on which the localisers and thermal_v3 agree. `is_anom = (s_fuse >= t_anom) OR gate_fire`.
Emitted ordering score: `10 + max(s_fuse, t_anom if gate_fire else 0)`. Meta columns: `s_fuse, n_det, gate_fire`.
No rule here or in 6.4 assumes that ch1 removed the warm zone (D16): the gate needs `u3` (neighbour-relative heat),
not detector agreement alone.

### 9.4 Dual-condition rescue
On kept, de-duplicated, non-anomaly quads of an IR image, with `rank` = v1 `v2_rank` of `v3_score` among them
(meta `v2_r` = `v3_score`, meta `v2_rank` = its rank among ALL kept quads, for reporting): promote iff ALL of
`v3_zmax >= r_z` and `v3_n_nb >= stage5.rescue.min_nb` (neighbour-relative condition; impossible on 2-module
images such as test_413), `v3_d95_n >= r_d95n` and `u3_d99 >= r_u` (the module's own, domain-normalised rise),
`rank <= r_rank`, `max(f_anom_seg, f_anom_obb, f_anom_obbg) >= r_det`. No dependency on any classifier output.
The grid is `stage5.rescue.*` (4·4·3·3·3 = 432 points per IR domain); the rescue is kept in `primary` only if both
the domain objective and the subset p10 improve (`rescue.accept: both`); `cliff_safe` forces it on.

### 9.5 Search (`s5v2_search.py`)
CLI: `--steps search,refine,select,gate,rescue,ablate,variants,final [--force] [--workers N]`. State under
`SCRATCH/stage5/` (fingerprint over the input table mtimes, the `stage5` config, the consensus files and the search
spaces, `STATE_VERSION = 20`). A step is refused (exit) while an earlier parameter-changing step (`search, refine,
select, gate, rescue, variants`) is not done for the current fingerprint, so a partial `--steps` call can never
write parameters derived from a reset or stale state. Requires `consensus_{EO,IR}.json` (S2_corner_study). Text variant of the objective:
`stage5.text_score`, else Stage 4's criterion (`mean_f1` -> `mean3`).
* Blocks `r{round}_{domain}` (Optuna TPE multivariate, `stage5.trials[domain]` per round, `search_rounds` rounds,
  warm start as v1). Block objective: EO and IR_gray -> A; IR_pseudo -> B. A domain block varies only
  `params[domain]`.
* **EO** (`stage5.eo.freeze_scores`): EO score weights, `t_anom`, `t_keep`, `t_mask`, dedupe and recover params are
  FROZEN to `inherited/v1_stage5/stage5_best_params.json["EO"]`; `geom_src` is FIXED to
  `consensus_EO.json["geom_src"]` (decided by the study + label-free test proxy, never by this search); only
  `stage5.eo.search_keys` (snap / offset geometry) are searched. Reason: EO OOF predictions come from v1 models
  trained on the leaky v1 folds; thresholds re-tuned on them would inherit the optimism.
* **IR**: `geom_src` searched within `consensus_IR.json["geom_allowed"]`. `snap = True` is forced
  (`stage5.ir.force_snap`); after the search, the ablation "snap off" is evaluated per domain and snap is disabled
  only if it loses more than `stage5.ir.snap_fallback_loss`.
* `select` = v1 rule (top `top_k_robust` within `select_tol`, best subset p10) per domain.
* `gate` step: grid `stage5.gate` per IR domain on top of the selected params. The OOF objective is nearly flat
  over this grid (the detectors are in-domain on OOF), so the tie rule matters: among the grid points within
  `stage5.gate.tie_tol` (1e-4) of the best objective, take the STRICTEST (largest `g_k`, then largest `g_u`, then
  largest `g_t_det`). The gate stays on unless it lowers the domain objective by more than `select_tol`.
* `variants` -> three param sets:
  * `primary`: selected params.
  * `high_prec`: per IR domain raise `t_anom` (step .02) to maximise anomaly precision subject to objective loss
    <= `variants.high_prec.max_loss`; gate and rescue off. When primary's gate is on, its `t_anom` was tuned with
    the gate carrying part of the detections, so with the gate off the line search covers the whole `t_anom` range
    (below primary's value too). If no threshold is within the budget (and the subset-p10 budget) with the gate off,
    the domain keeps primary's gate and raises `t_anom` only; failing that too, primary's parameters of the domain
    are kept unchanged (`variants.high_prec[domain].attempt` = `configured | primary_gate | primary_unchanged`) —
    the variant never leaves the loss budget just to switch the gate off. An attempt whose best point has a LOWER
    hotspot precision than primary (possible once thresholds below primary's are searched) is skipped as well
    (`attempts[i].precision_below_primary`), so `high_prec` never has a lower OOF hotspot precision than `primary`.
  * `cliff_safe`: per IR domain lower `t_anom` within `t_anom_span` subject to loss <= `variants.cliff_safe.max_loss`;
    gate on; rescue forced on with the best-recall grid point within the loss budget (objective and subset p10,
    re-checked with the gate on; if no grid point passes, the best-objective point is used and the report flags
    `rescue_point_feasible: false` / `feasible: false`).
* `final` writes `configs/stage5_v2_params.json` (primary; `{"version", "global", "EO", "IR_gray", "IR_pseudo",
  "meta": {variant, text_score, objective: {A, B, B_all, mix}, guard, subset_p10, eo_oof_leaky_v1: true,
  eo_frozen_to_v1, vlm_oof_leaky, array, folds, smoke, fingerprints, created}}`; `EO` may be accompanied by a top-level
  `lr` block only if the inherited v1 EO parameters use `score_mode: learned`),
  `configs/stage5_v2_{high_prec,cliff_safe}_params.json`, `oof/stage5_{pred_*.json, pred_meta_*.parquet,
  image_stats_*.parquet}` (pred json keyed `key` for view orig and `key#agc` for view agc; meta =
  `meta_frame_v2`: v1 columns + `view, domain, s_fuse, n_det, gate_fire, rescued, u3, v3_zmax, v3_d95_n, geom_src,
  reason_src, vlm_src`; `v2_r` / `v2_rank` hold `v3_score` and its in-image rank; image_stats = v1 columns + `view,
  domain, array, segment`), `diagnostics/stage5_v2_search.json` (top-level keys `init, search, blocks, refine,
  select, gate, rescue, ablation, variants, final, params`; `ablation` / `gate` / `rescue` are per domain). It raises
  if the engine and `fastscore` differ by more than 1e-9 on A or B. (It does NOT write `fill_request.parquet`; that is `s5v2_submit --steps plan`.)

### 9.6 Cliff guard (`s5v2_guard.py`, WP-H)
```python
def protected_set(name: str) -> pd.DataFrame      # key, poly, src_reason, origin
def apply_verbatim(sub: dict, meta: pd.DataFrame, name: str, p: dict) -> tuple[dict, pd.DataFrame]
def apply_guard(sub: dict, meta: pd.DataFrame, names: list[str], p: dict) -> tuple[dict, pd.DataFrame]
def guard_coverage(sub: dict, name: str, p: dict) -> dict    # {n, n_covered, n_verbatim, missing: [...]} (+ n_missing,
                                                             # verbatim_share, covered_share; `missing` capped at 20;
                                                             # n_set = size of the set, n_absent = its objects on
                                                             # images that are not keys of `sub`; `--steps write`
                                                             # refuses a file with probeC_gray n_absent > 0)
def uniform_hedge() -> str                        # H0 of section 8.4
```
Protected sets (all on TEST, IR):
* `probeC_gray`: the 179 hotspot objects of `inherited/v1_subs/probeC.json` on gray images (the 139 probeC rescues
  + the 40 v1 primary gray hotspots). This is the set whose presence took F1_TEXT from 0 to 0.9656.
* `v1_primary_pseudo`: the 87 hotspot objects of `inherited/v1_subs/primary.json` on pseudo-colour images.
* `v2_probeC_rule`: v2 gray test candidates with legacy `v2_zknn >= guard.v2_probeC_rule.z` and in-image rank <=
  `rank` (the probeC rule recomputed on v2 candidates).
* `probeC_pseudo_supported`: probeC pseudo hotspots whose best-IoU v2 candidate (IoU >= 0.5) has
  `max(f_anom_seg, f_anom_obb, f_anom_obbg) >= guard.pseudo_supported_min`.

**`probeC_gray` is VERBATIM** (`apply_verbatim`, every variant and every ladder file): F1_TEXT 0.9656 was obtained
with probeC's own geometry and its own sentences (88 of them H0), nobody knows which of those pairs lifted the
cliff, and `IoU(v2 box, probeC box) >= 0.5` does not imply IoU >= 0.5 with the hidden GT. So for each object `g` of
the set: every v2-emitted IR object (any label) with IoU >= `guard.iou` with `g` is REMOVED and `g` is appended
unchanged (points, label `hotspot`, reason = `g`'s sentence), meta `reason_src = 'guard_v1_verbatim'`,
`guard = 'probeC_gray'`. Verbatim objects are never touched afterwards (no count guard, no fill, no cross-modal
rewrite, no coverage rewrite). `guard_coverage("probeC_gray")` = share of the 179 present with identical points.

**Other sets** (`apply_guard`, probeD `relabel` logic generalised) for each protected object `g`: skip if an emitted
hotspot covers more than `guard.cover` of `g`'s area or has IoU >= `guard.iou`; else relabel the emitted
`solar_panel` with the best IoU >= `guard.iou` (keeping the v2 points; meta keeps its `cand_id`); else append `g`'s
own polygon as a hotspot (`cand_id = -1`). These objects are marked `guard = <set>`, `reason_pending = True` and
get their sentence from `S5_fill` like any other emitted hotspot; only if no `reason_mbr` row exists at write time
(fill failure) does the object take `g`'s original sentence (`reason_src = 'guard_v1'`, or `'guard_v1_hedge'` when
that sentence is H0). Variant -> sets: `stage5.guard.{primary, high_prec, cliff_safe}`.

### 9.7 Submit, report, audit (WP-H)
`s5v2_submit.py --steps plan|write [--variants primary,high_prec,cliff_safe] [--no-ladder]`.

**`--steps plan`** (step `S5_plan`, CPU), per variant:
1. test `predict` with the variant's params.
2. `apply_verbatim("probeC_gray")`, then `apply_guard` with the variant's other sets.
3. **Count guard** (`stage5.count_guard`, ALL variants, ranges per variant): `n` = IR_pseudo hotspots after step 2.
   While `n > range[1]`, tighten ONE notch and redo steps 1–2 for IR_pseudo, in this order: raise `g_u` to the next
   value of `stage5.gate.u_min` (until exhausted), then `g_t_det` along `stage5.gate.t_det`, then `g_k` along
   `stage5.gate.k`, then `gate = False`, then `rescue = False`, and only then `t_anom += 0.01` (up to 0.95).
   (`is_anom = s_fuse >= t_anom OR gate_fire`: moving `t_anom` alone cannot bound a gate-driven flood.) While
   `n < range[0]`: `t_anom -= 0.01` (down to 0.05). Stops at the first `n` inside the range, or with a WARN
   `count_guard_unreachable` when (a) the knobs are exhausted, (b) one notch moves `n` across the whole range, or
   (c) the hotspots owed to the guard sets alone (objects with `guard != ""`, which no knob removes) already exceed
   `range[1]` — tested BEFORE each tightening notch, so no notch is spent on a count that cannot come down. When
   unreachable, the visited state closest to the range is kept (ties: the least modified one, i.e. notches that
   changed nothing are undone). Records `count_guard: {enabled, range, before, after, steps: [{param, value, n}],
   params_after, count_guard_unreachable, reason, guard_floor, kept_step}`. Uses counts only.
   Smoke runs keep it ENABLED with tiny ranges (`smoke.stage5.count_guard`: primary [4, 8], high_prec [8, 20],
   cliff_safe [10, 30]) so both directions of the loop run on real engine output; the smoke counts mean nothing.
4. Writes `SCRATCH/stage5/submit_plan/{name}.json` (objects with `reason = ""` where pending),
   `{name}_meta.parquet` (the `meta_frame_v2` columns + `guard, reason_pending, xm_e, guard_reason, fill_ref,
   fill_id, base_src`; one row per object, `obj` = index in the json list) and `{name}_info.json` (guard and
   count-guard bookkeeping, read back by `--steps write`).
Then the **ladder** files are planned from the primary plan (unless `--no-ladder`; `stage5.ladder.enable`). Each
rung changes ONE thing relative to the previous, so that leaderboard feedback is attributable (the LB-verified
panel 0.9305 / crack 0.8718 / TEXT 0.9656 all belong to v1 geometry):

| file | content |
|---|---|
| `sub_v2_L1_pseudo_only` | `probeC.json` verbatim; ONLY on the 200 pseudo-colour images the labels of the v1 objects are re-decided by v2: each primary-plan pseudo hotspot relabels the base object with best IoU >= `guard.iou` to `hotspot` (v2 reason, pending); base pseudo hotspots matched by no v2 hotspot go back to `solar_panel`; v2 hotspots without a base object are dropped (counted); then the primary variant's non-verbatim guard sets (`stage5.guard.primary`) are re-applied to the pseudo-colour images with `apply_guard`'s rule, so a protected hotspot the primary plan only covers (cover > `guard.cover`, IoU < `guard.iou`) is not lost by the mapping (`pseudo_guard` counts). Geometry, gray IR, EO untouched |
| `sub_v2_L2` | L1 + on gray images each primary-plan non-verbatim hotspot relabels the best-IoU v1 panel (v1 geometry); the 179 stay verbatim |
| `sub_v2_L3` | all IR objects from the primary plan (v2 IR geometry); EO objects verbatim from `probeC.json` |
| (`L4`) | = `sub_v2_primary` (adds EO consensus geometry); not written twice |

Finally `SCRATCH/stage5/fill_request.parquet` (schema in 8.3) = union over all planned files of the IR hotspots
with `reason_pending` or without a `reason_mbr` row having `vlm_src in {v2_infer, v1_cache}`; verbatim objects are
never requested. One row per `(key, cand_id)`, or per `(key, polygon)` when `cand_id = -1`; `fill_id` is assigned
by `S5_fill`, which also writes `SCRATCH/stage5/fill_result.parquet` (request columns + `fill_id`, ...).

**`S5_fill`** (GPU, section 8.3) runs between the two steps.

**`--steps write`** (step `S5_submit`, CPU), per planned file:
1. Reasons: `s5v2_submit.ReasonTable` (the `ReasonLookup` mapping of WP-F, read straight from
   `test_preds/reason_mbr.parquet`) by `(key, cand_id)` (view orig) or, for a polygon without candidate, by the
   filled row of the same key whose polygon (`key, fill_id, poly` of `stage4_features.parquet` /
   `fill_result.parquet`) is identical or has IoU >= 0.98 -> sentence, `reason_src` (`vlm+clf+xm` / `clf+xm`),
   `vlm_src`, `cause_probs`, `xm_e`. Missing row -> guard objects take `g`'s sentence (section 9.6), the others the
   v1 `choose_reason` fallback (`stage3_mbr` / `prior`) — counted as hedge; cannot happen when `S5_fill` succeeded.
2. **Cross-modal sentence constraint** (non-verbatim IR hotspots with `xm_e`): if
   `cluster_of_sentence(reason, "hotspot", allow_live=False) == "hotspot_1"`, re-select with v1 `mbr_select` on the
   row's `cause_probs` with `hotspot_1` set to 0 and renormalised (uniform over the others if all zero), over
   candidate sentences whose cluster is not `hotspot_1`; `reason_src += '+xmc'`. This is what makes "contradictions
   = 0" hold by construction; the number of rewrites is reported (`xmc_n`).
3. **Cause coverage** (`stage5.cause_coverage`; default variants `[cliff_safe]`, as v1 enabled it only there):
   `out = enforce_cause_coverage(view_preds, view_metas, min_per_cause, min_p)` where the view contains ONLY the
   non-verbatim IR hotspots (so EO cracks and verbatim objects can never be rewritten) and excludes `xm_e` objects
   from becoming `hotspot_1`; `out["preds"]` is merged back; every object in `out["changes"]` gets
   `reason_src = 'coverage'` (not a hedge: a deliberate bank sentence).
4. v1 `validate` + `write_submission` + `official_check` -> `submissions/sub_v2_{primary,high_prec,cliff_safe}.json`,
   `submissions/sub_v2_{L1_pseudo_only,L2,L3}.json`, `submissions/SHA256SUMS.txt`,
   `test_preds/stage5_pred_meta_{name}.parquet`, `diagnostics/stage5_v2_submit_stats.json`: per file and domain:
   objects, hotspots, cracks, images with hotspot, gate / rescue / guard / verbatim counts, `count_guard`,
   `hedge_rate`, `hedge_n`, `vlm_cover`, `verbatim_h0_n`, `eo_hedge_n`, `contradictions`, `xmc_n`, `coverage_n`,
   emitted sentences per hotspot cluster, guard coverage of all four protected sets, the recommended upload order
   `L1 -> L2 -> L3 -> primary` ("stop at the last rung that did not drop"). Never uploads.

* `s5v2_audit.py` (step `S5_audit`, BEFORE the report) -> `diagnostics/v1_vs_v2_test_audit/`: `counts.md/json`
  (per domain: hotspots, images with hotspot, per-image distribution for v0 / v1 primary / probeB / probeC / every
  v2 file; pairwise IoU >= 0.5 agreement matrix of hotspot sets), `named.json` (per image of `audit.named`: hotspot
  count per file + PASS/FAIL), `vis/{stem}_{variant}.jpg` for the named images and `n_vis_random` random pseudo /
  gray images (raw, detrend ch1, v1 probeC boxes, v2 boxes).
* `s5v2_report.py` (step `S5_report`, last) -> `diagnostics/v2_full_report.md` + `v2_report_data.json`: OOF A / B /
  B_all / mix per variant, per class, per strict fold, per group; v1 residual taxonomy (`residual_job`) for v2 and
  for `inherited/v1_stage5/oof_stage5_pred_primary.json` side by side; NEW geometry split per mod/class: for every
  GT with a dominant prediction at IoU >= 0.5: `corner_px` (mean / p90 corner distance after cyclic alignment) and
  `area_ratio` (pred / GT) -> acceptance check 4 (`corner_offset` loss sum v2 < v1 for EO and IR; EO is a
  like-for-like comparison, IR is flagged "different folds"; plus the OOF-vs-test label-free proxy of 6.3); fusion
  weights and gate/rescue params per domain; ablations (no gate, no rescue, snap off, `geom_src` mean vs consensus
  vs edge, detector-only, classifier-only); the Stage-1 gates (incl. `detrend_effective`, `fallback`), Stage-2
  (`r2_skip`), Stage-3 / Stage-4 summaries; the honesty table of section 12; the acceptance table of section 14
  filled from `stage5_v2_submit_stats.json`, `named.json` and its own geometry numbers. `STAGE_5.DONE` after it.
  The OOF scores are recomputed here with v1 `fastscore` from `oof/stage5_pred_{variant}.json` (text = bank matrix
  `S`, exact; non-bank sentences score 0 and are counted) and the search's own objective (`params["meta"]`) is
  quoted next to them. `v2_report_data.json` = `{oof, oof_search_meta, residual, geometry, acceptance: {"1".."6"},
  params, stages, warnings}`. `STAGE_5.DONE` is written only when every expected submission (three variants +
  ladder files when enabled) is in the stats file and on disk and all three OOF prediction files were scored;
  otherwise the report is still written, a `STAGE_5.DONE` left by an earlier complete run is removed, and the script
  exits 3. GT / prediction pairs whose `corner_metrics` are not finite are counted (`n_degenerate`), not averaged;
  a modality without any matched pair gets `acceptance["4"][mod]` without the `corner_px_*` keys (status `INFO`).
  Rendering rules: the per-domain blocks of `stage5_v2_search.json` (`ablation`, `gate`, `rescue`, `variants.*`,
  `select.domains`) get one table per domain (grid tables capped at the 20 best-objective rows, with the total
  stated); the Stage-1 gate rows shared by `thermal_v3_validation.json` and `ir_detrend_validation.json` are
  listed once; a named image outside the run (smoke) is shown as such, never as PASS.

---------------------------------------------------------------------------------------------------------------------
## 10. Driver `run_v2.sh` (WP-A)

Copy of `run_v1.sh` (helpers `add`, `run_step`, `gpu_acquire`, `gpu_wait`, `finish_stage`, dry-run, self-tee,
`gpu_monitor.sh` from `V1_SRC`), with: `PLAN_MAIN = dirname(src)` = plan_v2; flags `--smoke` (tree
`$ROOT/plan_v2_smoke`, refuses to write into plan_v2, requires `plan_v2/logs/{STAGE_0,STAGE_1}.DONE`, refuses
`--schedule full`), `--plan DIR`, `--folds`, `--from/--to/--only S` (S in `0 1 2 3 4 5 V`), `--force` (with
`--only`, and only with it: clears that stage's step flags + STAGE flag; `--force` is passed on to `S0_setup` and
`S1_cache` only, and with `--only 1` the driver first deletes the `S1_thermal` products — `cache/thermal_v3_*`,
`diagnostics/thermal_v3_validation.*`, `diagnostics/ir_detrend_validation.json`, `diagnostics/vis_detrend_vs_v1/` —
because `s1v2_thermal.py` has no `--force` and must re-validate the rebuilt caches; stages 2–5 keep their own
resumable outputs), `--no-gpu-lock`, `--retries N`, `--workers N`,
`--dry-run` (prints the table +
`v2_run_stage.py eta --print`), `--schedule reduced|full` (exports `AICUP_V2_SCHEDULE`). Per-step flags
`logs/run_v2/<id>.DONE`, logs `logs/run_v2_steps/<id>.log`, plan `logs/run_v2_plan.tsv`, `logs/run_v2.log`, stage
flags `logs/STAGE_{0..5}.DONE`, `STAGE_V2_CHECK.DONE`. Exports `AICUP_PLAN`, `AICUP_SMOKE`,
`AICUP_GPU_LOCK_HELD=1`, `PYTHONDONTWRITEBYTECODE=1`; runs every `cpu` step with `CUDA_VISIBLE_DEVICES=""` (R10).
rc 2/3/130/143 never retried; `V_check` is never retried; step and stage flags are written atomically (tmp + mv).
In smoke, stages 0 and 1 are not registered. Steps whose command depends on the
schedule (`S4_vlm_train_f{k}`) are registered only in `retrain` mode.
Launch on biglaptop: `cd ~/aicup/plan_v2 && nohup bash src/run_v2.sh > /dev/null 2>&1 &` (self-logging).
Recommended sequence: `bash src/run_v2.sh --to 1` (≈ 15 min CPU; read the Stage-1 gates, section 5.5), then the
full run. After the run, results are pulled to the local repo (PLAN §2 places the artefacts in the local
`plan_v2/`), without caches or checkpoints:
`rsync -a biglaptop:aicup/plan_v2/{submissions,diagnostics,configs,splits,logs} /home/joe/桌面/aicup/plan_v2/`.

Registry (`add ID STAGE EST_FULL_MIN EST_SMOKE_MIN kind CMD`; B in seg/obb/obbg, k in folds, `reduced` schedule;
estimates derive from the measured v1 timings quoted in v2.yaml):

| id | stage | full min | smoke min | kind | command |
|---|---|---|---|---|---|
| `S0_setup` | 0 | 3 | – | cpu | `s0v2_setup.py` |
| `S1_cache` | 1 | 4 | – | cpu | `s1v2_cache.py --workers W` |
| `S1_thermal` | 1 | 8 | – | cpu | `s1v2_thermal.py --workers W` |
| `S2_r1_data_f{k}` | 2 | 0.7 | 0.1 | cpu | `s2v2_data.py --round 1 --folds k --workers W` |
| `S2_r1_train_{B}_f{k}` | 2 | seg 35 / obb 33 / obbg 23 | 0.9 | gpu | `s2v2_detect.py --round 1 --branch B --folds k --steps train` |
| `S2_r1_oof_{B}_f{k}` | 2 | 0.5 | 0.3 | gpu | `... --steps infer_oof` |
| `S2_r1_test_{B}_f{k}` | 2 | 0.6 | 0.1 | gpu | `... --steps infer_test` |
| `S2_r1_cands` | 2 | 3 | 0.2 | cpu | `s2v2_candidates.py --round 1 --mods IR --which oof,test --views orig --steps fuse` |
| `S2_pseudo` | 2 | 0.5 | 0.1 | cpu | `s2v2_pseudo.py` |
| `S2_r2_data_f{k}` | 2 | 0.7 | 0.1 | cpu | `s2v2_data.py --round 2 --folds k` |
| `S2_r2_train_{B}_f{k}` | 2 | seg 15 / obb 11 / obbg 11 (≈ 0.2 when `r2_skip`) | 0.7 | gpu | `s2v2_detect.py --round 2 --branch B --folds k --steps train` |
| `S2_r2_oof_{B}_f{k}` | 2 | 1.0 | 0.3 | gpu | `... --steps infer_oof,infer_agc` |
| `S2_r2_test_{B}_f{k}` | 2 | 0.6 | 0.1 | gpu | `... --steps infer_test` |
| `S2_r2_merge` | 2 | 0.3 | 0.1 | cpu | `s2v2_detect.py --round 2 --folds ALL --steps merge` |
| `S2_corner_study` | 2 | 6 | 0.2 | cpu | `s2v2_candidates.py --round 2 --mods EO,IR --steps study` |
| `S2_cands` | 2 | 2 | 0.1 | cpu | `s2v2_candidates.py --round 2 --mods EO,IR --which oof,test --views orig,agc --steps fuse` |
| `S2_report` | 2 | 1.5 | 0.1 | cpu | `s2v2_candidates.py --round 2 --steps report` |
| `S3_crops` | 3 | 8 | 4.7 | cpu | `s3v2_crops.py --workers W` |
| `S3_train_convnext_f{k}` | 3 | 6 | 0.8 | gpu | `s3v2_train.py --folds k --archs convnext` |
| `S3_train_swin_f{k}` | 3 | 18 | 0.6 | gpu | `s3v2_train.py --folds k --archs swin` |
| `S3_predict_f{k}` | 3 | 18 | 9 | gpu | `s3v2_infer.py --steps predict --folds k` |
| `S3_assemble` | 3 | 5 | 0.2 | cpu | `s3v2_infer.py --steps assemble,ablation` |
| `S4_features` | 4 | 1.5 | 0.4 | cpu | `s4v2_features.py` |
| `S4_clf` | 4 | 3 | 0.1 | cpu | `s4v2_clf.py` |
| `S4_vlm_plan` | 4 | 0.3 | 0.1 | cpu | `s4v2_vlm.py --steps plan` |
| `S4_vlm_train_f{k}` (retrain mode only) | 4 | 30 | – | gpu | `s4v2_vlm.py --steps train --fold k` |
| `S4_vlm_a{j}` (j in test_adapters) | 4 | 32 | 2.1 | gpu | `s4v2_vlm.py --steps infer --adapter j` |
| `S4_vlm_merge` | 4 | 0.3 | 0.1 | cpu | `s4v2_vlm.py --steps merge` |
| `S4_mbr` | 4 | 0.5 | 0.1 | cpu | `s4v2_mbr.py` |
| `S5_search` | 5 | 35 | 1.1 | cpu | `s5v2_search.py --workers W` |
| `S5_plan` | 5 | 3 | 0.1 | cpu | `s5v2_submit.py --steps plan` |
| `S5_fill` | 5 | 19 | 0.3 | gpu | `s4v2_vlm.py --steps fill` |
| `S5_submit` | 5 | 1 | 0.1 | cpu | `s5v2_submit.py --steps write` |
| `S5_audit` | 5 | 1 | 0.1 | cpu | `s5v2_audit.py` |
| `S5_report` | 5 | 2 | 0.1 | cpu | `s5v2_report.py` |
| `V_check` | V | 1 | 0.1 | cpu | `v2_run_stage.py check` |

Budget (`reduced`, 5 folds): S0 3 + S1 12 + S2 701 (round 1: 5·(0.7 + 91 + 1.5) + 9 = 475; mining 3.5; round 2:
5·(0.7 + 37 + 3) + 9 = 212.5; fusion 9.8) + S3 223 + S4 70 + S5 61 + V 1 = **1071 min ≈ 17.9 h** (GPU ≈ 16.2 h);
with the per-package remote smokes and retries (20–30 min) plan for **≈ 19 h**. `r2_skip` (section 6.4) removes
≈ 3 h. Basis: IR seg 91–95 s/epoch and obb 67 s/epoch measured on 1511 images, scaled x1.08 (round-1 set ≈ 1631
images) and x1.45 (round 2 with a full pseudo-label set, hard-negative repeats and `pl_agc` twins), + 1.5–2 min
start-up per run; `S5_fill` = `fill_max_rows` 1000 × 0.49 s × 2 adapters + two model loads (0.485 s/row measured on v2 prompts in the smoke `S4_vlm_a0`, bs 4; Stage-4 CPU steps from v1 `timing.jsonl`: features 29 s, clf 143 s, mbr 4 s); v1 convergence (fold 0
`results.csv`): IR seg box mAP50-95 0.988 at epoch 20 of 35 (0.991 final), IR obb 0.9925 at epoch 20 of 50 (0.994
final). `full` schedule (sum of the registry, `--schedule full --dry-run`): round 1 ≈ 15.5 h + round 2 from scratch
≈ 20.5 h + Stage 3 ≈ 5.5 h (8 epochs, 6000 normals) + Stage 4 ≈ 4 h (5 strict-fold adapters retrained, 5 test
adapters) + Stage 5 ≈ 1.5 h -> ≈ 48 h.

`v2_run_stage.py`: `plan-vars` (shell assignments `PV_*` read by the driver: schedule, VLM mode, test adapters,
folds, `run.*` defaults and the schedule-dependent estimates); `eta --mode --from --to [--print]` (v1 logic on
`run_v2_plan.tsv` / `logs/run_v2/`);
`check [--strict]` -> `diagnostics/run_v2_check.json`, exit 1 on FAIL (fork of v1 `run_check` / `Checker`;
`--strict` only turns the hedge-rate WARN into a FAIL). `--folds` restricts the per-fold steps (smoke: also
exported as `smoke_folds` through `AICUP_V2_SET`; full: with a fold SUBSET only the per-fold steps `*_f{k}` run and
the driver stops, rc 0, before the first pending aggregate step of stages 2–V — an aggregate built from some of the
folds would be flagged done and silently reused by the later full run; re-run without `--folds` to continue).
Machine-readable inputs the check relies on (WP-H writes them): `stage5_v2_submit_stats.json` has one dict per
written file, keyed `primary` | `sub_v2_primary` | `sub_v2_primary.json` (top level or under `files` /
`submissions`), containing the keys `contradictions`, `hedge_rate`, `vlm_cover` at any depth (numbers or per-domain
dicts; a sub-tree or dict key named `EO` is ignored for `hedge_rate` / `vlm_cover`; missing `contradictions` = FAIL);
`test_preds/stage5_pred_meta_{name}.parquet` with `label, reason, reason_src, xm_e` (contradictions are recomputed
from it); `v2_report_data.json["acceptance"]["4"]["EO"] = {corner_offset_v1, corner_offset_v2, corner_px_v1,
corner_px_v2}` (absent -> WARN "not machine-readable"); `data.yaml` val entries whose item names are the plain
strict-fold stems; every stage script writes its own `STAGE_{1..5}.DONE` (else the driver exits 4). Shared
Stage-0/1 inputs are read from `V2_MAIN` (section 1.1). Checks:

| check | level |
|---|---|
| every table of sections 6–9 exists with the listed columns and dtypes; no NaN in key / probability columns; quads valid (area >= 1; degenerate RAW quads are counted, not failed); `(key, view, cand_id)` unique | FAIL |
| OOF candidates with `mod == "IR"`: `fold == V.fold_of()[stem]` and `fold_src == "strict"`; EO rows `fold_src == "v1"` | FAIL |
| no test stem and no `pl__` item in any `data.yaml` val list; pseudo-labelled stems ⊂ test stems | FAIL |
| EO `cand_id` set == v1 EO `cand_id` set; EO `geom_fallback` image share <= `candidates.eo_fallback_max` | FAIL |
| all written submissions pass `make_submission.py --check` | FAIL |
| `probeC_gray` verbatim coverage = 100 % in every submission (acceptance 5) | FAIL |
| cross-modal contradictions = 0 in every submission (acceptance 3) | FAIL |
| IR hedge rate <= `check.max_hedge_rate` (IR_gray / IR_pseudo only, verbatim objects excluded; EO reported) | WARN (FAIL with `--strict`) |
| `vlm_cover >= check.min_vlm_cover` (1.0) | WARN |
| `named.json`: `must_hit` images have >= 1 hotspot and `must_be_empty` have 0, per variant (acceptance 2); `warn_only` images (test_017) | FAIL / WARN |
| primary IR_pseudo hotspot count inside `check.pseudo_hotspots` (acceptance 1); `count_guard_unreachable` | WARN |
| acceptance 4: OOF `corner_offset` loss sum and mean `corner_px` of v2 below v1 for EO; `geom_direction_mismatch` | WARN |
| every hotspot cluster has >= 1 emitted sentence over IR: `cliff_safe` | FAIL; other files WARN |
| Stage-1 HARD gates passed; `fallback`, `detrend_effective`, `r2_skip` reported | FAIL / info |
| v1 manifest, fail scope + `src/*.py` hashes unchanged; `write_guard_violations.log` empty (acceptance 6) | FAIL |
| v1 manifest, warn scope changed (file list) | WARN |

---------------------------------------------------------------------------------------------------------------------
## 11. Work packages (disjoint file ownership)

Files are relative to `plan_v2/`. "Remote smoke" commands run on biglaptop from `~/aicup/plan_v2` after
`rsync -a plan_v2/{src,configs,tests} biglaptop:aicup/plan_v2/`, with
`export PYTHONDONTWRITEBYTECODE=1 AICUP_SMOKE=1 AICUP_PLAN=~/aicup/plan_v2_smoke PY=~/aicup/.venv/bin/python`
(WP-A's Stage-0/1 commands are the exception, see there). GPU smoke commands are prefixed with
`flock /tmp/aicup_gpu.lock env AICUP_GPU_LOCK_HELD=1`; CPU ones with `CUDA_VISIBLE_DEVICES=""`. Packages C–H smoke
only after the FULL (not smoke) stages 0–1 exist in `~/aicup/plan_v2` (run by WP-A: `env -u AICUP_SMOKE -u
AICUP_PLAN bash src/run_v2.sh --to 1`, ≈ 15 min CPU, no GPU) and, per package, after the upstream smoke tables exist
(order C -> D -> E -> F -> G -> H; `bash src/run_v2.sh --smoke --to N` runs the chain). CPU unit tests run locally:
`python plan_v2/tests/test_*.py`.

### WP-A — foundations, Stage 0, driver, check
* Owns: `src/v2common.py`, `src/s0v2_setup.py`, `src/run_v2.sh`, `src/v2_run_stage.py`, `configs/v2.yaml` (initial
  content already written by the architect; A maintains it — other packages request keys, they do not edit),
  `tests/_env.py`, `tests/test_v2common.py`, `tests/test_folds_strict.py`.
* Exposes: section 1.2 exactly; section 4 CLI; section 10. Runs `--to 1` on biglaptop once WP-B has landed.
* Unit tests: path separation (`V.V2 != V.V1`, import refused when `AICUP_PLAN` = plan_v1); write guard: raises on
  `open(V.V1/"x", "w")`, on `os.open(V.V1/"x", os.O_WRONLY | os.O_CREAT)`, on a new `os.mkdir` under V1, NOT on
  `mkdir(exist_ok=True)` of an existing V1 dir, NOT on `os.symlink(V.V1/"cache", V.INH/"l")`, NOT on a sibling
  `plan_v1_smoke/x`; importing a v1 module leaves no `__pycache__` in `V1_SRC` (`sys.dont_write_bytecode`);
  `write_json(path, obj)` order; `cfg()`: with `SMOKE=1`, `cfg()["stage2"]["r1"]["epochs"] == {seg: 1, obb: 1,
  obbg: 1}`, `AICUP_V2_SET` wins, SMOKE + `full` raises; `domain_of`; `pl_fold` determinism; strict assignment on a
  synthetic 3-group / 20-segment table: 0 split segments, every fold has both anomaly kinds; manifest diff
  classifies a change under `diagnostics/` as WARN and under `oof/` (inherited link target) as FAIL and ignores
  `__pycache__`.
* Remote smoke: `env -u AICUP_SMOKE -u AICUP_PLAN $PY src/s0v2_setup.py` (the real Stage 0; 3 min; verifies
  `0/166`, writes `plan_v2/logs/STAGE_0.DONE`), then `bash src/run_v2.sh --dry-run` and
  `bash src/run_v2.sh --smoke --dry-run` (< 10 s each).

### WP-B — IR preprocessing, AGC simulation, thermal_v3, Stage 1
* Owns: `src/v2_preproc.py`, `src/thermal_v3.py`, `src/s1v2_cache.py`, `src/s1v2_thermal.py`,
  `tests/test_v2_preproc.py`, `tests/test_thermal_v3.py`.
* Exposes: sections 5.2–5.5 signatures; `FEATURE_COLS_V3`, `AUX_COLS_V3`, `LEGACY_COLS`, `SLOG_COLS_V3`.
* Unit tests (synthetic 640x512 arrays of a 6x8 module grid with known quads): `module_scale` with quads returns
  the grid's short / long side and `sigma_rel` = `sigma_mult`; the mask fallback is used when no quads are given; a
  linear half-image warm gradient of +30 gray levels gives `|median ch1 − 128| <= 12` on every module; the SAME scene
  rendered at IQR 35 and at IQR 57 (gain x1.63) gives ch1 maxima of a 30 % hot blob within 15 % of each other
  (gain-invariant normalisation); an 8-px-wide hot strip survives ch2 (`d1 <= open_max_px`); `agc_sim` leaves the
  mask unchanged, yields `iqr_post` within ±15 % of the drawn `iqr_target` and `frac240_pre` within ±1 % of
  `clip_frac` (whenever the knee `k2` is not at a limit) on a train-like histogram, and never compresses
  (`k >= 1`); a uniformly warmer module has `v3_hot_excess <= 0.02`; with all module peaks saturated at 253
  (junction dots) `v2_zknn` of the hot module is 0 while `v3_zmax >= 6` and `v3_hot_excess >= 0.1`, and a normal
  module has `v3_hot_excess <= 0.01`; a 2-module image gives all kNN z's = 0; feature order invariance under quad
  permutation; `ecdf_levels` picks the `IR_pseudo_test` reference for `("IR_pseudo", "test")` and applies the
  `fallback` max; with `build_reference` `u3_raw >= 0.95` is 5 % of the reference population.
* Remote smoke: `$PY src/s1v2_cache.py --limit 40 --workers 8` and `$PY src/s1v2_thermal.py --limit 40` with
  `AICUP_PLAN=~/aicup/plan_v2_smoke` (with `--limit` both write under `V.SCRATCH/s1_limit/` instead of `V2_CACHE`
  and skip the HARD gates; < 2 min, CPU).

### WP-C — IR datasets and detectors
* Owns: `src/s2v2_data.py`, `src/s2v2_detect.py`, `tests/test_s2v2_data.py`.
* Exposes: sections 6.1–6.2 signatures and CLIs; the raw-poly part schema; `merge_parts`.
* Unit tests: `plan_items` on a fake fold: no `pl__` name and no test stem in val, `crossfit` excludes
  `pl_fold == fold`, AGC share in [0.40, 0.50] on a v1-sized fold, determinism; `run_dir` / `ckpt_dir` are pairwise
  distinct over 3 branches x 2 rounds and `v2_train_args` returns that `project/name`, the branch's
  `imgsz/batch/workers/cache`, the round's `close_mosaic`, `seed = cfg.seed + fold`, and `hsv_* = bgr = 0` (v1
  `stage2_detect` is imported with a stubbed v1.yaml in the temp root); `blackout` zeroes exactly the quad;
  `r2_skip` makes `train` link the round-1 weights (filesystem-only test); part-name round trip `part_path` <->
  regex `IR_{branch}_r{round}_f{k}[_agc]`.
* Remote smoke: `$PY src/s2v2_detect.py --round 1 --branch obbg --folds 0 --steps data,train,infer_oof,infer_test`
  (8 round-1 / 2 round-2 epochs at 512 px on 40 stems: 1-epoch detectors emit only noise, so no test image gets
  ready and the `pl` / held-out paths never run; ≈ 2 min GPU). `bash src/run_v2.sh --smoke --only 2` is driven by WP-D.

### WP-D — candidates, corner consensus, edge refinement, pseudo-labels
* Owns: `src/v2_corner.py`, `src/s2v2_candidates.py`, `src/s2v2_pseudo.py`, `tests/test_v2_corner.py`,
  `tests/test_s2v2_pseudo.py`.
* Exposes: sections 6.3–6.4; pure functions `classify_modules(df_K: pd.DataFrame, domain: str, cfg: dict) ->
  pd.Series` (pl_kind), `image_ready(df_K, df_all, cover_iou, cfg) -> bool`, `select_used_det(images, cfg) ->
  images + eligible / priority / used_det`, `r2_skip(images, cfg) -> bool`, `eo_refuse_image(rows, v1_cands, cfg,
  img_gray=None, corner=None) -> (df, fallback: bool)` (`cfg` = `V.cfg()` or, for the pseudo functions, its
  `stage2.pseudo` section).
* Unit tests: consensus of 20 jittered copies (σ = 0.5 px) of a quad plus 3 outliers shifted 6 px has corner error
  < 0.25 px while the plain weighted mean has > 0.6 px; with 4 members at most 1 is trimmed; `n < min_n_trim`
  equals the weighted mean; degenerate member dropped; fallback to `ref` below `min_iou_ref = 0.9`; `edge_refine`
  recovers a 1.0 px inward shift on a synthetic bright rectangle within 0.25 px and returns 0 shift on a flat
  image; EO re-fusion on a synthetic image: a low-conf (0.015) stray row forms a cluster that is dropped AFTER
  fusing (cluster count matches), and pre-filtering it would change the result; `classify_modules` truth table
  (pos with / without `require_v0`, hardneg, amb by detector, amb by heat with silent detectors, panel);
  `used_det` with `amb.max_frac`; `r2_skip` threshold.
* Remote smoke: `$PY src/s2v2_candidates.py --selftest` (CPU, < 60 s, on 120 v1 EO OOF images: asserts
  `geom_fallback` share <= 1 % and reports mean r for `poly_mean` vs `poly`), then after WP-C smoke parts exist:
  `$PY src/s2v2_candidates.py --round 1 --mods IR --which oof,test --views orig --steps fuse && $PY
  src/s2v2_pseudo.py` (< 1 min).

### WP-E — Stage 3 classifier v3
* Owns: `src/s3v2_common.py`, `src/s3v2_crops.py`, `src/s3v2_train.py`, `src/s3v2_infer.py`,
  `tests/test_s3v2.py`.
* Exposes: section 7; `TAB_COLS_V3`; the `crop_cls_probs` schema (including inherited EO rows).
* Unit tests: `TAB_COLS_V3` has 25 columns and none of the banned names (`area`, `low_res_flag`, `ctx_rel_area`,
  `ctx_aspect`, `ctx_g_mean`, `v2_*`, `geo_*`, `v3_n_nb`, `v3_p50`, `v3_zmax`, raw `v3_d9x`, `n_modules`);
  `CropDatasetV3` returns a 25-dim tab vector whose first 9 entries change under jitter and whose last 16 do not;
  `twin_row` mapping on a fake table (gt by `(key, gt_idx)`, cand by IoU); epoch plan swaps ≈ `p_rt` of gt AND
  cand rows; fold-train pool never contains a fold-val stem nor a test row with `pl_fold == fold`; Platt cross-fit
  never uses the row's own fold and the IR_pseudo fit uses array images only (with the fallback); EO merge keeps
  v1 row count and `cand_id`s.
* Remote smoke: `$PY src/s3v2_crops.py --workers 8` (CPU, ≈ 30 s) then `$PY src/s3v2_train.py --folds 0 --archs
  convnext && $PY src/s3v2_infer.py --steps predict,assemble --folds 0 --archs convnext` (≈ 3 min GPU).

### WP-F — Stage 4 reasons
* Owns: `src/s4v2_common.py`, `src/s4v2_features.py`, `src/s4v2_clf.py`, `src/s4v2_vlm.py`, `src/s4v2_mbr.py`,
  `tests/test_s4v2.py`.
* Exposes: section 8; `p4(sect)`; `image_context(view, kind)`; `build_ctx_v2`; `prompt_text_v2`;
  `fuse_v2(Pc, Pv, prior, e, a, b, g, a_clf, g_clf, L1, L0, w_e1, w_e0, return_pre=False) -> np.ndarray`;
  `xmodal_table(gt_rows: pd.DataFrame, alpha: float) -> dict`; `pool_mask(df, cfg) -> pd.Series`;
  `ReasonLookup` (dict-like `(key, view, cand_id)` or `(key, fill_id)` -> namedtuple `(reason, reason_src, vlm_src,
  cause_probs: dict, xm_e)`; `.find(key, view, cand_id, poly)` resolves a polygon without candidate to its
  `(key, fill_id)` row by geometry) for WP-H; the `fill` step (`fill(request, runner=None, write=True)`).
* Unit tests: `fuse_v2` with `e = 0`, `w_e0 = 0` equals v1 `fuse`; with `e = 1`, `w_e1 = 1` and the OOF count
  table `{"hotspot_0": [199, 199], "hotspot_1": [2, 197], "hotspot_2": [0, 31], "hotspot_3": [17, 17]}` a clf
  posterior of 0.6 on `hotspot_1` flips to `hotspot_0` / `hotspot_3`, and with the default `w_e1 = 0.5` its
  `hotspot_1` mass strictly decreases; `xmodal_table` cross-fit excludes the fold; `pool_mask` union truth table;
  `image_context`: adding agc-view rows of a key does not change `i_n_mod` of its orig rows (and vice versa);
  `p4("mbr")` has `lambdas / cw_betas / blend / criterion`, `p4("clf")` has `hgb / lr_C / eps`; `S4.CKPT_DIR`
  points at `vlm_reason_v2`; `prompt_text_v2` contains neither "片太陽能模組" nor "low_res_flag" while v1
  `prompt_text` on the stripped `vp_*` dict takes the low-res branch when `low_res_flag = 1`; budget planner
  respects `infer_budget_h` and keeps the highest priorities; cache reuse picks IoU >= `reuse_iou` only within the
  same key; `fill` accepts a `cand_id = -1` polygon row (features built, VLM stubbed) and returns a `reason_mbr`
  row with `fill_id`.
* Remote smoke: `$PY src/s4v2_features.py && $PY src/s4v2_clf.py --skip-ablations && $PY src/s4v2_vlm.py --steps
  plan` (CPU, < 1 min), `$PY src/s4v2_vlm.py --steps infer --adapter 0` (GPU, ≈ 1.5 min incl. model load, budget
  0.03 h), `$PY src/s4v2_vlm.py --steps merge && $PY src/s4v2_mbr.py`; `--steps fill` is smoked with WP-H.

### WP-G — Stage 5 decision engine and search
* Owns: `src/s5v2_decide.py`, `src/s5v2_engine.py`, `src/s5v2_search.py`, `tests/test_s5v2_decide.py`.
* Exposes: section 9.1–9.5; `decide`, `resolve_params`, `V2_DEFAULTS`, `Evaluator`, `objective`, `meta_frame_v2`,
  the three param files.
* Unit tests: with `w_cls = 1`, `gate = False`, EO-style inputs the v2 `decide` reproduces v1 `decide` on a
  synthetic image; a candidate with `p_anom_cal = p_vis_cal = 0.02`, three localisers at 0.6 and `u3 = 0.99` is an
  anomaly with the gate and a panel without; rescue truth table (fails on `v3_n_nb = 1`, on `v3_d95_n` below the
  floor, on rank); gate tie rule picks the strictest point of a flat grid; `geom_src` outside `geom_allowed` is
  rejected; engine vs `fastscore.score_submission` agreement <= 1e-9 on a toy set with both views; IR_pseudo
  evaluation never mixes orig-view rows; `array_only` drops small-array images from TIoU but not from the text
  guard.
* Remote smoke: `$PY src/s5v2_search.py --workers 8` (CPU, ≈ 1.5 min).

### WP-H — guard, submissions, report, audit
* Owns: `src/s5v2_guard.py`, `src/s5v2_submit.py`, `src/s5v2_report.py`, `src/s5v2_audit.py`,
  `tests/test_s5v2_guard.py`.
* Exposes: section 9.6–9.7; `fill_request.parquet`; `corner_metrics` is imported from `v2_corner` (WP-D).
* Unit tests: `apply_verbatim` removes the overlapping v2 panel / hotspot and appends the protected object with
  identical points and sentence (`guard_coverage` verbatim 100 %); `apply_guard` relabels the best-IoU panel,
  appends (`cand_id = -1`) when no panel matches, skips when already covered; count guard on a fake predictor
  whose count is gate-driven: tightens `g_u` -> `g_t_det` -> `g_k` -> gate off before touching `t_anom`, ends
  inside the range, and reports `count_guard_unreachable` when impossible; `fill_request` contains guard-appended
  polygons and no verbatim object; sentence constraint: an `xm_e` object with a `hotspot_1` sentence ends in
  another cluster, contradictions = 0; coverage rewrite never touches cracks or verbatim objects and is not a
  hedge; hedge accounting (verbatim excluded, `guard_v1_hedge` counted); ladder L1 changes no geometry, no gray
  image and no EO object relative to the base; submission dict passes v1 `validate`.
* Remote smoke: `$PY src/s5v2_submit.py --steps plan`, `flock ... $PY src/s4v2_vlm.py --steps fill` (GPU, ≈ 1 min,
  8 rows), `$PY src/s5v2_submit.py --steps write && $PY src/s5v2_audit.py && $PY src/s5v2_report.py` (CPU, < 1 min;
  in smoke the protected sets are restricted to the smoke test stems), then `$PY src/v2_run_stage.py check`.

Dependency order for parallel implementation: everyone codes against this contract; A lands first; B, C, D, E, F,
G, H are independent at code level (they exchange only the tables and functions specified here).

---------------------------------------------------------------------------------------------------------------------
## 12. Honest evaluation statement (printed in `v2_full_report.md`)

| component | folds of the models behind its OOF | status |
|---|---|---|
| IR detectors r1 / r2, IR candidates (both views) | strict | honest w.r.t. GT (r2 fine-tunes the same fold's r1 weights; pseudo-labels are test images only) |
| pseudo-label distillation | — | **indirect leak, not removed**: round-1 test candidates fuse all 5 fold models, so the pseudo-labels a fold-k round-2 detector / v3 classifier trains on carry information from models j ≠ k that saw fold-k validation GT. `crossfit` only prevents self-prediction on test images. Expected small (labels are geometry + thresholded consensus); the R1-vs-R2 OOF delta in `stage2_v2_report.json` is therefore an upper bound of the true gain |
| IR classifier v3, `p_tab`, Platt calibration | strict, cross-fitted | honest (same caveat as above for pseudo-label rows) |
| IR cause classifier, fusion `(a, g)`, cross-modal table | strict, cross-fitted | honest, except `xm_e` uses EO v1 OOF `p_anom` (leaky, labelled) |
| VLM (`reuse_v1`) | v1 folds | OOF probabilities leaky -> only `b` uses them, capped at `b_max_leaky`; test inference leak-free |
| EO detectors, EO candidates, EO classifier, EO reasons | v1 folds (38/166 segments split) | **optimistic**; EO decision thresholds frozen to v1, only snap/offset geometry searched; EO rows are flagged `oof_leaky_v1` / `fold_src = v1` |
| corner consensus parameters, `geom_src` | OOF clusters have 4 (EO) / 6 (IR) sources, test clusters 20 / 30 | tuned in a different trimming regime than the one submitted; mitigated by the label-free OOF-vs-test proxy and `geom_allowed` (section 6.3), not removed |
| Stage-5 IR_pseudo domain | strict, on the AGC copy, TIoU on array images (>= 28 modules) | honest w.r.t. folds, but a SIMULATION of the pseudo-colour camera (ironbow + AGC + JPEG), not real pseudo-colour data; `u3` on test uses a test self-reference while OOF uses the simulated one |
| test rows of pseudo-labelled images | held-out fold model only (`pl_heldout`) | no self-prediction inflation of anomaly evidence |

Remaining known optimism even on strict folds: hotspot causes are confounded with 4 groups (G01–G04); `hotspot_2`
(G03) and `crack_2` (G07) are one physical module seen from several segments; cross-fold pairs at D < 0.12 between
different segments remain (segments are complete-linkage clusters).

---------------------------------------------------------------------------------------------------------------------
## 13. Deviations from PLAN.md (evidence-based)

D1. **Runtime**: PLAN's 10–14 h is not reachable with the faithful schedule (measured: ≈ 34 h of IR detector
    training alone). Default `schedule: reduced` (≈ 17.9 h, ≈ 19 h with smokes): round-1 epochs 20/26/18 (v1 curves
    plateau by epoch 20), round 2 = 6-epoch fine-tune from the same fold's round-1 weights instead of retraining
    from scratch (skipped entirely when too few pseudo-colour images qualify), Stage-3 `reduced` profile (6 epochs,
    4000 normals, 2-view TTA), VLM adapters reused with 2 test adapters and a 1 h inference budget, fill capped at
    1000 rows. `--schedule full` restores everything.
D2. **Saturation numbers**: "`>=245` 佔 5.95 %" is the `>=240` figure (>=245: 4.10 %, >=250: 2.10 %); the train
    reference is 0.135 % at >=240. The AGC simulation is calibrated to `>=240` in 4–9 % AND to the contrast
    (IQR 57 vs 35), section 5.3.
D3. **"1,091 false positives"**: the LB implies ≈ 30 % of probeB's pseudo additions are true and dropping low-conf
    ones hurt (D1 probe: 0.344 -> 0.287). Hard negatives therefore require probeB-hit AND v2 detector silence AND
    flat thermal_v3 evidence at every quantile; they are never "all probeB boxes".
D4. **Pseudo hotspot count**: a test-count prior (`stage5.count_guard`, all variants) is added because the
    IR_pseudo thresholds are calibrated on simulated copies; it uses counts only, no labels, and tightens the gate
    before the threshold.
D5. **Array size**: pseudo images have 28–112 objects (median 91), not 48–112.
D6. **Strict folds**: `D < 0.12` cross-fold pairs cannot reach 0 with 166 complete-linkage segments; the hard
    guarantee is 0/166 split segments; the audit reports the residual pair rates and the single-link alternative.
    Fold balance degrades (G02's 90-image segment lands in one fold).
D7. **Ready threshold**: mask IoU >= 0.97 instead of 0.98 (IR GT is 0.5–1 % larger than the mask; v1 readiness on
    pseudo was only 37 %).
D8. **EO "re-mapping"**: re-mapping v1 EO OOF to strict folds does not remove leakage (the models saw sibling
    frames). EO is inherited as-is, flagged optimistic, with frozen decision thresholds (section 9.5).
D9. **Corner offset "1–3 px"** is not measured in v1 (`corner_offset` is a residual bucket that includes area
    bias). v2 adds real per-corner metrics; acceptance 4 is judged on the `corner_offset` loss sum AND `corner_px`.
    `corner_refiner/` holds consensus parameters, not a trained keypoint network. PLAN's "20 boxes" exist only on
    test; OOF has 4 / 6 (section 12).
D10. **VLM**: "reuse the cache of identical boxes" is approximate (prompts depend on features, not only on the
    box): reuse requires IoU >= 0.9; adapters are the v1 ones, prompts are rebuilt with v1 feature definitions.
    Every emitted non-verbatim IR hotspot gets a `reason_mbr` row through `S5_fill` (hedge 0 by construction); VLM
    coverage of those rows is 100 % unless `fill_max_rows` binds (then reported < 1, WARN) — the VLM is not run on
    the whole union pool, which would cost ≈ 3.5 h with 5 adapters.
D11. **Text ceiling**: probe D3 (paired-crack text swap) did not change the LB and OOF F1_TEXT saturates at 1.0, so
    the cross-modal correction is one-directional and tempered (`w_e1 = 0.5`), image-level; no LB gain is assumed.
    "No contradiction" is enforced on the output sentence (section 9.7), not hoped for from the fusion.
D12. **Rare gray scenes**: test_017 has no v1 signal of any kind; v2 can only catch it through the new detectors.
    It is audited (`named.json`, WARN) but cannot be guaranteed. test_612 / test_147 are guaranteed by the guard.
D13. **Cliff guard**: nobody knows which probeC rescue matched the missing cause, so every submission contains the
    179 probeC gray hotspots VERBATIM (probeC geometry and sentences, incl. 88 uniform-hedge sentences). PLAN's
    "0 % fallback sentences" therefore applies to the non-verbatim hotspots only; `high_prec` trims only
    non-protected detections.
D14. **PLAN "channel 2"** is 1-based: the toxic channel is index 1 of `ir_thermal3`. v1 ch2 (Sobel gradient) is
    also dropped in favour of the top-hat blobness channel.
D15. **Pure-gray cache**: `ir_pure_gray` is v1 `ir_gray` replicated to 3 channels (v1 `ir_gray` already is PLAN's
    `ir_base_gray`; nothing is re-inverted).
D16. **Root cause A is only partly supported by the data.** On the 200 real pseudo-colour images the std of
    per-module median gray drops only 28.6 -> 25.6 with PLAN's kernel (ratio 0.92 at 1.75 module lengths, 0.82 at
    1.75 widths); the implemented kernel of ONE module width (section 5.2) brings it to 14.8 (ratio 0.55,
    `detrend_effective = true`), and the modules
    v1 OBB fired on sit at the 46th in-image percentile of module brightness — they are not warmer than their
    neighbours. Detrending is kept (it removes the harmful global-median channel and equalises gain), but v2 does
    NOT assume it reduces pseudo-colour false positives: the expected gain comes from the pure-gray branch, AGC
    training, the hard negatives and the decision layer. Stage 1 measures `detrend_effective` and reports it.
D17. **AGC augmentation rate**: PLAN's "50 % probability" per sample becomes a static twin set (≈ 45 % of the
    detector training images, one fixed AGC realisation per image and round, a different one in round 2);
    Ultralytics has no hook for an image-level custom transform with cached RAM images. Stage 3 keeps the true
    per-sample 50 % (`aug.p_rt`).
D18. **v0 cross-check**: required for pseudo-colour positives (`pos.require_v0.IR_pseudo: true`; v0 emits 484
    hotspots on 142 pseudo images, so the signal exists) but only recorded and used as selection priority on gray
    images (v0 emits 128 gray hotspots on 99 images and misses scenes the guard had to rescue). `summary.json`
    reports `n_pos` under both settings.
D19. **"Module count = 隱裂" shortcut in the VLM prompt**: the v1 prompt states the module count twice. In
    `reuse_v1` mode the prompt cannot be changed (the adapters were trained on it); the shortcut is contained by
    `b <= b_max_leaky`, the count-free classifier, and the sentence constraint, and measured by the count-shortcut
    diagnostic (section 8.2). `retrain` mode uses the count-free `prompt_text_v2`.
D20. **Module scale** comes from the inherited v1 IR candidates, not from mask connected components (PLAN's
    "連通塊估算": a component is a whole array). `thermal_v3` keeps peak statistics in the score (`level_cols`:
    the v2 top-0.5 % rise and its kNN z next to `v3_zknn_d95`, the own-median `hot_excess` and the saturated
    share): on G02, whose hotspots cover 2–4 % of the module, PLAN's P90/P80 statistics are weaker than the peak;
    an automatic fallback to the v2 statistic protects the score (section 5.5).
D21. **Extra submissions**: besides the three PLAN variants, three ladder files (`L1_pseudo_only`, `L2`, `L3`) are
    written so that each upload changes one thing; and pseudo-label images keep ambiguous modules blacked out
    instead of being discarded.

---------------------------------------------------------------------------------------------------------------------
## 14. Acceptance checks (PLAN §5) — produced automatically

| # | check | where | rule (enforced by `v2_run_stage.py check`, section 10) |
|---|---|---|---|
| 1 | pseudo-colour hotspot volume | `stage5_v2_submit_stats.json`, `v1_vs_v2_test_audit/counts.md`, `vis/test_{330,543,586}_*.jpg` | primary IR_pseudo hotspots strictly between 87 and 1091 (WARN), count guard range 150–700; visual review of the three named images |
| 2 | rare gray scenes | `v1_vs_v2_test_audit/named.json` | test_612, test_147 have >= 1 hotspot and test_413 has 0 in every variant (FAIL); test_017 >= 1 (WARN, D12) |
| 3 | reasons | `stage5_v2_submit_stats.json` | IR hedge rate = 0 % on non-verbatim hotspots (WARN; FAIL with `--strict`); `vlm_cover` = 100 % (WARN); cross-modal contradictions = 0 on output sentences (FAIL); verbatim / EO counts reported |
| 4 | corner fit | `v2_full_report.md` §geometry, `consensus_{MOD}.json` | `corner_offset` recall-loss sum and mean `corner_px` on OOF lower than v1 for EO (like-for-like) and IR (flagged: different folds); OOF and test label-free proxy agree (WARN) |
| 5 | cliff guard | `run_v2_check.json` | `probeC_gray` verbatim coverage 100 % in every submission (FAIL); every hotspot cluster has >= 1 emitted sentence in `cliff_safe` (FAIL), others WARN |
| 6 | isolation | `run_v2_check.json` | v1 manifest fail scope and `src/*.py` hashes unchanged, no write-guard violation (FAIL); warn scope listed |
