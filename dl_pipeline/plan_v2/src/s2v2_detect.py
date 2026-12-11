# -*- coding: utf-8 -*-
"""Stage 2b of plan_v2 (SCHEMAS_V2.md section 6.2, WP-C): train + infer the IR localisers, two rounds, three
branches (seg / obb on ir_detrend3, obbg on ir_pure_gray), strict folds.

    python src/s2v2_detect.py --round {1,2} [--branch {seg,obb,obbg}] --folds k[,k] --steps
        data,train,infer_oof,infer_agc,infer_test,merge [--force] [--epochs N] [--stop-after N] [--workers N]

Steps per (round, branch, fold):
  data        s2v2_data.build_dataset (CPU; extras shared by the branches of a round / fold)
  train       Ultralytics training. Round 1: pretrained MODELS/<weights>. Round 2 `finetune`: init from the round-1
              checkpoint of the SAME strict fold with the stage2.r2.finetune optimizer; `scratch`: as round 1 on the
              round-2 dataset. Round-2 skip (pseudo_labels_ir/summary.json r2_skip): no training, best.pt becomes a
              symlink to the round-1 best.pt. The run directory is private to (round, branch, fold); an interrupted
              run resumes from its last.pt only when it was started with the same data / schedule / init weights.
              Output: ckpt_dir/{best.pt (= the LAST epoch, stage2.ckpt_select), results.csv, args.yaml,
              train_info.json}; flag LOGS/STAGE_2_IR_{branch}_r{round}_f{k}.DONE.
  infer_oof   fold model on its fold-val images, view orig    -> oof/parts/det_raw_polys/IR_{B}_r{r}_f{k}.parquet
  infer_agc   fold model on the AGC copies of those images    -> oof/parts/det_raw_polys/IR_{B}_r{r}_f{k}_agc.parquet
  infer_test  fold model on V.test_stems()                    -> test_preds/parts/det_raw_polys/IR_{B}_r{r}_f{k}.parquet
              (flags ..._f{k}_{oof,agc,test}.DONE; a part is recomputed when its checkpoint changed)
  merge       (no --branch, all folds) every part of the round -> {oof,test_preds}/det_raw_polys.parquet (round 2;
              round 1 would go to .../r1/). Fails when a part is missing - never merges a subset.

Inference is the v1 recipe: TTA none + hflip, multi-label NMS (with the Ultralytics NMS time limit disabled, see
nms_settings), conf >= stage2.conf_raw, seg masks -> largest contour -> min-area quad + 0.5 px. Part schema = v1 RAW_COLS + branch, round, view (arch = seg|obb, mod = "IR", fold = the
model's fold). GPU steps need the shared GPU lock (rule R4); `data`, `merge` and a skipped round-2 `train` do not
touch the GPU.
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (must be the first project import: rule R2)

import argparse
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

import stage2_detect as SD1
import s2v2_data as D

C = V.C
MOD = "IR"
STAGE = "STAGE_2"
STEPS = ("data", "train", "infer_oof", "infer_agc", "infer_test", "merge")
GPU_STEPS = ("train", "infer_oof", "infer_agc", "infer_test")
RAW_COLS = list(SD1.RAW_COLS) + ["branch", "round", "view"]
PART_RE = re.compile(r"^IR_(seg|obb|obbg)_r([12])_f(\d+)(_agc)?$")
_R1_CKPT = {"detrend3": "det_ir_detrend_r1", "pure_gray": "det_ir_puregray_r1"}
_R2_CKPT = "det_ir_selftrain_r2"
_INFER_TAG = {("oof", "orig"): "oof", ("oof", "agc"): "agc", ("test", "orig"): "test"}


def log(msg: str) -> None:
    print(f"[s2v2_detect] {msg}", flush=True)


# ============================================================================ config / paths
def s2() -> dict:
    return V.cfg()["stage2"]


def round_cfg(round: int) -> dict:
    return s2()[f"r{D._check_round(round)}"]


def r2_mode() -> str:
    m = str(s2()["r2"]["mode"]).lower()
    if m not in ("finetune", "scratch"):
        raise ValueError(f"stage2.r2.mode must be finetune or scratch, got {m!r}")
    return m


def ttas() -> list:
    return ["none", "hflip"] if s2().get("tta_hflip", True) else ["none"]


def ckpt_dir(round: int, branch: str, fold: int) -> Path:
    b = D.branch_cfg(branch)
    if D._check_round(round) == 1:
        return V.CKPT / _R1_CKPT[b["input"]] / branch / f"fold{int(fold)}"
    return V.CKPT / _R2_CKPT / branch / f"fold{int(fold)}"


def run_dir(round: int, branch: str, fold: int) -> Path:
    D.branch_cfg(branch)
    return V.SCRATCH / "runs" / f"det_ir_{branch}_r{D._check_round(round)}" / f"fold{int(fold)}"


def train_stage(round: int, branch: str, fold: int) -> str:
    D.branch_cfg(branch)
    return f"{STAGE}_{MOD}_{branch}_r{D._check_round(round)}_f{int(fold)}"


def infer_stage(round: int, branch: str, fold: int, which: str, view: str = "orig") -> str:
    return f"{train_stage(round, branch, fold)}_{_infer_tag(which, view)}"


def _infer_tag(which: str, view: str) -> str:
    if (which, view) not in _INFER_TAG:
        raise ValueError(f"(which, view) must be one of {sorted(_INFER_TAG)}, got {(which, view)!r} (the AGC view "
                         f"exists for train images only)")
    return _INFER_TAG[(which, view)]


def parts_dir(which: str) -> Path:
    if which not in ("oof", "test"):
        raise ValueError(f"which must be 'oof' or 'test', got {which!r}")
    return (V.OOF if which == "oof" else V.TEST) / "parts" / "det_raw_polys"


def part_name(round: int, branch: str, fold: int, view: str = "orig") -> str:
    D.branch_cfg(branch)
    if view not in V.VIEWS:
        raise ValueError(f"view must be one of {V.VIEWS}, got {view!r}")
    return f"IR_{branch}_r{D._check_round(round)}_f{int(fold)}" + ("_agc" if view == "agc" else "")


def parse_part(name: str) -> dict:
    """Inverse of part_name (accepts a file name or stem): {branch, round, fold, view}."""
    m = PART_RE.match(Path(str(name)).name.removesuffix(".parquet"))
    if not m:
        raise ValueError(f"not a v2 IR raw-poly part name: {name!r} (expected IR_{{branch}}_r{{round}}_f{{k}}[_agc])")
    return {"branch": m.group(1), "round": int(m.group(2)), "fold": int(m.group(3)),
            "view": "agc" if m.group(4) else "orig"}


def part_path(which: str, round: int, branch: str, fold: int, view: str = "orig") -> Path:
    _infer_tag(which, view)
    return parts_dir(which) / f"{part_name(round, branch, fold, view)}.parquet"


def merged_path(which: str, round: int = 2) -> Path:
    """Round 2: the contract table {oof,test_preds}/det_raw_polys.parquet; round 1 (never merged by the driver):
    .../r1/det_raw_polys.parquet."""
    return V.tbl(which, "det_raw_polys", None if D._check_round(round) == 2 else 1)


# ============================================================================ training
def default_epochs(round: int, branch: str) -> int:
    return int(round_cfg(round)["epochs"][branch])


def _close_mosaic(round: int, branch: str) -> int:
    key = "r2" if (round == 2 and r2_mode() == "finetune") else "r1"     # scratch round 2 = the round-1 recipe
    cm = s2()[key]["close_mosaic"]
    return int(cm[branch] if isinstance(cm, dict) else cm)


def v2_train_args(round: int, branch: str, fold: int, data_yaml: Path, epochs: int | None = None) -> dict:
    """Ultralytics train kwargs: v1 train_args("IR", arch, ...) as the BASE (augmentation policy), with everything
    v1 takes from v1.yaml / its own run_dir overwritten from v2.yaml and the v2 run_dir(round, branch, fold)."""
    round, fold = D._check_round(round), int(fold)
    b = D.branch_cfg(branch)
    ep = int(epochs) if epochs else default_epochs(round, branch)
    rd = run_dir(round, branch, fold)
    a = SD1.train_args(MOD, b["arch"], fold, data_yaml, ep)
    a.update(data=str(data_yaml), epochs=ep, imgsz=int(b["imgsz"]), batch=int(b["batch"]), workers=int(b["workers"]),
             cache=b["cache"], close_mosaic=_close_mosaic(round, branch), project=str(rd.parent), name=rd.name,
             seed=int(V.cfg()["seed"]) + fold, patience=max(ep, 100))
    a.update(round_cfg(round).get("overrides") or {})
    if round == 2 and r2_mode() == "finetune":
        a.update(s2()["r2"].get("finetune") or {})
    a.update(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0)   # the channels are thermal semantics, never colour-jittered
    if (a["project"], a["name"]) != (str(rd.parent), rd.name):
        raise ValueError(f"stage2.r{round} overrides must not change project / name (run dir {rd})")
    return a


def r2_skip_state() -> tuple:
    """(skip, reason) from V.PL_DIR/summary.json (section 6.4)."""
    p = V.PL_DIR / "summary.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - produced by step S2_pseudo (python src/s2v2_pseudo.py); round 2 "
                                f"needs it to decide between self-training and keeping the round-1 weights")
    s = V.read_json(p)
    if "r2_skip" not in s:
        raise KeyError(f"{p} has no `r2_skip` key (SCHEMAS_V2.md section 6.4)")
    return bool(s["r2_skip"]), ("pseudo_labels_ir/summary.json r2_skip = true: fewer used_det IR_pseudo images than "
                                "stage2.pseudo.min_images_pseudo; round 2 keeps the round-1 weights")


def _file_sig(p: Path) -> list:
    st = Path(os.path.realpath(p)).stat()
    return [int(st.st_size), int(st.st_mtime_ns)]


def _read_info(cd: Path) -> dict:
    p = cd / "train_info.json"
    return V.read_json(p) if p.exists() else {}


def link_round1(branch: str, fold: int, reason: str) -> dict:
    """Round-2 skip: ckpt_dir(2)/best.pt -> symlink to the round-1 best.pt, train_info.json, DONE flag."""
    src = ckpt_dir(1, branch, fold) / "best.pt"
    if not src.exists():
        raise FileNotFoundError(f"{src} missing - the round-2 skip links the round-1 weights; run "
                                f"`--round 1 --branch {branch} --folds {fold} --steps train` first")
    cd = V.guard_write(ckpt_dir(2, branch, fold))
    cd.mkdir(parents=True, exist_ok=True)
    dst = cd / "best.pt"
    tmp = cd / f".best.pt.{os.getpid()}.lnk"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(os.path.realpath(src), tmp)
    os.replace(tmp, dst)                                   # replaces a previous file / link, never follows it
    for f in ("results.csv", "args.yaml"):
        if (cd / f).exists():                              # leftovers of an earlier trained round 2
            (cd / f).unlink()
    info = {"skipped": True, "reason": reason, "round": 2, "branch": branch, "fold": int(fold), "smoke": V.SMOKE,
            "weights": str(dst), "links_to": os.path.realpath(src), "init_sig": _file_sig(src)}
    V.write_json(cd / "train_info.json", info)
    V.mark_done(train_stage(2, branch, fold), info)
    log(f"round 2 skipped for {branch} f{fold}: {dst} -> {info['links_to']}")
    return info


def _run_meta(targs: dict, init: Path, data_hash) -> dict:
    return {"data": targs["data"], "epochs": targs["epochs"], "imgsz": targs["imgsz"], "batch": targs["batch"],
            "close_mosaic": targs["close_mosaic"], "seed": targs["seed"], "init": str(init),
            "init_sig": _file_sig(init), "data_hash": data_hash}


def run_complete(rd: Path, epochs: int) -> bool:
    """The run reached its last epoch. v1 `_run_complete` counts results.csv ROWS, but Ultralytics writes the row
    of an epoch before it saves last.pt: a run killed in between repeats that epoch after the resume and leaves a
    duplicate row, so after two interruptions `rows >= epochs` holds one epoch early. The epoch NUMBER decides."""
    df = SD1._read_results(rd / "results.csv")
    if df is None or not len(df) or "epoch" not in df.columns:
        return False
    return int(df["epoch"].max()) >= int(epochs) and (rd / "weights" / "best.pt").exists()


def finalize_train(round: int, branch: str, fold: int, rd: Path, info: dict) -> dict:
    cd = V.guard_write(ckpt_dir(round, branch, fold))
    cd.mkdir(parents=True, exist_ok=True)
    sel = str(s2().get("ckpt_select", "last")).lower()
    if sel not in ("last", "best"):
        raise ValueError(f"stage2.ckpt_select must be 'last' or 'best', got {sel!r}")
    order = ("last.pt", "best.pt") if sel == "last" else ("best.pt", "last.pt")
    w = next((rd / "weights" / n for n in order if (rd / "weights" / n).exists()), None)
    if w is None:
        raise FileNotFoundError(f"no weights in {rd / 'weights'} (training of {branch} r{round} f{fold} did not "
                                f"finish; re-run the train step)")
    if w.name != f"{sel}.pt":
        log(f"WARNING: {sel}.pt missing in {rd / 'weights'} -> using {w.name}")
    tmp = cd / f".best.pt.{os.getpid()}.tmp"
    try:
        shutil.copy2(w, tmp)
        os.replace(tmp, cd / "best.pt")                    # a round-2 skip symlink is replaced, not written through
    finally:
        if tmp.exists():
            tmp.unlink()
    for f in ("results.csv", "args.yaml"):
        if (rd / f).exists():
            shutil.copy2(rd / f, cd / f)
    summ = SD1.results_summary(cd / "results.csv")
    for p in (rd / "weights").glob("*.pt"):                # keep plots / csv in the run dir, drop the heavy weights
        p.unlink()
    info = {"skipped": False, "round": round, "branch": branch, "arch": D.branch_cfg(branch)["arch"], "mod": MOD,
            "fold": int(fold), "smoke": V.SMOKE, "weights": str(cd / "best.pt"), "ckpt_select": sel,
            "selected_from": w.name,
            "selected_epoch": (summ.get("last", {}) if w.name == "last.pt" else summ.get("best", {})).get("epoch"),
            **info, "results": summ}
    V.write_json(cd / "train_info.json", info)
    V.mark_done(train_stage(round, branch, fold), info)
    log(f"trained {branch} r{round} f{fold}: using {w.name} | val best {json.dumps(summ.get('best', {}))} | "
        f"val last {json.dumps(summ.get('last', {}))}")
    return info


def train(round: int, branch: str, fold: int, args) -> dict:
    """Train (or resume / finalize / skip) one detector -> train_info."""
    round, fold = D._check_round(round), int(fold)
    b = D.branch_cfg(branch)
    st = train_stage(round, branch, fold)
    cd = ckpt_dir(round, branch, fold)
    force = bool(getattr(args, "force", False))
    skip, reason = r2_skip_state() if round == 2 else (False, "")
    if V.is_done(st) and (cd / "best.pt").exists() and not force:
        old = _read_info(cd)
        if round == 1 or bool(old.get("skipped", False)) == skip:
            dflag = D.dataset_dir(round, branch, fold) / "DONE.json"
            now = V.read_json(dflag).get("hash") if dflag.exists() else None
            if now and old.get("data_hash") and now != old["data_hash"]:
                log(f"WARNING: {st} was trained on dataset {old['data_hash']} but the current dataset is {now} "
                    f"(config / fold list / pseudo-labels changed since); the model is KEPT - re-run this step with "
                    f"--force to retrain it")
            log(f"{st} done -> skip")
            return old
        log(f"{st}: r2_skip changed to {skip} since the last run -> redo")
    if skip:
        return link_round1(branch, fold, reason)

    V.require_gpu_lock()
    finetune = round == 2 and r2_mode() == "finetune"
    init = ckpt_dir(1, branch, fold) / "best.pt" if finetune else C.MODELS / b["weights"]
    if not init.exists():
        raise FileNotFoundError(f"{init} missing - " + ("round-2 fine-tuning starts from the round-1 checkpoint of "
                                "the same fold (run the round-1 train step first)" if finetune else
                                "pretrained weights are expected under AICUP_ROOT/models"))
    yaml_p = D.build_dataset(round, branch, fold, workers=int(getattr(args, "workers", 12) or 12))
    data_info = V.read_json(D.dataset_dir(round, branch, fold) / "DONE.json")
    targs = v2_train_args(round, branch, fold, yaml_p, getattr(args, "epochs", None))
    stop_after = getattr(args, "stop_after", None)
    rd = V.guard_write(run_dir(round, branch, fold))
    meta = _run_meta(targs, init, data_info.get("hash"))
    meta_p = rd / "v2_run.json"
    same = meta_p.exists() and V.read_json(meta_p) == json.loads(json.dumps(meta))
    flag = C.done_flag(st)
    if flag.exists():                                      # --force / r2_skip flipped: the old flag must not vouch
        V.guard_write(flag).unlink()                       # for the old best.pt if this training is interrupted
        log(f"{st}: removed the previous DONE flag (the model is being retrained)")
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("s2v2_detect train: no CUDA device visible (CUDA_VISIBLE_DEVICES is empty?) - detector "
                           "training is a GPU step")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = None
    how = "fresh"
    with V.timed(f"stage2v2/train {branch} r{round} f{fold} ({targs['epochs']} ep, {targs['imgsz']}px, "
                 f"b{targs['batch']})"):
        last = rd / "weights" / "last.pt"
        if same and not force and run_complete(rd, targs["epochs"]):
            how = "finalize_only"
            log(f"run dir {rd} already complete -> finalize only")
        elif same and not force and last.exists():
            how = "resume"
            log(f"resuming {last}")
            model = YOLO(str(last))
            model.train(resume=True)
        else:
            if rd.exists():
                if not same and (last.exists() or (rd / "results.csv").exists()):
                    log(f"run dir {rd} belongs to another data / schedule / init -> restart from scratch")
                shutil.rmtree(rd)
            rd.mkdir(parents=True, exist_ok=True)
            V.write_json(meta_p, meta)
            log(f"init weights: {init}" + (" (round-2 fine-tune)" if finetune else ""))
            model = YOLO(str(init))
            if stop_after:
                # timing probe with the REAL schedule (warmup / mosaic / optimizer depend on `epochs`): stop early
                def _stop(tr, n=int(stop_after)):
                    if tr.epoch + 1 >= n:
                        tr.stop = True
                model.add_callback("on_train_epoch_end", _stop)
            model.train(**targs)
    per_class = SD1.per_class_metrics(getattr(model, "trainer", None), C.CLASS_NAMES[MOD]) if model else {}
    info = {"wall_sec": round_(time.time() - t0), "how": how, "epochs": targs["epochs"], "imgsz": targs["imgsz"],
            "batch": targs["batch"], "close_mosaic": targs["close_mosaic"], "stopped_after": stop_after,
            "mode": ("finetune" if finetune else "scratch") if round == 2 else "pretrained",
            "init": str(init), "init_sig": meta["init_sig"], "data_hash": meta["data_hash"],
            "val_per_class_best": per_class,
            "peak_vram_alloc_gb": round_(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_vram_reserved_gb": round_(torch.cuda.max_memory_reserved() / 2**30, 2),
            "dataset": {k: data_info.get(k) for k in ("stats", "kinds", "agc_share", "pseudo_share", "n_pl_images")}}
    return finalize_train(round, branch, fold, rd, info)


def round_(x: float, nd: int = 1) -> float:
    return float(np.round(float(x), nd))


# ============================================================================ inference
NMS_MAX_TIME_IMG = 60.0                                    # seconds per image: the Ultralytics NMS time limit never binds


@contextmanager
def nms_settings(multi_label: bool = True):
    """Fork of v1 `multilabel_nms`: the predictor NMS is multi-label (every class above conf per anchor) AND cannot
    hit its time limit. Ultralytics stops the NMS of a BATCH after `2 + 0.05 * batch` seconds and returns NO
    detection for the images it did not reach (only a log line `NMS time limit ... exceeded`). The first rotated NMS
    of a process is slow (cold CUDA kernels), so the first batch of every obb / obbg inference lost the non-flipped
    detections of 15 of its 16 images (seen in the v1 logs `S2_oof_*_obb_f{1..4}` and in the v2 smoke run)."""
    from ultralytics.utils import nms
    orig = nms.non_max_suppression

    def wrapped(*a, **k):
        if multi_label:
            k["multi_label"] = True
        k["max_time_img"] = NMS_MAX_TIME_IMG
        return orig(*a, **k)

    nms.non_max_suppression = wrapped
    try:
        yield
    finally:
        nms.non_max_suppression = orig


def _schema():
    import pyarrow as pa
    return pa.schema([("key", pa.string()), ("split", pa.string()), ("mod", pa.string()), ("stem", pa.string()),
                      ("fold", pa.int64()), ("arch", pa.string()), ("tta", pa.string()), ("label", pa.string()),
                      ("conf", pa.float64()), ("poly", pa.string()), ("raw_poly", pa.string()),
                      ("branch", pa.string()), ("round", pa.int64()), ("view", pa.string())])


def write_part(df, path: Path) -> None:
    """Atomic parquet write of a raw-poly part with the fixed schema (also for 0 rows)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = V.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(df[RAW_COLS], schema=_schema(), preserve_index=False)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(t, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def part_frame(rows: list, split: str, round: int, branch: str, fold: int, view: str):
    """rows [(stem, tta, cls, conf, quad, raw)] -> part DataFrame (v1 RAW_COLS + branch, round, view)."""
    df = SD1._rows_to_df(rows, split, MOD, int(fold), D.branch_cfg(branch)["arch"], C.CLASS_NAMES[MOD])
    df["branch"] = branch
    df["round"] = int(round)
    df["view"] = view
    return df[RAW_COLS]


def infer_stems(fold: int, which: str) -> tuple:
    """(split, stems): oof -> the strict fold-val stems (both views); test -> V.test_stems()."""
    if which == "oof":
        return "train", V.fold_lists(int(fold))[1]
    if which == "test":
        return "test", V.test_stems()
    raise ValueError(f"which must be 'oof' or 'test', got {which!r}")


def infer(round: int, branch: str, fold: int, which: str, view: str, args) -> Path:
    """Fold model on its fold-val images (which = oof; view orig | agc) or on the test images (which = test)."""
    round, fold = D._check_round(round), int(fold)
    b = D.branch_cfg(branch)
    arch = b["arch"]
    st = infer_stage(round, branch, fold, which, view)
    pp = part_path(which, round, branch, fold, view)
    w = ckpt_dir(round, branch, fold) / "best.pt"
    if not w.exists():
        raise FileNotFoundError(f"{w} missing - run `--round {round} --branch {branch} --folds {fold} --steps train` "
                                f"first")
    wsig = _file_sig(w)
    flag = C.done_flag(st)
    if flag.exists() and pp.exists() and not bool(getattr(args, "force", False)):
        if V.read_json(flag).get("weights_sig") == wsig:
            log(f"{st} done -> skip")
            return pp
        log(f"{st}: the checkpoint changed since this part was written -> redo")
    V.require_gpu_lock()
    split, stems = infer_stems(fold, which)
    kind = V.view_kind(b["input"], view)
    paths = [V.ir_path(kind, split, x) for x in stems]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} input images of kind '{kind}' missing, e.g. {missing[0]} (produced "
                                f"by S1_cache)")
    s = s2()
    ib = getattr(args, "infer_batch", None) or s.get("infer_batch", 16)
    bs = int(ib.get(MOD, 16) if isinstance(ib, dict) else ib)
    n_post = int(getattr(args, "post_workers", None) or s.get("post_workers", 8))
    names = C.CLASS_NAMES[MOD]
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("s2v2_detect infer: no CUDA device visible - detector inference is a GPU step")
    model = YOLO(str(w))
    torch.cuda.reset_peak_memory_stats()
    pred_kw = dict(imgsz=int(b["imgsz"]), conf=float(s["conf_raw"]), iou=float(s["nms_iou"]),
                   max_det=int(s["max_det"]), quantize=16, verbose=False, device=0)
    if arch == "seg":
        pred_kw["retina_masks"] = True
    rows: list = []
    t0 = time.time()
    n_det = 0
    tt = ttas()
    pool = V.pool(n_post) if arch == "seg" else None       # CPU mask post-processing (spawn workers, R5)
    try:
        with V.timed(f"stage2v2/infer {which}/{view} {branch} r{round} f{fold} ({len(stems)} imgs x {len(tt)} tta)"), \
                nms_settings(bool(s.get("multi_label", True))):
            pending: list = []
            for i in range(0, len(stems), bs):
                chunk = stems[i:i + bs]
                ims = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths[i:i + bs]]     # BGR like training
                for p, im in zip(paths[i:i + bs], ims):
                    if im is None:
                        raise FileNotFoundError(f"{p} exists but cannot be decoded (re-run S1_cache)")
                for tta in tt:
                    inp = ims if tta == "none" else [np.ascontiguousarray(im[:, ::-1]) for im in ims]
                    res = model.predict(inp, batch=len(inp), **pred_kw)
                    for stem, im, r in zip(chunk, ims, res):
                        W = im.shape[1]
                        if arch == "obb":
                            if r.obb is None or len(r.obb) == 0:
                                continue
                            q = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64)
                            cf = r.obb.conf.cpu().numpy()
                            cl = r.obb.cls.cpu().numpy().astype(int)
                            if tta == "hflip":
                                q = SD1._flip_quads(q, W)
                            for k in range(len(q)):
                                rows.append((stem, tta, int(cl[k]), float(cf[k]), C.order_quad(q[k]), None))
                            n_det += len(q)
                        else:
                            if r.boxes is None or len(r.boxes) == 0:
                                continue
                            cf = r.boxes.conf.cpu().numpy()
                            cl = r.boxes.cls.cpu().numpy().astype(int)
                            bx = r.boxes.xyxy.cpu().numpy().astype(np.float64)
                            dets = []
                            crops = list(r.masks.numpy().crops()) if r.masks is not None else [None] * len(cf)
                            for k in range(len(cf)):
                                box = bx[k].copy()
                                if crops[k] is None:
                                    x0 = y0 = 0
                                    m = None
                                else:
                                    (x0, y0, x1, y1), m = crops[k]
                                    m = np.asarray(m, dtype=bool)
                                if tta == "hflip":
                                    box = np.array([W - box[2], box[1], W - box[0], box[3]])
                                    if m is not None:
                                        x0 = W - x1
                                        m = m[:, ::-1]
                                dets.append((int(x0), int(y0), None if m is None else np.ascontiguousarray(m),
                                             float(cf[k]), int(cl[k]), box))
                            n_det += len(dets)
                            pending.append(pool.apply_async(SD1._seg_post, ((stem, tta, dets),)))
                keep = []                                  # bound memory: drain finished post-processing jobs
                for f in pending:
                    if f.ready():
                        rows.extend(f.get())
                    else:
                        keep.append(f)
                pending = keep
                if (i // bs) % 10 == 0:
                    log(f"   {which}/{view} {branch} r{round} f{fold}: {min(i + bs, len(stems))}/{len(stems)} imgs "
                        f"{time.time() - t0:.0f}s dets={n_det}")
            for f in pending:
                rows.extend(f.get())
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    df = part_frame(rows, split, round, branch, fold, view)
    write_part(df, pp)
    info = {"round": round, "branch": branch, "arch": arch, "fold": fold, "which": which, "view": view,
            "input": kind, "images": len(stems), "rows": int(len(df)), "sec": round_(time.time() - t0),
            "ms_per_img_tta": round_(1000 * (time.time() - t0) / max(1, len(stems) * len(tt))),
            "peak_vram_alloc_gb": round_(torch.cuda.max_memory_allocated() / 2**30, 2),
            "per_label": {str(k): int(v) for k, v in df["label"].value_counts().items()},
            "conf_raw": s["conf_raw"], "multi_label": bool(s.get("multi_label", True)), "ttas": tt,
            "weights_sig": wsig, "smoke": V.SMOKE}
    V.mark_done(st, info)
    log(f"{st}: {json.dumps(info)}")
    return pp


# ============================================================================ merge
def expected_parts(which: str, round: int = 2) -> list:
    """Every part the merge of `round` needs: run folds x 3 branches x views (OOF of round 2: orig + agc)."""
    round = D._check_round(round)
    views = ("orig", "agc") if (which == "oof" and round == 2) else ("orig",)
    return [part_path(which, round, br, k, v) for k in V.run_folds() for br in V.BRANCHES for v in views]


def merge_parts(which: str, round: int = 2) -> Path:
    """Fork of v1 merge_parts: concatenate the round's IR parts (all run folds, three branches, both views for
    OOF) into merged_path(which, round). Raises FileNotFoundError when a part is missing (never a partial merge)
    and ValueError when a part's content does not match its name."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    round = D._check_round(round)
    files = expected_parts(which, round)
    missing = [p.name for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"merge {which} r{round}: {len(missing)} of {len(files)} parts missing under "
                                f"{parts_dir(which)}: {missing[:6]}{' ...' if len(missing) > 6 else ''} (produced by "
                                f"the S2_r{round}_{{oof,test}}_{{branch}}_f{{k}} steps; all run folds "
                                f"{V.run_folds()} are required)")
    out = V.guard_write(merged_path(which, round))
    schema = _schema()
    with D._locked(parts_dir(which) / f".merge_r{round}.lock"):
        tables = []
        fo = V.fold_of() if which == "oof" else None
        for p in files:
            want = parse_part(p.name)
            t = pq.read_table(p)
            lack = [c for c in RAW_COLS if c not in t.column_names]
            if lack:
                raise ValueError(f"{p}: columns {lack} missing (not a v2 raw-poly part)")
            t = t.select(RAW_COLS).cast(schema)
            if t.num_rows:
                for col in ("branch", "round", "fold", "view"):
                    vals = set(t.column(col).unique().to_pylist())
                    if vals != {want[col]}:
                        raise ValueError(f"{p}: column {col} holds {sorted(vals, key=str)}, expected {want[col]!r}")
                if set(t.column("mod").unique().to_pylist()) != {MOD}:
                    raise ValueError(f"{p}: non-IR rows in an IR part")
                if fo is not None:
                    bad = [s for s in t.column("stem").unique().to_pylist() if fo.get(s) != want["fold"]]
                    if bad:
                        raise ValueError(f"{p}: OOF rows of stems outside strict fold {want['fold']}: {bad[:3]}")
            tables.append(t)
        merged = pa.concat_tables(tables)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        try:
            pq.write_table(merged, tmp)
            os.replace(tmp, out)
        finally:
            if tmp.exists():
                tmp.unlink()
    if merged.num_rows == 0:
        log(f"WARNING: merged {which} r{round} table is EMPTY ({len(files)} parts, 0 detections)")
    log(f"merged {len(files)} parts -> {out} ({merged.num_rows} rows)")
    return out


# ============================================================================ CLI
def _parse_steps(s: str | None, round: int) -> list:
    if s is None:
        return [x for x in STEPS if x != "merge" and (round == 2 or x != "infer_agc")]
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in STEPS]
    if bad:
        raise SystemExit(f"invalid steps {bad}; allowed {list(STEPS)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True, choices=D.ROUNDS)
    ap.add_argument("--branch", default=None, help="seg | obb | obbg (comma list; default: all three)")
    ap.add_argument("--folds", required=True, help="k[,k] or ALL")
    ap.add_argument("--steps", default=None, help=f"comma list of {','.join(STEPS)} (default: all but merge)")
    ap.add_argument("--force", action="store_true", help="redo the selected steps even if done")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the schedule's epochs (debug only: Ultralytics derives warmup and close_mosaic "
                         "from it)")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="timing probe: train with the real schedule but stop after N epochs")
    ap.add_argument("--workers", type=int, default=12, help="CPU workers of the data step")
    ap.add_argument("--infer-batch", type=int, default=None)
    ap.add_argument("--post-workers", type=int, default=None)
    args = ap.parse_args()
    branches = D.parse_branches(args.branch)
    folds = D.parse_folds(args.folds)
    steps = _parse_steps(args.steps, args.round)
    if "merge" in steps and sorted(folds) != sorted(V.run_folds()):
        raise SystemExit(f"--steps merge needs every fold of the run ({V.run_folds()}; pass --folds ALL), got "
                         f"{folds}: a merged table built from some folds would be reused as if complete")
    log(f"PLAN={V.V2} SMOKE={V.SMOKE} schedule={V.cfg().get('schedule')} round={args.round} branches={branches} "
        f"folds={folds} steps={steps}")
    if any(x in GPU_STEPS for x in steps):
        V.require_gpu_lock()
        C.seed_everything(int(V.cfg()["seed"]))
    for fold in folds:
        for i, br in enumerate(branches):
            if "data" in steps:                            # extras are shared by the branches: force them once
                D.build_dataset(args.round, br, fold, workers=args.workers, force=args.force,
                                force_extras=args.force and i == 0)
            if "train" in steps:
                train(args.round, br, fold, args)
            if "infer_oof" in steps:
                infer(args.round, br, fold, "oof", "orig", args)
            if "infer_agc" in steps:
                infer(args.round, br, fold, "oof", "agc", args)
            if "infer_test" in steps:
                infer(args.round, br, fold, "test", "orig", args)
    if "merge" in steps:
        for which in ("oof", "test"):
            merge_parts(which, args.round)


if __name__ == "__main__":
    main()
