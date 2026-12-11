# -*- coding: utf-8 -*-
"""Stage 3b v3 (contract: SCHEMAS_V2.md section 7.3, WP-E): IR module-level hotspot + cause classifier per
(arch, strict fold). GPU.

    flock /tmp/aicup_gpu.lock env AICUP_GPU_LOCK_HELD=1 python src/s3v2_train.py --folds 0 --archs convnext
    ... python src/s3v2_train.py --folds 0 --archs swin --probe 50        # speed / VRAM probe, no checkpoint

Model = v1 stage3_model.CropClassifier (timm backbone + tabular MLP, late fusion, tab dropout, auxiliary tab-only
head) with tab_cols = TAB_COLS_V3 (9 context + 16 thermal_v3 columns) and tab_drop = stage3.tab_drop.
What differs from v1 (the dataset / fold selection are forks, see CropDatasetV3 and fold_pool):
  * strict folds only (V.fold_lists); the validation rows are for reporting, the checkpoint is the last epoch;
  * four train crop sets: gt / oof (orig view) and gtagc / oofagc (AGC copy). The epoch plan is built over the
    orig-view rows, the pseudo-label rows and the agc rows no orig row points to; a sampled orig row is swapped
    for its AGC twin (twin_row) with probability aug.p_rt - GT rows AND candidate rows alike;
  * after the geometric jitter the 9 context columns are recomputed from the crop (module_stats_v3 + the image
    medians of the row), the 16 thermal_v3 columns are the row's stored image-level measurement;
  * test pseudo-labels (pl_kind pos / hardneg) join the fold-k pool only when pl_fold != k (cross-fit);
  * hard negatives (x hardneg_weight): groups G05-G12, every agc-view row, candidates with f_max_anom >=
    hardneg_det_conf, pseudo-label hard negatives.
Output: checkpoints/cls_ir_v3/{arch}/fold{k}/{best.pt, DONE.json}, logs/STAGE_3_TRAIN_IR_{arch}_f{k}.DONE.
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (first project import: rule R2)

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import s3v2_common as SC
import stage3_model as M  # v1: CropClassifier, losses, PlanSampler, collate, predict, param_groups, ...

C = V.C
DEV = "cuda"
ARCH_OVERRIDE: dict = {}                               # CLI --batch / --grad-ckpt, per arch


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def arch_cfg(arch: str) -> dict:
    archs = SC.s3()["archs"]
    if arch not in archs:
        raise KeyError(f"unknown arch {arch!r} (stage3.archs: {sorted(archs)})")
    return {**archs[arch], **ARCH_OVERRIDE.get(arch, {})}


# ============================================================================ data selection
def table_arrays_v3(df, cause_ids: list) -> dict:
    """Numpy arrays consumed by CropDatasetV3 from a crop table (SC.load_tables output; index 0..n-1).
    rt_alt[i] = table index of the AGC twin of an orig-view row (gt -> gtagc by twin_row, oof -> oofagc by
    twin_row), -1 when the row has none, the twin is not in the table, or the twin's target differs (an AGC
    candidate that drifted into the ambiguous IoU band must not inherit the label)."""
    n = len(df)
    if not np.array_equal(df.index.to_numpy(), np.arange(n)):
        raise ValueError("table_arrays_v3 needs a frame indexed 0..n-1 (reset_index(drop=True))")
    ci = {c: k for k, c in enumerate(cause_ids)}
    sets = df["set"].to_numpy()
    rows = df["row"].to_numpy(np.int64)
    tgt = df["target"].to_numpy(np.int64)
    pos = {(s, int(r)): i for i, (s, r) in enumerate(zip(sets, rows))}
    rt_alt = np.full(n, -1, np.int64)
    tw = df["twin_row"].to_numpy(np.int64)
    for i in np.nonzero(tw >= 0)[0]:
        ts = SC.TWIN_SET.get(sets[i])
        if ts is None:
            continue
        j = pos.get((ts, int(tw[i])), -1)
        if j >= 0 and tgt[j] == tgt[i]:
            rt_alt[i] = j
    v3 = df[SC.FEAT_COLS_V3].to_numpy(np.float32)
    if not np.isfinite(v3).all():
        raise ValueError(f"non-finite thermal_v3 features in {int((~np.isfinite(v3)).any(axis=1).sum())} rows")
    ctx = df[SC.CTX_COLS_V3].to_numpy(np.float32)
    if not np.isfinite(ctx).all():
        raise ValueError(f"non-finite context features in {int((~np.isfinite(ctx)).any(axis=1).sum())} rows")
    return {"set_id": df["set_id"].to_numpy(np.int64), "row": rows, "target": tgt,
            "cause": np.array([ci.get(c, -1) if isinstance(c, str) else -1 for c in df["cause"]], np.int64),
            "is_gt": (df["source"] == "gt").to_numpy(), "rt_alt": rt_alt, "ctx": ctx, "v3": v3,
            "med": df[[f"med_{k}" for k in SC.MED_KEYS_V3]].to_numpy(np.float32)}


def fold_pool(df, rt_alt: np.ndarray, fold: int, train_stems, val_stems, c: dict, crossfit: bool = True,
              seed: int = 2026) -> dict:
    """Row selection of one strict fold (indices into df).

    train_anom  target-1 rows of fold-train images that the epoch plan samples directly: orig-view rows + agc rows
                that no fold-train orig row reaches through rt_alt (their only way into training)
    train_pl_pos  test pseudo-label positives with pl_fold != fold (cross-fit; all of them when crossfit is off)
    train_norm / norm_w  target-0 rows selected the same way + pseudo-label hard negatives, with sampling weights
    val         fold-val rows (all four train sets): every anomaly + val_max_normals normals (reporting only)
    train_tab_rows  every labelled row a fold-train sample can be (incl. reachable twins): fit of the tab scaler
    A fold-val stem or a test row with pl_fold == fold can never enter the train entries (asserted)."""
    tr, va = set(train_stems), set(val_stems)
    if tr & va:
        raise ValueError(f"fold {fold}: {len(tr & va)} stems are in both the train and the val list")
    split = df["split"].to_numpy()
    stem = df["stem"]
    tgt = df["target"].to_numpy(np.int64)
    view = df["view"].to_numpy()
    src = df["source"].to_numpy()
    is_tr = (split == "train") & stem.isin(tr).to_numpy()
    is_va = (split == "train") & stem.isin(va).to_numpy()
    plc = c["pl"]
    kind = df["pl_kind"].to_numpy()
    plf = df["pl_fold"].to_numpy(np.int64)
    is_pl = (split == "test") & (((kind == "pos") & (tgt == 1) & bool(plc.get("use_pos", True)))
                                 | ((kind == "hardneg") & (tgt == 0) & bool(plc.get("use_hardneg", True))))
    if crossfit:
        is_pl &= plf != int(fold)
    lab = (tgt == 0) | (tgt == 1)
    orig = view == "orig"
    reach = np.zeros(len(df), bool)
    src_rows = np.nonzero(is_tr & orig & lab & (rt_alt >= 0))[0]
    reach[rt_alt[src_rows]] = True
    if (reach & ~is_tr).any():
        raise RuntimeError("fold_pool: a twin_row points outside the fold-train images (twins must share the stem)")
    in_plan = is_tr & lab & (orig | ~reach)
    anom = np.nonzero(in_plan & (tgt == 1))[0]
    pl_pos = np.nonzero(is_pl & (tgt == 1))[0]
    norm = np.nonzero((in_plan | is_pl) & (tgt == 0))[0]
    hard = df["group"].isin(SC.NORMAL_GROUPS).to_numpy() | (view == "agc") | is_pl
    if "f_max_anom" in df.columns:
        fa = df["f_max_anom"].fillna(0).to_numpy(np.float64)
        hard |= (src == "cand") & (fa >= float(c["hardneg_det_conf"]))
    w = np.where(hard[norm], float(c["hardneg_weight"]), 1.0)
    va_rows = np.nonzero(is_va & lab)[0]
    va_pos, va_neg = va_rows[tgt[va_rows] == 1], va_rows[tgt[va_rows] == 0]
    rng = np.random.default_rng([int(seed), 31, int(fold)])
    k = min(len(va_neg), int(c["val_max_normals"]))
    va_sel = np.sort(np.concatenate([va_pos, rng.choice(va_neg, k, replace=False)])) if k else va_pos
    tab_rows = np.nonzero((is_tr | is_pl) & lab)[0]
    used = np.concatenate([anom, pl_pos, norm, rt_alt[src_rows]])
    leak = int(is_va[used].sum()) + int(((split[used] == "test") & (plf[used] == int(fold)) & crossfit).sum())
    if leak:
        raise RuntimeError(f"fold_pool: {leak} fold-val / held-out pseudo-label rows in the fold-{fold} train pool")
    return {"train_anom": anom, "train_pl_pos": pl_pos, "train_norm": norm, "norm_w": w, "val": va_sel,
            "train_tab_rows": tab_rows,
            "n_train_imgs": len(tr), "n_val_imgs": len(va), "n_anom": int(len(anom)), "n_pl_pos": int(len(pl_pos)),
            "n_pl_hardneg": int((is_pl & (tgt == 0)).sum()), "n_norm_pool": int(len(norm)),
            "n_hard": int(hard[norm].sum()), "n_val": int(len(va_sel)), "n_val_pos": int(len(va_pos)),
            "n_twin_anom": int((rt_alt[anom] >= 0).sum()), "n_twin_norm": int((rt_alt[norm] >= 0).sum()),
            "n_anom_by_set": {s: int((df["set"].to_numpy()[anom] == s).sum()) for s in SC.TRAIN_SETS}}


def fold_tables_v3(fold: int, cause_ids: list):
    """-> df, paths, arrays, info for one strict fold (all five crop sets; the test set only feeds pseudo-labels)."""
    df, paths = SC.load_tables(SC.SETS)
    for name in ("gt", "gtagc", "oof"):
        if not (df["set"] == name).any():
            raise RuntimeError(f"crop set {name}_IR is empty - run python src/s3v2_crops.py")
    arrays = table_arrays_v3(df, cause_ids)
    tr, va = V.fold_lists(fold)
    crossfit = bool(V.cfg()["stage2"]["pseudo"].get("crossfit", True))
    info = fold_pool(df, arrays["rt_alt"], fold, tr, va, SC.s3(), crossfit=crossfit, seed=SC.seed())
    return df, paths, arrays, info


def pl_repeat(c: dict) -> int:
    """Copies of a pseudo-label positive per epoch: anomaly_repeat x pl.pos_weight, at least 1."""
    return max(1, int(round(int(c["anomaly_repeat"]) * float(c["pl"]["pos_weight"]))))


def epoch_plan_v3(info: dict, epoch: int, n_norm: int, repeat: int, salt: int, n_pl_repeat: int = 1,
                  seed: int | None = None) -> list:
    """[(table index, aug seed)] of one epoch: every anomaly x repeat, every pseudo-label positive x n_pl_repeat,
    n_norm normals drawn without replacement with the hard-negative weights. The AGC swap of a sampled orig row is
    decided by the dataset from the aug seed (twin_swap), so it is reproducible from this plan alone."""
    rng = np.random.default_rng([SC.seed() if seed is None else int(seed), int(salt), int(epoch)])
    a = np.concatenate([np.repeat(info["train_anom"], int(repeat)),
                        np.repeat(info["train_pl_pos"], int(n_pl_repeat))])
    pool, w = info["train_norm"], info["norm_w"]
    k = min(int(n_norm), len(pool))
    nm = rng.choice(pool, size=k, replace=False, p=w / w.sum()) if k else np.zeros(0, np.int64)
    items = rng.permutation(np.concatenate([a, nm]).astype(np.int64))
    seeds = rng.integers(0, 2**31 - 1, size=len(items))
    return list(zip(items.tolist(), seeds.tolist()))


def twin_swap(i: int, rng: np.random.Generator, rt_alt: np.ndarray, p_rt: float) -> int:
    """The row actually loaded for plan item i: its AGC twin with probability p_rt (first draw of the item's rng,
    always consumed so the rest of the augmentation does not depend on whether a twin exists)."""
    u = rng.random()
    j = int(rt_alt[i])
    return j if (j >= 0 and u < p_rt) else int(i)


# ============================================================================ dataset
class CropDatasetV3(torch.utils.data.Dataset):
    """Items are (table_index, aug_seed); aug_seed < 0 = deterministic core crop (validation / inference).
    Item 'tab' = [9 context columns, 16 thermal_v3 columns] in SC.TAB_COLS_V3 order. Under jitter the context part
    is recomputed from the re-rectified crop (module_stats_v3 + the stored image medians of the row); the
    thermal_v3 part is an image-level measurement (neighbour z's need the other modules) and is never recomputed.
    'idx' is the row actually loaded (the AGC twin after a swap)."""

    def __init__(self, store, arrays: dict, train: bool, cfg: dict | None = None, geom: tuple | None = None):
        self.store = store
        self.a = arrays
        self.train = bool(train)
        self.S, self.pad, self.P = geom or SC.crop_geom()
        c = cfg or SC.s3()
        self.jit_frac, self.jit_scale = float(c["jitter"]["frac"]), float(c["jitter"]["scale"])
        a = c["aug"]
        self.p_rt = float(a["p_rt"])
        self.p_gt, self.p_cand = float(a["p_gt_jitter"]), float(a["p_cand_jitter"])
        self.p_flip, self.p_rot90 = float(a["p_flip"]), float(a["p_rot90"])

    def __len__(self):
        return len(self.a["row"])

    def _ctx(self, j: int, core: np.ndarray) -> np.ndarray:
        st = SC.module_stats_v3(core)
        med = dict(zip(SC.MED_KEYS_V3, self.a["med"][j]))
        return SC.ctx_vector_v3(st, med)

    def __getitem__(self, item):
        i, sd = (item if isinstance(item, (tuple, list)) else (item, -1))
        i = int(i)
        a = self.a
        if sd < 0 or not self.train:
            core = SC.core_of(self.store.get(int(a["set_id"][i]), int(a["row"][i])), self.S, self.pad)
            return self._pack(core, a["ctx"][i], i)
        rng = np.random.default_rng(int(sd))
        j = twin_swap(i, rng, a["rt_alt"], self.p_rt)
        padded = self.store.get(int(a["set_id"][j]), int(a["row"][j]))
        gt = bool(a["is_gt"][j])
        if rng.random() < (self.p_gt if gt else self.p_cand):
            mult = 1.0 if gt else 0.5
            core = SC.jitter_warp(padded, self.S, self.pad, rng, self.jit_frac * mult, self.jit_scale * mult)
            ctx = self._ctx(j, core)
        else:
            core = SC.core_of(padded, self.S, self.pad)
            ctx = a["ctx"][j]
        if rng.random() < self.p_flip:
            core = core[:, ::-1]
        if rng.random() < self.p_flip:
            core = core[::-1]
        if rng.random() < self.p_rot90:
            core = np.rot90(core, k=int(rng.integers(1, 4)))
        return self._pack(np.ascontiguousarray(core), ctx, j)

    def _pack(self, core, ctx, j: int) -> dict:
        a = self.a
        tab = np.concatenate([np.asarray(ctx, np.float32), np.asarray(a["v3"][j], np.float32)])
        return {"img": core, "tab": tab, "y": np.float32(max(int(a["target"][j]), 0)),
                "cause": np.int64(a["cause"][j]), "idx": np.int64(j)}


def _worker_init(worker_id: int) -> None:
    """DataLoader workers are SPAWNED (rule R5: never fork after OpenCV / CUDA use): strict folds, write guard
    and a single OpenCV thread in every worker."""
    import cv2
    V.bootstrap()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make_loader_v3(ds, sampler, batch: int, workers: int, train: bool):
    kw = {}
    if workers > 0:
        kw = {"multiprocessing_context": "spawn", "worker_init_fn": _worker_init, "persistent_workers": True,
              "prefetch_factor": 4}
    return torch.utils.data.DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=workers,
                                       collate_fn=M.collate, pin_memory=True, drop_last=train, **kw)


# ============================================================================ evaluation
def evaluate(model, loader, df, arrays, cause_ids) -> dict:
    out = M.predict(model, loader, tta=("none",), want_feats=False)
    i = out["idx"]
    y = arrays["target"][i]
    src = df["source"].to_numpy()[i]
    view = df["view"].to_numpy()[i]
    res = {"all": SC.bin_metrics(y, out["p"])}
    for name, m in (("gt", src == "gt"), ("cand", src == "cand"), ("orig", view == "orig"), ("agc", view == "agc"),
                    ("cand_orig", (src == "cand") & (view == "orig")), ("cand_agc", (src == "cand") & (view == "agc"))):
        res[name] = SC.bin_metrics(y[m], out["p"][m])
    cz = arrays["cause"][i]
    m = (y == 1) & (cz >= 0)
    res["cause"] = SC.cause_metrics(cz[m], out["cause"][m], cause_ids)
    res["tabnn"] = {"gt": SC.bin_metrics(y[src == "gt"], out["p_tabnn"][src == "gt"]),
                    "cand": SC.bin_metrics(y[src == "cand"], out["p_tabnn"][src == "cand"])}
    res["vis"] = {"gt": SC.bin_metrics(y[src == "gt"], out["p_vis"][src == "gt"]),
                  "cand": SC.bin_metrics(y[src == "cand"], out["p_vis"][src == "cand"])}
    return res


def _score(v: dict) -> float:
    a = v["all"]["auprc"]
    return -1.0 if a is None else float(a)


def _f(x):
    return "-" if x is None else f"{x:.4f}"


# ============================================================================ training
def make_meta(arch: str, fold: int, cause_ids: list) -> dict:
    c = SC.s3()
    A = arch_cfg(arch)
    Sz, pad, _ = SC.crop_geom()
    return {"mod": "IR", "version": "v3", "arch": arch, "fold": int(fold), "timm": A["timm"],
            "input_size": int(A["input"]), "crop_size": Sz, "pad": pad, "channels": dict(SC.CH),
            "tab_cols": list(SC.TAB_COLS_V3), "tab_tf": list(SC.TAB_TF_V3), "ctx_cols": list(SC.CTX_COLS_V3),
            "v3_cols": list(SC.FEAT_COLS_V3), "tab_drop": float(c["tab_drop"]),
            "tab_soft_clip": float(c["tab_soft_clip"]), "tab_aux_weight": float(c["tab_aux_weight"]),
            "cause_ids": list(cause_ids), "hidden": int(c["hidden"]), "tab_hidden": int(c["tab_hidden"]),
            "dropout": float(c["dropout"]), "drop_path": float(c["drop_path"]), "smoke": V.SMOKE,
            "schedule": V.cfg().get("schedule"), "crop_sig": SC.crop_sig(),
            "budget": {k: c[k] for k in ("epochs", "normals_per_epoch", "anomaly_repeat", "hardneg_weight", "lr",
                                         "wd", "loss")}}


def hotspot_causes() -> list:
    import reasonbank as R
    return R.clusters_for(SC.ANOM)


def build_training(arch: str, fold: int):
    cause_ids = hotspot_causes()
    df, paths, arrays, info = fold_tables_v3(fold, cause_ids)
    if not len(info["train_anom"]) or not len(info["train_norm"]):
        raise RuntimeError(f"fold {fold}: empty train pool (anomalies {len(info['train_anom'])}, normals "
                           f"{len(info['train_norm'])}) - check the crop sets")
    meta = make_meta(arch, fold, cause_ids)
    model = M.build_model(meta, pretrained=True)
    r = info["train_tab_rows"]
    model.fit_tab(np.concatenate([arrays["ctx"][r], arrays["v3"][r]], axis=1))
    model.to(DEV).to(memory_format=torch.channels_last)
    return df, paths, arrays, info, meta, model, cause_ids


class Trainer:
    """Optimiser / schedule / step with the automatic gradient-checkpointing fallback on CUDA OOM (v1 logic on
    the v2 config)."""

    def __init__(self, model, meta, arrays, info, total_steps: int):
        c = SC.s3()
        A = arch_cfg(meta["arch"])
        self.model = model
        self.ckpt_mode = str(A.get("grad_ckpt", "auto")).lower()
        self.ckpt_on = False
        if self.ckpt_mode == "true":
            self.enable_ckpt()
        self.opt = torch.optim.AdamW(M.param_groups(model, float(c["lr"]), float(c["wd"]), float(c["head_lr_mult"])),
                                     lr=float(c["lr"]), betas=(0.9, 0.999), fused=True)
        warm = max(1, int(round(float(c["warmup_frac"]) * total_steps)))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, M.cosine_lambda(total_steps, warm, float(c["min_lr_frac"])))
        self.bin_loss = M.binary_loss_fn(c)
        n_c = len(meta["cause_ids"])
        cz = arrays["cause"][np.concatenate([info["train_anom"], info["train_pl_pos"]])]
        counts = np.bincount(cz[cz >= 0], minlength=n_c)
        self.cause_w = torch.tensor(M.class_balanced_weights(counts, float(c["cause_beta"])), dtype=torch.float32,
                                    device=DEV)
        self.cause_counts = counts.tolist()
        self.lam = float(c["cause_weight"])
        self.clip = float(c["grad_clip"])
        self.tab_drop = float(c["tab_drop"])
        self.tab_aux = float(c["tab_aux_weight"])

    def enable_ckpt(self):
        self.model.backbone.set_grad_checkpointing(True)
        self.ckpt_on = True

    def _step(self, b):
        x = b["img"].to(DEV, non_blocking=True)
        tab = b["tab"].to(DEV, non_blocking=True)
        y = b["y"].to(DEV, non_blocking=True)
        cz = b["cause"].to(DEV, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, cl, _, tl = self.model(x, tab, tab_drop=self.tab_drop, return_tab=True)
        lb = self.bin_loss(lg.float(), y)
        lb_tab = self.bin_loss(tl.float(), y) if self.tab_aux > 0 else lg.sum() * 0.0
        m = (y > 0.5) & (cz >= 0)
        lc = (torch.nn.functional.cross_entropy(cl.float()[m], cz[m], weight=self.cause_w)
              if bool(m.any()) else lg.sum() * 0.0)
        loss = lb + self.lam * lc + self.tab_aux * lb_tab
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss (bin {float(lb)}, cause {float(lc)}, tab "
                                     f"{float(lb_tab)})")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        self.sched.step()
        return float(lb.detach()), float(lc.detach())

    def step(self, b):
        try:
            return self._step(b)
        except torch.cuda.OutOfMemoryError:
            if self.ckpt_on or self.ckpt_mode != "auto":
                raise
        self.opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()               # report the checkpointed peak, not the failed attempt
        log("   [oom] enabling gradient checkpointing and retrying")
        self.enable_ckpt()
        return self._step(b)


def save_ckpt(path: Path, model, meta: dict) -> None:
    path = V.guard_write(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, tmp)
    os.replace(tmp, path)


def _setup_torch() -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def train_one(arch: str, fold: int, workers: int | None) -> dict:
    c = SC.s3()
    A = arch_cfg(arch)
    out_dir = SC.ckpt_dir(arch, fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_json = out_dir / "DONE.json"
    if done_json.exists():                               # retraining: the old flag must not outlive the weights
        done_json.unlink()
    salt = SC.stable_hash("IR", "v3", arch, fold)
    C.seed_everything(SC.seed() + salt % 1000)
    _setup_torch()
    df, paths, arrays, info, meta, model, cause_ids = build_training(arch, fold)
    batch = int(A["batch"])
    ib = int(A.get("infer_batch", 2 * batch))
    epochs = int(c["epochs"])
    sel = str(c.get("ckpt_select", "last")).lower()
    if sel not in ("last", "best"):
        raise ValueError(f"stage3.ckpt_select must be 'last' or 'best', got {sel!r}")
    n_plr = pl_repeat(c)
    n_items = (len(info["train_anom"]) * int(c["anomaly_repeat"]) + len(info["train_pl_pos"]) * n_plr
               + min(int(c["normals_per_epoch"]), len(info["train_norm"])))
    spe = max(1, n_items // batch)
    tr = Trainer(model, meta, arrays, info, total_steps=spe * epochs)
    store = SC.CropStore(paths)
    sampler = M.PlanSampler()
    nw = int(workers if workers is not None else c["workers"])
    ld_tr = make_loader_v3(CropDatasetV3(store, arrays, train=True), sampler, batch, nw, True)
    vs = M.PlanSampler()
    vs.set_plan([(int(i), -1) for i in info["val"]])
    ld_va = make_loader_v3(CropDatasetV3(store, arrays, train=False), vs, ib, nw, False)
    log(f"[IR/{arch}/fold{fold}] train imgs {info['n_train_imgs']} anomalies {info['n_anom']} {info['n_anom_by_set']} "
        f"(with AGC twin {info['n_twin_anom']}) pl pos {info['n_pl_pos']} x{n_plr} hardneg {info['n_pl_hardneg']} | "
        f"normal pool {info['n_norm_pool']} (hard {info['n_hard']}, with twin {info['n_twin_norm']}) | val rows "
        f"{info['n_val']} (pos {info['n_val_pos']}) | {spe} steps/epoch x {epochs} | cause counts "
        f"{dict(zip(cause_ids, tr.cause_counts))}")
    hist, best, best_ep = [], -np.inf, -1
    torch.cuda.reset_peak_memory_stats()
    t_all = time.time()
    for ep in range(epochs):
        sampler.set_plan(epoch_plan_v3(info, ep, int(c["normals_per_epoch"]), int(c["anomaly_repeat"]), salt, n_plr))
        model.train()
        t0, n_img, lb_s, lc_s, k = time.time(), 0, 0.0, 0.0, 0
        for b in ld_tr:
            lb, lc = tr.step(b)
            lb_s += lb
            lc_s += lc
            k += 1
            n_img += b["img"].shape[0]
            if k % 50 == 0:
                log(f"   ep{ep} {k}/{spe} loss {lb_s / k:.4f}/{lc_s / k:.4f} {n_img / (time.time() - t0):.1f} img/s")
        if k == 0:
            raise RuntimeError(f"[IR/{arch}/fold{fold}] epoch {ep} produced no batch ({n_items} items, batch {batch})")
        t_train = time.time() - t0
        t1 = time.time()
        if len(info["val"]):
            v = evaluate(model, ld_va, df, arrays, cause_ids)
        else:
            v = {"all": SC.bin_metrics([], [])}
        t_val = time.time() - t1
        sc = _score(v)
        rec = {"epoch": ep, "loss_bin": lb_s / k, "loss_cause": lc_s / k, "steps": k,
               "train_sec": round(t_train, 1), "train_img_s": round(n_img / max(t_train, 1e-6), 1),
               "val_sec": round(t_val, 1), "lr": tr.sched.get_last_lr()[0], "val": v, "score": sc,
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "grad_ckpt": tr.ckpt_on}
        hist.append(rec)
        log(f"   ep{ep} train {t_train:.0f}s ({rec['train_img_s']} img/s) val {t_val:.0f}s | AUPRC all "
            f"{_f(v['all']['auprc'])} gt {_f(v.get('gt', {}).get('auprc'))} cand orig "
            f"{_f(v.get('cand_orig', {}).get('auprc'))} cand agc {_f(v.get('cand_agc', {}).get('auprc'))} | AUROC "
            f"{_f(v['all']['auroc'])} | cause acc {_f(v.get('cause', {}).get('acc'))} | peak {rec['peak_gb']} GB")
        if sc >= best:
            best, best_ep = sc, ep
            if sel == "best":
                save_ckpt(out_dir / "best.pt", model, {**meta, "best_epoch": ep, "selected_epoch": ep,
                                                       "ckpt_select": sel, "val": v, "grad_ckpt": tr.ckpt_on})
    if sel == "last":                                    # fixed schedule: the final epoch, independent of fold-val
        save_ckpt(out_dir / "best.pt", model, {**meta, "best_epoch": best_ep, "selected_epoch": epochs - 1,
                                               "ckpt_select": sel, "val": hist[-1]["val"], "grad_ckpt": tr.ckpt_on})
    sel_ep = epochs - 1 if sel == "last" else best_ep
    done = {"mod": "IR", "arch": arch, "fold": fold, "best_epoch": best_ep, "best_score": best,
            "ckpt_select": sel, "selected_epoch": sel_ep, "selected_score": hist[sel_ep]["score"],
            "selected_val": hist[sel_ep]["val"], "best_val": hist[best_ep]["val"], "history": hist,
            "total_sec": round(time.time() - t_all, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "info": {k: v for k, v in info.items() if not isinstance(v, np.ndarray)}, "batch": batch,
            "grad_ckpt": tr.ckpt_on, "smoke": V.SMOKE, "schedule": V.cfg().get("schedule"),
            "crop_sig": meta["crop_sig"], "tab_cols": meta["tab_cols"], "time": SC.now()}
    V.write_json(done_json, done)
    V.mark_done(f"STAGE_3_TRAIN_IR_{arch}_f{fold}", {"best_epoch": best_ep, "best_auprc": best, "ckpt_select": sel,
                                                      "selected_epoch": sel_ep,
                                                      "selected_auprc": done["selected_score"],
                                                      "sec": done["total_sec"], "peak_gb": done["peak_gb"]})
    del ld_tr, ld_va, model, tr
    torch.cuda.empty_cache()
    return done


# ============================================================================ probe
def probe(archs: list, fold: int, n_it: int, workers: int | None) -> dict:
    """Speed / VRAM probe: n_it real training iterations + 20 inference batches per arch on the fold's crops.
    No checkpoint is written; results are merged into diagnostics/stage3_v2_probe.json."""
    res = V.read_json(SC.PROBE) if SC.PROBE.exists() else {}
    c = SC.s3()
    _setup_torch()
    for arch in archs:
        A = arch_cfg(arch)
        tag = f"IR/{arch}@b{A['batch']}"
        try:
            df, paths, arrays, info, meta, model, _ = build_training(arch, fold)
            batch, ib = int(A["batch"]), int(A.get("infer_batch", 2 * int(A["batch"])))
            tr = Trainer(model, meta, arrays, info, total_steps=n_it + 10)
            store = SC.CropStore(paths)
            plan, ep = [], 0
            while len(plan) < (n_it + 1) * batch:
                plan += epoch_plan_v3(info, ep, int(c["normals_per_epoch"]), int(c["anomaly_repeat"]), 1, pl_repeat(c))
                ep += 1
            sampler = M.PlanSampler()
            sampler.set_plan(plan[:(n_it + 1) * batch])
            nw = int(workers if workers is not None else c["workers"])
            ld = make_loader_v3(CropDatasetV3(store, arrays, train=True), sampler, batch, nw, True)
            model.train()
            torch.cuda.reset_peak_memory_stats()
            times, t_prev = [], None
            for k, b in enumerate(ld):
                tr.step(b)
                torch.cuda.synchronize()
                t = time.time()
                if t_prev is not None:
                    times.append(t - t_prev)
                t_prev = t
                if k + 1 >= n_it:
                    break
            del ld
            st = np.array(times[4:] if len(times) > 8 else times)
            train_peak = torch.cuda.max_memory_allocated() / 2**30
            rows = np.resize(info["val"] if len(info["val"]) else np.arange(len(arrays["row"])), ib * 21)
            vs = M.PlanSampler()
            vs.set_plan([(int(i), -1) for i in rows])
            ldv = make_loader_v3(CropDatasetV3(store, arrays, train=False), vs, ib, nw, False)
            torch.cuda.reset_peak_memory_stats()
            model.eval()
            n_inf, t0 = 0, None
            with torch.no_grad():
                for k, b in enumerate(ldv):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        model(b["img"].to(DEV, non_blocking=True), b["tab"].to(DEV, non_blocking=True))
                    torch.cuda.synchronize()
                    if k == 0:
                        t0 = time.time()
                    else:
                        n_inf += b["img"].shape[0]
            del ldv
            sec_it = float(np.median(st)) if len(st) else float("nan")
            r = {"batch": batch, "infer_batch": ib, "input": meta["input_size"], "iters": len(times) + 1,
                 "sec_per_iter_median": round(sec_it, 4), "train_img_s": round(batch / sec_it, 1) if sec_it > 0 else None,
                 "train_peak_alloc_gb": round(train_peak, 2), "grad_ckpt": tr.ckpt_on, "workers": nw,
                 "infer_img_s": round(n_inf / max(time.time() - t0, 1e-6), 1) if t0 else None,
                 "infer_peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "items_per_epoch": int(len(info["train_anom"]) * int(c["anomaly_repeat"])
                                        + len(info["train_pl_pos"]) * pl_repeat(c)
                                        + min(int(c["normals_per_epoch"]), len(info["train_norm"]))),
                 "fold": fold, "smoke": V.SMOKE, "time": SC.now()}
            del model, tr
        except torch.cuda.OutOfMemoryError as e:
            r = {"oom": str(e)[:200], "time": SC.now()}
        torch.cuda.empty_cache()
        res.setdefault("records", {})[tag] = r
        log(f"[probe {tag}] {json.dumps(r)}")
    V.write_json(SC.PROBE, res)
    return res


# ============================================================================ main
def restore_flag(arch: str, fold: int) -> None:
    """A finished model that is skipped: (re)write its logs flag when the run was killed between DONE.json and the
    flag, and say so when the crop sets were rebuilt after it was trained (the model stays valid - it does not
    depend on row ids - but it was fitted on the previous candidates / pseudo-labels)."""
    d = V.read_json(SC.ckpt_dir(arch, fold) / "DONE.json")
    flag = f"STAGE_3_TRAIN_IR_{arch}_f{fold}"
    if not V.is_done(flag):
        V.mark_done(flag, {"best_epoch": d.get("best_epoch"), "best_auprc": d.get("best_score"),
                           "ckpt_select": d.get("ckpt_select"), "selected_epoch": d.get("selected_epoch"),
                           "selected_auprc": d.get("selected_score"), "sec": d.get("total_sec"),
                           "peak_gb": d.get("peak_gb"), "restored": True})
    then, now = d.get("crop_sig"), SC.norm_sig(SC.crop_sig())
    if then is not None and then != now:
        changed = sorted(k for k in now if then.get(k) != now[k])
        log(f"[IR/{arch}/fold{fold}] WARN the crop sets {changed} were rebuilt after this model was trained "
            f"({d.get('time')}); pass --force to retrain on the current crops")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=None, help="comma list (default: V.run_folds())")
    ap.add_argument("--archs", default=None, help="comma list (default: all of stage3.archs)")
    ap.add_argument("--force", action="store_true", help="retrain even if best.pt + DONE.json exist")
    ap.add_argument("--probe", type=int, default=0, help="speed / VRAM probe with N iterations (no checkpoint)")
    ap.add_argument("--batch", type=int, default=None, help="override the batch size of the selected archs")
    ap.add_argument("--grad-ckpt", default=None, choices=["auto", "true", "false"])
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (default stage3.workers)")
    args = ap.parse_args()
    V.require_gpu_lock()
    if not torch.cuda.is_available():
        raise RuntimeError("s3v2_train.py needs a CUDA device (CUDA_VISIBLE_DEVICES is empty or no GPU)")
    archs = [a.strip() for a in (args.archs or ",".join(SC.s3()["archs"])).split(",") if a.strip()]
    folds = V.run_folds() if args.folds is None else [int(f) for f in args.folds.split(",") if f.strip()]
    for a in archs:
        arch_cfg(a)                                      # validates the name
        if args.batch:
            ARCH_OVERRIDE.setdefault(a, {})["batch"] = int(args.batch)
            ARCH_OVERRIDE[a]["infer_batch"] = 2 * int(args.batch)
        if args.grad_ckpt:
            ARCH_OVERRIDE.setdefault(a, {})["grad_ckpt"] = args.grad_ckpt
    if args.probe:
        probe(archs, folds[0], int(args.probe), args.workers)
        return 0
    summary = {}
    for fold in folds:
        for arch in archs:
            tag = f"IR/{arch}/fold{fold}"
            if SC.model_done(arch, fold) and not args.force:
                log(f"[{tag}] best.pt + DONE.json exist -> skip")
                summary[tag] = "skip"
                restore_flag(arch, fold)
                continue
            with V.timed(f"stage3v2/train/{tag}"):
                d = train_one(arch, fold, args.workers)
            summary[tag] = {"best_epoch": d["best_epoch"], "auprc": d["best_score"],
                            "selected_epoch": d["selected_epoch"], "selected_auprc": d["selected_score"],
                            "sec": d["total_sec"]}
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
