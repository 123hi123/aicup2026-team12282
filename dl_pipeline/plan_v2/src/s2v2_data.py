# -*- coding: utf-8 -*-
"""Stage 2a of plan_v2 (SCHEMAS_V2.md section 6.1, WP-C): Ultralytics datasets of the IR localisers, per
(round, branch, strict fold).

    python src/s2v2_data.py --round {1,2} [--branches seg,obb,obbg] [--folds 0,..] [--workers 12] [--force]

Layout (under V.SCRATCH = <write root>/cache/scratch, i.e. private to a smoke tree):
    yolo/IR_extras/r{r}/fold{k}/gray/{name}.png          generated extra images (gray, background 0)
                               /{detrend3,pure_gray}/{name}.png   the same image rendered per input kind
                               /manifest.json            {hash, counts, records: [{name, kind, base, objects, info}]}
    yolo/IR_extras/r2/pl/{detrend3,pure_gray}/{stem}.png  pseudo-labelled TEST images, `amb` modules blacked out
                                                          (a symlink to the cache when the image has none)
    yolo/IR_{branch}_r{r}/fold{k}/images/{train,val}/{name}.png   symlinks
                                 /labels/{train,val}/{name}.txt   v1 label_lines(objs, "IR", arch)
                                 /data.yaml, DONE.json

Train items of fold k (val = the fold-val ORIGINALS only, labels from GT; rule R8):
    orig       every fold-train stem                                   {stem}
    agc_anom   AGC twin(s) of every fold-train stem with a hotspot     {stem}__agc[, {stem}__agc2 ...]
    agc_extra  AGC twins of aug.agc_extra_imgs hotspot-free stems      {stem}__agcx
    paste      aug.hotspot_paste_imgs module-swap images (v1 plan)     paste_{i:04d}     (AGC with prob paste_agc_p)
    pl         round 2: pseudo-labelled test images (cross-fitted)     pl__{stem}[, pl__{stem}__r{j}]
    pl_agc     round 2: AGC twin of a gray-domain pl image             pl__{stem}__agc

Every random decision is drawn from rng([seed, round, fold, KIND_ID]) (planning) and
rng([seed, round, fold, KIND_ID, i]) (the image of item i of that kind), so a rebuild is bit-identical and the
round-2 twins of an image are another AGC realisation than its round-1 twins.

Images are written with V.imwrite (channel order [ch0, ch1, ch2] stored BGR on disk, exactly like the Stage-1
caches), so a generated twin and a cached original reach the detector with the same channel order.
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (must be the first project import: rule R2)

import argparse
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

import stage2_data as D1
import v2_preproc as VP

C = V.C
MOD = "IR"
ROUNDS = (1, 2)
INPUT_KINDS = ("detrend3", "pure_gray")
KIND_ID = {"agc_anom": 1, "agc_extra": 2, "paste": 3, "pl": 4, "pl_agc": 5}
EXTRA_KINDS = ("agc_anom", "agc_extra", "paste", "pl_agc")       # generated per (round, fold)
TRAIN_KINDS = ("orig", "agc_anom", "agc_extra", "paste", "pl", "pl_agc")
NORMAL_GROUPS = D1.NORMAL_GROUPS
VIS_DIR = V.DIAG / "stage2_v2_aug_vis"
PL_TABLE = "pseudo_labels_ir.parquet"
PL_IMAGES = "images.parquet"
PL_IMAGE_COLS = ("stem", "domain", "pl_fold", "used_det", "n_hardneg")
PL_ROW_COLS = ("stem", "poly", "label", "pl_kind")
_AGC_INFO = ("k", "k_lo", "k2", "iqr_target", "iqr_pre", "iqr_post", "clip_frac", "frac240", "frac250", "palette",
             "quality", "clipped", "pal_method")


def log(msg: str) -> None:
    print(f"[s2v2_data] {msg}", flush=True)


# ============================================================================ config / paths
def s2() -> dict:
    return V.cfg()["stage2"]


def branch_cfg(branch: str) -> dict:
    b = s2()["branches"]
    if branch not in b:
        raise ValueError(f"branch must be one of {sorted(b)}, got {branch!r}")
    c = b[branch]
    if c["arch"] not in ("seg", "obb") or c["input"] not in INPUT_KINDS:
        raise ValueError(f"stage2.branches.{branch}: arch must be seg|obb and input one of {INPUT_KINDS}, got {c}")
    return c


def _check_round(round: int) -> int:
    if int(round) not in ROUNDS:
        raise ValueError(f"round must be 1 or 2, got {round!r}")
    return int(round)


def extras_dir(round: int, fold: int) -> Path:
    return V.SCRATCH / "yolo" / "IR_extras" / f"r{_check_round(round)}" / f"fold{int(fold)}"


def pl_dir() -> Path:
    """Blacked-out pseudo-labelled test images of round 2, shared by all folds."""
    return V.SCRATCH / "yolo" / "IR_extras" / "r2" / "pl"


def dataset_dir(round: int, branch: str, fold: int) -> Path:
    branch_cfg(branch)
    return V.SCRATCH / "yolo" / f"IR_{branch}_r{_check_round(round)}" / f"fold{int(fold)}"


def data_yaml(round: int, branch: str, fold: int) -> Path:
    return dataset_dir(round, branch, fold) / "data.yaml"


@contextmanager
def _locked(path: Path):
    V.guard_write(path)
    with D1.file_lock(path):
        yield


def _sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _jsonable(v):
    """numpy scalars -> python; NaN / inf -> None (strict JSON)."""
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    return v


# ============================================================================ pure image helpers
def input_image(kind: str, gray: np.ndarray, mask: np.ndarray, scale: dict) -> np.ndarray:
    """HxWx3 uint8 detector input of kind `detrend3` (v2_preproc.ir_detrend3 with the given module scale, channels
    [ch0, ch1, ch2]) or `pure_gray` (the gray replicated to 3 channels); background 0 in every channel."""
    m = np.asarray(mask, dtype=bool)
    g = np.asarray(gray)
    if g.ndim != 2 or g.shape != m.shape:
        raise ValueError(f"input_image: gray {g.shape} and mask {m.shape} must be the same HxW")
    if kind == "detrend3":
        return VP.ir_detrend3(g, m, scale)
    if kind == "pure_gray":
        return np.repeat(np.where(m, g, 0).astype(np.uint8)[..., None], 3, axis=2)
    raise ValueError(f"input kind must be one of {INPUT_KINDS}, got {kind!r}")


def branch_image(branch: str, gray: np.ndarray, mask: np.ndarray, scale: dict) -> np.ndarray:
    """The detector input of `branch` for a gray image: detrend3 (seg, obb; `scale` = the ORIG image's module scale,
    v2_preproc.load_scale(split, stem), so that a twin shares sigma and the SEs with its original) or the replicated
    gray (obbg). Same pixels as the Stage-1 cache for an unmodified gray."""
    return input_image(branch_cfg(branch)["input"], gray, mask, scale)


def blackout(img: np.ndarray, quads: list, dilate_px: float) -> np.ndarray:
    """Copy of `img` with every channel zeroed inside the quads (rasterised like the v1 paste region: fillPoly on
    pixel centres, 1/16 px precision), grown by `dilate_px` (Euclidean; 0 = exactly the quads)."""
    out = np.array(img, copy=True)
    if out.ndim not in (2, 3):
        raise ValueError(f"blackout: expected HxW or HxWxC, got shape {out.shape}")
    H, W = out.shape[:2]
    region = np.zeros((H, W), np.uint8)
    for q in quads or []:
        p = np.asarray(q, dtype=np.float64).reshape(-1, 2)
        if len(p) < 3 or not np.isfinite(p).all():
            raise ValueError(f"blackout: invalid quad {np.asarray(q).tolist()}")
        cv2.fillPoly(region, [np.round(p * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    if not region.any():
        return out
    if float(dilate_px) > 0:
        dist = cv2.distanceTransform((region == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        region = (dist <= float(dilate_px) + 1e-6).astype(np.uint8)
    out[region > 0] = 0
    return out


# ============================================================================ planning (pure)
def plan_items(round: int, fold: int, train_stems, val_stems, anomaly_stems, groups: dict, pl_images,
               cfg: dict) -> dict:
    """Pure, deterministic item plan of one (round, fold) dataset.

    train_stems / val_stems: the strict fold lists; anomaly_stems: stems with >= 1 hotspot GT; groups: stem -> Gxx;
    pl_images: records of pseudo_labels_ir/images.parquet (dicts with stem, domain, pl_fold, used_det, n_hardneg;
    ignored in round 1); cfg: the v2 config (seed, stage2.aug, stage2.pseudo).

    -> {"train": [item], "val": [item], "counts": {kind: n}, "agc_share", "pseudo_share", "n_train", "n_val"}
    item = {name, kind, base, split, agc[, idx]}: `idx` is the item's index inside its kind (the image rng of the
    generated kinds is rng([seed, round, fold, KIND_ID[kind], idx])); `paste` items are SLOTS (the swaps are
    attached by ensure_extras; a slot the v1 planner cannot fill is dropped). Validation items are the fold-val
    originals only (R8): a pseudo-labelled image or a train stem in val raises ValueError."""
    round, fold = _check_round(round), int(fold)
    aug, ps, seed = cfg["stage2"]["aug"], cfg["stage2"]["pseudo"], int(cfg["seed"])
    train, val = sorted(train_stems), sorted(val_stems)
    tset, vset = set(train), set(val)
    if len(tset) != len(train) or len(vset) != len(val):
        raise ValueError("plan_items: duplicate stems in the fold lists")
    if tset & vset:
        raise ValueError(f"plan_items: {len(tset & vset)} stems are in both the train and the val list of fold "
                         f"{fold}, e.g. {sorted(tset & vset)[:3]}")
    anom_set = set(anomaly_stems)
    items = [{"name": s, "kind": "orig", "base": s, "split": "train", "agc": False} for s in train]

    # ---- AGC twins of the hotspot images (replace v1's plain oversampling duplicate)
    rep = int(aug["anomaly_oversample"])
    i = 0
    for s in train:
        if s in anom_set:
            for j in range(1, max(rep, 1)):
                items.append({"name": f"{s}__agc" if j == 1 else f"{s}__agc{j}", "kind": "agc_anom", "base": s,
                              "split": "train", "agc": True, "idx": i})
                i += 1

    # ---- AGC twins of further (hotspot-free) fold-train images, normal groups x3
    pool = [s for s in train if s not in anom_set]
    n_extra = min(int(aug["agc_extra_imgs"]), len(pool))
    if n_extra > 0:
        rng = np.random.default_rng([seed, round, fold, KIND_ID["agc_extra"]])
        w = np.array([3.0 if groups.get(s) in NORMAL_GROUPS else 1.0 for s in pool], dtype=np.float64)
        pick = sorted(int(x) for x in rng.choice(len(pool), size=n_extra, replace=False, p=w / w.sum()))
        for i, pi in enumerate(pick):
            items.append({"name": f"{pool[pi]}__agcx", "kind": "agc_extra", "base": pool[pi], "split": "train",
                          "agc": True, "idx": i})

    # ---- module-swap paste slots
    n_paste = int(aug["hotspot_paste_imgs"]) if (anom_set & tset) else 0
    if n_paste > 0:
        rng = np.random.default_rng([seed, round, fold, KIND_ID["paste"]])
        flags = rng.random(n_paste) < float(aug["paste_agc_p"])
        for i in range(n_paste):
            items.append({"name": f"paste_{i:04d}", "kind": "paste", "base": None, "split": "train",
                          "agc": bool(flags[i]), "idx": i})

    # ---- round 2: pseudo-labelled test images (cross-fitted), hard-negative repeats, AGC twins of gray ones
    n_pl_pseudo = 0
    if round == 2:
        rows = {}
        for r in pl_images or []:
            if not bool(r["used_det"]):
                continue
            stem = str(r["stem"])
            if stem in rows:
                raise ValueError(f"plan_items: pseudo-labelled image {stem} listed twice")
            rows[stem] = r
        bad = sorted(s for s in rows if s in tset or s in vset)
        if bad:
            raise ValueError(f"plan_items: pseudo-labelled stems must be TEST stems, but {bad[:3]} are train stems "
                             f"of fold {fold} (rule R8)")
        hard_rep = max(int(ps["hardneg_repeat"]), 1)
        stems = sorted(rows)
        if bool(ps["crossfit"]):
            stems = [s for s in stems if int(rows[s]["pl_fold"]) != fold]
        rng = np.random.default_rng([seed, round, fold, KIND_ID["pl_agc"]])
        u = rng.random(len(stems))
        i_agc = 0
        for i, s in enumerate(stems):
            r = rows[s]
            pseudo = str(r["domain"]) == "IR_pseudo"
            names = [f"pl__{s}"]
            if int(r["n_hardneg"]) > 0:
                names += [f"pl__{s}__r{j}" for j in range(1, hard_rep)]
            for nm in names:
                items.append({"name": nm, "kind": "pl", "base": s, "split": "test", "agc": False, "pseudo": pseudo,
                              "idx": i})
                n_pl_pseudo += int(pseudo)
            if str(r["domain"]) == "IR_gray" and u[i] < float(aug["pl_gray_agc_p"]):
                items.append({"name": f"pl__{s}__agc", "kind": "pl_agc", "base": s, "split": "test", "agc": True,
                              "idx": i_agc})
                i_agc += 1

    vitems = [{"name": s, "kind": "val", "base": s, "split": "train", "agc": False} for s in val]
    names = [it["name"] for it in items]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"plan_items: duplicate item names {dup[:3]}")
    for it in vitems:                                      # R8, explicit
        if it["name"].startswith("pl__") or it["split"] != "train":
            raise ValueError(f"plan_items: validation item {it['name']} is not a fold-val original")
    counts = {k: sum(it["kind"] == k for it in items) for k in TRAIN_KINDS}
    n_agc = sum(bool(it["agc"]) for it in items)
    n = max(len(items), 1)
    return {"round": round, "fold": fold, "train": items, "val": vitems, "counts": counts,
            "agc_share": n_agc / n, "pseudo_share": (n_agc + n_pl_pseudo) / n,
            "n_train": len(items), "n_val": len(vitems)}


# ============================================================================ pseudo-labels (round 2 inputs)
def pl_signature() -> dict | None:
    """Identity of the pseudo-label set of this run: content hash of the two tables, so that a re-run of S2_pseudo
    with an identical result does not invalidate the datasets (and with them the resume of a round-2 training).
    summary.json must exist (it is written last = the set is complete) but is not hashed: it carries a timestamp
    and the input signature, and nothing a dataset depends on. None when the set does not exist."""
    if not (V.PL_DIR / "summary.json").exists():
        return None
    out = {}
    for n in (PL_TABLE, PL_IMAGES):
        p = V.PL_DIR / n
        if not p.exists():
            return None
        out[n] = hashlib.sha1(p.read_bytes()).hexdigest()[:16]
    return out


def load_pl() -> tuple:
    """(images records, {stem: [row dicts]}) of V.PL_DIR. Raises FileNotFoundError when S2_pseudo did not run; an
    EMPTY set is legal (round 2 then has the round-1 composition)."""
    im = V.load_df(V.PL_DIR / PL_IMAGES)
    rows = V.load_df(V.PL_DIR / PL_TABLE)
    for df, cols, n in ((im, PL_IMAGE_COLS, PL_IMAGES), (rows, PL_ROW_COLS, PL_TABLE)):
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise KeyError(f"{V.PL_DIR / n} lacks columns {miss} (SCHEMAS_V2.md section 6.4)")
    recs = [{"stem": str(a), "domain": str(b), "pl_fold": int(c), "used_det": bool(d), "n_hardneg": int(e)}
            for a, b, c, d, e in zip(im["stem"], im["domain"], im["pl_fold"], im["used_det"], im["n_hardneg"])]
    by_stem: dict = {}
    for stem, poly, label, kind in zip(rows["stem"], rows["poly"], rows["label"], rows["pl_kind"]):
        by_stem.setdefault(str(stem), []).append({"poly": C.poly_from_json(poly).reshape(-1, 2).tolist(),
                                                  "label": None if label is None or label != label else str(label),
                                                  "pl_kind": str(kind)})
    return recs, by_stem


def pl_objects(rows: list) -> tuple:
    """(label objects, amb quads) of one pseudo-labelled image: `amb` modules are blacked out and get no label."""
    objs, amb = [], []
    for r in rows:
        if r["pl_kind"] == "amb":
            amb.append(r["poly"])
            continue
        if r["label"] not in C.CLASS_NAMES[MOD]:
            raise ValueError(f"pseudo_labels_ir: pl_kind {r['pl_kind']!r} row with label {r['label']!r} "
                             f"(expected one of {C.CLASS_NAMES[MOD]})")
        objs.append({"label": r["label"], "points": r["poly"]})
    return objs, amb


# ============================================================================ plan of the real fold
def _anomaly_stems(stems) -> set:
    gt = C.load_gt(MOD)
    return {s for s in stems if any(o["label"] == C.ANOM[MOD] for o in gt[C.key_of("train", MOD, s)])}


def _plan_hash(round: int, fold: int, train_stems: list, sig) -> str:
    c = V.cfg()
    ps = c["stage2"]["pseudo"]
    return _sha({"v": 1, "round": round, "fold": fold, "seed": int(c["seed"]), "smoke": V.SMOKE,
                 "aug": c["stage2"]["aug"], "agc": c["stage1"]["agc"], "detrend": c["stage1"]["detrend"],
                 "pseudo": {k: ps[k] for k in ("hardneg_repeat", "crossfit", "amb")} if round == 2 else None,
                 "pl": sig if round == 2 else None, "train": train_stems})


def fold_plan(round: int, fold: int) -> dict:
    """plan_items on the real strict fold (+ `hash`, `pl_rows`, `warnings`)."""
    round, fold = _check_round(round), int(fold)
    train_stems, val_stems = V.fold_lists(fold)
    warnings = []
    pl_images, pl_rows, sig = [], {}, None
    if round == 2:
        sig = pl_signature()
        pl_images, pl_rows = load_pl()
        if not any(r["used_det"] for r in pl_images):
            warnings.append("empty pseudo-label set (no used_det image): the round-2 dataset has the round-1 "
                            "composition")
    plan = plan_items(round, fold, train_stems, val_stems, _anomaly_stems(train_stems), C.groups(), pl_images,
                      V.cfg())
    test = set(C.stems("test"))
    bad = sorted({it["base"] for it in plan["train"] if it["kind"] in ("pl", "pl_agc")} - test)
    if bad:
        raise ValueError(f"pseudo-labelled stems outside the test set: {bad[:5]}")
    plan.update(hash=_plan_hash(round, fold, train_stems, sig), pl_rows=pl_rows, warnings=warnings,
                train_stems=train_stems, val_stems=val_stems)
    for w in warnings:
        log(f"WARN r{round} f{fold}: {w}")
    return plan


@contextmanager
def _v1_planner(round: int):
    """v1 stage2_data.plan_extras parametrised with the v2 config: aug counts from v2.yaml (no colormap extras),
    a round-dependent seed, and the bank-only cause lookup (rule R10: never the live BERTScore path)."""
    import reasonbank as RB
    import stage5_decide as SD
    c = V.cfg()
    aug = c["stage2"]["aug"]
    seed = int(np.random.SeedSequence([int(c["seed"]), int(round)]).generate_state(1)[0])
    a = {"crack_paste_imgs": 0, "hotspot_paste_imgs": int(aug["hotspot_paste_imgs"]), "glare_imgs": 0,
         "colormap_imgs": 0, "anomaly_oversample": int(aug["anomaly_oversample"]), "paste_colormap_p": 0.0,
         "max_swaps": int(aug["max_swaps"]), "vis_per_kind": int(aug["vis_per_kind"])}
    saved = (D1.aug_cfg, D1.seed, RB.cause_of_reason)
    D1.aug_cfg = lambda: dict(a)
    D1.seed = lambda: seed
    RB.cause_of_reason = lambda reason, label=None: SD.cluster_of_sentence(reason or "", label, allow_live=False)
    try:
        yield
    finally:
        D1.aug_cfg, D1.seed, RB.cause_of_reason = saved


def paste_tasks(round: int, fold: int, train_stems: list) -> list:
    """The v1 module-swap plan ([{dst, swaps: [{src, src_idx, dst_idx, cause}]}]) under the v2 config."""
    with _v1_planner(round):
        tasks = D1.plan_extras(MOD, int(fold), list(train_stems))
    return [{"dst": t["dst"], "swaps": t["swaps"]} for t in tasks if t["kind"] == "paste"]


# ============================================================================ extra-image generation
def exec_task(task: dict) -> dict:
    """Generate one extra image (pool worker) -> manifest record {name, kind, base, objects, info}."""
    cv2.setNumThreads(1)
    kind, name, base = task["kind"], task["name"], task["base"]
    split = "test" if kind == "pl_agc" else "train"
    rng = np.random.default_rng([int(task["seed"]), int(task["round"]), int(task["fold"]), KIND_ID[kind],
                                 int(task["idx"])])
    mask = V.load_mask(split, MOD, base)
    gray = V.load_ir("gray", split, base).copy()
    if gray.shape != mask.shape:
        raise ValueError(f"{split}/{base}: mask {mask.shape} and ir_gray {gray.shape} differ")
    info: dict = {}
    amb = []
    if kind == "pl_agc":
        objs, amb = [dict(o) for o in task["objects"]], list(task["amb"])
    else:
        gt = C.load_gt(MOD)
        objs = [dict(o) for o in gt[C.key_of("train", MOD, base)]]
    if kind == "paste":
        d_stats = D1._img_stats(gray, mask)
        dq = D1._obj_quads(objs)
        done = []
        for sw in task["swaps"]:
            src = V.load_ir("gray", "train", sw["src"])
            smask = V.load_mask("train", MOD, sw["src"])
            sobj = gt[C.key_of("train", MOD, sw["src"])][sw["src_idx"]]
            sq = D1._obj_quads([sobj])[0]
            if D1.module_swap(gray, mask, dq[sw["dst_idx"]], src, smask, sq, rng, D1._img_stats(src, smask),
                              d_stats):
                objs[sw["dst_idx"]]["label"] = C.ANOM[MOD]
                objs[sw["dst_idx"]]["reason"] = sobj.get("reason")
                done.append(sw)
        info["swaps"] = done
    if task["agc"]:
        gray, _, ai = VP.agc_sim(gray, mask, rng, p_clip=float(task["p_clip"]))
        info["agc"] = {k: _jsonable(ai.get(k)) for k in _AGC_INFO}
    gray = np.where(mask, gray, 0).astype(np.uint8)
    scale = VP.load_scale(split, base)
    out = Path(task["out"])
    dil = float(task["dilate_px"])
    V.imwrite(out / "gray" / f"{name}.png", blackout(gray, amb, dil) if amb else gray)
    for ik in INPUT_KINDS:
        img = input_image(ik, gray, mask, scale)
        V.imwrite(out / ik / f"{name}.png", blackout(img, amb, dil) if amb else img)
    return {"name": name, "kind": kind, "base": base, "split": split, "agc": bool(task["agc"]),
            "n_swaps": len(info.get("swaps", [])) if kind == "paste" else None, "n_amb": len(amb),
            "objects": [{"label": o["label"], "points": o["points"]} for o in objs], "info": info}


def _extra_tasks(plan: dict) -> list:
    c = V.cfg()
    aug, ps = c["stage2"]["aug"], c["stage2"]["pseudo"]
    round, fold = plan["round"], plan["fold"]
    common = {"round": round, "fold": fold, "seed": int(c["seed"]), "p_clip": float(aug["twin_p_clip"]),
              "dilate_px": float(ps["amb"]["dilate_px"]), "out": str(extras_dir(round, fold))}
    slots = [it for it in plan["train"] if it["kind"] == "paste"]
    pastes = paste_tasks(round, fold, plan["train_stems"]) if slots else []
    if len(pastes) < len(slots):
        log(f"r{round} f{fold}: the v1 planner filled {len(pastes)} of {len(slots)} paste slots")
    tasks = []
    for it in plan["train"]:
        if it["kind"] not in EXTRA_KINDS:
            continue
        t = {**common, "kind": it["kind"], "name": it["name"], "base": it["base"], "idx": it["idx"],
             "agc": bool(it["agc"])}
        if it["kind"] == "paste":
            if it["idx"] >= len(pastes):
                continue
            t["base"], t["swaps"] = pastes[it["idx"]]["dst"], pastes[it["idx"]]["swaps"]
        elif it["kind"] == "pl_agc":
            t["objects"], t["amb"] = pl_objects(plan["pl_rows"].get(it["base"], []))
        tasks.append(t)
    return tasks


def ensure_extras(round: int, fold: int, workers: int = 12, force: bool = False, plan: dict | None = None) -> dict:
    """Build (once per round / fold / config / pseudo-label set) the generated extra images; returns the manifest
    {hash, round, fold, counts, n_swaps, records}. A manifest whose hash differs (config, fold list or pseudo-label
    set changed) is rebuilt."""
    round, fold = _check_round(round), int(fold)
    plan = plan or fold_plan(round, fold)
    ed = extras_dir(round, fold)
    man = ed / "manifest.json"
    with _locked(ed.parent / f".fold{fold}.lock"):
        if man.exists() and not force:
            m = V.read_json(man)
            if m.get("hash") == plan["hash"]:
                return m
            log(f"extras r{round} f{fold}: manifest hash {m.get('hash')} != {plan['hash']} (config, fold list or "
                f"pseudo-label set changed) -> rebuild")
        if ed.exists():
            shutil.rmtree(V.guard_write(ed))
        ed.mkdir(parents=True, exist_ok=True)
        tasks = _extra_tasks(plan)
        with V.timed(f"stage2v2/data/extras r{round} f{fold} ({len(tasks)} imgs)"):
            if workers > 1 and len(tasks) > 4:
                with V.pool(min(int(workers), len(tasks))) as pool:
                    recs = list(pool.imap(exec_task, tasks, chunksize=2))
            else:
                recs = [exec_task(t) for t in tasks]
        dropped = [r["name"] for r in recs if r["kind"] == "paste" and not r["n_swaps"]]
        for n in dropped:                                  # a paste image without a successful swap is a duplicate
            for sub in ("gray",) + INPUT_KINDS:
                (ed / sub / f"{n}.png").unlink()
        recs = [r for r in recs if r["name"] not in set(dropped)]
        counts = {k: sum(r["kind"] == k for r in recs) for k in EXTRA_KINDS}
        m = {"hash": plan["hash"], "round": round, "fold": fold, "smoke": V.SMOKE, "counts": counts,
             "n_agc": int(sum(r["agc"] for r in recs)), "n_swaps": int(sum(r["n_swaps"] or 0 for r in recs)),
             "paste_dropped": len(dropped), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "records": recs}
        V.write_json(man, m)
        try:
            save_vis(round, fold, recs)
        except Exception as e:                             # diagnostics only: reported, never fatal
            log(f"WARN vis of r{round} f{fold} failed: {e!r}")
        return m


def ensure_pl_images(pl_rows: dict, stems: list, sig) -> dict:
    """Round 2: the pseudo-labelled test images with every `amb` module blacked out, rendered once for all folds
    into pl_dir()/{detrend3,pure_gray}/{stem}.png (a symlink to the Stage-1 cache when there is nothing to black
    out). Returns {stem: {"objects", "n_amb"}}. Rebuilt when the pseudo-label set changed."""
    pd_ = pl_dir()
    man = pd_ / "manifest.json"
    dil = float(s2()["pseudo"]["amb"]["dilate_px"])
    want = _sha({"pl": sig, "dilate_px": dil, "v": 1})
    with _locked(pd_.parent / ".pl.lock"):
        m = V.read_json(man) if man.exists() else {}
        if m.get("hash") != want:
            if pd_.exists():
                shutil.rmtree(V.guard_write(pd_))
            m = {"hash": want, "images": {}}
        todo = [s for s in sorted(set(stems)) if s not in m["images"]]
        for s in todo:
            objs, amb = pl_objects(pl_rows.get(s, []))
            for ik in INPUT_KINDS:
                dst = pd_ / ik / f"{s}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if amb:
                    img = blackout(V.load_ir(ik, "test", s), amb, dil)       # stored (BGR) order
                    V.imwrite(dst, np.ascontiguousarray(img[..., ::-1]))     # imwrite takes RGB -> same file order
                else:
                    src = V.ir_path(ik, "test", s)
                    if not src.exists():
                        raise FileNotFoundError(f"{src} missing (IR cache '{ik}', produced by S1_cache)")
                    D1._link(V.guard_write(dst), src)
            m["images"][s] = {"objects": objs, "n_amb": len(amb)}
        if todo or not man.exists():
            V.write_json(man, m)
    return {s: m["images"][s] for s in set(stems)}


# ============================================================================ dataset
def _dataset_hash(plan: dict, branch: str) -> str:
    b = branch_cfg(branch)
    return _sha({"plan": plan["hash"], "branch": branch, "arch": b["arch"], "input": b["input"]})


def build_dataset(round: int, branch: str, fold: int, workers: int = 12, force: bool = False,
                  force_extras: bool | None = None) -> Path:
    """Create (idempotently) the Ultralytics dataset of (round, branch, fold); returns data.yaml. `force` rebuilds
    the link / label tree; `force_extras` (default = force) also regenerates the extras shared by the branches.
    A finished dataset is reused only when its hash (config, fold lists, pseudo-label set, branch) is unchanged."""
    round, fold = _check_round(round), int(fold)
    b = branch_cfg(branch)
    arch, ik = b["arch"], b["input"]
    dd = dataset_dir(round, branch, fold)
    flag = dd / "DONE.json"
    plan = fold_plan(round, fold)
    want = _dataset_hash(plan, branch)
    if flag.exists() and not force:
        if V.read_json(flag).get("hash") == want and data_yaml(round, branch, fold).exists():
            return data_yaml(round, branch, fold)
        log(f"IR_{branch}_r{round} f{fold}: dataset is stale (config, fold list or pseudo-label set changed) -> "
            f"rebuild")
    man = ensure_extras(round, fold, workers=workers, force=force if force_extras is None else bool(force_extras),
                        plan=plan)
    recs = {r["name"]: r for r in man["records"]}
    pl_stems = sorted({it["base"] for it in plan["train"] if it["kind"] == "pl"})
    pl = ensure_pl_images(plan["pl_rows"], pl_stems, pl_signature()) if pl_stems else {}
    gt = C.load_gt(MOD)
    ed = extras_dir(round, fold)
    with _locked(dd.parent / f".fold{fold}.lock"), V.timed(f"stage2v2/data/build IR_{branch}_r{round} f{fold}"):
        V.guard_write(dd)
        if flag.exists():
            flag.unlink()                                  # the tree is invalid from here until the new flag
        for sub in ("images", "labels"):
            if (dd / sub).exists():
                shutil.rmtree(dd / sub)
        items = {"train": [], "val": []}
        kinds: dict = {k: 0 for k in TRAIN_KINDS}
        n_agc = 0
        for it in plan["train"]:
            k, name = it["kind"], it["name"]
            if k == "orig":
                src, objs = V.ir_path(ik, "train", it["base"]), gt[C.key_of("train", MOD, it["base"])]
            elif k == "pl":
                src, objs = pl_dir() / ik / f"{it['base']}.png", pl[it["base"]]["objects"]
            else:
                if name not in recs:
                    if k == "paste":                       # unfilled / unsuccessful paste slot
                        continue
                    raise KeyError(f"extras manifest {ed / 'manifest.json'} lacks {name} ({k})")
                src, objs = ed / ik / f"{name}.png", recs[name]["objects"]
                n_agc += int(recs[name]["agc"])
            kinds[k] += 1
            items["train"].append((name, src, objs))
        for it in plan["val"]:
            items["val"].append((it["name"], V.ir_path(ik, "train", it["base"]),
                                 gt[C.key_of("train", MOD, it["base"])]))
        fo = V.fold_of()
        wrong = [n for n, _, _ in items["val"] if fo.get(n) != fold]
        if wrong:                                          # R8: val = strict fold-val originals, nothing else
            raise RuntimeError(f"IR_{branch}_r{round} f{fold}: validation items {wrong[:3]} are not strict "
                               f"fold-{fold} stems")
        names = C.CLASS_NAMES[MOD]
        stats = {}
        for split, lst in items.items():
            idir, ldir = dd / "images" / split, dd / "labels" / split
            idir.mkdir(parents=True, exist_ok=True)
            ldir.mkdir(parents=True, exist_ok=True)
            n_obj = {n: 0 for n in names}
            for name, src, objs in lst:
                if not Path(src).exists():
                    raise FileNotFoundError(f"{src} missing (item {name} of IR_{branch}_r{round} fold {fold}; "
                                            f"Stage-1 caches come from S1_cache, extras from this step)")
                D1._link(idir / f"{name}.png", Path(src))
                lines = D1.label_lines(objs, MOD, arch)
                (ldir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                for ln in lines:
                    n_obj[names[int(ln.split(" ", 1)[0])]] += 1
            stats[split] = {"images": len(lst), "objects": n_obj}
        if not items["train"] or not items["val"]:
            raise RuntimeError(f"IR_{branch}_r{round} f{fold}: empty train ({len(items['train'])}) or val "
                               f"({len(items['val'])}) list")
        y = (f"# plan_v2 stage2 IR {branch} round {round} fold {fold} (generated by s2v2_data.py)\n"
             f"path: {dd}\ntrain: images/train\nval: images/val\n"
             f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
        data_yaml(round, branch, fold).write_text(y, encoding="utf-8")
        n_tr = len(items["train"])
        n_pl_pseudo = sum(1 for it in plan["train"] if it["kind"] == "pl" and it.get("pseudo"))
        V.write_json(flag, {"hash": want, "round": round, "branch": branch, "arch": arch, "input": ik, "fold": fold,
                            "smoke": V.SMOKE, "stats": stats, "kinds": kinds,
                            "agc_share": round_(n_agc / n_tr), "pseudo_share": round_((n_agc + n_pl_pseudo) / n_tr),
                            "n_train_stems": len(plan["train_stems"]), "n_val_stems": len(plan["val_stems"]),
                            "n_pl_images": len(pl_stems), "pl_signature": pl_signature() if round == 2 else None,
                            "warnings": plan["warnings"], "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"IR_{branch}_r{round} f{fold}: {json.dumps(stats)} kinds={kinds} agc_share={n_agc / n_tr:.3f}")
    return data_yaml(round, branch, fold)


def round_(x: float, nd: int = 4) -> float:
    return float(np.round(float(x), nd))


# ============================================================================ visualisation (diagnostics)
def _draw(img: np.ndarray, objs) -> np.ndarray:
    out = np.ascontiguousarray(img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2))
    for o in objs:
        p = np.round(np.asarray(D1._obj_quads([o])[0])).astype(np.int32)
        cv2.polylines(out, [p], True, (255, 60, 40) if o["label"] != "solar_panel" else (60, 220, 60), 1)
    return out


def save_vis(round: int, fold: int, recs: list) -> None:
    """aug.vis_per_kind sheets per kind: [original gray | generated gray + labels | its detrend3 input]."""
    n_per = int(s2()["aug"]["vis_per_kind"])
    ed = extras_dir(round, fold)
    seen: dict = {}
    for r in recs:
        k = r["kind"]
        if seen.get(k, 0) >= n_per:
            continue
        seen[k] = seen.get(k, 0) + 1
        base = V.load_ir("gray", r["split"], r["base"])
        g = cv2.imread(str(ed / "gray" / f"{r['name']}.png"), cv2.IMREAD_GRAYSCALE)
        d3 = cv2.imread(str(ed / "detrend3" / f"{r['name']}.png"), cv2.IMREAD_COLOR)
        if g is None or d3 is None:
            raise FileNotFoundError(f"extra image {r['name']} missing under {ed}")
        gap = np.full((base.shape[0], 6, 3), 255, np.uint8)
        sheet = np.concatenate([_draw(base, []), gap, _draw(g, r["objects"]), gap, d3[..., ::-1]], axis=1)
        V.imwrite(VIS_DIR / f"r{round}_f{fold}_{k}_{seen[k]}.jpg", sheet, quality=88)


# ============================================================================ CLI
def parse_folds(s: str) -> list:
    """"0,2" -> [0, 2]; "ALL" / "" -> V.run_folds(). Folds outside 0..n_folds-1 are refused."""
    if s is None or s.strip().upper() in ("", "ALL"):
        return list(V.run_folds())
    try:
        out = [int(x) for x in s.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"--folds: expected a comma list of integers or ALL, got {s!r}") from None
    bad = [f for f in out if f not in range(V.n_folds())]
    if bad:
        raise SystemExit(f"--folds: {bad} outside 0..{V.n_folds() - 1}")
    return out


def parse_branches(s: str | None) -> list:
    if s is None or s.strip().upper() in ("", "ALL"):
        return list(V.BRANCHES)
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in V.BRANCHES]
    if bad:
        raise SystemExit(f"invalid branches {bad}; allowed {list(V.BRANCHES)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True, choices=ROUNDS)
    ap.add_argument("--branches", default=",".join(V.BRANCHES))
    ap.add_argument("--folds", default="ALL")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="rebuild the extras and the dataset trees")
    args = ap.parse_args()
    branches, folds = parse_branches(args.branches), parse_folds(args.folds)
    log(f"PLAN={V.V2} SMOKE={V.SMOKE} round={args.round} branches={branches} folds={folds}")
    for f in folds:
        for i, br in enumerate(branches):                  # extras are shared by the branches: force them once
            build_dataset(args.round, br, f, workers=args.workers, force=args.force,
                          force_extras=args.force and i == 0)


if __name__ == "__main__":
    main()
