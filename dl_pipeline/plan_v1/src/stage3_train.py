# -*- coding: utf-8 -*-
"""Stage 3b (PLAN.md strategy 3): module-level anomaly + cause classifiers per (modality, arch, fold).

    flock /tmp/aicup_gpu.lock python src/stage3_train.py                        # all 2 mods x 2 archs x 5 folds
    python src/stage3_train.py --folds 0 --mods EO --archs convnext --lock /tmp/aicup_gpu.lock   # one model
    python src/stage3_train.py --probe 50                                          # speed / VRAM probe, no ckpt

Per (mod, arch, fold k): timm backbone (cfg stage3.archs) + tabular MLP over [ctx_* + thermal_v2 FEATURE_COLS]
(Tabular-Visual Late Fusion, robust train-fold standardisation in the checkpoint, tab dropout) -> fused penultimate
(hidden) ->
  (a) binary anomaly logit, focal (default) or ASL loss;
  (b) cause logits over reasonbank.clusters_for(ANOM[mod]); class-balanced CE on anomaly samples only.
Training rows = fold-train images only: GT objects (on-the-fly quad jitter re-rectified from the padded crop),
OOF candidates of those images (target 1 = IoU >= 0.5 with an anomaly GT, 0 = normal / background,
ambiguous anomaly overlaps ignored), EO synthetic-glare normals, IR colormap round-tripped twins
(substituted for the original GT crop with prob aug.p_rt and as extra hard negatives).
Each epoch: every anomaly x anomaly_repeat + normals_per_epoch normals sampled without replacement with
hard negatives (G05-G12, high raw glare EO, glare / round-trip augmented, detector false-positive candidates)
up-weighted by hardneg_weight.  bf16 autocast, channels_last, AdamW (+head lr mult), warmup + cosine,
gradient checkpointing enabled automatically on CUDA OOM (grad_ckpt: auto).
Validation each epoch on fold-val GT objects + candidates (all anomalies + val_max_normals normals):
AUPRC / AUROC / best-F1, cause acc / macro-F1 (+ the visual-only ablation through the null tabular embedding) - for
REPORTING only by default: the checkpoint used for OOF / test inference is the final epoch of the fixed schedule
(stage3.ckpt_select 'last'), because the fold-val images are exactly the images whose OOF rows this model produces
(selecting the best of the epochs on ~70-90 anomalies fits val noise and biases the OOF scores Stage 5 tunes on).
'best' restores best-epoch-by-fused-AUPRC selection.  DONE.json records both best_epoch (val) and selected_epoch ->
checkpoints/cls_{eo,ir}_crop/{arch}/fold{k}/best.pt (SCHEMAS.md name of the selected checkpoint) (+ DONE.json,
logs/STAGE_3_TRAIN_{MOD}_{arch}_f{k}.DONE).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import reasonbank as R  # noqa: E402
import stage3_common as S  # noqa: E402
import stage3_model as M  # noqa: E402

DEV = "cuda"


@contextmanager
def gpu_lock(path: str | None):
    """Optional per-model exclusive GPU lock (fcntl, same semantics as `flock path cmd`)."""
    if not path:
        yield
        return
    with open(path, "a+") as fh:
        t0 = time.time()
        fcntl.flock(fh, fcntl.LOCK_EX)
        if time.time() - t0 > 1:
            print(f"   [lock] waited {time.time() - t0:.0f}s for {path}", flush=True)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ============================================================================ data selection
def fold_tables(mod: str, fold: int, cause_ids: list, use_cand: bool = True):
    """-> df, paths, arrays, dict(train_anom, train_norm, norm_w, val, n_*)"""
    df, paths = S.load_crop_table(mod)
    if not use_cand:
        df = df[df["source"] != "cand"].reset_index(drop=True)
    elif not (df["set"] == "oof").any():
        raise RuntimeError(f"no OOF candidate crops for {mod} (run stage3_crops --steps oof, or --no-cand)")
    df = df[df["split"] == "train"].reset_index(drop=True)
    L = S.fold_lists(fold)
    tr, va = set(L["train"]), set(L["val"])
    c = S.s3()
    is_tr, is_va = df["stem"].isin(tr).to_numpy(), df["stem"].isin(va).to_numpy()
    tgt = df["target"].to_numpy()
    aug = df["aug"].to_numpy()
    base = aug == "none"
    anom = np.nonzero(is_tr & base & (tgt == 1))[0]
    norm = np.nonzero(is_tr & (tgt == 0))[0]
    # ---- hard negatives
    hard = df["group"].isin(S.NORMAL_GROUPS).to_numpy() | (aug != "none")
    if mod == "EO":
        g = df["st_glare_raw"].to_numpy()
        ref = g[is_tr & base & (tgt == 0)]
        if len(ref):
            hard |= g >= np.quantile(ref, float(c["hardneg_glare_q"]))
    if "f_max_anom" in df.columns:
        fa = df["f_max_anom"].fillna(0).to_numpy()
        hard |= (df["source"].to_numpy() == "cand") & (fa >= float(c["hardneg_det_conf"]))
    w = np.where(hard[norm], float(c["hardneg_weight"]), 1.0)
    # ---- validation subset: base rows of fold-val images, all anomalies + val_max_normals normals
    va_rows = np.nonzero(is_va & base & (tgt >= 0))[0]
    va_pos = va_rows[tgt[va_rows] == 1]
    va_neg = va_rows[tgt[va_rows] == 0]
    rng = np.random.default_rng(S.seed() + fold)
    k = min(len(va_neg), int(c["val_max_normals"]))
    va_sel = np.sort(np.concatenate([va_pos, rng.choice(va_neg, k, replace=False)])) if k else va_pos
    arrays = M.table_arrays(df, mod, cause_ids)
    info = {"train_anom": anom, "train_norm": norm, "norm_w": w, "val": va_sel,
            "n_train_imgs": len(tr), "n_val_imgs": len(va), "n_anom": int(len(anom)), "n_norm_pool": int(len(norm)),
            "n_hard": int(hard[norm].sum()), "n_val": int(len(va_sel)), "n_val_pos": int(len(va_pos)),
            "n_anom_by_source": {s: int((df["source"].to_numpy()[anom] == s).sum()) for s in ("gt", "cand")},
            "train_tab_rows": np.nonzero(is_tr & (tgt >= 0))[0]}
    return df, paths, arrays, info


def epoch_plan(info: dict, epoch: int, n_norm: int, repeat: int, salt: int):
    rng = np.random.default_rng([S.seed(), salt, epoch])
    a = np.repeat(info["train_anom"], repeat)
    pool, w = info["train_norm"], info["norm_w"]
    k = min(int(n_norm), len(pool))
    nm = rng.choice(pool, size=k, replace=False, p=w / w.sum()) if k else np.zeros(0, np.int64)
    items = rng.permutation(np.concatenate([a, nm]).astype(np.int64))
    seeds = rng.integers(0, 2**31 - 1, size=len(items))
    return list(zip(items.tolist(), seeds.tolist()))


# ============================================================================ evaluation
def evaluate(model, loader, df, arrays, idx_rows, cause_ids) -> dict:
    out = M.predict(model, loader, tta=("none",), want_feats=False)
    i = out["idx"]
    y = arrays["target"][i]
    src = df["source"].to_numpy()[i]
    res = {"all": S.bin_metrics(y, out["p"]),
           "gt": S.bin_metrics(y[src == "gt"], out["p"][src == "gt"]),
           "cand": S.bin_metrics(y[src == "cand"], out["p"][src == "cand"])}
    cz = arrays["cause"][i]
    m = (y == 1) & (cz >= 0)
    res["cause"] = S.cause_metrics(cz[m], out["cause"][m], cause_ids)
    res["tabnn"] = {"gt": S.bin_metrics(y[src == "gt"], out["p_tabnn"][src == "gt"]),
                    "cand": S.bin_metrics(y[src == "cand"], out["p_tabnn"][src == "cand"])}
    res["vis"] = {"gt": S.bin_metrics(y[src == "gt"], out["p_vis"][src == "gt"]),
                  "cand": S.bin_metrics(y[src == "cand"], out["p_vis"][src == "cand"]),
                  "cause": S.cause_metrics(cz[m], out["cause_vis"][m], cause_ids)}
    return res


def _score(v: dict) -> float:
    a = v["all"]
    if a["auprc"] is not None:
        return a["auprc"]
    return -1.0


# ============================================================================ training
def make_meta(mod: str, arch: str, fold: int, cause_ids: list) -> dict:
    c = S.s3()
    A = c["archs"][arch]
    Sz, pad, P = S.crop_geom(mod)
    return {"mod": mod, "arch": arch, "fold": fold, "timm": A["timm"], "input_size": int(A["input"][mod]),
            "crop_size": Sz, "pad": pad, "tab_cols": S.TAB_COLS[mod], "tab_tf": S.TAB_TF[mod],
            "ctx_cols": S.CTX_COLS[mod], "v2_cols": S.FEAT_COLS[mod], "tab_drop": float(c["tab_drop"]),
            "tab_soft_clip": float(c["tab_soft_clip"]), "tab_aux_weight": float(c["tab_aux_weight"]),
            "v2_cfg": c["v2"],
            "cause_ids": list(cause_ids), "hidden": int(c["hidden"]), "tab_hidden": int(c["tab_hidden"]),
            "dropout": float(c["dropout"]), "drop_path": float(c["drop_path"]), "smoke": C.SMOKE,
            "profile": c["profile"], "budget": {k: c[k] for k in ("epochs", "normals_per_epoch", "anomaly_repeat",
                                                                  "hardneg_weight", "lr", "wd", "loss")}}


def build_training(mod, arch, fold, use_cand=True):
    cause_ids = R.clusters_for(C.ANOM[mod])
    df, paths, arrays, info = fold_tables(mod, fold, cause_ids, use_cand)
    meta = make_meta(mod, arch, fold, cause_ids)
    model = M.build_model(meta, pretrained=True)
    r = info["train_tab_rows"]
    model.fit_tab(np.concatenate([arrays["ctx"][r], arrays["v2"][r]], axis=1))
    model.to(DEV).to(memory_format=torch.channels_last)
    return df, paths, arrays, info, meta, model, cause_ids


class Trainer:
    """Optimiser / schedule / step with automatic gradient-checkpointing fallback on CUDA OOM."""

    def __init__(self, model, meta, arrays, info, total_steps: int):
        c = S.s3()
        A = c["archs"][meta["arch"]]
        self.model = model
        self.ckpt_mode = A.get("grad_ckpt", "auto")
        self.ckpt_on = False
        if self.ckpt_mode is True or str(self.ckpt_mode).lower() == "true":
            self.enable_ckpt()
        self.opt = torch.optim.AdamW(M.param_groups(model, float(c["lr"]), float(c["wd"]), float(c["head_lr_mult"])),
                                     lr=float(c["lr"]), betas=(0.9, 0.999), fused=True)
        warm = max(1, int(round(float(c["warmup_frac"]) * total_steps)))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, M.cosine_lambda(total_steps, warm, float(c["min_lr_frac"])))
        self.bin_loss = M.binary_loss_fn(c)
        n_c = len(meta["cause_ids"])
        cz = arrays["cause"][info["train_anom"]]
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
        if self.tab_aux > 0:
            lb_tab = self.bin_loss(tl.float(), y)
        else:
            lb_tab = lg.sum() * 0.0
        m = (y > 0.5) & (cz >= 0)
        lc = (torch.nn.functional.cross_entropy(cl.float()[m], cz[m], weight=self.cause_w)
              if bool(m.any()) else lg.sum() * 0.0)
        loss = lb + self.lam * lc + self.tab_aux * lb_tab
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        self.sched.step()
        return float(lb.detach()), float(lc.detach())

    def step(self, b):
        oom = False
        try:
            return self._step(b)
        except torch.cuda.OutOfMemoryError:
            if self.ckpt_on or str(self.ckpt_mode).lower() not in ("auto",):
                raise
            oom = True
        if oom:
            self.opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()          # report the checkpointed peak, not the failed attempt
            print("   [oom] enabling gradient checkpointing and retrying", flush=True)
            self.enable_ckpt()
            return self._step(b)


def train_one(mod: str, arch: str, fold: int, args) -> dict:
    c = S.s3()
    A = c["archs"][arch]
    out_dir = S.ckpt_dir(mod, arch, fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    salt = S.stable_hash(mod, arch, fold)
    C.seed_everything(S.seed() + salt % 1000)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    df, paths, arrays, info, meta, model, cause_ids = build_training(mod, arch, fold, not args.no_cand)
    batch = int(A["batch"])
    ib = int(A.get("infer_batch", 2 * batch))
    epochs = int(c["epochs"])
    sel = str(c.get("ckpt_select", "last")).lower()
    if sel not in ("last", "best"):
        raise ValueError(f"stage3.ckpt_select must be 'last' or 'best', got {sel!r}")
    n_items = len(info["train_anom"]) * int(c["anomaly_repeat"]) + min(int(c["normals_per_epoch"]),
                                                                      len(info["train_norm"]))
    spe = max(1, n_items // batch)
    tr = Trainer(model, meta, arrays, info, total_steps=spe * epochs)
    store = S.CropStore(paths)
    sampler = M.PlanSampler()
    workers = int(args.workers if args.workers is not None else c["workers"])
    ld_tr = M.make_loader(M.CropDataset(mod, store, arrays, train=True), sampler, batch, workers, True)
    vs = M.PlanSampler()
    vs.set_plan([(int(i), -1) for i in info["val"]])
    ld_va = M.make_loader(M.CropDataset(mod, store, arrays, train=False), vs, ib, workers, False)
    print(f"[{mod}/{arch}/fold{fold}] train imgs {info['n_train_imgs']} anomalies {info['n_anom']} "
          f"{info['n_anom_by_source']} normal pool {info['n_norm_pool']} (hard {info['n_hard']}) | val rows "
          f"{info['n_val']} (pos {info['n_val_pos']}) | {spe} steps/epoch x {epochs} | cause counts "
          f"{dict(zip(cause_ids, tr.cause_counts))}", flush=True)
    hist, best, best_ep = [], -np.inf, -1
    torch.cuda.reset_peak_memory_stats()
    t_all = time.time()
    for ep in range(epochs):
        sampler.set_plan(epoch_plan(info, ep, int(c["normals_per_epoch"]), int(c["anomaly_repeat"]), salt))
        model.train()
        t0, n_img, lb_s, lc_s, k = time.time(), 0, 0.0, 0.0, 0
        for b in ld_tr:
            lb, lc = tr.step(b)
            lb_s += lb
            lc_s += lc
            k += 1
            n_img += b["img"].shape[0]
            if k % 50 == 0:
                print(f"   ep{ep} {k}/{spe} loss {lb_s / k:.4f}/{lc_s / k:.4f} "
                      f"{n_img / (time.time() - t0):.1f} img/s", flush=True)
        t_train = time.time() - t0
        t1 = time.time()
        v = evaluate(model, ld_va, df, arrays, info["val"], cause_ids)
        t_val = time.time() - t1
        sc = _score(v)
        rec = {"epoch": ep, "loss_bin": lb_s / max(k, 1), "loss_cause": lc_s / max(k, 1), "steps": k,
               "train_sec": round(t_train, 1), "train_img_s": round(n_img / max(t_train, 1e-6), 1),
               "val_sec": round(t_val, 1), "val_img_s": round(len(info["val"]) / max(t_val, 1e-6), 1),
               "lr": tr.sched.get_last_lr()[0], "val": v, "score": sc,
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "grad_ckpt": tr.ckpt_on}
        hist.append(rec)
        print(f"   ep{ep} train {t_train:.0f}s ({rec['train_img_s']} img/s) val {t_val:.0f}s | AUPRC all "
              f"{_f(v['all']['auprc'])} gt {_f(v['gt']['auprc'])} cand {_f(v['cand']['auprc'])} | AUROC "
              f"{_f(v['all']['auroc'])} | bestF1 {_f(v['all']['best_f1'])} | cause acc {_f(v['cause']['acc'])} "
              f"mF1 {_f(v['cause']['macro_f1'])} | visual-only AUPRC gt {_f(v['vis']['gt']['auprc'])} cand "
              f"{_f(v['vis']['cand']['auprc'])} | tab-NN gt {_f(v['tabnn']['gt']['auprc'])} cand "
              f"{_f(v['tabnn']['cand']['auprc'])} | peak {rec['peak_gb']} GB", flush=True)
        if sc >= best:
            best, best_ep = sc, ep
            if sel == "best":
                save_ckpt(out_dir / "best.pt", model, {**meta, "best_epoch": ep, "selected_epoch": ep,
                                                       "ckpt_select": sel, "val": v, "grad_ckpt": tr.ckpt_on})
    if sel == "last":                               # fixed schedule: the final epoch, independent of fold-val
        save_ckpt(out_dir / "best.pt", model, {**meta, "best_epoch": best_ep, "selected_epoch": epochs - 1,
                                               "ckpt_select": sel, "val": hist[-1]["val"], "grad_ckpt": tr.ckpt_on})
    sel_ep = epochs - 1 if sel == "last" else best_ep
    done = {"mod": mod, "arch": arch, "fold": fold, "best_epoch": best_ep, "best_score": best,
            "ckpt_select": sel, "selected_epoch": sel_ep,
            "selected_score": hist[sel_ep]["score"] if sel_ep >= 0 else None,
            "selected_val": hist[sel_ep]["val"] if sel_ep >= 0 else None,
            "best_val": hist[best_ep]["val"] if best_ep >= 0 else None, "history": hist,
            "total_sec": round(time.time() - t_all, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "info": {k: v for k, v in info.items() if not isinstance(v, np.ndarray)}, "batch": batch,
            "grad_ckpt": tr.ckpt_on, "smoke": C.SMOKE, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    C.write_json(out_dir / "DONE.json", done)
    C.mark_done(f"STAGE_3_TRAIN_{mod}_{arch}_f{fold}", {"best_epoch": best_ep, "best_auprc": best,
                                                         "ckpt_select": sel, "selected_epoch": sel_ep,
                                                         "selected_auprc": done["selected_score"],
                                                         "sec": done["total_sec"], "peak_gb": done["peak_gb"]})
    del ld_tr, ld_va, model, tr
    torch.cuda.empty_cache()
    return done


def save_ckpt(path: Path, model, meta: dict):
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, tmp)
    os.replace(tmp, path)


def _f(x):
    return "-" if x is None else f"{x:.4f}"


# ============================================================================ probe
def full_counts() -> dict:
    """Expected full-run row counts per modality (GT from labels; candidates ~ cand_mult x modules)."""
    gt = C.load_gt()
    out = {}
    sub = C.PLAN_MAIN / "submissions" / "sub_v0_official_baseline.json"
    n_test = {}
    if sub.exists():
        d = json.loads(sub.read_text(encoding="utf-8"))
        items = d.items() if isinstance(d, dict) else []
        for k, v in items:
            m = "EO" if "/EO/" in k else ("IR" if "/IR/" in k else None)
            if m:
                n_test[m] = n_test.get(m, 0) + (len(v) if isinstance(v, list) else 0)
    for m in C.MODS:
        n_gt = sum(len(v) for k, v in gt.items() if f"/{m}/" in k)
        n_a = sum(o["label"] == C.ANOM[m] for k, v in gt.items() if f"/{m}/" in k for o in v)
        out[m] = {"gt": n_gt, "anom": n_a, "oof_cand": int(1.3 * n_gt),
                  "test_cand": int(1.3 * n_test.get(m, 0.6655 * n_gt))}
    return out


def probe(args):
    """Real-budget speed / VRAM probe: N training iterations + inference batches per (mod, arch).
    Records are keyed '{MOD}/{arch}@b{batch}[_ckpt-{mode}]' and merged into diagnostics/stage3_probe.json;
    full-run estimates are recomputed for every profile in stage3_common.PROFILES."""
    res = json.loads(S.PROBE.read_text()) if S.PROBE.exists() else {}
    for mod in args.mods:
        for arch in args.archs:
            A0 = S.s3()["archs"][arch]
            tag = f"{mod}/{arch}@b{A0['batch']}" + ("" if str(A0.get("grad_ckpt", "auto")) == "auto"
                                                   else f"_ckpt-{A0['grad_ckpt']}")
            try:
                r = _probe_one(mod, arch, args)
            except torch.cuda.OutOfMemoryError as e:
                r = {"oom": str(e)[:200]}
                torch.cuda.empty_cache()
            res.setdefault("records", {})[tag] = r
            print(f"[probe {tag}] {json.dumps(r)}", flush=True)
    res["counts_assumed"] = full_counts()
    res["estimates"] = {p: estimate_profile(res["records"], p, res["counts_assumed"]) for p in S.PROFILES}
    C.write_json(S.PROBE, res)
    print(json.dumps({p: v["total_h"] for p, v in res["estimates"].items()}))


def _find_record(records: dict, mod: str, arch: str, batch: int):
    """Probe record for (mod, arch, batch): the auto-checkpointing run, else a forced no-checkpointing run
    (equivalent when auto never hit OOM)."""
    for tag in (f"{mod}/{arch}@b{batch}", f"{mod}/{arch}@b{batch}_ckpt-false"):
        r = records.get(tag)
        if isinstance(r, dict) and "train_img_s" in r:
            return tag, r
    return None, None


def estimate_profile(records: dict, profile: str, counts: dict) -> dict:
    full = S.s3_full(profile)
    out, tot = {}, {"train_h": 0.0, "infer_h": 0.0}
    missing = []
    for mod in C.MODS:
        for arch, A in full["archs"].items():
            tag, r = _find_record(records, mod, arch, int(A["batch"]))
            if r is None:
                missing.append(f"{mod}/{arch}@b{A['batch']}")
                continue
            e = estimate_full(mod, r, full, counts[mod])
            e["probe_record"] = tag
            out[f"{mod}/{arch}"] = e
            tot["train_h"] += e["train_h_5folds"]
            tot["infer_h"] += e["infer_h_5folds"]
    tot = {k: round(v, 2) for k, v in tot.items()}
    tot["all_h"] = round(tot["train_h"] + tot["infer_h"], 2)
    return {"per_model": out, "total_h": tot, "missing_probes": missing,
            "budget": {k: full[k] for k in ("epochs", "normals_per_epoch", "anomaly_repeat", "val_max_normals",
                                             "anchor_normals", "tta")} | {"swin_batch": full["archs"]["swin"]["batch"]}}


def _probe_one(mod, arch, args) -> dict:
    """N real-batch training iterations + ~20 inference batches of one (mod, arch) on fold-0 crops."""
    with gpu_lock(args.lock):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = True
        df, paths, arrays, info, meta, model, cause_ids = build_training(mod, arch, 0, not args.no_cand)
        A = S.s3()["archs"][arch]
        batch = int(A["batch"])
        ib = int(A.get("infer_batch", 2 * batch))
        n_it = int(args.probe)
        tr = Trainer(model, meta, arrays, info, total_steps=n_it + 10)
        store = S.CropStore(paths)
        sampler = M.PlanSampler()
        plan = []
        ep = 0
        while len(plan) < (n_it + 1) * batch:
            plan += epoch_plan(info, ep, int(S.s3()["normals_per_epoch"]), int(S.s3()["anomaly_repeat"]), 1)
            ep += 1
        sampler.set_plan(plan[:(n_it + 1) * batch])
        workers = int(args.workers if args.workers is not None else S.s3()["workers"])
        ds = M.CropDataset(mod, store, arrays, train=True)
        # pure data-loading throughput (CPU side)
        ld = M.make_loader(ds, sampler, batch, workers, True)
        t0, nb = time.time(), 0
        for b in ld:
            nb += 1
            if nb == 5:
                t0 = time.time()
            if nb >= 25:
                break
        data_img_s = (nb - 5) * batch / max(time.time() - t0, 1e-6)
        del ld
        ld = M.make_loader(ds, sampler, batch, workers, True)
        model.train()
        times = []
        torch.cuda.synchronize()
        t_prev = time.time()
        for k, b in enumerate(ld):
            tr.step(b)
            torch.cuda.synchronize()
            t = time.time()
            times.append(t - t_prev)
            t_prev = t
            if k + 1 >= n_it:
                break
        st = np.array(times[5:]) if len(times) > 10 else np.array(times)
        train_peak = torch.cuda.max_memory_allocated() / 2**30
        train_res = torch.cuda.max_memory_reserved() / 2**30
        del ld
        # inference throughput (single view, infer batch): 21 FULL batches (cycled rows) so cudnn autotuning of a
        # partial last batch never lands inside the timed window; the first batch (autotune) is not timed
        vs = M.PlanSampler()
        base_rows = info["val"] if len(info["val"]) else np.arange(len(arrays["row"]))
        rows = np.resize(base_rows, ib * 21)
        vs.set_plan([(int(i), -1) for i in rows[: ib * 21]])
        ldv = M.make_loader(M.CropDataset(mod, store, arrays, train=False), vs, ib, workers, False)
        torch.cuda.reset_peak_memory_stats()
        model.eval()
        n_inf, t0 = 0, None
        with torch.no_grad():
            for k, b in enumerate(ldv):
                x = b["img"].to(DEV, non_blocking=True)
                cx = b["tab"].to(DEV, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(x, cx)
                torch.cuda.synchronize()
                if k == 0:
                    t0 = time.time()
                else:
                    n_inf += x.shape[0]
        inf_img_s = n_inf / max(time.time() - t0, 1e-6) if t0 else None
        inf_peak = torch.cuda.max_memory_allocated() / 2**30
        sec_it = float(np.median(st))
        r = {"batch": batch, "infer_batch": ib, "input": meta["input_size"], "crop": meta["crop_size"],
             "iters": len(times), "sec_per_iter_median": round(sec_it, 4),
             "sec_per_iter_mean": round(float(st.mean()), 4), "train_img_s": round(batch / sec_it, 1),
             "train_peak_alloc_gb": round(train_peak, 2), "train_peak_reserved_gb": round(train_res, 2),
             "grad_ckpt": tr.ckpt_on, "data_only_img_s": round(data_img_s, 1), "workers": workers,
             "infer_img_s": round(inf_img_s, 1) if inf_img_s else None,
             "infer_peak_alloc_gb": round(inf_peak, 2)}
        del model, tr, ldv
        torch.cuda.empty_cache()
        return r


def estimate_full(mod: str, r: dict, full: dict, cnt: dict) -> dict:
    """Full-run time of one (mod, arch) from probe throughput and a (non-smoke) stage-3 config.
    Assumptions: fold-train has 80% of the anomalies, each GT anomaly also yields ~0.95 matched candidate;
    per-model overhead ~60 s train (startup, checkpoints) + ~30 s inference."""
    nf = C.N_FOLDS
    a = cnt["anom"] * 1.95
    per_epoch = 0.8 * a * int(full["anomaly_repeat"]) + int(full["normals_per_epoch"])
    val_rows = 0.2 * a + int(full["val_max_normals"])
    e = int(full["epochs"])
    inf = max(r["infer_img_s"] or 1.0, 1e-6)
    train_s = e * (per_epoch / r["train_img_s"] + val_rows / inf) + 60
    v = len(full["tta"])
    inf_rows = 0.2 * (cnt["gt"] + cnt["oof_cand"]) + cnt["test_cand"] + cnt["anom"] + int(full["anchor_normals"])
    inf_s = v * inf_rows / inf + 30
    return {"samples_per_epoch": int(per_epoch), "val_rows": int(val_rows), "epochs": e, "tta_views": v,
            "train_min_per_fold": round(train_s / 60, 1), "infer_min_per_fold": round(inf_s / 60, 1),
            "train_h_5folds": round(nf * train_s / 3600, 2), "infer_h_5folds": round(nf * inf_s / 3600, 2)}


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--archs", default=None, help="default: all of cfg stage3.archs")
    ap.add_argument("--force", action="store_true", help="retrain even if best.pt + DONE.json exist")
    ap.add_argument("--no-cand", action="store_true", help="train without Stage-2 candidate crops (GT only)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lock", default=None, help="flock path acquired per model (e.g. /tmp/aicup_gpu.lock)")
    ap.add_argument("--probe", type=int, default=0, help="speed/VRAM probe with N iterations (no checkpoints)")
    ap.add_argument("--batch", type=int, default=None, help="override cfg batch of the selected archs")
    ap.add_argument("--grad-ckpt", default=None, choices=["auto", "true", "false"],
                    help="override cfg grad_ckpt of the selected archs")
    args = ap.parse_args()
    args.mods = [m.strip().upper() for m in args.mods.split(",") if m.strip()]
    args.archs = [a.strip() for a in (args.archs or ",".join(S.s3()["archs"])).split(",") if a.strip()]
    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    for a in args.archs:                       # CLI overrides (mutate the cached effective config)
        if args.batch:
            S.s3()["archs"][a]["batch"] = int(args.batch)
            S.s3()["archs"][a].pop("infer_batch", None)
        if args.grad_ckpt:
            S.s3()["archs"][a]["grad_ckpt"] = args.grad_ckpt
    if args.probe:
        probe(args)
        return
    summary = {}
    for fold in folds:
        for mod in args.mods:
            for arch in args.archs:
                tag = f"{mod}/{arch}/fold{fold}"
                if S.model_done(mod, arch, fold) and not args.force:
                    print(f"[{tag}] done -> skip")
                    summary[tag] = "skip"
                    continue
                with gpu_lock(args.lock):
                    with C.timed(f"stage3/train/{tag}"):
                        d = train_one(mod, arch, fold, args)
                summary[tag] = {"best_epoch": d["best_epoch"], "auprc": d["best_score"],
                                "selected_epoch": d.get("selected_epoch"), "selected_auprc": d.get("selected_score"),
                                "sec": d["total_sec"]}
    all_done = all(S.model_done(m, a, f) for m in C.MODS for a in S.s3()["archs"] for f in range(C.N_FOLDS))
    if all_done and not C.SMOKE:
        C.mark_done("STAGE_3_TRAIN", {"models": len(S.s3()["archs"]) * 2 * C.N_FOLDS})
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
