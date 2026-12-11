# -*- coding: utf-8 -*-
"""Stage 3 torch components: crop classifier, losses, dataset / sampler with geometric + photometric augmentation.

CropClassifier = Tabular-Visual Late Fusion (PLAN.md 策略 3):
    f = timm backbone(crop) (pooled visual features)
    c = MLP(tab)  over tab = S.TAB_COLS[mod] = ctx_* context features + thermal_v2 FEATURE_COLS_{IR|EO}
        (per-column transform S.TAB_TF: identity | log | signed log1p, then robust train-fold standardisation
        (median, IQR/1.349 with std / 1.0 fallbacks) and a monotone soft clip c*tanh(z/c); all of it lives in model
        buffers, so a checkpoint is self-contained)
    h = fuse([f, c]) -> anomaly logit + cause logits over reasonbank.clusters_for(ANOM[mod]) (both heads see the
        tabular evidence, e.g. the IR hot-region geometry for bypass-diode vs cell-crack causes); h = penultimate.
Tab dropout: during training a sample's c is replaced by a learned null embedding with prob. stage3.tab_drop, so
the network cannot lean on the tabular branch alone (pseudo-colour test IR shift the v2 levels) and
head(f, null) is a meaningful *visual-only* prediction (reported as p_vis next to the fused p_anom).
Deep supervision: an auxiliary logit tab_head(c) on the (un-dropped) tabular embedding is trained with the same
binary loss (weight stage3.tab_aux_weight), so the small MLP becomes discriminative within the few epochs instead of
waiting for gradients through the fused layer (it is also reported as the tabular-NN ablation p_tabnn).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
import stage3_common as S

# DataLoader workers are forked from the training process: keep OpenCV single-threaded there so no thread pool
# is ever created in the parent (a forked live pool deadlocks) and workers do not oversubscribe the CPU.
cv2.setNumThreads(1)


# ============================================================================ model
class CropClassifier(nn.Module):
    def __init__(self, timm_name: str, input_size: int, tab_cols: list, tab_tf: list, n_cause: int,
                 hidden: int = 512, tab_hidden: int = 64, dropout: float = 0.2, drop_path: float = 0.2,
                 soft_clip: float = 5.0, pretrained: bool = True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0,
                                          drop_path_rate=drop_path)
        cfgp = self.backbone.pretrained_cfg
        self.input_size = int(input_size)
        self.register_buffer("img_mean", torch.tensor(cfgp.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255)
        self.register_buffer("img_std", torch.tensor(cfgp.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255)
        n_tab = len(tab_cols)
        if len(tab_tf) != n_tab:
            raise ValueError("tab_tf / tab_cols length mismatch")
        self.tab_cols = list(tab_cols)
        self.soft_clip = float(soft_clip)
        self.register_buffer("tab_tf", torch.tensor(tab_tf, dtype=torch.long))      # 0 id, 1 log, 2 signed log1p
        self.register_buffer("tab_med", torch.zeros(n_tab))
        self.register_buffer("tab_scale", torch.ones(n_tab))
        nf = self.backbone.num_features
        self.tab_mlp = nn.Sequential(nn.Linear(n_tab, tab_hidden), nn.GELU(), nn.Linear(tab_hidden, tab_hidden),
                                     nn.GELU())
        self.tab_null = nn.Parameter(torch.zeros(tab_hidden))   # learned "no tabular evidence" embedding
        self.fuse = nn.Sequential(nn.Dropout(dropout), nn.Linear(nf + tab_hidden, hidden), nn.GELU())
        self.drop = nn.Dropout(dropout)
        self.anom_head = nn.Linear(hidden, 1)
        self.cause_head = nn.Linear(hidden, max(1, n_cause))
        self.tab_head = nn.Linear(tab_hidden, 1)                # deep supervision of the tabular branch

    # ---- tabular normalisation (robust statistics of the training rows of the fold)
    def _tf(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        tf = self.tab_tf.to(x.device)
        lg = torch.log(x.clamp_min(1e-4))
        sl = torch.sign(x) * torch.log1p(x.abs())
        return torch.where(tf == 1, lg, torch.where(tf == 2, sl, x))

    def tab_transform(self, tab: torch.Tensor) -> torch.Tensor:
        z = (self._tf(tab) - self.tab_med) / self.tab_scale
        return self.soft_clip * torch.tanh(z / self.soft_clip)

    @torch.no_grad()
    def fit_tab(self, tab: np.ndarray):
        """Robust standardisation: median and IQR/1.349 (-> std -> 1.0 when degenerate) after the transform."""
        x = self._tf(torch.as_tensor(np.asarray(tab, np.float32))).cpu().numpy().astype(np.float64)
        med = np.median(x, axis=0)
        q25, q75 = np.quantile(x, [0.25, 0.75], axis=0)
        sc = (q75 - q25) / 1.349
        sd = x.std(axis=0)
        sc = np.where(sc > 1e-6, sc, np.where(sd > 1e-6, sd, 1.0))
        self.tab_med.copy_(torch.as_tensor(med, dtype=torch.float32))
        self.tab_scale.copy_(torch.as_tensor(sc, dtype=torch.float32))

    def prep(self, img_u8: torch.Tensor) -> torch.Tensor:
        """uint8 NHWC on device -> normalised float NCHW (channels_last) at the backbone input size."""
        x = img_u8.permute(0, 3, 1, 2).float()
        x = (x - self.img_mean) / self.img_std
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return x.contiguous(memory_format=torch.channels_last)

    def encode(self, img_u8: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.prep(img_u8))

    def tab_embed(self, tab: torch.Tensor, dtype) -> torch.Tensor:
        return self.tab_mlp(self.tab_transform(tab).to(dtype))

    def null_embed(self, n: int, dtype) -> torch.Tensor:
        return self.tab_null.to(dtype).unsqueeze(0).expand(n, -1)

    def head(self, f: torch.Tensor, c: torch.Tensor):
        h = self.fuse(torch.cat([f, c.to(f.dtype)], dim=1))
        hd = self.drop(h)
        return self.anom_head(hd).squeeze(1), self.cause_head(hd), h

    def forward(self, img_u8: torch.Tensor, tab: torch.Tensor, tab_drop: float = 0.0, return_tab: bool = False):
        """-> (anomaly logit, cause logits, penultimate h) [+ auxiliary tab-only logit if return_tab]."""
        f = self.encode(img_u8)
        c = self.tab_embed(tab, f.dtype)
        tl = self.tab_head(c).squeeze(1) if return_tab else None
        if self.training and tab_drop > 0:
            m = torch.rand(c.shape[0], 1, device=c.device) < tab_drop
            c = torch.where(m, self.null_embed(c.shape[0], c.dtype), c)
        out = self.head(f, c)
        return (*out, tl) if return_tab else out


def build_model(meta: dict, pretrained: bool) -> CropClassifier:
    return CropClassifier(meta["timm"], meta["input_size"], meta["tab_cols"], meta["tab_tf"], len(meta["cause_ids"]),
                          hidden=meta["hidden"], tab_hidden=meta["tab_hidden"], dropout=meta["dropout"],
                          drop_path=meta["drop_path"], soft_clip=meta.get("tab_soft_clip", 5.0),
                          pretrained=pretrained)


def load_checkpoint(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["meta"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).to(memory_format=torch.channels_last).eval()
    return model, ck["meta"]


# ============================================================================ losses
def focal_loss(logit, y, gamma: float = 2.0, alpha: float = -1.0):
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p = torch.sigmoid(logit)
    pt = p * y + (1 - p) * (1 - y)
    loss = ce * (1 - pt).pow(gamma)
    if alpha >= 0:
        loss = loss * (alpha * y + (1 - alpha) * (1 - y))
    return loss.mean()


def asl_loss(logit, y, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05):
    """Asymmetric loss (Ridnik et al. 2021), binary form with probability shifting for negatives."""
    p = torch.sigmoid(logit)
    pn = (p - clip).clamp(min=0) if clip > 0 else p
    lp = y * (1 - p).pow(gamma_pos) * torch.log(p.clamp(min=1e-8))
    ln = (1 - y) * pn.pow(gamma_neg) * torch.log((1 - pn).clamp(min=1e-8))
    return -(lp + ln).mean()


def binary_loss_fn(c: dict):
    if c["loss"] == "asl":
        a = c["asl"]
        return lambda lg, y: asl_loss(lg, y, float(a["gamma_neg"]), float(a["gamma_pos"]), float(a["clip"]))
    return lambda lg, y: focal_loss(lg, y, float(c["focal_gamma"]), float(c["focal_alpha"]))


def class_balanced_weights(counts: np.ndarray, beta: float) -> np.ndarray:
    """Effective-number weights (Cui et al. 2019), normalised to mean 1 over the training samples."""
    counts = np.asarray(counts, np.float64)
    w = np.where(counts > 0, (1 - beta) / (1 - np.power(beta, np.maximum(counts, 1))), 0.0)
    tot = (w * counts).sum()
    return (w * counts.sum() / tot) if tot > 0 else np.ones_like(w)


# ============================================================================ data
class CropDataset(torch.utils.data.Dataset):
    """Items are (table_index, aug_seed); aug_seed < 0 = deterministic core crop (validation / inference).

    arrays (all length n, aligned with the crop table):
      set_id, row, target, cause, is_gt, is_cand, aug_code (0 none, 1 rt, 2 glare), rt_alt (row of the
      colormap-round-tripped twin in the table or -1), ctx (n x len(CTX_COLS)), v2 (n x len(FEAT_COLS): thermal_v2
      features of the row, computed on the row's own image / module set by stage3_crops 'v2'), eo_den (EO: robust-z
      denominator of eo_rel_L_z), st (n x len(STAT_KEYS)), med (n x len(MED_KEYS))
    Item 'tab' = [ctx (recomputed after jitter / glare), v2] in S.TAB_COLS[mod] order.  The thermal_v2 part is an
    image-level measurement (k-NN / global z's need the other modules) and is not recomputed under the small
    crop jitter; under on-the-fly EO glare its brightness / highlight terms are shifted by the change the painted
    glare causes in the crop (see _eo_glare_shift); round-tripped IR twins carry their own (round-trip) features.
    """

    def __init__(self, mod: str, store: S.CropStore, arrays: dict, train: bool):
        self.mod = mod
        self.store = store
        self.a = arrays
        self.train = train
        self.S, self.pad, self.P = S.crop_geom(mod)
        c = S.s3()
        self.jit = c["jitter"]
        self.aug = c["aug"]
        self.stat_keys = S.STAT_KEYS[mod]
        self.med_keys = S.MED_KEYS[mod]
        fc = S.FEAT_COLS[mod]
        self.v2i = {k: fc.index(k) for k in ("eo_rel_L", "eo_rel_L_z", "eo_rel_contrast", "eo_highlight_frac")
                    if k in fc}

    def __len__(self):
        return len(self.a["row"])

    def _recompute_ctx(self, i: int, core: np.ndarray, extra_glare: float = 0.0) -> np.ndarray:
        st = S.module_stats(core, self.mod)
        old = dict(zip(self.stat_keys, self.a["st"][i]))
        for k in ("area", "aspect", "glare_raw"):
            if k in old:
                st[k] = old[k]
        if "glare_raw" in st:
            st["glare_raw"] = min(1.0, st["glare_raw"] + extra_glare)
        med = dict(zip(self.med_keys, self.a["med"][i]))
        return S.ctx_vector(self.mod, st, med)

    def __getitem__(self, item):
        i, sd = (item if isinstance(item, (tuple, list)) else (item, -1))
        i = int(i)
        a = self.a
        if sd < 0 or not self.train:
            core = S.core_of(self.store.get(int(a["set_id"][i]), int(a["row"][i])), self.S, self.pad)
            return self._pack(core, a["ctx"][i], a["v2"][i], i)
        rng = np.random.default_rng(int(sd))
        j = i
        if self.mod == "IR" and a["rt_alt"][i] >= 0 and rng.random() < float(self.aug["p_rt"]):
            j = int(a["rt_alt"][i])                       # colormap round-tripped twin of this GT object
        padded = self.store.get(int(a["set_id"][j]), int(a["row"][j]))
        p_j = float(self.jit["p_gt"] if a["is_gt"][j] else self.jit["p_cand"])
        changed = False
        if rng.random() < p_j:
            mult = 1.0 if a["is_gt"][j] else 0.5
            core = S.jitter_warp(padded, self.S, self.pad, rng, float(self.jit["frac"]) * mult,
                                 float(self.jit["scale"]) * mult)
            changed = True
        else:
            core = S.core_of(padded, self.S, self.pad)
        extra = 0.0
        v2 = a["v2"][j]
        if self.mod == "EO" and a["target"][j] == 0 and rng.random() < float(self.aug["p_glare"]):
            import preproc as P
            fg = core.max(axis=2) > C.BLACK_THR
            if fg.sum() > 50:
                before = core
                core, al = P.synth_glare(core, fg, rng, return_alpha=True)
                extra = float((al[fg] > 0.5).mean())
                v2 = self._eo_glare_shift(v2, before, core, fg, extra, float(a["eo_den"][j]))
                changed = True
        ctx = self._recompute_ctx(j, core, extra) if changed else a["ctx"][j]
        if self.mod == "EO" and float(self.aug["color"]) > 0:
            core = self._color(core, rng, float(self.aug["color"]))
        if rng.random() < float(self.aug["p_flip"]):
            core = core[:, ::-1]
        if rng.random() < float(self.aug["p_flip"]):
            core = core[::-1]
        if rng.random() < float(self.aug["p_rot90"]):
            core = np.rot90(core, k=int(rng.integers(1, 4)))
        return self._pack(np.ascontiguousarray(core), ctx, v2, j)

    def _eo_glare_shift(self, v2: np.ndarray, before: np.ndarray, after: np.ndarray, fg: np.ndarray, extra: float,
                        den: float) -> np.ndarray:
        """thermal_v2 EO terms after painting glare on one module: its mean / std L move by the change measured on
        the crop (L 0..100, foreground), the image medians stay (one module of many), the highlight fraction gains
        the painted near-white area (alpha > 0.5, as for ctx glare_raw)."""
        v = np.array(v2, np.float32, copy=True)
        L0 = cv2.cvtColor(before, cv2.COLOR_RGB2LAB)[..., 0][fg].astype(np.float32) * (100.0 / 255.0)
        L1 = cv2.cvtColor(after, cv2.COLOR_RGB2LAB)[..., 0][fg].astype(np.float32) * (100.0 / 255.0)
        dm, ds = float(L1.mean() - L0.mean()), float(L1.std() - L0.std())
        k = self.v2i
        v[k["eo_rel_L"]] += dm
        v[k["eo_rel_L_z"]] += dm / max(den, 1e-6)
        v[k["eo_rel_contrast"]] += ds
        v[k["eo_highlight_frac"]] = min(1.0, v[k["eo_highlight_frac"]] + extra)
        return v

    @staticmethod
    def _color(core: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
        """Small brightness / contrast / saturation jitter on the foreground only (background stays 0)."""
        fg = core.max(axis=2) > C.BLACK_THR
        if not fg.any():
            return core
        x = core.astype(np.float32)
        b, k, sat = rng.uniform(1 - s, 1 + s, 3)
        gray = x.mean(axis=2, keepdims=True)
        x = gray + (x - gray) * sat
        m = float(x[fg].mean())
        x = (m + (x - m) * k) * b
        x = np.clip(np.rint(x), C.BLACK_THR + 1, 255)
        out = np.zeros_like(core)
        out[fg] = x[fg].astype(np.uint8)
        return out

    def _pack(self, core, ctx, v2, i):
        a = self.a
        tab = np.concatenate([np.asarray(ctx, np.float32), np.asarray(v2, np.float32)])
        return {"img": core, "tab": tab, "y": np.float32(max(int(a["target"][i]), 0)),
                "cause": np.int64(a["cause"][i]), "idx": np.int64(i)}


def collate(batch):
    return {"img": torch.from_numpy(np.stack([b["img"] for b in batch])),
            "tab": torch.from_numpy(np.stack([b["tab"] for b in batch])),
            "y": torch.from_numpy(np.array([b["y"] for b in batch], np.float32)),
            "cause": torch.from_numpy(np.array([b["cause"] for b in batch], np.int64)),
            "idx": torch.from_numpy(np.array([b["idx"] for b in batch], np.int64))}


class PlanSampler(torch.utils.data.Sampler):
    """Yields the (index, seed) plan of the current epoch (set via set_plan; lives in the main process)."""

    def __init__(self):
        self.items = []

    def set_plan(self, items):
        self.items = list(items)

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)


def make_loader(ds, sampler, batch: int, workers: int, train: bool):
    return torch.utils.data.DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=workers,
                                       collate_fn=collate, pin_memory=True, drop_last=train,
                                       persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)


def table_arrays(df, mod: str, cause_ids: list) -> dict:
    """Numpy arrays consumed by CropDataset from a crop table (load_crop_table output)."""
    ci = {c: k for k, c in enumerate(cause_ids)}
    n = len(df)
    rt_alt = np.full(n, -1, np.int64)
    if mod == "IR" and (df["aug"] == "colormap_rt").any():
        rt = df[df["aug"] == "colormap_rt"]
        m = {(k, g): i for i, k, g in zip(rt.index, rt["key"], rt["gt_idx"])}
        base = (df["aug"] == "none") & (df["source"] == "gt")
        for i, k, g in zip(df.index[base], df["key"][base], df["gt_idx"][base]):
            rt_alt[i] = m.get((k, g), -1)
    aug_code = df["aug"].map({"none": 0, "colormap_rt": 1, "glare": 2}).fillna(0).astype(np.int64).to_numpy()
    v2 = df[S.FEAT_COLS[mod]].to_numpy(np.float32)
    if not np.isfinite(v2).all():
        raise ValueError(f"{mod}: non-finite thermal_v2 features in {int((~np.isfinite(v2)).any(axis=1).sum())} rows")
    eo_den = (df["tv_eo_den"].to_numpy(np.float32) if "tv_eo_den" in df.columns
              else np.ones(n, np.float32))
    return {"set_id": df["set_id"].to_numpy(np.int64), "row": df["row"].to_numpy(np.int64),
            "target": df["target"].to_numpy(np.int64),
            "cause": np.array([ci.get(c, -1) if isinstance(c, str) else -1 for c in df["cause"]], np.int64),
            "is_gt": (df["source"] == "gt").to_numpy(), "is_cand": (df["source"] == "cand").to_numpy(),
            "aug_code": aug_code, "rt_alt": rt_alt,
            "ctx": df[S.CTX_COLS[mod]].to_numpy(np.float32), "v2": v2, "eo_den": eo_den,
            "st": df[[f"st_{k}" for k in S.STAT_KEYS[mod]]].to_numpy(np.float32),
            "med": df[[f"med_{k}" for k in S.MED_KEYS[mod]]].to_numpy(np.float32)}


def cosine_lambda(total: int, warmup: int, floor: float):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        t = (step - warmup) / max(1, total - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


def param_groups(model: CropClassifier, lr: float, wd: float, head_mult: float):
    """AdamW groups: backbone / head x decay / no-decay (norms, biases, 1-d params)."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = not n.startswith("backbone.")
        nd = p.ndim <= 1 or n.endswith(".bias") or "norm" in n.lower() or "relative_position" in n
        k = (head, nd)
        groups.setdefault(k, []).append(p)
    out = []
    for (head, nd), ps in groups.items():
        out.append({"params": ps, "lr": lr * (head_mult if head else 1.0), "weight_decay": 0.0 if nd else wd})
    return out


@torch.no_grad()
def predict(model, loader, tta=("none",), want_feats: bool = True, device="cuda"):
    """-> dict(idx, p (TTA-mean sigmoid), p_views (n x V), cause (TTA-mean softmax), feat (TTA-mean penultimate),
    p_vis / cause_vis = the same backbone features through the head with the learned null tabular embedding
    (visual-only ablation; one backbone pass serves both), p_tabnn = auxiliary tab-only logit (view independent)."""
    model.eval()
    idx, ps, pv, cs, fs, pvis, cvis, ptab = [], [], [], [], [], [], [], []
    for b in loader:
        x = b["img"].to(device, non_blocking=True)
        tab = b["tab"].to(device, non_blocking=True)
        views_p, views_c, views_f, views_pv, views_cv = [], [], [], [], []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ptab.append(torch.sigmoid(model.tab_head(model.tab_embed(tab, torch.bfloat16)).float()).squeeze(1)
                        .cpu().numpy())
        for t in tta:
            xv = x if t == "none" else (torch.flip(x, dims=[2]) if t == "hflip" else torch.flip(x, dims=[1]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = model.encode(xv)
                lg, cl, h = model.head(f, model.tab_embed(tab, f.dtype))
                lgv, clv, _ = model.head(f, model.null_embed(f.shape[0], f.dtype))
            views_p.append(torch.sigmoid(lg.float()))
            views_c.append(torch.softmax(cl.float(), dim=1))
            views_pv.append(torch.sigmoid(lgv.float()))
            views_cv.append(torch.softmax(clv.float(), dim=1))
            if want_feats:
                views_f.append(h.float())
        P = torch.stack(views_p, 1)
        idx.append(b["idx"].numpy())
        pv.append(P.cpu().numpy())
        ps.append(P.mean(1).cpu().numpy())
        cs.append(torch.stack(views_c, 0).mean(0).cpu().numpy())
        pvis.append(torch.stack(views_pv, 1).mean(1).cpu().numpy())
        cvis.append(torch.stack(views_cv, 0).mean(0).cpu().numpy())
        if want_feats:
            fs.append(torch.stack(views_f, 0).mean(0).cpu().numpy().astype(np.float16))
    cat = (lambda L, d: np.concatenate(L) if L else np.zeros((0,) + d, np.float32))
    K = model.cause_head.out_features
    return {"idx": cat(idx, ()), "p": cat(ps, ()), "p_views": cat(pv, (len(tta),)), "cause": cat(cs, (K,)),
            "p_vis": cat(pvis, ()), "cause_vis": cat(cvis, (K,)), "p_tabnn": cat(ptab, ()),
            "feat": cat(fs, (model.anom_head.in_features,)) if want_feats else None}
