# -*- coding: utf-8 -*-
"""CNR model (colour-native white-point ranker): timm backbone on the 3-channel module crop [idx, w, w - median + 128]
plus an optional small tabular branch on the module's domain percentiles (pct(peak), pct(wpeak), pct(wpeak_k)) with
modality dropout, late fusion, one logit (hotspot). Used by s6cnr_train.py (GPU) and the CPU unit tests.

Tabular input = [2 * pct - 1 (3 values) masked by the presence flag, presence flag]; nulled (visual-only ablation,
modality dropout) = all zeros. features() runs the backbone once; head() can then be evaluated with and without the
tabular input (inference computes both from the same backbone pass).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNR(nn.Module):
    def __init__(self, timm_name: str, pretrained: bool, n_tab: int = 3, tab_hidden: int = 32, dropout: float = 0.2,
                 drop_path: float = 0.1, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        import timm
        self.backbone = timm.create_model(timm_name, pretrained=bool(pretrained), num_classes=0,
                                          drop_path_rate=float(drop_path))
        nf = int(self.backbone.num_features)
        self.n_tab = int(n_tab)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.tab = (nn.Sequential(nn.Linear(self.n_tab + 1, tab_hidden), nn.GELU(), nn.Linear(tab_hidden, tab_hidden),
                                  nn.GELU()) if self.n_tab > 0 else None)
        self.drop = nn.Dropout(float(dropout))
        self.fc = nn.Linear(nf + (tab_hidden if self.n_tab > 0 else 0), 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) uint8 or float in 0..255 -> pooled backbone features (B, nf)."""
        x = ((x.float() - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        return self.backbone(x)

    def head(self, f: torch.Tensor, tab: torch.Tensor | None = None, present: torch.Tensor | None = None):
        """Logit (B,). tab (B, n_tab) in [0, 1]; present (B,) 1 = use tab, 0 = nulled; tab None = nulled."""
        f = f.float()
        if self.tab is not None:
            b = f.shape[0]
            if tab is None:
                tab = f.new_zeros(b, self.n_tab)
                present = f.new_zeros(b)
            elif present is None:
                present = f.new_ones(b)
            p = present.float().view(-1, 1)
            t = torch.cat([(tab.float() * 2.0 - 1.0) * p, p], dim=1)
            f = torch.cat([f, self.tab(t).float()], dim=1)
        return self.fc(self.drop(f)).squeeze(1)

    def forward(self, x, tab=None, present=None):
        return self.head(self.features(x), tab, present)


def build_model(cc: dict, pretrained: bool | None = None, timm_name: str | None = None) -> CNR:
    m, t = cc["model"], cc["tab"]
    return CNR(timm_name or m["timm"], m["pretrained"] if pretrained is None else pretrained,
               n_tab=3 if t.get("enabled", True) else 0, tab_hidden=int(t["hidden"]), dropout=float(m["dropout"]),
               drop_path=float(m["drop_path"]), mean=tuple(m["norm_mean"]), std=tuple(m["norm_std"]))


def param_groups(model: CNR, lr: float, wd: float, head_mult: float) -> list:
    """Backbone at lr, tabular branch + classifier at lr * head_mult; no weight decay on biases / norm weights."""
    groups = {(h, d): [] for h in (False, True) for d in (False, True)}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = not n.startswith("backbone.")
        decay = p.ndim > 1
        groups[(head, decay)].append(p)
    out = []
    for (head, decay), ps in groups.items():
        if ps:
            out.append({"params": ps, "lr": lr * (head_mult if head else 1.0), "weight_decay": wd if decay else 0.0})
    return out


def cosine_lambda(total: int, warm: int, min_frac: float):
    total, warm = max(1, int(total)), max(0, int(warm))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return f


def apply_flips(x: torch.Tensor, fh: torch.Tensor, fv: torch.Tensor) -> torch.Tensor:
    """Per-sample horizontal (W) / vertical (H) flips of (B, C, H, W)."""
    x = x.clone()
    if bool(fh.any()):
        x[fh] = x[fh].flip(-1)
    if bool(fv.any()):
        x[fv] = x[fv].flip(-2)
    return x


VIEWS = {"none": (False, False), "h": (True, False), "v": (False, True), "hv": (True, True)}


def view(x: torch.Tensor, name: str) -> torch.Tensor:
    h, v = VIEWS[name]
    if h:
        x = x.flip(-1)
    if v:
        x = x.flip(-2)
    return x


def bce(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logit.float(), y.float())
