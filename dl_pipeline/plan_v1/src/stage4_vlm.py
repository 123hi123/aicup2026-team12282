# -*- coding: utf-8 -*-
"""Stage 4 / step 3 (PLAN.md strategy 5.2): Qwen2.5-VL-7B-Instruct + LoRA multimodal cause reasoner, 5 folds.

    flock /tmp/aicup_gpu.lock python src/stage4_vlm.py --folds 0,1,2,3,4            # train+infer every fold, merge
    flock /tmp/aicup_gpu.lock python src/stage4_vlm.py --folds 2 --steps train,infer # one fold (resumable)
    python src/stage4_vlm.py --steps merge                                           # CPU: fold files -> tables
    python src/stage4_vlm.py --steps examples --n-examples 6                         # CPU: dump inputs to inspect

Input per instance (one chat turn, three images + structured zh-TW text):
  image 1  the anomaly module rectified from the RAW frame (EO: RGB jpg, IR: inverted gray cache/ir_gray as 3ch),
           quad scaled by (1 + crop_margin), long side horizontal, <= crop_px (multiples of 28)
  image 2  the full frame downscaled to <= full_px with the target quad drawn in red
  image 3  the paired-modality frame (same stem) downscaled to <= paired_px with its anomaly candidates
           (stage-3 p_anom > features.anom_thr) drawn in yellow
  text     modality, #modules, aspect, relative size, position; IR: 末端亮點 v2 (Δ_self, z_kNN, global z,
           saturation ratio, relative rise) + scale-free hot geometry (hot area, 熱斑條狀延伸度 = through-ratio along
           the long side, short-side through-ratio, axis ratio, #blobs) or, when low_res_flag=1 (short side < 40 px),
           an explicit "shape unreliable" statement instead of the shape terms; EO: crack texture + relative
           brightness / highlight ratio; whether the stem's IR is pseudo-colour (inverted); paired-modality status
           (#de-duplicated anomaly candidates, max p_anom, #modules, paired v2 maxima: IR z_kNN / global z /
           saturation for EO targets, EO |z| / highlight for IR targets); the label's cause codes (A, B, ...) with
           their medoid sentences.
Target (training) = "<code>：<GT reason><|im_end|>", code = single-token letter of the GT cause in
reasonbank.clusters_for(label) order. Loss = code_loss_w * CE(code token) + sent_loss_w * mean CE(reason tokens).
Train rows = fold-train GT anomalies, rare causes repeated ((n_max/n_c)^rare_power, <= rare_cap), with noise that
mimics inference inputs: quad corner jitter / scale / shift (descriptors, geometry and the thermal_v2 features
recomputed on the jittered quad with the stage-3 module-set rule: the image's candidate set B with the jittered quad
swapped in), module count +-, paired anomaly status flipped with
probability flip_paired, paired v2 maxima x lognormal(pair_v2_noise), and with probability rt_prob an IR frame
(target or paired) is replaced by its test-like ironbow colormap round trip (preproc.colormap_roundtrip) - shown
image, t_* descriptor and v2 numbers all come from the round-tripped gray (200/696 test IR are pseudo-colour).
Inference = one forward pass, cause distribution = softmax over the label's code-token logits at the answer
position (optionally the top-2 codes are re-scored with their medoid sentences when p1 - p2 < tiebreak_margin).
OOF rows = fold-val GT anomalies + fold-val candidates with p_anom >= vlm.infer_min_p (default min_p_anom);
test = every fold adapter over the test candidates, averaged in the merge step.
Outputs
  checkpoints/vlm_reason/fold{k}/adapter/        LoRA adapter (+ meta.json, train_log.jsonl)
  cache/scratch/stage4/vlm_fold{k}_{oof,test}.parquet   per-fold predictions (resumable)
  oof/stage4_vlm_probs.parquet, test_preds/stage4_vlm_probs.parquet  (merge)
  diagnostics/stage4_report.json['vlm']  (timings, s/step, peak VRAM, full-run extrapolation, OOF metrics)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")              # model is in the local HF cache
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import preproc as P  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage4_common as S  # noqa: E402
import stage4_features as SF  # noqa: E402
import thermal_v2 as TV  # noqa: E402
from stage1_folds_preproc import ir_gray_path  # noqa: E402

SEP = "："
CODES = "ABCDEFGH"
SYSTEM = ("你是太陽能電站無人機巡檢的瑕疵成因分析專家。請綜合目標模組放大圖、全圖位置、同編號另一模態的配對影像"
          "與結構化統計，判斷異常模組最可能的成因。")
MOD_NAME = {"EO": "可見光影像（EO）", "IR": "紅外線熱影像（IR）"}
LABEL_NAME = {"crack": "裂痕", "hotspot": "熱斑"}
LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
RED, YELLOW = (255, 40, 40), (255, 230, 0)
_OVR: dict = {}            # CLI overrides of stage4.vlm keys (--set k=v), applied by vcfg()


def vcfg(full: bool = False) -> dict:
    """Effective stage4.vlm config; full=True ignores the smoke overrides (used for full-run extrapolation)."""
    if full:
        import yaml
        raw = yaml.safe_load((C.PLAN_MAIN / "configs" / "v1.yaml").read_text(encoding="utf-8")) or {}
        v = S._merge(S.DEFAULTS["vlm"], (raw.get("stage4") or {}).get("vlm") or {})
    else:
        v = dict(S.s4()["vlm"])
        v.update(_OVR)
    v["paired_px"] = v.get("paired_px") or v["full_px"]
    v["infer_min_p"] = float(v.get("infer_min_p") or v["min_p_anom"])
    return v


def codes_for(label: str) -> list:
    return list(zip(rb.clusters_for(label), CODES))


def out_path(fold: int, split: str) -> Path:
    return S.S4_SCRATCH / f"vlm_fold{fold}_{split}.parquet"


# ============================================================================= images
def frame_rgb(split: str, mod: str, stem: str) -> np.ndarray:
    """RAW frame as RGB uint8; IR uses the palette-inverted gray of stage 1 (train gray == raw luma)."""
    if mod == "IR":
        g = cv2.imread(str(ir_gray_path(split, stem)), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            return np.repeat(g[..., None], 3, axis=2)
    return C.read_rgb(C.raw_path(split, mod, stem))


def _r28(x: float, lo: int = 56) -> int:
    return max(lo, int(round(x / 28.0)) * 28)


def crop_image(frame: np.ndarray, quad, crop_px: int, margin: float) -> np.ndarray:
    q = C.scale_poly(C.order_quad(quad), 1.0 + margin)
    g = SF.quad_geom(q, (frame.shape[1], frame.shape[0]))
    aspect = float(np.clip(g["g_aspect"], 1.0, 4.0))
    W = max(56, int(crop_px) // 28 * 28)                 # long side, multiple of the 28-px merged patch
    H = min(W, _r28(W / aspect))
    return C.rectify(frame, q, (W, H))


def frame_image(frame: np.ndarray, quads_colors: list, max_px: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(1.0, max_px / float(max(w, h)))
    W, H = max(56, int(w * s) // 28 * 28), max(56, int(h * s) // 28 * 28)
    img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    sx, sy = W / w, H / h
    th = max(2, int(round(W / 320)))
    for quad, color in quads_colors:
        q = np.round(np.asarray(quad, dtype=np.float64) * [sx, sy]).astype(np.int32)
        cv2.polylines(img, [q], True, color, thickness=th, lineType=cv2.LINE_AA)
    return np.ascontiguousarray(img)


# ============================================================================= prompt
def _f(x, fmt: str, default: str = "未知") -> str:
    try:
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return default
        return format(x, fmt)
    except (TypeError, ValueError):
        return default


def _pos_word(cx, cy) -> str:
    if not (isinstance(cx, float) and math.isfinite(cx)):
        return "未知"
    h = "左側" if cx < 1 / 3 else ("右側" if cx > 2 / 3 else "中央")
    v = "上方" if cy < 1 / 3 else ("下方" if cy > 2 / 3 else "中間")
    return v + h


def _num(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x


def _n_blobs(r: dict) -> int:
    nb = _num(r.get("geo_n_blobs_norm"))
    return int(round(5 * nb)) if math.isfinite(nb) else 0


def _shape_word(r: dict) -> str:
    """Neutral verbal summary of the scale-free thermal_v2 hot geometry (large modules only)."""
    ha, tl, ts, ax = (_num(r.get(c)) for c in ("geo_hot_area_frac", "geo_through_long", "geo_through_short",
                                               "geo_axis_ratio"))
    if not math.isfinite(ha) or ha <= 0:
        return "無明顯集中熱區"
    if tl >= 0.8 and ax <= 0.45:
        return "沿長邊條狀貫穿"
    if ts >= 0.8 and tl < 0.6:
        return "沿短邊帶狀"
    if _n_blobs(r) >= 3:
        return "多團塊分散"
    if ha >= 0.5:
        return "大面積升溫"
    if ha < 0.05 and tl < 0.35:
        return "局部點狀"
    return "片狀/不規則"


def _is_low_res(r: dict) -> bool:
    v = _num(r.get("low_res_flag"))
    return bool(v >= 0.5) if math.isfinite(v) else False


def prompt_text(r: dict, codes: list) -> str:
    mod, label = r["mod"], r["label"]
    om = S.other(mod)
    ol = C.ANOM[om]
    L = [f"影像一：目標{LABEL_NAME[label]}模組的透視拉正放大圖（{'灰階熱影像，越亮越熱' if mod == 'IR' else '可見光原圖'}）。",
         f"影像二：整張{MOD_NAME[mod]}，紅框為目標模組。",
         f"影像三：同編號的{MOD_NAME[om]}，黃框為偵測到的疑似{LABEL_NAME[ol]}模組（沒有黃框代表未偵測到）。",
         "結構化資訊："]
    L.append(f"- 影像中偵測到約 {int(r.get('n_mod_text', 0))} 片太陽能模組")
    L.append(f"- 目標模組長寬比 {_f(r.get('g_aspect'), '.2f')}，面積為同圖模組中位數的 {_f(r.get('g_rel_area'), '.2f')} 倍，"
             f"位於畫面{_pos_word(r.get('g_cx'), r.get('g_cy'))}")
    pseudo = bool(_num(r.get("x_ir_pseudo")) >= 0.5)
    if mod == "IR":
        src = "（原始熱影像為偽彩色、已反演為灰階：高溫易飽和、溫升數值偏高）" if pseudo else ""
        L.append(f"- 末端亮點 v2{src}：模組自身溫升尖峰 Δ_self {_f(_num(r.get('v2_dself')), '.0f')} 灰階，"
                 f"與鄰近模組相比亮點 z_kNN {_f(_num(r.get('v2_zknn')), '+.1f')}，全圖亮點 z {_f(_num(r.get('v2_zglob')), '+.1f')}，"
                 f"高溫飽和像素比 {_f(_num(r.get('v2_sat_frac')), '.1%')}，模組相對全圖溫升 {_f(_num(r.get('t_base')), '+.2f')} 倍 IQR")
        if _is_low_res(r):
            L.append(f"- 熱區幾何：模組短邊不足 40 像素（低解析度，low_res_flag=1），熱區形狀不可靠、不予描述；"
                     f"熱區佔模組 {_f(_num(r.get('geo_hot_area_frac')), '.0%')}，請改依相對溫升與同編號可見光配對狀態判斷")
        else:
            nb = _n_blobs(r)
            L.append(f"- 熱區幾何（low_res_flag=0）：熱區佔模組 {_f(_num(r.get('geo_hot_area_frac')), '.0%')}，"
                     f"熱斑條狀延伸度（沿模組長邊貫穿比例）{_f(_num(r.get('geo_through_long')), '.0%')}、"
                     f"沿短邊 {_f(_num(r.get('geo_through_short')), '.0%')}，熱區主軸長寬比 "
                     f"{_f(_num(r.get('geo_axis_ratio')), '.2f')}（越小越細長），獨立熱團塊 "
                     f"{'5 塊以上' if nb >= 5 else f'{nb} 塊'}（{_shape_word(r)}），高溫電池片約 "
                     f"{_f(_num(r.get('t_hot_cells')), '.0f')} 格")
    else:
        L.append(f"- 裂痕紋理：暗紋像素 {_f(r.get('e_dark_frac'), '.1%')}，亮斑像素 {_f(r.get('e_bright_frac'), '.1%')}，"
                 f"邊緣密度 {_f(r.get('e_edge'), '.2f')}，最大暗紋沿長軸延伸 {_f(r.get('e_ext_long'), '.0%')}、沿短軸延伸 "
                 f"{_f(r.get('e_ext_short'), '.0%')}")
        L.append(f"- 相對亮度：模組平均亮度較同圖模組中位數 {_f(_num(r.get('eo_rel_L')), '+.1f')}"
                 f"（z {_f(_num(r.get('eo_rel_L_z')), '+.1f')}），亮度起伏差 {_f(_num(r.get('eo_rel_contrast')), '+.1f')}，"
                 f"高光反光像素 {_f(_num(r.get('eo_highlight_frac')), '.1%')}")
    k, pmax, pn = int(r.get("pair_n_anom_text", 0)), r.get("pair_max_p_text"), r.get("pair_n_mod")
    if mod == "EO":
        pv2 = (f"；紅外線最強末端亮點 z_kNN {_f(_num(r.get('pair_v2_zknn_max')), '+.1f')}、全圖 z "
               f"{_f(_num(r.get('pair_v2_zglob_max')), '+.1f')}、最高飽和像素比 {_f(_num(r.get('pair_v2_sat_max')), '.1%')}"
               + ("（偽彩色反演）" if pseudo else ""))
    else:
        pv2 = (f"；可見光最大相對亮度偏差 |z| {_f(_num(r.get('pair_eo_absz_max')), '.1f')}、最高高光像素比 "
               f"{_f(_num(r.get('pair_eo_highlight_max')), '.1%')}")
    if k > 0:
        L.append(f"- 同編號{MOD_NAME[om]}：偵測到 {k} 個疑似{LABEL_NAME[ol]}模組（最高異常機率 {_f(pmax, '.2f')}），"
                 f"共約 {_f(pn, '.0f')} 片模組{pv2}")
    else:
        L.append(f"- 同編號{MOD_NAME[om]}：未偵測到明顯{LABEL_NAME[ol]}（最高異常機率 {_f(pmax, '.2f')}），"
                 f"共約 {_f(pn, '.0f')} 片模組{pv2}")
    L.append("可選成因代號：")
    for cid, code in codes:
        L.append(f"{code}{SEP}{rb.medoid(cid)}")
    L.append(f"請先輸出最可能的成因代號（{'、'.join(c for _, c in codes)}），接著寫出成因說明。")
    return "\n".join(L)


def chat_text(proc, prompt: str) -> str:
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "image"},
                                         {"type": "text", "text": prompt}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ============================================================================= examples
class Builder:
    """Builds (images, prompt) for a record; train mode injects inference-like noise."""

    def __init__(self, ctx: dict, v: dict, fp: dict):
        self.ctx, self.v, self.fp = ctx, v, fp            # ctx: key -> {"anoms": [(quad,p)], "mods": [quad]}

    def noisy(self, r: dict, rng: np.random.Generator) -> dict:
        r = dict(r)
        q = C.poly_from_json(r["poly"])
        e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
        short = max(2.0, float(min((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)))
        j = float(self.v["jitter"])
        q = q + rng.normal(0, j * short, q.shape)
        q = C.scale_poly(q, rng.uniform(0.95, 1.05)) + rng.normal(0, 0.02 * short, 2)
        q = C.order_quad(q)
        W, H = C.IMG_WH[r["mod"]]
        q[:, 0] = np.clip(q[:, 0], 0, W - 1)
        q[:, 1] = np.clip(q[:, 1], 0, H - 1)
        old_area = math.exp(r["g_log_area"]) if r.get("g_log_area") is not None else C.poly_area(q)
        g = SF.quad_geom(q, (W, H))
        r.update({k: v for k, v in g.items() if not k.startswith("_")})
        if r.get("g_rel_area") is not None and math.isfinite(r["g_rel_area"]) and old_area > 0:
            r["g_rel_area"] = r["g_rel_area"] * g["_area"] / old_area
        split, mod, stem = r["split"], r["mod"], r["stem"]
        img, mask = TV.load_image(split, mod, stem)          # IR: inverted gray, EO: RAW rgb (= the shown frame)
        if mod == "IR" and rng.random() < float(self.v["rt_prob"]):
            img = P.colormap_roundtrip(img, mask, rng, palettes=("ironbow",), p_clip=1.0)
            r["x_ir_pseudo"] = 1.0
            chan, stats = P.ir_thermal3(img, mask)[..., 1], None
        else:
            chan, mask, stats = SF.load_desc_inputs(split, mod, stem)
        r.update(SF.descriptor(mod, chan, mask, stats, q, self.fp))
        key = C.key_of(split, mod, stem)                    # v2 of the jittered quad, stage-3 module-set rule
        arr = (self.ctx.get(key) or {}).get("arr")
        r.update(SF.v2_instance(mod, img, mask, arr, SF.gt_quads_of(key) if split == "train" else None, q))
        r["_frame"] = np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img
        sv = float(self.v["pair_v2_noise"])
        for c in SF.PAIR_V2[mod]:
            x = _num(r.get(c))
            if math.isfinite(x):
                x *= float(np.exp(rng.normal(0.0, sv)))
                r[c] = min(x, 1.0) if c.endswith(("_sat_max", "_highlight_max")) else x
        r["poly"] = C.poly_to_json(q)
        cn = float(self.v["count_noise"])
        r["n_mod_text"] = max(1, int(round(r["n_mod_text"] * rng.uniform(1 - cn, 1 + cn))) + int(rng.integers(-1, 2)))
        if rng.random() < float(self.v["flip_paired"]):
            r["_flip"] = True
        return r

    def build(self, r: dict, rng: np.random.Generator | None):
        r = dict(r)
        r.setdefault("n_mod_text", int(r.get("i_n_mod") or 0))
        if rng is not None:
            r = self.noisy(r, rng)
        pk = C.key_of(r["split"], S.other(r["mod"]), r["stem"])
        pc = self.ctx.get(pk, {"anoms": [], "mods": []})
        anoms = list(pc["anoms"])
        pmax = float(r.get("pair_max_p") or 0.0)
        if r.pop("_flip", False):
            if anoms:                                                  # simulate a paired-modality miss
                anoms, pmax = [], float(rng.uniform(0.05, 0.45))
            elif pc["mods"]:                                           # simulate a paired false positive
                q = pc["mods"][int(rng.integers(len(pc["mods"])))]
                pmax = float(rng.uniform(0.55, 0.9))
                anoms = [(q, pmax)]
        r["pair_n_anom_text"] = len(anoms)
        r["pair_max_p_text"] = pmax
        frame = r.pop("_frame", None)
        if frame is None:
            frame = frame_rgb(r["split"], r["mod"], r["stem"])
        q = C.poly_from_json(r["poly"])
        pframe = frame_rgb(r["split"], S.other(r["mod"]), r["stem"])
        if rng is not None and r["mod"] == "EO" and rng.random() < float(self.v["rt_prob"]):   # paired IR round trip
            pm = C.load_mask(r["split"], "IR", r["stem"])
            g = P.colormap_roundtrip(pframe[..., 0].copy(), pm, rng, palettes=("ironbow",), p_clip=1.0)
            pframe = np.repeat(g[..., None], 3, axis=2)
            r["x_ir_pseudo"] = 1.0
        imgs = [crop_image(frame, q, int(self.v["crop_px"]), float(self.v["crop_margin"])),
                frame_image(frame, [(q, RED)], int(self.v["full_px"])),
                frame_image(pframe, [(a, YELLOW) for a, _ in anoms], int(self.v["paired_px"]))]
        return imgs, prompt_text(r, codes_for(r["label"])), r


# ============================================================================= datasets (spawn-safe)
class _ProcMixin:
    _proc = None

    @property
    def proc(self):
        if self._proc is None:
            import torch
            from transformers import AutoProcessor
            torch.set_num_threads(1)
            cv2.setNumThreads(1)
            v = self.v
            mx = max(int(v["crop_px"]), int(v["full_px"]), int(v["paired_px"]))
            self._proc = AutoProcessor.from_pretrained(v["model"], min_pixels=56 * 56, max_pixels=mx * mx,
                                                       use_fast=True)
        return self._proc


class TrainData(_ProcMixin):
    """items = [(record index, draw id)]; each draw gets its own deterministic noise."""

    def __init__(self, recs, items, ctx, v, fp, seed):
        self.recs, self.items, self.v, self.seed = recs, items, v, seed
        self.builder = Builder(ctx, v, fp)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch
        ri, draw = self.items[i]
        r = self.recs[ri]
        rng = np.random.default_rng([self.seed, draw])
        imgs, prompt, rr = self.builder.build(r, rng)
        code = dict(codes_for(r["label"]))[r["cause"]]
        enc = self.proc(text=[chat_text(self.proc, prompt)], images=imgs, return_tensors="pt")
        tok = self.proc.tokenizer
        ans = tok(f"{code}{SEP}{r['reason']}<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        ids = torch.cat([enc["input_ids"][0], ans])
        return {"input_ids": ids[None], "attention_mask": torch.ones_like(ids)[None],
                "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"], "answer_ids": ans,
                "code_id": int(tok.convert_tokens_to_ids(code)), "n_vis": int(enc["image_grid_thw"].prod(1).sum() // 4)}


class InferData(_ProcMixin):
    def __init__(self, recs, ctx, v, fp):
        self.recs, self.v = recs, v
        self.builder = Builder(ctx, v, fp)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        imgs, prompt, _ = self.builder.build(self.recs[i], None)
        return {"i": i, "imgs": imgs, "text": chat_text(self.proc, prompt)}


def _collate_one(b):
    return b[0]


class InferCollate(_ProcMixin):
    def __init__(self, v):
        self.v = v

    def __call__(self, batch):
        proc = self.proc
        proc.tokenizer.padding_side = "left"
        enc = proc(text=[b["text"] for b in batch], images=[im for b in batch for im in b["imgs"]],
                   padding=True, return_tensors="pt")
        return {"idx": [b["i"] for b in batch], "enc": dict(enc), "raw": batch}


# ============================================================================= model
def load_base(v: dict):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        v["model"], dtype=torch.bfloat16, attn_implementation=v["attn"], device_map={"": 0})
    model.config.use_cache = False
    return model


def _to(enc: dict, dev):
    return {k: (t.to(dev) if hasattr(t, "to") else t) for k, t in enc.items()}


def code_ids(tok) -> dict:
    out = {}
    for lab in rb.ANOMALY_LABELS:
        ids = []
        for _, code in codes_for(lab):
            t = tok.encode(code, add_special_tokens=False)
            t2 = tok.encode(f"{code}{SEP}模組", add_special_tokens=False)
            assert len(t) == 1 and t2[0] == t[0], f"code {code!r} is not a stable single token: {t} / {t2}"
            ids.append(t[0])
        out[lab] = ids
    return out


def _loader(ds, bs, collate, workers, shuffle=False):
    import torch
    kw = dict(batch_size=bs, shuffle=shuffle, collate_fn=collate, num_workers=int(workers))
    if int(workers) > 0:     # spawn: forking after CUDA/OpenCV/arrow initialisation is unsafe
        kw.update(multiprocessing_context="spawn", prefetch_factor=4, persistent_workers=False)
    return torch.utils.data.DataLoader(ds, **kw)


def repeat_items(recs: list, epochs: int, v: dict, rng: np.random.Generator) -> list:
    """Shuffled [(rec idx, draw id)] for all epochs with rare-cause repeat factors (stochastic rounding)."""
    cnt: dict = {}
    for r in recs:
        cnt[r["cause"]] = cnt.get(r["cause"], 0) + 1
    nmax = {lab: max([n for c, n in cnt.items() if c in rb.clusters_for(lab)] or [1]) for lab in rb.ANOMALY_LABELS}
    rf = {c: min(float(v["rare_cap"]), (nmax[next(l for l in rb.ANOMALY_LABELS if c in rb.clusters_for(l))] / n)
                 ** float(v["rare_power"])) for c, n in cnt.items()}
    items, draw = [], 0
    for _ in range(int(epochs)):
        ep = []
        for i, r in enumerate(recs):
            f = rf[r["cause"]]
            n = int(f) + int(rng.random() < (f - int(f)))
            for _ in range(max(1, n)):
                ep.append((i, draw))
                draw += 1
        rng.shuffle(ep)
        items += ep
    return items, rf


def train_adapter(fold: int, recs: list, ctx: dict, v: dict, fp: dict, log: list):
    """Returns the in-memory PeftModel (adapter 'default') after training; saves the adapter."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    rng = np.random.default_rng(S.seed() + 1000 * fold + int(v["seed_offset"]))
    items, rf = repeat_items(recs, int(v["epochs"]), v, rng)
    ga = int(v["grad_accum"])
    n_opt = math.ceil(len(items) / ga)
    if v.get("max_steps"):
        n_opt = min(n_opt, int(v["max_steps"]))
        items = items[: n_opt * ga]
    t0 = time.time()
    model = load_base(v)
    t_load = time.time() - t0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=int(v["lora_r"]), lora_alpha=int(v["lora_alpha"]), lora_dropout=float(v["lora_dropout"]),
                      target_modules=LORA_TARGET, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_lora_mod = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(v["lr"]), weight_decay=float(v["weight_decay"]))
    warm = max(1, int(round(float(v["warmup"]) * n_opt)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n_opt - warm))))
    ds = TrainData(recs, items, ctx, v, fp, S.seed() + fold)
    dl = _loader(ds, 1, _collate_one, v["workers"])
    torch.cuda.reset_peak_memory_stats()
    model.train()
    dev = next(model.parameters()).device
    cw, sw = float(v["code_loss_w"]), float(v["sent_loss_w"])
    run = {"loss": 0.0, "ce_code": 0.0, "acc": 0.0, "n": 0, "ntok": 0}
    step, t_step, t_first, t_train0 = 0, time.time(), None, time.time()
    step_times = []
    opt.zero_grad(set_to_none=True)
    print(f"[vlm fold{fold}] train {len(recs)} instances -> {len(items)} samples, {n_opt} opt steps "
          f"(ga={ga}), trainable {n_tr / 1e6:.1f}M params in {n_lora_mod} LoRA modules, load {t_load:.0f}s", flush=True)
    for i, b in enumerate(dl):
        A = int(b["answer_ids"].numel())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev),
                        pixel_values=b["pixel_values"].to(dev), image_grid_thw=b["image_grid_thw"].to(dev),
                        logits_to_keep=A + 1, use_cache=False)
        lg = out.logits[0, :-1].float()
        tgt = b["answer_ids"].to(dev)
        ce = F.cross_entropy(lg, tgt, reduction="none")
        loss = cw * ce[0] + sw * ce[1:].mean()
        (loss / ga).backward()
        run["loss"] += float(loss.detach())
        run["ce_code"] += float(ce[0].detach())
        run["acc"] += float(int(lg[0].argmax()) == b["code_id"])
        run["n"] += 1
        run["ntok"] += int(b["input_ids"].shape[1])
        if (i + 1) % ga == 0 or i + 1 == len(items):
            torch.nn.utils.clip_grad_norm_(params, float(v["max_grad_norm"]))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            now = time.time()
            dt = now - t_step
            t_step = now
            if t_first is None:
                t_first = dt
            else:
                step_times.append(dt)
            rec = {"fold": fold, "step": step, "of": n_opt, "lr": sched.get_last_lr()[0],
                   "loss": run["loss"] / run["n"], "ce_code": run["ce_code"] / run["n"], "code_acc": run["acc"] / run["n"],
                   "s_per_step": round(dt, 2), "seq_len": run["ntok"] / run["n"],
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   "reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
            log.append(rec)
            if step == 1 or step % 10 == 0 or step == n_opt:
                print(json.dumps(rec), flush=True)
            run = {k: 0 if isinstance(x, int) else 0.0 for k, x in run.items()}
            if step >= n_opt:
                break
    t_train = time.time() - t_train0
    adir = S.vlm_dir(fold) / "adapter"
    adir.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adir))
    meta = {"fold": fold, "n_instances": len(recs), "n_samples": len(items), "n_opt_steps": step, "repeat_factors": rf,
            "trainable_params": n_tr, "n_lora_modules": n_lora_mod, "load_sec": round(t_load, 1),
            "train_sec": round(t_train, 1),
            "s_per_step_median": float(np.median(step_times)) if step_times else t_first,
            "s_per_sample": (float(np.median(step_times)) / ga) if step_times else (t_first or 0) / ga,
            "first_step_sec": t_first, "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
            "mean_seq_len": float(np.mean([r["seq_len"] for r in log])) if log else None,
            "codes": {lab: codes_for(lab) for lab in rb.ANOMALY_LABELS}, "vlm_cfg": v}
    C.write_json(S.vlm_dir(fold) / "meta.json", meta)
    with open(S.vlm_dir(fold) / "train_log.jsonl", "w", encoding="utf-8") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    print(f"[vlm fold{fold}] trained {step} steps in {t_train:.0f}s ({meta['s_per_step_median']:.1f} s/step), "
          f"peak {meta['peak_gb']} GB alloc / {meta['reserved_gb']} GB reserved -> {adir}", flush=True)
    return model, meta


def infer(model, recs: list, ctx: dict, v: dict, fp: dict, cid_map: dict, tag: str) -> list:
    """-> list of dicts (vlm_cause_probs JSON, top margin, tie-break flag) aligned with recs."""
    import torch
    if not recs:
        return []
    proc = InferCollate(v).proc
    dev = next(model.parameters()).device
    out = [None] * len(recs)
    ds = InferData(recs, ctx, v, fp)
    dl = _loader(ds, int(v["infer_bs"]), InferCollate(v), v["workers"])
    tb_m, tb_w = float(v["tiebreak_margin"]), float(v["tiebreak_w"])
    t0, n_done, n_tb, t_first, n_first = time.time(), 0, 0, None, 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for b in dl:
            if t_first is None:                      # rate is measured after the first batch (worker start-up)
                t_first, n_first = time.time(), len(b["idx"])
            enc = _to(b["enc"], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            for j, i in enumerate(b["idx"]):
                lab = recs[i]["label"]
                ids = cid_map[lab]
                z = lg[j, ids]
                p = torch.softmax(z, 0).cpu().numpy().astype(np.float64)
                order = np.argsort(-p)
                tb = False
                if tb_m > 0 and len(p) > 1 and p[order[0]] - p[order[1]] < tb_m:
                    lp = _sentence_logp(model, proc, b["raw"][j], lab, order[:2], dev)
                    top = order[:2]
                    mass = p[top].sum()
                    s = np.log(np.clip(p[top], 1e-9, 1)) + tb_w * lp
                    s = np.exp(s - s.max())
                    p[top] = mass * s / s.sum()
                    tb = True
                    n_tb += 1
                srt = np.sort(p)[::-1]
                out[i] = {"vlm_cause_probs": S.pjson(S.vdict(p, [c for c, _ in codes_for(lab)])),
                          "vlm_margin": float(srt[0] - srt[1]) if len(srt) > 1 else 1.0, "vlm_tiebreak": tb,
                          "vlm_code_logits": json.dumps([round(float(x), 4) for x in z.cpu().numpy()])}
            n_done += len(b["idx"])
    dt = time.time() - t0
    rate = (time.time() - t_first) / (n_done - n_first) if n_done > n_first else dt / max(1, n_done)
    print(f"[vlm] infer {tag}: {n_done} rows in {dt:.0f}s (steady {rate:.3f} s/row, bs {v['infer_bs']}), "
          f"tie-breaks {n_tb}, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True)
    infer.last = {"rows": n_done, "sec": round(dt, 1), "s_per_row": rate, "tiebreaks": n_tb,
                  "infer_bs": int(v["infer_bs"]), "startup_sec": round(t_first - t0, 1) if t_first else None,
                  "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    return out


def _sentence_logp(model, proc, raw: dict, label: str, top_idx, dev) -> np.ndarray:
    """Mean log-prob of '<code>：<medoid><|im_end|>' (reason tokens only) for the given code indices."""
    import torch
    cods = codes_for(label)
    tok = proc.tokenizer
    res = []
    for k in top_idx:
        cid, code = cods[int(k)]
        cont = tok(f"{code}{SEP}{rb.medoid(cid)}<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        enc = proc(text=[raw["text"]], images=raw["imgs"], return_tensors="pt")
        ids = torch.cat([enc["input_ids"][0], cont])[None].to(dev)
        n = int(cont.numel())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=enc["pixel_values"].to(dev),
                       image_grid_thw=enc["image_grid_thw"].to(dev), logits_to_keep=n + 1, use_cache=False).logits
        lp = torch.log_softmax(lg[0, :-1].float(), -1).gather(1, cont.to(dev)[:, None])[:, 0]
        res.append(float(lp[1:].mean()))
    return np.array(res)


# ============================================================================= records
REC_COLS = (["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "label", "cause", "fold", "poly",
             "p_anom", "i_n_mod", "g_log_area", "g_aspect", "g_rel_area", "g_cx", "g_cy", "pair_max_p", "pair_n_anom",
             "pair_n_mod", "x_ir_pseudo", "grp_low_res", "v2_score"] + SF.T_KEYS + SF.E_KEYS + SF.V2_ALL
            + SF.PAIR_V2["EO"] + SF.PAIR_V2["IR"])


def _recs(df: pd.DataFrame) -> list:
    """Feature rows -> plain dicts for the datasets (cause: str or None)."""
    cols = [c for c in REC_COLS if c in df.columns]
    out = df[cols].to_dict("records")
    for r in out:
        r["cause"] = r["cause"] if isinstance(r.get("cause"), str) and r["cause"] else None
    return out


def _cap(df: pd.DataFrame, n, salt: int) -> pd.DataFrame:
    """Smoke cap: keep at most n rows, GT rows first (balanced with candidates)."""
    if not n or len(df) <= int(n):
        return df
    n = int(n)
    g = df[df["source"] == "gt"]
    c = df[df["source"] != "gt"]
    ng = min(len(g), n // 2 if len(c) else n)
    parts = [g.sample(ng, random_state=salt) if ng < len(g) else g]
    if len(c):
        parts.append(c.sample(min(len(c), n - ng), random_state=salt))
    return pd.concat(parts)


def fold_records(fold: int, oof: pd.DataFrame, test: pd.DataFrame, v: dict):
    gt = C.load_gt()
    tr = oof[(oof["source"] == "gt") & oof["stem"].isin(set(S.fold_train_stems(fold))) & oof["cause"].notna()].copy()
    tr["reason"] = [(gt[k][int(i)].get("reason") or "").strip() for k, i in zip(tr["key"], tr["gt_idx"])]
    tr = tr[tr["reason"] != ""]
    va = oof[oof["stem"].isin(set(S.fold_val_stems(fold)))]
    va = va[(va["source"] == "gt") | (va["p_anom"] >= v["infer_min_p"])]
    te = test[test["p_anom"] >= v["infer_min_p"]]
    va, te = _cap(va, v.get("max_infer_rows"), fold), _cap(te, v.get("max_infer_rows"), fold)
    trr = _recs(tr)
    for r, reason in zip(trr, tr["reason"]):
        r["reason"] = reason
    return trr, _recs(va), _recs(te)


def build_ctx(keys: set) -> dict:
    """key -> {"anoms": [(quad, p_anom)] of the de-duplicated anomaly set (p_anom > anom_thr), "mods": [quads of the
    module set B], "arr": stage3_v2.cand_arrays} from the stage-2/3 tables - the same sets as the pair_* / i_*
    features and the thermal_v2 neighbour rule."""
    out = {}
    for kind in ("oof", "test"):
        try:
            cand, crop = S.load_upstream(kind)
        except FileNotFoundError:
            continue
        cand = cand[cand["key"].isin(keys)]
        if cand.empty:
            continue
        ic = SF.ImageContext(cand, crop[(crop["source"] == "cand") & crop["key"].isin(keys)])
        for key, d in ic.by_key.items():
            out[key] = {"anoms": ic.paired_anomaly_quads(key), "mods": ic.module_quads(key)[:300], "arr": d["arr"]}
    return out


def _paired_keys(recs_lists) -> set:
    """Keys whose candidate context the Builder needs: the paired image of every record and, for training records,
    the record's own image (module set B of the train-time v2 recomputation)."""
    ks = set()
    for recs in recs_lists:
        for r in recs:
            ks.add(C.key_of(r["split"], S.other(r["mod"]), r["stem"]))
            if r.get("source") == "gt":
                ks.add(r["key"])
    return ks


# ============================================================================= fold driver
def run_fold(fold: int, oof: pd.DataFrame, test: pd.DataFrame, steps: set, force_train: bool, force_infer: bool):
    import torch
    from peft import PeftModel
    v = vcfg()
    fp = S.s4()["features"]
    trr, var, ter = fold_records(fold, oof, test, v)
    ctx = build_ctx(_paired_keys([trr, var, ter]))
    adir = S.vlm_dir(fold) / "adapter"
    need_train = "train" in steps and (force_train or not (adir / "adapter_config.json").exists())
    need_oof = "infer" in steps and (force_infer or need_train or not out_path(fold, "oof").exists())
    need_test = "infer" in steps and (force_infer or need_train or not out_path(fold, "test").exists())
    rep = {"fold": fold, "n_train_instances": len(trr), "n_oof_rows": len(var), "n_test_rows": len(ter)}
    if not (need_train or need_oof or need_test):
        print(f"[vlm fold{fold}] nothing to do")
        return rep
    model, log = None, []
    with C.timed(f"stage4_vlm.fold{fold}"):
        if need_train:
            model, meta = train_adapter(fold, trr, ctx, v, fp, log)
            rep["train"] = {k: meta[k] for k in ("n_samples", "n_opt_steps", "load_sec", "train_sec", "s_per_step_median",
                                                 "s_per_sample", "peak_gb", "reserved_gb", "mean_seq_len",
                                                 "trainable_params", "n_lora_modules")}
            # exercise the on-disk round trip: load the saved adapter next to the in-memory one and compare
            model.gradient_checkpointing_disable()
            model.eval()
            model.load_adapter(str(adir), adapter_name="saved", is_trainable=False)
            rep["reload_check"] = _reload_check(model, var[:2] or trr[:2], ctx, v, fp)
            model.set_adapter("saved")
            model.delete_adapter("default")
        elif need_oof or need_test:
            t0 = time.time()
            base = load_base(v)
            model = PeftModel.from_pretrained(base, str(adir), adapter_name="saved", is_trainable=False)
            rep["load_sec"] = round(time.time() - t0, 1)
        model.eval()
        tok = InferCollate(v).proc.tokenizer
        cid_map = code_ids(tok)
        for split, recs, need in (("oof", var, need_oof), ("test", ter, need_test)):
            if not need:
                continue
            res = infer(model, recs, ctx, v, fp, cid_map, f"fold{fold}/{split}")
            rep[f"infer_{split}"] = dict(infer.last)
            df = pd.DataFrame([{**{k: r[k] for k in S.ID_COLS + ["label", "fold"]},
                                "cause": r.get("cause") if split == "oof" else None, **o} for r, o in zip(recs, res)])
            df["vlm_fold"] = fold
            C.save_df(df, out_path(fold, split))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    rp = S.vlm_dir(fold) / "run_report.json"          # merged: an infer-only run keeps the training numbers
    rep = {**(C.read_json(rp) if rp.exists() and not need_train else {}), **rep}
    C.write_json(rp, rep)
    if not C.SMOKE and out_path(fold, "oof").exists() and out_path(fold, "test").exists():
        C.mark_done(S.done_flag(f"VLM_fold{fold}"), {k: rep.get(k) for k in ("n_train_instances", "n_oof_rows", "n_test_rows")})
    return rep


def _reload_check(model, recs: list, ctx: dict, v: dict, fp: dict) -> dict:
    """Code-token distributions of the in-memory adapter vs the adapter re-loaded from disk (must match)."""
    import torch
    if not recs:
        return {"checked": 0}
    cid_map = code_ids(InferCollate(v).proc.tokenizer)
    ds = InferData(recs, ctx, v, fp)
    batch = InferCollate(v)([ds[i] for i in range(len(recs))])
    dev = next(model.parameters()).device
    enc = _to(batch["enc"], dev)
    probs = {}
    with torch.inference_mode():
        for name in ("default", "saved"):
            model.set_adapter(name)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            # one distribution per record: EO (3 crack clusters) and IR (4 hotspot clusters) rows may be mixed
            probs[name] = [torch.softmax(lg[j, cid_map[recs[i]["label"]]], 0).cpu().numpy()
                           for j, i in enumerate(batch["idx"])]
    diff = float(max(np.abs(a - b).max() for a, b in zip(probs["default"], probs["saved"])))
    print(f"[vlm] adapter save/load check: max |p_mem - p_disk| = {diff:.2e}", flush=True)
    if diff > 1e-2:
        raise RuntimeError(f"re-loaded adapter disagrees with the trained one (max diff {diff})")
    return {"checked": len(recs), "max_abs_diff": diff, "p_saved": [p.round(4).tolist() for p in probs["saved"]]}


# ============================================================================= merge + report
def merge(folds: list) -> dict:
    import stage4_clf as SC
    oofs = [C.load_df(out_path(k, "oof")) for k in folds if out_path(k, "oof").exists()]
    tests = [C.load_df(out_path(k, "test")) for k in folds if out_path(k, "test").exists()]
    rep = {"folds_with_oof": [k for k in folds if out_path(k, "oof").exists()],
           "folds_with_test": [k for k in folds if out_path(k, "test").exists()]}
    if oofs:
        oo = pd.concat(oofs, ignore_index=True)
        C.save_df(oo, S.VLM["oof"])
        mets = {}
        for mod in C.MODS:
            cids = rb.clusters_for(C.ANOM[mod])
            g = oo[(oo["mod"] == mod) & (oo["source"] == "gt")]
            if g.empty:
                continue
            P = np.stack([S.pvec(s, cids) for s in g["vlm_cause_probs"]])
            y = np.array([cids.index(c) for c in g["cause"]])
            mets[mod] = SC.cls_metrics(P, y, cids)
            mets[mod]["tiebreak_frac"] = float(g["vlm_tiebreak"].mean())
        rep["oof_gt_metrics"] = mets
    if tests:
        te = pd.concat(tests, ignore_index=True)
        rows = []
        for ids, g in te.groupby(S.ID_COLS, sort=False):
            cids = rb.clusters_for(g["label"].iloc[0])
            P = np.stack([S.pvec(s, cids) for s in g["vlm_cause_probs"]]).mean(0)
            rows.append({**dict(zip(S.ID_COLS, ids)), "label": g["label"].iloc[0], "fold": -1, "cause": None,
                         "vlm_cause_probs": S.pjson(S.vdict(P, cids)), "vlm_margin": float(np.sort(P)[-1] - np.sort(P)[-2]),
                         "vlm_tiebreak": bool(g["vlm_tiebreak"].any()), "vlm_code_logits": None,
                         "vlm_fold": -1, "n_folds": int(len(g))})
        C.save_df(pd.DataFrame(rows), S.VLM["test"])
        rep["n_test_rows"] = len(rows)
    return rep


def extrapolate(fold_reports: list, v: dict) -> dict:
    """Full 5-fold wall-time estimate from measured s/sample (train) and s/row (inference)."""
    tr = [r["train"] for r in fold_reports if "train" in r]
    if not tr:                                  # fall back to the per-fold training meta next to the adapters
        for k in range(int(C.cfg().get("n_folds", C.N_FOLDS))):
            mp = S.vlm_dir(k) / "meta.json"
            if mp.exists():
                tr.append(C.read_json(mp))
    inf = [r[k] for r in fold_reports for k in ("infer_oof", "infer_test") if k in r and r[k].get("rows")]
    if any(i.get("tiebreaks", 0) == 0 for i in inf):
        inf = [i for i in inf if i.get("tiebreaks", 0) == 0]   # tie-breaking is off by default
    if not tr:
        return {}
    vf = vcfg(full=True)
    s_sample = float(np.median([t["s_per_sample"] for t in tr]))
    s_row = float(np.median([i["s_per_row"] for i in inf])) if inf else float("nan")
    gt = rb.gt_with_causes(C.load_gt())
    fo = C.fold_of()
    per_fold, cnt_all = [], {}
    for k in range(int(C.cfg().get("n_folds", C.N_FOLDS))):
        recs = [{"cause": o["cause"]} for key, objs in gt.items() for o in objs
                if o.get("cause") and fo[C.parse_key(key)[2]] != k]
        items, _ = repeat_items(recs, int(vf["epochs"]), vf, np.random.default_rng(0))
        per_fold.append(len(items))
        for o in recs:
            cnt_all[o["cause"]] = cnt_all.get(o["cause"], 0) + 1
    n_anom = sum(1 for objs in gt.values() for o in objs if o.get("cause"))
    feats = {kk: (C.load_df(S.FEAT[kk]) if S.FEAT[kk].exists() else None) for kk in ("oof", "test")}
    if not C.SMOKE and feats["oof"] is not None:
        n_oof = int(((feats["oof"]["source"] == "gt") | (feats["oof"]["p_anom"] >= v["infer_min_p"])).sum())
        n_test = int((feats["test"]["p_anom"] >= v["infer_min_p"]).sum())
        basis = "actual feature-table counts"
    else:          # smoke: assume 3 candidate rows per anomaly GT above min_p (stage-3 not trained yet)
        n_oof = n_anom + 3 * n_anom
        n_test = int(3 * n_anom * len(C.stems("test")) / len(C.stems("train")))
        basis = "assumed: OOF rows = GT anomalies + 3 x #GT anomalies candidates; test rows scaled by #images"
    train_h = sum(per_fold) * s_sample / 3600
    infer_h = (n_oof + 5 * n_test) * s_row / 3600
    load_h = 5 * 90 / 3600                    # one base-model load per fold (~90 s from page cache)
    return {"s_per_sample_train": s_sample, "s_per_row_infer": s_row, "epochs": int(vf["epochs"]),
            "note": "measured with the smoke image sizes = full-run sizes (crop/full/paired px are not smoke-reduced)",
            "train_samples_per_fold": per_fold, "opt_steps_per_fold": [math.ceil(n / int(vf["grad_accum"])) for n in per_fold],
            "infer_rows_oof_total": n_oof, "infer_rows_test_per_fold": n_test, "infer_rows_basis": basis,
            "est_hours": {"train": round(train_h, 2), "infer": round(infer_h, 2), "model_loads": round(load_h, 2),
                          "total": round(train_h + infer_h + load_h, 2)},
            "peak_gb_train": max(t["peak_gb"] for t in tr), "reserved_gb_train": max(t["reserved_gb"] for t in tr)}


def dump_examples(n: int, fold: int):
    """CPU-only: write the three images + prompt of a few train (noisy) and inference examples for inspection."""
    v = vcfg()
    fp = S.s4()["features"]
    oof, test = C.load_df(S.FEAT["oof"]), C.load_df(S.FEAT["test"])
    trr, var, ter = fold_records(fold, oof, test, v)
    ctx = build_ctx(_paired_keys([trr, var, ter]))
    b = Builder(ctx, v, fp)
    d = C.DIAG / "stage4_vlm_examples"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    picks = [("train", r, np.random.default_rng(i)) for i, r in enumerate(rng.permutation(len(trr))[:n] if trr else [])]
    picks = [(t, trr[int(i)], g) for t, i, g in picks] + [("infer", r, None) for r in var[: max(1, n // 2)]]
    for j, (tag, r, g) in enumerate(picks):
        imgs, prompt, rr = b.build(r, g)
        for k, im in enumerate(imgs):
            C.write_rgb(d / f"{j:02d}_{tag}_{r['mod']}_{r['stem']}_img{k}.png", im)
        (d / f"{j:02d}_{tag}_{r['mod']}_{r['stem']}.txt").write_text(
            prompt + (f"\n\n[target] {dict(codes_for(r['label'])).get(r.get('cause'))}{SEP}{r.get('reason', '')}"
                      if tag == "train" else ""), encoding="utf-8")
    print(f"wrote {len(picks)} examples to {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--steps", default="train,infer,merge", help="train,infer,merge | examples")
    ap.add_argument("--force-train", action="store_true")
    ap.add_argument("--force-infer", action="store_true")
    ap.add_argument("--n-examples", type=int, default=6)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a stage4.vlm key for this run, e.g. --set infer_bs=8 --set tiebreak_margin=0")
    args = ap.parse_args()
    for kv in args.set:
        k, val = kv.split("=", 1)
        if k not in S.DEFAULTS["vlm"]:
            raise SystemExit(f"unknown stage4.vlm key {k!r}")
        import yaml
        _OVR[k] = yaml.safe_load(val)
    folds = S.parse_folds(args.folds)
    steps = set(args.steps.split(","))
    C.seed_everything(S.seed())
    if "examples" in steps:
        dump_examples(args.n_examples, folds[0])
        return
    reps = []
    if steps & {"train", "infer"}:
        oof, test = C.load_df(S.FEAT["oof"]), C.load_df(S.FEAT["test"])
        for k in folds:
            reps.append(run_fold(k, oof, test, steps, args.force_train, args.force_infer))
    old = C.read_json(S.REPORT).get("vlm", {}) if S.REPORT.exists() else {}
    fold_reps = dict(old.get("folds", {}))
    for r in reps:
        fold_reps[str(r["fold"])] = {**fold_reps.get(str(r["fold"]), {}), **r}
    rep = {"config": vcfg(), "folds": fold_reps}
    if "merge" in steps:
        rep["merge"] = merge(S.parse_folds(None))
    rep["extrapolation"] = extrapolate(list(fold_reps.values()), vcfg())
    S.report_update("vlm", rep)
    if rep.get("extrapolation"):
        print("extrapolation:", json.dumps(rep["extrapolation"]["est_hours"]),
              "peak GB", rep["extrapolation"]["peak_gb_train"])
    n_all = int(C.cfg().get("n_folds", C.N_FOLDS))
    if not C.SMOKE and "merge" in steps and all(out_path(k, "oof").exists() and out_path(k, "test").exists()
                                                for k in range(n_all)):
        C.mark_done(S.done_flag("VLM"), {"folds": n_all, **(rep["extrapolation"].get("est_hours", {}))})


if __name__ == "__main__":
    main()
