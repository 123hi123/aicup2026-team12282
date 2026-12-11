# -*- coding: utf-8 -*-
"""Stage 4 VLM (WP-F, SCHEMAS_V2.md section 8.3): Qwen2.5-VL-7B + the v1 LoRA adapters on v2 IR test rows, the
optional strict-fold retraining, and the S5_fill step.

    python src/s4v2_vlm.py --steps plan                       # CPU: cache reuse + budget -> vlm_plan.json
    python src/s4v2_vlm.py --steps infer --adapter j          # GPU: test rows of the plan under adapter j
    python src/s4v2_vlm.py --steps merge                      # CPU: -> {oof,test_preds}/stage4_vlm_probs.parquet
    python src/s4v2_vlm.py --steps train --fold k             # GPU, vlm.mode = retrain only
    python src/s4v2_vlm.py --steps fill                       # GPU (S5_fill): reasons for the emitted IR hotspots
    ... --dry [--limit N]                                     # CPU: build every prompt / image with the v1 Builder,
                                                              # no model, outputs under scratch/*/dry (never merged)

mode reuse_v1 (default): adapters = inherited/v1_stage4/vlm_reason/fold{j}/adapter. Prompts are built by the v1
`Builder` / `prompt_text` UNCHANGED from the `vp_*` columns of stage4_features (crop from v1 cache/ir_gray, paired EO
context from the INHERITED v1 EO tables: exactly what the adapters saw in training). Test rows only.
  plan   (a) a v2 row whose quad has IoU >= vlm.reuse_iou with a row of the v1 test cache (same key) copies that
             row's output (vlm_src = v1_cache);
         (b) the rest is sorted by vlm_priority and inferred until vlm.infer_budget_h * 3600 / (vlm.s_per_row *
             #adapters) rows (vlm_src = v2_infer);  (c) the remainder gets no VLM output (vlm_src = none).
  infer  cache/scratch/stage4/vlm_a{j}_test.parquet (v1 cache schema + view, row_sig); resumable per chunk.
  merge  mean over the adapters; OOF = the v1 OOF VLM rows of IR GT objects (vlm_src = v1_oof_leaky).
mode retrain: v1 `train_adapter` per strict fold (adapter in checkpoints/vlm_reason_v2/fold{k}/adapter because
  stage4_common.CKPT_DIR is patched), prompts via `prompt_text_v2` for training AND inference (v1 text minus the two
  module-count statements and the low_res narrative), honest strict-fold OOF inference.
fill (S5_fill): for every row of cache/scratch/stage5/fill_request.parquet: reuse or build the Stage-4 feature row,
  run the fold classifiers, run the test adapters on up to vlm.fill_max_rows rows (most-used first), fuse + cross-modal
  term + MBR for ALL rows, upsert into the four test tables (filled = True; polygons without candidate keyed by
  (key, fill_id)) and write cache/scratch/stage5/fill_result.parquet.
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (first project import, rule R2)

import argparse
import gc
import hashlib
import json
import math
import sys
import time

import numpy as np
import pandas as pd

import s4v2_common as S  # noqa: E402
import s4v2_features as F  # noqa: E402

import reasonbank as rb  # noqa: E402  (v1)
import stage4_common as S4  # noqa: E402  (v1; CKPT_DIR patched by s4v2_common)
import stage4_features as SF  # noqa: E402  (v1)
import stage4_vlm as SV  # noqa: E402  (v1: Builder, prompt_text, infer, load_base, code_ids, train_adapter)

C = V.C
V1_PROMPT_TEXT = SV.prompt_text                          # the unchanged v1 function (reuse_v1 mode)
CACHE_COLS = S.ID_COLS + ["label", "fold", "cause", "vlm_cause_probs", "vlm_margin", "vlm_tiebreak",
                          "vlm_code_logits", "vlm_fold"]                       # v1 per-fold cache schema
PART_COLS = CACHE_COLS + ["view", "fill_id", "row_sig"]
OUT_COLS = S.ID_COLS + ["view", "domain", "label", "fold", "cause", "vlm_cause_probs", "vlm_margin", "vlm_tiebreak",
                        "vlm_code_logits", "vlm_fold", "n_adapters", "vlm_src", "filled", "fill_id"]
PLAN_COLS = ["key", "view", "cand_id", "domain", "vlm_priority", "vlm_src", "v1_cand_id", "v1_iou", "order"]
CHUNK = 512                                              # rows per resumable inference chunk


# ============================================================================= prompts
def prompt_text_v2(r: dict, codes: list) -> str:
    """Fork of v1 `prompt_text` for vlm.mode = retrain: the v1 text WITHOUT the image module-count line, WITHOUT the
    paired-image module-count clause and WITHOUT the low-resolution narrative (the hot-area share is always
    described; the shape terms only when thermal_v2 computed them). These three statements carried the
    "module count = G02 = 隱裂" shortcut (Deviation D19)."""
    _f, _num = SV._f, SV._num
    mod, label = r["mod"], r["label"]
    om = S4.other(mod)
    ol = C.ANOM[om]
    L = [f"影像一：目標{SV.LABEL_NAME[label]}模組的透視拉正放大圖（{'灰階熱影像，越亮越熱' if mod == 'IR' else '可見光原圖'}）。",
         f"影像二：整張{SV.MOD_NAME[mod]}，紅框為目標模組。",
         f"影像三：同編號的{SV.MOD_NAME[om]}，黃框為偵測到的疑似{SV.LABEL_NAME[ol]}模組（沒有黃框代表未偵測到）。",
         "結構化資訊："]
    L.append(f"- 目標模組長寬比 {_f(r.get('g_aspect'), '.2f')}，面積為同圖模組中位數的 {_f(r.get('g_rel_area'), '.2f')} 倍，"
             f"位於畫面{SV._pos_word(r.get('g_cx'), r.get('g_cy'))}")
    pseudo = bool(_num(r.get("x_ir_pseudo")) >= 0.5)
    if mod == "IR":
        src = "（原始熱影像為偽彩色、已反演為灰階：高溫易飽和、溫升數值偏高）" if pseudo else ""
        L.append(f"- 末端亮點 v2{src}：模組自身溫升尖峰 Δ_self {_f(_num(r.get('v2_dself')), '.0f')} 灰階，"
                 f"與鄰近模組相比亮點 z_kNN {_f(_num(r.get('v2_zknn')), '+.1f')}，全圖亮點 z {_f(_num(r.get('v2_zglob')), '+.1f')}，"
                 f"高溫飽和像素比 {_f(_num(r.get('v2_sat_frac')), '.1%')}，模組相對全圖溫升 {_f(_num(r.get('t_base')), '+.2f')} 倍 IQR")
        geo = f"- 熱區幾何：熱區佔模組 {_f(_num(r.get('geo_hot_area_frac')), '.0%')}"
        if not SV._is_low_res(r):
            nb = SV._n_blobs(r)
            geo += (f"，熱斑條狀延伸度（沿模組長邊貫穿比例）{_f(_num(r.get('geo_through_long')), '.0%')}、"
                    f"沿短邊 {_f(_num(r.get('geo_through_short')), '.0%')}，熱區主軸長寬比 "
                    f"{_f(_num(r.get('geo_axis_ratio')), '.2f')}（越小越細長），獨立熱團塊 "
                    f"{'5 塊以上' if nb >= 5 else f'{nb} 塊'}（{SV._shape_word(r)}），高溫電池片約 "
                    f"{_f(_num(r.get('t_hot_cells')), '.0f')} 格")
        L.append(geo)
    else:
        L.append(f"- 裂痕紋理：暗紋像素 {_f(r.get('e_dark_frac'), '.1%')}，亮斑像素 {_f(r.get('e_bright_frac'), '.1%')}，"
                 f"邊緣密度 {_f(r.get('e_edge'), '.2f')}，最大暗紋沿長軸延伸 {_f(r.get('e_ext_long'), '.0%')}、沿短軸延伸 "
                 f"{_f(r.get('e_ext_short'), '.0%')}")
        L.append(f"- 相對亮度：模組平均亮度較同圖模組中位數 {_f(_num(r.get('eo_rel_L')), '+.1f')}"
                 f"（z {_f(_num(r.get('eo_rel_L_z')), '+.1f')}），亮度起伏差 {_f(_num(r.get('eo_rel_contrast')), '+.1f')}，"
                 f"高光反光像素 {_f(_num(r.get('eo_highlight_frac')), '.1%')}")
    k, pmax = int(r.get("pair_n_anom_text", 0)), r.get("pair_max_p_text")
    if mod == "EO":
        pv2 = (f"；紅外線最強末端亮點 z_kNN {_f(_num(r.get('pair_v2_zknn_max')), '+.1f')}、全圖 z "
               f"{_f(_num(r.get('pair_v2_zglob_max')), '+.1f')}、最高飽和像素比 {_f(_num(r.get('pair_v2_sat_max')), '.1%')}"
               + ("（偽彩色反演）" if pseudo else ""))
    else:
        pv2 = (f"；可見光最大相對亮度偏差 |z| {_f(_num(r.get('pair_eo_absz_max')), '.1f')}、最高高光像素比 "
               f"{_f(_num(r.get('pair_eo_highlight_max')), '.1%')}")
    if k > 0:
        L.append(f"- 同編號{SV.MOD_NAME[om]}：偵測到 {k} 個疑似{SV.LABEL_NAME[ol]}模組（最高異常機率 {_f(pmax, '.2f')}）{pv2}")
    else:
        L.append(f"- 同編號{SV.MOD_NAME[om]}：未偵測到明顯{SV.LABEL_NAME[ol]}（最高異常機率 {_f(pmax, '.2f')}）{pv2}")
    L.append("可選成因代號：")
    for cid, code in codes:
        L.append(f"{code}{SV.SEP}{rb.medoid(cid)}")
    L.append(f"請先輸出最可能的成因代號（{'、'.join(c for _, c in codes)}），接著寫出成因說明。")
    return "\n".join(L)


def apply_prompt_mode(mode: str) -> None:
    """retrain: `stage4_vlm.prompt_text` is replaced by `prompt_text_v2` for training AND inference; reuse_v1: the
    v1 function. Runs at import (so spawn'ed DataLoader workers, which re-import this file, see the same text)."""
    SV.prompt_text = prompt_text_v2 if mode == "retrain" else V1_PROMPT_TEXT


apply_prompt_mode(S.p4("vlm")["mode"])


def _py(x):
    """numpy scalar -> plain python (v1 `_pos_word` tests isinstance(x, float): np.float32 would read as unknown)."""
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def records(df: pd.DataFrame) -> list:
    """Stage-4 feature rows -> the record dicts handed to the v1 Builder: ids + poly + the `vp_*` columns with the
    prefix stripped (`{c[3:]: v}`)."""
    miss = [f"vp_{c}" for c in F.VP_COLS if f"vp_{c}" not in df.columns]
    if miss:
        raise KeyError(f"stage4_features lacks the VLM prompt inputs {miss} (re-run S4_features)")
    bad = df[df["vp_v2_dself"].isna() | (df["view"] != "orig")]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without v1 prompt inputs (vp_* exist for view-orig rows only), e.g. "
                         f"{bad.iloc[0]['key']} view {bad.iloc[0]['view']}")
    d = S.with_fill_cols(df)
    base = S.ID_COLS + ["view", "label", "cause", "fold", "poly", "fill_id"]
    out = []
    for row in d[base + [f"vp_{c}" for c in F.VP_COLS]].to_dict("records"):
        r = {k: _py(row[k]) for k in base}
        r["cause"] = r["cause"] if isinstance(r["cause"], str) and r["cause"] else None
        r.update({c: float(row[f"vp_{c}"]) for c in F.VP_COLS})
        r["n_mod_text"] = int(r["n_mod_text"]) if math.isfinite(r["n_mod_text"]) else 0
        out.append(r)
    return out


def row_sig(r: dict) -> str:
    """Identity of a prompt input (stale-cache guard of the resumable inference files)."""
    body = {"poly": r["poly"], "label": r["label"],
            "vp": [None if not math.isfinite(float(r[c])) else round(float(r[c]), 6) for c in F.VP_COLS]}
    return hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()


def prompt_of(r: dict, ctx: dict | None = None) -> str:
    """The text `Builder.build(r, None)` produces (inference path), without loading any image."""
    r = dict(r)
    r.setdefault("n_mod_text", int(r.get("i_n_mod") or 0))
    pk = C.key_of(r["split"], S4.other(r["mod"]), r["stem"])
    pc = (ctx or {}).get(pk, {"anoms": [], "mods": []})
    r["pair_n_anom_text"] = len(pc["anoms"])
    r["pair_max_p_text"] = float(r.get("pair_max_p") or 0.0)
    return SV.prompt_text(r, SV.codes_for(r["label"]))


# ============================================================================= paired-EO context
def build_ctx_v2(keys: set, kind: str) -> dict:
    """Fork of v1 build_ctx (never called, R2). For an IR row the Builder looks up the PAIRED EO key:
    ctx[eo_key] = {"anoms": ic.paired_anomaly_quads(eo_key), "mods": ic.module_quads(eo_key)[:300]} with ic = v1
    ImageContext built from the INHERITED v1 EO tables only - the sets the v1 adapters saw in training. Keys without
    candidates are absent (Builder default: no anomaly, no module)."""
    if kind not in ("oof", "test"):
        raise ValueError(f"kind must be oof | test, got {kind!r}")
    keys = {k for k in keys if C.parse_key(k)[1] == "EO"}
    if not keys:
        return {}
    cand = pd.read_parquet(V.inh(f"v1_eo_det_oof/{kind}_candidates.parquet"))
    crop = pd.read_parquet(V.inh(f"v1_eo_cls_ckpts/{kind}_crop_cls_probs.parquet"),
                           columns=["key", "mod", "source", "cand_id", "p_anom", "cause_probs"])
    cand = cand[(cand["mod"] == "EO") & cand["key"].isin(keys)]
    crop = crop[(crop["mod"] == "EO") & (crop["source"] == "cand") & crop["key"].isin(keys)]
    if cand.empty:
        return {}
    ic = SF.ImageContext(cand, crop)
    return {key: {"anoms": ic.paired_anomaly_quads(key), "mods": ic.module_quads(key)[:300]} for key in ic.by_key}


def paired_keys(recs: list) -> set:
    return {C.key_of(r["split"], S4.other(r["mod"]), r["stem"]) for r in recs}


def check_inputs(recs: list) -> None:
    """The v1 Builder reads cache/ir_gray through a silently-falling-back loader; fail loudly instead (R6)."""
    seen = set()
    for r in recs:
        k = (r["split"], r["stem"])
        if k in seen:
            continue
        seen.add(k)
        p = V.ir_path("gray", *k)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing (v1 cache ir_gray: the image the v1 adapters were trained on)")
        e = C.raw_path(r["split"], "EO", r["stem"])
        if not e.exists():
            raise FileNotFoundError(f"{e} missing (paired EO frame of the VLM prompt)")


# ============================================================================= runners
def adapter_dir(j: int, v: dict):
    if v["mode"] == "retrain":
        d = S4.vlm_dir(int(j)) / "adapter"
        if not (d / "adapter_config.json").exists():
            raise FileNotFoundError(f"{d} has no adapter - run step S4_vlm_train_f{j} "
                                    f"(python src/s4v2_vlm.py --steps train --fold {j})")
        return d
    d = V.inh(f"v1_stage4/vlm_reason/fold{int(j)}/adapter")
    if not (d / "adapter_config.json").exists():
        raise FileNotFoundError(f"{d} has no adapter_config.json (v1 LoRA adapter of fold {j})")
    return d


class Runner:
    """Qwen2.5-VL base model + one active LoRA adapter at a time (the base is loaded once per process)."""
    dry = False

    def __init__(self, v: dict, fp: dict):
        self.v, self.fp = v, fp
        self.model, self.name, self.cid_map = None, None, None
        self.last: dict = {}

    def set_adapter(self, j: int) -> None:
        from peft import PeftModel
        d, name = str(adapter_dir(j, self.v)), f"a{int(j)}"
        t0 = time.time()
        if self.model is None:
            base = SV.load_base(self.v)
            self.model = PeftModel.from_pretrained(base, d, adapter_name=name, is_trainable=False)
            self.cid_map = SV.code_ids(SV.InferCollate(self.v).proc.tokenizer)
        elif name != self.name:
            self.model.load_adapter(d, adapter_name=name, is_trainable=False)
            self.model.set_adapter(name)
            self.model.delete_adapter(self.name)
        self.name = name
        self.model.eval()
        print(f"[s4v2_vlm] adapter {name} <- {d} ({time.time() - t0:.0f}s)", flush=True)

    def infer(self, recs: list, ctx: dict, tag: str) -> list:
        if self.model is None:
            raise RuntimeError("Runner.infer before set_adapter")
        out = SV.infer(self.model, recs, ctx, self.v, self.fp, self.cid_map, tag)
        self.last = dict(getattr(SV.infer, "last", {}) or {}) if recs else {}
        return out

    def close(self) -> None:
        if self.model is not None:
            import torch
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()


class DryRunner:
    """CPU-only stand-in: builds the three images and the prompt of every record with the v1 Builder (so the whole
    input path is exercised) and returns a uniform distribution. Never used for real outputs."""
    dry = True

    def __init__(self, v: dict, fp: dict, keep: int = 6):
        self.v, self.fp, self.keep = v, fp, int(keep)
        self.examples: list = []
        self.last: dict = {}
        self.name = None

    def set_adapter(self, j: int) -> None:
        self.name = f"a{int(j)}"

    def infer(self, recs: list, ctx: dict, tag: str) -> list:
        b = SV.Builder(ctx, self.v, self.fp)
        out, t0 = [], time.time()
        for r in recs:
            imgs, prompt, _ = b.build(r, None)
            if len(imgs) != 3 or any(im.ndim != 3 or im.shape[0] % 28 or im.shape[1] % 28 for im in imgs):
                raise RuntimeError(f"dry run: bad VLM images for {r['key']}: {[im.shape for im in imgs]}")
            ids = [c for c, _ in SV.codes_for(r["label"])]
            if len(self.examples) < self.keep:
                self.examples.append({"key": r["key"], "cand_id": r["cand_id"], "prompt": prompt,
                                      "image_shapes": [list(im.shape) for im in imgs]})
            out.append({"vlm_cause_probs": S.pjson({c: 1.0 / len(ids) for c in ids}), "vlm_margin": 0.0,
                        "vlm_tiebreak": False, "vlm_code_logits": json.dumps([0.0] * len(ids))})
        self.last = {"rows": len(recs), "sec": round(time.time() - t0, 1), "dry": True}
        return out

    def close(self) -> None:
        return None


def make_runner(dry: bool):
    v, fp = S.p4("vlm"), S.p4("features")
    return DryRunner(v, fp) if dry else Runner(v, fp)


def part_frame(recs: list, res: list, j: int) -> pd.DataFrame:
    rows = [{**{k: r[k] for k in S.ID_COLS + ["label", "fold"]}, "cause": None, **o, "vlm_fold": int(j),
             "view": r["view"], "fill_id": int(r["fill_id"]), "row_sig": row_sig(r)} for r, o in zip(recs, res)]
    df = pd.DataFrame(rows, columns=PART_COLS)
    for c in ("cand_id", "gt_idx", "fold", "vlm_fold", "fill_id"):
        df[c] = df[c].astype(np.int64)
    df["vlm_tiebreak"] = df["vlm_tiebreak"].astype(bool)
    df["vlm_margin"] = df["vlm_margin"].astype(np.float64)
    return df


def run_cached(runner, j: int, recs: list, ctx: dict, path, tag: str, force: bool = False) -> pd.DataFrame:
    """Outputs of adapter j for `recs`, resumable: rows already in `path` with the same row_sig are reused, the rest
    is inferred in chunks of CHUNK rows and `path` is rewritten after every chunk."""
    old, n_stored = None, -1
    if path.exists() and not force:
        old = S.with_fill_cols(V.load_df(path))
        n_stored = len(old)
        if any(c not in old.columns for c in PART_COLS):
            print(f"[s4v2_vlm] {tag}: {path.name} has another schema -> recomputed", flush=True)
            old, n_stored = None, -1
    sig = [row_sig(r) for r in recs]
    have = set()
    if old is not None and len(old):
        want = set(zip(_rec_keys(recs), sig))
        old = old[[k in want for k in zip(S.row_key(old), old["row_sig"])]][PART_COLS].reset_index(drop=True)
        have = set(zip(S.row_key(old), old["row_sig"]))
    todo = [i for i, (k, s) in enumerate(zip(_rec_keys(recs), sig)) if (k, s) not in have]
    parts = [old] if old is not None and len(old) else []
    print(f"[s4v2_vlm] {tag}: {len(recs)} rows, {len(recs) - len(todo)} cached, {len(todo)} to infer", flush=True)
    if todo:
        runner.set_adapter(j)
    for a in range(0, len(todo), CHUNK):
        sub = [recs[i] for i in todo[a:a + CHUNK]]
        res = runner.infer(sub, ctx, f"{tag} [{a}:{a + len(sub)}/{len(todo)}]")
        if len(res) != len(sub) or any(o is None for o in res):
            raise RuntimeError(f"{tag}: the VLM returned {sum(o is not None for o in res)} outputs for {len(sub)} rows")
        parts.append(part_frame(sub, res, j))
        V.save_df(pd.concat(parts, ignore_index=True), path)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PART_COLS)
    if not path.exists() or (not todo and len(df) != n_stored):   # nothing inferred: rewrite only to drop stale rows
        V.save_df(df if len(df) else part_frame([], [], j), path)  # (an unchanged file keeps its mtime: S4_vlm_merge
    return df                                                      # signs it)


def _rec_keys(recs: list) -> list:
    return [("fill", r["key"], int(r["fill_id"])) if int(r["fill_id"]) >= 0
            else (r["key"], r["view"], r["source"], int(r["cand_id"]), int(r["gt_idx"])) for r in recs]


# ============================================================================= plan
def budget_rows(v: dict) -> int:
    """Rows that fit vlm.infer_budget_h over all test adapters."""
    return max(0, int(float(v["infer_budget_h"]) * 3600.0 / (float(v["s_per_row"]) * len(v["test_adapters"]))))


def match_cache(rows: pd.DataFrame, v1: pd.DataFrame, reuse_iou: float) -> pd.DataFrame:
    """Best v1 cache row per v2 row WITHIN THE SAME KEY: -> DataFrame(index = rows.index, v1_cand_id (-1 = none),
    v1_iou). A match needs IoU >= reuse_iou."""
    out = pd.DataFrame({"v1_cand_id": np.full(len(rows), -1, np.int64), "v1_iou": np.zeros(len(rows))},
                       index=rows.index)
    if rows.empty or v1.empty:
        return out
    by_key: dict = {}
    for key, cid, poly in zip(v1["key"], v1["cand_id"], v1["poly"]):
        by_key.setdefault(key, []).append((int(cid), F._quad(poly)))
    ids, ious = [], []
    for key, poly in zip(rows["key"], rows["poly"]):
        best, bid = 0.0, -1
        q = None
        for cid, vq in by_key.get(key, ()):
            q = F._quad(poly) if q is None else q
            iou = C.poly_iou(q, vq)
            if iou > best:
                best, bid = iou, cid
        ids.append(bid if best >= float(reuse_iou) else -1)
        ious.append(best)
    out["v1_cand_id"], out["v1_iou"] = np.array(ids, np.int64), np.array(ious, np.float64)
    return out


def v1_cache_path(j: int):
    return V.inh(f"v1_stage4/vlm_scratch/vlm_fold{int(j)}_test.parquet")


def v1_cache_rows(adapters: list) -> pd.DataFrame:
    """IR rows of the v1 test cache present under EVERY requested adapter, with their v1 quad: key, cand_id, poly."""
    f = V.load_df(V.inh("v1_stage4/test_stage4_features.parquet"))
    f = f[(f["mod"] == S.MOD) & (f["source"] == "cand")][["key", "cand_id", "poly"]]
    for j in adapters:
        c = V.load_df(v1_cache_path(j))
        c = c[(c["mod"] == S.MOD) & (c["source"] == "cand")][["key", "cand_id"]].drop_duplicates()
        f = f.merge(c, on=["key", "cand_id"], how="inner")
    return f.reset_index(drop=True)


def plan_rows(feat: pd.DataFrame, v1: pd.DataFrame, v: dict) -> pd.DataFrame:
    """Per-row plan of the test VLM inference (PLAN_COLS). `feat`: test stage4_features rows; `v1`: reusable v1 cache
    rows (key, cand_id, poly; empty = no reuse)."""
    d = feat[["key", "view", "cand_id", "domain", "vlm_priority", "poly"]].reset_index(drop=True)
    m = match_cache(d, v1, float(v["reuse_iou"]))
    d["v1_cand_id"], d["v1_iou"] = m["v1_cand_id"].to_numpy(), m["v1_iou"].to_numpy()
    d["vlm_src"] = np.where(d["v1_cand_id"] >= 0, "v1_cache", "none")
    rest = d[d["vlm_src"] == "none"].sort_values(["vlm_priority", "key", "cand_id"], ascending=[False, True, True],
                                                 kind="stable")
    d["order"] = -1
    d.loc[rest.index, "order"] = np.arange(len(rest))
    d.loc[rest.index[:budget_rows(v)], "vlm_src"] = "v2_infer"
    d["order"] = d["order"].astype(np.int64)
    return d[PLAN_COLS]


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    """Non-filled rows of a Stage-4 table."""
    df = S.with_fill_cols(df)
    return df[~df["filled"] & (df["fill_id"] < 0)].reset_index(drop=True)


def _feat_sig(feat: pd.DataFrame | None = None) -> str:
    """Identity of the plannable rows (non-filled test candidates): unchanged when S5_fill appends rows."""
    if feat is None:
        feat = pd.read_parquet(S.FEAT["test"], columns=["key", "view", "source", "cand_id", "poly", "vlm_priority",
                                                        "filled", "fill_id"])
    f = _plain(feat)
    f = f[f["source"] == "cand"].sort_values(["key", "view", "cand_id"], kind="stable")
    h = hashlib.md5()
    for k, vw, c, p, pr in zip(f["key"], f["view"], f["cand_id"], f["poly"], f["vlm_priority"]):
        h.update(f"{k}|{vw}|{int(c)}|{p}|{float(pr):.6f}\n".encode())
    return h.hexdigest()


def step_plan(force: bool) -> dict:
    v = S.p4("vlm")
    sig = {"feat": _feat_sig(), "cfg": hashlib.md5(json.dumps(
        {k: v[k] for k in ("mode", "test_adapters", "reuse_iou", "infer_budget_h", "s_per_row")},
        sort_keys=True).encode()).hexdigest()}
    if S.PLAN_JSON.exists() and S.PLAN_ROWS.exists() and not force:
        old = V.read_json(S.PLAN_JSON)
        if old.get("sig") == sig:
            print(f"[s4v2_vlm] plan is current ({S.PLAN_JSON})", flush=True)
            return old
    feat = _plain(V.load_df(S.FEAT["test"]))
    feat = feat[feat["source"] == "cand"]
    v1 = pd.DataFrame(columns=["key", "cand_id", "poly"])
    if v["mode"] == "reuse_v1":
        try:
            v1 = v1_cache_rows(v["test_adapters"])
        except FileNotFoundError as e:
            print(f"[s4v2_vlm] WARN no v1 VLM test cache to reuse: {e}", flush=True)
    plan = plan_rows(feat, v1, v)
    V.save_df(plan, S.PLAN_ROWS)

    def cnt(d):
        return {"n_pool": int(len(d)), "n_cache": int((d["vlm_src"] == "v1_cache").sum()),
                "n_infer": int((d["vlm_src"] == "v2_infer").sum()), "n_none": int((d["vlm_src"] == "none").sum())}
    n_bud = budget_rows(v)
    rep = {"mode": v["mode"], "test_adapters": v["test_adapters"], "reuse_iou": float(v["reuse_iou"]),
           "infer_budget_h": float(v["infer_budget_h"]), "s_per_row": float(v["s_per_row"]), "n_budget": n_bud,
           **cnt(plan), "by_domain": {dom: {**cnt(g), "n_budget": n_bud} for dom, g in plan.groupby("domain")},
           "n_v1_cache_rows": int(len(v1)),
           "est_infer_h": round(int((plan["vlm_src"] == "v2_infer").sum()) * float(v["s_per_row"])
                                * len(v["test_adapters"]) / 3600.0, 3),
           "min_priority_inferred": float(plan.loc[plan["vlm_src"] == "v2_infer", "vlm_priority"].min())
           if (plan["vlm_src"] == "v2_infer").any() else None,
           "max_priority_dropped": float(plan.loc[plan["vlm_src"] == "none", "vlm_priority"].max())
           if (plan["vlm_src"] == "none").any() else None,
           "sig": sig}
    V.write_json(S.PLAN_JSON, S.jclean(rep))
    S.report_update("vlm_plan", S.jclean(rep))
    print(f"[s4v2_vlm] plan: pool {rep['n_pool']} = cache {rep['n_cache']} + infer {rep['n_infer']} (budget "
          f"{n_bud} rows, {rep['est_infer_h']} h over {len(v['test_adapters'])} adapters) + none {rep['n_none']}; "
          f"by domain {rep['by_domain']} -> {S.PLAN_JSON}", flush=True)
    return rep


def load_plan() -> pd.DataFrame:
    if not S.PLAN_ROWS.exists() or not S.PLAN_JSON.exists():
        raise FileNotFoundError(f"{S.PLAN_ROWS} missing - produced by step S4_vlm_plan "
                                f"(python src/s4v2_vlm.py --steps plan)")
    if V.read_json(S.PLAN_JSON).get("sig", {}).get("feat") != _feat_sig():
        raise RuntimeError(f"{S.PLAN_JSON} was built from another {S.FEAT['test'].name} - re-run "
                           f"`python src/s4v2_vlm.py --steps plan`")
    return V.load_df(S.PLAN_ROWS)


# ============================================================================= infer
def part_path(j: int, dry: bool = False):
    return (S.S4_SCRATCH / "dry" if dry else S.S4_SCRATCH) / f"vlm_a{int(j)}_test.parquet"


def step_infer(j: int, force: bool, dry: bool, limit: int | None = None) -> dict:
    v = S.p4("vlm")
    if j not in v["test_adapters"]:
        raise SystemExit(f"--adapter {j} is not in stage4.vlm.test_adapters {v['test_adapters']}")
    if not dry:
        V.require_gpu_lock()
    plan = load_plan()
    need = plan[plan["vlm_src"] == "v2_infer"].sort_values("order", kind="stable")
    feat = _plain(V.load_df(S.FEAT["test"]))
    d = feat.merge(need[["key", "view", "cand_id", "order"]], on=["key", "view", "cand_id"], how="inner")
    d = d.sort_values("order", kind="stable").reset_index(drop=True)
    if len(d) != len(need):
        raise RuntimeError(f"plan / feature table mismatch: {len(need)} planned rows, {len(d)} found - re-run the plan")
    if limit:
        d = d.head(int(limit))
    recs = records(d)
    check_inputs(recs)
    adapter_dir(j, v)                                        # fail before the base model is loaded
    ctx = build_ctx_v2(paired_keys(recs), "test")
    runner = make_runner(dry)
    path = part_path(j, dry)
    t0 = time.time()
    try:
        with V.timed(f"s4v2_vlm.infer.a{j}{'.dry' if dry else ''}"):
            df = run_cached(runner, j, recs, ctx, path, f"a{j}/test{'/dry' if dry else ''}", force)
    finally:
        runner.close()
    rep = {"adapter": int(j), "rows": int(len(df)), "sec": round(time.time() - t0, 1), "last_chunk": runner.last,
           "path": str(path), "dry": bool(dry)}
    if dry:
        ex = path.with_suffix(".prompts.json")
        V.write_json(ex, runner.examples)
        print(f"[s4v2_vlm] DRY a{j}: {len(recs)} prompts built on CPU, examples -> {ex}", flush=True)
    else:
        V.write_json(path.with_suffix(".json"), S.jclean(rep))
    return rep


# ============================================================================= retrain mode
def oof_part_path(k: int):
    return S.S4_SCRATCH / f"vlm_f{int(k)}_oof.parquet"


def _own_ctx(recs: list) -> dict:
    """Train records also need their own image's candidate arrays (module set of the train-time thermal_v2
    recomputation in Builder.noisy)."""
    keys = {r["key"] for r in recs}
    ic = F.image_context("orig", "oof", keys)
    return {k: {"anoms": [], "mods": [], "arr": d["arr"]} for k, d in ic.by_key.items() if k in keys}


def fold_records_v2(fold: int, oof: pd.DataFrame, v: dict) -> tuple:
    """Fork of v1 fold_records on the v2 tables (view orig): train = hotspot GT objects of the OTHER strict folds
    (`fold` column = V.fold_of()[stem]) with a cause and a reason; val = the rows of strict fold `fold` (GT rows +
    candidates with vlm_priority >= vlm.infer_min_p)."""
    o = _plain(oof)
    o = o[o["view"] == "orig"]
    tr = o[(o["source"] == "gt") & (o["fold"] >= 0) & (o["fold"] != int(fold)) & o["cause"].notna()]   # strict folds
    reason = {(k, gi): r for k, objs in S.hotspot_gt().items() for gi, _, _, r in objs}
    trr = records(tr)
    for r in trr:
        r["reason"] = reason.get((r["key"], int(r["gt_idx"])), "")
    trr = [r for r in trr if r["reason"]]
    va = o[(o["fold"] == fold) & ((o["source"] == "gt") | (o["vlm_priority"] >= float(v["infer_min_p"])))]
    if v.get("max_infer_rows") and len(va) > int(v["max_infer_rows"]):
        va = SV._cap(va, v["max_infer_rows"], fold)
    return trr, records(va)


def step_train(fold: int, force: bool) -> dict:
    v = S.p4("vlm")
    if v["mode"] != "retrain":
        raise SystemExit("--steps train needs stage4.vlm.mode = retrain (schedule `full`); mode is reuse_v1")
    V.require_gpu_lock()
    apply_prompt_mode("retrain")
    fp = S.p4("features")
    oof = V.load_df(S.FEAT["oof"])
    trr, var = fold_records_v2(fold, oof, v)
    if not trr:
        raise RuntimeError(f"vlm retrain fold {fold}: no training record")
    check_inputs(trr + var)
    for r in trr:                                            # Builder.noisy reads these v1 caches through v1 loaders
        F.v1_rise(r["split"], r["stem"])
        V.load_mask(r["split"], S.MOD, r["stem"])
    ctx = build_ctx_v2(paired_keys(trr + var), "oof")
    ctx.update(_own_ctx(trr))
    adir = S4.vlm_dir(fold) / "adapter"
    rep = {"fold": int(fold), "n_train_instances": len(trr), "n_oof_rows": len(var)}
    if force or not (adir / "adapter_config.json").exists():
        import torch
        V.guard_write(adir)
        log: list = []
        with V.timed(f"s4v2_vlm.train.fold{fold}"):
            model, meta = SV.train_adapter(fold, trr, ctx, v, fp, log)
        rep["train"] = {k: meta.get(k) for k in ("n_samples", "n_opt_steps", "load_sec", "train_sec",
                                                 "s_per_step_median", "peak_gb", "reserved_gb")}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    runner = Runner(v, fp)
    try:
        with V.timed(f"s4v2_vlm.oof.fold{fold}"):
            df = run_cached(runner, fold, var, ctx, oof_part_path(fold), f"f{fold}/oof", force)
    finally:
        runner.close()
    rep["oof_rows"] = int(len(df))
    V.write_json(S4.vlm_dir(fold) / "run_report_v2.json", S.jclean(rep))
    return rep


# ============================================================================= merge
def _mean_probs(parts: list) -> tuple:
    """Mean distribution over adapters -> (json, margin, tiebreak)."""
    ids = S.cids()
    P = np.stack([S.pvec(p["vlm_cause_probs"], ids) for p in parts]).mean(axis=0)
    srt = np.sort(P)
    return S.pjson(S.vdict(P, ids)), float(srt[-1] - srt[-2]) if len(srt) > 1 else 1.0, \
        bool(any(bool(p["vlm_tiebreak"]) for p in parts))


def _part_index(df: pd.DataFrame) -> dict:
    return {k: r for k, r in zip(S.row_key(S.with_fill_cols(df)), df[["vlm_cause_probs", "vlm_tiebreak", "row_sig"]]
                                 .to_dict("records"))}


def merge_test() -> pd.DataFrame:
    v = S.p4("vlm")
    plan = load_plan()
    feat = _plain(V.load_df(S.FEAT["test"]))
    d = feat.merge(plan[["key", "view", "cand_id", "vlm_src", "v1_cand_id"]], on=["key", "view", "cand_id"],
                   how="inner")
    d = d[d["vlm_src"] != "none"].reset_index(drop=True)
    adapters = v["test_adapters"]
    inf = d[d["vlm_src"] == "v2_infer"]
    recs = {k: r for k, r in zip(S.row_key(inf), records(inf))} if len(inf) else {}
    parts, cache = {}, {}
    for j in adapters:
        if len(inf):
            if not part_path(j).exists():
                raise FileNotFoundError(f"{part_path(j)} missing - produced by step S4_vlm_a{j}")
            parts[j] = _part_index(V.load_df(part_path(j)))
        if (d["vlm_src"] == "v1_cache").any():
            c = V.load_df(v1_cache_path(j))
            c = c[c["mod"] == S.MOD]
            cache[j] = {(k, int(i)): {"vlm_cause_probs": p, "vlm_tiebreak": t}
                        for k, i, p, t in zip(c["key"], c["cand_id"], c["vlm_cause_probs"], c["vlm_tiebreak"])}
    rows, missing = [], {j: 0 for j in adapters}
    for rk, row in zip(S.row_key(d), d.to_dict("records")):
        got = []
        for j in adapters:
            if row["vlm_src"] == "v1_cache":
                o = cache[j].get((row["key"], int(row["v1_cand_id"])))
            else:
                o = parts[j].get(rk)
                if o is not None and o["row_sig"] != row_sig(recs[rk]):
                    o = None                                # produced from another feature table
            if o is None:
                missing[j] += 1
            else:
                got.append(o)
        if len(got) != len(adapters):
            continue
        pj, margin, tb = _mean_probs(got)
        rows.append({**{k: row[k] for k in S.ID_COLS + ["view", "domain", "label"]}, "fold": -1, "cause": None,
                     "vlm_cause_probs": pj, "vlm_margin": margin, "vlm_tiebreak": tb, "vlm_code_logits": None,
                     "vlm_fold": -1, "n_adapters": len(got), "vlm_src": row["vlm_src"], "filled": False, "fill_id": -1})
    if any(missing.values()):
        raise RuntimeError(f"vlm merge: rows of the plan without output per adapter {missing} - re-run the "
                           f"S4_vlm_a{{j}} steps (python src/s4v2_vlm.py --steps infer --adapter j)")
    return _typed(pd.DataFrame(rows, columns=OUT_COLS))


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("cand_id", "gt_idx", "fold", "vlm_fold", "n_adapters", "fill_id"):
        df[c] = df[c].astype(np.int64)
    for c in ("vlm_tiebreak", "filled"):
        df[c] = df[c].astype(bool)
    df["vlm_margin"] = df["vlm_margin"].astype(np.float64)
    for c in ("cause", "vlm_code_logits"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df[OUT_COLS]


def merge_oof() -> pd.DataFrame:
    v = S.p4("vlm")
    feat = _plain(V.load_df(S.FEAT["oof"]))
    feat = feat[feat["view"] == "orig"]
    head = S.ID_COLS + ["view", "domain", "label", "fold", "cause"]
    if v["mode"] == "retrain":
        parts = []
        for k in V.run_folds():
            if not oof_part_path(k).exists():
                raise FileNotFoundError(f"{oof_part_path(k)} missing - produced by step S4_vlm_train_f{k}")
            parts.append(V.load_df(oof_part_path(k)))
        p = pd.concat(parts, ignore_index=True)
        m = feat[head].merge(p[["key", "view", "source", "cand_id", "gt_idx", "vlm_cause_probs", "vlm_margin",
                                "vlm_tiebreak", "vlm_code_logits", "vlm_fold"]],
                             on=["key", "view", "source", "cand_id", "gt_idx"], how="inner")
        m["vlm_src"] = "v2_infer"
    else:
        o = V.load_df(V.inh("v1_stage4/oof_stage4_vlm_probs.parquet"))
        o = o[(o["mod"] == S.MOD) & (o["source"] == "gt")][["key", "gt_idx", "vlm_cause_probs", "vlm_margin",
                                                           "vlm_tiebreak", "vlm_code_logits", "vlm_fold"]]
        m = feat[feat["source"] == "gt"][head].merge(o, on=["key", "gt_idx"], how="inner")
        m["vlm_src"] = "v1_oof_leaky"
    m["n_adapters"], m["filled"], m["fill_id"] = 1, False, -1
    return _typed(m.reset_index(drop=True))


def merge_signature(v: dict) -> dict:
    """Identity of the inputs of the merge: the plan (which signs the plannable test rows, unchanged by S5_fill),
    the per-adapter part files, the OOF feature build and the mode. The inherited v1 caches are immutable."""
    parts = {str(j): S.stamp(part_path(j)) for j in v["test_adapters"]}
    if v["mode"] == "retrain":
        parts.update({f"oof{k}": S.stamp(oof_part_path(k)) for k in V.run_folds()})
    return {"plan": (V.read_json(S.PLAN_JSON).get("sig") if S.PLAN_JSON.exists() else None), "parts": parts,
            "feat_oof": S.feature_build("oof"), "mode": v["mode"], "test_adapters": v["test_adapters"],
            "smoke": bool(V.SMOKE)}


def step_merge(force: bool = False) -> dict:
    v = S.p4("vlm")
    sig = merge_signature(v)
    if not force and sig["plan"] is not None and sig["feat_oof"] is not None \
            and S.done_current("vlm_merge", sig, [S.VLM["test"], S.VLM["oof"]]):
        load_plan()                                          # still refuses a plan built from other feature rows
        print(f"[s4v2_vlm] merge: {S.VLM['test'].name} / oof are current (plan, adapter outputs and OOF features "
              f"unchanged; --force rewrites)", flush=True)
        return S.report_section("vlm")
    S.done_clear("vlm_merge")
    te, oo = merge_test(), merge_oof()
    V.save_df(te, S.VLM["test"])
    V.save_df(oo, S.VLM["oof"])
    rep = {"mode": v["mode"], "test_adapters": v["test_adapters"], "n_test_rows": int(len(te)),
           "test_vlm_src": {k: int(n) for k, n in te["vlm_src"].value_counts().items()},
           "test_by_domain": {k: int(n) for k, n in te["domain"].value_counts().items()},
           "n_oof_rows": int(len(oo)), "oof_vlm_src": {k: int(n) for k, n in oo["vlm_src"].value_counts().items()},
           "vlm_oof_leaky": v["mode"] == "reuse_v1", "infer": {}}
    for j in v["test_adapters"]:
        p = part_path(j).with_suffix(".json")
        if p.exists():
            rep["infer"][str(j)] = V.read_json(p)
    g = oo[(oo["source"] == "gt") & oo["cause"].notna()]
    if len(g):
        import stage4_clf as SC
        ids = S.cids()
        P = S.pmat(g["vlm_cause_probs"])
        y = np.array([ids.index(c) for c in g["cause"]])
        rep["oof_gt_metrics"] = SC.cls_metrics(P, y, ids)
    S.report_update("vlm", S.jclean(rep))
    S.done_write("vlm_merge", sig)
    print(f"[s4v2_vlm] merge: test {len(te)} rows {rep['test_vlm_src']} -> {S.VLM['test']}; oof {len(oo)} rows "
          f"{rep['oof_vlm_src']} -> {S.VLM['oof']}", flush=True)
    return rep


# ============================================================================= fill (S5_fill)
def _align(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Give `new` the columns / dtypes of the stored table `old` (extra columns of `new` are kept)."""
    new = new.copy()
    for c in old.columns:
        if c not in new.columns:
            new[c] = False if pd.api.types.is_bool_dtype(old[c]) else (
                np.nan if pd.api.types.is_numeric_dtype(old[c]) else None)
        if pd.api.types.is_bool_dtype(old[c]):
            new[c] = new[c].astype(object).where(new[c].notna(), False).astype(bool)
        elif pd.api.types.is_integer_dtype(old[c]):
            x = pd.to_numeric(new[c], errors="coerce")
            new[c] = x.astype(old[c].dtype) if x.notna().all() else x.astype(np.float64)
        elif pd.api.types.is_float_dtype(old[c]):
            new[c] = pd.to_numeric(new[c], errors="coerce").astype(np.float64)
    return new[list(old.columns) + [c for c in new.columns if c not in old.columns]]


def upsert(path, new: pd.DataFrame, write: bool = True) -> pd.DataFrame:
    """Replace-or-append `new` into the Stage-4 table at `path` by row identity ((key, view, source, cand_id,
    gt_idx), or (key, fill_id) for filled polygons): a row that already exists is REPLACED, never duplicated."""
    old = S.with_fill_cols(V.load_df(path))
    new = S.with_fill_cols(new)
    if new.empty:
        return old
    dup = len(new) - len(set(S.row_key(new)))
    if dup:
        raise ValueError(f"upsert into {path}: {dup} duplicated rows in the new block")
    nk = set(S.row_key(new))
    keep = old[[k not in nk for k in S.row_key(old)]]
    out = pd.concat([keep, _align(new, old)], ignore_index=True)
    for c in out.columns:                                    # an integer column the new block turned into float
        if c in old.columns and pd.api.types.is_integer_dtype(old[c]) and not pd.api.types.is_integer_dtype(out[c]) \
                and out[c].notna().all():
            out[c] = out[c].astype(old[c].dtype)
    if write:
        V.save_df(out, path)
    return out


def normalize_request(request: pd.DataFrame) -> pd.DataFrame:
    miss = [c for c in ("key", "view", "cand_id", "poly") if c not in request.columns]
    if miss:
        raise KeyError(f"fill request lacks columns {miss} (schema: {S.REQUEST_COLS})")
    r = request.copy().reset_index(drop=True)
    if "origin" not in r.columns:
        r["origin"] = "v2"
    if "variants" not in r.columns:
        r["variants"] = ""
    if "n_variants" not in r.columns:
        r["n_variants"] = 1
    r["cand_id"] = r["cand_id"].fillna(-1).astype(np.int64)
    r["n_variants"] = r["n_variants"].fillna(1).astype(np.int64)
    bad = [k for k in r["key"] if C.parse_key(k)[1] != S.MOD or C.parse_key(k)[0] != "test"]
    if bad:
        raise ValueError(f"fill request: {len(bad)} rows are not test IR keys, e.g. {bad[0]}")
    if (r["view"] != "orig").any():
        raise ValueError("fill request: test rows are always view 'orig'")
    r["_poly"] = [C.poly_to_json(F._quad(p)) if int(c) < 0 else "" for p, c in zip(r["poly"], r["cand_id"])]
    r = r.sort_values("n_variants", ascending=False, kind="stable").drop_duplicates(["key", "view", "cand_id", "_poly"])
    return r.reset_index(drop=True)


def fill(request: pd.DataFrame, runner=None, write: bool = True, force: bool = False,
         workers: int | None = None) -> pd.DataFrame:
    """S5_fill. `request`: key, view, cand_id (-1 = polygon without candidate), poly, origin, variants, n_variants.
    -> one row per (de-duplicated) request row: the request columns + fill_id, reason, reason_src, vlm_src,
    cause_probs, xm_e. `runner`: an object with set_adapter(j) / infer(recs, ctx, tag) / close() (default: the real
    model; tests pass a stub). write=False leaves the four test tables untouched."""
    import s4v2_clf as CL
    import s4v2_mbr as M
    v = S.p4("vlm")
    req = normalize_request(request)
    res_cols = S.REQUEST_COLS + ["fill_id", "reason", "reason_src", "vlm_src", "cause_probs", "xm_e"]
    if req.empty:
        out = pd.DataFrame(columns=res_cols)
        if write:
            V.save_df(out, S.FILL_RESULT)
        return out
    feat = S.with_fill_cols(V.load_df(S.FEAT["test"]))
    clf = S.with_fill_cols(V.load_df(S.CLF["test"]))
    vlm = S.with_fill_cols(V.load_df(S.VLM["test"]))
    # ---- fill ids of the polygons (stable across re-runs: an already filled polygon keeps its id)
    known = {(k, p): int(f) for k, p, f in zip(feat["key"], feat["poly"], feat["fill_id"]) if int(f) >= 0}
    nxt = max([int(f) for f in feat["fill_id"]] + [-1]) + 1
    fid = []
    for k, c, p in zip(req["key"], req["cand_id"], req["_poly"]):
        if int(c) >= 0:
            fid.append(-1)
        elif (k, p) in known:
            fid.append(known[(k, p)])
        else:
            known[(k, p)] = nxt
            fid.append(nxt)
            nxt += 1
    req["fill_id"] = np.array(fid, np.int64)
    req["source"], req["gt_idx"] = "cand", -1
    rk = S.row_key(req)
    # ---- (1) features + classifier: reuse the Stage-4 row, else build it
    f_idx = {k: i for i, k in enumerate(S.row_key(feat))}
    todo = req[[k not in f_idx for k in rk]]
    new_feat = F.build_fill_rows(todo.assign(poly=np.where(todo["cand_id"] < 0, todo["_poly"], todo["poly"])),
                                 "test", workers) if len(todo) else feat.iloc[0:0]
    new_feat = S.with_fill_cols(new_feat)
    new_feat["filled"] = True
    rows = pd.concat([feat.iloc[[f_idx[k] for k in rk if k in f_idx]], _align(new_feat, feat)], ignore_index=True)
    order = {k: i for i, k in enumerate(S.row_key(rows))}
    rows = rows.iloc[[order[k] for k in rk]].reset_index(drop=True).copy()      # .copy(): de-fragmented frame
    c_idx = {k: i for i, k in enumerate(S.row_key(clf))}
    need_clf = np.array([k not in c_idx for k in rk])
    pr = CL.predict_rows(rows[need_clf]) if need_clf.any() else None
    for c in ("clf_cause_probs", "clf_hgb", "clf_lr"):
        col = np.array([clf[c].iloc[c_idx[k]] if k in c_idx else None for k in rk], dtype=object)
        if pr is not None:
            col[need_clf] = pr[c].to_numpy()
        rows[c] = col
    # ---- (2) VLM: keep a real existing output, else run the adapters on the most-used rows (cap)
    v_idx = {k: i for i, k in enumerate(S.row_key(vlm))}
    rows["vlm_cause_probs"] = [vlm["vlm_cause_probs"].iloc[v_idx[k]] if k in v_idx else "{}" for k in rk]
    rows["vlm_src"] = [vlm["vlm_src"].iloc[v_idx[k]] if k in v_idx else "none" for k in rk]
    has = rows["vlm_src"].isin(S.VLM_REAL).to_numpy()
    cand_rows = np.flatnonzero(~has)
    nv = req["n_variants"].to_numpy()
    pick = cand_rows[np.argsort(-nv[cand_rows], kind="stable")][: int(v["fill_max_rows"])]
    new_vlm = pd.DataFrame(columns=OUT_COLS)
    if len(pick):
        own = runner is None
        runner = make_runner(False) if own else runner
        if not getattr(runner, "dry", False) and own:
            V.require_gpu_lock()
        sub = rows.iloc[pick].reset_index(drop=True)
        recs = records(sub)
        check_inputs(recs)
        ctx = build_ctx_v2(paired_keys(recs), "test")
        outs = []
        try:
            for j in v["test_adapters"]:
                base = S.S5_SCRATCH / "fill_dry" if getattr(runner, "dry", False) else S.S5_SCRATCH
                path = base / f"fill_vlm_a{int(j)}.parquet"
                outs.append(_part_index(run_cached(runner, j, recs, ctx, path, f"a{j}/fill", force)))
        finally:
            if own:
                runner.close()
        vr = []
        for i, k in zip(pick, S.row_key(sub)):
            got = [o[k] for o in outs if k in o]
            if len(got) != len(v["test_adapters"]):
                raise RuntimeError(f"fill: adapter output missing for {k}")
            pj, margin, tb = _mean_probs(got)
            rows.loc[i, "vlm_cause_probs"], rows.loc[i, "vlm_src"] = pj, "v2_infer"
            r = rows.iloc[i]
            vr.append({**{c: r[c] for c in S.ID_COLS + ["view", "domain", "label"]}, "fold": -1, "cause": None,
                       "vlm_cause_probs": pj, "vlm_margin": margin, "vlm_tiebreak": tb, "vlm_code_logits": None,
                       "vlm_fold": -1, "n_adapters": len(got), "vlm_src": "v2_infer", "filled": True,
                       "fill_id": int(r["fill_id"])})
        new_vlm = _typed(pd.DataFrame(vr, columns=OUT_COLS))
    # ---- (3) fusion + cross-modal term + MBR for ALL request rows
    rows["filled"] = True
    mbr = M.decide_rows(rows)
    out = req[S.REQUEST_COLS + ["fill_id"]].copy()
    out["poly"] = np.where(req["cand_id"] < 0, req["_poly"], req["poly"].astype(str))
    for c in ("reason", "reason_src", "vlm_src", "cause_probs"):
        out[c] = mbr[c].to_numpy()
    out["xm_e"] = mbr["xm_e"].to_numpy().astype(bool)
    # ---- (4) upsert into the four test tables
    if write:
        if len(new_feat):
            upsert(S.FEAT["test"], new_feat)
        new_clf = rows.loc[need_clf, [c for c in clf.columns if c in rows.columns]]
        if len(new_clf):
            upsert(S.CLF["test"], new_clf)
        if len(new_vlm):
            upsert(S.VLM["test"], new_vlm)
        upsert(S.MBR["test"], mbr)
        V.save_df(out[res_cols], S.FILL_RESULT)
    n_v = int((out["vlm_src"].isin(S.VLM_REAL)).sum())
    print(f"[s4v2_vlm] fill: {len(out)} request rows ({int((out['cand_id'] < 0).sum())} polygons without candidate, "
          f"{len(new_feat)} feature rows built), VLM on {len(pick)} (cap {v['fill_max_rows']}), with VLM output "
          f"{n_v}/{len(out)}, xm_e {int(out['xm_e'].sum())}", flush=True)
    return out[res_cols]


def step_fill(force: bool, dry: bool) -> dict:
    if not S.FILL_REQUEST.exists():
        raise FileNotFoundError(f"{S.FILL_REQUEST} missing - produced by step S5_plan "
                                f"(python src/s5v2_submit.py --steps plan)")
    req = pd.read_parquet(S.FILL_REQUEST)
    if not dry and len(req):
        V.require_gpu_lock()
    with V.timed(f"s4v2_vlm.fill{'.dry' if dry else ''}"):
        out = fill(req, runner=make_runner(True) if dry else None, write=not dry, force=force)
    rep = {"n_request": int(len(req)), "n_rows": int(len(out)), "n_polygons": int((out["cand_id"] < 0).sum()) if len(out) else 0,
           "vlm_src": {k: int(n) for k, n in out["vlm_src"].value_counts().items()} if len(out) else {},
           "reason_src": {k: int(n) for k, n in out["reason_src"].value_counts().items()} if len(out) else {},
           "fill_max_rows": int(S.p4("vlm")["fill_max_rows"]), "dry": bool(dry)}
    if dry:
        d = S.S5_SCRATCH / "fill_dry"
        V.save_df(out, d / "fill_result.parquet")
        print(f"[s4v2_vlm] DRY fill: nothing appended to the test tables; result -> {d / 'fill_result.parquet'}", flush=True)
    else:
        S.report_update("fill", S.jclean(rep))
    return rep


# ============================================================================= main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="plan", help="comma list of plan,train,infer,merge,fill")
    ap.add_argument("--adapter", type=int, default=None, help="infer: one adapter of vlm.test_adapters (default: all)")
    ap.add_argument("--fold", type=int, default=None, help="train: one strict fold (default: the folds of the run)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true", help="CPU dry run of infer / fill: prompts + images, no model")
    ap.add_argument("--limit", type=int, default=None, help="infer --dry: only the first N planned rows")
    args = ap.parse_args(argv)
    steps = [s for s in args.steps.split(",") if s]
    bad = [s for s in steps if s not in ("plan", "train", "infer", "merge", "fill")]
    if bad or not steps:
        raise SystemExit(f"--steps: unknown {bad} (plan, train, infer, merge, fill)")
    if args.limit and not args.dry:
        raise SystemExit("--limit is only allowed with --dry (a truncated real run would be merged as complete)")
    C.seed_everything(S.seed())
    v = S.p4("vlm")
    for step in ("plan", "train", "infer", "merge", "fill"):   # fixed order, whatever the order on the command line
        if step not in steps:
            continue
        if step == "plan":
            step_plan(args.force)
        elif step == "train":
            for k in ([args.fold] if args.fold is not None else V.run_folds()):
                step_train(int(k), args.force)
        elif step == "infer":
            for j in ([args.adapter] if args.adapter is not None else v["test_adapters"]):
                step_infer(int(j), args.force, args.dry, args.limit)
        elif step == "merge":
            step_merge(args.force)
        elif step == "fill":
            step_fill(args.force, args.dry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
