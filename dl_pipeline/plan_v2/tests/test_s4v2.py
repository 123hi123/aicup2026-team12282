# -*- coding: utf-8 -*-
"""CPU unit tests of the Stage-4 package (WP-F, SCHEMAS_V2.md sections 8 and 11): s4v2_common / s4v2_features /
s4v2_clf / s4v2_vlm / s4v2_mbr.

    python tests/test_s4v2.py      # or: python -m pytest -q tests/test_s4v2.py

Everything runs on a synthetic mini dataset in a temp AICUP_ROOT (10 train + 4 test images of a 3x4 module grid, a
synthetic sentence bank, hand-made Stage-2/3 tables and "inherited" v1 tables). The fake plan_v1 files are written
by a CHILD process (`--make-v1-fixture`): the parent's write guard forbids writing into plan_v1, exactly as in a
real run. No GPU, no model: the VLM is replaced by the CPU dry runner / a stub.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 640, 512
EW, EH = 1920, 1080
NC, NR = 4, 3
N_MOD = NC * NR
TRAIN = [f"tr_{i:03d}" for i in range(10)]
TEST = [f"te_{i:03d}" for i in range(4)]
PSEUDO = {"te_002", "te_003"}
HOT = (1, 4, 7, 10)                                      # hot modules of every train image
TEST_HOT = (2, 9)
HCIDS = [f"hotspot_{k}" for k in range(4)]
CCIDS = [f"crack_{k}" for k in range(3)]
PRIOR = {"hotspot_0": 0.45, "hotspot_1": 0.44, "hotspot_2": 0.07, "hotspot_3": 0.04,
         "crack_0": 0.5, "crack_1": 0.3, "crack_2": 0.2}


def key_of(split, mod, stem):
    return f"{split}/{mod}/image/{stem}.jpg"


def ir_boxes():
    return [(10 + c * 155, 8 + r * 165, 10 + c * 155 + 140, 8 + r * 165 + 150) for r in range(NR) for c in range(NC)]


def box_quad(b, sx=1.0, sy=1.0, d=0.0):
    x0, y0, x1, y1 = b
    return [[(x0 + d) * sx, (y0 + d) * sy], [(x1 - d) * sx, (y0 + d) * sy], [(x1 - d) * sx, (y1 - d) * sy],
            [(x0 + d) * sx, (y1 - d) * sy]]


def eo_has_crack(stem):
    return int(stem.split("_")[1]) % 2 == 0 if stem.startswith("tr_") else stem in ("te_001", "te_003")


def cause_of_module(stem, m):
    """Cause of hot module m: images WITH an EO crack never carry hotspot_1 (so P(e=1 | hotspot_1) is small)."""
    return HCIDS[((0, 3, 0, 2) if eo_has_crack(stem) else (1, 1, 2, 0))[m // 3]]


def sentence(cid, j=0):
    return f"推測為成因{cid}造成的異常第{j}句。"


def make_bank(cache: Path):
    """Synthetic sentence bank with the fields reasonbank.load_bank reads (3 train sentences per cluster + one hedge
    per label)."""
    cids = CCIDS + HCIDS
    clab = ["crack"] * 3 + ["hotspot"] * 4
    sents, labs, sclu = [], [], []
    for c, lab in zip(cids, clab):
        for j in range(3):
            sents.append(sentence(c, j))
            labs.append(lab)
            sclu.append(c)
    cands = list(sents) + ["推測為裂痕相關的一般性異常。", "推測為熱斑相關的一般性異常。"]
    cand_label = list(labs) + ["crack", "hotspot"]
    cand_kind = ["train"] * len(sents) + ["hedge", "hedge"]
    n, m = len(cands), len(sents)
    BS = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            if cand_label[i] != labs[j]:
                BS[i, j] = 0.50
            elif i >= m:
                BS[i, j] = 0.70
            elif i == j:
                BS[i, j] = 1.0
            elif sclu[i] == sclu[j]:
                BS[i, j] = 0.86 + 0.01 * ((i + j) % 3)
            else:
                BS[i, j] = 0.58 + 0.01 * ((i * 7 + j) % 5)
    S = np.zeros((n, len(cids)))
    S_loo = np.zeros((n, len(cids)))
    for k, c in enumerate(cids):
        mem = [j for j in range(m) if sclu[j] == c]
        srt = np.sort(BS[:, mem], axis=1)
        S[:, k], S_loo[:, k] = srt[:, -1], srt[:, -2]
    np.savez(cache / "sentence_bank.npz", sentences=np.array(sents), labels=np.array(labs),
             freq=np.array([3 - (j % 3) for j in range(m)], dtype=np.int64), sent_cluster=np.array(sclu),
             F=BS[:m], cluster_ids=np.array(cids), cluster_label=np.array(clab), candidates=np.array(cands),
             cand_label=np.array(cand_label), cand_kind=np.array(cand_kind),
             cand_src=np.array(["train"] * m + ["hedge", "hedge"]), BS=BS, S=S, S_loo=S_loo)
    clusters = {c: {"label": lab, "members": [sentence(c, j) for j in range(3)], "medoid": sentence(c, 0),
                    "robust_best": sentence(c, 0), "prior": PRIOR[c]} for c, lab in zip(cids, clab)}
    (cache / "sentence_bank.json").write_text(json.dumps({"clusters": clusters, "n_sentences": m},
                                                         ensure_ascii=False), encoding="utf-8")


def ir_scene(stem):
    """(gray uint8 HxW, mask bool) of one synthetic IR image."""
    rng = np.random.default_rng(int(stem.split("_")[1]) + (100 if stem.startswith("te_") else 0))
    g = np.zeros((H, W), np.float64)
    mask = np.zeros((H, W), bool)
    hot = HOT if stem.startswith("tr_") else TEST_HOT
    for mi, (x0, y0, x1, y1) in enumerate(ir_boxes()):
        mask[y0:y1, x0:x1] = True
        g[y0:y1, x0:x1] = 110.0 + 2.0 * (mi % 3) + rng.normal(0, 3.0, (y1 - y0, x1 - x0))
        if mi in hot:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            w = 20 + 12 * (mi % 4)
            g[cy - 18:cy + 18, cx - w:cx + w] = 228.0
    out = np.zeros((H, W), np.uint8)
    out[mask] = np.clip(np.rint(g[mask]), 16, 255).astype(np.uint8)
    return out, mask


def make_v1_fixture(root: Path):
    """shared_data + the fake READ-ONLY plan_v1 caches (child process; only numpy / cv2)."""
    import cv2
    cache = root / "plan_v1" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "s4v2_fixture.done").exists():
        return
    make_bank(cache)
    pal = {}
    for split, stems in (("train", TRAIN), ("test", TEST)):
        for mod in ("EO", "IR"):
            (root / "shared_data" / split / mod / "image").mkdir(parents=True, exist_ok=True)
            (cache / "masks" / split / mod).mkdir(parents=True, exist_ok=True)
        for sub in ("ir_gray", "ir_thermal_norm"):
            (cache / sub / split).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            g, mask = ir_scene(stem)
            cv2.imwrite(str(root / "shared_data" / split / "IR" / "image" / f"{stem}.jpg"), np.dstack([g, g, g]),
                        [cv2.IMWRITE_JPEG_QUALITY, 97])
            cv2.imwrite(str(cache / "ir_gray" / split / f"{stem}.png"), g)
            v = g[mask].astype(np.float64)
            q25, q50, q75 = np.percentile(v, [25, 50, 75])
            rise = np.clip(128.0 + 24.0 * (g.astype(np.float64) - q50) / max(q75 - q25, 1.0), 0, 255).astype(np.uint8)
            rise[~mask] = 0
            cv2.imwrite(str(cache / "ir_thermal_norm" / split / f"{stem}.png"), np.dstack([g, rise, g]))
            cv2.imwrite(str(cache / "masks" / split / "IR" / f"{stem}.png"), mask.astype(np.uint8) * 255)
            eo = np.zeros((EH, EW, 3), np.uint8)
            em = np.zeros((EH, EW), np.uint8)
            for (x0, y0, x1, y1) in ir_boxes():
                a, b, c, d = int(x0 * EW / W), int(y0 * EH / H), int(x1 * EW / W), int(y1 * EH / H)
                eo[b:d, a:c] = (90, 100, 110)
                em[b:d, a:c] = 255
            cv2.imwrite(str(root / "shared_data" / split / "EO" / "image" / f"{stem}.jpg"), eo)
            cv2.imwrite(str(cache / "masks" / split / "EO" / f"{stem}.png"), em)
            pal[key_of(split, "IR", stem)] = {"pseudo": stem in PSEUDO}
    (cache / "ir_palette_info.json").write_text(json.dumps(pal), encoding="utf-8")
    for mod in ("EO", "IR"):
        (root / "shared_data" / "train" / mod / "label").mkdir(parents=True, exist_ok=True)
    for stem in TRAIN:
        shapes = [{"label": "hotspot" if m in HOT else "solar_panel", "points": box_quad(b),
                   "reason": sentence(cause_of_module(stem, m), m % 3) if m in HOT else None}
                  for m, b in enumerate(ir_boxes())]
        (root / "shared_data" / "train" / "IR" / "label" / f"{stem}.json").write_text(
            json.dumps({"shapes": shapes}, ensure_ascii=False), encoding="utf-8")
        eshapes = [{"label": "crack" if (m == 0 and eo_has_crack(stem)) else "solar_panel",
                    "points": box_quad(b, EW / W, EH / H), "reason": sentence("crack_0") if m == 0 else None}
                   for m, b in enumerate(ir_boxes())]
        (root / "shared_data" / "train" / "EO" / "label" / f"{stem}.json").write_text(
            json.dumps({"shapes": eshapes}, ensure_ascii=False), encoding="utf-8")
    (cache / "s4v2_fixture.done").write_text("ok", encoding="utf-8")


if len(sys.argv) > 2 and sys.argv[1] == "--make-v1-fixture":     # child process (no v2common, no write guard)
    make_v1_fixture(Path(sys.argv[2]))
    sys.exit(0)

import _env  # noqa: E402

ROOT = _env.setup()
_r = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--make-v1-fixture", str(ROOT)],
                    capture_output=True, text=True)
if _r.returncode != 0:
    raise RuntimeError(f"v1 fixture child failed:\n{_r.stdout}\n{_r.stderr}")
os.environ["AICUP_GPU_LOCK_HELD"] = "1"                  # the stubbed "GPU" steps of this test hold no real lock

import v2common as V  # noqa: E402

import pandas as pd  # noqa: E402

import s4v2_common as S  # noqa: E402
import s4v2_features as F  # noqa: E402
import s4v2_clf as CL  # noqa: E402
import s4v2_mbr as M  # noqa: E402
import s4v2_vlm as VL  # noqa: E402
import thermal_v3 as T3  # noqa: E402

import stage4_common as S4  # noqa: E402
import stage4_mbr as SM  # noqa: E402
import stage4_vlm as SV  # noqa: E402

C = V.C
REF = {"hotspot_0": [199, 199], "hotspot_1": [2, 197], "hotspot_2": [0, 31], "hotspot_3": [17, 17]}


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


# ============================================================================= v2-side fixture (tables)
def _pj(d):
    return json.dumps(d)


def _cand_rows(split, stem, view, n=N_MOD, d=1.0):
    """Synthetic IR candidates of one (image, view): one per module (the agc view lacks the last module and uses
    other cand_ids, so any mixing of the two views is visible)."""
    key = key_of(split, "IR", stem)
    hot = HOT if split == "train" else TEST_HOT
    rows = []
    for m, b in enumerate(ir_boxes()[:n]):
        a = 0.7 if m in hot else 0.01
        r = {"key": key, "split": split, "mod": "IR", "stem": stem, "view": view,
             "domain": V.domain_of(key, view), "cand_id": m if view == "orig" else 100 + m,
             "fold": V.fold_of()[stem] if split == "train" else -1, "fold_src": "strict",
             "poly": C.poly_to_json(C.order_quad(np.array(box_quad(b, d=d)))), "f_vote": 1.0, "f_vote_fold": 1.0,
             "f_fold_frac": 1.0, "mask_frac": 1.0, "f_panel_seg": 0.9 - a, "f_panel_obb": 0.9 - a,
             "f_panel_obbg": 0.9 - a, "f_anom_seg": a, "f_anom_obb": a, "f_anom_obbg": a, "f_max_panel": 0.9,
             "f_max_anom": a, "_m": m}
        if split == "train":
            r.update(gt_idx=m, gt_iou=0.95, gt_label="hotspot" if m in HOT else "solar_panel",
                     gt_cause=cause_of_module(stem, m) if m in HOT else None)
        rows.append(r)
    return rows


def _eo_rows(split, stem):
    key = key_of(split, "EO", stem)
    rows = []
    for m, b in enumerate(ir_boxes()):
        r = {"key": key, "split": split, "mod": "EO", "stem": stem, "view": "orig", "domain": "EO", "cand_id": m,
             "fold": 0 if split == "train" else -1, "fold_src": "v1",
             "poly": C.poly_to_json(C.order_quad(np.array(box_quad(b, EW / W, EH / H, d=1.0)))), "f_vote": 1.0,
             "f_vote_fold": 1.0, "f_fold_frac": 1.0, "mask_frac": 1.0, "f_panel_seg": 0.9, "f_panel_obb": 0.9,
             "f_panel_obbg": 0.0, "f_anom_seg": 0.0, "f_anom_obb": 0.0, "f_anom_obbg": 0.0, "f_max_panel": 0.9,
             "f_max_anom": 0.0, "_m": m}
        if split == "train":
            r.update(gt_idx=m, gt_iou=0.95, gt_label="solar_panel", gt_cause=None)
        rows.append(r)
    return rows


def tables(kind):
    """(candidates, crop_cls_probs) of the synthetic run in the v2 schemas (only the columns Stage 4 reads)."""
    split, stems = ("train", TRAIN) if kind == "oof" else ("test", TEST)
    rng = np.random.default_rng(7 if kind == "oof" else 8)
    cand, crop = [], []
    for stem in stems:
        g, mask = ir_scene(stem)
        hot = HOT if split == "train" else TEST_HOT
        for view in (("orig", "agc") if split == "train" else ("orig",)):
            rows = _cand_rows(split, stem, view, N_MOD if view == "orig" else N_MOD - 1, 1.0 if view == "orig" else 2.0)
            f = T3.ir_module_features_v3(g, [C.poly_from_json(r["poly"]) for r in rows], mask)
            cand += rows
            srcs = [("cand", rows, f)]
            if split == "train":
                gq = [np.array(box_quad(b)) for b in ir_boxes()]
                srcs.append(("gt", [{**r, "_m": m} for m, r in enumerate(_cand_rows(split, stem, view, N_MOD, 0.0))],
                             T3.ir_module_features_v3(g, gq, mask)))
            for src, rr, ff in srcs:
                for i, r in enumerate(rr):
                    m = r["_m"]
                    is_hot = m in hot
                    cause = cause_of_module(stem, m) if split == "train" else HCIDS[m % 4]
                    cp = {c: (0.7 if c == cause else 0.1) for c in HCIDS} if is_hot else {c: 0.25 for c in HCIDS}
                    p = float(np.clip((0.9 if is_hot else 0.01) + rng.normal(0, 0.002), 0, 1))
                    row = {"key": r["key"], "split": split, "mod": "IR", "stem": stem, "source": src, "view": view,
                           "domain": r["domain"], "cand_id": r["cand_id"] if src == "cand" else -1,
                           "gt_idx": m if src == "gt" else -1, "p_anom": p, "p_anom_convnext": p, "p_anom_swin": p,
                           "p_vis": p, "p_tab": p, "p_anom_cal": p, "p_vis_cal": p, "p_tab_cal": p,
                           "cause_probs": _pj(cp), "tv_mode": "base", "tv_n_set": len(rr), "n_modules": N_MOD,
                           "ctx_fg_frac": 1.0, "ctx_g_mean_d": float(rng.normal()), "pl_heldout": False,
                           **{f"ctx_c{j}": float(rng.normal(0, 0.2)) for j in range(4)},
                           "oof_leaky_v1": False, "eo_rel_L": 0.0, "eo_rel_L_z": 0.0, "eo_rel_contrast": 0.0,
                           "eo_highlight_frac": 0.0}
                    row.update({f"emb_{j}": float(rng.normal()) for j in range(4)})
                    row.update({c: float(ff[c].iloc[i]) for c in ff.columns})
                    row["_cause_ix"] = HCIDS.index(cause) if is_hot else -1
                    crop.append(row)
        for r in _eo_rows(split, stem):
            cand.append(r)
            p = 0.9 if (r["_m"] == 0 and eo_has_crack(stem)) else 0.02
            crop.append({"key": r["key"], "split": split, "mod": "EO", "stem": stem, "source": "cand", "view": "orig",
                         "domain": "EO", "cand_id": r["cand_id"], "gt_idx": -1, "p_anom": p, "p_anom_cal": p,
                         "p_vis_cal": p, "p_tab_cal": p, "cause_probs": _pj({"crack_0": 0.6, "crack_1": 0.3, "crack_2": 0.1}),
                         "tv_mode": "base", "n_modules": 0, "eo_rel_L": float(r["_m"]), "eo_rel_L_z": float(r["_m"]) - 3.0,
                         "eo_rel_contrast": 0.1, "eo_highlight_frac": 0.01 * r["_m"], "pl_heldout": False,
                         "oof_leaky_v1": split == "train"})
    cand, crop = pd.DataFrame(cand).drop(columns=["_m"]), pd.DataFrame(crop)
    # separable causes for the classifier: usable (never dropped) features carry the cause of the hot modules
    ix = crop.pop("_cause_ix").fillna(-1).to_numpy()
    crop["ctx_g_mean_d"] = np.where(ix >= 0, ix * 3.0 + crop["ctx_g_mean_d"] * 0.2, crop["ctx_g_mean_d"])
    for j in range(4):
        crop[f"ctx_c{j}"] = crop[f"ctx_c{j}"] + 3.0 * (ix == j)
    for c in ("cand_id", "gt_idx"):
        crop[c] = crop[c].astype(np.int64)
    for c in crop.columns:                                # the real Stage-3 table stores its scores as float32
        if crop[c].dtype == np.float64:
            crop[c] = crop[c].astype(np.float32)
    crop["n_modules"] = crop["n_modules"].astype(np.int64)
    return cand, crop


_FX: dict = {}


def fixture():
    """Write the v2 tree of the synthetic run once: strict folds, thermal_v3 ECDF, Stage-2/3 tables, inherited v1
    tables, dummy adapters."""
    if _FX:
        return _FX
    V.write_json(V.folds_path(), {"fold_of": {s: i % 5 for i, s in enumerate(TRAIN)},
                                  "meta": {"segment_of": {s: f"G01_s{i:03d}" for i, s in enumerate(TRAIN)}}})
    V._folds_json.cache_clear()
    V.fold_of.cache_clear()
    V.bootstrap()
    oof_c, oof_p = tables("oof")
    te_c, te_p = tables("test")
    ref_df = oof_p[(oof_p["mod"] == "IR") & (oof_p["view"] == "orig")]
    ref = T3.build_reference(ref_df)
    V.write_json(T3.ecdf_path(), {"refs": {r: ref for r in T3.ECDF_REFS}, "cols": T3.ecdf_cols(),
                                  "score_cols": T3.score_cols(), "level_cols": T3.level_cols(),
                                  "fallback": {r: False for r in T3.ECDF_REFS}})
    for kind, c, p in (("oof", oof_c, oof_p), ("test", te_c, te_p)):
        ir = p["mod"] == "IR"
        for (dom, split), g in p[ir].groupby(["domain", "split"]):
            lv = T3.ecdf_levels(g, dom, split)
            for col in lv.columns:
                if col not in p.columns:
                    p[col] = np.float32(np.nan)
                p.loc[g.index, col] = lv[col].astype(np.float32)
        V.save_df(c, V.tbl(kind, "candidates"))
        V.save_df(p, V.tbl(kind, "crop_cls_probs"))
        eo_c, eo_p = c[c["mod"] == "EO"], p[p["mod"] == "EO"]
        V.save_df(eo_c.drop(columns=["view", "domain"]), V.INH / "v1_eo_det_oof" / f"{kind}_candidates.parquet")
        V.save_df(eo_p[["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "p_anom", "cause_probs"]],
                  V.INH / "v1_eo_cls_ckpts" / f"{kind}_crop_cls_probs.parquet")
        hi = eo_p[eo_p["p_anom"] > 0.5]
        mb = pd.DataFrame({"key": hi["key"], "split": hi["split"], "mod": "EO", "stem": hi["stem"], "source": "cand",
                           "cand_id": hi["cand_id"], "gt_idx": -1, "label": "crack", "clf_cause_probs": hi["cause_probs"],
                           "vlm_cause_probs": hi["cause_probs"], "cause_probs": hi["cause_probs"],
                           "reason": sentence("crack_0"), "exp_score": 0.9, "argmax_cause": "crack_0"})
        V.save_df(mb, V.INH / "v1_stage4" / f"{kind}_reason_mbr.parquet")
    # v1 OOF VLM rows of the IR GT hotspots (leaky v1 folds) + one EO row that must be ignored
    rows = [{"key": key_of("train", "IR", s), "split": "train", "mod": "IR", "stem": s, "source": "gt", "cand_id": -1,
             "gt_idx": m, "label": "hotspot", "fold": 0, "cause": cause_of_module(s, m),
             "vlm_cause_probs": _pj({c: (0.85 if c == cause_of_module(s, m) else 0.05) for c in HCIDS}),
             "vlm_margin": 0.8, "vlm_tiebreak": False, "vlm_code_logits": "[0, 0, 0, 0]", "vlm_fold": 0}
            for s in TRAIN for m in HOT]
    rows.append({**rows[0], "key": key_of("train", "EO", TRAIN[0]), "mod": "EO", "label": "crack"})
    V.save_df(pd.DataFrame(rows), V.INH / "v1_stage4" / "oof_stage4_vlm_probs.parquet")
    # v1 test VLM cache: te_000 module 2 (near-identical box: IoU > 0.9) and the SAME box under key te_001 ... no:
    # under te_001 only a far box, so a reuse across keys would be visible
    b = ir_boxes()
    v1f = pd.DataFrame([
        {"key": key_of("test", "IR", "te_000"), "split": "test", "mod": "IR", "stem": "te_000", "source": "cand",
         "cand_id": 77, "gt_idx": -1, "poly": C.poly_to_json(np.array(box_quad(b[2], d=0.5)))},
        {"key": key_of("test", "IR", "te_001"), "split": "test", "mod": "IR", "stem": "te_001", "source": "cand",
         "cand_id": 78, "gt_idx": -1, "poly": C.poly_to_json(np.array(box_quad(b[2], d=30.0)))}])
    V.save_df(v1f, V.INH / "v1_stage4" / "test_stage4_features.parquet")
    for j in (0, 1):
        c = v1f.drop(columns=["poly"]).copy()
        c["label"], c["fold"], c["cause"] = "hotspot", -1, None
        c["vlm_cause_probs"] = _pj({"hotspot_0": 0.1, "hotspot_1": 0.2, "hotspot_2": 0.6 + 0.1 * j, "hotspot_3": 0.1 - 0.1 * j})
        c["vlm_margin"], c["vlm_tiebreak"], c["vlm_code_logits"], c["vlm_fold"] = 0.4, False, "[0]", j
        V.save_df(c, V.INH / "v1_stage4" / "vlm_scratch" / f"vlm_fold{j}_test.parquet")
        d = V.INH / "v1_stage4" / "vlm_reason" / f"fold{j}" / "adapter"
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
    F.load_upstream.cache_clear()
    _FX.update(oof=(oof_c, oof_p), test=(te_c, te_p))
    return _FX


class StubRunner:
    """VLM stand-in without images: a fixed peaked distribution (records are still validated by the caller)."""
    dry = True

    def __init__(self, peak="hotspot_1"):
        self.peak, self.calls, self.last = peak, [], {}

    def set_adapter(self, j):
        self.calls.append(("adapter", int(j)))

    def infer(self, recs, ctx, tag):
        self.calls.append(("infer", len(recs)))
        return [{"vlm_cause_probs": S.pjson({c: (0.7 if c == self.peak else 0.1) for c in S.cids()}),
                 "vlm_margin": 0.6, "vlm_tiebreak": False, "vlm_code_logits": "[0, 0, 0, 0]"} for _ in recs]

    def close(self):
        self.calls.append(("close", 0))


# ============================================================================= unit tests
def test_p4_and_paths():
    mb, cl, vl = S.p4("mbr"), S.p4("clf"), S.p4("vlm")
    assert all(k in mb for k in ("lambdas", "cw_betas", "blend", "criterion", "sub_frac", "sub_draws", "pool"))
    assert all(k in cl for k in ("hgb", "lr_C", "eps", "min_class_hgb", "drop_features", "twin_weight", "cand_weight"))
    assert all(k in vl for k in ("crop_px", "full_px", "paired_px", "crop_margin", "workers", "attn", "mode",
                                 "test_adapters", "infer_budget_h", "s_per_row", "reuse_iou", "fill_max_rows"))
    assert mb["cw_betas"] == V.cfg()["stage4"]["mbr"]["cw_betas"] and vl["paired_px"] == vl["full_px"]
    assert vl["tiebreak_margin"] == 0.0                   # pinned in v2.yaml (v1 smoke default would re-score rows)
    assert set(S.p4("pool")) >= {"t_det", "t_p_anom", "rank_max"} and S.p4("xmodal")["w_e0"] == 0.0
    S.p4("mbr")["lambdas"].append(9.0)                    # p4 returns private copies
    assert 9.0 not in S.p4("mbr")["lambdas"]
    raises(KeyError, S.p4, "nope")
    assert S4.CKPT_DIR == V.CKPT / "vlm_reason_v2" == S.CKPT_DIR
    assert S4.clf_path("IR", 3) == S.clf_path(3) and S4.vlm_dir(2) == V.CKPT / "vlm_reason_v2" / "fold2"
    assert not (V.CKPT / "vlm_reason").exists()           # the empty dir of the v1 import is removed
    assert S.cids() == HCIDS and abs(S.prior_vec().sum() - 1.0) < 1e-9
    assert S.FEAT["test"] == V.TEST / "stage4_features.parquet" and S.MBR["oof"] == V.OOF / "reason_mbr.parquet"
    assert S.cause_of(sentence("hotspot_2", 1)) == "hotspot_2" and S.cause_of("沒有這句話") is None
    assert S.cause_of(sentence("crack_1")) is None        # another label
    assert S.fuse_v2 is M.fuse_v2 and S.pool_mask is F.pool_mask and S.fill is VL.fill   # lazy re-exports


def test_smoke_config():
    """A smoke process (own interpreter: AICUP_SMOKE is read at import) writes under plan_v2_smoke and gets the
    smoke VLM budget, without the v1 smoke tie-break re-scoring."""
    code = ("import json, s4v2_common as S, stage4_common as S4\n"
            "v, m = S.p4('vlm'), S.p4('mbr')\n"
            "print(json.dumps({'smoke': V.SMOKE, 'ckpt': str(S.CKPT_DIR), 'v1ckpt': str(S4.CKPT_DIR), 'v2': str(V.V2),"
            " 'adapters': v['test_adapters'], 'budget': v['infer_budget_h'], 'fill': v['fill_max_rows'],"
            " 'tb': v['tiebreak_margin'], 'mode': v['mode'], 'sub_draws': m['sub_draws'],"
            " 'feat': str(S.FEAT['test']), 'old': (V.CKPT / 'vlm_reason').exists()}))\n")
    r = _env.run_py(code, env={"AICUP_SMOKE": "1"}, root=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["smoke"] is True and d["v2"].endswith("plan_v2_smoke") and d["ckpt"] == d["v1ckpt"]
    assert d["ckpt"].endswith("plan_v2_smoke/checkpoints/vlm_reason_v2") and d["old"] is False
    assert d["feat"].endswith("plan_v2_smoke/test_preds/stage4_features.parquet")
    sm = V.cfg()["smoke"]["stage4"]["vlm"]
    assert d["adapters"] == sm["test_adapters"] and d["budget"] == sm["infer_budget_h"] and d["fill"] == sm["fill_max_rows"]
    assert d["tb"] == 0.0 and d["mode"] == "reuse_v1" and d["sub_draws"] == 4


def test_fuse_v2_equals_v1_without_evidence():
    rng = np.random.default_rng(0)
    n, K = 50, 4
    Pc = rng.dirichlet(np.ones(K), n)
    Pv = rng.dirichlet(np.ones(K), n)
    Pv[::3] = np.nan                                      # rows without a VLM output
    prior = S.prior_vec()
    L1, L0 = M.xm_logs(M.xmodal_from_counts(REF, 1.0), 4.0)
    a, b, g, ac, gc = 0.8, 0.3, 0.9, 1.1, 0.7
    ref = SM.fuse(Pc, Pv, prior, a, b, g, ac, gc)
    out = M.fuse_v2(Pc, Pv, prior, np.zeros(n, bool), a, b, g, ac, gc, L1, L0, 0.5, 0.0)
    assert np.array_equal(out, ref)
    # e = 1 everywhere but zero weight -> still v1
    assert np.array_equal(M.fuse_v2(Pc, Pv, prior, np.ones(n, bool), a, b, g, ac, gc, L1, L0, 0.0, 0.0), ref)
    # w_e0 > 0 moves the e = 0 rows only
    e = np.arange(n) % 2 == 0
    o2 = M.fuse_v2(Pc, Pv, prior, e, a, b, g, ac, gc, L1, L0, 0.0, 0.7)
    assert np.array_equal(o2[e], ref[e]) and not np.allclose(o2[~e], ref[~e])
    assert np.allclose(o2.sum(1), 1.0)
    post, pre = M.fuse_v2(Pc, None, prior, e, a, b, g, ac, gc, L1, L0, 0.5, 0.0, return_pre=True)
    assert np.array_equal(pre, SM.fuse(Pc, np.full_like(Pc, np.nan), prior, a, b, g, ac, gc))
    raises(ValueError, M.fuse_v2, Pc, Pv, prior, np.zeros(3, bool), a, b, g, ac, gc, L1, L0, 0.5, 0.0)


def test_fuse_v2_cross_modal_flip():
    tab = M.xmodal_from_counts(REF, 1.0)
    assert tab["counts"]["hotspot_1"] == [2, 197]
    assert abs(tab["P_e1"]["hotspot_0"] - 200 / 201) < 1e-12 and abs(tab["P_e1"]["hotspot_1"] - 3 / 199) < 1e-12
    L1, L0 = M.xm_logs(tab, 4.0)
    assert L1[1] == -4.0 and abs(L1[2] - np.log(1 / 33)) < 1e-12 and (L1 <= 0).all() and (L0 <= 0).all()
    assert L0[0] == -4.0                                  # log P(e=0 | hotspot_0) = log(1/201) is clipped
    prior = np.full(4, 0.25)
    for Pc in (np.array([[0.2, 0.6, 0.1, 0.1]]), np.array([[0.1, 0.6, 0.05, 0.25]])):
        base = M.fuse_v2(Pc, None, prior, [False], 1.0, 0.0, 0.0, 1.0, 0.0, L1, L0, 1.0, 0.0)
        assert int(base.argmax()) == 1 and abs(base[0, 1] - 0.6) < 2e-3
        full = M.fuse_v2(Pc, None, prior, [True], 1.0, 0.0, 0.0, 1.0, 0.0, L1, L0, 1.0, 0.0)
        assert S.cids()[int(full.argmax())] in ("hotspot_0", "hotspot_3")
        half = M.fuse_v2(Pc, None, prior, [True], 1.0, 0.0, 0.0, 1.0, 0.0, L1, L0, 0.5, 0.0)
        assert full[0, 1] < half[0, 1] < base[0, 1]       # default w_e1 = 0.5: tempered, strictly decreasing
        ratio = (half[0, 1] / half[0, 0]) / (base[0, 1] / base[0, 0])
        assert abs(ratio - np.exp(0.5 * (L1[1] - L1[0]))) < 1e-9
    # one-directional default: e = 0 with w_e0 = 0 never touches hotspot_0
    z = M.fuse_v2(np.array([[0.6, 0.2, 0.1, 0.1]]), None, prior, [False], 1.0, 0.0, 0.0, 1.0, 0.0, L1, L0, 0.5, 0.0)
    assert int(z.argmax()) == 0
    raises(ValueError, M.xmodal_from_counts, {"hotspot_0": [5, 3]}, 1.0)


def test_xmodal_table_crossfit():
    rows = []
    for k in range(5):
        rows += [{"cause": "hotspot_0", "fold": k, "xm_e": True}] * (k + 1)
        rows += [{"cause": "hotspot_1", "fold": k, "xm_e": False}] * 3
    rows += [{"cause": "hotspot_1", "fold": 2, "xm_e": True}] * 4      # the only hotspot_1 & e=1 objects: fold 2
    rows += [{"cause": None, "fold": 0, "xm_e": True}, {"cause": "crack_0", "fold": 0, "xm_e": True}]
    t = M.xmodal_table(pd.DataFrame(rows), 1.0)
    assert t["counts"] == {"hotspot_0": [15, 15], "hotspot_1": [4, 19], "hotspot_2": [0, 0], "hotspot_3": [0, 0]}
    assert t["P_e1"]["hotspot_2"] == 0.5 and abs(t["P_e1"]["hotspot_1"] - 5 / 21) < 1e-12
    assert set(t["by_fold"]) == {"0", "1", "2", "3", "4"}
    f2 = t["by_fold"]["2"]
    assert f2["counts"]["hotspot_1"] == [0, 12] and f2["counts"]["hotspot_0"] == [12, 12]   # fold 2 excluded
    assert abs(f2["P_e1"]["hotspot_1"] - 1 / 14) < 1e-12
    assert t["by_fold"]["0"]["counts"]["hotspot_1"] == [4, 16] and t["by_fold"]["0"]["counts"]["hotspot_0"] == [14, 14]
    for k in range(5):                                    # every fold table + its own fold = the full table
        own = pd.DataFrame(rows)
        own = own[(own["fold"] == k) & own["cause"].isin(S.cids())]
        for c in S.cids():
            n1 = int((own["xm_e"] & (own["cause"] == c)).sum())
            n = int((own["cause"] == c).sum())
            assert [a + b for a, b in zip(t["by_fold"][str(k)]["counts"][c], [n1, n])] == t["counts"][c]
    raises(KeyError, M.xmodal_table, pd.DataFrame({"cause": ["hotspot_0"]}), 1.0)


def test_pool_mask_truth_table():
    cfg = {"t_det": 0.15, "t_p_anom": 0.03, "rank_max": 3}
    rows = []
    for i in range(8):                                    # 8 candidates of one image: v3_score descending with i
        rows.append({"key": "k", "view": "orig", "cand_id": i, "f_anom_seg": 0.0, "f_anom_obb": 0.0,
                     "f_anom_obbg": 0.0, "f_max_anom": 0.0, "p_anom": 0.0, "v3_score": 1.0 - 0.1 * i})
    df = pd.DataFrame(rows)
    df.loc[5, "f_anom_obbg"] = 0.15                       # det only (>= is inclusive)
    df.loc[6, "p_anom"] = 0.03                            # cls only
    df.loc[1, ["f_max_anom", "p_anom"]] = [0.5, 0.5]      # det + cls + rank
    df.loc[7, "f_anom_seg"] = 0.149                       # below every threshold
    r = F.pool_reasons(df, cfg)
    assert list(r) == ["rank", "det+cls+rank", "rank", "", "", "det", "cls", ""]
    assert list(F.pool_mask(df, cfg)) == [True, True, True, False, False, True, True, False]
    # ranks are per (key, view): the same scores in another view / key get their own top 3
    d2 = pd.concat([df, df.assign(view="agc"), df.assign(key="k2")], ignore_index=True)
    assert int(F.pool_mask(d2, cfg).sum()) == 15
    # NaN scores are never ranked; missing optional columns never fire
    d3 = df.assign(v3_score=np.nan)
    assert list(F.pool_reasons(d3, cfg)) == ["", "det+cls", "", "", "", "det", "cls", ""]
    assert not F.pool_mask(df[["key", "view", "cand_id"]], cfg).any()
    assert list(F.v3_rank(df)) == [1, 2, 3, 4, 5, 6, 7, 8]
    pr = F.vlm_priority(df.assign(u3=0.99, v3_d95_n=[1, 1, 0.1, 1, 1, 1, 1, 1], p_anom_cal=0.2, p_vis_cal=0.1), cfg)
    assert list(np.round(pr, 3)) == [0.99, 0.99, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]


def test_image_context_views_independent():
    fx = fixture()
    cand, crop = fx["oof"]
    key = key_of("train", "IR", TRAIN[0])
    q = C.poly_from_json(cand[(cand["key"] == key) & (cand["view"] == "orig")]["poly"].iloc[0])
    area = C.poly_area(q)
    ek = key_of("train", "EO", TRAIN[0])
    ks = {key, ek}
    both_o = F.context_from(cand, crop, "orig", ks)
    both_a = F.context_from(cand, crop, "agc", ks)
    only_o = F.context_from(cand[cand["view"] == "orig"], crop[crop["view"] == "orig"], "orig", ks)
    only_a = F.context_from(cand[(cand["view"] == "agc") | (cand["mod"] == "EO")],
                            crop[(crop["view"] == "agc") | (crop["mod"] == "EO")], "agc", ks)
    fo, fa = both_o.image_feats(key, q, area), both_a.image_feats(key, q, area)
    assert fo["i_n_mod"] == N_MOD == only_o.image_feats(key, q, area)["i_n_mod"]        # agc rows change nothing
    assert fa["i_n_mod"] == N_MOD - 1 == only_a.image_feats(key, q, area)["i_n_mod"]    # and vice versa
    assert fo == only_o.image_feats(key, q, area) and fa == only_a.image_feats(key, q, area)
    assert sorted(both_o.by_key[key]["cand_id"]) == list(range(N_MOD))
    assert sorted(both_a.by_key[key]["cand_id"]) == [100 + m for m in range(N_MOD - 1)]
    # the paired EO image is the same in both views
    pa, pb = both_o.paired_feats(key, N_MOD), both_a.paired_feats(key, N_MOD)
    assert pa == pb and pa["pair_n_mod"] == N_MOD and abs(pa["pair_max_p"] - 0.9) < 1e-6 and pa["pair_n_anom"] == 1.0
    assert abs(pa["pair_eo_absz_max"] - 8.0) < 1e-6 and abs(pa["pair_eo_highlight_max"] - 0.11) < 1e-6
    assert ek in both_o.by_key and ek in both_a.by_key
    # a table that really holds two rows per (key, cand_id) inside one view is refused, never multiplied silently
    dup = pd.concat([cand, cand[(cand["key"] == key) & (cand["view"] == "orig")]], ignore_index=True)
    raises(ValueError, F.context_from, dup, crop, "orig", {key})
    raises(ValueError, F.context_from, cand, crop, "both", {key})
    # the public entry point reads the run's tables
    ic = F.image_context("orig", "oof", {key})
    assert ic.image_feats(key, q, area) == fo


def _vp_row(**over):
    r = {"key": key_of("test", "IR", "te_000"), "split": "test", "mod": "IR", "stem": "te_000", "source": "cand",
         "cand_id": 2, "gt_idx": -1, "view": "orig", "domain": "IR_gray", "label": "hotspot", "cause": None, "fold": -1,
         "poly": C.poly_to_json(np.array(box_quad(ir_boxes()[2]))), "filled": False, "fill_id": -1}
    vp = {"n_mod_text": 65.0, "i_n_mod": 65.0, "g_rel_area": 0.955, "g_aspect": 1.68, "g_cx": 0.85, "g_cy": 0.37,
          "g_log_area": 7.66, "v2_dself": 72.5, "v2_zknn": 0.806, "v2_zglob": 0.737, "v2_sat_frac": 0.0046,
          "low_res_flag": 1.0, "geo_hot_area_frac": 0.0086, "geo_axis_ratio": 0.3, "geo_through_long": 0.9,
          "geo_through_short": 0.2, "geo_n_blobs_norm": 0.2, "t_base": 0.157, "t_hot_cells": 4.0, "x_ir_pseudo": 1.0,
          "pair_max_p": 0.0079, "pair_n_mod": 130.0, "pair_eo_absz_max": 16.44, "pair_eo_highlight_max": 0.391}
    vp.update(over)
    r.update({f"vp_{k}": v for k, v in vp.items()})
    return r


def test_prompts():
    assert set(f"vp_{c}" for c in F.VP_COLS) <= set(_vp_row())
    codes = SV.codes_for("hotspot")
    lo = VL.records(pd.DataFrame([_vp_row()]))[0]
    hi = VL.records(pd.DataFrame([_vp_row(low_res_flag=0.0)]))[0]
    assert not any(k.startswith("vp_") for k in lo) and lo["v2_dself"] == 72.5 and lo["n_mod_text"] == 65
    assert isinstance(lo["n_mod_text"], int) and type(lo["g_cx"]) is float      # v1 _pos_word needs python floats
    # ---- v1 prompt, unchanged, on the stripped vp_* dict: low-res branch + both module-count statements
    assert SV.prompt_text is VL.V1_PROMPT_TEXT              # reuse_v1 mode: nothing is monkey-patched
    t1 = VL.prompt_of(lo)
    assert "low_res_flag=1" in t1 and "短邊不足 40 像素" in t1 and "熱斑條狀延伸度" not in t1
    assert "影像中偵測到約 65 片太陽能模組" in t1 and "共約 130 片模組" in t1
    assert "位於畫面中間右側" in t1 and "偽彩色" in t1 and "Δ_self 72 灰階" in t1 and "+0.16 倍 IQR" in t1
    assert "未偵測到明顯裂痕（最高異常機率 0.01）" in t1
    t0 = VL.prompt_of(hi)
    assert "low_res_flag=0" in t0 and "熱斑條狀延伸度（沿模組長邊貫穿比例）90%" in t0 and "沿長邊條狀貫穿" in t0
    # the text equals what the v1 Builder computes for the same record and context
    r = dict(lo)
    r["pair_n_anom_text"], r["pair_max_p_text"] = 0, float(lo["pair_max_p"])
    assert t1 == VL.V1_PROMPT_TEXT(r, codes)
    ctx = {key_of("test", "EO", "te_000"): {"anoms": [(np.zeros((4, 2)), 0.9), (np.ones((4, 2)), 0.8)], "mods": []}}
    assert "偵測到 2 個疑似裂痕模組" in VL.prompt_of(lo, ctx)
    # ---- prompt_text_v2 (retrain mode): no module count, no low_res narrative, hot-area share always described
    for rec in (lo, hi):
        rr = dict(rec)
        rr["pair_n_anom_text"], rr["pair_max_p_text"] = 2, 0.9
        t2 = VL.prompt_text_v2(rr, codes)
        assert "片太陽能模組" not in t2 and "low_res_flag" not in t2 and "片模組" not in t2 and "低解析度" not in t2
        assert "熱區佔模組 1%" in t2 and "偵測到 2 個疑似裂痕模組（最高異常機率 0.90）；可見光" in t2
        assert t2.splitlines()[:4] == VL.V1_PROMPT_TEXT({**rr}, codes).splitlines()[:4]     # same header
        assert t2.splitlines()[-6:] == VL.V1_PROMPT_TEXT({**rr}, codes).splitlines()[-6:]   # same code list + ask
    assert "熱斑條狀延伸度" in VL.prompt_text_v2({**hi, "pair_n_anom_text": 0, "pair_max_p_text": 0.1}, codes)
    assert "熱斑條狀延伸度" not in VL.prompt_text_v2({**lo, "pair_n_anom_text": 0, "pair_max_p_text": 0.1}, codes)
    VL.apply_prompt_mode("retrain")
    try:
        assert SV.prompt_text is VL.prompt_text_v2 and "片太陽能模組" not in VL.prompt_of(lo)
    finally:
        VL.apply_prompt_mode("reuse_v1")
    assert SV.prompt_text is VL.V1_PROMPT_TEXT
    # records refuse rows without prompt inputs (agc view / NaN) instead of building a wrong prompt
    raises(ValueError, VL.records, pd.DataFrame([_vp_row(v2_dself=np.nan)]))
    raises(ValueError, VL.records, pd.DataFrame([{**_vp_row(), "view": "agc"}]))
    raises(KeyError, VL.records, pd.DataFrame([_vp_row()]).drop(columns=["vp_t_base"]))
    assert VL.row_sig(lo) != VL.row_sig(hi) and VL.row_sig(lo) == VL.row_sig(dict(lo))


def test_budget_planner():
    v = {"infer_budget_h": 0.01, "s_per_row": 0.5, "test_adapters": [0, 1], "reuse_iou": 0.9}
    assert VL.budget_rows(v) == 36                        # 36 s / (0.5 s * 2 adapters)
    assert VL.budget_rows({**v, "test_adapters": [0]}) == 72 and VL.budget_rows({**v, "infer_budget_h": 0.0}) == 0
    rng = np.random.default_rng(3)
    n = 100
    q = C.poly_to_json(np.array(box_quad(ir_boxes()[0])))
    feat = pd.DataFrame({"key": [f"test/IR/image/t{i % 7}.jpg" for i in range(n)], "view": "orig",
                         "cand_id": np.arange(n), "domain": np.where(np.arange(n) % 2, "IR_pseudo", "IR_gray"),
                         "vlm_priority": rng.random(n), "poly": q})
    none = pd.DataFrame(columns=["key", "cand_id", "poly"])
    plan = VL.plan_rows(feat, none, v)
    assert list(plan.columns) == VL.PLAN_COLS and len(plan) == n
    inf = plan[plan["vlm_src"] == "v2_infer"]
    rest = plan[plan["vlm_src"] == "none"]
    assert len(inf) == 36 and len(rest) == 64 and (plan["vlm_src"] != "v1_cache").all()
    assert inf["vlm_priority"].min() >= rest["vlm_priority"].max()          # the highest priorities are kept
    assert sorted(inf["order"]) == list(range(36)) and plan.loc[plan["order"] == 0, "vlm_priority"].iloc[0] == \
        plan["vlm_priority"].max()
    big = VL.plan_rows(feat, none, {**v, "infer_budget_h": 10.0})
    assert (big["vlm_src"] == "v2_infer").all()
    zero = VL.plan_rows(feat, none, {**v, "infer_budget_h": 0.0})
    assert (zero["vlm_src"] == "none").all()
    # cached rows do not consume the budget
    v1 = pd.DataFrame({"key": ["test/IR/image/t0.jpg"], "cand_id": [5], "poly": [q]})
    p2 = VL.plan_rows(feat, v1, v)
    n_c = int((p2["vlm_src"] == "v1_cache").sum())
    assert n_c == int((feat["key"] == "test/IR/image/t0.jpg").sum()) and int((p2["vlm_src"] == "v2_infer").sum()) == 36
    assert (p2.loc[p2["vlm_src"] == "v1_cache", "order"] == -1).all()


def test_cache_reuse_same_key_only():
    b = ir_boxes()
    rows = pd.DataFrame({"key": ["kA", "kA", "kB", "kC"],
                         "poly": [C.poly_to_json(np.array(box_quad(b[0]))), C.poly_to_json(np.array(box_quad(b[1]))),
                                  C.poly_to_json(np.array(box_quad(b[0]))), C.poly_to_json(np.array(box_quad(b[0])))]})
    v1 = pd.DataFrame({"key": ["kA", "kA", "kB"], "cand_id": [11, 12, 13],
                       "poly": [C.poly_to_json(np.array(box_quad(b[0], d=1.0))),       # IoU ~0.97 with kA row 0
                                C.poly_to_json(np.array(box_quad(b[1], d=8.0))),       # IoU ~0.79 with kA row 1
                                C.poly_to_json(np.array(box_quad(b[5])))]})            # kB: far away
    m = VL.match_cache(rows, v1, 0.9)
    assert list(m["v1_cand_id"]) == [11, -1, -1, -1]
    assert m["v1_iou"].iloc[0] > 0.9 and 0.5 < m["v1_iou"].iloc[1] < 0.9 and m["v1_iou"].iloc[2] == 0.0
    assert m["v1_iou"].iloc[3] == 0.0                     # kC has the identical box of kA's cache row: other key
    assert list(VL.match_cache(rows, v1, 0.75)["v1_cand_id"]) == [11, 12, -1, -1]
    assert (VL.match_cache(rows, v1.iloc[0:0], 0.9)["v1_cand_id"] == -1).all()


def test_upsert_replaces():
    p = V.SCRATCH / "t_upsert" / "tbl.parquet"
    old = pd.DataFrame({"key": ["a", "a", "b"], "view": "orig", "source": "cand", "cand_id": [1, 2, 1],
                        "gt_idx": -1, "x": np.array([1.0, 2.0, 3.0], np.float32), "n": [1, 2, 3],
                        "filled": False, "fill_id": -1})
    V.save_df(old, p)
    new = pd.DataFrame({"key": ["a", "c", "c"], "view": "orig", "source": "cand", "cand_id": [2, -1, -1], "gt_idx": -1,
                        "x": [20.0, 30.0, 40.0], "filled": True, "fill_id": [-1, 0, 1], "extra": ["u", "v", "w"]})
    out = VL.upsert(p, new)
    assert len(out) == 5 and len(set(S.row_key(out))) == 5
    assert float(out[(out["key"] == "a") & (out["cand_id"] == 2)]["x"].iloc[0]) == 20.0      # replaced, not doubled
    assert bool(out[(out["key"] == "a") & (out["cand_id"] == 2)]["filled"].iloc[0]) is True
    assert out["fill_id"].dtype == np.int64 and out["filled"].dtype == bool
    again = VL.upsert(p, new)                             # idempotent
    assert len(again) == 5 and list(again["fill_id"]) == list(out["fill_id"])
    raises(ValueError, VL.upsert, p, pd.concat([new, new], ignore_index=True))
    assert len(VL.upsert(p, new.iloc[0:0])) == 5


# ============================================================================= integration (CPU, stubbed VLM)
_RUN: dict = {}


def pipeline():
    """features -> clf -> plan -> (dry infer) -> infer with a stub -> merge -> mbr on the synthetic run."""
    if _RUN:
        return _RUN
    fixture()
    assert F.main(["--workers", "1"]) == 0
    assert CL.main(["--skip-ablations"]) == 0
    assert VL.main(["--steps", "plan"]) == 0
    assert VL.main(["--steps", "infer", "--dry", "--limit", "3"]) == 0     # v1 Builder: images + prompts on CPU
    real = VL.make_runner
    stub = StubRunner()
    VL.make_runner = lambda dry: stub
    try:
        assert VL.main(["--steps", "infer"]) == 0
    finally:
        VL.make_runner = real
    assert VL.main(["--steps", "merge"]) == 0
    assert M.main([]) == 0
    _RUN.update(stub=stub, **{f"{t}_{k}": V.load_df(p[k]) for t, p in (("feat", S.FEAT), ("clf", S.CLF),
                                                                     ("vlm", S.VLM), ("mbr", S.MBR))
                              for k in ("oof", "test")})
    return _RUN


def test_features_tables():
    r = pipeline()
    fo, ft = r["feat_oof"], r["feat_test"]
    need = S.ID_COLS + ["view", "domain", "poly", "cause", "gt_iou", "fold", "pool_reason", "vlm_priority"]
    for df in (fo, ft):
        assert all(c in df.columns for c in need + ["xm_e", "xm_e_mod", "pair_eo_crack_p", "filled", "fill_id"])
        assert all(f"vp_{c}" in df.columns for c in F.VP_COLS)
        assert (df["mod"] == "IR").all() and len(set(S.row_key(df))) == len(df)
        assert (df["domain"] == [V.domain_of(k, v) for k, v in zip(df["key"], df["view"])]).all()
    # OOF: every hotspot GT once per view; candidates of both views
    g = fo[fo["source"] == "gt"]
    assert len(g) == 2 * len(TRAIN) * len(HOT) and set(g["view"]) == {"orig", "agc"}
    assert (g["cause"] == [cause_of_module(s, int(m)) for s, m in zip(g["stem"], g["gt_idx"])]).all()
    assert (g["fold"] == [V.fold_of()[s] for s in g["stem"]]).all() and (g["pool_reason"] == "gt").all()
    c = fo[fo["source"] == "cand"]
    assert set(c["view"]) == {"orig", "agc"} and c["cause"].notna().sum() == 2 * len(TRAIN) * len(HOT)
    assert set(c[c["view"] == "agc"]["domain"]) == {"IR_pseudo"} and set(c[c["view"] == "orig"]["domain"]) == {"IR_gray"}
    # pool: the hot candidates through det + cls, and never more than rank_max extra rows per (key, view)
    assert set(ft["domain"]) == {"IR_gray", "IR_pseudo"} and (ft["view"] == "orig").all()
    hot = ft[ft["cand_id"].isin(TEST_HOT)]
    assert len(hot) == len(TEST) * len(TEST_HOT) and hot["pool_reason"].str.contains("det").all()
    assert hot["pool_reason"].str.contains("cls").all()
    per = ft.groupby("key").size()
    assert per.max() <= len(TEST_HOT) + 3 and per.min() >= 3 and len(ft) < len(TEST) * N_MOD
    assert set("+".join(ft["pool_reason"]).split("+")) <= {"det", "cls", "rank"}
    # the two views keep their own context
    assert (fo[fo["view"] == "orig"]["i_n_mod"] == N_MOD).all() and (fo[fo["view"] == "agc"]["i_n_mod"] == N_MOD - 1).all()
    # cross-modal evidence = the paired EO image has a candidate with p_anom >= t_e
    for df in (fo, ft):
        assert (df["xm_e"] == [eo_has_crack(s) for s in df["stem"]]).all()
        assert np.allclose(df["pair_eo_crack_p"], np.where(df["xm_e"], 0.9, 0.02), atol=1e-6)
        assert not (df["xm_e_mod"] & ~df["xm_e"]).any()   # the module-level evidence is a restriction of xm_e
    m0 = ft[(ft["stem"] == "te_001")]                     # EO crack on module 0: only IR module 0 matches by centre
    assert set(m0[m0["xm_e_mod"]]["cand_id"]) <= {0} and m0["xm_e"].all()
    # v1 prompt inputs: view orig only, v1 definitions
    o, a = fo[fo["view"] == "orig"], fo[fo["view"] == "agc"]
    assert o[[f"vp_{c}" for c in F.VP_COLS]].notna().all().all() and ft[[f"vp_{c}" for c in F.VP_COLS]].notna().all().all()
    assert a[[f"vp_{c}" for c in F.VP_COLS]].isna().all().all()
    assert (ft["vp_n_mod_text"] == N_MOD).all() and (ft["vp_low_res_flag"] == 0).all()
    assert (ft["vp_x_ir_pseudo"] == [float(s in PSEUDO) for s in ft["stem"]]).all()
    assert (hot["vp_v2_dself"] > 60).all() and (ft[~ft["cand_id"].isin(TEST_HOT)]["vp_v2_dself"] < 30).all()
    assert (hot["vp_t_hot_cells"] > 0).all() and (hot["vp_geo_hot_area_frac"] > 0.02).all()
    import thermal_v2 as TV
    gray, mask = ir_scene("te_000")
    t0 = ft[ft["stem"] == "te_000"].sort_values("cand_id")
    cand = fixture()["test"][0]
    allq = cand[(cand["key"] == key_of("test", "IR", "te_000"))].sort_values("cand_id")
    lib = TV.ir_module_features(gray, [C.poly_from_json(p) for p in allq["poly"]], mask)
    lib.index = allq["cand_id"].to_numpy()
    for col in ("v2_dself", "v2_zknn", "v2_sat_frac", "geo_hot_area_frac"):
        assert np.allclose(t0[f"vp_{col}"], lib.loc[t0["cand_id"], col], atol=1e-5), col     # = thermal_v2 on ir_gray
    # resumable by input signature (the driver never passes --force to Stage 4)
    assert F.is_current("oof") and F.is_current("test")
    m0 = S.FEAT["oof"].stat().st_mtime_ns
    assert F.main(["--kinds", "oof", "--workers", "1"]) == 0 and S.FEAT["oof"].stat().st_mtime_ns == m0
    sig = V.read_json(F.sig_path("oof"))
    V.write_json(F.sig_path("oof"), {**sig, "crop_cls_probs": [1, 2]})       # = an upstream table was rewritten
    assert not F.is_current("oof")
    V.write_json(F.sig_path("oof"), sig)
    assert F.is_current("oof")
    # classifier inputs never contain prompt-only / absolute / legacy columns
    feats = F.feature_columns(fo)
    assert feats and not [c for c in feats if c.startswith(("vp_", "v2_", "t_")) or c in T3.AUX_COLS_V3
                          or c in ("low_res_flag", "v3_score", "x_ir_pseudo", "pair_eo_crack_p", "n_modules")]
    assert set(T3.FEATURE_COLS_V3) <= set(feats) and "u3" in feats and "i_n_mod" in feats
    drop = S.p4("clf")["drop_features"]
    used = F.feature_columns(fo, drop)
    assert not [c for c in used if c.startswith(("emb_", "s3_", "i_n_mod", "pair_n_mod", "g_log_", "ctx_rel_area"))]
    assert "g_rel_area" not in used and "pair_max_p" in used and "g_aspect" in used


def test_features_rows_without_stage3():
    """A pool candidate that Stage 3 did not score (left join) keeps a plain-bool `pl_heldout` (it used to turn the
    column into a nullable object column), gets every non-Stage-3 feature and is written / read back."""
    pipeline()
    cand, crop = fixture()["test"]
    key = key_of("test", "IR", TEST[0])
    cid = int(TEST_HOT[0])
    crop2 = crop[~((crop["key"] == key) & (crop["source"] == "cand") & (crop["cand_id"] == cid))]
    inst = F.instances("test", cand, crop2)
    inst = inst[inst["key"] == key].reset_index(drop=True)
    assert cid in set(inst["cand_id"])                    # still in the pool through the detector condition
    df = F.featurize(inst, cand, crop2, workers=1)
    row = df[df["cand_id"] == cid].iloc[0]
    assert df["pl_heldout"].dtype == bool and not bool(row["pl_heldout"])
    assert np.isnan(row["p_anom"]) and np.isfinite(row["vp_v2_dself"]) and np.isfinite(row["g_aspect"])
    assert "det" in row["pool_reason"] and "cls" not in row["pool_reason"]
    p = V.SCRATCH / "t_nostage3" / "feat.parquet"
    V.save_df(df, p)
    assert len(V.load_df(p)) == len(df)


def test_clf_tables():
    r = pipeline()
    co, ct, fo = r["clf_oof"], r["clf_test"], r["feat_oof"]
    for df, f in ((co, fo), (ct, r["feat_test"])):
        assert all(c in df.columns for c in S.ID_COLS + ["view", "domain", "clf_cause_probs", "filled", "fill_id"])
        assert len(df) == len(f) and set(S.row_key(df)) == set(S.row_key(f))
        P = S.pmat(df["clf_cause_probs"])
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-4)
    cal = V.read_json(S.CLF_CALIB)
    assert cal["folds"] == [0, 1, 2, 3, 4] and all(S.clf_path(k).exists() for k in range(5))
    assert not [c for c in cal["features"] if c.startswith(("emb_", "s3_", "vp_", "i_n_mod"))]
    # strict cross-fitting: the fold-k model never saw a stem of fold k
    d, w, n_gt, n_rows = CL.train_rows(fo, 2, S.p4("clf"))
    assert not (set(d["stem"]) & set(V.fold_lists(2)[1])) and set(d["view"]) == {"orig", "agc"}
    tw, cw = S.p4("clf")["twin_weight"], S.p4("clf")["cand_weight"]
    src, vw = d["source"].to_numpy(), d["view"].to_numpy()
    assert set(np.round(w[(src == "gt") & (vw == "orig")], 6)) == {1.0}
    assert set(np.round(w[(src == "gt") & (vw == "agc")], 6)) == {round(tw, 6)}
    assert set(np.round(w[(src == "cand") & (vw == "agc")], 6)) == {round(tw * cw, 6)}
    assert sum(n_gt.values()) == n_rows["gt_orig"] == 8 * len(HOT)
    # the synthetic causes are separable: the OOF GT accuracy must be high in both views
    g = co[(co["source"] == "gt")].merge(fo[S.ID_COLS + ["view"]], on=S.ID_COLS + ["view"])
    acc = (np.array(S.cids())[S.pmat(g["clf_cause_probs"]).argmax(1)] == g["cause"].to_numpy()).mean()
    assert acc > 0.9, acc
    rep = V.read_json(S.REPORT)["clf"]
    assert set(rep["oof_gt_by_view"]) == {"orig", "agc"} and "xm_e_vs_hotspot_1" in rep
    # predict_rows (S5_fill entry) reproduces the stored test probabilities
    assert S.row_key(ct) == S.row_key(r["feat_test"])
    pr = CL.predict_rows(r["feat_test"])
    assert np.allclose(S.pmat(pr["clf_cause_probs"]), S.pmat(ct["clf_cause_probs"]), atol=1e-6)
    # a fold model is reused when nothing changed
    m0 = S.clf_path(0).stat().st_mtime_ns
    CL.train_fold(fo[~fo["filled"]], 0, cal["features"], S.p4("clf"), False)
    assert S.clf_path(0).stat().st_mtime_ns == m0
    # regression: the train rows follow the strict `fold` column, not V.fold_lists (whose SMOKE cut shares almost no
    # stem with the images that carry OOF rows -> every smoke fold model would be constant)
    real = V.fold_lists
    V.fold_lists = lambda k: ([], [])
    try:
        d2 = CL.train_rows(fo, 2, S.p4("clf"))[0]
    finally:
        V.fold_lists = real
    assert len(d2) == len(d) and (d2["fold"] != 2).all() and set(d2["fold"]) == {0, 1, 3, 4}
    # regression: a fold model truncated by a killed process is refitted, not a crash on every retry
    path = S.clf_path(0)
    good = path.read_bytes()
    path.write_bytes(good[: len(good) // 3])
    assert CL.load_model(path) is None
    raises(RuntimeError, CL.load_models)
    fm = CL.train_fold(fo[~fo["filled"]], 0, cal["features"], S.p4("clf"), False)
    assert fm.models and CL.load_model(path) is not None
    assert not [f for f in path.parent.iterdir() if f.name.endswith(".tmp")]          # atomic write leaves no temp
    pr2 = CL.predict_rows(r["feat_test"])
    assert np.allclose(S.pmat(pr2["clf_cause_probs"]), S.pmat(ct["clf_cause_probs"]), atol=1e-6)


def test_vlm_plan_infer_merge():
    r = pipeline()
    plan, rep = V.load_df(S.PLAN_ROWS), V.read_json(S.PLAN_JSON)
    ft = r["feat_test"]
    assert len(plan) == len(ft) == rep["n_pool"] == rep["n_cache"] + rep["n_infer"] + rep["n_none"]
    assert set(rep["by_domain"]) == {"IR_gray", "IR_pseudo"} and rep["n_budget"] == VL.budget_rows(S.p4("vlm"))
    c = plan[plan["vlm_src"] == "v1_cache"]
    assert len(c) == 1 and c["key"].iloc[0] == key_of("test", "IR", "te_000") and int(c["cand_id"].iloc[0]) == 2
    assert int(c["v1_cand_id"].iloc[0]) == 77 and c["v1_iou"].iloc[0] >= 0.9
    assert not ((plan["key"] == key_of("test", "IR", "te_001")) & (plan["vlm_src"] == "v1_cache")).any()
    # the dry run built real prompts with the v1 Builder (three images each) and never touched the real part files
    ex = V.read_json(VL.part_path(0, dry=True).with_suffix(".prompts.json"))
    assert len(ex) == 3 and all("片太陽能模組" in e["prompt"] and len(e["image_shapes"]) == 3 for e in ex)
    assert all(s[0] % 28 == 0 and s[1] % 28 == 0 for e in ex for s in e["image_shapes"])
    assert len(V.load_df(VL.part_path(0, dry=True))) == 3
    # stubbed inference: one part per adapter, v1 cache schema + view
    n_inf = int((plan["vlm_src"] == "v2_infer").sum())
    for j in S.p4("vlm")["test_adapters"]:
        p = V.load_df(VL.part_path(j))
        assert len(p) == n_inf and all(col in p.columns for col in VL.CACHE_COLS + ["view", "row_sig"])
        assert (p["vlm_fold"] == j).all()
    calls = r["stub"].calls
    assert [c for c in calls if c[0] == "adapter"] == [("adapter", 0), ("adapter", 1)]
    # resumable: a second run infers nothing
    stub = StubRunner()
    real, VL.make_runner = VL.make_runner, (lambda dry: stub)
    try:
        VL.step_infer(0, False, False)
    finally:
        VL.make_runner = real
    assert not [c for c in stub.calls if c[0] in ("adapter", "infer")]
    vt, vo = r["vlm_test"], r["vlm_oof"]
    assert all(col in vt.columns for col in ["key", "source", "cand_id", "gt_idx", "view", "vlm_src", "n_adapters"])
    assert len(vt) == rep["n_cache"] + rep["n_infer"] and set(vt["vlm_src"]) <= {"v1_cache", "v2_infer"}
    row = vt[vt["vlm_src"] == "v1_cache"].iloc[0]         # mean over the two adapters of the v1 cache
    assert abs(S.pload(row["vlm_cause_probs"])["hotspot_2"] - 0.65) < 1e-6 and int(row["n_adapters"]) == 2
    assert int(row["cand_id"]) == 2                       # keyed by the v2 candidate, not the v1 cand_id
    assert len(vo) == len(TRAIN) * len(HOT) and (vo["vlm_src"] == "v1_oof_leaky").all()
    assert (vo["source"] == "gt").all() and (vo["view"] == "orig").all() and (vo["mod"] == "IR").all()
    # paired-EO context comes from the INHERITED v1 EO tables
    ctx = VL.build_ctx_v2({key_of("test", "EO", s) for s in TEST} | {key_of("test", "IR", "te_000")}, "test")
    assert set(ctx) == {key_of("test", "EO", s) for s in TEST}
    assert len(ctx[key_of("test", "EO", "te_001")]["anoms"]) == 1 and not ctx[key_of("test", "EO", "te_000")]["anoms"]
    assert len(ctx[key_of("test", "EO", "te_000")]["mods"]) == N_MOD and set(ctx[key_of("test", "EO", "te_000")]) == {"anoms", "mods"}
    assert VL.build_ctx_v2(set(), "test") == {}
    raises(SystemExit, VL.main, ["--steps", "infer", "--limit", "2"])      # a truncated real run is refused
    raises(SystemExit, VL.main, ["--steps", "infer", "--adapter", "4", "--dry"])


def test_reason_tables():
    import stage5_decide as D5
    r = pipeline()
    mp, xt = V.read_json(S.MBR_PARAMS), V.read_json(S.XMODAL_JSON)
    assert mp["vlm_oof_leaky"] is True and mp["fusion"]["hotspot"]["b"] <= S.p4("vlm")["b_max_leaky"] + 1e-9
    assert set(xt["by_fold"]) == {str(k) for k in range(5)} and set(xt["counts"]) == set(S.cids())
    assert sum(v[1] for v in xt["counts"].values()) == len(TRAIN) * len(HOT)
    assert xt["by_fold"]["3"]["counts"] != xt["counts"]
    cols = M.OUT_COLS
    for kind in ("oof", "test"):
        df = r[f"mbr_{kind}"]
        assert list(df.columns) == cols and df["reason"].astype(str).str.strip().ne("").all()
        norm = df[df["fill_id"] < 0]
        assert not norm.duplicated(["key", "view", "source", "cand_id", "gt_idx"]).any()
        eo, ir = df[df["mod"] == "EO"], df[df["mod"] == "IR"]
        assert len(eo) and (eo["reason_src"] == "v1").all() and (eo["domain"] == "EO").all() and (eo["view"] == "orig").all()
        assert ir["reason_src"].isin(["vlm+clf+xm", "clf+xm"]).all() and ir["vlm_src"].isin(list(S.VLM_SRCS)).all()
        assert ((ir["reason_src"] == "vlm+clf+xm") == (ir["vlm_src"] != "none")).all()
        for col in ("cause_probs", "cause_probs_pre"):
            P = S.pmat(ir[col])
            assert np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-3)
        assert df["xm_e"].dtype == bool and df["filled"].dtype == bool and df["fill_id"].dtype == np.int64
        # the cross-modal term only moves rows with evidence (w_e0 = 0), and never towards hotspot_1
        post, pre = S.pmat(ir["cause_probs"]), S.pmat(ir["cause_probs_pre"])
        e = ir["xm_e"].to_numpy()
        assert np.allclose(post[~e], pre[~e], atol=1e-6) and np.allclose(ir["xm_shift"].to_numpy()[~e], 0.0, atol=1e-6)
        assert (post[e][:, 1] <= pre[e][:, 1] + 1e-6).all()
        assert (ir["argmax_cause"] == np.array(S.cids())[post.argmax(1)]).all()
        assert all(D5.cluster_of_sentence(s, "hotspot", allow_live=False) in S.cids() for s in ir["reason"].unique())
    mo = r["mbr_oof"]
    ir = mo[mo["mod"] == "IR"]
    assert set(ir["view"]) == {"orig", "agc"} and (ir[ir["view"] == "agc"]["vlm_src"] == "none").all()
    assert (ir[(ir["source"] == "gt") & (ir["view"] == "orig")]["vlm_src"] == "v1_oof_leaky").all()
    assert V.is_done("STAGE_4")
    rep = V.read_json(S.REPORT)["mbr"]
    assert "count_shortcut" in rep["test"] and {"fused_image", "fused_module", "clf"} <= set(rep["oof_gt_orig"])
    assert rep["test"]["count_shortcut"]["n_rows"] == 0   # 12-module synthetic images: no array image (>= 28)
    ok, why = M.stage_complete()
    assert ok, why
    # ReasonLookup (WP-H): (key, view, cand_id) -> (reason, reason_src, vlm_src, cause_probs, xm_e)
    lk = M.ReasonLookup()
    t = r["mbr_test"]
    row = t[(t["mod"] == "IR")].iloc[0]
    got = lk[(row["key"], "orig", int(row["cand_id"]))]
    assert got.reason == row["reason"] and got.reason_src == row["reason_src"] and got.vlm_src == row["vlm_src"]
    assert isinstance(got.cause_probs, dict) and abs(sum(got.cause_probs.values()) - 1.0) < 1e-3
    assert got.xm_e is bool(row["xm_e"]) and tuple(got)[0] == row["reason"]
    assert (row["key"], "orig", 9999) not in lk and lk.get((row["key"], "orig", 9999)) is None
    k, g2 = lk.find(row["key"], "orig", int(row["cand_id"]))
    assert k == (row["key"], "orig", int(row["cand_id"])) and g2 == got
    assert lk.find(row["key"], "orig", -1, poly=None) == (None, None)
    # regression: a re-run that does not complete the stage must not keep the STAGE_4.DONE of the older tables
    aside = S.VLM["oof"].with_name("stage4_vlm_probs.aside")
    os.replace(S.VLM["oof"], aside)
    try:
        assert M.main([]) == 0 and not V.is_done("STAGE_4")
    finally:
        os.replace(aside, S.VLM["oof"])
    assert M.main([]) == 0 and V.is_done("STAGE_4")
    again = V.load_df(S.MBR["test"])
    assert list(again["reason"]) == list(r["mbr_test"]["reason"])           # deterministic re-run


def test_fill():
    r = pipeline()
    ft = r["feat_test"]
    cand = fixture()["test"][0]
    key = key_of("test", "IR", "te_001")
    in_pool = set(ft[ft["key"] == key]["cand_id"])
    outside = sorted(set(range(N_MOD)) - in_pool)[0]      # a candidate that never got a Stage-4 row
    plan = V.load_df(S.PLAN_ROWS)
    b = ir_boxes()
    poly_free = [[x + 6.0, y + 5.0] for x, y in box_quad(b[5])]          # a guard polygon without candidate
    cq = cand[(cand["key"] == key) & (cand["cand_id"] == outside)]["poly"].iloc[0]
    hot_poly = cand[(cand["key"] == key) & (cand["cand_id"] == TEST_HOT[0])]["poly"].iloc[0]
    req = pd.DataFrame([
        {"key": key, "view": "orig", "cand_id": TEST_HOT[0], "poly": hot_poly, "origin": "v2",
         "variants": "primary,high_prec", "n_variants": 2},
        {"key": key, "view": "orig", "cand_id": outside, "poly": cq, "origin": "v2", "variants": "cliff_safe",
         "n_variants": 1},
        {"key": key, "view": "orig", "cand_id": -1, "poly": json.dumps(poly_free), "origin": "guard:probeB",
         "variants": "primary,high_prec,cliff_safe", "n_variants": 3},
        {"key": key, "view": "orig", "cand_id": -1, "poly": json.dumps(poly_free), "origin": "guard:probeB",
         "variants": "L3", "n_variants": 1}])            # the same polygon requested twice: one row
    n0 = len(V.load_df(S.MBR["test"]))
    stub = StubRunner("hotspot_2")
    out = VL.fill(req, runner=stub)
    assert list(out.columns) == S.REQUEST_COLS + ["fill_id", "reason", "reason_src", "vlm_src", "cause_probs", "xm_e"]
    assert len(out) == 3 and out["reason"].str.strip().ne("").all() and out["xm_e"].all()   # te_001 has an EO crack
    pol = out[out["cand_id"] < 0].iloc[0]
    assert int(pol["fill_id"]) == 0 and int(pol["n_variants"]) == 3 and (out[out["cand_id"] >= 0]["fill_id"] == -1).all()
    assert (out["reason_src"] == "vlm+clf+xm").all() and (out["vlm_src"] == "v2_infer").all()
    assert [c for c in stub.calls if c[0] == "adapter"] == [("adapter", 0), ("adapter", 1)]
    fe, cl, vl, mb = (V.load_df(S.FEAT["test"]), V.load_df(S.CLF["test"]), V.load_df(S.VLM["test"]),
                      V.load_df(S.MBR["test"]))
    for df in (fe, cl, vl, mb):
        assert len(set(S.row_key(df))) == len(df), "duplicated row identity after fill"
        assert df["filled"].dtype == bool and df["fill_id"].dtype == np.int64
    # the polygon row: features built on the polygon (thermal_v3 + v1 prompt inputs), keyed by (key, fill_id)
    pf = fe[fe["fill_id"] == 0].iloc[0]
    assert pf["key"] == key and int(pf["cand_id"]) == -1 and bool(pf["filled"]) and pf["pool_reason"] == "fill"
    assert np.isfinite([pf[c] for c in T3.FEATURE_COLS_V3 + ["u3", "v3_score"] + [f"vp_{c}" for c in F.VP_COLS]]).all()
    assert pf["tv_mode"] == "replace" and pf["i_n_mod"] == N_MOD and np.isnan(pf["p_anom"])
    assert C.poly_iou(C.poly_from_json(pf["poly"]), np.array(poly_free)) > 0.999
    # the candidate from outside the pool took its own consensus quad and Stage-3 columns
    of = fe[(fe["key"] == key) & (fe["cand_id"] == outside)].iloc[0]
    assert of["poly"] == cq and bool(of["filled"]) and np.isfinite(of["p_anom"]) and int(of["fill_id"]) == -1
    # the existing Stage-4 row was REPLACED in reason_mbr (one row per identity), the others were appended
    assert len(mb) == n0 + 2 and len(fe) == len(ft) + 2 and len(cl) == len(r["clf_test"]) + 2
    hr = mb[(mb["key"] == key) & (mb["cand_id"] == TEST_HOT[0]) & (mb["mod"] == "IR")]
    assert len(hr) == 1 and bool(hr["filled"].iloc[0]) and hr["vlm_src"].iloc[0] in ("v2_infer", "v1_cache")
    norm = mb[mb["fill_id"] < 0]
    assert not norm.duplicated(["key", "view", "source", "cand_id", "gt_idx"]).any()
    assert not mb[mb["fill_id"] >= 0].duplicated(["key", "fill_id"]).any()
    ir = mb[mb["mod"] == "IR"]
    assert ir["reason_src"].isin(["vlm+clf+xm", "clf+xm"]).all() and ir["vlm_src"].isin(list(S.VLM_SRCS)).all()
    assert list(mb.columns) == M.OUT_COLS and (mb[mb["mod"] == "EO"]["reason_src"] == "v1").all()
    # ReasonLookup by (key, fill_id), by candidate and by polygon geometry
    lk = M.ReasonLookup()
    assert lk[(key, 0)].reason == pol["reason"] and lk[(key, "orig", outside)].reason_src == "vlm+clf+xm"
    k, got = lk.find(key, "orig", -1, poly=poly_free)
    assert k == (key, 0) and got.reason == pol["reason"] and got.xm_e is True
    assert lk.find(key, "orig", -1, poly=box_quad(b[11])) == (None, None)
    assert V.load_df(S.FILL_RESULT)["fill_id"].tolist() == out["fill_id"].tolist()
    # idempotent: same ids, no new rows, nothing re-inferred; the VLM plan stays valid
    stub2 = StubRunner("hotspot_2")
    out2 = VL.fill(req, runner=stub2)
    assert out2["fill_id"].tolist() == out["fill_id"].tolist() and out2["reason"].tolist() == out["reason"].tolist()
    assert len(V.load_df(S.MBR["test"])) == len(mb) and len(V.load_df(S.FEAT["test"])) == len(fe)
    assert not [c for c in stub2.calls if c[0] == "infer"]
    assert len(VL.load_plan()) == len(plan)
    # the cap: with fill_max_rows = 1 only the most-used row gets a VLM output, all rows still get a reason
    b2 = [[x - 7.0, y + 4.0] for x, y in box_quad(b[6])]
    b3 = [[x + 5.0, y - 6.0] for x, y in box_quad(b[8])]
    req2 = pd.DataFrame([{"key": key, "view": "orig", "cand_id": -1, "poly": json.dumps(b2), "origin": "guard:v0",
                          "variants": "primary", "n_variants": 1},
                         {"key": key, "view": "orig", "cand_id": -1, "poly": json.dumps(b3), "origin": "guard:v0",
                          "variants": "primary,cliff_safe", "n_variants": 2}])
    real = S._p4
    capped = dict(real("vlm"), fill_max_rows=1)
    S._p4 = lambda sect: capped if sect == "vlm" else real(sect)
    try:
        out3 = VL.fill(req2, runner=StubRunner(), write=False)
    finally:
        S._p4 = real
    assert sorted(out3["fill_id"]) == [1, 2] and out3["reason"].str.strip().ne("").all()
    top = out3[out3["n_variants"] == 2].iloc[0]
    low = out3[out3["n_variants"] == 1].iloc[0]
    assert top["vlm_src"] == "v2_infer" and top["reason_src"] == "vlm+clf+xm"
    assert low["vlm_src"] == "none" and low["reason_src"] == "clf+xm"
    assert len(V.load_df(S.MBR["test"])) == len(mb)       # write=False left the tables alone
    # bad requests are refused
    raises(ValueError, VL.fill, req.assign(key=key_of("test", "EO", "te_001")), runner=StubRunner())
    raises(ValueError, VL.fill, req.assign(view="agc"), runner=StubRunner())
    raises(KeyError, VL.fill, req.assign(cand_id=[TEST_HOT[0], 555, -1, -1]), runner=StubRunner(), write=False)
    assert len(VL.fill(req.iloc[0:0], runner=StubRunner(), write=False)) == 0


def test_steps_are_noops_on_unchanged_inputs():
    """Regression: S4_clf / S4_vlm_merge / S4_mbr used to rewrite their tables on every call. The driver never passes
    --force to Stage 4 and the Stage-5 search state is keyed on the mtime of oof/reason_mbr + mbr_params.json, so a
    harmless re-run reset the search; a re-run after S5_fill also dropped the filled rows' VLM outputs. Now a step
    whose inputs are unchanged leaves every output (and the S5_fill rows) alone, and a redone upstream step
    invalidates the steps behind it."""
    pipeline()
    if not int(V.load_df(S.FEAT["test"])["filled"].sum()):
        test_fill()
    stub = StubRunner("hotspot_2")
    real, VL.make_runner = VL.make_runner, (lambda dry: stub)

    def steps():
        assert VL.main(["--steps", "plan,infer,merge"]) == 0
        assert CL.main(["--skip-ablations"]) == 0 and M.main([]) == 0
    try:
        steps()                                           # settle (earlier tests touched the feature signature)
        fe = V.load_df(S.FEAT["test"])
        row = fe[fe["filled"] & (fe["cand_id"] >= 0)].iloc[0]          # S5_fill on a candidate from outside the pool
        VL.fill(pd.DataFrame([{"key": row["key"], "view": "orig", "cand_id": int(row["cand_id"]), "poly": row["poly"],
                               "origin": "v2", "variants": "primary", "n_variants": 1}]), runner=stub)
        files = [S.CLF["oof"], S.CLF["test"], S.CLF_CALIB, S.clf_path(0), S.VLM["oof"], S.VLM["test"], S.MBR["oof"],
                 S.MBR["test"], S.MBR_PARAMS, S.XMODAL_JSON, VL.part_path(0)]
        before = {f: f.stat().st_mtime_ns for f in files}
        n_filled = {"test": int(V.load_df(S.VLM["test"])["filled"].sum())}
        assert n_filled["test"] > 0
        n_calls = len([c for c in stub.calls if c[0] in ("adapter", "infer")])
        steps()
    finally:
        VL.make_runner = real
    assert len([c for c in stub.calls if c[0] in ("adapter", "infer")]) == n_calls
    assert {f: f.stat().st_mtime_ns for f in files} == before
    assert int(V.load_df(S.VLM["test"])["filled"].sum()) == n_filled["test"] and V.is_done("STAGE_4")
    # the classifier asked for WITH ablations after a run without them is redone (the report section is incomplete)
    sig = CL.step_signature(S.p4("clf"), V.run_folds())
    assert S.done_current("clf", sig, CL.step_outputs(V.run_folds())) and not S.done_read("clf")["ablations"]
    # a changed input invalidates the step: here the feature build of the OOF table
    fs = F.sig_path("oof")
    V.write_json(fs, V.read_json(fs))                     # same content, new mtime = the table was rebuilt
    assert not S.done_current("clf", CL.step_signature(S.p4("clf"), V.run_folds()), CL.step_outputs(V.run_folds()))
    assert not S.done_current("vlm_merge", VL.merge_signature(S.p4("vlm")), [S.VLM["test"], S.VLM["oof"]])
    assert CL.main(["--skip-ablations"]) == 0 and S.CLF["oof"].stat().st_mtime_ns != before[S.CLF["oof"]]
    assert S.clf_path(0).stat().st_mtime_ns == before[S.clf_path(0)]       # the models themselves were still current
    # ... and a redone upstream step invalidates the steps behind it (run_id in the downstream signature)
    assert not S.done_current("mbr", M.step_signature(), M.step_outputs())
    assert VL.main(["--steps", "merge"]) == 0 and M.main([]) == 0
    assert S.MBR["oof"].stat().st_mtime_ns != before[S.MBR["oof"]] and V.is_done("STAGE_4")
    assert S.done_current("mbr", M.step_signature(), M.step_outputs())
    # a step killed while rewriting must not look complete: the record is removed before the outputs are touched
    real_fit = M.fit_fusion

    def boom(*a, **k):
        raise RuntimeError("killed")
    M.fit_fusion = boom
    try:
        raises(RuntimeError, M.main, ["--force"])
    finally:
        M.fit_fusion = real_fit
    assert not S.done_read("mbr") and not V.is_done("STAGE_4")
    assert M.main([]) == 0 and V.is_done("STAGE_4") and S.done_current("mbr", M.step_signature(), M.step_outputs())


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: kv[1].__code__.co_firstlineno
                                       if callable(kv[1]) and hasattr(kv[1], "__code__") else 0)
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}", flush=True)
    print(f"{len(tests)} tests passed")
