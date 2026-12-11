# -*- coding: utf-8 -*-
"""CPU unit tests of WP-E (Stage 3 classifier v3; SCHEMAS_V2.md sections 7.1-7.5, 11). Synthetic data only.

    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python -m pytest -q tests/test_s3v2.py
    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python -B tests/test_s3v2.py
"""
from __future__ import annotations

import _env

_env.setup()
import v2common as V  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s3v2_common as SC  # noqa: E402
import s3v2_crops as CR  # noqa: E402
import s3v2_infer as INF  # noqa: E402
import s3v2_train as TR  # noqa: E402
import thermal_v3 as T3  # noqa: E402

C = V.C


# ----------------------------------------------------------------------------- fixtures
def _quad(x0, y0, w=20.0, h=12.0):
    return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]


def _pj(q):
    return C.poly_to_json(C.order_quad(np.asarray(q, np.float64)))


def _crop(rng, P, hot=False):
    """Padded detrend3-like crop in stored channel order (blob, rise, gray): textured gray > BLACK_THR."""
    a = np.zeros((P, P, 3), np.uint8)
    a[..., SC.CH["gray"]] = rng.integers(60, 200, (P, P))
    a[..., SC.CH["rise"]] = rng.integers(100, 180, (P, P))
    a[..., SC.CH["blob"]] = rng.integers(0, 40, (P, P))
    if hot:
        a[P // 3: P // 2, P // 4: 3 * P // 4, SC.CH["blob"]] = 220
        a[P // 3: P // 2, P // 4: 3 * P // 4, SC.CH["rise"]] = 250
    return a


class FakeStore:
    def __init__(self, crops: dict):
        self.crops = crops

    def get(self, set_id: int, row: int) -> np.ndarray:
        return self.crops[(int(set_id), int(row))]


def _table(n_img=12, n_mod=6, seed=0, n_test=4):
    """Fake concatenated crop table (gt, gtagc, oof, oofagc, test) with every column the train code reads."""
    rng = np.random.default_rng(seed)
    rows = []
    for name in SC.SETS:
        split, view, src = SC.SET_SPLIT[name], SC.SET_VIEW[name], SC.SET_SOURCE[name]
        r = 0
        for i in range(n_test if name == "test" else n_img):
            stem = f"{split}_{i:04d}"
            # oofagc: the last orig candidate has no AGC twin, and one AGC candidate has no orig counterpart
            mods = (list(range(n_mod - 1)) + [n_mod + 2]) if name == "oofagc" else list(range(n_mod))
            for m in mods:
                tgt = int(m == 0) if split == "train" else -2
                kind = None
                if split == "test" and m < 2:
                    kind, tgt = ("pos", 1) if m == 0 else ("hardneg", 0)
                rows.append({"set": name, "set_id": SC.SETS.index(name), "row": r, "key": C.key_of(split, "IR", stem),
                             "split": split, "stem": stem, "view": view, "source": src,
                             "domain": "IR_pseudo" if view == "agc" else "IR_gray",
                             "cand_id": m if src == "cand" else -1, "gt_idx": m if src == "gt" else -1,
                             "target": tgt, "cause": "hotspot_0" if tgt == 1 else None,
                             "group": "G05" if i % 4 == 3 else "G02", "fold": i % 5 if split == "train" else -1,
                             "poly": _pj(_quad(10 + 30 * m + (1.0 if view == "agc" else 0.0), 10)),
                             "pl_kind": kind, "pl_fold": (i % 5) if split == "test" else -1,
                             "pl_image": bool(split == "test"), "twin_row": -1,
                             "f_max_anom": 0.3 if (src == "cand" and m == 1) else 0.0, "n_modules": n_mod})
                r += 1
    df = pd.DataFrame(rows)
    for name in ("gt", "oof"):
        o, a = df[df["set"] == name], df[df["set"] == SC.TWIN_SET[name]]
        df.loc[o.index, "twin_row"] = SC.twin_rows(o, a, 0.5)
    for c in SC.CTX_COLS_V3 + SC.FEAT_COLS_V3:
        df[c] = rng.normal(size=len(df)).astype(np.float32)
    for k in SC.MED_KEYS_V3:
        df[f"med_{k}"] = np.float32(0.1)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------- 7.1 columns / stats
def test_tab_cols_v3():
    assert len(SC.TAB_COLS_V3) == 25 and len(set(SC.TAB_COLS_V3)) == 25
    assert len(SC.CTX_COLS_V3) == 9 and SC.FEAT_COLS_V3 == list(T3.FEATURE_COLS_V3) and len(SC.FEAT_COLS_V3) == 16
    assert SC.TAB_COLS_V3 == SC.CTX_COLS_V3 + SC.FEAT_COLS_V3
    banned = {"area", "low_res_flag", "ctx_rel_area", "ctx_aspect", "ctx_g_mean", "v3_n_nb", "v3_p50", "v3_zmax",
              "n_modules", "v3_d99", "v3_d95", "v3_d90", "v3_d80", "ctx_rise_max", "ctx_hot_frac", "ctx_hotl_frac"}
    assert not banned & set(SC.TAB_COLS_V3), banned & set(SC.TAB_COLS_V3)
    assert not [c for c in SC.TAB_COLS_V3 if c.startswith(("v2_", "geo_"))]
    assert not set(T3.AUX_COLS_V3) & set(SC.TAB_COLS_V3) and not set(T3.LEGACY_COLS) & set(SC.TAB_COLS_V3)
    assert len(SC.TAB_TF_V3) == 25
    tf = dict(zip(SC.TAB_COLS_V3, SC.TAB_TF_V3))
    assert tf["ctx_g_std_r"] == 1 and tf["ctx_blob_elong"] == 1 and tf["g3_axis_ratio"] == 1
    assert all(tf[c] == 2 for c in T3.SLOG_COLS_V3) and tf["ctx_fg_frac"] == 0 and tf["v3_hot_excess"] == 0
    assert SC.CH == {"gray": 2, "rise": 1, "blob": 0}
    assert SC.crop_geom() == (256, 16, 288)
    assert SC.ckpt_dir("convnext", 3) == V.CKPT / "cls_ir_v3" / "convnext" / "fold3"
    p = SC.crop_paths("gtagc")
    assert p["npy"].name == "gtagc_IR.npy" and p["v3"].name == "gtagc_IR.v3.parquet"
    assert p["npy"].parent == V.SCRATCH / "crops" and not V.under_v1(p["npy"])


def test_s3_config_has_v1_fallback_keys():
    c = SC.s3()
    for k in ("focal_gamma", "cause_weight", "hidden", "tab_hidden", "workers", "val_max_normals", "grad_clip"):
        assert k in c, k
    assert c["tab_drop"] == 0.40 and c["aug"]["p_rt"] == 0.5 and "p_flip" in c["aug"] and "frac" in c["jitter"]
    assert c["tab_hgb"]["l2"] == 1.0 and c["tab_hgb"]["threads"] >= 1


def test_module_stats_v3():
    S = 64
    core = np.zeros((S, S, 3), np.uint8)
    core[..., SC.CH["gray"]] = 100
    core[..., SC.CH["rise"]] = 128
    core[: S // 2, :, SC.CH["gray"]] = 0                       # half of the crop is background
    core[40:44, 8:56, SC.CH["blob"]] = 200                     # an elongated blob inside the foreground
    core[40:44, 8:56, SC.CH["rise"]] = 255
    st = SC.module_stats_v3(core)
    assert set(st) == set(SC.STAT_KEYS_V3)
    assert abs(st["fg_frac"] - 0.5) < 1e-6 and abs(st["g_mean"] - 100 / 255) < 1e-6 and st["g_std"] < 1e-6
    assert abs(st["dr_max"] - 1.0) < 1e-6 and abs(st["blob_max"] - 200 / 255) < 1e-6
    assert abs(st["blob_frac"] - (4 * 48) / (S * S / 2)) < 1e-6 and st["blob_elong"] > 5
    flat = np.full((S, S, 3), 0, np.uint8)
    flat[..., SC.CH["gray"]] = 90
    flat[..., SC.CH["rise"]] = 128
    s0 = SC.module_stats_v3(flat)
    assert s0["blob_frac"] == 0 and s0["blob_elong"] == 1.0 and abs(s0["dr_max"]) < 1e-6
    empty = SC.module_stats_v3(np.zeros((S, S, 3), np.uint8))   # no foreground: falls back to all pixels
    assert empty["fg_frac"] == 0.0 and np.isfinite(list(empty.values())).all()
    # ctx vector / frame agree
    med = {k: 0.25 for k in SC.MED_KEYS_V3}
    v = SC.ctx_vector_v3(st, med)
    assert v.shape == (9,) and abs(v[0] - st["fg_frac"]) < 1e-6 and abs(v[1] - (st["g_mean"] - 0.25)) < 1e-6
    df = pd.DataFrame([{"key": "a", **{f"st_{k}": st[k] for k in SC.STAT_KEYS_V3}},
                       {"key": "a", **{f"st_{k}": s0[k] for k in SC.STAT_KEYS_V3}},
                       {"key": "b", **{f"st_{k}": s0[k] for k in SC.STAT_KEYS_V3}}])
    out = SC.add_ctx_columns_v3(df)
    assert list(out[SC.CTX_COLS_V3].columns) == SC.CTX_COLS_V3
    m = {k: float(np.median([st[k], s0[k]])) for k in SC.MED_KEYS_V3}
    assert np.allclose(out.loc[0, SC.CTX_COLS_V3].to_numpy(np.float64), SC.ctx_vector_v3(st, m), atol=1e-6)
    assert abs(out.loc[2, "ctx_g_mean_d"]) < 1e-7 and abs(out.loc[2, "ctx_g_std_r"] - 1.0) < 1e-6


# ----------------------------------------------------------------------------- 7.2 twins / targets / pseudo-labels
def test_twin_row_mapping():
    orig = pd.DataFrame([
        {"row": 0, "key": "k1", "source": "gt", "gt_idx": 0, "poly": _pj(_quad(0, 0))},
        {"row": 1, "key": "k1", "source": "gt", "gt_idx": 1, "poly": _pj(_quad(30, 0))},
        {"row": 2, "key": "k2", "source": "gt", "gt_idx": 0, "poly": _pj(_quad(0, 0))},
        {"row": 3, "key": "k1", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(0, 0))},
        {"row": 4, "key": "k1", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(30, 0))},
        {"row": 5, "key": "k1", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(200, 0))},   # no agc twin
        {"row": 6, "key": "k3", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(0, 0))},     # key without agc rows
    ])
    agc = pd.DataFrame([
        {"row": 10, "key": "k1", "source": "gt", "gt_idx": 1, "poly": _pj(_quad(30, 0))},
        {"row": 11, "key": "k1", "source": "gt", "gt_idx": 0, "poly": _pj(_quad(0, 0))},
        {"row": 12, "key": "k1", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(31, 0))},   # IoU ~0.9 with row 4
        {"row": 13, "key": "k1", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(8, 0))},    # IoU 0.43 with row 3
        {"row": 14, "key": "k1", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(1, 0.5))},  # IoU ~0.84 with row 3
        {"row": 15, "key": "k2", "source": "cand", "gt_idx": -1, "poly": _pj(_quad(0, 0))},    # other key
    ])
    tw = SC.twin_rows(orig, agc, 0.5)
    assert tw.tolist() == [11, 10, -1, 14, 12, -1, -1], tw.tolist()
    assert SC.twin_rows(orig, agc, 0.95).tolist() == [11, 10, -1, -1, -1, -1, -1]           # IoU threshold applies
    assert SC.twin_rows(orig, agc.iloc[:0], 0.5).tolist() == [-1] * 7
    # the GT pair of a crop set is built from the same frame: every GT object must find its twin
    assert (SC.twin_rows(orig.iloc[:2], agc.iloc[:2], 0.5) >= 0).all()


def test_cand_target_and_match():
    assert CR.cand_target(0.7, 0.5, 0.1) == 1 and CR.cand_target(0.5, 0.5, 0.1) == 1
    assert CR.cand_target(0.3, 0.5, 0.1) == -1 and CR.cand_target(0.1, 0.5, 0.1) == -1
    assert CR.cand_target(0.05, 0.5, 0.1) == 0
    gq = [_quad(0, 0), _quad(30, 0)]
    mt = CR.match_gt([_quad(1, 0), _quad(29, 0), _quad(100, 100)], gq, ["solar_panel", "hotspot"], [None, "hotspot_2"])
    assert mt[0][1] == 0 and mt[0][2] == "solar_panel" and mt[0][3] == 0.0 and mt[0][4] is None
    assert mt[1][1] == 1 and mt[1][3] > 0.8 and mt[1][4] == "hotspot_2"
    assert mt[2] == (0.0, -1, None, 0.0, None)


def test_attach_pseudo():
    df = pd.DataFrame([
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(0, 0)), "target": -2, "label": None},
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(30, 0)), "target": -2, "label": None},
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(60, 0)), "target": -2, "label": None},
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(90, 0)), "target": -2, "label": None},
        {"key": "test/IR/image/test_002.jpg", "stem": "test_002", "poly": _pj(_quad(0, 0)), "target": -2, "label": None},
        {"key": "test/IR/image/test_003.jpg", "stem": "test_003", "poly": _pj(_quad(0, 0)), "target": -2, "label": None},
    ])
    pl = pd.DataFrame([
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(1, 0)), "pl_kind": "pos"},
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(30, 1)), "pl_kind": "hardneg"},
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(60, 0)), "pl_kind": "amb"},
        {"key": "test/IR/image/test_001.jpg", "stem": "test_001", "poly": _pj(_quad(104, 0)), "pl_kind": "pos"},  # IoU < .5
        {"key": "test/IR/image/test_002.jpg", "stem": "test_002", "poly": _pj(_quad(0, 0)), "pl_kind": "panel"},
    ])
    images = pd.DataFrame([{"stem": "test_001", "used_det": False}, {"stem": "test_002", "used_det": True},
                           {"stem": "test_003", "used_det": False}])
    cfg = {"pl": {"use_pos": True, "use_hardneg": True, "match_iou": 0.5}}
    out = CR.attach_pseudo(df, pl, images, cfg)
    assert out["target"].tolist() == [1, 0, -2, -2, -2, -2]
    assert [None if k is None else str(k) for k in out["pl_kind"]] == ["pos", "hardneg", "amb", None, "panel", None]
    assert out["pl_image"].tolist() == [True] * 5 + [False]      # pos/hardneg image and the used_det image
    assert out["pl_fold"].tolist() == [V.pl_fold(s) for s in out["stem"]]
    assert out["label"].tolist()[:2] == ["hotspot", "solar_panel"]
    off = CR.attach_pseudo(df, pl, images, {"pl": {"use_pos": False, "use_hardneg": True, "match_iou": 0.5}})
    assert off["target"].tolist() == [-2, 0, -2, -2, -2, -2] and off["pl_kind"].tolist()[0] == "pos"


def test_v3_image_rows_module_set_rule():
    H, W = 120, 220
    rng = np.random.default_rng(3)
    gray = np.zeros((H, W), np.uint8)
    base = [_quad(10 + 34 * i, 20 + 40 * j, 30, 32) for j in range(2) for i in range(6)]
    for q in base:
        (x0, y0), (x1, y1) = q[0], q[2]
        gray[int(y0):int(y1), int(x0):int(x1)] = rng.integers(90, 110, (int(y1 - y0), int(x1 - x0)))
    gray[30:40, 50:60] = 240                                      # a hot blob in base module 1
    mask = gray > C.BLACK_THR
    cfg = dict(SC.s3()["v2set"])
    shifted = (np.asarray(base[1], np.float64) + [1.0, 0.5]).tolist()      # GT-like version of module 1
    far = _quad(10, 100, 30, 14)                                           # overlaps nothing
    targets = [{"quad": base[1], "self_pos": 1}, {"quad": shifted, "self_pos": -1}, {"quad": far, "self_pos": -1},
               {"quad": base[4], "self_pos": 4}]
    out = CR.v3_image_rows(gray, mask, None, [np.asarray(q, np.float64) for q in base], "cand", targets, cfg)
    assert out["tv_mode"].tolist() == ["base", "replace", "add", "base"]
    assert out["tv_n_set"].tolist() == [12, 12, 13, 12]
    for c in list(T3.FEATURE_COLS_V3) + list(T3.AUX_COLS_V3) + list(T3.LEGACY_COLS):
        assert c in out.columns and np.isfinite(out[c].to_numpy(np.float64)).all(), c
    lib = T3.ir_module_features_v3(gray, base, mask, None)
    for c in T3.FEATURE_COLS_V3:
        assert abs(out.loc[0, c] - lib.loc[1, c]) < 1e-9 and abs(out.loc[3, c] - lib.loc[4, c]) < 1e-9, c
    # the replaced row sees the same neighbours as the base member: the hot module stays the hot one
    assert out.loc[1, "v3_zmax"] > 3 and out.loc[0, "v3_zmax"] > 3 and out.loc[3, "v3_zmax"] < out.loc[0, "v3_zmax"]
    assert out.loc[2, "v3_n_px"] == 0                             # off-mask quad carries no evidence
    gf = CR.v3_image_rows(gray, mask, None, [np.asarray(q, np.float64) for q in base], "gt_fallback",
                          [{"quad": base[0], "self_pos": 0}], cfg)
    assert gf["tv_mode"].tolist() == ["gt_fallback"]
    none = CR.v3_image_rows(gray, mask, None, [], "none", [{"quad": base[0], "self_pos": -1}], cfg)
    assert none["tv_mode"].tolist() == ["add"] and none["tv_n_set"].tolist() == [1]


# ----------------------------------------------------------------------------- 7.3 dataset / plan / pool
def _dataset(df, p_gt=1.0, p_cand=1.0, p_rt=0.5, P=40, pad=4, seed=0):
    rng = np.random.default_rng(seed)
    arrays = TR.table_arrays_v3(df, ["hotspot_0", "hotspot_1"])
    crops = {(int(s), int(r)): _crop(rng, P, hot=(t == 1))
             for s, r, t in zip(df["set_id"], df["row"], df["target"])}
    cfg = {"jitter": {"frac": 0.08, "scale": 0.05},
           "aug": {"p_rt": p_rt, "p_gt_jitter": p_gt, "p_cand_jitter": p_cand, "p_flip": 0.5, "p_rot90": 0.5}}
    ds = TR.CropDatasetV3(FakeStore(crops), arrays, train=True, cfg=cfg, geom=(P - 2 * pad, pad, P))
    return ds, arrays


def test_table_arrays_rt_alt():
    df = _table()
    a = TR.table_arrays_v3(df, ["hotspot_0"])
    sets = df["set"].to_numpy()
    for i in np.nonzero(a["rt_alt"] >= 0)[0]:
        j = int(a["rt_alt"][i])
        assert sets[j] == SC.TWIN_SET[sets[i]] and df.loc[j, "stem"] == df.loc[i, "stem"]
        assert df.loc[j, "target"] == df.loc[i, "target"] and df.loc[j, "view"] == "agc"
    assert (a["rt_alt"][sets == "gt"] >= 0).all()                      # every GT row has its AGC twin
    oof = sets == "oof"
    assert (a["rt_alt"][oof] >= 0).sum() == int((df.loc[oof, "twin_row"] >= 0).sum()) > 0
    assert (a["rt_alt"][oof] < 0).any()                                # the candidate without an AGC counterpart
    assert (a["rt_alt"][np.isin(sets, ["gtagc", "oofagc", "test"])] == -1).all()
    # a twin whose target differs is not a twin
    df2 = df.copy()
    j = int(a["rt_alt"][np.nonzero(oof & (df["target"] == 1).to_numpy())[0][0]])
    df2.loc[j, "target"] = -1
    a2 = TR.table_arrays_v3(df2, ["hotspot_0"])
    assert (a2["rt_alt"] == j).sum() == 0
    assert a["ctx"].shape[1] == 9 and a["v3"].shape[1] == 16 and a["med"].shape[1] == len(SC.MED_KEYS_V3)


def test_dataset_tab_vector_under_jitter():
    df = _table(n_img=3, n_mod=4, n_test=1)
    ds, a = _dataset(df, p_gt=1.0, p_cand=1.0, p_rt=0.0)
    n_changed = 0
    for i in (0, 1, int(np.nonzero((df["set"] == "oof").to_numpy())[0][0])):
        det = ds[(i, -1)]
        assert det["tab"].shape == (25,) and det["tab"].dtype == np.float32
        assert np.array_equal(det["tab"][:9], a["ctx"][i]) and np.array_equal(det["tab"][9:], a["v3"][i])
        assert det["img"].shape == (ds.S, ds.S, 3) and int(det["idx"]) == i
        for sd in (1, 2, 3):
            it = ds[(i, sd)]
            assert it["tab"].shape == (25,) and int(it["idx"]) == i
            assert np.array_equal(it["tab"][9:], a["v3"][i]), "the 16 thermal_v3 columns must not change"
            assert not np.allclose(it["tab"][:9], a["ctx"][i]), "the 9 context columns are recomputed under jitter"
            n_changed += 1
            assert it["img"].shape == (ds.S, ds.S, 3) and it["img"].flags["C_CONTIGUOUS"]
            again = ds[(i, sd)]
            assert np.array_equal(again["img"], it["img"]) and np.array_equal(again["tab"], it["tab"])
    assert n_changed == 9
    # without jitter the stored context is returned untouched
    ds0, a0 = _dataset(df, p_gt=0.0, p_cand=0.0, p_rt=0.0)
    it = ds0[(0, 5)]
    assert np.array_equal(it["tab"][:9], a0["ctx"][0]) and np.array_equal(it["tab"][9:], a0["v3"][0])
    # a swapped item carries the TWIN's stored features and label
    ds1, a1 = _dataset(df, p_gt=0.0, p_cand=0.0, p_rt=1.0)
    it = ds1[(0, 5)]
    j = int(a1["rt_alt"][0])
    assert j >= 0 and int(it["idx"]) == j and np.array_equal(it["tab"][9:], a1["v3"][j])
    # validation mode never swaps / jitters
    dsv = TR.CropDatasetV3(ds1.store, a1, train=False, cfg={"jitter": {"frac": 0.1, "scale": 0.1},
                           "aug": {"p_rt": 1.0, "p_gt_jitter": 1.0, "p_cand_jitter": 1.0, "p_flip": 1.0,
                                   "p_rot90": 1.0}}, geom=(ds1.S, ds1.pad, ds1.P))
    assert int(dsv[(0, 5)]["idx"]) == 0 and np.array_equal(dsv[(0, 5)]["tab"], dsv[0]["tab"])


def _pool(df, a, fold, crossfit=True):
    tr = sorted(set(df.loc[(df["split"] == "train") & (df["fold"] != fold), "stem"]))
    va = sorted(set(df.loc[(df["split"] == "train") & (df["fold"] == fold), "stem"]))
    c = {"pl": {"use_pos": True, "use_hardneg": True, "pos_weight": 0.5}, "hardneg_det_conf": 0.05,
         "hardneg_weight": 3.0, "val_max_normals": 10, "anomaly_repeat": 4}
    return TR.fold_pool(df, a["rt_alt"], fold, tr, va, c, crossfit=crossfit, seed=7), c, set(tr), set(va)


def test_fold_pool_never_leaks():
    df = _table(n_img=20, n_mod=5, n_test=10)
    a = TR.table_arrays_v3(df, ["hotspot_0"])
    stem, split, plf = df["stem"].to_numpy(), df["split"].to_numpy(), df["pl_fold"].to_numpy()
    view, sets, tgt = df["view"].to_numpy(), df["set"].to_numpy(), df["target"].to_numpy()
    for fold in range(5):
        info, c, tr, va = _pool(df, a, fold)
        train_rows = np.concatenate([info["train_anom"], info["train_pl_pos"], info["train_norm"]])
        reach = a["rt_alt"][train_rows]
        every = np.concatenate([train_rows, reach[reach >= 0], info["train_tab_rows"]])
        for i in every:
            if split[i] == "train":
                assert stem[i] in tr and stem[i] not in va
            else:
                assert plf[i] != fold, "a pseudo-label row of the held-out pl_fold entered the train pool"
        assert not set(train_rows) & set(info["val"])
        assert all(stem[i] in va for i in info["val"]) and (tgt[info["val"]] >= 0).all()
        assert (tgt[info["train_anom"]] == 1).all() and (tgt[info["train_norm"]] == 0).all()
        assert (tgt[train_rows] >= 0).all()                           # never an ambiguous / unlabelled row
        # plan = orig rows + pl rows + agc rows that no orig row reaches
        agc_in = [i for i in train_rows if view[i] == "agc"]
        reached = set(a["rt_alt"][a["rt_alt"] >= 0].tolist())
        assert agc_in and not set(agc_in) & reached
        assert set(sets[info["train_pl_pos"]]) <= {"test"} and len(info["train_pl_pos"]) > 0
        assert info["n_pl_hardneg"] > 0
        # hard-negative weights: G05 images, agc rows, detector false positives, pseudo-label hard negatives
        w = dict(zip(info["train_norm"].tolist(), info["norm_w"].tolist()))
        for i, wi in w.items():
            hard = (df.loc[i, "group"] == "G05" or view[i] == "agc" or split[i] == "test"
                    or (df.loc[i, "source"] == "cand" and df.loc[i, "f_max_anom"] >= 0.05))
            assert wi == (3.0 if hard else 1.0)
    info_all, *_ = _pool(df, a, 0, crossfit=False)
    info_cf, *_ = _pool(df, a, 0, crossfit=True)
    assert len(info_all["train_pl_pos"]) > len(info_cf["train_pl_pos"])
    try:                                                              # overlapping stem lists are refused
        TR.fold_pool(df, a["rt_alt"], 0, ["train_0000"], ["train_0000"], {"pl": {}, "hardneg_det_conf": 0.05,
                     "hardneg_weight": 3.0, "val_max_normals": 5})
        raise AssertionError("fold_pool accepted overlapping train / val stems")
    except ValueError:
        pass


def test_epoch_plan_swaps_gt_and_cand():
    df = _table(n_img=60, n_mod=6, n_test=5)
    ds, a = _dataset(df, p_gt=0.0, p_cand=0.0, p_rt=0.5, P=12, pad=2)
    info, c, tr, va = _pool(df, a, 0)
    plan = TR.epoch_plan_v3(info, 0, n_norm=600, repeat=4, salt=11, n_pl_repeat=TR.pl_repeat(c), seed=5)
    assert TR.pl_repeat(c) == 2
    items = np.array([i for i, _ in plan])
    assert (np.bincount(items, minlength=len(df))[info["train_anom"]] == 4).all()
    assert (np.bincount(items, minlength=len(df))[info["train_pl_pos"]] == 2).all()
    norm_items = items[np.isin(items, info["train_norm"])]
    assert len(norm_items) == min(600, len(info["train_norm"])) == len(set(norm_items.tolist()))
    assert plan == TR.epoch_plan_v3(info, 0, 600, 4, 11, 2, seed=5) != TR.epoch_plan_v3(info, 1, 600, 4, 11, 2, seed=5)
    sets = df["set"].to_numpy()
    stat = {"gt": [0, 0], "oof": [0, 0]}
    for i, sd in plan:
        j = int(ds[(i, sd)]["idx"])
        assert j == TR.twin_swap(i, np.random.default_rng(sd), a["rt_alt"], 0.5)
        if a["rt_alt"][i] >= 0:
            assert sets[i] in stat and j in (i, int(a["rt_alt"][i]))
            stat[sets[i]][0] += 1
            stat[sets[i]][1] += int(j != i)
        else:
            assert j == i
        assert df.loc[j, "stem"] == df.loc[i, "stem"] and df.loc[j, "target"] == df.loc[i, "target"]
    for name, (n, k) in stat.items():
        assert n > 150, (name, n)
        assert abs(k / n - 0.5) < 0.1, f"{name}: swapped {k}/{n}, expected about p_rt = 0.5"
    ds0, _ = _dataset(df, p_gt=0.0, p_cand=0.0, p_rt=0.0, P=12, pad=2)
    assert all(int(ds0[(i, sd)]["idx"]) == i for i, sd in plan[:200])


# ----------------------------------------------------------------------------- 7.4 calibration / assembly
def test_platt_fit_apply():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.2).astype(int)
    z = rng.normal(size=4000) + 2.0 * y
    p_true = 1 / (1 + np.exp(-(2.0 * z - 2.0 + np.log(0.25))))         # exact posterior of the generator
    over = 1 / (1 + np.exp(-(3.0 * INF._logit(p_true) + 1.0)))          # a distorted (over-confident) score
    par = INF.platt_fit(over, y)
    assert par["status"] == "ok" and abs(par["a"] - 1 / 3) < 0.05 and abs(par["b"] + 1 / 3) < 0.15
    cal = INF.platt_apply(over, par)
    assert np.abs(cal - p_true).mean() < 0.02 and ((cal >= 0) & (cal <= 1)).all()
    ext = INF.platt_apply(np.array([0.0, 1.0]), {"a": 50.0, "b": 0.0})      # never exactly 0 or 1
    assert 0 < ext[0] <= 1.1e-6 and 1 - 1.1e-6 <= ext[1] < 1
    assert np.all(np.diff(cal[np.argsort(over)]) >= -1e-12)             # monotone
    x = INF.platt_apply(np.array([0.2, np.nan, 0.0, 1.0]), par)
    assert np.isnan(x[1]) and np.isfinite(x[[0, 2, 3]]).all()
    one = INF.platt_fit(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0]))
    assert one["status"].startswith("identity") and one["a"] == 1.0 and one["b"] == 0.0
    assert np.allclose(INF.platt_apply(np.array([0.3, 0.7]), one), [0.3, 0.7])
    inv = INF.platt_fit(1.0 - over, y)                                  # anti-correlated score: refused
    assert inv["status"].startswith("identity")


def test_platt_crossfit_excludes_own_fold():
    rng = np.random.default_rng(1)
    n = 3000
    fold = rng.integers(0, 5, n)
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.15, n), 0.01, 0.99)
    fit = rng.random(n) < 0.7
    idx = INF.crossfit_index(fold, fit, [0, 1, 2, 3, 4])
    for k, ii in idx.items():
        assert len(ii) and (fold[ii] != k).all() and fit[ii].all()
        assert len(ii) == int((fit & (fold != k)).sum())
    cal, pars = INF.crossfit_platt(p, y, fold, fit, [0, 1, 2, 3, 4])
    assert np.isfinite(cal).all() and set(pars["folds"]) == {"0", "1", "2", "3", "4"}
    # corrupting the labels of fold 2 changes every map EXCEPT the one applied to fold 2
    y2 = y.copy()
    y2[fold == 2] = 1 - y2[fold == 2]
    cal2, pars2 = INF.crossfit_platt(p, y2, fold, fit, [0, 1, 2, 3, 4])
    assert np.array_equal(cal2[fold == 2], cal[fold == 2]) and pars2["folds"]["2"] == pars["folds"]["2"]
    assert not np.allclose(cal2[fold == 0], cal[fold == 0]) and pars2["all"] != pars["all"]
    # rows outside the fold list (test rows, fold -1) are neither fitted on nor calibrated here
    f3 = np.where(rng.random(n) < 0.1, -1, fold)
    cal3, _ = INF.crossfit_platt(p, y, f3, fit, [0, 1, 2, 3, 4])
    assert np.isnan(cal3[f3 == -1]).all() and np.isfinite(cal3[f3 >= 0]).all()
    assert all((f3[ii] >= 0).all() for ii in INF.crossfit_index(f3, fit, [0, 1, 2, 3, 4]).values())


def _calib_frame(n_arr_pos, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for view in ("orig", "agc"):
        for i in range(1500):
            arr = i % 3 == 0
            y = int(rng.random() < 0.3)
            rows.append({"split": "train", "source": "cand" if i % 5 else "gt", "view": view,
                         "domain": "IR_gray" if view == "orig" else "IR_pseudo", "target": y, "fold": i % 5,
                         "n_modules": 60 if arr else 9, "y": y, "arr": arr})
    for i in range(300):
        rows.append({"split": "test", "source": "cand", "view": "orig", "domain": "IR_pseudo" if i % 2 else "IR_gray",
                     "target": -2, "fold": -1, "n_modules": 60, "y": 0, "arr": True})
    df = pd.DataFrame(rows)
    agc_arr_pos = np.nonzero(((df["view"] == "agc") & df["arr"] & (df["source"] == "cand") & (df["target"] == 1)
                              & (df["split"] == "train")).to_numpy())[0]
    drop = agc_arr_pos[n_arr_pos:]                                     # keep exactly n_arr_pos array positives
    df.loc[drop, "target"] = 0
    y = df["target"].clip(lower=0).to_numpy()
    # array images are much less confident than the small ones: the two fit sets give different maps
    base = np.where(df["arr"].to_numpy(), 0.15, 0.5)
    p = np.clip(base + np.where(y == 1, 0.25, -0.1) + rng.normal(0, 0.05, len(df)), 0.01, 0.99)
    return df, p


def test_calibrate_pseudo_fit_set():
    cfg = dict(SC.s3(), calib_min_pos=30, calibrate="platt")
    df, p = _calib_frame(n_arr_pos=60)
    cal, info = INF.calibrate(df, {"p_anom": p, "p_vis": p, "p_tab": p}, [0, 1, 2, 3, 4], cfg)
    assert set(cal) == {"p_anom_cal", "p_vis_cal", "p_tab_cal"}
    assert info["IR_pseudo"]["fit_set"] == "array" and info["IR_gray"]["fit_set"] == "all"
    agc_c = ((df["split"] == "train") & (df["view"] == "agc") & (df["source"] == "cand")).to_numpy()
    assert info["IR_pseudo"]["n_fit"] == int((agc_c & (df["n_modules"] >= 28).to_numpy()).sum())
    assert info["IR_pseudo"]["n_fit_pos"] == 60 == info["IR_pseudo"]["n_array_pos"]
    assert info["IR_gray"]["n_fit"] == int(((df["split"] == "train") & (df["view"] == "orig")
                                            & (df["source"] == "cand")).sum())
    c = cal["p_anom_cal"]
    assert np.isfinite(c).all() and ((c >= 0) & (c <= 1)).all()
    # the map is applied to every IR_pseudo row: gt rows, non-array rows and the real pseudo-colour test rows
    te_p = ((df["split"] == "test") & (df["domain"] == "IR_pseudo")).to_numpy()
    assert np.allclose(c[te_p], INF.platt_apply(p[te_p], info["IR_pseudo"]["p_anom"]["all"]))
    te_g = ((df["split"] == "test") & (df["domain"] == "IR_gray")).to_numpy()
    assert np.allclose(c[te_g], INF.platt_apply(p[te_g], info["IR_gray"]["p_anom"]["all"]))
    k0 = ((df["split"] == "train") & (df["view"] == "agc") & (df["fold"] == 0)).to_numpy()
    assert np.allclose(c[k0], INF.platt_apply(p[k0], info["IR_pseudo"]["p_anom"]["folds"]["0"]))
    assert info["IR_pseudo"]["p_anom"]["folds"]["0"]["n"] == int((agc_c & (df["n_modules"] >= 28).to_numpy()
                                                                  & (df["fold"] != 0).to_numpy()).sum())
    # fewer array positives than calib_min_pos -> fall back to all agc candidate rows
    df2, p2 = _calib_frame(n_arr_pos=12)
    cal2, info2 = INF.calibrate(df2, {"p_anom": p2}, [0, 1, 2, 3, 4], cfg)
    agc2 = ((df2["split"] == "train") & (df2["view"] == "agc") & (df2["source"] == "cand")).to_numpy()
    assert info2["IR_pseudo"]["fit_set"] == "all" and info2["IR_pseudo"]["n_fit"] == int(agc2.sum())
    assert info2["IR_pseudo"]["n_array_pos"] == 12
    m, how = INF.pseudo_fit_mask(np.array([1, 1, 1, 1], bool), np.array([1, 1, 0, 0]), np.array([30, 5, 30, 5]), 28, 1)
    assert how == "array" and m.tolist() == [True, False, True, False]
    m, how = INF.pseudo_fit_mask(np.array([1, 1, 1, 0], bool), np.array([1, 1, 0, 1]), np.array([30, 5, 30, 40]), 28, 2)
    assert how == "all" and m.tolist() == [True, True, True, False]
    # calibrate: none -> raw copies
    raw, i0 = INF.calibrate(df, {"p_anom": p}, [0, 1], dict(cfg, calibrate="none"))
    assert np.array_equal(raw["p_anom_cal"], p) and i0["method"] == "none"


def test_test_weights_heldout():
    plf = np.array([0, 1, 2, 3, 4, 2])
    ho = np.array([0, 1, 1, 0, 1, 1], bool)
    W, used = INF.test_weights(plf, ho, [0, 1, 2, 3, 4])
    assert W[0].tolist() == [1, 1, 1, 1, 1] and W[3].tolist() == [1, 1, 1, 1, 1]
    assert W[1].tolist() == [0, 1, 0, 0, 0] and W[2].tolist() == [0, 0, 1, 0, 0] and W[4].tolist() == [0, 0, 0, 0, 1]
    assert used.tolist() == ho.tolist() and (W.sum(axis=1) >= 1).all()
    W2, used2 = INF.test_weights(plf, ho, [0, 1])                     # smoke: the held-out model may not exist
    assert W2[1].tolist() == [0, 1] and W2[2].tolist() == [1, 1] and used2.tolist() == [False, True, False] + [False] * 3
    assert (W2.sum(axis=1) >= 1).all()


def _ir_out(n=6, split="train"):
    cols = [c for c in INF.out_columns() if c not in INF.EO_FEATS + ["oof_leaky_v1"]
            and c not in set(INF.eo_ctx_cols()) - set(SC.CTX_COLS_V3)]
    rows = []
    for i in range(n):
        stem = f"{split}_{i // 3:04d}"
        r = {c: np.float32(0.25) for c in cols}
        r.update(key=C.key_of(split, "IR", stem), split=split, mod="IR", stem=stem, source="cand",
                 view="agc" if (split == "train" and i % 2) else "orig",
                 domain="IR_pseudo" if (split == "train" and i % 2) else "IR_gray", cand_id=i, gt_idx=-1,
                 cause_probs=json.dumps({"hotspot_0": 1.0}), tv_mode="base", tv_n_set=5, n_modules=5,
                 pl_heldout=False)
        rows.append(r)
    return pd.DataFrame(rows)[cols]


def _eo_v1(n=8, split="train"):
    import stage3_common as S1
    rng = np.random.default_rng(4)
    rows = []
    for i in range(n):
        stem = f"{split}_{i // 4:04d}"
        gt = split == "train" and i % 2 == 0
        r = {"key": C.key_of(split, "EO", stem), "split": split, "mod": "EO", "stem": stem,
             "source": "gt" if gt else "cand", "cand_id": -1 if gt else 100 + i, "gt_idx": i if gt else -1,
             "p_anom_convnext": 0.1, "p_anom_swin": 0.3, "p_anom": 0.2, "cause_probs": json.dumps({"crack_0": 1.0}),
             "p_vis": 0.21, "p_tab": 0.05 * i, "tv_mode": "base", "tv_n_set": 7, "v2_score": 0.0, "v2_zknn": 0.0,
             "low_res_flag": 0.0, "geo_axis_ratio": 0.0}
        r.update({f"emb_{j}": float(rng.normal()) for j in range(32)})
        r.update({c: (float(rng.normal()) if c in S1.CTX_COLS["EO"] else np.nan) for c in S1.ALL_CTX_COLS})
        r.update({c: float(rng.normal()) for c in INF.EO_FEATS})
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    return df


def test_merge_eo_keeps_v1_rows():
    for split in ("train", "test"):
        ir, eo = _ir_out(6, split), _eo_v1(8, split)
        out = INF.merge_eo(ir, eo)
        assert list(out.columns) == INF.out_columns()
        e = out[out["mod"] == "EO"]
        assert len(out) == len(ir) + len(eo) and len(e) == len(eo)
        ids = ["key", "source", "cand_id", "gt_idx"]
        assert set(map(tuple, e[ids].to_numpy())) == set(map(tuple, eo[ids].to_numpy()))
        assert sorted(e["cand_id"]) == sorted(eo["cand_id"]) and e["cand_id"].dtype == np.int64
        m = e.merge(eo, on=ids, suffixes=("", "_v1"))
        for c in ("p_anom", "p_vis", "p_tab", "p_anom_convnext", "p_anom_swin", "emb_0", "emb_31", "eo_rel_L",
                  "ctx_y_mean", "ctx_fg_frac"):
            assert np.array_equal(m[c].to_numpy(), m[f"{c}_v1"].to_numpy()), c
        assert (m["cause_probs"] == m["cause_probs_v1"]).all()
        for c in INF.P_COLS:
            assert np.array_equal(e[f"{c}_cal"].to_numpy(), e[c].to_numpy()) and e[f"{c}_cal"].dtype == np.float32
        assert (e["view"] == "orig").all() and (e["domain"] == "EO").all() and (e["n_modules"] == 0).all()
        assert (e["oof_leaky_v1"] == (split == "train")).all() and not e["pl_heldout"].any()
        assert (e[SC.V3_TABLE_COLS].to_numpy() == 0).all()
        assert e[[c for c in SC.CTX_COLS_V3 if c not in INF.eo_ctx_cols()]].isna().all().all()
        i = out[out["mod"] == "IR"]
        assert len(i) == len(ir) and not i["oof_leaky_v1"].any() and (i[INF.EO_FEATS].to_numpy() == 0).all()
        assert i[[c for c in INF.eo_ctx_cols() if c not in SC.CTX_COLS_V3]].isna().all().all()
        assert i[SC.CTX_COLS_V3].notna().all().all()
        assert not out.duplicated(["key", "view", "source", "cand_id", "gt_idx"]).any()
        assert out["pl_heldout"].dtype == bool and out["oof_leaky_v1"].dtype == bool
        assert out["tv_n_set"].dtype == np.int64 and out["p_anom_cal"].dtype == np.float32
        for c in ("v2_score", "geo_axis_ratio"):                       # v1-only IR columns are not carried over
            assert c not in out.columns
        # schema of section 7.5: every listed column is there
        need = (["key", "split", "mod", "stem", "source", "view", "domain", "cand_id", "gt_idx", "p_anom_convnext",
                 "p_anom_swin", "p_anom", "p_vis", "p_tab", "p_anom_cal", "p_vis_cal", "p_tab_cal", "cause_probs",
                 "tv_mode", "tv_n_set", "n_modules", "pl_heldout", "oof_leaky_v1"] + [f"emb_{j}" for j in range(32)]
                + SC.CTX_COLS_V3 + list(T3.FEATURE_COLS_V3) + list(T3.AUX_COLS_V3) + list(T3.LEGACY_COLS)
                + list(T3.LEVEL_COLS) + INF.EO_FEATS)
        assert not [c for c in need if c not in out.columns]
    # smoke restriction by key
    eo = _eo_v1(8, "test")
    keep = {eo["key"].iloc[0]}
    out = INF.merge_eo(_ir_out(3, "test"), eo, keys=keep)
    assert set(out.loc[out["mod"] == "EO", "key"]) == keep and (out["mod"] == "EO").sum() == int(eo["key"].isin(keep).sum())
    try:
        INF.merge_eo(_ir_out(3, "test"), eo.drop(columns=["p_tab"]))
        raise AssertionError("merge_eo accepted an EO frame without p_tab")
    except KeyError:
        pass


def test_ablation_report_shape():
    rng = np.random.default_rng(9)
    rows = []
    for view in ("orig", "agc"):
        for src in ("gt", "cand"):
            for i in range(400):
                y = int(rng.random() < 0.2)
                rows.append({"split": "train", "view": view, "source": src, "key": f"k{i % 40}",
                             "domain": "IR_gray" if view == "orig" else "IR_pseudo", "target": y if i % 17 else -1,
                             "fold": i % 5, "group": f"G0{1 + i % 4}", "n_modules": 60 if i % 2 else 8,
                             "pl_heldout": False, "f_anom_obb": 0.0, "s": y + rng.normal(0, 0.5)})
    for i in range(200):
        rows.append({"split": "test", "view": "orig", "source": "cand", "key": f"t{i % 20}",
                     "domain": "IR_pseudo" if i % 2 else "IR_gray", "target": -2, "fold": -1, "group": "",
                     "n_modules": 60, "pl_heldout": bool(i % 4 == 0), "f_anom_obb": 0.9 if i % 5 == 0 else 0.0,
                     "s": rng.normal()})
    s = pd.DataFrame(rows)
    sig = 1 / (1 + np.exp(-s["s"].to_numpy()))
    for c in ("p_anom", "p_vis", "p_tab", "p_anom_cal", "p_vis_cal", "p_tab_cal", "p_tab_v3", "p_tab_ctx",
              "p_anom_convnext", "v3_score", "v2_zknn"):
        s[c] = sig
    rep = INF.ablation_report(s, ["convnext", "swin"])
    assert set(rep["views"]) == {"orig", "agc"} and rep["views"]["agc"]["domain"] == "IR_pseudo"
    assert "p_anom_convnext" in rep["score_cols"] and "p_anom_swin" not in rep["score_cols"]
    for v in ("orig", "agc"):
        for src in ("gt", "cand"):
            b = rep["views"][v][src]
            assert set(b) == {"all", "array", "by_fold", "by_group"} and set(b["by_fold"]) == {"0", "1", "2", "3", "4"}
            assert set(b["by_group"]) == {"G01", "G02", "G03", "G04"}
            assert b["all"]["p_anom"]["auroc"] > 0.8 and b["all"]["v2_zknn"]["auprc"] is not None
            assert b["array"]["p_anom"]["n"] < b["all"]["p_anom"]["n"]
            assert b["all"]["p_anom"]["n"] == int(((s["split"] == "train") & (s["view"] == v) & (s["source"] == src)
                                                   & (s["target"] >= 0)).sum())
    t = rep["test"]["IR_pseudo"]
    assert t["n_rows"] == 100 and t["n_f_anom_obb_ge_0.5"] == 20 and 0 <= t["median_p_anom_f_anom_obb_ge_0.5"] <= 1
    json.dumps(rep)                                                    # serialisable


def test_part_rows_and_paths_stay_out_of_v1():
    for p in (SC.CROPS, SC.PREDS, SC.CKPT_ROOT, SC.OUT_OOF, SC.OUT_TEST, SC.OUT_TEST_EMB, SC.ABLATION, SC.CALIB_PATH,
              SC.PCA_PATH, SC.STATE_PATH, INF.stage_flag(), SC.pred_path("swin", 1, "oofagc")):
        assert not V.under_v1(p) and str(p).startswith(str(V.V2)), p
    assert SC.OUT_OOF == V.OOF / "crop_cls_probs.parquet" and SC.OUT_TEST == V.TEST / "crop_cls_probs.parquet"
    assert SC.ABLATION == V.DIAG / "stage3_v2_ablation.json" and SC.CALIB_PATH.name == "calib_IR.json"
    assert SC.pred_path("swin", 1, "oofagc").name == "IR_swin_fold1_oofagc.npz"
    assert INF.PARTS == ("oof", "oofagc", "test", "anchor") and SC.SETS == ("gt", "gtagc", "oof", "oofagc", "test")
    df = _table(n_img=4, n_mod=3, n_test=2)
    assert (df.loc[INF.part_rows(df, "test", 0), "set"] == "test").all()
    assert len(INF.part_rows(df, "test", 0)) == int((df["set"] == "test").sum())
    an = INF.anchor_rows(df)
    assert (df.loc[an, "set"] == "gt").all() and set(np.nonzero(((df["set"] == "gt") & (df["target"] == 1))
                                                                .to_numpy())[0]) <= set(an.tolist())
    assert np.array_equal(an, INF.anchor_rows(df))
    import sys
    v1, v2 = str(V.V1_SRC), str(V.V2_CODE / "src")
    assert sys.path.index(v2) < sys.path.index(v1), "plan_v2/src must stay ahead of plan_v1/src on sys.path"


def test_pred_ok_needs_same_rows_checkpoint_and_crop_build():
    """Regression: a crop set rebuilt with the SAME row ids (other geometry / pseudo-labels / v3 table) must not
    be served by the old prediction file."""
    df = _table(n_img=4, n_mod=3, n_test=2)
    rows = INF.part_rows(df, "test", 0)
    sig = {s_: ["2026-01-01 00:00:00", 5, "2026-01-01 00:01:00"] for s_ in SC.SETS}
    ps = INF.part_sig("test", sig)
    assert json.loads(ps) == {"test": sig["test"]}
    assert set(json.loads(INF.part_sig("oof", sig))) == {"gt", "oof"}
    assert set(json.loads(INF.part_sig("oofagc", sig))) == {"gtagc", "oofagc"}
    assert set(json.loads(INF.part_sig("anchor", sig))) == {"gt"}
    assert set(INF.PART_SETS) == set(INF.PARTS)
    SC.PREDS.mkdir(parents=True, exist_ok=True)
    path = SC.PREDS / "IR_unit_fold0_test.npz"
    base = dict(set=df["set"].to_numpy()[rows].astype(str), row=df["row"].to_numpy()[rows], model_time=np.array("t1"))
    try:
        np.savez(path, **base, crop_sig=np.array(ps))
        assert INF.pred_ok(path, df, rows, "t1", ps)
        assert not INF.pred_ok(path, df, rows, "t2", ps)                       # another checkpoint
        assert not INF.pred_ok(path, df, rows[:-1], "t1", ps)                  # other rows
        sig2 = {**sig, "test": ["2026-01-02 00:00:00", 5, "2026-01-02 00:01:00"]}
        assert not INF.pred_ok(path, df, rows, "t1", INF.part_sig("test", sig2))   # same rows, rebuilt crop set
        sig3 = {**sig, "gt": ["2026-01-02 00:00:00", 9, None]}
        assert INF.pred_ok(path, df, rows, "t1", INF.part_sig("test", sig3))       # a set the part does not read
        np.savez(path, **base)                                                 # file written before the crop_sig key
        assert not INF.pred_ok(path, df, rows, "t1", ps)
        assert not INF.pred_ok(SC.PREDS / "IR_unit_fold0_missing.npz", df, rows, "t1", ps)
    finally:
        if path.exists():
            path.unlink()


def test_set_signature_tracks_folds_and_agc_cache():
    stems = ["a", "b"]
    for name in SC.SETS:
        sig = CR.set_signature(name, stems)
        assert ("folds" in sig) == (SC.SET_SPLIT[name] == "train"), name
        assert ("agc_info" in sig) == (SC.SET_VIEW[name] == "agc"), name
        assert ("cands" in sig) == (SC.SET_SOURCE[name] == "cand"), name
        assert sig == SC.norm_sig(sig) or SC.norm_sig(sig) == SC.norm_sig(SC.norm_sig(sig))
    assert CR.set_signature("gt", stems) != CR.set_signature("gt", stems + ["c"])
    assert "pl" in CR.set_signature("test", stems) and "pl" not in CR.set_signature("oof", stems)


def test_restore_flag_of_a_skipped_model():
    d = SC.ckpt_dir("unitarch", 3)
    d.mkdir(parents=True, exist_ok=True)
    flag = "STAGE_3_TRAIN_IR_unitarch_f3"
    try:
        V.write_json(d / "DONE.json", {"best_epoch": 0, "best_score": 0.5, "ckpt_select": "last", "selected_epoch": 0,
                                       "selected_score": 0.5, "total_sec": 1.0, "peak_gb": 0.0, "time": "t",
                                       "crop_sig": SC.norm_sig(SC.crop_sig())})
        assert not V.is_done(flag)
        TR.restore_flag("unitarch", 3)
        assert V.is_done(flag)
        info = V.read_json(V.LOGS / f"{flag}.DONE")
        assert info["restored"] is True and info["selected_epoch"] == 0
        TR.restore_flag("unitarch", 3)                                         # idempotent
    finally:
        for f in (d / "DONE.json", V.LOGS / f"{flag}.DONE"):
            if f.exists():
                f.unlink()


def test_assemble_is_not_redone_on_unchanged_inputs():
    """Regression: a re-run of S3_assemble on unchanged predictions rewrote crop_cls_probs.parquet; Stage 4 / 5 key
    their resume on that file's size / mtime, so a harmless re-run cascaded into rebuilding everything downstream."""
    import os
    import time
    archs, folds = ["unitarch"], [0]
    sig = INF.assemble_signature(archs, folds, False)
    assert set(sig["preds"]) == {f"unitarch/0/{p_}" for p_ in INF.PARTS} and sig["models"] == {"unitarch/0": None}
    assert sig["cands"] is None                                              # only a smoke run cuts the EO rows
    assert SC.norm_sig(sig) == SC.norm_sig(INF.assemble_signature(archs, folds, False))
    assert SC.norm_sig(sig) != SC.norm_sig(INF.assemble_signature(archs, folds, True))
    assert SC.norm_sig(sig) != SC.norm_sig(INF.assemble_signature(archs, [0, 1], False))
    outs = INF.assemble_outputs()
    assert SC.OUT_OOF in outs and SC.OUT_TEST in outs and SC.OUT_TEST_EMB in outs and SC.STATE_PATH in outs
    assert SC.OUT_OOF.name == SC.OUT_TEST.name                               # why the outputs are keyed by full path
    pred = SC.pred_path("unitarch", 0, "test")
    made = []
    try:
        assert not INF.assemble_fresh(sig)                                   # no report yet
        for o in outs:
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_bytes(b"x")
            made.append(o)
        V.write_json(SC.REPORT, {"time": "t", "signature": SC.norm_sig(sig),
                                 "output_sigs": {str(o): SC.file_sig(o) for o in outs}})
        made.append(SC.REPORT)
        assert INF.assemble_fresh(sig)
        pred.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pred, row=np.arange(2))                                     # a prediction part appeared / changed
        made.append(pred)
        assert not INF.assemble_fresh(INF.assemble_signature(archs, folds, False))
        pred.unlink()
        assert INF.assemble_fresh(INF.assemble_signature(archs, folds, False))
        st = SC.OUT_OOF.stat()                                               # an output rewritten by something else
        os.utime(SC.OUT_OOF, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        assert not INF.assemble_fresh(sig)
        os.utime(SC.OUT_OOF, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert INF.assemble_fresh(sig)
        SC.OUT_TEST.unlink()                                                 # an output is gone
        assert not INF.assemble_fresh(sig)
        SC.OUT_TEST.write_bytes(b"x")
        SC.REPORT.write_text("{ truncated", encoding="utf-8")                # unreadable report -> re-assemble
        assert not INF.assemble_fresh(sig)
    finally:
        for f in made:
            if f.exists():
                f.unlink()


if __name__ == "__main__":
    import sys
    import traceback
    fails = 0
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            fails += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
