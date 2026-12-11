# -*- coding: utf-8 -*-
"""CPU unit tests of src/v2_preproc.py (SCHEMAS_V2.md sections 5.2, 5.3, WP-B): module scale, ir_detrend3 (warm
gradient, gain invariance, blob channel), agc_gain / agc_sim / eval_copy, scale_quads / load_scale on fake tables.
Synthetic 640x512 images of a 6x8 module grid only (no dataset).

    python tests/test_v2_preproc.py      # or: python -m pytest -q tests/test_v2_preproc.py
"""
import _env

ROOT = _env.setup()

import v2common as V  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2_preproc as VP  # noqa: E402

C = V.C
W, H = 640, 512
NC, NR = 6, 8                      # 6 columns x 8 rows of 98 x 56 px modules, 8 px gaps
CW, CH, MW, MH = 106, 64, 98, 56
DET = V.cfg()["stage1"]["detrend"]
AGC = V.cfg()["stage1"]["agc"]


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def grid():
    """(quads [48 x (4,2)], mask bool HxW, boxes [(x0, y0, x1, y1)]) - modules are separate mask components."""
    quads, boxes = [], []
    mask = np.zeros((H, W), bool)
    for r in range(NR):
        for c in range(NC):
            x0, y0 = 6 + c * CW, 4 + r * CH
            x1, y1 = x0 + MW, y0 + MH
            mask[y0:y1, x0:x1] = True
            boxes.append((x0, y0, x1, y1))
            quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64))
    return quads, mask, boxes


def to_gray(f, mask):
    g = np.zeros(mask.shape, np.uint8)
    g[mask] = np.clip(np.rint(f[mask]), 16, 255).astype(np.uint8)
    return g


def texture(mask, boxes, seed, mod_sd=0.6, pix_sd=0.5):
    """Zero-mean float scene: per-module level + pixel noise."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0.0, pix_sd, mask.shape)
    for (x0, y0, x1, y1) in boxes:
        s[y0:y1, x0:x1] += rng.normal(0.0, mod_sd)
    return s


def iqr_of(a, mask):
    q25, q75 = np.percentile(a[mask], [25, 75])
    return float(q75 - q25)


def module_median(img, box):
    x0, y0, x1, y1 = box
    return float(np.median(img[y0:y1, x0:x1]))


# ----------------------------------------------------------------------------- module scale
def test_module_scale_from_quads():
    quads, mask, _ = grid()
    sc = VP.module_scale(mask, quads)
    assert sc["scale_src"] == "quads" and sc["n_quads"] == NC * NR
    assert abs(sc["short_med"] - MH) < 1e-6 and abs(sc["long_med"] - MW) < 1e-6, sc
    g = to_gray(150 + 10 * texture(mask, grid()[2], 1), mask)
    out, info = VP.ir_detrend3(g, mask, sc, return_info=True, quads=quads)
    assert abs(info["sigma_rel"] - float(DET["sigma_mult"])) < 1e-6, info["sigma_rel"]
    assert abs(info["sigma_px"] - float(DET["sigma_mult"]) * MH) < 1e-6
    assert info["scale_src"] == "quads" and info["n_quads"] == NC * NR
    assert set(VP.DETREND_INFO_COLS) <= set(info), sorted(set(VP.DETREND_INFO_COLS) - set(info))
    assert np.isfinite(info["mm_std_pre"]) and np.isfinite(info["mm_std_post"])
    assert info["d_open"] % 2 == 1 and info["d_open"] <= int(DET["open_max_px"]) and info["d_tophat"] % 2 == 1


def test_mask_fallback_without_quads():
    quads, mask, _ = grid()
    for q in (None, [], quads[:1]):                       # fewer than scale_min_quads quads
        sc = VP.module_scale(mask, q)
        assert sc["scale_src"] == "mask", sc
        assert 0.85 * MH <= sc["short_med"] <= 1.1 * MH, sc
        assert abs(sc["long_med"] - 1.5 * sc["short_med"]) < 1e-9
    empty = VP.module_scale(np.zeros((H, W), bool), None)
    assert empty["scale_src"] == "mask" and empty["short_med"] == float(DET["scale_min_px"])
    g = to_gray(150 + 10 * texture(mask, grid()[2], 2), mask)
    out, info = VP.ir_detrend3(g, mask, return_info=True)          # scale=None -> mask fallback
    assert info["scale_src"] == "mask" and np.isnan(info["mm_std_pre"])
    assert out.shape == (H, W, 3) and out.dtype == np.uint8


def test_background_and_ranges():
    quads, mask, boxes = grid()
    g = to_gray(150 + 12 * texture(mask, boxes, 3), mask)
    out = VP.ir_detrend3(g, mask, VP.module_scale(mask, quads))
    assert not out[~mask].any(), "background must be 0 in every channel"
    assert out[..., 0][mask].min() >= 15 and out[..., 1][mask].min() >= 1
    z, info = VP.ir_detrend3(np.zeros((H, W), np.uint8), np.zeros((H, W), bool), return_info=True)
    assert not z.any() and np.isnan(info["s_norm"])
    raises(ValueError, VP.ir_detrend3, g, mask[:, :-1])
    raises(KeyError, VP.ir_detrend3, g, mask, {"short_med": 10.0})


# ----------------------------------------------------------------------------- ch1
def test_warm_gradient_vanishes_in_ch1():
    """A linear warm gradient of +30 gray levels over the right half of the image: every (normal) module stays
    within 12 levels of 128 in ch1, while its gray level differs by up to 30."""
    quads, mask, boxes = grid()
    rng = np.random.default_rng(4)
    ramp = np.clip((np.arange(W) - W / 2) / (W / 2), 0, 1) * 30.0
    f = 150.0 + rng.normal(0, 3.0, (H, W)) + ramp[None, :]
    g = to_gray(f, mask)
    out = VP.ir_detrend3(g, mask, VP.module_scale(mask, quads))
    gray_med = [module_median(g, b) for b in boxes]
    assert max(gray_med) - min(gray_med) >= 22, "the scene must contain the warm zone"
    dev = [abs(module_median(out[..., 1], b) - 128.0) for b in boxes]
    assert max(dev) <= 12.0, f"ch1 module medians deviate by up to {max(dev):.1f}"
    # the v1 channel (global median, IQR normalisation) would saturate on the warm side
    v = g[mask].astype(np.float32)
    iqr = max(float(np.subtract(*np.percentile(v, [75, 25]))), 2.0)
    v1_dev = max(abs(24.0 * (m - float(np.median(v))) / iqr) for m in gray_med)
    assert v1_dev > 3 * max(dev), (v1_dev, max(dev))


def _blob_scene(gain_iqr, seed=5):
    quads, mask, boxes = grid()
    s = texture(mask, boxes, seed)
    unit = iqr_of(s, mask)
    hot = boxes[3 * NC + 2]
    x0, y0, x1, y1 = hot
    bw = int(round(0.30 * MW * MH / 40))                  # 40 px high blob covering 30 % of the module
    blob = (slice(y0 + 8, y0 + 48), slice(x0 + 20, x0 + 20 + bw))
    s = s.copy()
    s[blob] += 1.2 * unit
    return to_gray(150.0 + gain_iqr / unit * s, mask), mask, quads, blob, hot


def test_gain_invariant_normalisation():
    """The SAME scene rendered at IQR 35 and at IQR 57 (camera gain x1.63): the ch1 rise and the ch2 response of a
    30 % hot blob agree within 15 %."""
    res = {}
    for iqr in (35.0, 57.0):
        g, mask, quads, blob, hot = _blob_scene(iqr)
        assert abs(iqr_of(g.astype(np.float32), mask) - iqr) <= 0.06 * iqr
        out, info = VP.ir_detrend3(g, mask, VP.module_scale(mask, quads), return_info=True)
        res[iqr] = (float(out[..., 1][blob].max()), float(np.percentile(out[..., 1][blob], 90)),
                    float(np.median(out[..., 2][blob])), info["s_norm"])
    (m1, p1, b1, s1), (m2, p2, b2, s2) = res[35.0], res[57.0]
    assert 1.5 < s2 / s1 < 1.76, (s1, s2)
    assert m1 < 255 and m2 < 255, "the blob must not saturate ch1 (the comparison would be trivial)"
    assert m1 - 128 > 30 and b1 > 20, (m1, b1)
    assert abs(m1 / m2 - 1) <= 0.15 and abs((m1 - 128) / (m2 - 128) - 1) <= 0.15, (m1, m2)
    assert abs((p1 - 128) / (p2 - 128) - 1) <= 0.15, (p1, p2)
    assert abs(b1 / b2 - 1) <= 0.15, (b1, b2)


# ----------------------------------------------------------------------------- ch2
def test_hot_strip_survives_ch2_and_junction_dots_do_not():
    quads, mask, boxes = grid()
    rng = np.random.default_rng(6)
    f = 150.0 + rng.normal(0, 2.0, (H, W))
    x0, y0, x1, y1 = boxes[2 * NC + 1]
    strip = (slice(y0 + 24, y0 + 32), slice(x0 + 6, x1 - 6))        # 8 px wide, along the long side
    f[strip] += 45.0
    dots = []
    for (bx0, by0, bx1, by1) in boxes:                               # a 3x3 junction-box dot in every module
        d = (slice(by0 + 6, by0 + 9), slice(bx0 + 45, bx0 + 48))
        f[d] += 70.0
        dots.append(d)
    g = to_gray(f, mask)
    out, info = VP.ir_detrend3(g, mask, VP.module_scale(mask, quads), return_info=True)
    assert info["d_open"] <= int(DET["open_max_px"]) < 8
    ch2 = out[..., 2]
    core = ch2[y0 + 26:y0 + 30, x0 + 12:x1 - 12]
    assert float(np.median(core)) >= 60, f"8 px strip lost in ch2 (median {np.median(core)})"
    other = np.ones((H, W), bool)
    other[y0:y1, x0:x1] = False
    other &= mask
    assert float(np.percentile(ch2[other], 99.5)) <= 0.25 * float(np.median(core))
    assert max(float(ch2[d].max()) for d in dots) <= 0.3 * float(np.median(core)), "junction dots must be opened away"
    # the module grid itself (bright rectangles on dark gaps) must not light up the corners
    assert float(np.percentile(ch2[other], 99.9)) < 30


# ----------------------------------------------------------------------------- AGC simulation
def _train_like(seed=7, iqr=35.0, median=166.0):
    """Train-like histogram (IQR 35 around 166) with a camera-like, spatially smooth texture: white pixel noise
    would be erased by the JPEG step and say nothing about the round trip."""
    import cv2
    quads, mask, boxes = grid()
    rng = np.random.default_rng(seed)
    s = cv2.GaussianBlur(rng.normal(0.0, 1.0, (H, W)), (0, 0), 4.0)
    s = 0.6 * s / s.std()
    for (x0, y0, x1, y1) in boxes:
        s[y0:y1, x0:x1] += rng.normal(0.0, 0.6)
    s = s - np.median(s[mask])
    return to_gray(median + iqr / iqr_of(s, mask) * s, mask), mask


def test_agc_sim_contrast_saturation_mask():
    g, mask = _train_like()
    n_free = 0
    for seed in range(8):
        g_rt, rgb, info = VP.agc_sim(g, mask, np.random.default_rng(seed), p_clip=1.0, p_ironbow=1.0)
        assert g_rt.dtype == np.uint8 and g_rt.shape == g.shape and rgb.shape == g.shape + (3,)
        assert np.array_equal(g_rt > C.BLACK_THR, mask), "agc_sim changed the foreground mask"
        assert not g_rt[~mask].any()
        assert info["k"] >= 1.0 and info["clipped"] and info["palette"] == "ironbow"
        assert AGC["iqr_target"][0] <= info["iqr_target"] <= AGC["iqr_target"][1]
        assert AGC["clip_frac"][0] <= info["clip_frac"] <= AGC["clip_frac"][1]
        assert abs(info["iqr_post"] / info["iqr_target"] - 1) <= 0.15, (seed, info["iqr_post"], info["iqr_target"])
        assert AGC["median_target"][0] - 4 <= float(np.median(g_rt[mask])) <= AGC["median_target"][1] + 4
        assert set(VP.AGC_INFO_COLS) <= set(info), sorted(set(VP.AGC_INFO_COLS) - set(info))
        if float(AGC["k2_min"]) < info["k2"] < float(AGC["k2_max"]):   # the knee is not at one of its limits
            n_free += 1
            assert abs(info["frac240_pre"] - info["clip_frac"]) <= 0.01, (seed, info["frac240_pre"], info["clip_frac"])
            assert abs(info["frac240"] - info["clip_frac"]) <= 0.03
    assert n_free >= 4, "the saturation knee was at its limit for most seeds: the test scene is not train-like"


def test_agc_never_compresses_and_is_monotone():
    g, mask = _train_like(seed=8, iqr=90.0, median=150.0)             # IQR already above every target
    out, info = VP.agc_gain(g, mask, iqr_target=57.0, clip_frac=0.06, lo_ratio=0.65, median_target=168.0)
    assert info["k"] == 1.0 and info["k_lo"] == 0.65
    g2, mask2 = _train_like(seed=9)
    out, info = VP.agc_gain(g2, mask2, iqr_target=57.0, clip_frac=0.06, lo_ratio=0.65, median_target=168.0)
    assert info["k"] > 1.5 and not out[~mask2].any() and out[mask2].min() >= 15
    order = np.argsort(g2[mask2], kind="stable")
    assert (np.diff(out[mask2][order].astype(int)) >= 0).all(), "the AGC tone curve must be monotone"
    assert abs(float(np.median(out[mask2])) - 168.0) <= 1.5
    assert abs(iqr_of(out.astype(np.float32), mask2) / 57.0 - 1) <= 0.08
    assert abs(info["frac240_pre"] - 0.06) <= 0.01
    keep, info0 = VP.agc_gain(g2, mask2, 57.0, 0.06, 0.65)            # median_target=None keeps the median
    assert abs(float(np.median(keep[mask2])) - float(np.median(g2[mask2]))) <= 1.5
    raises(ValueError, VP.agc_gain, g2, mask2, 57.0, 0.06, 0.65, {"lo_knee_q": 0.4})
    e, ie = VP.agc_gain(np.zeros((H, W), np.uint8), np.zeros((H, W), bool), 57.0, 0.06, 0.65)
    assert not e.any() and ie["k"] == 1.0


def test_agc_sim_deterministic_and_plain_roundtrip():
    g, mask = _train_like(seed=10)
    a = VP.agc_sim(g, mask, np.random.default_rng([1, 2, 3]))
    b = VP.agc_sim(g, mask, np.random.default_rng([1, 2, 3]))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    g_rt, rgb, info = VP.agc_sim(g, mask, np.random.default_rng(11), p_clip=0.0, p_ironbow=1.0)
    assert not info["clipped"] and info["k"] == 1.0 and info["k2"] == 1.0 and np.isnan(info["iqr_target"])
    assert float(np.abs(g_rt[mask].astype(int) - g[mask].astype(int)).mean()) <= 3.0, "plain colormap round trip"
    names = {VP.agc_sim(g, mask, np.random.default_rng(s), p_clip=0.0, p_ironbow=0.0)[2]["palette"] for s in range(6)}
    assert "ironbow" not in names and len(names) >= 2


def test_eval_copy_is_deterministic_per_stem():
    g, mask = _train_like(seed=12)
    a = VP.eval_copy("train_0007", g, mask)
    b = VP.eval_copy("train_0007", g, mask)
    c = VP.eval_copy("train_0008", g, mask)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    assert a[2]["palette"] == "ironbow" and a[2]["clipped"]
    assert a[2]["iqr_target"] != c[2]["iqr_target"]
    raises(ValueError, VP.eval_copy_rng, "test_330")


# ----------------------------------------------------------------------------- tables
def test_scale_quads_and_load_scale_tables():
    quads, mask, _ = grid()
    rows = []
    for i, q in enumerate(quads[:5]):
        rows.append({"key": "train/IR/image/train_0001.jpg", "split": "train", "mod": "IR", "stem": "train_0001",
                     "cand_id": 4 - i, "poly": C.poly_to_json(q), "f_vote": 1.0 if i != 1 else 0.5,
                     "mask_frac": 0.9 if i != 2 else 0.3, "f_anom_obb": 0.1 * i})
    rows.append({"key": "train/EO/image/train_0001.jpg", "split": "train", "mod": "EO", "stem": "train_0001",
                 "cand_id": 9, "poly": C.poly_to_json(quads[7]), "f_vote": 1.0, "mask_frac": 1.0, "f_anom_obb": 0.0})
    d = V.INH / "v1_eo_det_oof"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(d / "oof_candidates.parquet", index=False)
    VP._scale_table.cache_clear()
    got = VP.scale_quads("train", "train_0001")
    assert len(got) == 3, len(got)                         # low vote, low mask_frac and the EO row are dropped
    q2, fo, cid = VP.scale_quads_info("train", "train_0001")
    assert list(cid) == [0, 1, 4] and np.allclose(fo, [0.4, 0.3, 0.0])       # cand_id order
    assert np.allclose(got[0], quads[4]) and np.allclose(got[2], quads[0])
    assert VP.scale_quads("train", "train_9999") == []
    raises(FileNotFoundError, VP.scale_quads, "test", "test_001")            # the test table is not linked here
    info = pd.DataFrame([{"key": "k", "split": "train", "stem": "train_0001", "view": v, "n_quads": 3,
                          "short_med": 56.0 + j, "long_med": 98.0, "scale_src": "quads"}
                         for j, v in enumerate(("orig", "agc"))])
    V.save_df(info, V.V2_CACHE / "ir_detrend_info.parquet")
    VP._scale_cache.cache_clear()
    sc = VP.load_scale("train", "train_0001")
    assert sc == {"short_med": 56.0, "long_med": 98.0, "n_quads": 3, "scale_src": "quads"}, sc
    e = raises(KeyError, VP.load_scale, "test", "test_001")
    assert "S1_cache" in str(e)


# ----------------------------------------------------------------------------- S1_cache resume logic
def test_cache_chunk_todo_and_stage_flag():
    """Regression: (a) a chunk whose info part exists but whose image vanished must be recomputed (it used to be
    reported 'not complete yet' for ever, with exit code 0); (b) a full run that rebuilds a shared product removes
    logs/STAGE_1.DONE first, a --limit run never touches it."""
    import s1v2_cache as S1C
    wd = S1C.work_dir(0)
    stems = ["train_0001", "train_0002"]
    steps = list(S1C.STEPS)
    assert S1C.chunk_todo(wd, "train", 0, stems, steps, None, False) == steps          # nothing exists yet
    assert S1C.chunk_todo(wd, "test", 0, ["test_001"], steps, None, False) == ["gray", "detrend"]   # agc: train only
    img = np.zeros((4, 4), np.uint8)
    for st in steps:
        for f in S1C.chunk_files(st, "train", stems, None):
            V.imwrite(f, img)
    assert len(S1C.chunk_files("agc", "train", stems, None)) == 8 and S1C.chunk_files("agc", "test", stems, None) == []
    assert S1C.chunk_todo(wd, "train", 0, stems, steps, None, False) == ["detrend", "agc"]   # images, but no parts
    for st in ("detrend", "agc"):
        V.save_df(pd.DataFrame({"stem": stems}), S1C._part(wd, st, "train", 0))
    assert S1C.chunk_todo(wd, "train", 0, stems, steps, None, False) == []
    assert S1C.chunk_todo(wd, "train", 0, stems, steps, None, True) == ["gray"]              # --force: gray has no part
    V.ir_path("detrend3_agc", "train", "train_0002").unlink()
    assert S1C.chunk_todo(wd, "train", 0, stems, steps, None, False) == ["agc"]
    V.ir_path("detrend3", "train", "train_0001").unlink()
    V.ir_path("pure_gray", "train", "train_0001").unlink()
    assert S1C.chunk_todo(wd, "train", 0, stems, steps, None, False) == steps
    assert S1C.chunk_todo(wd, "train", 0, stems, ["agc"], None, False) == ["agc"]
    # the --limit tree is separate from the shared cache
    lim = S1C.limit_root()
    assert S1C.chunk_todo(S1C.work_dir(8), "train", 0, stems, steps, lim, False) == steps
    assert str(S1C.chunk_files("detrend", "train", stems, lim)[0]).startswith(str(lim))
    # stage flag
    flag = S1C.stage_flag()
    assert flag == V.MAIN_LOGS / "STAGE_1.DONE"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("{}")
    S1C.invalidate_stage_flag(8, "limit run")
    assert flag.exists()
    S1C.invalidate_stage_flag(0, "test")
    assert not flag.exists()
    S1C.invalidate_stage_flag(0, "test")                   # idempotent


if __name__ == "__main__":
    import sys
    import traceback
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception:
            failed += 1
            print(f"FAIL {n}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
