# -*- coding: utf-8 -*-
"""Tests of src/stage3_v2.py (CPU only, ~1 min; run on biglaptop):

    python tests/test_stage3_v2.py          # or: python -m pytest -q tests/test_stage3_v2.py

1. synthetic: greedy NMS / eligibility of the base set, replace / add / base modes.
2. exactness: for real train images (IR gray, IR colormap round trip, EO RAW) and ARBITRARY module sets V
   (GT set with a module dropped / a jittered quad swapped in / an extra false box), stage3_v2's per-target
   evaluation must equal thermal_v2.{ir,eo}_module_features(V) for that target (all model columns).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import common as C  # noqa: E402
import stage3_v2 as V2  # noqa: E402
import thermal_v2 as TV  # noqa: E402

CFG = dict(V2.V2_DEFAULTS)


def box(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def test_base_set_nms_and_eligibility():
    q = [box(0, 0, 10, 10), box(1, 0, 10, 10), box(30, 0, 10, 10), box(60, 0, 10, 10), box(5, 0, 10, 10)]
    f_vote = [0.5, 1.0, 1.0, 0.1, 0.75]          # #3 not eligible (vote), #0 duplicate of #1 (IoU 0.82)
    conf = [0.9, 0.8, 0.8, 0.9, 0.9]
    mf = [1.0, 1.0, 1.0, 1.0, 1.0]
    keep, how = V2.base_set(q, f_vote, conf, mf, list(range(5)), CFG)
    assert how == "filtered"
    # order: vote desc -> #1, #2 (vote 1.0, cand_id asc), #4 (0.75: IoU(#4,#1)=0.6/1.4=0.43 > .3 -> dropped), #0 dropped
    assert keep == [1, 2], keep
    keep, how = V2.base_set(q, [0.1] * 5, conf, mf, list(range(5)), CFG)   # nothing eligible -> all candidates
    assert how == "all" and len(keep) >= 2
    mf2 = [1.0, 0.2, 1.0, 1.0, 1.0]                                         # #1 off-mask: #4 (vote .75) survives
    keep, _ = V2.base_set(q, f_vote, conf, mf2, list(range(5)), CFG)
    assert keep == [2, 4], keep


def _compare(mod, img, mask, base, target, others_idx, tag):
    """stage3_v2 evaluation of `target` in V = [target] + base[others_idx] vs the library on V."""
    eng = V2.IRImage(img, mask) if mod == "IR" else V2.EOImage(img, mask)
    bm = [eng.module(q) for q in base]
    mine = eng.evaluate(eng.module(target), [bm[i] for i in others_idx])
    lib = (TV.ir_module_features if mod == "IR" else TV.eo_module_features)(
        img, [target] + [base[i] for i in others_idx], mask).iloc[0]
    for c in V2.FEAT_COLS[mod]:
        a, b = float(mine[c]), float(lib[c])
        assert np.isclose(a, b, rtol=1e-9, atol=1e-9), f"{tag}: {c} {a!r} != {b!r}"


def _images(n_per_group=2):
    G = C.groups()
    by = {}
    for s in C.stems("train"):
        by.setdefault(G[s], []).append(s)
    rng = np.random.default_rng(0)
    return [str(x) for g in sorted(by) for x in rng.choice(by[g], min(n_per_group, len(by[g])), replace=False)]


def test_exact_vs_library_on_variant_sets():
    import preproc as P
    rng = np.random.default_rng(1)
    gt = {m: C.load_gt(m) for m in C.MODS}
    n_checked = 0
    for stem in _images():
        for mod in C.MODS:
            objs = gt[mod][C.key_of("train", mod, stem)]
            if len(objs) < 3:
                continue
            base = [C.quad_from_points(o["points"]) for o in objs]
            img, mask = TV.load_image("train", mod, stem)
            variants = [img]
            if mod == "IR":
                variants.append(P.colormap_roundtrip(img, mask, np.random.default_rng(7)))
            for im in variants:
                n = len(base)
                i = int(rng.integers(n))
                side = np.sqrt(max(C.poly_area(base[i]), 1.0))
                jit = base[i] + rng.normal(0, 0.03 * side, (4, 2))
                false_box = base[i] + 0.5 * (base[i][1] - base[i][0])
                cases = [("base", base[i], [j for j in range(n) if j != i]),
                         ("replace", jit, [j for j in range(n) if j != i]),
                         ("add", jit, list(range(n))),
                         ("false_box", false_box, [j for j in range(n) if j != (i + 1) % n])]
                for tag, t, oth in cases:
                    _compare(mod, im, mask, base, t, oth, f"{mod}/{stem}/{tag}")
                    n_checked += 1
    assert n_checked >= 40, n_checked
    print(f"   exact on {n_checked} (image, module set) cases")


def test_image_rows_modes_and_verify():
    stem = _images(1)[0]
    for mod in C.MODS:
        objs = C.load_gt(mod)[C.key_of("train", mod, stem)]
        base = [C.quad_from_points(o["points"]) for o in objs]
        img, mask = TV.load_image("train", mod, stem)
        far = box(-500, -500, 10, 10)                      # outside the image: 'add'
        targets = [{"quad": base[0], "self_pos": 0}, {"quad": base[0] + 0.7, "self_pos": -1},
                   {"quad": far, "self_pos": -1}]
        rows = V2.image_rows(mod, img, mask, base, targets, CFG)   # verify=True: base set vs library
        assert [r["tv_mode"] for r in rows] == ["base", "replace", "add"], [r["tv_mode"] for r in rows]
        assert rows[0]["tv_n_set"] == len(base) == rows[1]["tv_n_set"] and rows[2]["tv_n_set"] == len(base) + 1
        for c in V2.FEAT_COLS[mod]:
            assert np.isfinite(rows[1][c]), c


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
