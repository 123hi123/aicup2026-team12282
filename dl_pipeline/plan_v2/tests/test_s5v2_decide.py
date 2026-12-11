# -*- coding: utf-8 -*-
"""CPU unit tests of WP-G (SCHEMAS_V2.md section 11): s5v2_decide / s5v2_engine / s5v2_search on synthetic data.

    python tests/test_s5v2_decide.py          (or: python -m pytest -q tests/test_s5v2_decide.py)

No dataset, no sentence bank: every anomaly candidate carries a Stage-4 sentence (`rsn_reason`) and the text
lookup tables are synthetic.
"""
import _env

_env.setup()
import v2common as V  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fastscore  # noqa: E402
import stage5_decide as D1  # noqa: E402

import s5v2_decide as D  # noqa: E402
import s5v2_engine as E  # noqa: E402
import s5v2_search as S  # noqa: E402

C = V.C
ZERO_W = {w: 0.0 for w in D.FUSE_W}


# ----------------------------------------------------------------------------- fixtures
def rect(x0, y0, x1, y1):
    return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]


def grid_boxes(nx=3, ny=2, x0=40, y0=60, w=120, h=90, gap=14):
    return [(x0 + i * (w + gap), y0 + j * (h + gap), x0 + i * (w + gap) + w, y0 + j * (h + gap) + h)
            for j in range(ny) for i in range(nx)]


def mask_of(boxes, shape=(512, 640)):
    m = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0):int(y1), int(x0):int(x1)] = True
    return m


def cand(cid, box, **kw):
    """One candidate row: a quad 2 px inside / shifted from its module box, module-like detector support."""
    x0, y0, x1, y1 = box
    r = {"cand_id": cid, "poly": json.dumps(rect(x0 + 2, y0 + 1, x1 - 1, y1 - 2)),
         "f_panel_seg": 0.9, "f_panel_obb": 0.85, "f_vote": 1.0, "f_max_panel": 0.9,
         "f_anom_seg": 0.0, "f_anom_obb": 0.0, "f_max_anom": 0.0, "mask_frac": 1.0, "corner_std": 0.5,
         "rel_area": 1.0, "p_anom": 0.01, "rsn_reason": "s_h0"}
    r.update(kw)
    return r


def frame(rows, key="train/IR/image/x.jpg", view="orig", domain="IR_gray"):
    df = pd.DataFrame(rows)
    df.insert(0, "domain", domain)
    df.insert(0, "view", view)
    df.insert(0, "key", key)
    return df


def labels(objs):
    return sorted(o["label"] for o in objs)


def ir_signals(**kw):
    """v2 IR signal columns of a quiet module (overridable)."""
    r = {"f_anom_obbg": 0.0, "f_panel_obbg": 0.9, "p_vis_cal": 0.02, "p_anom_cal": 0.02, "p_tab_cal": 0.02,
         "u3": 0.3, "u3_d99": 0.3, "v3_zmax": 0.5, "v3_n_nb": 5.0, "v3_d95_n": 0.1, "v3_score": 0.3}
    r.update(kw)
    return r


# ----------------------------------------------------------------------------- v1 reproduction
def _v1_scene():
    boxes = grid_boxes()
    mask = mask_of(boxes + [(500, 400, 620, 490)])            # + one module nobody detected (recovery)
    p = [0.9, 0.02, 0.55, 0.45, 0.03, 0.7]
    rows = [cand(i, b, p_anom=p[i], f_anom_seg=0.5 * p[i], f_anom_obb=0.4 * p[i], f_max_anom=0.5 * p[i])
            for i, b in enumerate(boxes)]
    x0, y0, x1, y1 = boxes[1]
    rows.append(cand(6, (x0 + 3, y0 + 2, x1 + 3, y1 + 2), f_vote=0.6, f_panel_seg=0.5, p_anom=0.02))   # duplicate
    rows.append(cand(7, (300, 300, 420, 390), mask_frac=0.1))                                        # background
    rows.append(cand(8, (boxes[0][0] + 20, boxes[0][1] + 15, boxes[0][2] - 20, boxes[0][3] - 15),
                     f_vote=0.4, f_panel_seg=0.3, f_panel_obb=0.3, f_max_panel=0.35, p_anom=0.3))    # nested
    return rows, mask


def test_v2_decide_reproduces_v1_ir_with_cls_only():
    rows, mask = _v1_scene()
    df = frame(rows)
    df["p_anom_cal"] = df["p_anom"]
    v1p = {"global": {"reason_mode": "stage4"}, "IR": {"anom_w": 1.0, "use_cls": True}}
    v2p = {"global": {"reason_mode": "stage4"},
           "IR_gray": {**ZERO_W, "w_cls": 1.0, "gate": False, "rescue": False, "w_panel_obbg": 0.0}}
    o1, m1 = D1.decide(df, mask, v1p, "IR", return_meta=True)
    o2, m2 = D.decide(df, mask, v2p, "IR_gray", return_meta=True)
    assert o1 == o2, (o1, o2)
    assert "hotspot" in labels(o2) and "solar_panel" in labels(o2) and any(m["kind"] == "rec" for m in m2)
    assert any(m["kind"] == "snap" for m in m2)
    for a, b in zip(m1, m2):
        assert a["cand_id"] == b["cand_id"] and a["kind"] == b["kind"] and a["score"] == b["score"]
        assert a["s_panel"] == b["s_panel"] and a["s_anom"] == b["s_anom"]
    # several thresholds / switches: still identical
    for extra in ({"t_anom": 0.5}, {"snap": False}, {"recover": False, "mutex": False}, {"off_px": 1.0, "t_keep": 0.5}):
        a = D1.decide(df, mask, {"global": v1p["global"], "IR": {**v1p["IR"], **extra}}, "IR")
        b = D.decide(df, mask, {"global": v2p["global"], "IR_gray": {**v2p["IR_gray"], **extra}}, "IR_gray")
        assert a == b, extra
    # the same parameters describe IR_pseudo
    assert D.decide(df, mask, {"IR_pseudo": v2p["IR_gray"]}, "IR_pseudo") == o2


def test_v2_decide_reproduces_v1_eo():
    boxes = [(100 + 400 * i, 200, 400 + 400 * i, 700) for i in range(4)]
    mask = mask_of(boxes, (1080, 1920))
    rows = [cand(i, b, p_anom=[0.9, 0.1, 0.6, 0.02][i], f_anom_seg=[0.8, 0.0, 0.5, 0.0][i],
                 f_anom_obb=[0.7, 0.1, 0.6, 0.0][i], p_anom_convnext=[0.95, 0.1, 0.5, 0.02][i],
                 p_anom_swin=[0.85, 0.1, 0.7, 0.02][i], rsn_reason="s_c0") for i, b in enumerate(boxes)]
    df = frame(rows, key="train/EO/image/x.jpg", domain="EO")
    for ir_col, v in ir_signals().items():                    # EO rows carry 0.0 in the IR columns (contract 7.5)
        df[ir_col] = 0.0
    for p in ({}, {"EO": {"t_anom": 0.3, "anom_w": 0.2, "w_cls_convnext": 0.8, "snap_cov": 0.7}}):
        o1, m1 = D1.decide(df, mask, p, "EO", return_meta=True)
        o2, m2 = D.decide(df, mask, p, "EO", return_meta=True)
        assert o1 == o2 and "crack" in labels(o2)
        assert [m["score"] for m in m1] == [m["score"] for m in m2]
        assert all(not m.get("gate_fire", False) for m in m2)


# ----------------------------------------------------------------------------- fusion / anti-veto gate
def test_gate_overrides_classifier_veto():
    boxes = grid_boxes()
    rows = [cand(i, b, **ir_signals()) for i, b in enumerate(boxes)]
    rows[2].update(f_anom_seg=0.6, f_anom_obb=0.6, f_anom_obbg=0.6, f_max_anom=0.6, u3=0.99,
                   p_anom_cal=0.02, p_vis_cal=0.02)
    df, mask = frame(rows), mask_of(boxes)
    on, m_on = D.decide(df, mask, {"IR_gray": {"gate": True}}, "IR_gray", return_meta=True)
    off, m_off = D.decide(df, mask, {"IR_gray": {"gate": False}}, "IR_gray", return_meta=True)
    hot = [m for o, m in zip(on, m_on) if o["label"] == "hotspot"]
    assert len(hot) == 1 and hot[0]["cand_id"] == 2 and hot[0]["gate_fire"] and hot[0]["n_det"] == 3
    assert abs(hot[0]["s_fuse"] - 0.4845) < 1e-9 and hot[0]["s_fuse"] < 0.5          # below t_anom: gate only
    assert abs(hot[0]["score"] - 10.5) < 1e-12                                       # 10 + max(s_fuse, t_anom)
    assert labels(off) == ["solar_panel"] * 6 and labels(on).count("solar_panel") == 5
    assert [m for m in m_off if m["cand_id"] == 2][0]["gate_fire"] is False
    # the gate needs the thermal level AND enough localisers
    assert "hotspot" not in labels(D.decide(df, mask, {"IR_gray": {"g_u": 0.995}}, "IR_gray"))
    assert "hotspot" not in labels(D.decide(df, mask, {"IR_gray": {"g_k": 3, "g_t_det": 0.7}}, "IR_gray"))
    assert "hotspot" in labels(D.decide(df, mask, {"IR_gray": {"g_k": 3}}, "IR_gray"))
    df2 = df.copy()
    df2.loc[2, "u3"] = np.nan                                 # no thermal level -> the gate cannot fire
    assert "hotspot" not in labels(D.decide(df2, mask, {}, "IR_gray"))


def test_fusion_renormalises_over_available_signals():
    boxes = grid_boxes(2, 1)
    rows = [cand(i, b, **ir_signals()) for i, b in enumerate(boxes)]
    rows[0].update(f_anom_seg=0.8, f_anom_obb=0.8, f_anom_obbg=0.8, u3=0.8,
                   p_vis_cal=np.nan, p_anom_cal=np.nan, p_tab_cal=np.nan)             # no classifier row
    df = frame(rows)
    Cd = D.prepare_candidates(df, "IR_gray")
    s = D.fuse_scores(Cd, D.resolve_params({}, "IR_gray"))
    assert abs(s[0] - 0.8) < 1e-12                           # (.15+.2+.2+.15) * .8 / .7
    exp1 = (0.15 * 0 + 0.2 * 0 + 0.2 * 0 + 0.15 * 0.02 + 0.15 * 0.02 + 0.15 * 0.3) / 1.0
    assert abs(s[1] - exp1) < 1e-12
    w = D.fuse_weights(D.resolve_params({"IR_gray": {"w_tab": 1.0}}, "IR_gray"))
    assert abs(sum(w.values()) - 1.0) < 1e-3 and w["p_tab_cal"] == 0.5
    # a table without the pure-gray branch (EO-style): the signal is unavailable, not zero
    Cd2 = D.prepare_candidates(df.drop(columns=["f_anom_obbg"]), "IR_gray")
    assert np.isnan(Cd2.sig["f_anom_obbg"]).all() and (D.det_count(Cd2, 0.25) == [2, 0]).all()


# ----------------------------------------------------------------------------- dual-condition rescue
def _rescue_scene(**hot_kw):
    boxes = grid_boxes()
    rows = [cand(i, b, **ir_signals(v3_score=0.1 + 0.05 * i)) for i, b in enumerate(boxes)]
    hot = dict(v3_zmax=10.0, v3_n_nb=5.0, v3_d95_n=1.0, u3_d99=0.99, v3_score=0.97)
    hot.update(hot_kw)
    rows[4].update(hot)
    return frame(rows), mask_of(boxes)


def _rescued(df, mask, **p):
    objs, meta = D.decide(df, mask, {"IR_gray": {"gate": False, "rescue": True, **p}}, "IR_gray", return_meta=True)
    return [m["cand_id"] for o, m in zip(objs, meta) if o["label"] == "hotspot" and m["rescued"]]


def test_rescue_truth_table():
    df, mask = _rescue_scene()
    assert _rescued(df, mask) == [4]
    objs = D.decide(df, mask, {"IR_gray": {"gate": False, "rescue": False}}, "IR_gray")
    assert "hotspot" not in labels(objs)                                             # off by default
    assert "hotspot" not in labels(D.decide(df, mask, {"IR_gray": {"gate": False}}, "IR_gray"))
    assert _rescued(*_rescue_scene(v3_n_nb=1.0)) == []                               # 2-module image (test_413)
    assert _rescued(*_rescue_scene(v3_n_nb=2.0)) == [] and _rescued(*_rescue_scene(v3_n_nb=3.0)) == [4]
    assert _rescued(*_rescue_scene(v3_d95_n=0.5)) == []                              # own rise below the floor
    assert _rescued(*_rescue_scene(u3_d99=0.9)) == []
    assert _rescued(*_rescue_scene(v3_zmax=7.9)) == []
    assert _rescued(*_rescue_scene(v3_zmax=np.nan)) == []                            # missing value fails
    # rank: another module has the higher v3_score
    df2, mask2 = _rescue_scene()
    df2.loc[1, "v3_score"] = 0.99
    assert _rescued(df2, mask2, r_rank=1) == [] and _rescued(df2, mask2, r_rank=2) == [4]
    assert _rescued(df2, mask2, r_rank=0) == [4]                                     # 0 = no rank limit
    # detector floor
    assert _rescued(df, mask, r_det=0.05) == []
    df3 = df.copy()
    df3.loc[4, "f_anom_obbg"] = 0.06
    assert _rescued(df3, mask, r_det=0.05) == [4]
    # no classifier output is involved
    df4 = df.copy()
    for c in ("p_anom_cal", "p_vis_cal", "p_tab_cal", "p_anom"):
        df4[c] = 0.0
    assert _rescued(df4, mask) == [4]
    # the rank is taken among the NON-anomaly quads: a hotspot the fusion already found does not use up a rank
    df5, mask5 = _rescue_scene()
    df5.loc[1, ["v3_score", "p_anom_cal", "p_vis_cal", "u3", "f_anom_seg", "f_anom_obb", "f_anom_obbg"]] = 0.99
    objs, meta = D.decide(df5, mask5, {"IR_gray": {"gate": False, "rescue": True, "r_rank": 1}}, "IR_gray",
                          return_meta=True)
    hot = {m["cand_id"]: (m["rescued"], m["v2_rank"]) for o, m in zip(objs, meta) if o["label"] == "hotspot"}
    assert hot == {1: (False, 1), 4: (True, 2)}               # meta v2_rank = rank among all kept quads
    Cd = D.prepare_candidates(df5, "IR_gray")
    st = D.rescue_static(Cd, D.resolve_params({}, "IR_gray"))
    assert st.tolist() == [False, False, False, False, True, False]
    assert not D.rescue_static(D.prepare_candidates(_rescue_scene(v3_n_nb=1.0)[0], "IR_gray"),
                               D.resolve_params({}, "IR_gray")).any()


# ----------------------------------------------------------------------------- geometry source
def test_geom_src_rules():
    for bad in ("edge", "nope"):
        try:
            D.check_geom_src(bad, ["mean", "consensus"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"geom_src {bad!r} outside geom_allowed must be rejected")
    assert D.check_geom_src("mean", ["mean", "consensus"]) == "mean"
    boxes = grid_boxes(2, 1)
    rows = [cand(i, b, **ir_signals()) for i, b in enumerate(boxes)]
    df = frame(rows)
    df["poly_mean"] = [json.dumps(rect(b[0] + 6, b[1] + 6, b[2] - 6, b[3] - 6)) for b in boxes]
    df["poly_er"] = df["poly"]
    off = {"snap": False, "dilate": False, "recover": False}
    pts = lambda g: D.decide(df, None, {"IR_gray": {**off, "geom_src": g}}, "IR_gray")[0]["points"]  # noqa: E731
    assert pts("consensus") == pts("edge") != pts("mean")
    assert sorted(map(tuple, pts("mean"))) == sorted(map(tuple, rect(46, 66, 154, 144)))
    try:                                                      # the requested column must exist
        D.decide(df.drop(columns=["poly_mean"]), None, {"IR_gray": {"geom_src": "mean"}}, "IR_gray")
    except ValueError:
        pass
    else:
        raise AssertionError("geom_src mean without poly_mean must raise")
    # consensus_IR.json decides the default and the allowed set
    p = D.consensus_path("IR")
    try:
        V.write_json(p, {"geom_allowed": ["mean"], "geom_src": "mean"})
        D.consensus_info.cache_clear()
        assert D.resolve_params({}, "IR_gray")["geom_src"] == "mean"
        assert D.resolve_params({}, "EO")["geom_src"] == "consensus"                 # no consensus_EO.json here
        for g in ("consensus", "edge"):
            try:
                D.resolve_params({"IR_pseudo": {"geom_src": g}}, "IR_pseudo")
            except ValueError:
                pass
            else:
                raise AssertionError(f"geom_src {g} outside geom_allowed must be rejected")
        loose = {"global": {"geom_strict": False}, "IR_gray": {"geom_src": "edge"}}
        assert D.resolve_params(loose, "IR_gray")["geom_src"] == "edge"              # report ablations only
        assert D.decide(df, None, {"IR_gray": off}, "IR_gray")[0]["points"] == pts("mean")
    finally:
        if p.exists():
            p.unlink()
        D.consensus_info.cache_clear()
    assert D.resolve_params({}, "IR_gray")["geom_src"] == "consensus"
    try:
        D.resolve_params({"IR": {"t_anom": 0.4}}, "IR_gray")
    except ValueError:
        pass
    else:
        raise AssertionError("a v1 parameter set must be rejected")


def test_resolve_params_layers():
    p = D.resolve_params({"global": {"round": 3, "t_anom": 0.9}, "IR_gray": {"t_anom": 0.4}}, "IR_gray")
    assert p["round"] == 3 and p["t_anom"] == 0.4 and p["snap_dil"] == 2.0 and p["rec_min_px"] == 20.0   # v1 IR override
    assert p["w_obb"] == 0.2 and p["g_k"] == 2 and p["r_min_nb"] == 3 and p["snap_span"] == 0.95 and p["gate"]
    q = D.resolve_params({"global": {"t_anom": 0.9}, "IR_gray": {"t_anom": 0.4}}, "IR_pseudo")
    assert q["t_anom"] == 0.9 and q["domain"] == "IR_pseudo"
    e = D.resolve_params({}, "EO")
    assert e["snap_dil"] == 3.0 and e["gate"] is False and e["w_panel_obbg"] == 0.0
    d = D.default_params()
    assert d["version"] == 2 and set(d) == {"version", "global", "EO", "IR_gray", "IR_pseudo"}
    assert "anom_w" in d["EO"] and "anom_w" not in d["IR_gray"]
    assert D.params_signature({}, "IR_gray") != D.params_signature({}, "IR_pseudo")
    assert D.params_signature({"EO": {"t_anom": 0.1}}, "IR_gray") == D.params_signature({}, "IR_gray")


def test_snap_span_parameter():
    boxes = [(40, 60, 160, 150), (164, 60, 284, 150)]         # two components 4 px apart
    mask = mask_of(boxes)
    q = (44, 62, 172, 148)                                    # 6 % of its mask pixels on the second component
    df = frame([cand(0, q, **ir_signals())])
    df.loc[0, "poly"] = json.dumps(rect(*q))
    base = {"dilate": False, "recover": False, "snap_cov": 0.6, "snap_min_iou": 0.5, "snap_dil": 4.0}
    kinds = lambda span: [m["kind"] for m in D.decide(  # noqa: E731
        df, mask, {"IR_gray": {**base, "snap_span": span}}, "IR_gray", return_meta=True)[1]]
    assert kinds(0.98) == ["det"] and kinds(0.95) == ["det"] and kinds(0.90) == ["snap"]


# ----------------------------------------------------------------------------- engine: toy set with both views
CIDS = ["crack_0", "hotspot_0", "hotspot_1"]
TABS = {
    "exact": {"s_c0": np.array([0.90, 0.30, 0.30]), "s_h0": np.array([0.30, 0.85, 0.50]),
              "s_h1": np.array([0.30, 0.45, 0.80])},
    "robust": {"s_c0": np.array([0.80, 0.30, 0.30]), "s_h0": np.array([0.30, 0.70, 0.45]),
               "s_h1": np.array([0.30, 0.40, 0.66])},
    "blend": {"s_c0": np.array([0.85, 0.30, 0.30]), "s_h0": np.array([0.30, 0.78, 0.47]),
              "s_h1": np.array([0.30, 0.42, 0.73])},
    "sub_0": {"s_c0": np.array([0.88, 0.30, 0.30]), "s_h0": np.array([0.30, 0.80, 0.50]),
              "s_h1": np.array([0.30, 0.45, 0.75])},
    "sub_1": {"s_c0": np.array([0.84, 0.30, 0.30]), "s_h0": np.array([0.30, 0.76, 0.48]),
              "s_h1": np.array([0.30, 0.44, 0.71])},
}
STEMS = ["t0001", "t0002", "t0003"]


def toy(miss_small_agc=False, drop_orig=False, small_mods=4):
    """3 stems x (EO, IR orig, IR agc). IR stem 1: array image (30 modules) with a hotspot of cause hotspot_0; stem
    2: small image with a hotspot of cause hotspot_1; stem 3: array image without anomaly. The agc view has its
    own candidate set (other cand_ids / geometry). -> dict with everything an Evaluator needs."""
    ir_boxes = grid_boxes()
    eo_boxes = [(100 + 400 * i, 200, 400 + 400 * i, 700) for i in range(4)]
    masks, gt, frames, units, n_mod = {}, {}, [], E.units_for("train", STEMS), {}
    for si, s in enumerate(STEMS):
        ke, ki = C.key_of("train", "EO", s), C.key_of("train", "IR", s)
        masks[ke], masks[ki] = mask_of(eo_boxes, (1080, 1920)), mask_of(ir_boxes)
        gt[ke] = [{"label": "solar_panel", "points": rect(*b)} for b in eo_boxes[1:]]
        gt[ke].append({"label": "crack", "points": rect(*eo_boxes[0]), "cause": "crack_0", "reason": "s_c0"})
        rows = [cand(i, b, p_anom=0.9 if i == 0 else 0.03, f_anom_seg=0.8 if i == 0 else 0.0,
                     f_anom_obb=0.8 if i == 0 else 0.0, rsn_reason="s_c0") for i, b in enumerate(eo_boxes)]
        if si == 1:
            rows[3].update(p_anom=0.95, f_anom_seg=0.9, f_anom_obb=0.9)              # a false crack
        frames.append(frame(rows, ke, "orig", "EO"))
        hot = {0: 2, 1: 4}.get(si)                            # index of the hot module (stem 3: none)
        gt[ki] = [{"label": "solar_panel", "points": rect(*b)} for j, b in enumerate(ir_boxes) if j != hot]
        if hot is not None:
            gt[ki].append({"label": "hotspot", "points": rect(*ir_boxes[hot]),
                           "cause": "hotspot_0" if si == 0 else "hotspot_1", "reason": "x"})
        hi = dict(f_anom_seg=0.9, f_anom_obb=0.9, f_anom_obbg=0.9, f_max_anom=0.9, p_vis_cal=0.9, p_anom_cal=0.9,
                  u3=0.99, rsn_reason="s_h0" if si == 0 else "s_h1")
        for view, dom in (("orig", "IR_gray"), ("agc", "IR_pseudo")):
            if view == "orig" and drop_orig:
                continue
            rows = []
            for j, b in enumerate(ir_boxes):
                # the agc view: reversed cand_ids and a 5 px shifted geometry (its own candidate set)
                cid = j if view == "orig" else len(ir_boxes) - 1 - j
                bb = b if view == "orig" else (b[0] + 5, b[1], b[2] + 5, b[3])
                r = cand(cid, bb, **ir_signals())
                if j == hot and not (view == "agc" and si == 1 and miss_small_agc):
                    r.update(hi)
                if view == "orig" and si == 2 and j == 0:
                    r.update(hi)                             # a false hotspot that exists ONLY in the orig view
                rows.append(r)
            frames.append(frame(rows, ki, view, dom))
        for view in ("orig", "agc"):
            n_mod[E.uid_of(ki, view)] = small_mods if si == 1 else 30
    df = pd.concat(frames, ignore_index=True)
    return {"units": units, "cands": E.cands_by_uid(df), "gt": gt, "masks": masks, "n_modules": n_mod, "df": df}


NOSNAP = {d: {"snap": False} for d in V.DOMAINS}              # keep the 5 px shift of the agc view in the output


def make_ev(t, workers=1, array_min=28):
    return E.Evaluator(t["units"], t["cands"], t["gt"], TABS, CIDS, workers=workers, n_modules=t["n_modules"],
                       array_min=array_min, masks=t["masks"])


def _uid_preds(ev, params):
    pm = ev.predict(params)
    return {E.uid_of(*k): v[0] for k, v in pm.items()}, {E.uid_of(*k): v[1] for k, v in pm.items()}


def test_units_and_uids():
    u = E.units_for("train", STEMS)
    assert len(u) == 9 and sorted(set(u.values())) == sorted(V.DOMAINS)
    k = C.key_of("train", "IR", "t0001")
    assert u[k] == "IR_gray" and u[k + "#agc"] == "IR_pseudo" and u[C.key_of("train", "EO", "t0001")] == "EO"
    assert E.parse_uid(k + "#agc") == (k, "agc") and E.parse_uid(k) == (k, "orig") and E.parse_uid((k, "agc")) == (k, "agc")
    assert E.uid_of(k, "agc") == k + "#agc" and E.stem_of(k + "#agc") == "t0001"
    t = toy()
    assert E.n_modules_train(t["units"], t["gt"])[k + "#agc"] == len(t["gt"][k]) == 6


def test_engine_matches_fastscore_on_both_views():
    t = toy()
    ev = make_ev(t)
    for params in (NOSNAP, {}, {"IR_pseudo": {"t_anom": 0.99, "gate": False}, "EO": {"off_px": 2.0}}):
        res = ev.evaluate(params)
        assert set(res) == set(V.DOMAINS)
        preds, _ = _uid_preds(ev, params)
        gt_uid = ev.gt
        for variant in ("exact", "robust"):
            ss = E.sent_score_fn(TABS, CIDS, variant)
            o = E.objective(res, variant, CIDS, weights=(496, 200))
            fs = E.fastscore_objective(preds, gt_uid, ss, ev.units, ev.array_uids())
            for k in ("A", "B", "B_all"):
                assert abs(o[k] - fs[k]) <= 1e-9, (k, variant, o[k], fs[k])
            # A against the public fastscore entry point, on the EO + IR_gray units only
            ka = ev.dom_uids["EO"] + ev.dom_uids["IR_gray"]
            ref = fastscore.score_submission(preds, gt_uid, ss, keys=ka)["score"]
            assert abs(o["A"] - ref) <= 1e-9
            assert abs(o["mix"] - (496 * o["A"] + 200 * o["B"]) / 696) <= 1e-12
        o3 = E.objective(res, "mean3", CIDS)
        assert 0.0 < o3["A"] <= 1.0 and 0.0 <= o3["B"] <= 1.0
    o = E.objective(ev.evaluate(NOSNAP), "exact", CIDS)
    assert o["guard_A"] and o["guard_B"] and o["A_g"] == o["A"] and 0.5 < o["A"] < 1.0 and 0.5 < o["B"] < 1.0
    assert o["A"] != o["B"]                                   # the two IR views really are different candidate sets
    # the cache is per domain: an EO change re-evaluates EO only
    n0 = dict(ev.n_evals)
    ev.evaluate({**NOSNAP, "EO": {"snap": False, "t_anom": 0.97}})
    assert ev.n_evals["EO"] == n0["EO"] + 1 and ev.n_evals["IR_gray"] == n0["IR_gray"]
    assert ev.n_evals["IR_pseudo"] == n0["IR_pseudo"]
    ev.close()


def test_ir_pseudo_never_mixes_orig_view_rows():
    t = toy()
    ev = make_ev(t)
    r = ev.eval_domain(NOSNAP, "IR_pseudo")
    assert len(r.keys) == 3 and all(k.endswith("#agc") for k in r.keys)
    assert all(not k.endswith("#agc") for k in ev.eval_domain(NOSNAP, "IR_gray").keys)
    preds, metas = _uid_preds(ev, NOSNAP)
    k3 = C.key_of("train", "IR", "t0003")
    assert labels(preds[k3]).count("hotspot") == 1 and "hotspot" not in labels(preds[k3 + "#agc"])
    k1 = C.key_of("train", "IR", "t0001")
    h_o = [(o, m) for o, m in zip(preds[k1], metas[k1]) if o["label"] == "hotspot"]
    h_a = [(o, m) for o, m in zip(preds[k1 + "#agc"], metas[k1 + "#agc"]) if o["label"] == "hotspot"]
    assert h_o[0][1]["cand_id"] == 2 and h_a[0][1]["cand_id"] == 3                   # each view its own cand_id
    assert h_o[0][1]["view"] == "orig" and h_a[0][1]["view"] == "agc" and h_a[0][1]["domain"] == "IR_pseudo"
    assert h_a[0][0]["points"][0][0] == h_o[0][0]["points"][0][0] + 5.0              # ... and its own geometry
    assert h_o[0][1]["reason_src"] == "stage4" and h_o[0][1]["vlm_src"] == "none"
    # removing every orig-view candidate changes A but neither the IR_pseudo statistics nor B
    o_full = E.objective(ev.evaluate(NOSNAP), "exact", CIDS)
    ev2 = make_ev(toy(drop_orig=True))
    r2 = ev2.eval_domain(NOSNAP, "IR_pseudo")
    assert r2.keys == r.keys and np.array_equal(r2.stats, r.stats) and np.array_equal(r2.tsum, r.tsum)
    o_drop = E.objective(ev2.evaluate(NOSNAP), "exact", CIDS)
    assert o_drop["B"] == o_full["B"] and o_drop["B_all"] == o_full["B_all"] and o_drop["A"] < o_full["A"]
    # both in-process evaluators stay usable side by side
    assert np.array_equal(ev.eval_domain({"IR_pseudo": {"snap": False, "t_anom": 0.3}}, "IR_pseudo").gcnt, r.gcnt)
    pm = ev.predict(NOSNAP, domains=("IR_pseudo",))
    assert set(pm) == {(C.key_of("train", "IR", s), "agc") for s in STEMS}
    ev.close()
    ev2.close()


def test_array_only_drops_small_images_from_tiou_not_from_text_guard():
    # (a) the small image's hotspot is detected in both views
    ev = make_ev(toy())
    k2 = C.key_of("train", "IR", "t0002") + "#agc"
    assert ev.array_info["active"] and ev.array_info["n_array"] == 2 and k2 not in ev.array_uids()
    full, arr = ev.eval_domain(NOSNAP, "IR_pseudo"), ev.eval_domain(NOSNAP, "IR_pseudo", array_only=True)
    assert len(full.keys) == 3 and len(arr.keys) == 2 and k2 not in arr.keys and arr.array.all()
    res = ev.evaluate(NOSNAP)
    o = E.objective(res, "exact", CIDS)
    preds, _ = _uid_preds(ev, NOSNAP)
    ss = E.sent_score_fn(TABS, CIDS, "exact")
    eo, ps = ev.dom_uids["EO"], ev.dom_uids["IR_pseudo"]
    tiou_arr = fastscore.f1_tiou(preds, ev.gt, keys=eo + [u for u in ps if u != k2])["F1_TIoU"]
    tiou_all = fastscore.f1_tiou(preds, ev.gt, keys=eo + ps)["F1_TIoU"]
    text_all = fastscore.f1_text(preds, ev.gt, ss, keys=eo + ps)["F1_TEXT"]
    assert abs(tiou_arr - tiou_all) > 1e-6                    # the small image does change the TIoU term
    assert abs(o["B"] - (0.7 * tiou_arr + 0.3 * text_all)) <= 1e-9
    assert abs(o["B_all"] - (0.7 * tiou_all + 0.3 * text_all)) <= 1e-9
    assert o["guard_B"] and text_all > 0 and o["sum_B_text"]["per_cause"]["hotspot_1"]["n_matched"] == 1
    ev.close()
    # (b) the small image's hotspot (the only GT of cause hotspot_1) is missed in the agc view: it is outside the
    #     TIoU term, yet the text guard - evaluated on ALL IR_pseudo images - fails
    ev = make_ev(toy(miss_small_agc=True))
    res = ev.evaluate(NOSNAP)
    o = E.objective(res, "exact", CIDS)
    preds, _ = _uid_preds(ev, NOSNAP)
    eo, ps = ev.dom_uids["EO"], ev.dom_uids["IR_pseudo"]
    tiou_arr_b = fastscore.f1_tiou(preds, ev.gt, keys=eo + [u for u in ps if u != k2])["F1_TIoU"]
    assert abs(tiou_arr_b - tiou_arr) <= 1e-12                # the array TIoU did not notice
    assert o["guard_B"] is False and o["sum_B_text"]["F1_TEXT"] == 0.0
    assert abs(o["B"] - 0.7 * tiou_arr) <= 1e-9 and abs(o["B_g"] - (o["B"] - 1.0)) <= 1e-12
    assert o["guard_A"] and o["A_g"] == o["A"]                # the orig view still matches it
    arr_only = {"EO": res["EO"], "IR_pseudo": ev.eval_domain(NOSNAP, "IR_pseudo", array_only=True)}
    assert E.summarize(arr_only, None, "exact", CIDS)["guard_ok"]     # ... which a pure array evaluation would hide
    ev.close()
    # (c) no hotspot GT in the array subset (smoke key sets): the filter is ignored, with a reason
    ev = make_ev(toy(), array_min=1000)
    assert not ev.array_info["active"] and "ignored" in ev.array_info["why"] and len(ev.array_uids()) == 3
    assert len(ev.eval_domain(NOSNAP, "IR_pseudo", array_only=True).keys) == 3
    ev.close()
    ev = E.Evaluator(toy()["units"], toy()["cands"], toy()["gt"], TABS, CIDS, workers=1, masks=toy()["masks"])
    assert not ev.array_info["active"] and len(ev.array_uids()) == 3
    ev.close()


def test_subset_stats_and_missing_domains():
    t = toy()
    ev = make_ev(t)
    res = ev.evaluate(NOSNAP)
    s = E.subset_stats(res, "mix", "exact", CIDS, 6, 0.67, 2026)
    assert len(s["values"]) == 6 and 0.0 <= s["min"] <= s["p10"] <= max(s["values"]) <= 1.0
    s2 = E.subset_stats(res, "mix", "exact", CIDS, 6, 0.67, 2026)
    assert s == s2                                            # seeded
    one = E.subset_stats(res, "B", "exact", CIDS, 3, 0.5, 1, group_of={x: "g" for x in STEMS})
    full = E.objective(res, "exact", CIDS)["B"]
    assert all(abs(v - round(full, 5)) < 1e-9 for v in one["values"])                # one group = all images
    oA = E.objective({"EO": res["EO"], "IR_gray": res["IR_gray"]}, "exact", CIDS)
    assert oA["B"] is None and oA["mix"] == oA["A"] and oA["B_g"] is None
    oB = E.objective({"IR_pseudo": res["IR_pseudo"]}, "exact", CIDS)
    assert oB["A"] is None and oB["mix"] == oB["B"]
    c = E.compact_objective(E.objective(res, "exact", CIDS))
    json.dumps(c)
    assert c["sum_A"]["n_images"] == 6 and c["sum_B_text"]["n_images"] == 6 and c["sum_B_array"]["n_images"] == 5
    ev.close()


def test_rescue_shortcut_is_exact():
    """Evaluating the rescue grid through the per-worker rescue-off store equals the plain evaluation."""
    t = toy()
    df = t["df"].copy()
    k1, k3 = C.key_of("train", "IR", "t0001"), C.key_of("train", "IR", "t0003")
    for k, cid, z in ((k1, 5, 9.0), (k3, 1, 13.0)):           # two rescue-eligible quiet modules (agc view)
        m = (df["key"] == k) & (df["view"] == "agc") & (df["cand_id"] == cid)
        df.loc[m, ["v3_zmax", "v3_d95_n", "u3_d99", "v3_score"]] = [z, 1.0, 0.99, 0.9]
    t["cands"] = E.cands_by_uid(df)
    grid = [{"snap": False, "rescue": on, "r_z": z, "r_rank": rk} for on in (False, True) for z in (8.0, 12.0, 20.0)
            for rk in (1, 2)]
    grid += [{"snap": False, "rescue": True, "r_z": 8.0, "t_anom": 0.3}]         # another base parameter set
    try:
        E.RESCUE_SHORTCUT = True
        fast = make_ev(t)
        a = [fast.eval_domain({"IR_pseudo": g}, "IR_pseudo") for g in grid]
        # one rescue-off store per base parameter set; the second holds only the image nothing can rescue
        assert [len(v) for v in fast._g["base"].values()] == [3, 1]
        E.RESCUE_SHORTCUT = False
        slow = make_ev(t)
        b = [slow.eval_domain({"IR_pseudo": g}, "IR_pseudo") for g in grid]
        assert "base" not in slow._g
    finally:
        E.RESCUE_SHORTCUT = True
    for g, x, y in zip(grid, a, b):
        assert x.keys == y.keys and np.array_equal(x.stats, y.stats) and np.array_equal(x.tsum, y.tsum), g
        assert np.array_equal(x.tcnt, y.tcnt)
    n_hot = [int(r.stats[:, E.CLASSES.index("hotspot"), 3].sum()) for r in a]
    assert n_hot[0] == 2 and max(n_hot) == 4 and n_hot[grid.index({"snap": False, "rescue": True, "r_z": 12.0,
                                                                   "r_rank": 1})] == 3
    fast.close()
    slow.close()


def test_spawn_workers_equal_in_process():
    t = toy()
    ev1, ev2 = make_ev(t, workers=1), make_ev(t, workers=2)
    try:
        assert ev2.workers == 2 and len(ev2.procs) == 2
        for params in (NOSNAP, {"IR_gray": {"t_anom": 0.2}}):
            for d in V.DOMAINS:
                a, b = ev1.eval_domain(params, d), ev2.eval_domain(params, d)
                assert a.keys == b.keys and np.array_equal(a.stats, b.stats) and np.array_equal(a.tsum, b.tsum)
                assert np.array_equal(a.tcnt, b.tcnt) and np.array_equal(a.array, b.array)
        p1, p2 = ev1.predict(NOSNAP), ev2.predict(NOSNAP)
        assert set(p1) == set(p2) and all(p1[k][0] == p2[k][0] for k in p1)
    finally:
        ev1.close()
        ev2.close()


def test_evaluator_v1_calling_convention():
    """Evaluator(keys=<list of keys>, cands=<load_split DataFrame>, gt=None, tabs=None, cause_ids=None, workers=N):
    the predict-only construction s5v2_submit uses (arguments bound by name)."""
    t = toy()
    keys = sorted(k for k in t["units"] if not k.endswith("#agc"))            # plain keys, as for a test split
    df = t["df"][t["df"]["view"] == "orig"]
    ev = E.Evaluator(keys=keys, cands=E.cands_by_key(df), gt=None, tabs=None, cause_ids=None, workers=1,
                     masks=t["masks"])
    assert ev.units == {k: ("EO" if "/EO/" in k else "IR_gray") for k in keys} and not ev.array_info["active"]
    pm = ev.predict(NOSNAP, domains=("EO", "IR_gray", "IR_pseudo"))
    assert set(pm) == {(k, "orig") for k in keys}
    ref = make_ev(t)
    full = ref.predict(NOSNAP)
    assert all(pm[k][0] == full[k][0] for k in pm)
    ev2 = E.Evaluator(keys, df, workers=1, masks=t["masks"])                  # the DataFrame is parsed here
    assert all(ev2.predict(NOSNAP)[k][0] == pm[k][0] for k in pm)
    ev3 = E.Evaluator(keys, t["df"], workers=1, masks=t["masks"])             # agc rows are outside the units
    assert ev3.n_stray_cands == 3 and set(ev3.predict(NOSNAP)) == set(pm)
    assert E.as_units([(keys[0], "orig"), keys[-1] + "#agc"]) == {keys[0]: "EO", keys[-1] + "#agc": "IR_pseudo"}
    bad = t["df"].copy()
    bad.loc[bad["view"] == "agc", "domain"] = "IR_gray"
    try:
        E.Evaluator(t["units"], bad, workers=1, masks=t["masks"])
    except ValueError:
        pass
    else:
        raise AssertionError("candidates whose domain contradicts the unit must raise")
    for e in (ev, ev2, ev3, ref):
        e.close()


# ----------------------------------------------------------------------------- tables / frames
def test_merge_tables_on_key_view_cand_id():
    t = toy()
    cand_df = t["df"][["key", "view", "domain", "cand_id", "poly", "f_vote"]].copy()
    ki = C.key_of("train", "IR", "t0001")
    cls = pd.DataFrame({"key": [ki, ki, ki], "view": ["orig", "agc", "orig"], "cand_id": [2, 2, 2],
                        "source": ["cand", "cand", "gt"], "p_anom_cal": [0.11, 0.22, 0.99], "u3": [0.5, 0.6, 0.9],
                        "cause_probs": ['{"hotspot_0": 1.0}', '{"hotspot_1": 1.0}', "{}"], "n_modules": [6, 6, 6],
                        "emb_0": [0.0, 0.0, 0.0], "v3_zmax": [1.0, 2.0, 3.0]})
    rsn = pd.DataFrame({"key": [ki, ki, ki], "view": ["agc", "agc", "orig"], "cand_id": [2, -1, 5],
                        "source": ["cand", "cand", "gt"], "reason": ["s_h1", "filled", "gt_row"],
                        "cause_probs": ['{"hotspot_1": 1.0}', "{}", "{}"], "reason_src": ["clf+xm", "clf+xm", "v1"],
                        "vlm_src": ["none", "none", "none"], "xm_e": [True, False, False], "fill_id": [-1, 0, -1]})
    info = {}
    m = E.merge_tables(cand_df, cls, rsn, info)
    assert len(m) == len(cand_df) and "emb_0" not in m.columns and "source" not in m.columns
    row = lambda v: m[(m["key"] == ki) & (m["view"] == v) & (m["cand_id"] == 2)].iloc[0]  # noqa: E731
    assert row("orig")["p_anom_cal"] == 0.11 and row("agc")["p_anom_cal"] == 0.22    # never crossed between views
    assert row("orig")["cls_cause_probs"] == '{"hotspot_0": 1.0}' and row("agc")["v3_zmax"] == 2.0
    assert row("agc")["rsn_reason"] == "s_h1" and row("agc")["rsn_src"] == "clf+xm" and bool(row("agc")["xm_e"])
    assert pd.isna(row("orig")["rsn_reason"]) and m["rsn_reason"].notna().sum() == 1  # gt / filled rows not merged
    assert m["p_anom_cal"].notna().sum() == 2 and info["n_rsn_dup"] == 0
    cd = D.prepare_candidates(m[(m["key"] == ki) & (m["view"] == "agc")], "IR_pseudo")
    i = int(np.flatnonzero(cd.cand_id == 2)[0])
    assert cd.rsn_src[i] == "clf+xm" and cd.xm_e[i] is True and cd.reason4[i] == "s_h1" and cd.vlm_src[i] == "none"
    assert cd.rsn_src[1 - i if i < 2 else 0] is None
    try:
        E.merge_tables(pd.concat([cand_df, cand_df.iloc[:1]]), cls, rsn)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicated (key, view, cand_id) candidates must raise")
    n = E.n_modules_test({ki: "IR_gray", ki + "#agc": "IR_pseudo", "x": "EO"},
                         m.assign(mod="IR"))
    assert n == {ki: 6, ki + "#agc": 6}


def test_meta_and_image_stats_frames():
    t = toy()
    ev = make_ev(t)
    preds, metas = _uid_preds(ev, NOSNAP)
    mf = E.meta_frame_v2(preds, metas)
    assert list(mf.columns) == [c for c, _ in E.META_COLS] and len(mf) == sum(len(v) for v in preds.values())
    for c in ("view", "domain", "s_fuse", "n_det", "gate_fire", "rescued", "u3", "v3_zmax", "v3_d95_n", "geom_src",
              "reason_src", "vlm_src", "cand_id", "kind", "score", "s_panel", "s_anom", "reason", "points"):
        assert c in mf.columns
    assert set(mf["view"]) == {"orig", "agc"} and set(mf["domain"]) == set(V.DOMAINS)
    assert not mf["key"].str.contains("#").any() and (mf.loc[mf["view"] == "agc", "domain"] == "IR_pseudo").all()
    assert mf["gate_fire"].dtype == bool and mf["rescued"].dtype == bool and mf["cand_id"].dtype == np.int64
    hot = mf[mf["label"] == "hotspot"]
    assert len(hot) and hot["reason"].notna().all() and hot["s_fuse"].notna().all() and (hot["geom_src"] == "consensus").all()
    assert mf.loc[mf["domain"] == "EO", "s_fuse"].isna().all() and mf.loc[mf["label"] == "solar_panel", "reason"].isna().all()
    assert json.loads(mf["points"].iloc[0]) == preds[sorted(preds, key=E.parse_uid)[0]][0]["points"]
    pm = ev.predict(NOSNAP)                                   # (key, view) keyed input gives the same frame
    mf2 = E.meta_frame_v2({k: v[0] for k, v in pm.items()}, {k: v[1] for k, v in pm.items()})
    assert mf2.equals(mf)
    empty = E.meta_frame_v2({}, {})
    assert list(empty.columns) == list(mf.columns) and len(empty) == 0 and empty["gate_fire"].dtype == bool
    res = ev.evaluate(NOSNAP)
    st = E.image_stats_frame_v2(res, CIDS, "exact")
    assert len(st) == 9 and {"key", "view", "domain", "array", "fold", "sr_hotspot", "gt_hotspot_1",
                             "matched_hotspot_1", "tsum_crack_0"} <= set(st.columns)
    assert int(st["gt_hotspot_1"].sum()) == 2 and int((~st["array"]).sum()) == 1
    ev.close()


# ----------------------------------------------------------------------------- search rules
def test_gate_tie_rule_picks_strictest_point():
    ks, ts, us = [2, 3], [0.15, 0.25, 0.35, 0.5], [0.90, 0.95, 0.98, 0.995]
    flat = [{"g_k": k, "g_t_det": t, "g_u": u, "objective": 0.9 + 1e-6 * i}
            for i, (k, t, u) in enumerate((k, t, u) for u in us for t in ts for k in ks)]
    p = S.pick_gate(flat, 1e-4)
    assert (p["g_k"], p["g_u"], p["g_t_det"]) == (3, 0.995, 0.5)
    rows = [dict(r) for r in flat]
    for r in rows:
        if r["g_k"] == 3:
            r["objective"] -= 0.01                            # k = 3 really loses: it is no longer a tie
    p = S.pick_gate(rows, 1e-4)
    assert (p["g_k"], p["g_u"], p["g_t_det"]) == (2, 0.995, 0.5)
    rows[0]["objective"] = 0.95                               # a clear winner beats strictness
    p = S.pick_gate(rows, 1e-4)
    assert (p["g_k"], p["g_t_det"], p["g_u"]) == (rows[0]["g_k"], rows[0]["g_t_det"], rows[0]["g_u"])
    try:
        S.pick_gate([], 1e-4)
    except ValueError:
        pass
    else:
        raise AssertionError("empty grid must raise")


def test_variant_helpers_and_spaces():
    mk = lambda z, obj, matched, guard=True: {"r_z": z, "r_d95n": 0.75, "r_u": 0.98, "r_rank": 2, "r_det": 0.0,  # noqa: E731
                                              "objective": obj, "guard_ok": guard, "matched": matched,
                                              "recall": matched / 10.0}
    rows = [mk(4.0, 0.80, 9), mk(6.0, 0.89, 8), mk(8.0, 0.90, 8), mk(12.0, 0.91, 7), mk(5.0, 0.95, 10, guard=False)]
    r, feas = S.pick_rescue_cliff(rows, 0.88)
    assert feas and r["r_z"] == 8.0                           # best recall within the budget; tie -> higher objective
    r, feas = S.pick_rescue_cliff(rows, 0.99)
    assert not feas and r["r_z"] == 12.0                      # nothing feasible: the best guarded objective
    assert S.pick_rescue_cliff([], 0.5) == (None, False)
    assert S.t_grid(0.5, 0.02, 0.4, True)[0] == 0.5 and S.t_grid(0.5, 0.02, 0.4, True)[-1] == 0.9
    assert S.t_grid(0.2, 0.02, 0.4, False)[0] == 0.05 and S.t_grid(0.2, 0.02, 0.4, False)[-1] == 0.2
    have = {s: True for s in D.SIGNALS}
    sp = S.ir_space(["mean", "consensus"], "consensus", have, True)
    names = [s.name for s in sp]
    assert names[0] == "geom_src" and sp[0].choices == ("consensus", "mean") and "snap" not in names
    assert set(D.FUSE_W) <= set(names) and {"snap_span", "snap_dil", "snap_other", "w_panel_obbg", "t_anom"} <= set(names)
    assert "geom_src" not in [s.name for s in S.ir_space(["mean"], "mean", have, True)]
    sp2 = S.ir_space(["mean"], "mean", {**have, "p_tab_cal": False, "f_panel_obbg": False}, False)
    assert "w_tab" not in [s.name for s in sp2] and "snap" in [s.name for s in sp2]
    keys = ["snap_cov", "snap_min_iou", "snap_dil", "snap_other", "snap_span", "off_px", "off_rel", "off_mask_px"]
    assert sorted(s.name for s in S.eo_space(True, keys, True, True)) == sorted(keys)   # frozen EO: geometry only
    assert "t_anom" in [s.name for s in S.eo_space(False, keys, True, True)]
    try:
        S.eo_space(True, ["nope"], True, True)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown EO search key must raise")
    dil = [s for s in sp if s.name == "snap_dil"][0]
    assert S.snap_value(dil, 2) == 2.0 and S.snap_value(dil, 2.6) == 3.0 and S.snap_value(sp[0], "edge") == "consensus"
    d = D.default_params()
    for s in sp:                                              # every searched IR parameter has a default on its grid
        v = S.snap_value(s, d["IR_gray"][s.name] if s.name != "geom_src" else "consensus")
        assert v in s.choices if s.kind == "c" else s.lo - 1e-9 <= v <= s.hi + 1e-9, s.name
    p = S.set_dom({"IR_gray": {"a": 1}}, "IR_gray", b=2)
    assert p == {"IR_gray": {"a": 1, "b": 2}} and S.BLOCK_OBJ == {"EO": "A", "IR_gray": "A", "IR_pseudo": "B"}
    assert S.STATE_VERSION == 20 and S.STEPS == ("search", "refine", "select", "gate", "rescue", "ablate",
                                                 "variants", "final")


class _Sink:
    def write(self, s):
        return len(s)

    def flush(self):
        pass

    def close(self):
        pass


def fake_ctx(t, **s5_over):
    """A Ctx without table loading: the toy evaluator + the real config (small grids)."""
    ctx = object.__new__(S.Ctx)
    ctx.s5 = V.deep_merge(E.s5(), {"n_subsets": 2, "gate": {"k": [2, 3], "t_det": [0.25, 0.5], "u_min": [0.95, 0.98]},
                                   "rescue": {"z_min": [8.0, 12.0], "d95n_min": [0.75], "u_min": [0.98],
                                              "rank_max": [1, 2], "det_min": [0.0]}, **s5_over})
    ctx.ev = make_ev(t)
    ctx.variant, ctx.cids, ctx.weights, ctx.seed = "exact", CIDS, (496.0, 200.0), 2026
    ctx.domains = list(ctx.ev.domains)
    ctx.segment_of = {x: "one" for x in STEMS}                # one sampling group: subset p10 = the full objective
    ctx.have = {d: {s: True for s in D.SIGNALS} for d in V.DOMAINS}
    ctx.info = {"domains": {d: {"cover_poly_mean": 0.0, "cover_poly_er": 0.0} for d in V.DOMAINS}}
    ctx.force_snap, ctx.n_eval, ctx._evals = True, 0, _Sink()
    return ctx


def test_search_steps_on_toy():
    t = toy()
    ctx = fake_ctx(t)
    try:
        # primary: IR_pseudo relies on the gate (t_anom above every s_fuse)
        st = {"primary": {"version": 2, "global": {}, "EO": {"snap": False}, "IR_gray": {"snap": False},
                          "IR_pseudo": {"snap": False, "t_anom": 0.95}}}
        o0, _ = ctx.score(st["primary"])
        assert o0["guard_B"] and ctx.hot(o0, "IR_pseudo")["matched"] == 2
        S.step_gate(ctx, st)
        g = st["gate"]["IR_pseudo"]
        assert g["gate"] and g["objective_gate_off"] < g["pick"]["objective"] - 0.5      # gate off loses the guard
        r = D.resolve_params(st["primary"], "IR_pseudo")
        assert (r["g_k"], r["g_u"], r["g_t_det"]) == (3, 0.98, 0.5) and r["gate"]          # flat grid -> strictest
        assert D.resolve_params(st["primary"], "IR_gray")["gate"]                          # tie with gate off: on
        S.step_rescue(ctx, st)
        assert not st["rescue"]["IR_pseudo"]["primary"]["enabled"] and st["rescue"]["IR_pseudo"]["n_grid"] == 4
        assert D.resolve_params(st["primary"], "IR_pseudo")["rescue"] is False
        S.step_variants(ctx, st)
        hp, cs = st["high_prec"], st["cliff_safe"]
        vr = st["variants"]["high_prec"]["IR_pseudo"]
        rh = D.resolve_params(hp, "IR_pseudo")
        # gate off above t = 0.95 finds nothing; the search covers lower thresholds and stays within the budget
        assert vr["feasible"] and vr["attempt"] == "configured" and rh["gate"] is False and rh["rescue"] is False
        assert rh["t_anom"] < 0.92 and vr["attempts"][0]["both_directions"]
        oh, _ = ctx.score(hp)
        assert oh["guard_B"] and oh["B"] >= o0["B"] * 0.98 and oh["guard_A"] and oh["A"] >= o0["A"] * 0.98
        vg = st["variants"]["high_prec"]["IR_gray"]           # primary's gate on, default threshold: raise only
        assert vg["feasible"] and D.resolve_params(hp, "IR_gray")["t_anom"] >= 0.5
        rc = D.resolve_params(cs, "IR_pseudo")
        assert rc["gate"] and rc["rescue"] and rc["r_z"] == 12.0 and rc["r_rank"] == 1     # strictest feasible point
        assert rc["t_anom"] <= 0.95 and st["variants"]["cliff_safe"]["IR_pseudo"]["feasible"]
        oc, _ = ctx.score(cs)
        assert oc["guard_B"] and oc["B"] >= o0["B"] * 0.98
        assert hp["EO"] == st["primary"]["EO"] and cs["EO"] == st["primary"]["EO"]         # EO is never touched
        S.step_ablate(ctx, st)
        ids = {d: [r["id"] for r in rows] for d, rows in st["ablation"].items()}
        assert ids["EO"][0] == "full" and "gate_off" not in ids["EO"] and "snap_on" in ids["EO"]
        assert {"gate_off", "rescue_on", "gate_rescue_off", "detector_only", "classifier_only", "no_u3",
                "equal_fusion"} <= set(ids["IR_pseudo"])
        assert not any(i.startswith("geom_") for i in ids["IR_gray"])                      # no poly_mean / poly_er here
        d = {r["id"]: r for r in st["ablation"]["IR_pseudo"]}
        assert d["full"]["delta"] == 0.0 and d["gate_off"]["delta"] < -0.5 and not d["gate_off"]["guard_ok"]
        json.dumps(st, default=C._json_default)
    finally:
        ctx.close()


def _veto_toy(fp_p: float):
    """The classifier vetoes the only hotspot of cause hotspot_1 in the agc view (gate-only detection) while
    classifier false alarms without localiser support score `fp_p`."""
    t = toy()
    df = t["df"].copy()
    k2, k3 = C.key_of("train", "IR", "t0002"), C.key_of("train", "IR", "t0003")
    hot = (df["key"] == k2) & (df["view"] == "agc") & (df["u3"] > 0.9)
    assert int(hot.sum()) == 1
    df.loc[hot, ["p_anom_cal", "p_vis_cal"]] = 0.02
    for k in (k2, k3):
        fp = (df["key"] == k) & (df["view"] == "agc") & df["cand_id"].isin([0, 1, 2, 3]) & (df["u3"] < 0.9)
        df.loc[fp, ["p_anom_cal", "p_vis_cal"]] = fp_p
    t["cands"] = E.cands_by_uid(df)
    return t


def test_high_prec_never_leaves_the_loss_budget():
    """Without the gate no threshold keeps the vetoed hotspot (the text guard fails): high_prec falls back to
    primary's gate, and to primary's unchanged parameters when even that has no feasible threshold."""
    for fp_p, t0, expect in ((0.90, 0.95, "primary_gate"), (0.95, 0.97, "primary_unchanged")):
        ctx = fake_ctx(_veto_toy(fp_p))
        try:
            st = {"primary": {"version": 2, "global": {}, "EO": {"snap": False}, "IR_gray": {"snap": False},
                              "IR_pseudo": {"snap": False, "t_anom": t0, "gate": True, **ZERO_W, "w_cls": 1.0}}}
            o0, _ = ctx.score(st["primary"])
            assert o0["guard_B"] and ctx.hot(o0, "IR_pseudo")["matched"] == 2
            S.step_variants(ctx, st)
            vr = st["variants"]["high_prec"]["IR_pseudo"]
            rh = D.resolve_params(st["high_prec"], "IR_pseudo")
            assert [a["attempt"] for a in vr["attempts"]] == ["configured", "primary_gate"], vr["attempts"]
            assert vr["attempts"][0]["feasible"] is False and vr["attempt"] == expect, (expect, vr["attempt"])
            assert rh["gate"] is True and rh["rescue"] is False and rh["t_anom"] == t0
            oh, _ = ctx.score(st["high_prec"])
            assert oh["guard_B"] and oh["B"] >= o0["B"] * 0.98
            assert D.resolve_params(st["cliff_safe"], "IR_pseudo")["gate"] is True
        finally:
            ctx.close()


def test_high_prec_never_lowers_precision_below_primary():
    """Regression: with primary's gate on, the gate-off line search also covers thresholds BELOW primary's. A point
    there can be within the loss budget and still have a lower hotspot precision than primary (a classifier false
    alarm that primary's high threshold rejected) - such an attempt must not become the `high_prec` variant."""
    t = toy()
    df = t["df"].copy()
    k2, k3 = C.key_of("train", "IR", "t0002"), C.key_of("train", "IR", "t0003")
    hot = (df["key"] == k2) & (df["view"] == "agc") & (df["u3"] > 0.9)
    assert int(hot.sum()) == 1
    df.loc[hot, ["p_anom_cal", "p_vis_cal"]] = 0.6           # only cause-hotspot_1 GT: needs the gate or t <= 0.6
    fp = (df["key"] == k3) & (df["view"] == "agc") & (df["cand_id"] == 3) & (df["u3"] < 0.9)
    assert int(fp.sum()) == 1
    df.loc[fp, ["p_anom_cal", "p_vis_cal"]] = 0.7            # classifier false alarm on an ARRAY image
    t["cands"] = E.cands_by_uid(df)
    ctx = fake_ctx(t, variants={"high_prec": {"max_loss": 0.3}})
    try:
        st = {"primary": {"version": 2, "global": {}, "EO": {"snap": False}, "IR_gray": {"snap": False},
                          "IR_pseudo": {"snap": False, "t_anom": 0.95, "gate": True, **ZERO_W, "w_cls": 1.0}}}
        o0, _ = ctx.score(st["primary"])
        p0 = ctx.hot(o0, "IR_pseudo")["P"]
        assert o0["guard_B"] and p0 > 0.8
        # the trap exists: gate off at t = 0.6 is inside the loss budget but emits the false alarm
        ot, _ = ctx.score(S.set_dom(st["primary"], "IR_pseudo", gate=False, t_anom=0.6))
        assert ot["guard_B"] and ot["B"] >= o0["B"] * 0.7 and ctx.hot(ot, "IR_pseudo")["P"] < p0 - 0.2
        S.step_variants(ctx, st)
        vr = st["variants"]["high_prec"]["IR_pseudo"]
        rh = D.resolve_params(st["high_prec"], "IR_pseudo")
        assert vr["attempts"][0]["attempt"] == "configured" and vr["attempts"][0]["feasible"], vr["attempts"]
        assert vr["attempts"][0]["precision_below_primary"] is True, vr["attempts"]
        assert vr["attempt"] in ("primary_gate", "primary_unchanged") and rh["gate"] is True, vr["attempt"]
        oh, _ = ctx.score(st["high_prec"])
        assert oh["guard_B"] and ctx.hot(oh, "IR_pseudo")["P"] >= p0 - 1e-9
        assert st["variants"]["base_hotspot_precision"]["IR_pseudo"] == round(p0, 5)
    finally:
        ctx.close()


def test_steps_never_run_on_a_stale_state():
    """Regression: after a state reset / the re-run of an earlier step, `--steps final` (or refine, variants ...)
    alone must be refused instead of working on stale or un-searched parameters."""
    assert S.missing_prior_steps("search", []) == []
    assert S.missing_prior_steps("refine", []) == ["search"]
    assert S.missing_prior_steps("final", ["search", "refine", "select", "ablate"]) == ["gate", "rescue", "variants"]
    assert S.missing_prior_steps("variants", ["search", "refine", "select", "gate", "rescue"]) == []   # ablate optional
    done = []
    for step in S.STEPS:                                      # the driver's order (all steps) is always accepted
        assert S.missing_prior_steps(step, done) == []
        done.append(step)


def test_merge_tables_warns_on_duplicated_classifier_rows():
    import contextlib
    import io
    tab = frame([cand(0, (10, 10, 60, 60)), cand(1, (80, 10, 130, 60))])
    cls = pd.DataFrame({"key": [tab["key"][0]] * 3, "view": ["orig"] * 3, "cand_id": [0, 0, 1],
                        "source": ["cand"] * 3, "p_anom_cal": [0.9, 0.1, 0.2], "u3": [0.5, 0.6, 0.7]})
    info, buf = {}, io.StringIO()
    with contextlib.redirect_stdout(buf):
        m = E.merge_tables(tab, cls, None, info)
    assert len(m) == 2 and info["n_cls_dup"] == 1 and "WARN crop_cls_probs" in buf.getvalue()
    assert m.loc[m["cand_id"] == 0, "p_anom_cal"].iloc[0] == 0.9          # the first row wins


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
