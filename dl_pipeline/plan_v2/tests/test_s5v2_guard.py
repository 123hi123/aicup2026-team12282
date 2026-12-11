# -*- coding: utf-8 -*-
"""CPU unit tests of WP-H (SCHEMAS_V2.md sections 9.6 / 9.7 / 11): cliff guard, count guard, fill request, sentence
constraint, cause coverage, hedge accounting, ladder, submission validity, audit / report helpers.

    python plan_v2/tests/test_s5v2_guard.py          (plain runner; also collectable by pytest)

Synthetic fixtures only (a 6-cluster sentence bank, 6 test images, hand-made v1 submissions) in the temp AICUP_ROOT
of tests/_env.py. `test_real_inherited_submissions` additionally runs the guard / ladder / writer on the REAL
inherited v1 submissions (read-only) in a child process when ~/aicup/plan_v2/inherited exists (biglaptop); it writes
only into a temp AICUP_PLAN.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import _env

ROOT = _env.setup()

GRAY = ("t001", "t002", "t003")
PSEUDO = ("t004", "t005", "t006")
STEMS = GRAY + PSEUDO
CIDS = ["crack_0", "crack_1", "hotspot_0", "hotspot_1", "hotspot_2", "hotspot_3"]
SENT = {"crack_0": "C0s", "crack_1": "C1s", "hotspot_0": "H0s", "hotspot_1": "H1s", "hotspot_2": "H2s",
        "hotspot_3": "H3s"}
HEDGE = "Hhedge"


def quad(x, y, w=40.0, h=60.0):
    return [[float(x), float(y)], [float(x + w), float(y)], [float(x + w), float(y + h)], [float(x), float(y + h)]]


def ir(stem):
    return f"test/IR/image/{stem}.jpg"


def eo(stem):
    return f"test/EO/image/{stem}.jpg"


def panel(x, y):
    return {"label": "solar_panel", "points": quad(x, y)}


def hot(x, y, reason="H0s"):
    return {"label": "hotspot", "points": quad(x, y), "reason": reason}


def _v1_subs() -> dict:
    """primary / probeB / probeC on 6 images. Per IR image a 4-panel row at x = 0, 100, 200, 300 (y = 100)."""
    base = {}
    for s in STEMS:
        base[eo(s)] = [{"label": "solar_panel", "points": quad(10, 10, 100, 150)},
                       {"label": "solar_panel", "points": quad(200, 10, 100, 150)}]
        base[ir(s)] = [panel(0, 100), panel(100, 100), panel(200, 100), panel(300, 100)]
    base[eo("t001")][1] = {"label": "crack", "points": quad(200, 10, 100, 150), "reason": "C0s"}
    prim = json.loads(json.dumps(base))
    prim[ir("t001")][0] = hot(0, 100, "H1s")                 # v1 primary gray hotspot
    prim[ir("t004")][0] = hot(0, 100, "H0s")                 # v1 primary pseudo hotspot
    pb = json.loads(json.dumps(prim))
    pb[ir("t004")][1] = hot(100, 100, HEDGE)                 # probeB pseudo additions
    pb[ir("t005")][2] = hot(200, 100, HEDGE)
    pc = json.loads(json.dumps(pb))
    pc[ir("t002")][3] = hot(300, 100, HEDGE)                 # probeC gray rescues (H0 sentence)
    pc[ir("t001")][2] = hot(200, 100, "H3s")
    return {"primary": prim, "probeB": pb, "probeC": pc}


def _write_fixture() -> None:
    """Everything the modules read, written BEFORE `import v2common` (the write guard then protects plan_v1)."""
    v1c = ROOT / "plan_v1" / "cache"
    v1c.mkdir(parents=True, exist_ok=True)
    pal = {ir(s): {"pseudo": s in PSEUDO} for s in STEMS}
    (v1c / "ir_palette_info.json").write_text(json.dumps(pal), encoding="utf-8")
    cands = [SENT[c] for c in CIDS] + [HEDGE]
    labels = [c.split("_")[0] for c in CIDS]
    S = np.full((len(cands), len(CIDS)), 0.1)
    for i, c in enumerate(CIDS):
        for j, d in enumerate(CIDS):
            if labels[i] == labels[j]:
                S[i, j] = 0.9 if i == j else 0.4
    S[-1] = [0.1, 0.1, 0.6, 0.6, 0.6, 0.6]
    np.savez(v1c / "sentence_bank.npz", sentences=np.array(cands[:-1]), labels=np.array(labels),
             freq=np.ones(len(CIDS), dtype=np.int64), sent_cluster=np.array(CIDS), F=np.eye(len(CIDS)),
             cluster_ids=np.array(CIDS), cluster_label=np.array(labels), candidates=np.array(cands),
             cand_label=np.array(labels + ["hotspot"]), cand_kind=np.array(["train"] * len(CIDS) + ["hedge"]),
             cand_src=np.array(["train"] * len(CIDS) + ["hedge"]), BS=S, S=S, S_loo=S)
    prior = {"crack_0": 0.5, "crack_1": 0.5, "hotspot_0": 0.45, "hotspot_1": 0.45, "hotspot_2": 0.05,
             "hotspot_3": 0.05}
    clusters = {c: {"members": [SENT[c]], "medoid": SENT[c], "robust_best": SENT[c], "prior": prior[c]}
                for c in CIDS}
    (v1c / "sentence_bank.json").write_text(json.dumps({"clusters": clusters}), encoding="utf-8")
    kit = ROOT / "shared_data" / "eval_kit"
    kit.mkdir(parents=True, exist_ok=True)
    keys = [f(s) for s in STEMS for f in (eo, ir)]
    (kit / "test_images.csv").write_text("filename\n" + "\n".join(keys) + "\n", encoding="utf-8")
    img = ROOT / "shared_data" / "test" / "EO" / "image"
    img.mkdir(parents=True, exist_ok=True)
    for s in STEMS:
        (img / f"{s}.jpg").touch()
    inh = ROOT / "plan_v2" / "inherited" / "v1_subs"
    inh.mkdir(parents=True, exist_ok=True)
    for name, sub in _v1_subs().items():
        (inh / f"{name}.json").write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    (ROOT / "plan_v2" / "inherited" / "v0_official_sub.json").write_text(
        json.dumps({ir("t004"): [hot(0, 100, "free text")]}), encoding="utf-8")


if "v2common" not in sys.modules:
    _write_fixture()

import v2common as V  # noqa: E402
import s5v2_guard as G  # noqa: E402
import s5v2_submit as SUB  # noqa: E402
import s5v2_audit as AUD  # noqa: E402

GP = {"iou": 0.5, "cover": 0.5}
KEYS = [f(s) for s in STEMS for f in (eo, ir)]


def resolve(pp, domain):
    return {**SUB.GATE_DEFAULTS, **pp.get(domain, {})}


def rec(cand_id, **kw):
    r = {"cand_id": cand_id, "kind": "det", "score": 1.0, "view": "orig", "guard": "", "reason_pending": False,
         "xm_e": False, "reason_src": None, "vlm_src": None, "cause_probs": None, "fill_ref": None, "fill_id": -1}
    r.update(kw)
    return r


def frame(sub, recs):
    return G.records_frame(sub, recs)


def same_pts(a, b) -> bool:
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=1e-9, rtol=0)


# ----------------------------------------------------------------------------- protected sets
def test_protected_sets():
    pc = G.protected_set("probeC_gray")
    assert list(pc.columns) == G.SET_COLS
    assert sorted(pc["key"]) == [ir("t001"), ir("t001"), ir("t002")], pc
    assert sorted(pc["origin"]) == ["probeC_rescue", "probeC_rescue", "v1_primary"]
    assert set(pc["src_reason"]) == {"H1s", "H3s", HEDGE}
    pp = G.protected_set("v1_primary_pseudo")
    assert list(pp["key"]) == [ir("t004")] and list(pp["src_reason"]) == ["H0s"]
    assert G.uniform_hedge() == HEDGE
    try:
        G.protected_set("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown set accepted")


# ----------------------------------------------------------------------------- verbatim guard
def test_apply_verbatim_replaces_overlapping_objects():
    k = ir("t001")
    # v2 emits: a panel shifted 3 px over g1 (0,100), a v2 hotspot shifted 4 px over g2 (200,100), a far panel
    sub = {k: [panel(3, 100), hot(204, 101, "H2s"), panel(300, 100)], ir("t003"): [panel(0, 100)]}
    recs = {k: [rec(0), rec(1, reason_src="vlm+clf+xm"), rec(2)], ir("t003"): [rec(0)]}
    s2, m2 = G.apply_verbatim(sub, frame(sub, recs), "probeC_gray", GP)
    assert sub[k][0]["points"] == quad(3, 100), "input mutated"
    objs = s2[k]
    assert len(objs) == 3, objs                              # far panel + the two protected objects
    assert objs[0] == panel(300, 100)
    got = {json.dumps(o["points"]): o for o in objs[1:]}
    for pts, reason in ((quad(0, 100), "H1s"), (quad(200, 100), "H3s")):
        o = got[json.dumps(pts)]
        assert o["label"] == "hotspot" and o["reason"] == reason
    mm = m2[m2["key"] == k].sort_values("obj")
    assert list(mm["reason_src"])[1:] == [G.SRC_VERBATIM] * 2 and list(mm["guard"])[1:] == ["probeC_gray"] * 2
    assert list(mm["cand_id"]) == [2, -1, -1] and not mm["reason_pending"].any()
    assert s2[ir("t003")] == [panel(0, 100)]
    cov = G.guard_coverage(s2, "probeC_gray", GP)
    assert cov["n"] == 2 and cov["n_verbatim"] == 2 and cov["verbatim_share"] == 1.0 and not cov["missing"], cov
    # t002 is not a key of this sub: skipped, not an error; coverage counts only present images
    # idempotent: a second application neither duplicates nor removes the verbatim objects
    s3, m3 = G.apply_verbatim(s2, m2, "probeC_gray", GP)
    assert len(s3[k]) == 3 and int((m3["reason_src"] == G.SRC_VERBATIM).sum()) == 2
    # a changed sentence or a moved corner is NOT verbatim
    s4 = G.copy_sub(s2)
    s4[k][1]["reason"] = "H0s"
    assert G.guard_coverage(s4, "probeC_gray", GP)["n_verbatim"] == 1
    s5 = G.copy_sub(s2)
    s5[k][1]["points"][0][0] += 0.01
    c5 = G.guard_coverage(s5, "probeC_gray", GP)
    assert c5["n_verbatim"] == 1 and c5["n_covered"] == 2 and c5["n_missing"] == 1


def test_apply_guard_relabel_append_skip():
    prot = __import__("pandas").DataFrame(
        [(ir("t004"), G.pts_json(quad(0, 100)), "H0s", "x"),        # best-IoU panel exists -> relabel
         (ir("t005"), G.pts_json(quad(100, 100)), "H2s", "x"),      # no panel there -> append
         (ir("t006"), G.pts_json(quad(200, 100)), "H3s", "x")],     # already covered by a hotspot -> skip
        columns=G.SET_COLS)
    sub = {ir("t004"): [panel(2, 101), panel(20, 100)], ir("t005"): [panel(300, 100)],
           ir("t006"): [hot(205, 100, "H1s"), panel(200, 100)]}
    recs = {ir("t004"): [rec(7), rec(8)], ir("t005"): [rec(3)], ir("t006"): [rec(1, reason_src="clf+xm"), rec(2)]}
    info = G.guard_records(sub, recs, prot, "v1_primary_pseudo", GP)
    assert info == {"n": 3, "covered": 1, "relabel": 1, "append": 1, "n_absent_keys": 0}, info
    o, m = sub[ir("t004")][0], recs[ir("t004")][0]
    assert o == {"label": "hotspot", "points": quad(2, 101), "reason": ""}           # v2 points kept
    assert m["cand_id"] == 7 and m["guard"] == "v1_primary_pseudo" and m["reason_pending"] and \
        m["guard_reason"] == "H0s" and m["fill_ref"] is None
    assert sub[ir("t004")][1]["label"] == "solar_panel"
    o, m = sub[ir("t005")][-1], recs[ir("t005")][-1]
    assert o["label"] == "hotspot" and o["points"] == quad(100, 100) and o["reason"] == ""
    assert m["cand_id"] == -1 and m["reason_pending"] and m["fill_ref"] == G.pts_json(quad(100, 100))
    assert [x["label"] for x in sub[ir("t006")]] == ["hotspot", "solar_panel"]
    assert recs[ir("t006")][0]["guard"] == ""
    # public API on a DataFrame, verbatim objects are never relabelled / removed
    sub = {ir("t004"): [panel(2, 101)], ir("t001"): [panel(300, 100)]}
    recs = {ir("t004"): [rec(7)], ir("t001"): [rec(0)]}
    s1, m1 = G.apply_verbatim(sub, frame(sub, recs), "probeC_gray", GP)
    s2, m2 = G.apply_guard(s1, m1, ["v1_primary_pseudo"], GP)
    assert s2[ir("t004")][0]["label"] == "hotspot" and s2[ir("t004")][0]["points"] == quad(2, 101)
    assert G.guard_coverage(s2, "probeC_gray", GP)["n_verbatim"] == 2
    assert G.guard_coverage(s2, "v1_primary_pseudo", GP)["n_covered"] == 1
    try:
        G.apply_guard(s1, m1, ["probeC_gray"], GP)
    except ValueError:
        pass
    else:
        raise AssertionError("probeC_gray accepted by apply_guard")


# ----------------------------------------------------------------------------- count guard
GRID = {"k": [2, 3], "t_det": [0.15, 0.25, 0.35, 0.5], "u_min": [0.90, 0.95, 0.98, 0.995]}


def gate_driven(r, base=40):
    """Fake hotspot count: a threshold part that shrinks slowly with t_anom + a gate-driven flood."""
    n = base * (1.0 - r["t_anom"])
    if r["gate"]:
        n += 4000 * (1.0 - r["g_u"]) * (0.6 - r["g_t_det"]) * (4 - r["g_k"])
    return int(round(n))


def test_count_guard_tightens_gate_before_t_anom():
    calls = []

    def count_fn(pp):
        calls.append(json.dumps(pp, sort_keys=True))
        return gate_driven(resolve(pp, "IR_pseudo"))

    p0 = {"IR_pseudo": {"t_anom": 0.5}}
    after, rec_ = SUB.count_guard(p0, count_fn, (10, 21), GRID, resolve=resolve)
    steps = [(s["param"], s["value"]) for s in rec_["steps"]]
    assert steps == [("g_u", 0.98), ("g_u", 0.995), ("g_t_det", 0.35), ("g_t_det", 0.5), ("g_k", 3),
                     ("gate", False)], steps
    assert rec_["before"] == gate_driven(resolve(p0, "IR_pseudo")) and rec_["before"] > 21
    assert all(s["n"] > 21 for s in rec_["steps"][:-1]), rec_["steps"]
    assert 10 <= rec_["after"] <= 21 and not rec_["count_guard_unreachable"]
    assert after["IR_pseudo"]["t_anom"] == 0.5 and after["IR_pseudo"]["gate"] is False
    assert rec_["params_after"]["t_anom"] == 0.5 and p0 == {"IR_pseudo": {"t_anom": 0.5}}, "input mutated"
    # stops at the FIRST count inside the range (here after two g_u notches)
    after, rec_ = SUB.count_guard(p0, count_fn, (10, 60), GRID, resolve=resolve)
    assert [(s["param"], s["value"]) for s in rec_["steps"]] == [("g_u", 0.98), ("g_u", 0.995)], rec_["steps"]
    assert after["IR_pseudo"].get("gate", True) is True
    # gate and rescue off first, only then t_anom
    after, rec_ = SUB.count_guard({"IR_pseudo": {"t_anom": 0.5, "rescue": True}}, count_fn, (10, 15), GRID,
                                  resolve=resolve)
    names = [s["param"] for s in rec_["steps"]]
    assert names[:7] == ["g_u", "g_u", "g_t_det", "g_t_det", "g_k", "gate", "rescue"], names
    assert set(names[7:]) == {"t_anom"} and 10 <= rec_["after"] <= 15 and after["IR_pseudo"]["t_anom"] > 0.5
    # too few: t_anom is lowered, the gate is not touched
    after, rec_ = SUB.count_guard({"IR_pseudo": {"t_anom": 0.9, "gate": False}}, count_fn, (10, 25), GRID,
                                  resolve=resolve)
    assert {s["param"] for s in rec_["steps"]} == {"t_anom"} and 10 <= rec_["after"] <= 25
    assert after["IR_pseudo"]["t_anom"] < 0.9
    # inside the range / disabled: nothing happens
    n0 = len(calls)
    after, rec_ = SUB.count_guard(p0, count_fn, (0, 10 ** 6), GRID, resolve=resolve)
    assert rec_["steps"] == [] and len(calls) == n0 + 1 and after == p0
    after, rec_ = SUB.count_guard(p0, count_fn, (10, 25), GRID, resolve=resolve, enable=False)
    assert rec_["steps"] == [] and rec_["enabled"] is False and rec_["after"] == rec_["before"]


def test_count_guard_unreachable():
    # a floor of guard objects that no knob removes: knobs exhausted
    after, rec_ = SUB.count_guard({"IR_pseudo": {"gate": False, "t_anom": 0.9}}, lambda pp: 500, (10, 25), GRID,
                                  resolve=resolve)
    assert rec_["count_guard_unreachable"] and rec_["after"] == 500 and rec_["steps"][-1]["value"] == 0.95
    assert after == {"IR_pseudo": {"gate": False, "t_anom": 0.9}} and rec_["kept_step"] == 0, "useless notches kept"
    # exhausted but each notch helped: the tightest state is kept
    after, rec_ = SUB.count_guard({"IR_pseudo": {"gate": False, "t_anom": 0.9}},
                                  lambda pp: int(round(10000 * (1 - resolve(pp, "IR_pseudo")["t_anom"]))), (10, 25),
                                  GRID, resolve=resolve)
    assert rec_["count_guard_unreachable"] and rec_["after"] == 500 and after["IR_pseudo"]["t_anom"] == 0.95
    # the guard sets alone exceed the range: reported at once, no notch is spent (the variant keeps its params)
    p1 = {"IR_pseudo": {"t_anom": 0.5}}
    after, rec_ = SUB.count_guard(p1, lambda pp: 500, (10, 25), GRID, resolve=resolve, floor_fn=lambda pp: 400)
    assert rec_["count_guard_unreachable"] and rec_["steps"] == [] and rec_["guard_floor"] == 400 and after == p1
    after, rec_ = SUB.count_guard(p1, lambda pp: gate_driven(resolve(pp, "IR_pseudo")), (10, 60), GRID,
                                  resolve=resolve, floor_fn=lambda pp: 5)
    assert not rec_["count_guard_unreachable"] and len(rec_["steps"]) == 2
    # one notch jumps across the range: the state closest to the range is kept
    def jump(pp):
        return 1000 if resolve(pp, "IR_pseudo")["g_u"] < 0.98 else 2
    after, rec_ = SUB.count_guard({}, jump, (10, 25), GRID, resolve=resolve)
    assert rec_["count_guard_unreachable"] and len(rec_["steps"]) == 1 and rec_["after"] == 2
    assert after["IR_pseudo"]["g_u"] == 0.98 and rec_["kept_step"] == 1


# ----------------------------------------------------------------------------- plan + fill request
def fake_predict(params, domains=V.DOMAINS):
    """Engine stand-in: every IR image has 4 panels (cand 0..3); pseudo images flag cand 1 when the gate is on and
    cand 3 when t_anom <= 0.5; gray t003 flags cand 2. EO: the two v1 objects."""
    r = resolve(params, "IR_pseudo")
    out = {}
    for s in STEMS:
        if "EO" in domains:
            objs = [dict(o) for o in G.v1_sub("probeC")[eo(s)]]
            out[eo(s)] = (objs, [{"cand_id": i, "kind": "det", "score": 1.0,
                                  "reason_src": "v1" if o["label"] == "crack" else None} for i, o in enumerate(objs)])
        dom = V.domain_of(ir(s))
        if dom not in domains:
            continue
        objs, metas = [], []
        for i, x in enumerate((0, 100, 200, 300)):
            is_hot = (dom == "IR_pseudo" and ((i == 1 and r["gate"]) or (i == 3 and r["t_anom"] <= 0.5))) or \
                     (s == "t003" and i == 2)
            # v2 geometry differs slightly from v1 (1 px shift)
            o = {"label": "hotspot" if is_hot else "solar_panel", "points": quad(x + 1, 100)}
            m = {"cand_id": i, "kind": "det", "score": 10.5 if is_hot else 1.0, "gate_fire": bool(is_hot and i == 1)}
            if is_hot:
                o["reason"] = "H1s"
                m.update(reason_src="vlm+clf+xm" if i != 3 else "clf+xm", vlm_src="v2_infer" if i != 3 else "none",
                         cause_probs={"hotspot_1": 0.7, "hotspot_0": 0.3})
            objs.append(o)
            metas.append(m)
        out[ir(s)] = (objs, metas)
    return out


def reason_rows():
    """reason_mbr rows of the fake engine's candidates: (pseudo, cand 1) and (t003, cand 2) with VLM, cand 3 without."""
    import pandas as pd
    rows = []
    for s in PSEUDO + ("t003",):
        for cid, vlm in ((1, "v2_infer"), (2, "v1_cache"), (3, "none")):
            rows.append({"key": ir(s), "split": "test", "mod": "IR", "stem": s, "source": "cand", "cand_id": cid,
                         "gt_idx": -1, "label": "hotspot", "reason": "H1s",
                         "cause_probs": json.dumps({"hotspot_0": 0.3, "hotspot_1": 0.6, "hotspot_2": 0.06,
                                                    "hotspot_3": 0.04}),
                         "view": "orig", "domain": V.domain_of(ir(s)), "xm_e": s == "t005", "vlm_src": vlm,
                         "reason_src": "vlm+clf+xm" if vlm != "none" else "clf+xm", "filled": False, "fill_id": -1})
    return pd.DataFrame(rows)


def cfg5(**over):
    c = {"guard": {"iou": 0.5, "cover": 0.5, "primary": ["probeC_gray", "v1_primary_pseudo"],
                   "high_prec": ["probeC_gray"], "cliff_safe": ["probeC_gray", "v1_primary_pseudo"]},
         "gate": GRID, "count_guard": {"enable": True, "range": {"primary": [0, 100], "high_prec": [0, 100],
                                                                 "cliff_safe": [0, 100]}},
         "cause_coverage": {"variants": ["cliff_safe"], "min_per_cause": 1, "min_p": 0.05}}
    c.update(over)
    return c


def plan(name="primary", params=None, **over):
    return SUB.plan_variant(name, params or {}, fake_predict, KEYS, {ir("t005"): True}, cfg5(**over), resolve=resolve)


def test_plan_variant_guards_and_count_guard():
    sub, recs, info = plan()
    assert list(sub) == KEYS and info["sets"] == ["probeC_gray", "v1_primary_pseudo"]
    cov = G.guard_coverage(sub, "probeC_gray", GP)
    assert cov["n"] == 3 and cov["n_verbatim"] == 3
    # gray: v2 objects overlapping the 3 protected objects are gone; t003's own v2 hotspot survives
    assert [o["label"] for o in sub[ir("t001")]].count("hotspot") == 2 and len(sub[ir("t001")]) == 4
    assert sum(o["label"] == "hotspot" for o in sub[ir("t003")]) == 1
    # pseudo: t004 cand 0 is relabelled by v1_primary_pseudo (pending), engine hotspots keep their sentence
    o, m = sub[ir("t004")][0], recs[ir("t004")][0]
    assert o["label"] == "hotspot" and o["reason"] == "" and m["reason_pending"] and m["cand_id"] == 0
    assert o["points"] == quad(1, 100)                        # v2 geometry
    assert sub[ir("t004")][1]["reason"] == "H1s" and recs[ir("t004")][1]["engine_reason"] == "H1s"
    assert recs[ir("t005")][1]["xm_e"] is True and recs[ir("t004")][1]["xm_e"] is False
    assert info["count_guard"]["before"] == info["count_guard"]["after"] == 7 and not info["count_guard"]["steps"]
    # count guard: range [0, 4] forces the gate off (g_* grid first), t_anom untouched; the guard object stays
    sub2, recs2, info2 = plan(count_guard={"enable": True, "range": {"primary": [0, 4]}})
    cg = info2["count_guard"]
    assert cg["before"] == 7 and cg["after"] == 4 and cg["steps"][-1]["param"] == "gate", cg
    assert cg["params_after"]["gate"] is False and cg["params_after"]["t_anom"] == 0.5
    assert G.count_hotspots(sub2, "IR_pseudo") == 4 and G.count_hotspots(sub2, "IR_gray") == 4
    assert sub2[ir("t004")][0]["label"] == "hotspot" and recs2[ir("t004")][0]["guard"] == "v1_primary_pseudo"
    assert sub2[ir("t001")] == sub[ir("t001")] and sub2[eo("t001")] == sub[eo("t001")]
    # impossible range: reported, never silent
    _, _, info3 = plan(count_guard={"enable": True, "range": {"primary": [0, 0]}})
    assert info3["count_guard"]["count_guard_unreachable"] and info3["count_guard"]["guard_floor"] == 1
    assert info3["count_guard"]["steps"] == [] and info3["count_guard"]["after"] == 7
    # high_prec has no pseudo guard set
    sub4, _, _ = plan("high_prec")
    assert sub4[ir("t004")][0]["label"] == "solar_panel"
    try:
        plan(guard={"iou": 0.5, "cover": 0.5, "primary": ["v1_primary_pseudo"]})
    except ValueError as e:
        assert "probeC_gray" in str(e)
    else:
        raise AssertionError("a variant without the verbatim set was accepted")


def test_fill_request_guard_polygons_no_verbatim():
    sub, recs, _ = plan()
    # make the pseudo guard object of t005 an APPENDED polygon: protect a place where v2 has no panel
    prot = __import__("pandas").DataFrame([(ir("t005"), G.pts_json(quad(450, 300)), "H2s", "x")], columns=G.SET_COLS)
    G.guard_records(sub, recs, prot, "probeC_pseudo_supported", GP)
    rt = SUB.ReasonTable(reason_rows())
    req = SUB.build_fill_request({"primary": (sub, recs)}, rt)
    assert list(req.columns) == SUB.FILL_COLS and str(req["cand_id"].dtype) == "int64"
    by = {(r.key, r.cand_id, r.poly if r.cand_id < 0 else ""): r for r in req.itertuples()}
    # guard-relabelled panel (pending) is requested with its candidate id
    r = by[(ir("t004"), 0, "")]
    assert r.origin == "guard:v1_primary_pseudo" and r.view == "orig"
    # guard-appended polygon: cand_id -1 and the polygon itself (S5_fill assigns the fill_id)
    r = by[(ir("t005"), -1, G.pts_json(quad(450, 300)))]
    assert r.origin == "guard:probeC_pseudo_supported" and r.variants == "primary"
    # engine hotspot WITHOUT a VLM row is requested, WITH one it is not
    assert (ir("t004"), 3, "") in by and by[(ir("t004"), 3, "")].origin == "v2"
    assert (ir("t004"), 1, "") not in by and (ir("t003"), 2, "") not in by
    # no verbatim object is ever requested
    verb = {G.pts_json(o["points"]) for k in sub for o, m in zip(sub[k], recs[k])
            if m.get("reason_src") == G.SRC_VERBATIM}
    assert len(verb) == 3 and not (set(req["poly"]) & verb)
    assert not req["key"].isin([ir("t001"), ir("t002")]).any()
    # union over files
    sub2, recs2 = G.copy_sub(sub), G.copy_recs(recs)
    prot2 = __import__("pandas").DataFrame([(ir("t006"), G.pts_json(quad(450, 300)), "", "x")], columns=G.SET_COLS)
    G.guard_records(sub2, recs2, prot2, "probeC_pseudo_supported", GP)
    req2 = SUB.build_fill_request({"cliff_safe": (sub2, recs2), "primary": (sub, recs)}, rt)
    a = req2[(req2["key"] == ir("t005")) & (req2["cand_id"] < 0)].iloc[0]
    b = req2[(req2["key"] == ir("t006")) & (req2["cand_id"] < 0)].iloc[0]
    assert a["variants"] == "cliff_safe,primary" and a["n_variants"] == 2
    assert b["variants"] == "cliff_safe" and b["n_variants"] == 1
    assert len(SUB.build_fill_request({}, rt)) == 0
    # after S5_fill (rows with VLM output for the pending candidate and the polygon) nothing is requested twice
    import pandas as pd
    done = pd.DataFrame([
        {"key": ir("t004"), "mod": "IR", "source": "cand", "cand_id": 0, "label": "hotspot", "reason": "H0s",
         "view": "orig", "vlm_src": "v2_infer", "reason_src": "vlm+clf+xm", "filled": True, "fill_id": -1},
        {"key": ir("t005"), "mod": "IR", "source": "cand", "cand_id": -1, "label": "hotspot", "reason": "H3s",
         "view": "orig", "vlm_src": "v2_infer", "reason_src": "vlm+clf+xm", "filled": True, "fill_id": 4}])
    polys = pd.DataFrame([{"key": ir("t005"), "fill_id": 4, "poly": G.pts_json(quad(450, 300))}])
    rt2 = SUB.ReasonTable(pd.concat([reason_rows(), done], ignore_index=True), polys)
    req3 = SUB.build_fill_request({"primary": (sub, recs)}, rt2)
    assert not ((req3["key"] == ir("t005")) & (req3["cand_id"] < 0)).any()
    assert ((req3["key"] == ir("t004")) & (req3["cand_id"] == 0)).sum() == 1      # still pending in the plan: kept


# ----------------------------------------------------------------------------- reasons, constraint, coverage
def test_reason_table_and_assign():
    import pandas as pd
    rows = reason_rows()
    filled = pd.DataFrame([
        {"key": ir("t004"), "mod": "IR", "source": "cand", "cand_id": 3, "label": "hotspot", "reason": "H2s",
         "cause_probs": json.dumps({"hotspot_2": 1.0}), "view": "orig", "xm_e": False, "vlm_src": "v2_infer",
         "reason_src": "vlm+clf+xm", "filled": True, "fill_id": -1},
        {"key": ir("t005"), "mod": "IR", "source": "cand", "cand_id": -1, "label": "hotspot", "reason": "H3s",
         "cause_probs": json.dumps({"hotspot_3": 1.0}), "view": "orig", "xm_e": True, "vlm_src": "v2_infer",
         "reason_src": "vlm+clf+xm", "filled": True, "fill_id": 5}])
    feats = pd.DataFrame([{"key": ir("t005"), "fill_id": 5, "poly": G.pts_json(quad(450, 300))}])
    rt = SUB.ReasonTable(pd.concat([rows, filled], ignore_index=True), feats)
    assert rt.get(ir("t004"), 3)["reason"] == "H2s" and rt.has_vlm(ir("t004"), 3)       # filled row replaced the old
    assert rt.get(ir("t006"), 3)["vlm_src"] == "none" and not rt.has_vlm(ir("t006"), 3)
    assert rt.get(ir("t001"), 0) is None and rt.xm_key[ir("t005")] is True
    # polygon rows: found by polygon (identical JSON or IoU >= 0.98), rejected when the polygon / key differs
    fid, row = rt.get_fill(ir("t005"), G.pts_json(quad(450, 300)))
    assert fid == 5 and row["reason"] == "H3s"
    assert rt.get_fill(ir("t005"), G.pts_json(quad(450.1, 300)))[0] == 5
    assert rt.get_fill(ir("t005"), G.pts_json(quad(50, 300))) == (-1, None)
    assert rt.get_fill(ir("t006"), G.pts_json(quad(450, 300))) == (-1, None)
    assert rt.get_fill(ir("t005"), None) == (-1, None)

    sub, recs, _ = plan()
    prot = pd.DataFrame([(ir("t005"), G.pts_json(quad(450, 300)), "H2s", "x"),
                         (ir("t006"), G.pts_json(quad(450, 300)), "", "x")], columns=G.SET_COLS)
    G.guard_records(sub, recs, prot, "probeC_pseudo_supported", GP)
    st = SUB.assign_reasons(sub, recs, rt, {})
    find = lambda k, pts: next((o, m) for o, m in zip(sub[k], recs[k]) if same_pts(o["points"], pts))  # noqa: E731
    o, m = find(ir("t005"), quad(450, 300))                   # filled polygon row
    assert o["reason"] == "H3s" and m["reason_src"] == "vlm+clf+xm" and m["xm_e"] is True and not m["reason_pending"]
    assert m["fill_id"] == 5
    o, m = find(ir("t006"), quad(450, 300))                   # fill failure, protected object without a sentence
    assert o["reason"] == HEDGE and m["reason_src"] == G.SRC_GUARD_HEDGE and m["vlm_src"] == "none"
    o, m = find(ir("t004"), quad(1, 100))                     # guard relabel without a row -> g's v1 sentence
    assert o["reason"] == "H0s" and m["reason_src"] == G.SRC_GUARD
    o, m = find(ir("t004"), quad(301, 100))                   # engine hotspot, row refreshed by the fill
    assert o["reason"] == "H2s" and m["vlm_src"] == "v2_infer"
    assert st["n"] == st["from_row"] + st["fallback"] and st["fallback"] == 2
    # verbatim objects untouched
    assert G.guard_coverage(sub, "probeC_gray", GP)["n_verbatim"] == 3
    # engine hotspot without any row: v1 choose_reason fallback = hedge
    m = {"guard": "", "cause_probs": {"hotspot_2": 0.9, "hotspot_0": 0.1}}
    assert SUB.fallback_reason(m) == ("H2s", "stage3_mbr")
    assert SUB.fallback_reason({"guard": ""})[1] == "prior"


def test_sentence_constraint_removes_contradictions():
    k = ir("t005")
    sub = {k: [hot(0, 100, "H1s"), hot(100, 100, "H1s"), hot(200, 100, "H1s"), hot(300, 100, "H0s"),
               hot(400, 100, "H1s")],
           eo("t005"): [{"label": "crack", "points": quad(0, 0, 100, 100), "reason": "C0s"}]}
    recs = {k: [rec(0, xm_e=True, reason_src="vlm+clf+xm", cause_probs={"hotspot_1": 0.7, "hotspot_3": 0.3}),
                rec(1, xm_e=True, reason_src="clf+xm", cause_probs={"hotspot_1": 1.0}),
                rec(2, xm_e=False, reason_src="clf+xm", cause_probs={"hotspot_1": 1.0}),
                rec(3, xm_e=True, reason_src="clf+xm"),
                rec(-1, xm_e=True, reason_src=G.SRC_VERBATIM, guard="probeC_gray")],
            eo("t005"): [rec(0, reason_src="v1")]}
    assert SUB.contradictions(sub, recs) == 2
    n = SUB.sentence_constraint(sub, recs)
    assert n == 2 and SUB.contradictions(sub, recs) == 0
    assert sub[k][0]["reason"] == "H3s" and recs[k][0]["reason_src"] == "vlm+clf+xm+xmc"   # renormalised probs
    assert SUB.cluster_of(sub[k][1]["reason"]) != "hotspot_1" and recs[k][1]["reason_src"] == "clf+xm+xmc"
    assert sub[k][1]["reason"] == HEDGE                       # all mass was on hotspot_1 -> uniform over the others
    assert sub[k][2]["reason"] == "H1s" and recs[k][2]["reason_src"] == "clf+xm"           # no xm_e: untouched
    assert sub[k][3]["reason"] == "H0s" and sub[k][4]["reason"] == "H1s"                   # other cluster / verbatim
    assert sub[eo("t005")][0]["reason"] == "C0s"
    st = SUB.file_stats(sub, recs)
    assert st["contradictions"] == 0 and st["xmc_n"] == 2 and st["hedge_n"] == 0


def test_cause_coverage_scope_and_hedge():
    k, k2 = ir("t004"), ir("t005")
    sub = {k: [hot(0, 100, "H0s"), hot(100, 100, "H0s"), hot(200, 100, "H0s"), hot(300, 100, "H0s"),
               hot(400, 100, "H2s")],
           k2: [hot(0, 100, "H0s"), hot(100, 100, "H0s")],
           eo("t004"): [{"label": "crack", "points": quad(0, 0, 100, 100), "reason": "C0s"}]}
    cp = {"hotspot_0": 0.4, "hotspot_1": 0.3, "hotspot_2": 0.1, "hotspot_3": 0.2}
    recs = {k: [rec(0, reason_src="vlm+clf+xm", vlm_src="v2_infer", cause_probs=dict(cp, hotspot_1=0.9), xm_e=True),
                rec(1, reason_src="vlm+clf+xm", vlm_src="v2_infer", cause_probs=cp),
                rec(2, reason_src="clf+xm", vlm_src="none", cause_probs=dict(cp, hotspot_3=0.5)),
                rec(3, reason_src="vlm+clf+xm", vlm_src="v2_infer", cause_probs=cp),
                rec(-1, reason_src=G.SRC_VERBATIM, guard="probeC_gray")],
            k2: [rec(0, reason_src="vlm+clf+xm", vlm_src="v1_cache", cause_probs=cp),
                 rec(1, reason_src="vlm+clf+xm", vlm_src="v2_infer", cause_probs=cp)],
            eo("t004"): [rec(0, reason_src="v1")]}
    before = json.dumps(sub[eo("t004")]) + json.dumps(sub[k][4])
    out = SUB.cause_coverage(sub, recs, 1, 0.05)
    assert json.dumps(sub[eo("t004")]) + json.dumps(sub[k][4]) == before, "crack / verbatim object rewritten"
    assert out["n_changes"] == 3 and out["counts_before"] == {"hotspot_0": 6, "hotspot_1": 0, "hotspot_2": 0,
                                                              "hotspot_3": 0}, out
    assert all(v >= 1 for v in out["counts_after"].values())
    # the verbatim H2s sentence is NOT counted by the view (contract: the view holds only non-verbatim hotspots)
    changed = [(kk, j) for kk in (k, k2) for j, m in enumerate(recs[kk]) if m["reason_src"] == "coverage"]
    assert len(changed) == 3
    # the xm_e object (highest p(hotspot_1)) was not chosen for hotspot_1
    assert SUB.cluster_of(sub[k][0]["reason"]) != "hotspot_1"
    assert SUB.contradictions(sub, recs) == 0
    st = SUB.file_stats(sub, recs)
    assert st["coverage_n"] == 3 and st["hedge_n"] == 0 and st["hedge_rate"] == 0.0, st
    assert st["clusters_missing"] == [] and st["verbatim_n"] == 1


def test_hedge_accounting():
    k, kg = ir("t004"), ir("t001")
    sub = {kg: [hot(0, 100, HEDGE), hot(100, 100, "H1s"), hot(200, 100, "H0s"), panel(300, 100)],
           k: [hot(0, 100, HEDGE), hot(100, 100, "H0s"), hot(200, 100, "H0s"), hot(300, 100, "H3s")],
           eo("t001"): [{"label": "crack", "points": quad(0, 0, 100, 100), "reason": "C0s"},
                        {"label": "crack", "points": quad(200, 0, 100, 100), "reason": "C1s"}]}
    recs = {kg: [rec(-1, reason_src=G.SRC_VERBATIM, guard="probeC_gray"),          # verbatim H0: excluded
                 rec(-1, reason_src=G.SRC_VERBATIM, guard="probeC_gray"),
                 rec(5, reason_src="vlm+clf+xm", vlm_src="v2_infer", gate_fire=True), rec(6)],
            k: [rec(-1, reason_src=G.SRC_GUARD_HEDGE, vlm_src="none", guard="v1_primary_pseudo"),   # hedge
                rec(1, reason_src="stage3_mbr", vlm_src="none"),                                    # hedge
                rec(2, reason_src="clf+xm+xmc", vlm_src="none", rescued=True),                      # not a hedge
                rec(3, reason_src=G.SRC_GUARD, vlm_src="none", guard="v1_primary_pseudo")],         # not a hedge
            eo("t001"): [rec(0, reason_src="v1"), rec(1, reason_src="stage3_mbr")]}
    st = SUB.file_stats(sub, recs)
    assert st["verbatim_n"] == 2 and st["verbatim_h0_n"] == 1
    assert st["nonverbatim_hotspots"] == 5 and st["hedge_n"] == 2 and abs(st["hedge_rate"] - 0.4) < 1e-12
    assert abs(st["vlm_cover"] - 0.2) < 1e-12 and st["eo_hedge_n"] == 1 and st["xmc_n"] == 1
    d = st["domains"]
    assert d["IR_gray"]["hotspots"] == 3 and d["IR_gray"]["verbatim_n"] == 2 and d["IR_gray"]["hedge_rate"] == 0.0
    assert d["IR_gray"]["vlm_cover"] == 1.0 and d["IR_gray"]["gate_n"] == 1 and d["IR_gray"]["images_with_hotspot"] == 1
    assert d["IR_pseudo"]["hedge_n"] == 2 and d["IR_pseudo"]["hedge_rate"] == 0.5 and d["IR_pseudo"]["rescue_n"] == 1
    assert d["IR_pseudo"]["guard_n"] == {"v1_primary_pseudo": 2}
    assert d["EO"]["cracks"] == 2 and "hedge_rate" not in d["EO"]
    assert st["sentences_per_cluster"] == {"hotspot_0": 5, "hotspot_1": 1, "hotspot_2": 0, "hotspot_3": 1}
    assert st["clusters_missing"] == ["hotspot_2"]
    # the node satisfies what `v2_run_stage.py check` reads (contradictions / hedge_rate / vlm_cover at any depth)
    import v2_run_stage as RS
    node = RS._file_node({"files": {"primary": st}}, "primary")
    assert RS._nums(RS._find_values(node, "contradictions")) == [0.0]
    assert max(RS._nums(RS._find_values(node, "hedge_rate", skip=("EO",)), skip=("EO",))) == 0.5
    # no IR hotspot at all: rates are defined (0 / 1), not NaN
    st0 = SUB.file_stats({k: [panel(0, 100)]}, {k: [rec(0)]})
    assert st0["hedge_rate"] == 0.0 and st0["vlm_cover"] == 1.0 and st0["nonverbatim_hotspots"] == 0


# ----------------------------------------------------------------------------- ladder, final objects
def test_ladder_L1_changes_only_pseudo_labels():
    sub, recs, _ = plan()
    lad = SUB.plan_ladder(sub, recs, KEYS, GP)
    assert list(lad) == ["L1_pseudo_only", "L2", "L3"]
    base = G.v1_sub("probeC")
    l1, r1, i1 = lad["L1_pseudo_only"]
    for k in KEYS:
        assert len(l1[k]) == len(base[k]), k
        for o, b in zip(l1[k], base[k]):
            assert o["points"] == b["points"], f"L1 changed geometry on {k}"
        if V.domain_of(k) != "IR_pseudo":
            assert l1[k] == base[k], f"L1 changed a non-pseudo image: {k}"
    # pseudo labels follow the v2 primary plan: t004 hotspots at cand 0 (guard), 1, 3; base hotspot on t005 cand 2
    # (probeB) is not confirmed by v2 -> back to solar_panel
    assert [o["label"] for o in l1[ir("t004")]] == ["hotspot", "hotspot", "solar_panel", "hotspot"]
    assert [o["label"] for o in l1[ir("t005")]] == ["solar_panel", "hotspot", "solar_panel", "hotspot"]
    assert "reason" not in l1[ir("t005")][2]
    assert all(o["reason"] == "" and m["reason_pending"] for k in l1 if V.domain_of(k) == "IR_pseudo"
               for o, m in zip(l1[k], r1[k]) if o["label"] == "hotspot")
    assert r1[ir("t004")][1]["cand_id"] == 1 and r1[ir("t004")][1]["base_src"] == "v2_relabel"
    assert i1["pseudo_relabel"] == 7 and i1["pseudo_base_reverted"] == 1 and i1["pseudo_v2_dropped"] == 0
    assert G.guard_coverage(l1, "probeC_gray", GP)["n_verbatim"] == 3
    # L2 = L1 + the gray non-verbatim v2 hotspot (t003 cand 2) on the v1 panel; verbatim kept
    l2, r2, i2 = lad["L2"]
    assert i2["gray_relabel"] == 1 and l2[ir("t003")][2]["label"] == "hotspot"
    assert l2[ir("t003")][2]["points"] == base[ir("t003")][2]["points"]
    assert all(l2[k] == l1[k] for k in KEYS if k != ir("t003"))
    assert G.guard_coverage(l2, "probeC_gray", GP)["n_verbatim"] == 3
    # L3 = v2 IR objects, EO verbatim from probeC
    l3, r3, _ = lad["L3"]
    assert all(l3[k] == (sub[k] if G.is_ir(k) else base[k]) for k in KEYS)
    # v2 hotspots without a base object are dropped and counted
    sub_x, recs_x = G.copy_sub(sub), G.copy_recs(recs)
    sub_x[ir("t006")].append(hot(500, 400, "H0s"))
    recs_x[ir("t006")].append(rec(9, reason_src="clf+xm"))
    assert SUB.plan_ladder(sub_x, recs_x, KEYS, GP)["L1_pseudo_only"][2]["pseudo_v2_dropped"] == 1
    # regression: a protected v1 pseudo hotspot that the primary plan merely COVERS (one wide v2 hotspot: cover 1.0,
    # IoU 0.4 with every base object) was reverted to a panel in L1 / L2; the primary guard sets now hold there too
    sub_c, recs_c = G.copy_sub(sub), G.copy_recs(recs)
    sub_c[ir("t004")][0] = {"label": "hotspot", "points": quad(-30, 100, 100, 60), "reason": "H1s"}
    recs_c[ir("t004")][0] = rec(7, reason_src="vlm+clf+xm", vlm_src="v2_infer")
    assert G.guard_coverage(sub_c, "v1_primary_pseudo", GP)["n_covered"] == 1
    lost = SUB.plan_ladder(sub_c, recs_c, KEYS, GP)["L1_pseudo_only"]
    assert lost[0][ir("t004")][0]["label"] == "solar_panel" and lost[2]["pseudo_v2_dropped"] == 1
    gp_full = {**GP, "primary": ["probeC_gray", "v1_primary_pseudo"]}
    lad_c = SUB.plan_ladder(sub_c, recs_c, KEYS, gp_full)
    for name in ("L1_pseudo_only", "L2"):
        lc, rc, ic = lad_c[name]
        o, m = lc[ir("t004")][0], rc[ir("t004")][0]
        assert o["label"] == "hotspot" and o["points"] == base[ir("t004")][0]["points"] and o["reason"] == "", name
        assert m["guard"] == "v1_primary_pseudo" and m["reason_pending"] and m["cand_id"] == -1
        assert m["guard_reason"] == "H0s" and m["fill_ref"] == G.pts_json(o["points"])
        assert G.guard_coverage(lc, "v1_primary_pseudo", GP)["n_covered"] == 1
        assert all(lc[k] == base[k] for k in KEYS if V.domain_of(k) == "EO")
        assert G.guard_coverage(lc, "probeC_gray", GP)["n_verbatim"] == 3
    assert lad_c["L1_pseudo_only"][2]["pseudo_guard"]["v1_primary_pseudo"]["relabel"] == 1
    assert all(lad_c["L1_pseudo_only"][0][k] == base[k] for k in KEYS if V.domain_of(k) != "IR_pseudo")
    # with the unchanged primary plan the guard pass is a no-op (every protected object is already a hotspot)
    same = SUB.plan_ladder(sub, recs, KEYS, gp_full)
    assert all(same[n][0] == lad[n][0] for n in lad)
    assert same["L1_pseudo_only"][2]["pseudo_guard"]["v1_primary_pseudo"] == {"n": 1, "covered": 1, "relabel": 0,
                                                                              "append": 0}
    # the ladder objects resolve to the same reason rows as the primary plan
    req = SUB.build_fill_request({n: (s, r) for n, (s, r, _) in lad.items()} | {"primary": (sub, recs)},
                                 SUB.ReasonTable(reason_rows()))
    row = req[(req["key"] == ir("t004")) & (req["cand_id"] == 0)].iloc[0]
    assert row["variants"] == "L1_pseudo_only,L2,L3,primary" and row["origin"] == "guard:v1_primary_pseudo"


def test_written_objects_pass_v1_validate():
    import stage5_submit as SS
    rt = SUB.ReasonTable(reason_rows())
    sub, recs, _ = plan("cliff_safe")
    lad = SUB.plan_ladder(sub, recs, KEYS, GP)
    files = {"cliff_safe": ("variant", sub, recs)} | {n: ("ladder", s, r) for n, (s, r, _) in lad.items()}
    keys_all = V.C.test_keys()
    assert keys_all == KEYS
    for name, (kind, s, r) in files.items():
        info = SUB.finalize_file(name, kind, s, r, rt, {ir("t005"): True}, cfg5())
        out = SUB.clean_sub(s, keys_all)
        SS.validate(out, keys_all)                             # raises on any violation
        assert list(out) == keys_all
        assert all("reason" not in o for objs in out.values() for o in objs if o["label"] == "solar_panel")
        assert all(o["reason"].strip() for objs in out.values() for o in objs if o["label"] != "solar_panel")
        assert G.guard_coverage(out, "probeC_gray", GP)["n_verbatim"] == 3, name
        st = SUB.file_stats(s, r)
        assert st["contradictions"] == 0, name
        assert ("cause_coverage" in info) == (name == "cliff_safe")
        # the meta table carries what the check recomputes contradictions from
        df = G.records_frame(s, r)
        assert {"label", "reason", "reason_src", "xm_e"} <= set(df.columns) and str(df["xm_e"].dtype) == "bool"
        assert len(df) == sum(len(v) for v in s.values())
    # t005 has xm_e: its engine hotspots came with a hotspot_1 sentence and were rewritten
    s, r = files["cliff_safe"][1:]
    assert all(SUB.cluster_of(o["reason"]) != "hotspot_1" for o in s[ir("t005")] if o["label"] == "hotspot")
    assert any(m["reason_src"].endswith("+xmc") for m in r[ir("t005")] if m.get("reason_src"))
    # images outside the run get an empty list
    out = SUB.clean_sub({ir("t001"): sub[ir("t001")]}, keys_all)
    assert out[ir("t002")] == [] and len(out) == len(keys_all)


def test_records_roundtrip_parquet():
    sub, recs, _ = plan()
    df = G.records_frame(sub, recs)
    p = V.SCRATCH / "t_roundtrip" / "meta.parquet"
    V.save_df(df, p)
    back = G.meta_records(V.load_df(p), sub)
    for k in sub:
        for a, b in zip(recs[k], back[k]):
            for c in ("cand_id", "guard", "reason_pending", "reason_src", "fill_ref", "xm_e", "cause_probs"):
                assert (a.get(c) or None) == (b.get(c) or None) or a.get(c) == b.get(c), (k, c, a.get(c), b.get(c))
    bad = dict(sub)
    bad[ir("t001")] = sub[ir("t001")][:-1]
    try:
        G.meta_records(df, bad)
    except ValueError as e:
        assert "mismatch" in str(e)
    else:
        raise AssertionError("meta / submission mismatch not detected")


# ----------------------------------------------------------------------------- audit / report helpers
def test_audit_tables():
    sub, _, _ = plan()
    files = {"v1_probeC": {k: G.v1_sub("probeC").get(k, []) for k in KEYS}, "v2_primary": sub}
    c = AUD.domain_counts(files["v1_probeC"], "IR_pseudo")
    assert c["n"] == 3 and c["images"] == 3 and c["images_with"] == 2 and c["per_image"]["max"] == 2
    assert c["per_image"]["hist"]["0"] == 1 and AUD.domain_counts(files["v2_primary"], "EO")["n"] == 1
    ag = AUD.agreement(files, "IR_gray")
    assert ag["v1_probeC"]["v2_primary"]["share"] == 1.0                      # verbatim objects
    assert ag["v2_primary"]["v1_probeC"] == {"n": 4, "matched": 3, "share": 0.75}
    named = AUD.named_table(files, {"must_hit": ["t001"], "must_be_empty": ["t002", "t006"], "warn_only": ["t003"],
                                    "vis": ["t004"]}, set(STEMS) - {"t006"})
    assert named["t001"]["status"] == {"v2_primary": "PASS"} and named["t002"]["status"] == {"v2_primary": "FAIL"}
    assert named["t003"]["status"] == {"v2_primary": "PASS"} and named["t004"]["status"] == {}
    assert named["t006"]["in_run"] is False and named["t006"]["counts"] == {}
    md = AUD.counts_md({d: {n: AUD.domain_counts(files[n], d) for n in files} for d in V.DOMAINS},
                       {"IR_gray": ag}, named, list(files))
    assert "| t002 | must_be_empty |" in md and "v2_primary: FAIL" in md
    jobs = AUD.vis_plan(files, {"vis": ["t004"], "must_hit": ["t001"]}, set(STEMS), 2, 7)
    assert jobs[:2] == [("t004", "primary"), ("t001", "primary")] and len(jobs) == 4
    assert AUD.vis_plan(files, {"vis": ["t004"]}, set(STEMS), 2, 7) == AUD.vis_plan(files, {"vis": ["t004"]},
                                                                                   set(STEMS), 2, 7)


def test_report_helpers():
    import s5v2_report as REP
    gt = {"train/IR/image/a.jpg": [{"label": "hotspot", "points": quad(0, 0), "reason": "H1s"},
                                   {"label": "solar_panel", "points": quad(100, 0), "reason": None},
                                   {"label": "solar_panel", "points": [[300, 0], [340, 60]], "reason": None}],
          "train/EO/image/a.jpg": [{"label": "crack", "points": quad(0, 0, 100, 100), "reason": "C1s"}]}
    pred = {"train/IR/image/a.jpg": [hot(2, 0, "H1s"), panel(104, 0), panel(300, 0)],
            "train/IR/image/a.jpg#agc": [hot(0, 0, "H0s")],
            "train/EO/image/a.jpg": [{"label": "crack", "points": quad(0, 0, 100, 100), "reason": "C1s"}]}
    orig, agc = REP.split_views(pred)
    assert set(orig) == set(gt) and list(agc) == ["train/IR/image/a.jpg"]
    gtc = REP.gt_with_causes(gt)
    assert gtc["train/IR/image/a.jpg"][0]["cause"] == "hotspot_1" and "cause" not in gtc["train/IR/image/a.jpg"][1]
    ss = REP.bank_sent_score()
    assert ss("H1s", "hotspot_1") == 0.9 and ss("free text", "hotspot_1") == 0.0 and ss.miss["non_bank_sentence"] == 1
    keys = sorted(gt)
    st = REP.image_stats_all(orig, gt, keys, None)
    a = REP.score_keys(st, orig, gtc, keys, keys, ss)
    assert 0.0 < a["F1_TIoU"] < 1.0 and a["F1_TEXT"] == 1.0 and abs(a["score"] - (0.7 * a["F1_TIoU"] + 0.3)) < 1e-12
    b = REP.score_keys(REP.image_stats_all(agc, gt, list(agc), None), agc, gtc, list(agc), list(agc), ss)
    assert b["F1_TEXT"] < 1.0                                  # H0s scored against hotspot_1: 0.4 -> (0.4-0.3)/0.4

    def metrics(p, g):                                         # stand-in for v2_corner.corner_metrics
        return {"corner_px": float(np.abs(p - g).max()), "area_ratio": 1.0}
    geo = REP.geometry_split(orig, gt, keys, metrics)
    assert geo["IR:hotspot"]["n_matched"] == 1 and geo["IR:hotspot"]["corner_px_mean"] == 2.0
    assert geo["IR:solar_panel"] == {"n_gt": 2, "n_matched": 1, "n_gt_not_quad": 1, "n_degenerate": 0,
                                     "corner_px_mean": 4.0, "corner_px_p90": 4.0, "area_ratio_mean": 1.0,
                                     "area_ratio_p50": 1.0}
    # a degenerate pair (corner_metrics returns NaN) is counted, never averaged into the acceptance numbers
    geo_nan = REP.geometry_split(orig, gt, keys, lambda p, g: {"corner_px": float("nan"), "area_ratio": 1.0})
    assert geo_nan["IR:hotspot"]["n_matched"] == 0 and geo_nan["IR:hotspot"]["n_degenerate"] == 1
    assert geo_nan["IR:hotspot"]["corner_px_mean"] is None and geo_nan["_mod"]["IR"]["corner_px_mean"] is None
    a4n = REP.acceptance4({"recall": {}}, {"recall": {}}, geo_nan, geo_nan, {})
    assert a4n["EO"]["status"] == "INFO" and "corner_px_v1" not in a4n["EO"] and "corner_offset_v1" in a4n["EO"]
    assert "different folds" in a4n["IR"]["note"] and "no matched" in a4n["IR"]["note"]
    assert geo["_mod"]["EO"]["corner_px_mean"] == 0.0 and geo["_mod"]["IR"]["n_matched"] == 2
    res1 = {"recall": {"EO:crack": {"corner_offset": {"n": 1, "loss": 0.3}}, "EO:solar_panel":
                       {"corner_offset": {"n": 2, "loss": 0.5}, "merged": {"n": 1, "loss": 9.0}},
                       "IR:hotspot": {"corner_offset": {"n": 1, "loss": 0.1}}}}
    res2 = {"recall": {"EO:crack": {"corner_offset": {"n": 1, "loss": 0.2}}, "IR:hotspot": {}}}
    geo1 = {"_mod": {"EO": {"corner_px_mean": 2.0}, "IR": {"corner_px_mean": 1.0}}}
    a4 = REP.acceptance4(res2, res1, geo, geo1, {"EO": {"geom_src": "consensus", "geom_allowed": ["mean"]}})
    assert abs(a4["EO"]["corner_offset_v1"] - 0.8) < 1e-12 and a4["EO"]["corner_offset_v2"] == 0.2
    assert a4["EO"]["status"] == "PASS" and a4["EO"]["geom_src"] == "consensus"
    assert {"corner_offset_v1", "corner_offset_v2", "corner_px_v1", "corner_px_v2"} <= set(a4["EO"])
    assert a4["IR"]["status"] == "WARN" and "different folds" in a4["IR"]["note"]
    # acceptance table from a stats node
    sub, recs, info = plan()
    SUB.finalize_file("primary", "variant", sub, recs, SUB.ReasonTable(reason_rows()), {}, cfg5())
    node = {**SUB.file_stats(sub, recs), "kind": "variant", "count_guard": info["count_guard"],
            "guard_coverage": {"probeC_gray": G.guard_coverage(sub, "probeC_gray", GP)}, "check": {"passed": True}}
    cfg = {"check": {"pseudo_hotspots": [1, 100], "max_hedge_rate": 0.0, "min_vlm_cover": 1.0},
           "stage5": {"audit": {"named": {"vis": ["t004"]}}}}
    named = {"t002": {"rule": "must_be_empty", "in_run": True, "status": {"v2_primary": "FAIL", "v2_L2": "FAIL"}},
             "t003": {"rule": "warn_only", "in_run": True, "status": {"v2_primary": "WARN"}}}
    acc = REP.build_acceptance({"files": {"primary": node}}, named, a4, cfg)
    assert set(acc) == {"1", "2", "3", "4", "5", "6"} and acc["4"] is a4
    assert acc["1"]["status"] == "PASS" and acc["1"]["primary_ir_pseudo_hotspots"] == 7
    assert acc["2"]["status"] == "FAIL" and acc["5"]["status"] == "WARN"      # hotspot_2 has no sentence (not cliff_safe)
    assert acc["3"]["status"] == "WARN" and acc["3"]["files"]["primary"]["contradictions"] == 0   # guard_v1 fallbacks: vlm_cover < 1
    assert acc["5"]["probeC_gray"]["primary"] == {"n": 3, "n_verbatim": 3}
    md = "\n".join(REP.sec_acceptance(acc) + REP.sec_submissions({"files": {"primary": node}, "upload_order":
                                                                  ["primary"]}, named) + REP.sec_honesty("reuse_v1", None))
    assert "| 4 |" in md and "sub_v2_primary" in md and "strict" in md
    assert REP.build_acceptance(None, None, None, cfg)["1"]["status"] == "FAIL"
    # a named image outside the run (smoke) is not reported as PASS
    md = "\n".join(REP.sec_submissions({"files": {"primary": node}, "upload_order": ["primary"]},
                                       {"t009": {"rule": "must_hit", "in_run": False, "counts": {}, "status": {}}}))
    assert "| t009 | must_hit |" in md and "不在本次執行的影像中" in md
    # per-domain search diagnostics: one readable table per domain, never a whole grid squeezed into one cell
    search = {"ablation": {d: [{"id": "full", "objective": 0.9, "delta": 0.0},
                               {"id": "gate_off", "objective": 0.8, "delta": -0.1}] for d in ("IR_gray", "IR_pseudo")},
              "rescue": {"IR_gray": {"n_grid": 40, "primary": {"enabled": True},
                                     "table": [{"r_z": float(i), "objective": i / 100.0} for i in range(40)]}},
              "variants": {"t_anom_step": 0.02, "high_prec": {"IR_gray": {"t_anom": 0.4, "attempt": "configured",
                                                                          "table": [{"t_anom": 0.4, "objective": 0.9}]}}}}
    md = "\n".join(REP.sec_ablations(search))
    assert "#### ablation / IR_gray" in md and "#### ablation / IR_pseudo" in md and "| gate_off | 0.8000 | -0.1000 |" in md
    assert "#### rescue / IR_gray" in md and "| 39.0000 | 0.3900 |" in md and "| 0.0000 | 0.0000 |" not in md
    assert "共 40 列" in md and "#### variants.high_prec / IR_gray" in md and "| t_anom_step | 0.0200 |" in md
    assert '[{"id"' not in md


# ----------------------------------------------------------------------------- rule-based sets, real engine
def test_rule_based_sets_nan_features_and_absent_keys():
    """v2_probeC_rule / probeC_pseudo_supported on small v2 test tables. Regression: a detector branch without
    output (NaN) used to turn max(f_anom_*) into NaN, which dropped a supported probeC hotspot."""
    import pandas as pd
    nan = float("nan")
    crow, prow = [], []

    def add(stem, cid, x, feats, z):
        crow.append({"key": ir(stem), "split": "test", "mod": "IR", "stem": stem, "view": "orig", "cand_id": cid,
                     "poly": G.pts_json(quad(x + 1, 100)), "f_anom_seg": feats[0], "f_anom_obb": feats[1],
                     "f_anom_obbg": feats[2]})
        prow.append({"key": ir(stem), "mod": "IR", "source": "cand", "view": "orig", "cand_id": cid, "v2_zknn": z})

    add("t004", 0, 0, (nan, 0.30, nan), 1.0)                  # probeC pseudo hotspot, one branch fired -> supported
    add("t004", 1, 100, (0.05, 0.05, nan), 1.0)               # probeC pseudo hotspot, no detector evidence
    add("t005", 2, 200, (0.20, nan, nan), 1.0)                # supported
    for cid, z in enumerate((9.0, 12.0, 8.5, nan)):           # gray: rank 1 = cand 1, rank 2 = cand 0; cand 2 is rank 3
        add("t003", cid, 100 * cid, (0.0, 0.0, 0.0), z)
    add("t002", 0, 0, (0.0, 0.0, 0.0), 3.0)                   # below z
    add("t006", 0, 0, (0.9, 0.9, 0.9), 50.0)                  # pseudo image: the gray rule never applies
    paths = (V.tbl("test", "candidates"), V.tbl("test", "crop_cls_probs"))
    try:
        V.save_df(pd.DataFrame(crow), paths[0])
        V.save_df(pd.DataFrame(prow), paths[1])
        G.clear_cache()
        sup = G.protected_set("probeC_pseudo_supported")
        assert sorted(zip(sup["key"], sup["src_reason"])) == [(ir("t004"), "H0s"), (ir("t005"), HEDGE)], sup
        rule = G.protected_set("v2_probeC_rule")
        assert sorted(zip(rule["key"], rule["origin"])) == [(ir("t003"), "v2_cand:0"), (ir("t003"), "v2_cand:1")], rule
        assert all(r == "" for r in rule["src_reason"])
        # coverage bookkeeping: protected objects on images missing from a submission are reported, not hidden
        sub, recs, _ = plan()
        cov = G.guard_coverage(sub, "probeC_gray", GP)
        assert cov["n"] == cov["n_set"] == 3 and cov["n_absent"] == 0
        part = {k: v for k, v in sub.items() if k != ir("t002")}
        cov = G.guard_coverage(part, "probeC_gray", GP)
        assert cov["n"] == 2 and cov["n_verbatim"] == 2 and cov["n_set"] == 3 and cov["n_absent"] == 1
    finally:
        for fp in paths:
            if fp.exists():
                fp.unlink()
        G.clear_cache()


def test_real_engine_meta_through_plan_and_write():
    """WP-G interface: a real s5v2_engine.Evaluator (in-process) behind EnginePredictor -> plan_variant with the
    real resolve_params -> plan files (parquet round trip of the engine meta) -> ladder -> fill request -> write
    steps 1-3 -> v1 validate."""
    import pandas as pd
    import s5v2_engine as E2
    import stage5_submit as SS

    def rect(x0, y0, x1, y1):
        return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]

    def cand(cid, box, **kw):
        r = {"cand_id": cid, "poly": json.dumps(rect(*box)), "f_panel_seg": 0.9, "f_panel_obb": 0.85, "f_vote": 1.0,
             "f_max_panel": 0.9, "f_anom_seg": 0.0, "f_anom_obb": 0.0, "f_max_anom": 0.0, "mask_frac": 1.0,
             "corner_std": 0.5, "rel_area": 1.0, "p_anom": 0.01}
        r.update(kw)
        return r

    quiet = dict(f_anom_obbg=0.0, f_panel_obbg=0.9, p_vis_cal=0.02, p_anom_cal=0.02, p_tab_cal=0.02, u3=0.3,
                 u3_d99=0.3, v3_zmax=0.5, v3_n_nb=5.0, v3_d95_n=0.1, v3_score=0.3)
    hi = dict(f_anom_seg=0.9, f_anom_obb=0.9, f_anom_obbg=0.9, f_max_anom=0.9, p_vis_cal=0.9, p_anom_cal=0.9, u3=0.99)
    frames, masks = [], {}

    def push(rows, key, domain):
        d = pd.DataFrame(rows)
        for c, v in (("domain", domain), ("view", "orig"), ("key", key)):
            d.insert(0, c, v)
        frames.append(d)

    for s in STEMS:
        m = np.zeros((1080, 1920), dtype=bool)
        m[10:160, 10:110] = m[10:160, 200:300] = True
        masks[eo(s)] = m
        crack = dict(p_anom=0.95, f_anom_seg=0.9, f_anom_obb=0.9, f_max_anom=0.9, rsn_reason="C0s", rsn_src="v1")
        push([cand(0, (10, 10, 110, 160)), cand(1, (200, 10, 300, 160), **(crack if s == "t001" else {}))], eo(s), "EO")
        m = np.zeros((512, 640), dtype=bool)
        rows = []
        for i, x in enumerate((0, 100, 200, 300)):
            m[100:160, x + 1:x + 41] = True
            r = cand(i, (x + 1, 100, x + 41, 160), **quiet)
            if (s in PSEUDO and i in (1, 3)) or (s == "t003" and i == 2):
                r.update(hi)
                if i != 3:                                    # cand 3: an anomaly WITHOUT a Stage-4 row
                    r.update(rsn_reason="H1s", rsn_src="vlm+clf+xm", vlm_src="v2_infer", xm_e=(s == "t005"),
                             rsn_cause_probs=json.dumps({"hotspot_1": 0.7, "hotspot_0": 0.3}))
            rows.append(r)
        masks[ir(s)] = m
        push(rows, ir(s), V.domain_of(ir(s)))
    units = E2.units_for("test", STEMS)
    pred = SUB.EnginePredictor.__new__(SUB.EnginePredictor)
    pred.keys = list(KEYS)
    pred.ev = E2.Evaluator(units, E2.cands_by_uid(pd.concat(frames, ignore_index=True)), None, None, None, 1,
                           masks=masks)
    params = {"version": 2, "global": {}, "EO": {}, "IR_gray": {}, "IR_pseudo": {}}
    c5 = cfg5(count_guard={"enable": True, "range": {"primary": [0, 4]}})
    try:
        pm = pred.predict(params)
        assert set(pm) == set(KEYS) and all(len(o) == len(m) for o, m in pm.values())
        sub, recs, info = SUB.plan_variant("primary", params, pred.predict, KEYS, {ir("t005"): True}, c5)
    finally:
        pred.close()
    cg = info["count_guard"]
    assert cg["before"] == 7 and 0 <= cg["after"] <= 4 and not cg["count_guard_unreachable"], cg
    assert [s_["param"] for s_ in cg["steps"]][:6] == ["g_u", "g_u", "g_t_det", "g_t_det", "g_k", "gate"], cg["steps"]
    assert set(cg["params_after"]) == set(SUB.GATE_DEFAULTS) and cg["params_after"]["gate"] is False
    assert G.guard_coverage(sub, "probeC_gray", GP)["n_verbatim"] == 3
    crack = [(o, m) for o, m in zip(sub[eo("t001")], recs[eo("t001")]) if o["label"] == "crack"]
    assert len(crack) == 1 and crack[0][0]["reason"] == "C0s" and crack[0][1]["reason_src"] == "v1"
    t3 = [(o, m) for o, m in zip(sub[ir("t003")], recs[ir("t003")]) if o["label"] == "hotspot"]
    assert len(t3) == 1 and t3[0][1]["cand_id"] == 2 and t3[0][1]["reason_src"] == "vlm+clf+xm"
    assert t3[0][1]["xm_e"] is False and t3[0][1]["domain"] == "IR_gray" and t3[0][1]["base_src"] == "v2"
    # plan files: the engine meta survives the parquet round trip unchanged
    SUB.save_plan("primary", sub, recs, info)
    try:
        s2, r2, i2 = SUB.load_plan("primary")
    finally:
        for f in SUB.PLAN_DIR.glob("primary*"):
            f.unlink()
    assert s2 == json.loads(json.dumps(sub)) and i2["count_guard"]["after"] == cg["after"]
    pd.testing.assert_frame_equal(G.records_frame(sub, recs), G.records_frame(s2, r2), check_dtype=False)
    fr = G.records_frame(s2, r2)
    assert {"s_fuse", "n_det", "gate_fire", "u3", "geom_src", "engine_reason"} <= set(fr.columns)
    assert fr["xm_e"].dtype == bool and str(fr["cand_id"].dtype) == "int64"
    # ladder + fill request + write steps on the reloaded plan
    lad = SUB.plan_ladder(s2, r2, KEYS, c5["guard"])
    plans = {"primary": (s2, r2), **{n: (a, b) for n, (a, b, _) in lad.items()}}
    rt = SUB.ReasonTable(reason_rows())
    req = SUB.build_fill_request(plans, rt)
    g = req[(req["key"] == ir("t004")) & (req["cand_id"] == 0)].iloc[0]       # guard-relabelled v2 panel
    assert g["origin"] == "guard:v1_primary_pseudo" and g["n_variants"] == 4
    for n, (a, b) in plans.items():
        SUB.finalize_file(n, "variant" if n == "primary" else "ladder", a, b, rt, {}, c5)
        SS.validate(SUB.clean_sub(a, KEYS), KEYS)
        st = SUB.file_stats(a, b)
        assert st["contradictions"] == 0 and st["verbatim_n"] == 3 and st["domains"]["EO"]["cracks"] == 1, (n, st)


# ----------------------------------------------------------------------------- real inherited submissions
REAL_CODE = r'''
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, SRC)
import v2common as V
import numpy as np
import s5v2_guard as G, s5v2_submit as SUB, s5v2_audit as AUD
import stage5_submit as SS
import v2_run_stage as RS
assert not V.under_v1(V.V2) and V.V2 != V.V2_MAIN
gp = V.cfg()["stage5"]["guard"]
pc = G.protected_set("probeC_gray")
pp = G.protected_set("v1_primary_pseudo")
h0 = G.uniform_hedge()
assert len(pc) == 179 and int((pc["origin"] == "v1_primary").sum()) == 40, (len(pc), pc["origin"].value_counts())
assert len(pp) == 87, len(pp)
assert h0 == "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。", h0
assert int((pc["src_reason"] == h0).sum()) == 88, int((pc["src_reason"] == h0).sum())
keys_all, keys = SUB.run_keys()
assert len(keys_all) == 1392 and keys == keys_all
prim = G.v1_sub("primary")
pm = {k: ([dict(o) for o in prim[k]],
          [{"cand_id": i, "kind": "det", "score": 1.0, "reason_src": "v1" if o["label"] == "crack" else None}
           for i, o in enumerate(prim[k])]) for k in keys}
predict = lambda params, domains=V.DOMAINS: {k: v for k, v in pm.items() if V.domain_of(k) in domains}
cfg5 = dict(V.cfg()["stage5"])
cfg5["count_guard"] = {"enable": True, "range": {"primary": [50, 700]}}
sub, recs, info = SUB.plan_variant("primary", {}, predict, keys, {}, cfg5,
                                   resolve=lambda p, d: {**SUB.GATE_DEFAULTS, **p.get(d, {})})
assert info["guard"]["probeC_gray"]["n_added"] == 179 and info["guard"]["probeC_gray"]["n_removed"] == 179
assert info["guard"]["v1_primary_pseudo"]["covered"] == 87 and info["count_guard"]["after"] == 87
assert G.count_hotspots(sub, "IR_gray") == 179 and G.count_hotspots(sub, "IR_pseudo") == 87
assert sum(len(v) for v in sub.values()) == sum(len(v) for v in prim.values())
lad = SUB.plan_ladder(sub, recs, keys, gp)
base = G.v1_sub("probeC")
l1 = lad["L1_pseudo_only"][0]
assert all(l1[k] == base[k] for k in keys if V.domain_of(k) != "IR_pseudo")
assert all([o["points"] for o in l1[k]] == [o["points"] for o in base[k]] for k in keys)
assert G.count_hotspots(l1, "IR_pseudo") == 87 and lad["L1_pseudo_only"][2]["pseudo_base_reverted"] == 1004
plans = {"primary": (sub, recs)} | {n: (s, r) for n, (s, r, _) in lad.items()}
rt = SUB.ReasonTable()
req = SUB.build_fill_request(plans, rt)
assert len(req) == 87 and set(req["origin"]) == {"v2"} and not req["key"].map(lambda k: not V.is_pseudo(k)).any()
prot = RS.protected_probeC_gray(set(V.test_stems()))
assert len(prot) == 179
named = V.cfg()["stage5"]["audit"]["named"]
out_dir = V.SUBS
for name, (s, r) in plans.items():
    winfo = SUB.finalize_file(name, "variant" if name == "primary" else "ladder", s, r, rt, {}, cfg5)
    out = SUB.clean_sub(s, keys_all)
    SS.validate(out, keys_all)
    path = V.guard_write(SUB.sub_path(name))
    SS.write_submission(path, out)
    chk = SS.official_check(path)
    assert chk["passed"], chk
    back = json.loads(path.read_bytes().decode("utf-8"))
    for key, pts, reason in prot:                      # the exact rule of v2_run_stage.py check
        p0 = np.asarray(pts, dtype=np.float64)
        assert any(o["label"] == "hotspot" and np.allclose(np.asarray(o["points"], dtype=np.float64), p0, atol=1e-6)
                   and o.get("reason") == reason for o in back[key]), (name, key)
    st = SUB.file_stats(s, r)
    assert st["verbatim_n"] == 179 and st["verbatim_h0_n"] == 88 and st["contradictions"] == 0, (name, st)
    assert st["nonverbatim_hotspots"] == 87 and st["hedge_n"] == 87 and st["domains"]["EO"]["cracks"] == 41
    for stem in named["must_hit"]:
        assert any(o["label"] == "hotspot" for o in back[V.C.key_of("test", "IR", stem)]), (name, stem)
    for stem in named["must_be_empty"]:
        assert not any(o["label"] == "hotspot" for o in back[V.C.key_of("test", "IR", stem)]), (name, stem)
    df = G.records_frame(s, r)
    V.save_df(df, V.TEST / f"stage5_pred_meta_{name}.parquet")
    print(name, "check PASSED", path.stat().st_size, "bytes", st["domains"]["IR_gray"]["hotspots"],
          st["domains"]["IR_pseudo"]["hotspots"], st["reason_src_hist"])
# L1 with every pseudo hotspot on v1 geometry and v1-fallback sentences is probeC with 1004 pseudo hotspots reverted
files = AUD.load_files(keys)
assert list(files)[:4] == ["v0", "v1_primary", "v1_probeB", "v1_probeC"] and "v2_primary" in files
c = AUD.domain_counts(files["v1_probeC"], "IR_pseudo")
assert c["n"] == 1091 and AUD.domain_counts(files["v2_primary"], "IR_gray")["n"] == 179
nt = AUD.named_table(files, named, set(V.test_stems()))
assert all(v == "PASS" for s in named["must_hit"] + named["must_be_empty"] for v in nt[s]["status"].values()), nt
ag = AUD.agreement({k: files[k] for k in ("v1_probeC", "v2_primary")}, "IR_gray")
assert ag["v1_probeC"]["v2_primary"]["share"] == 1.0
AUD.vis_image(named["must_hit"][0], "primary", files["v1_probeC"][V.C.key_of("test", "IR", named["must_hit"][0])],
              files["v2_primary"][V.C.key_of("test", "IR", named["must_hit"][0])], V.DIAG / "vis_test.jpg")
assert (V.DIAG / "vis_test.jpg").stat().st_size > 20000
# ---- the real CLI chain: plan -> (fill rows) -> write -> audit -> report, engine replaced by the v1 objects
import pandas as pd
import s5v2_report as REP
for f in SUB.PARAM_FILES.values():
    V.write_json(f, {"version": 2, "global": {}, "EO": {}, "IR_gray": {}, "IR_pseudo": {}, "meta": {"stub": True}})
class FakeEngine:
    def __init__(self, keys, workers): pass
    def predict(self, params, domains=V.DOMAINS): return predict(params, domains)
    def close(self): pass
SUB.EnginePredictor = FakeEngine
h1 = [s_ for s_ in __import__("reasonbank").load_bank()["candidates"]
      if SUB.cluster_of(s_) == "hotspot_1"][0]
rows = []                                  # a Stage-4 table with one row: a hotspot_1 sentence on an xm_e image
k0 = [k for k in keys if V.domain_of(k) == "IR_pseudo" and any(o["label"] == "hotspot" for o in prim[k])][0]
c0 = [i for i, o in enumerate(prim[k0]) if o["label"] == "hotspot"][0]
rows.append({"key": k0, "split": "test", "mod": "IR", "stem": V.C.parse_key(k0)[2], "source": "cand", "cand_id": c0,
             "gt_idx": -1, "label": "hotspot", "reason": h1, "cause_probs": json.dumps({"hotspot_1": 0.9, "hotspot_0": 0.1}),
             "view": "orig", "domain": "IR_pseudo", "xm_e": True, "vlm_src": "v2_infer", "reason_src": "vlm+clf+xm",
             "filled": False, "fill_id": -1})
V.save_df(pd.DataFrame(rows), V.tbl("test", "reason_mbr"))
c1 = pd.read_parquet(V.V1_TEST / "candidates.parquet")
c1 = c1[c1["mod"] == "IR"].copy()
c1["view"], c1["f_anom_obbg"] = "orig", 0.0
V.save_df(c1[["key", "split", "mod", "stem", "view", "cand_id", "poly", "f_anom_seg", "f_anom_obb", "f_anom_obbg"]],
          V.tbl("test", "candidates"))
p1 = pd.read_parquet(V.V1_TEST / "crop_cls_probs.parquet", columns=["key", "mod", "source", "cand_id", "p_anom", "v2_zknn"])
p1["view"] = "orig"
V.save_df(p1, V.tbl("test", "crop_cls_probs"))
rule = G.protected_set("v2_probeC_rule")
supp = G.protected_set("probeC_pseudo_supported")
gi = G.guard_records(G.copy_sub(sub), G.copy_recs(recs), rule, "v2_probeC_rule", gp)
print("v2_probeC_rule on the v1 tables:", len(rule), gi, "| probeC_pseudo_supported:", len(supp))
assert len(rule) >= 139 and gi["covered"] >= 139, gi          # the probeC rule recomputed: its 139 rescues are verbatim
assert 87 <= len(supp) <= 1091 and not supp["key"].map(lambda k: not V.is_pseudo(k)).any()
sys.argv = ["s5v2_submit.py", "--steps", "plan", "--workers", "1"]
SUB.main()
req = V.load_df(SUB.FILL_REQUEST)
assert list(req.columns) == SUB.FILL_COLS, list(req.columns)
r0 = req[(req["key"] == k0) & (req["cand_id"] == c0)]
# the engine hotspot that already has a VLM row is requested only by the ladder rungs that relabel v1 geometry (pending)
assert len(r0) == 1 and r0.iloc[0]["variants"] == "L1_pseudo_only,L2", r0
assert len(req) >= 87 and int((req["cand_id"] < 0).sum()) == gi["append"], (len(req), gi)
cgi = {n: V.read_json(SUB.PLAN_DIR / f"{n}_info.json")["count_guard"] for n in SUB.VARIANTS}
print("count guard:", {n: (c["before"], c["after"], len(c["steps"]), c["count_guard_unreachable"], c.get("reason")) for n, c in cgi.items()})
assert cgi["primary"]["count_guard_unreachable"] and cgi["primary"]["params_after"]["t_anom"] == 0.5, cgi["primary"]["params_after"]
sys.argv = ["s5v2_submit.py", "--steps", "write"]
SUB.main()
stats = V.read_json(SUB.STATS_JSON)
assert list(stats["files"]) == ["primary", "high_prec", "cliff_safe", "L1_pseudo_only", "L2", "L3"], list(stats["files"])
assert stats["upload_order"] == ["L1_pseudo_only", "L2", "L3", "primary"]
for name, node in stats["files"].items():
    assert node["check"]["passed"] and node["contradictions"] == 0 and node["xmc_n"] == 1, (name, node["xmc_n"])
    assert node["guard_coverage"]["probeC_gray"]["n_verbatim"] == 179
    assert RS._file_node(stats, name) is node
    m = V.load_df(V.TEST / f"stage5_pred_meta_{name}.parquet")
    assert {"label", "reason", "reason_src", "xm_e", "guard", "reason_pending", "cand_id", "view", "domain"} <= set(m.columns)
    assert not m["reason_pending"].any() and int((m["reason_src"] == "guard_v1_verbatim").sum()) == 179
    assert int(m["reason_src"].astype(str).str.endswith("+xmc").sum()) == 1
assert stats["files"]["cliff_safe"]["coverage_n"] >= 1 and not stats["files"]["cliff_safe"]["clusters_missing"]
assert stats["files"]["high_prec"]["domains"]["IR_pseudo"]["hotspots"] == 87
sums = (V.SUBS / "SHA256SUMS.txt").read_text().split()
assert "sub_v2_L1_pseudo_only.json" in sums and len(sums) == 12
sys.argv = ["s5v2_audit.py"]
AUD.main()
nj = V.read_json(AUD.OUT / "named.json")
assert all(v == "PASS" for s_ in named["must_hit"] + named["must_be_empty"] for v in nj[s_]["status"].values()), nj
n_vis = len(list((AUD.OUT / "vis").glob("*.jpg")))
assert n_vis == 3 * len([x for r_ in ("vis", "must_hit", "must_be_empty", "warn_only") for x in named[r_]]) + 30, n_vis
assert (AUD.OUT / "counts.md").stat().st_size > 2000
# report on real GT / masks: OOF predictions = the inherited v1 OOF predictions of 60 stems (+ their agc twins)
v1o = V.read_json(V.inh("v1_stage5/oof_stage5_pred_primary.json"))
gt = V.C.load_gt()
hot_stems = sorted({V.C.parse_key(k)[2] for k, objs in gt.items() if any(o["label"] != "solar_panel" for o in objs)})
stems = hot_stems[::max(1, len(hot_stems) // 45)][:45] + sorted(set(V.C.stems("train")) - set(hot_stems))[:15]
oof = {}
for s_ in stems:
    for mod in ("EO", "IR"):
        k = V.C.key_of("train", mod, s_)
        oof[k] = v1o.get(k, [])
        if mod == "IR":
            oof[k + "#agc"] = v1o.get(k, [])
for name in SUB.VARIANTS:
    V.write_json(V.OOF / f"stage5_pred_{name}.json", oof)
sys.argv = ["s5v2_report.py", "--workers", "4"]
try:
    REP.main()
except SystemExit as e:
    assert e.code in (0, None), f"s5v2_report exit {e.code}"
assert V.is_done("STAGE_5"), "STAGE_5.DONE not written"
rd = V.read_json(REP.REPORT_DATA)
eo4 = rd["acceptance"]["4"]["EO"]
assert {"corner_offset_v1", "corner_offset_v2", "corner_px_v1", "corner_px_v2"} <= set(eo4), eo4
assert abs(eo4["corner_offset_v1"] - eo4["corner_offset_v2"]) < 1e-9 and eo4["corner_px_v1"] == eo4["corner_px_v2"] > 0
assert set(rd["acceptance"]) == {"1", "2", "3", "4", "5", "6"} and rd["acceptance"]["5"]["status"] in ("PASS", "WARN")
A = rd["oof"]["primary"]["A"]
assert 0.5 < A["F1_TIoU"] <= 1.0 and 0.0 <= A["F1_TEXT"] <= 1.0, A
assert abs(rd["oof"]["primary"]["B_all"]["F1_TIoU"] - A["F1_TIoU"]) < 1e-9          # agc twins = orig predictions
md = REP.REPORT_MD.read_text(encoding="utf-8")
for h in ("## 1. 驗收表", "## 2. OOF", "## 3. 定位殘差", "## 4. 幾何", "## 8. 提交檔", "## 9. 誠實評估聲明"):
    assert h in md, h
print("report", len(md), "chars; warnings:", len(rd["warnings"]), "| A", round(A["score"], 4), "corner_px EO", round(eo4["corner_px_v1"], 3))
for w in rd["warnings"]:
    print("  report warning:", w[:230])
assert not V.VIOLATION_LOG.exists() or V.VIOLATION_LOG.stat().st_size == 0 or os.environ.get("VLOG0") == str(V.VIOLATION_LOG.stat().st_size)
print("REAL_OK")
'''


def test_real_inherited_submissions():
    real = Path(os.environ.get("AICUP_REAL_ROOT", Path.home() / "aicup"))
    if not (real / "plan_v2" / "inherited" / "v1_subs" / "probeC.json").exists() or \
            not (real / "plan_v2" / "cache" / "ir_detrend3" / "test").is_dir():
        print("  (skipped: no real inherited v1 submissions under", real, ")")
        return
    vlog = real / "plan_v2" / "logs" / "write_guard_violations.log"
    tmp = tempfile.mkdtemp(prefix="aicup_v2_wph_")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AICUP_")}
    env.update(AICUP_ROOT=str(real), AICUP_PLAN=str(Path(tmp) / "plan_v2_wph"), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", VLOG0=str(vlog.stat().st_size) if vlog.exists() else "")
    code = f"SRC = {str(_env.V2_CODE / 'src')!r}\n" + REAL_CODE
    try:
        r = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, cwd=tmp)
        assert r.returncode == 0 and "REAL_OK" in r.stdout, f"\n--- stdout\n{r.stdout[-3000:]}\n--- stderr\n{r.stderr[-6000:]}"
        print("   ", "\n    ".join(ln for ln in r.stdout.strip().splitlines() if not ln.startswith("[")))
    finally:
        subprocess.run(["rm", "-rf", "--", tmp], check=False)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:                                    # noqa: BLE001 - the runner reports every failure
            import traceback
            failed += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
