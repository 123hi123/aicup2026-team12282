# -*- coding: utf-8 -*-
"""Stage 5 cliff guard (SCHEMAS_V2.md section 9.6, WP-H).

Protected sets (all on TEST IR images), built from the inherited v1 submissions and the v2 test tables:
  probeC_gray              the 179 hotspot objects of inherited/v1_subs/probeC.json on gray images  -> VERBATIM
  v1_primary_pseudo        the 87 hotspot objects of inherited/v1_subs/primary.json on pseudo-colour images
  v2_probeC_rule           v2 gray test candidates with legacy v2_zknn >= z and in-image rank <= rank
  probeC_pseudo_supported  probeC pseudo hotspots whose best-IoU v2 candidate carries detector anomaly evidence

`probeC_gray` is applied VERBATIM (apply_verbatim): every v2 IR object overlapping a protected object (IoU >=
guard.iou) is removed and the protected object is appended unchanged (points, label, sentence). The other sets go
through apply_guard (probeD `relabel` logic generalised: skip when covered, relabel the best-IoU panel, else append
the protected polygon); those objects are marked reason_pending and get their sentence from S5_fill.

A submission under construction is the pair (sub, meta):
  sub   {key: [object dict, ...]}                     (objects: label, points, [reason])
  meta  one row per object (key, obj = index in sub[key]) - meta_frame_v2 columns + guard, reason_pending, xm_e, ...
Internally the meta table is handled as records {key: [dict, ...]} aligned with sub (meta_records / records_frame).

This module has no CLI; s5v2_submit.py drives it.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import json
import math
from functools import lru_cache

import numpy as np

C = V.C

SETS = ("probeC_gray", "v1_primary_pseudo", "v2_probeC_rule", "probeC_pseudo_supported")
VERBATIM_SET = "probeC_gray"
SRC_VERBATIM = "guard_v1_verbatim"
SRC_GUARD = "guard_v1"
SRC_GUARD_HEDGE = "guard_v1_hedge"
SET_COLS = ["key", "poly", "src_reason", "origin"]

# meta columns written by WP-H (name -> kind); everything else an engine meta dict carries is kept as is
STR_COLS = ("label", "kind", "view", "domain", "reason_src", "vlm_src", "geom_src", "reason", "points", "cause_probs",
            "guard", "guard_reason", "fill_ref", "base_src")
BOOL_COLS = ("rescued", "gate_fire", "reason_pending", "xm_e")
INT_COLS = ("obj", "cand_id", "fill_id")
FLOAT_COLS = ("score", "s_panel", "s_anom", "s_fuse", "n_det", "u3", "v3_zmax", "v3_d95_n")
META_ORDER = ("key", "obj", "label", "cand_id", "kind", "view", "domain", "score", "s_panel", "s_anom", "s_fuse",
              "n_det", "gate_fire", "rescued", "u3", "v3_zmax", "v3_d95_n", "geom_src", "reason_src", "vlm_src",
              "reason", "cause_probs", "points", "guard", "reason_pending", "xm_e", "guard_reason", "fill_ref",
              "fill_id", "base_src")


# ----------------------------------------------------------------------------- small helpers
def is_ir(key: str) -> bool:
    return C.parse_key(key)[1] == "IR"


def _none(v):
    """NaN / pandas NA -> None (string columns of a parquet table come back with NaN for missing values)."""
    if v is None:
        return None
    if isinstance(v, float) and v != v:
        return None
    if type(v).__name__ in ("NAType", "NaTType"):
        return None
    return v


def pts_json(points) -> str:
    """Canonical JSON of a point list (floats, no rounding: verbatim objects must keep their exact values)."""
    return json.dumps([[float(x), float(y)] for x, y in points])


def geom(points):
    """Grader-equivalent shapely geometry of a point list (v1 common.to_shapely)."""
    return C.to_shapely(points)


def iou_cover(G, P) -> tuple:
    """(IoU(G, P), |G ∩ P| / |G|) of two shapely geometries."""
    ga, pa = G.area, P.area
    if ga <= 0 or pa <= 0:
        return 0.0, 0.0
    inter = G.intersection(P).area
    uni = ga + pa - inter
    return (inter / uni if uni > 0 else 0.0), inter / ga


def new_record(key: str, **kw) -> dict:
    """Meta record of an object that does not come from the decision engine."""
    r = {"cand_id": -1, "kind": "guard", "view": "orig", "domain": V.domain_of(key), "score": None,
         "reason_src": None, "vlm_src": None, "cause_probs": None, "rescued": False, "gate_fire": False,
         "guard": "", "reason_pending": False, "xm_e": False, "guard_reason": None, "fill_ref": None, "fill_id": -1,
         "base_src": None}
    r.update(kw)
    return r


def meta_records(meta, sub: dict) -> dict:
    """meta DataFrame -> {key: [record dict, ...]} aligned with sub[key] (ordered by `obj`). Raises when the table
    and the submission disagree on the number of objects of an image."""
    recs = {k: [] for k in sub}
    if meta is not None and len(meta):
        cols = [c for c in meta.columns if c not in ("key", "obj", "label", "reason", "points")]
        m = meta.sort_values(["key", "obj"], kind="stable")
        keys = m["key"].tolist()
        data = {c: m[c].tolist() for c in cols}
        for i, k in enumerate(keys):
            if k not in recs:
                raise ValueError(f"meta table has rows for {k!r}, which is not a key of the submission")
            r = {c: _none(data[c][i]) for c in cols}
            cp = r.get("cause_probs")
            if isinstance(cp, str):
                r["cause_probs"] = json.loads(cp)
            recs[k].append(r)
    bad = [k for k in sub if len(recs[k]) != len(sub[k])]
    if bad:
        k = bad[0]
        raise ValueError(f"meta / submission mismatch on {len(bad)} images, e.g. {k}: {len(recs[k])} meta rows vs "
                         f"{len(sub[k])} objects")
    return recs


def records_frame(sub: dict, recs: dict):
    """(sub, records) -> meta DataFrame with stable dtypes (one row per object; key / obj / label / reason / points
    are regenerated from the submission, so the table can never drift from the written objects)."""
    import pandas as pd
    rows = []
    for k in sub:
        ms = recs.get(k, [])
        if len(ms) != len(sub[k]):
            raise ValueError(f"{k}: {len(ms)} meta records vs {len(sub[k])} objects")
        for j, (o, m) in enumerate(zip(sub[k], ms)):
            row = dict(m)
            cp = row.get("cause_probs")
            row["cause_probs"] = json.dumps(cp, ensure_ascii=False) if isinstance(cp, dict) and cp else None
            for c, v in list(row.items()):
                if isinstance(v, (dict, list, tuple)):
                    row[c] = json.dumps(v, ensure_ascii=False)
                elif isinstance(v, np.generic):
                    row[c] = v.item()
            row.update(key=k, obj=j, label=o["label"], reason=o.get("reason"), points=pts_json(o["points"]))
            rows.append(row)
    extra = sorted({c for r in rows for c in r} - set(META_ORDER))
    df = pd.DataFrame(rows, columns=list(META_ORDER) + extra)
    for c in BOOL_COLS:
        df[c] = [bool(v) if _none(v) is not None else False for v in df[c].tolist()]
    for c in INT_COLS:
        df[c] = [int(v) if _none(v) is not None else -1 for v in df[c].tolist()]
        df[c] = df[c].astype("int64")
    for c in FLOAT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in STR_COLS:
        vals = [None if _none(v) is None else str(v) for v in df[c].tolist()]
        df[c] = pd.Series(vals, dtype=object, index=df.index)
    return df


def copy_sub(sub: dict) -> dict:
    return {k: [dict(o) for o in objs] for k, objs in sub.items()}


def copy_recs(recs: dict) -> dict:
    return {k: [dict(m) for m in ms] for k, ms in recs.items()}


# ----------------------------------------------------------------------------- protected sets
def uniform_hedge() -> str:
    """H0 of section 8.4: the MBR sentence under the uniform distribution over the hotspot clusters (the sentence
    v1 probes B / C / D wrote when a candidate had no Stage-4 row)."""
    return _uniform_hedge()


@lru_cache(maxsize=1)
def _uniform_hedge() -> str:
    import reasonbank as rb
    cids = rb.clusters_for("hotspot")
    return rb.mbr_select({c: 1.0 / len(cids) for c in cids}, "hotspot")[0]


@lru_cache(maxsize=4)
def v1_sub(which: str) -> dict:
    """Inherited v1 submission (`primary` | `probeB` | `probeC`), read-only."""
    return V.read_json(V.inh(f"v1_subs/{which}.json"))


def run_stems():
    """Test stems the protected sets are restricted to (smoke: the run's test stems; full run: no restriction)."""
    return frozenset(V.test_stems()) if V.SMOKE else None


def _hotspots(sub: dict, pseudo: bool) -> list:
    """[(key, points, reason)] of the hotspot objects of a v1 submission on gray / pseudo-colour test IR images."""
    stems = run_stems()
    out = []
    for key, objs in sub.items():
        split, mod, stem = C.parse_key(key)
        if mod != "IR" or split != "test" or (stems is not None and stem not in stems):
            continue
        if V.is_pseudo(key) != pseudo:
            continue
        out += [(key, o["points"], o.get("reason") or "") for o in objs if o.get("label") == "hotspot"]
    return out


def _test_ir_candidates():
    """v2 test IR candidates (view orig) of the run, with a `stem` restriction in smoke."""
    c = V.load_df(V.tbl("test", "candidates"))
    c = c[(c["mod"] == "IR") & (c["view"] == "orig")]
    stems = run_stems()
    if stems is not None:
        c = c[c["stem"].isin(stems)]
    return c.reset_index(drop=True)


def _ready_poly(poly_json: str, key: str):
    """Candidate polygon -> submission-ready point list (clipped to the image, ordered, 2 decimals) or None."""
    import stage5_decide as D
    W, H = C.IMG_WH[C.parse_key(key)[1]]
    q = D.finalize_quad(C.poly_from_json(poly_json), W, H, True)
    return None if q is None else D._round_pts(q, 2)


def _set_probeC_gray() -> list:
    prim = {}
    for key, pts, _ in _hotspots(v1_sub("primary"), pseudo=False):
        prim.setdefault(key, set()).add(pts_json(pts))
    rows = []
    for key, pts, reason in _hotspots(v1_sub("probeC"), pseudo=False):
        origin = "v1_primary" if pts_json(pts) in prim.get(key, ()) else "probeC_rescue"
        rows.append((key, pts_json(pts), reason, origin))
    return rows


def _set_v1_primary_pseudo() -> list:
    return [(key, pts_json(pts), reason, "v1_primary") for key, pts, reason in _hotspots(v1_sub("primary"), True)]


def _set_v2_probeC_rule(p: dict) -> list:
    """The probeC rule (probes/probeC.py: v2_zknn >= z and in-image rank <= rank over the gray IR candidates that
    have a classifier row) recomputed on the v2 test tables."""
    cand = _test_ir_candidates()
    cls = V.load_df(V.tbl("test", "crop_cls_probs"))
    cls = cls[(cls["mod"] == "IR") & (cls["source"] == "cand") & (cls["view"] == "orig")]
    if "v2_zknn" not in cls.columns:
        raise KeyError(f"{V.tbl('test', 'crop_cls_probs')} has no legacy column v2_zknn (LEGACY_COLS, section 7.5); "
                       f"the v2_probeC_rule guard set cannot be built")
    m = cand[["key", "cand_id", "poly"]].merge(cls[["key", "cand_id", "v2_zknn"]], on=["key", "cand_id"])
    m = m[~m["key"].map(V.is_pseudo)].copy()
    if not len(m):
        return []
    m["zrank"] = m.groupby("key")["v2_zknn"].rank(ascending=False)
    rule = p["v2_probeC_rule"]
    m = m[(m["v2_zknn"] >= float(rule["z"])) & (m["zrank"] <= float(rule["rank"]))]
    rows = []
    for r in m.sort_values(["key", "cand_id"]).itertuples():
        pts = _ready_poly(r.poly, r.key)
        if pts is not None:
            rows.append((r.key, pts_json(pts), "", f"v2_cand:{int(r.cand_id)}"))
    return rows


def _set_probeC_pseudo_supported(p: dict) -> list:
    cand = _test_ir_candidates()
    need = ["f_anom_seg", "f_anom_obb", "f_anom_obbg"]
    miss = [c for c in need if c not in cand.columns]
    if miss:
        raise KeyError(f"{V.tbl('test', 'candidates')} has no column {miss} (section 6.3); the "
                       f"probeC_pseudo_supported guard set cannot be built")
    by_key = {k: g for k, g in cand.groupby("key")}
    t_min = float(p["pseudo_supported_min"])
    t_iou = float(p["iou"])
    rows = []
    for key, pts, reason in _hotspots(v1_sub("probeC"), pseudo=True):
        g = by_key.get(key)
        if g is None:
            continue
        G = geom(pts)
        best, det = 0.0, 0.0
        for poly, *f in zip(g["poly"].tolist(), *(g[c].tolist() for c in need)):
            iou, _ = iou_cover(G, geom(C.poly_from_json(poly)))
            if iou > best:                                # a branch without output for the candidate is NaN: ignored
                best, det = iou, max((float(v) for v in f if finite(v)), default=0.0)
        if best >= t_iou and det >= t_min:
            rows.append((key, pts_json(pts), reason, "probeC"))
    return rows


def guard_params() -> dict:
    return V.cfg()["stage5"]["guard"]


@lru_cache(maxsize=8)
def _protected(name: str):
    import pandas as pd
    p = guard_params()
    if name == "probeC_gray":
        rows = _set_probeC_gray()
    elif name == "v1_primary_pseudo":
        rows = _set_v1_primary_pseudo()
    elif name == "v2_probeC_rule":
        rows = _set_v2_probeC_rule(p)
    elif name == "probeC_pseudo_supported":
        rows = _set_probeC_pseudo_supported(p)
    else:
        raise ValueError(f"unknown protected set {name!r} (known: {SETS})")
    return pd.DataFrame(rows, columns=SET_COLS)


def protected_set(name: str):
    """DataFrame `key, poly, src_reason, origin` (poly = JSON point list, submission-ready; src_reason = the
    sentence the object carried in the v1 submission, '' when it has none)."""
    return _protected(name).copy()


def clear_cache() -> None:
    """Forget the cached protected sets / v1 submissions (unit tests rebuild their fixtures)."""
    _protected.cache_clear()
    v1_sub.cache_clear()
    _uniform_hedge.cache_clear()


def _by_key(prot) -> dict:
    out: dict = {}
    for key, poly, reason, origin in zip(prot["key"].tolist(), prot["poly"].tolist(), prot["src_reason"].tolist(),
                                         prot["origin"].tolist()):
        out.setdefault(key, []).append((json.loads(poly), reason or "", origin))
    return out


# ----------------------------------------------------------------------------- verbatim guard
def verbatim_records(sub: dict, recs: dict, prot, name: str, p: dict) -> dict:
    """In place. For every protected object g whose image is a key of `sub`: remove every non-verbatim IR object
    with IoU >= p['iou'] with g, then append g unchanged. Idempotent (earlier verbatim copies of the same set are
    replaced, never duplicated). -> info {n, n_added, n_removed, removed_by_label, n_absent_keys}."""
    t_iou = float(p["iou"])
    info = {"n": int(len(prot)), "n_added": 0, "n_removed": 0, "removed_by_label": {}, "n_absent_keys": 0}
    for key, gs in _by_key(prot).items():
        if key not in sub:
            info["n_absent_keys"] += 1
            continue
        if not is_ir(key):
            raise ValueError(f"protected set {name}: {key} is not an IR image")
        G = [geom(pts) for pts, _, _ in gs]
        objs, ms = [], []
        for o, m in zip(sub[key], recs[key]):
            if m.get("reason_src") == SRC_VERBATIM:
                if m.get("guard") == name:                # an earlier application of this set: re-appended below
                    continue
                objs.append(o)
                ms.append(m)
                continue
            P = geom(o["points"])
            if any(iou_cover(g, P)[0] >= t_iou for g in G):
                info["n_removed"] += 1
                info["removed_by_label"][o["label"]] = info["removed_by_label"].get(o["label"], 0) + 1
                continue
            objs.append(o)
            ms.append(m)
        for pts, reason, origin in gs:
            objs.append({"label": "hotspot", "points": [[float(x), float(y)] for x, y in pts], "reason": reason})
            ms.append(new_record(key, kind="guard", reason_src=SRC_VERBATIM, guard=name, guard_reason=reason,
                                 base_src=origin, score=10.0))
            info["n_added"] += 1
        sub[key], recs[key] = objs, ms
    return info


def apply_verbatim(sub: dict, meta, name: str, p: dict) -> tuple:
    """Section 9.6: verbatim protection of set `name` (probeC_gray). -> (sub', meta')."""
    sub2 = copy_sub(sub)
    recs = meta_records(meta, sub2)
    verbatim_records(sub2, recs, protected_set(name), name, p)
    return sub2, records_frame(sub2, recs)


# ----------------------------------------------------------------------------- relabel guard
def guard_records(sub: dict, recs: dict, prot, name: str, p: dict) -> dict:
    """In place, probeD `relabel` generalised. For every protected object g whose image is a key of `sub`:
      covered  an emitted hotspot covers > p['cover'] of g's area or has IoU >= p['iou'] with g  -> nothing;
      relabel  else the emitted solar_panel with the best IoU >= p['iou'] becomes a hotspot (v2 points and
               cand_id kept);
      append   else g's own polygon is appended as a hotspot (cand_id = -1).
    Relabelled / appended objects: guard = name, reason_pending = True, reason = '' (the sentence comes from
    S5_fill; `guard_reason` keeps g's v1 sentence for the fill-failure fallback). Verbatim objects are never
    modified. -> info {n, covered, relabel, append, n_absent_keys}."""
    t_iou, t_cov = float(p["iou"]), float(p["cover"])
    info = {"n": int(len(prot)), "covered": 0, "relabel": 0, "append": 0, "n_absent_keys": 0}
    for key, gs in _by_key(prot).items():
        if key not in sub:
            info["n_absent_keys"] += 1
            continue
        if not is_ir(key):
            raise ValueError(f"protected set {name}: {key} is not an IR image")
        objs, ms = sub[key], recs[key]
        P = [geom(o["points"]) for o in objs]
        for pts, reason, origin in gs:
            G = geom(pts)
            covered = False
            best, bi = 0.0, -1
            for j, o in enumerate(objs):
                iou, cov = iou_cover(G, P[j])
                if o["label"] == "hotspot":
                    if cov > t_cov or iou >= t_iou:
                        covered = True
                        break
                elif o["label"] == "solar_panel" and iou > best:
                    best, bi = iou, j
            if covered:
                info["covered"] += 1
                continue
            if bi >= 0 and best >= t_iou:
                o = objs[bi]
                objs[bi] = {"label": "hotspot", "points": o["points"], "reason": ""}
                m = dict(ms[bi])
                cid = -1 if m.get("cand_id") is None else int(m["cand_id"])
                m.update(cand_id=cid, guard=name, reason_pending=True, guard_reason=reason, reason_src=None,
                         vlm_src=None, base_src=origin, fill_ref=None if cid >= 0 else pts_json(o["points"]))
                ms[bi] = m
                info["relabel"] += 1
            else:
                q = [[float(x), float(y)] for x, y in pts]
                objs.append({"label": "hotspot", "points": q, "reason": ""})
                ms.append(new_record(key, kind="guard", guard=name, reason_pending=True, guard_reason=reason,
                                     base_src=origin, fill_ref=pts_json(q), score=10.0))
                P.append(G)
                info["append"] += 1
    return info


def apply_guard(sub: dict, meta, names: list, p: dict) -> tuple:
    """Section 9.6: relabel guard of the non-verbatim sets `names`, in order. -> (sub', meta')."""
    sub2 = copy_sub(sub)
    recs = meta_records(meta, sub2)
    for name in names:
        if name == VERBATIM_SET:
            raise ValueError(f"{VERBATIM_SET} is a verbatim set: use apply_verbatim")
        guard_records(sub2, recs, protected_set(name), name, p)
    return sub2, records_frame(sub2, recs)


# ----------------------------------------------------------------------------- coverage
def guard_coverage(sub: dict, name: str, p: dict, prot=None) -> dict:
    """{n, n_covered, n_verbatim, missing}: over the protected objects of `name` whose image is a key of `sub`,
    n_verbatim = present as a hotspot with identical points (1e-6) and the identical sentence; n_covered = verbatim
    or covered by an emitted hotspot (cover > p['cover'] or IoU >= p['iou']). `missing` lists the objects that are
    not verbatim (probeC_gray) / not covered (other sets), at most 20 (`n_missing` is the full count). `n_set` is
    the size of the whole protected set and `n_absent` = n_set - n the objects whose image is not in `sub`."""
    prot = protected_set(name) if prot is None else prot
    t_iou, t_cov = float(p["iou"]), float(p["cover"])
    n = n_cov = n_verb = 0
    missing = []
    for key, gs in _by_key(prot).items():
        if key not in sub:
            continue
        hot = [o for o in sub[key] if o.get("label") == "hotspot"]
        H = [geom(o["points"]) for o in hot]
        A = [np.asarray(o["points"], dtype=np.float64) for o in hot]
        for pts, reason, _ in gs:
            n += 1
            g0 = np.asarray(pts, dtype=np.float64)
            verb = any(a.shape == g0.shape and np.allclose(a, g0, atol=1e-6, rtol=0.0) and
                       (o.get("reason") or "") == reason for a, o in zip(A, hot))
            G = geom(pts)
            cov = verb
            if not cov:
                for h in H:
                    iou, c = iou_cover(G, h)
                    if c > t_cov or iou >= t_iou:
                        cov = True
                        break
            n_verb += verb
            n_cov += cov
            if not (verb if name == VERBATIM_SET else cov):
                missing.append({"key": key, "points": pts})
    return {"n": n, "n_covered": n_cov, "n_verbatim": n_verb, "n_missing": len(missing), "missing": missing[:20],
            "n_set": int(len(prot)), "n_absent": int(len(prot)) - n,
            "verbatim_share": (n_verb / n) if n else 1.0, "covered_share": (n_cov / n) if n else 1.0}


def count_hotspots(sub: dict, domain: str | None = None) -> int:
    """Emitted hotspots of a submission (optionally of one IR domain: IR_gray | IR_pseudo)."""
    n = 0
    for k, objs in sub.items():
        if not is_ir(k) or (domain is not None and V.domain_of(k) != domain):
            continue
        n += sum(o.get("label") == "hotspot" for o in objs)
    return n


def finite(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and math.isfinite(x)


def write_text_atomic(path, text: str) -> None:
    """guard_write + temp file + os.replace: a killed step never leaves a truncated text artefact behind."""
    import os
    path = V.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
