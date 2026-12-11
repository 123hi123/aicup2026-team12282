# -*- coding: utf-8 -*-
"""Stage 5 submissions (SCHEMAS_V2.md section 9.7, WP-H): plan -> (S5_fill) -> write.

    python src/s5v2_submit.py --steps plan  [--variants primary,high_prec,cliff_safe] [--no-ladder] [--workers N]
    python src/s5v2_submit.py --steps write [--variants ...] [--no-ladder]

plan  (step S5_plan, CPU) per variant: test predict with the variant's params -> verbatim guard (probeC_gray) ->
      relabel guard (the variant's other sets) -> count guard on the IR_pseudo hotspot count (gate tightened before
      t_anom) -> SCRATCH/stage5/submit_plan/{name}.json + {name}_meta.parquet + {name}_info.json. Then the ladder
      files L1_pseudo_only / L2 / L3 are planned from the primary plan and inherited/v1_subs/probeC.json, and
      SCRATCH/stage5/fill_request.parquet lists every non-verbatim IR hotspot that still needs a v2 reason row.
write (step S5_submit, CPU) per planned file: reasons from test_preds/reason_mbr.parquet -> cross-modal sentence
      constraint (contradictions = 0 by construction) -> cause coverage (cliff_safe) -> v1 validate +
      write_submission + official make_submission.py --check -> submissions/sub_v2_{name}.json, SHA256SUMS.txt,
      test_preds/stage5_pred_meta_{name}.parquet, diagnostics/stage5_v2_submit_stats.json.
Nothing is ever uploaded.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import copy
import json
import sys
import time
from functools import lru_cache

import numpy as np

import s5v2_guard as G

C = V.C

VARIANTS = ("primary", "high_prec", "cliff_safe")
LADDER = ("L1_pseudo_only", "L2", "L3")
PARAM_FILES = {"primary": V.CONFIGS / "stage5_v2_params.json",
               "high_prec": V.CONFIGS / "stage5_v2_high_prec_params.json",
               "cliff_safe": V.CONFIGS / "stage5_v2_cliff_safe_params.json"}
PLAN_DIR = V.SCRATCH / "stage5" / "submit_plan"
FILL_REQUEST = V.SCRATCH / "stage5" / "fill_request.parquet"
STATS_JSON = V.DIAG / "stage5_v2_submit_stats.json"
UPLOAD_ORDER = ("L1_pseudo_only", "L2", "L3", "primary")
HEDGE_SRC = ("stage3_mbr", "prior", G.SRC_GUARD_HEDGE)
VLM_OK = ("v2_infer", "v1_cache")
XMC = "+xmc"
BANNED_XM = "hotspot_1"
FILL_RESULT = V.SCRATCH / "stage5" / "fill_result.parquet"          # written by S5_fill (WP-F)
FILL_COLS = ["key", "view", "cand_id", "poly", "origin", "variants", "n_variants"]
# contract defaults of the count-guard knobs (section 9.2), used only by the unit tests' stand-in resolver
GATE_DEFAULTS = {"g_u": 0.95, "g_t_det": 0.25, "g_k": 2, "gate": True, "rescue": False, "t_anom": 0.5}


def sub_path(name: str):
    return V.SUBS / f"sub_v2_{name}.json"


def log(msg: str) -> None:
    print(f"[s5v2_submit] {msg}", flush=True)


def s5cfg() -> dict:
    return V.cfg()["stage5"]


def run_keys() -> tuple:
    """(keys_all, keys of the run): the official key list and its subset on the run's test stems (smoke)."""
    keys_all = C.test_keys()
    use = set(V.test_stems())
    return keys_all, [k for k in keys_all if C.parse_key(k)[2] in use]


# ----------------------------------------------------------------------------- decision engine adapter (WP-G)
def _plain_key(k) -> tuple:
    """Engine prediction key -> (key, view). Accepts (key, view), 'key#agc' and 'key'."""
    if isinstance(k, tuple):
        return str(k[0]), str(k[1])
    if isinstance(k, str) and k.endswith("#agc"):
        return k[:-4], "agc"
    return str(k), "orig"


class EnginePredictor:
    """Thin adapter over WP-G's s5v2_engine: `test_evaluator(workers, df)` (the Evaluator over every test image of
    the run) + `Evaluator.predict(params, domains)` -> {(key, view): (objs, metas)}."""

    def __init__(self, keys: list, workers: int):
        import s5v2_engine as E2
        self.keys = list(keys)
        self.ev = E2.test_evaluator(workers=workers)
        have = {_plain_key(u)[0] for u in self.ev.uids}
        miss = [k for k in self.keys if k not in have]
        if miss:
            raise RuntimeError(f"s5v2_engine.test_evaluator covers {len(have)} test images but {len(miss)} keys of "
                               f"the run are missing, e.g. {miss[0]}")

    def predict(self, params: dict, domains=V.DOMAINS) -> dict:
        """{key: (objs, metas)} of the test images of `domains` (test rows are always view orig)."""
        pm = self.ev.predict(params, domains=tuple(domains))
        out = {}
        for k, v in pm.items():
            key, view = _plain_key(k)
            if view != "orig":
                raise RuntimeError(f"engine returned a test prediction for view {view!r} ({key})")
            out[key] = v
        return out

    def close(self) -> None:
        self.ev.close()


def default_resolve(params: dict, domain: str) -> dict:
    import s5v2_decide as D2
    return D2.resolve_params(params, domain)


# ----------------------------------------------------------------------------- reasons table (WP-F output)
def _pdict(v) -> dict | None:
    if isinstance(v, dict):
        return v
    if isinstance(v, str) and v.strip():
        d = json.loads(v)
        return d if isinstance(d, dict) else None
    return None


class ReasonTable:
    """Lookup over test_preds/reason_mbr.parquet (schema: section 8.4), IR candidate rows of view orig:
    (key, cand_id) for candidate rows, (key, fill_id) for polygons filled without a candidate (the fill_id is
    assigned by S5_fill; the polygon of a filled row comes from `polys`: rows `key, fill_id, poly` of
    stage4_features.parquet / fill_result.parquet). Same mapping as WP-F's s4v2_mbr.ReasonLookup, read straight from
    the tables. Row -> {reason, reason_src, vlm_src, cause_probs (dict), xm_e (bool), filled}."""

    def __init__(self, df=None, polys=None):
        self.by_cand: dict = {}
        self.by_fill: dict = {}
        self.fill_poly: dict = {}                          # key -> [(fill_id, poly json, geometry)]
        self.xm_key: dict = {}
        self.n_rows = 0
        if df is not None and len(df):
            self._ingest(df)
        if polys is not None and len(polys):
            seen = set()
            fid_col = polys["fill_id"].fillna(-1).astype("int64").tolist()
            for key, fid, poly in zip(polys["key"].tolist(), fid_col, polys["poly"].tolist()):
                if fid >= 0 and isinstance(poly, str) and (key, fid) not in seen:
                    seen.add((key, fid))
                    self.fill_poly.setdefault(key, []).append((fid, poly, G.geom(json.loads(poly))))

    def _ingest(self, df) -> None:
        d = df
        if "mod" in d.columns:
            d = d[d["mod"] == "IR"]
        if "source" in d.columns:
            d = d[d["source"] == "cand"]
        if "view" in d.columns:
            d = d[d["view"] == "orig"]
        if "label" in d.columns:
            d = d[d["label"] == "hotspot"]
        cols = set(d.columns)
        n = len(d)
        get = lambda c, default: d[c].tolist() if c in cols else [default] * n  # noqa: E731
        rows = zip(d["key"].tolist(), d["cand_id"].tolist(), d["reason"].tolist(), get("reason_src", None),
                   get("vlm_src", None), get("cause_probs", None), get("xm_e", False), get("filled", False),
                   get("fill_id", -1))
        for key, cid, reason, rsrc, vsrc, cp, xm, fl, fid in rows:
            fid = -1 if G._none(fid) is None else int(fid)
            row = {"reason": G._none(reason) or "", "reason_src": G._none(rsrc), "vlm_src": G._none(vsrc) or "none",
                   "cause_probs": _pdict(G._none(cp)), "xm_e": bool(G._none(xm) or False),
                   "filled": bool(G._none(fl) or False)}
            self.n_rows += 1
            self.xm_key[key] = self.xm_key.get(key, False) or row["xm_e"]
            if fid >= 0:
                self.by_fill[(key, fid)] = row
                continue
            k = (key, int(cid))
            old = self.by_cand.get(k)
            if old is None or row["filled"] or not old["filled"]:      # a filled row replaces the Stage-4 row
                self.by_cand[k] = row

    @classmethod
    def load(cls, required: bool = True):
        import pandas as pd
        import pyarrow.parquet as pq
        p = V.tbl("test", "reason_mbr")
        if not p.exists():
            if required:
                V.load_df(p)                               # raises FileNotFoundError naming the producing step
            return cls()
        parts = []
        for fp in (V.tbl("test", "stage4_features"), FILL_RESULT):
            if fp.exists() and {"key", "fill_id", "poly"} <= set(pq.ParquetFile(fp).schema.names):
                parts.append(pd.read_parquet(fp, columns=["key", "fill_id", "poly"]))
        return cls(V.load_df(p), pd.concat(parts, ignore_index=True) if parts else None)

    def get(self, key: str, cand_id: int):
        return self.by_cand.get((key, int(cand_id)))

    def has_vlm(self, key: str, cand_id: int) -> bool:
        r = self.get(key, cand_id)
        return bool(r) and bool(r["reason"].strip()) and r["vlm_src"] in VLM_OK

    def get_fill(self, key: str, poly_json: str | None, min_iou: float = 0.98) -> tuple:
        """(fill_id, row) of the filled polygon of `key` matching `poly_json` (identical JSON, else best IoU >=
        min_iou), or (-1, None)."""
        if not poly_json:
            return -1, None
        want = None
        best, bid = 0.0, -1
        for fid, pj, g in self.fill_poly.get(key, ()):
            if (key, fid) not in self.by_fill:
                continue
            if pj == poly_json:
                return fid, self.by_fill[(key, fid)]
            want = G.geom(json.loads(poly_json)) if want is None else want
            iou = G.iou_cover(want, g)[0]
            if iou > best:
                best, bid = iou, fid
        if bid >= 0 and best >= min_iou:
            return bid, self.by_fill[(key, bid)]
        return -1, None


@lru_cache(maxsize=1)
def eo_xm_image() -> dict:
    """IR key -> xm_e computed from the paired EO image (max EO candidate p_anom >= stage4.xmodal.t_e, section 8.2);
    the fallback for IR images that have no reason_mbr row yet."""
    p = V.tbl("test", "crop_cls_probs")
    if not p.exists():
        return {}
    import pandas as pd
    d = pd.read_parquet(p, columns=["key", "mod", "source", "p_anom"])
    d = d[(d["mod"] == "EO") & (d["source"] == "cand")]
    t_e = float(V.cfg()["stage4"]["xmodal"]["t_e"])
    mx = d.groupby("key")["p_anom"].max()
    return {k.replace("/EO/", "/IR/"): bool(v >= t_e) for k, v in mx.items()}


def xm_image_map(rt: ReasonTable) -> dict:
    out = dict(eo_xm_image())
    out.update(rt.xm_key)                                  # the Stage-4 rows are authoritative where they exist
    return out


# ----------------------------------------------------------------------------- engine output -> (sub, records)
def engine_to_records(pm: dict, keys: list, xm_img: dict) -> tuple:
    sub, recs = {}, {}
    for k in keys:
        objs, metas = pm.get(k, ([], []))
        if len(objs) != len(metas):
            raise RuntimeError(f"engine: {k}: {len(objs)} objects vs {len(metas)} meta entries")
        dom = V.domain_of(k)
        o2, m2 = [], []
        for o, m in zip(objs, metas):
            o = dict(o)
            r = dict(m)
            r["cand_id"] = -1 if G._none(r.get("cand_id")) is None else int(r["cand_id"])
            r.setdefault("view", "orig")
            r["domain"] = dom
            r.update(guard="", reason_pending=False, guard_reason=None, fill_ref=None, fill_id=-1, base_src="v2")
            if "xm_e" not in r or G._none(r.get("xm_e")) is None:
                r["xm_e"] = bool(xm_img.get(k, False)) if dom != "EO" else False
            if o["label"] != "solar_panel":
                r["engine_reason"] = o.get("reason") or ""
                r["engine_reason_src"] = r.get("reason_src")
                if o["label"] == "hotspot" and int(r["cand_id"]) < 0:
                    r["fill_ref"] = G.pts_json(o["points"])
            o2.append(o)
            m2.append(r)
        sub[k], recs[k] = o2, m2
    return sub, recs


def apply_sets(sub: dict, recs: dict, sets: list, gp: dict) -> dict:
    """Verbatim guard first, then the relabel guard of the other sets, in config order. In place."""
    if G.VERBATIM_SET not in sets:
        raise ValueError(f"stage5.guard sets {sets}: {G.VERBATIM_SET} must be in every variant (section 9.6)")
    info = {G.VERBATIM_SET: G.verbatim_records(sub, recs, G.protected_set(G.VERBATIM_SET), G.VERBATIM_SET, gp)}
    for s in sets:
        if s != G.VERBATIM_SET:
            info[s] = G.guard_records(sub, recs, G.protected_set(s), s, gp)
    return info


# ----------------------------------------------------------------------------- count guard (section 9.7 step 3)
def next_tighten(r: dict, gate_grid: dict):
    """One notch tighter for a resolved IR_pseudo parameter dict -> (param, value) or None when exhausted.
    Order: g_u along stage5.gate.u_min, g_t_det along t_det, g_k along k, gate off, rescue off, t_anom += 0.01."""
    if r.get("gate", False):
        for key, grid in (("g_u", gate_grid["u_min"]), ("g_t_det", gate_grid["t_det"]), ("g_k", gate_grid["k"])):
            nxt = [v for v in sorted(grid) if v > float(r[key]) + 1e-12]
            if nxt:
                return key, nxt[0]
        return "gate", False
    if r.get("rescue", False):
        return "rescue", False
    t = round(float(r["t_anom"]) + 0.01, 4)
    return ("t_anom", t) if t <= 0.95 + 1e-9 else None


def _violation(n: int, lo: int, hi: int) -> float:
    if n > hi:
        return n / max(hi, 1) - 1.0
    if n < lo:
        return 1.0 - n / max(lo, 1)
    return 0.0


def count_guard(params: dict, count_fn, rng, gate_grid: dict, resolve=None, enable: bool = True,
                floor_fn=None) -> tuple:
    """Test-count prior on the IR_pseudo hotspots (D4; counts only, no labels).

    count_fn(params) -> number of IR_pseudo hotspots after predict + guards. While n > range[1] one notch is
    tightened at a time (next_tighten); while n < range[0] t_anom is lowered by 0.01 (down to 0.05). Stops at the
    first n inside the range; if the range cannot be reached (knobs exhausted, a single notch jumps over the
    range, or floor_fn(params) - the hotspots the guard sets add regardless of any threshold - already exceeds
    range[1]) `count_guard_unreachable` is set and, among the visited states, the one closest to the range is kept
    (ties: the least modified, so notches that changed nothing are undone). The floor test stops the loop BEFORE a
    notch is spent on a count no knob can lower.
    -> (params_after, record {enabled, range, before, after, steps, params_after, count_guard_unreachable})."""
    resolve = resolve or default_resolve
    lo, hi = int(rng[0]), int(rng[1])
    cur = copy.deepcopy(params)
    n = int(count_fn(cur))
    rec = {"enabled": bool(enable), "range": [lo, hi], "before": n, "after": n, "steps": [],
           "count_guard_unreachable": False}
    keys = tuple(GATE_DEFAULTS)

    def snapshot(pp):
        r = resolve(pp, "IR_pseudo")
        return {k: r.get(k) for k in keys}

    def with_(pp, key, value):
        q = copy.deepcopy(pp)
        q.setdefault("IR_pseudo", {})[key] = value
        return q

    if enable and not lo <= n <= hi:
        up = n > hi
        trail = [(cur, n)]                                 # every visited state, to fall back on when unreachable
        while not lo <= n <= hi:
            r = resolve(cur, "IR_pseudo")
            if up and floor_fn is not None:
                floor = int(floor_fn(cur))
                if floor > hi:
                    rec["count_guard_unreachable"] = True
                    rec["reason"] = f"the guard sets alone give {floor} IR_pseudo hotspots (> {hi})"
                    rec["guard_floor"] = floor
                    break
            if up:
                step = next_tighten(r, gate_grid)
            else:
                t = round(float(r["t_anom"]) - 0.01, 4)
                step = ("t_anom", t) if t >= 0.05 - 1e-9 else None
            if step is None:
                rec["count_guard_unreachable"] = True
                rec["reason"] = "knobs exhausted"
                break
            nxt = with_(cur, *step)
            n2 = int(count_fn(nxt))
            rec["steps"].append({"param": step[0], "value": step[1], "n": n2})
            trail.append((nxt, n2))
            if (n2 < lo) if up else (n2 > hi):
                rec["count_guard_unreachable"] = True
                rec["reason"] = f"one notch moves the count from {n} to {n2}, across [{lo}, {hi}]"
                break
            cur, n = nxt, n2
        if rec["count_guard_unreachable"]:                 # closest state to the range; ties: the least modified
            best = min(range(len(trail)), key=lambda i: (_violation(trail[i][1], lo, hi), i))
            cur, n = trail[best]
            rec["kept_step"] = best                        # 0 = the variant's own params, k = after the k-th notch
    rec["after"] = n
    rec["params_after"] = snapshot(cur)
    return cur, rec


# ----------------------------------------------------------------------------- plan: variants
def plan_variant(name: str, params: dict, predict, keys: list, xm_img: dict, cfg5: dict, resolve=None) -> tuple:
    """Steps 1-3 of section 9.7 for one variant. predict(params, domains) -> {key: (objs, metas)}.
    -> (sub, recs, info)."""
    gp = cfg5["guard"]
    sets = list(gp[name])
    cg = cfg5.get("count_guard", {})

    def build(pp, domains):
        ks = [k for k in keys if V.domain_of(k) in domains]
        sub, recs = engine_to_records(predict(pp, domains), ks, xm_img)
        return sub, recs, apply_sets(sub, recs, sets, gp)

    sub, recs, ginfo = build(params, V.DOMAINS)
    cache = collections.OrderedDict()
    cache[json.dumps(params.get("IR_pseudo", {}), sort_keys=True, default=str)] = (
        {k: v for k, v in sub.items() if V.domain_of(k) == "IR_pseudo"},
        {k: v for k, v in recs.items() if V.domain_of(k) == "IR_pseudo"}, ginfo)

    def built(pp) -> tuple:
        sig = json.dumps(pp.get("IR_pseudo", {}), sort_keys=True, default=str)
        if sig not in cache:
            cache[sig] = build(pp, ("IR_pseudo",))
            while len(cache) > 3:
                cache.popitem(last=False)
        cache.move_to_end(sig)
        return cache[sig]

    def count_fn(pp) -> int:
        return G.count_hotspots(built(pp)[0], "IR_pseudo")

    def floor_fn(pp) -> int:                               # hotspots owed to a guard set: no knob removes them
        s_, r_, _ = built(pp)
        return sum(o["label"] == "hotspot" and bool(m.get("guard")) for k in s_ for o, m in zip(s_[k], r_[k]))

    rng = (cg.get("range") or {}).get(name)
    enable = bool(cg.get("enable", True)) and rng is not None
    params_after, rec = count_guard(params, count_fn, rng or (0, 10 ** 9), cfg5["gate"], resolve=resolve,
                                    enable=enable, floor_fn=floor_fn)
    if not enable:
        rec["range"] = list(rng) if rng is not None else None
    psub, precs, pinfo = built(params_after)               # rebuilt when evicted (the last three builds are kept)
    sub.update(psub)
    recs.update(precs)
    if rec["count_guard_unreachable"]:
        log(f"WARN {name}: count_guard_unreachable ({rec.get('reason')}): IR_pseudo hotspots {rec['before']} -> "
            f"{rec['after']}, range {rec['range']}")
    info = {"name": name, "kind": "variant", "sets": sets, "guard": ginfo, "count_guard": rec,
            "guard_ir_pseudo_after_count_guard": pinfo if rec["steps"] else None, "params_meta": params.get("meta")}
    return sub, recs, info


# ----------------------------------------------------------------------------- plan: ladder
def base_records(keys: list) -> tuple:
    """inherited/v1_subs/probeC.json on the run's keys as (sub, recs): the LB-verified base of the ladder."""
    src = G.v1_sub("probeC")
    sub, recs = {}, {}
    for k in keys:
        objs = [dict(o) for o in src.get(k, [])]
        dom = V.domain_of(k)
        ms = []
        for o in objs:
            if o["label"] == "crack":
                m = G.new_record(k, kind="base", reason_src="v1", base_src="v1_base")
            elif o["label"] == "hotspot" and dom == "IR_gray":
                m = G.new_record(k, kind="base", reason_src=G.SRC_VERBATIM, guard=G.VERBATIM_SET,
                                 guard_reason=o.get("reason") or "", base_src="v1_base")
            else:
                m = G.new_record(k, kind="base", reason_src="v1_base" if o["label"] == "hotspot" else None,
                                 base_src="v1_base")
            ms.append(m)
        sub[k], recs[k] = objs, ms
    return sub, recs


def _relabel_from(base_objs: list, base_ms: list, hot: list, t_iou: float, allow_hot_base: bool) -> dict:
    """Each v2 hotspot (object, record) of `hot` relabels ONE base object (best IoU >= t_iou, one-to-one, largest
    IoU first; base hotspots are eligible only with allow_hot_base). The base geometry is kept; the sentence is the
    v2 one (pending). In place on the base lists. -> {relabel, dropped}."""
    B = [G.geom(o["points"]) for o in base_objs]
    pairs = []
    for i, (o, _) in enumerate(hot):
        P = G.geom(o["points"])
        for j, bo in enumerate(base_objs):
            if bo["label"] == "hotspot" and not allow_hot_base:
                continue
            if base_ms[j].get("reason_src") == G.SRC_VERBATIM:
                continue
            iou = G.iou_cover(B[j], P)[0]
            if iou >= t_iou:
                pairs.append((-iou, i, j))
    used_i, used_j = set(), set()
    for _, i, j in sorted(pairs):
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        o, m = hot[i]
        cid = -1 if m.get("cand_id") is None else int(m["cand_id"])
        r = dict(m)
        r.update(kind="ladder", reason_pending=True, base_src="v2_relabel", cand_id=cid,
                 fill_ref=None if cid >= 0 else (m.get("fill_ref") or G.pts_json(o["points"])))
        base_objs[j] = {"label": "hotspot", "points": base_objs[j]["points"], "reason": ""}
        base_ms[j] = r
    return {"relabel": len(used_i), "dropped": len(hot) - len(used_i), "matched_base": used_j}


def plan_ladder(prim_sub: dict, prim_recs: dict, keys: list, gp: dict) -> dict:
    """{name: (sub, recs, info)} of L1_pseudo_only, L2, L3 (section 9.7; each rung changes one thing). `gp` =
    stage5.guard (iou / cover and the primary variant's set list, re-applied to the pseudo-colour images of L1)."""
    t_iou = float(gp["iou"])
    out = {}
    # ---- L1: probeC verbatim; pseudo-colour labels re-decided by v2 (v1 geometry)
    sub, recs = base_records(keys)
    st = {"pseudo_relabel": 0, "pseudo_v2_dropped": 0, "pseudo_base_reverted": 0}
    for k in keys:
        if V.domain_of(k) != "IR_pseudo":
            continue
        hot = [(o, m) for o, m in zip(prim_sub.get(k, []), prim_recs.get(k, [])) if o["label"] == "hotspot"]
        r = _relabel_from(sub[k], recs[k], hot, t_iou, allow_hot_base=True)
        st["pseudo_relabel"] += r["relabel"]
        st["pseudo_v2_dropped"] += r["dropped"]
        for j, o in enumerate(sub[k]):
            if o["label"] == "hotspot" and j not in r["matched_base"]:
                sub[k][j] = {"label": "solar_panel", "points": o["points"]}
                recs[k][j] = G.new_record(k, kind="base", base_src="v1_base_reverted")
                st["pseudo_base_reverted"] += 1
    # the primary variant's relabel guard sets hold on the ladder too: a protected pseudo hotspot that the primary
    # plan only COVERS (cover > guard.cover with IoU < guard.iou: its v2 hotspot matches no base object above) would
    # otherwise be reverted to a panel here although every other file keeps it
    pseudo = {k: sub[k] for k in keys if V.domain_of(k) == "IR_pseudo"}
    st["pseudo_guard"] = {}
    for s_ in gp.get("primary", []):
        if s_ != G.VERBATIM_SET:
            prot = G.protected_set(s_)
            prot = prot[prot["key"].isin(list(pseudo))]
            gi = G.guard_records(pseudo, recs, prot, s_, gp)
            st["pseudo_guard"][s_] = {k: gi[k] for k in ("n", "covered", "relabel", "append")}
    out["L1_pseudo_only"] = (sub, recs, {"name": "L1_pseudo_only", "kind": "ladder", **st,
                                         "change": "pseudo-colour hotspot labels re-decided by v2 (v1 geometry)"})
    # ---- L2: L1 + gray non-verbatim v2 hotspots relabel the best-IoU v1 panel
    sub2, recs2 = G.copy_sub(sub), G.copy_recs(recs)
    st2 = {"gray_relabel": 0, "gray_v2_dropped": 0}
    for k in keys:
        if V.domain_of(k) != "IR_gray":
            continue
        hot = [(o, m) for o, m in zip(prim_sub.get(k, []), prim_recs.get(k, []))
               if o["label"] == "hotspot" and m.get("reason_src") != G.SRC_VERBATIM]
        r = _relabel_from(sub2[k], recs2[k], hot, t_iou, allow_hot_base=False)
        st2["gray_relabel"] += r["relabel"]
        st2["gray_v2_dropped"] += r["dropped"]
    out["L2"] = (sub2, recs2, {"name": "L2", "kind": "ladder", **st2,
                               "change": "L1 + gray v2 hotspots on v1 geometry (179 verbatim kept)"})
    # ---- L3: all IR objects from the primary plan; EO verbatim from probeC
    base_sub, base_recs = base_records(keys)
    sub3, recs3 = {}, {}
    for k in keys:
        if G.is_ir(k):
            sub3[k] = [dict(o) for o in prim_sub.get(k, [])]
            recs3[k] = [dict(m) for m in prim_recs.get(k, [])]
        else:
            sub3[k], recs3[k] = base_sub[k], base_recs[k]
    out["L3"] = (sub3, recs3, {"name": "L3", "kind": "ladder", "change": "v2 IR geometry; EO verbatim from probeC"})
    return out


# ----------------------------------------------------------------------------- plan: fill request
def nonverbatim_hotspots(sub: dict, recs: dict):
    """(key, index, object, record) of every IR hotspot that is not a verbatim guard object."""
    for k, objs in sub.items():
        if not G.is_ir(k):
            continue
        for j, (o, m) in enumerate(zip(objs, recs[k])):
            if o["label"] == "hotspot" and m.get("reason_src") != G.SRC_VERBATIM:
                yield k, j, o, m


def fill_ident(key: str, o: dict, m: dict) -> tuple:
    """(cand_id, fill_ref) identifying the reason row of a hotspot: the candidate, or the polygon when there is
    none (guard-appended polygons, recovered quads)."""
    cid = -1 if m.get("cand_id") is None else int(m["cand_id"])
    if cid >= 0:
        return cid, None
    return -1, m.get("fill_ref") or G.pts_json(o["points"])


def build_fill_request(plans: dict, rt: ReasonTable):
    """fill_request.parquet (schema: section 8.3): the union over all planned files of the non-verbatim IR hotspots
    that are reason_pending or have no reason_mbr row with vlm_src in {v2_infer, v1_cache}. One row per (key,
    cand_id) or, without a candidate (cand_id = -1), per (key, polygon). S5_fill assigns the fill_id."""
    import pandas as pd
    req: dict = collections.OrderedDict()
    for name, (sub, recs) in plans.items():
        for k, _, o, m in nonverbatim_hotspots(sub, recs):
            cid, ref = fill_ident(k, o, m)
            if cid >= 0:
                if not m.get("reason_pending") and rt.has_vlm(k, cid):
                    continue
            else:
                row = rt.get_fill(k, ref)[1]
                if row is not None and row["reason"].strip() and row["vlm_src"] in VLM_OK:
                    continue
            ident = (k, cid, ref)
            e = req.get(ident)
            if e is None:
                e = req[ident] = {"key": k, "view": "orig", "cand_id": cid,
                                  "poly": ref if ref is not None else G.pts_json(o["points"]),
                                  "origin": f"guard:{m['guard']}" if m.get("guard") else "v2", "variants": []}
            if name not in e["variants"]:
                e["variants"].append(name)
    rows = [{**e, "variants": ",".join(e["variants"]), "n_variants": len(e["variants"])} for e in req.values()]
    df = pd.DataFrame(rows, columns=FILL_COLS)
    for c in ("cand_id", "n_variants"):
        df[c] = df[c].astype("int64")
    for c in ("key", "view", "poly", "origin", "variants"):
        df[c] = df[c].astype(object)
    return df


# ----------------------------------------------------------------------------- plan I/O
def save_plan(name: str, sub: dict, recs: dict, info: dict) -> None:
    V.write_json(PLAN_DIR / f"{name}.json", sub)
    V.save_df(G.records_frame(sub, recs), PLAN_DIR / f"{name}_meta.parquet")
    V.write_json(PLAN_DIR / f"{name}_info.json", info)


def load_plan(name: str) -> tuple:
    pj, pm, pi = PLAN_DIR / f"{name}.json", PLAN_DIR / f"{name}_meta.parquet", PLAN_DIR / f"{name}_info.json"
    missing = [str(p) for p in (pj, pm, pi) if not p.exists()]
    if missing:
        raise SystemExit(f"[s5v2_submit] plan of {name!r} missing ({missing}) - run "
                         f"`python src/s5v2_submit.py --steps plan` (step S5_plan) first")
    sub = V.read_json(pj)
    return sub, G.meta_records(V.load_df(pm), sub), V.read_json(pi)


def step_plan(variants: list, ladder: bool, workers: int) -> None:
    t0 = time.time()
    cfg5 = s5cfg()
    missing = [str(PARAM_FILES[v]) for v in variants if not PARAM_FILES[v].exists()]
    if missing:
        raise SystemExit(f"[s5v2_submit] parameter files missing (run s5v2_search.py, step S5_search): {missing}")
    keys_all, keys = run_keys()
    rt = ReasonTable.load(required=True)
    xm_img = xm_image_map(rt)
    log(f"plan: {len(keys)}/{len(keys_all)} test images, {rt.n_rows} IR reason rows, variants {variants}, "
        f"ladder {ladder}")
    for s in G.SETS:
        if any(s in cfg5["guard"][v] for v in variants):
            log(f"protected set {s}: {len(G.protected_set(s))} objects")
    plans: dict = collections.OrderedDict()
    pred = EnginePredictor(keys, workers)
    try:
        for name in variants:
            with V.timed(f"s5v2_submit/plan/{name}"):
                params = V.read_json(PARAM_FILES[name])
                sub, recs, info = plan_variant(name, params, pred.predict, keys, xm_img, cfg5)
            save_plan(name, sub, recs, info)
            plans[name] = (sub, recs)
            cgr = info["count_guard"]
            log(f"  {name:<11} IR_gray hotspots {G.count_hotspots(sub, 'IR_gray')}  IR_pseudo "
                f"{cgr['before']} -> {cgr['after']} (range {cgr['range']}, {len(cgr['steps'])} notches)")
    finally:
        pred.close()
    for name in VARIANTS:                                  # variants planned by an earlier call stay requested
        if name not in plans and (PLAN_DIR / f"{name}.json").exists():
            s, r, _ = load_plan(name)
            plans[name] = (s, r)
    if ladder:
        if "primary" not in plans:
            raise SystemExit("[s5v2_submit] the ladder needs the primary plan: include `primary` in --variants or "
                             "pass --no-ladder")
        for name, (sub, recs, info) in plan_ladder(*plans["primary"], keys, cfg5["guard"]).items():
            save_plan(name, sub, recs, info)
            plans[name] = (sub, recs)
            log(f"  {name:<14} {json.dumps({k: v for k, v in info.items() if isinstance(v, int)})}")
    req = build_fill_request(plans, rt)
    V.save_df(req, FILL_REQUEST)
    log(f"fill request: {len(req)} rows ({int((req['cand_id'] < 0).sum())} polygons without candidate, "
        f"{int(req['origin'].astype(str).str.startswith('guard:').sum())} guard) -> {FILL_REQUEST}  "
        f"[{time.time() - t0:.1f}s]")


# ----------------------------------------------------------------------------- write: reasons
def cluster_of(reason: str) -> str | None:
    import stage5_decide as D
    return D.cluster_of_sentence(reason or "", "hotspot", allow_live=False)


def _hot_probs(cp) -> dict | None:
    import reasonbank as rb
    cp = _pdict(cp)
    if not cp:
        return None
    cids = set(rb.clusters_for("hotspot"))
    d = {k: float(v) for k, v in cp.items() if k in cids and G.finite(v)}
    return d or None


def fallback_reason(m: dict) -> tuple:
    """Sentence of a hotspot without a reason_mbr row (fill failure). Guard objects take the protected object's v1
    sentence (H0 when it has none); engine objects take the v1 choose_reason fallback. -> (reason, reason_src)."""
    import stage5_decide as D
    h0 = G.uniform_hedge()
    if m.get("guard"):
        s = (m.get("guard_reason") or "").strip() or h0
        return s, (G.SRC_GUARD_HEDGE if s == h0 else G.SRC_GUARD)
    cp = _hot_probs(m.get("cause_probs"))
    if cp:
        return D._mbr(D._probs_key(cp), "hotspot", "all", None, None), "stage3_mbr"
    return D.const_reason("hotspot", "prior", "all", None, None), "prior"


def assign_reasons(sub: dict, recs: dict, rt: ReasonTable, xm_img: dict) -> dict:
    """Step 1 of `write`. In place. -> {n, from_row, fallback, by_src}."""
    st = {"n": 0, "from_row": 0, "fallback": 0, "by_src": collections.Counter()}
    for k, j, o, m in nonverbatim_hotspots(sub, recs):
        st["n"] += 1
        cid, ref = fill_ident(k, o, m)
        if cid >= 0:
            row = rt.get(k, cid)
        else:
            m["fill_id"], row = rt.get_fill(k, ref)
        if row is not None and row["reason"].strip():
            o["reason"] = row["reason"]
            m.update(reason_src=row["reason_src"] or ("vlm+clf+xm" if row["vlm_src"] in VLM_OK else "clf+xm"),
                     vlm_src=row["vlm_src"], cause_probs=row["cause_probs"], xm_e=bool(row["xm_e"]))
            st["from_row"] += 1
        else:
            o["reason"], src = fallback_reason(m)
            m.update(reason_src=src, vlm_src="none", xm_e=bool(m.get("xm_e") or xm_img.get(k, False)))
            st["fallback"] += 1
        m["reason_pending"] = False
        st["by_src"][m["reason_src"]] += 1
    st["by_src"] = dict(st["by_src"])
    return st


@lru_cache(maxsize=1)
def _xmc_table() -> tuple:
    """(sentences, cluster ids, M) of the hotspot MBR table restricted to sentences whose cluster is not hotspot_1."""
    import reasonbank as rb
    cands, cids, M = rb.mbr_table("hotspot", "all")
    keep = [i for i, s in enumerate(cands) if cluster_of(s) != BANNED_XM]
    if not keep:
        raise RuntimeError("sentence bank: every hotspot candidate sentence belongs to hotspot_1")
    return [cands[i] for i in keep], list(cids), np.asarray(M)[keep]


def reselect_without_banned(cause_probs) -> str:
    """MBR sentence (v1 mbr_select scoring) under the row's cause probabilities with hotspot_1 set to 0 and
    renormalised (uniform over the other clusters when nothing is left), over the non-hotspot_1 sentences."""
    cands, cids, M = _xmc_table()
    cp = _hot_probs(cause_probs) or {}
    p = np.array([0.0 if c == BANNED_XM else max(0.0, float(cp.get(c, 0.0))) for c in cids])
    if p.sum() <= 0:
        p = np.array([0.0 if c == BANNED_XM else 1.0 for c in cids])
    p = p / p.sum()
    return cands[int(np.argmax(M @ p))]


def sentence_constraint(sub: dict, recs: dict) -> int:
    """Step 2 of `write`: no non-verbatim IR hotspot with xm_e keeps a hotspot_1 sentence. In place. -> rewrites."""
    n = 0
    for k, j, o, m in nonverbatim_hotspots(sub, recs):
        if m.get("xm_e") and cluster_of(o.get("reason")) == BANNED_XM:
            o["reason"] = reselect_without_banned(m.get("cause_probs"))
            m["reason_src"] = (m.get("reason_src") or "") + XMC
            n += 1
    return n


def cause_coverage(sub: dict, recs: dict, min_per_cause: int, min_p: float) -> dict:
    """Step 3 of `write`: v1 enforce_cause_coverage on a view holding ONLY the non-verbatim IR hotspots (EO cracks
    and verbatim objects cannot be rewritten); xm_e objects cannot become hotspot_1 (their p(hotspot_1) is passed
    as -1, below any min_p). In place. -> {n_changes, counts_before, counts_after, changes[:50]}."""
    import reasonbank as rb
    import stage5_decide as D
    prior = rb.prior("hotspot")
    vp, vm, idx = {}, {}, {}
    for k, j, o, m in nonverbatim_hotspots(sub, recs):
        cp = dict(_hot_probs(m.get("cause_probs")) or prior)
        if m.get("xm_e"):
            cp[BANNED_XM] = -1.0
        vp.setdefault(k, []).append({"label": "hotspot", "points": o["points"], "reason": o.get("reason", "")})
        vm.setdefault(k, []).append({"cause_probs": cp})
        idx.setdefault(k, []).append(j)
    out = D.enforce_cause_coverage(vp, vm, int(min_per_cause), float(min_p))
    for ch in out["changes"]:
        k, i = ch["key"], ch["obj"]
        j = idx[k][i]
        sub[k][j]["reason"] = out["preds"][k][i]["reason"]
        recs[k][j]["reason_src"] = "coverage"
    hot = set(rb.clusters_for("hotspot"))
    return {"n_changes": len(out["changes"]),
            "counts_before": {c: n for c, n in out["counts_before"].items() if c in hot},
            "counts_after": {c: n for c, n in out["counts_after"].items() if c in hot},
            "changes": out["changes"][:50]}


# ----------------------------------------------------------------------------- write: statistics
def base_src(reason_src) -> str:
    s = reason_src or ""
    return s[:-len(XMC)] if s.endswith(XMC) else s


def contradictions(sub: dict, recs: dict) -> int:
    """Emitted non-verbatim IR hotspots with xm_e whose OUTPUT sentence is a hotspot_1 sentence (section 8.4)."""
    return sum(bool(m.get("xm_e")) and cluster_of(o.get("reason")) == BANNED_XM
               for _, _, o, m in nonverbatim_hotspots(sub, recs))


def file_stats(sub: dict, recs: dict) -> dict:
    """Per-file / per-domain accounting of section 9.7 (hedge, VLM cover, verbatim, guard, gate, rescue...)."""
    import reasonbank as rb
    h0 = G.uniform_hedge()
    dom = {d: collections.Counter() for d in V.DOMAINS}
    guard_n = {d: collections.Counter() for d in V.DOMAINS}
    src_hist = collections.Counter()
    clusters_all, clusters_nv = collections.Counter(), collections.Counter()
    verb_h0 = eo_hedge = xmc = cov = 0
    for k, objs in sub.items():
        d = V.domain_of(k)
        c = dom[d]
        c["images"] += 1
        c["objects"] += len(objs)
        has_hot = False
        for o, m in zip(objs, recs[k]):
            lab = o["label"]
            c[{"solar_panel": "panels", "hotspot": "hotspots", "crack": "cracks"}[lab]] += 1
            if lab == "crack":
                if base_src(m.get("reason_src")) in HEDGE_SRC:
                    eo_hedge += 1
                continue
            if lab != "hotspot":
                continue
            has_hot = True
            cl = cluster_of(o.get("reason")) or "non_bank"
            clusters_all[cl] += 1
            c["gate_n"] += bool(m.get("gate_fire"))
            c["rescue_n"] += bool(m.get("rescued"))
            if m.get("reason_src") == G.SRC_VERBATIM:
                c["verbatim_n"] += 1
                verb_h0 += (o.get("reason") or "") == h0
                continue
            src = m.get("reason_src") or ""
            src_hist[src] += 1
            clusters_nv[cl] += 1
            c["nonverbatim_n"] += 1
            c["hedge_n"] += base_src(src) in HEDGE_SRC
            c["vlm_n"] += m.get("vlm_src") in VLM_OK
            xmc += src.endswith(XMC)
            cov += src == "coverage"
            if m.get("guard"):
                guard_n[d][m["guard"]] += 1
        c["images_with_hotspot"] += has_hot
    out_dom = {}
    for d in V.DOMAINS:
        c = dom[d]
        e = {"images": c["images"], "objects": c["objects"], "panels": c["panels"]}
        if d == "EO":
            e.update(cracks=c["cracks"], eo_hedge_n=eo_hedge)
        else:
            nv = c["nonverbatim_n"]
            e.update(hotspots=c["hotspots"], images_with_hotspot=c["images_with_hotspot"], gate_n=c["gate_n"],
                     rescue_n=c["rescue_n"], guard_n=dict(guard_n[d]), verbatim_n=c["verbatim_n"],
                     nonverbatim_n=nv, hedge_n=c["hedge_n"], hedge_rate=(c["hedge_n"] / nv) if nv else 0.0,
                     vlm_cover=(c["vlm_n"] / nv) if nv else 1.0)
        out_dom[d] = e
    nv = sum(dom[d]["nonverbatim_n"] for d in ("IR_gray", "IR_pseudo"))
    hedge_n = sum(dom[d]["hedge_n"] for d in ("IR_gray", "IR_pseudo"))
    vlm_n = sum(dom[d]["vlm_n"] for d in ("IR_gray", "IR_pseudo"))
    cids = rb.clusters_for("hotspot")
    return {"domains": out_dom, "nonverbatim_hotspots": nv, "hedge_n": hedge_n,
            "hedge_rate": (hedge_n / nv) if nv else 0.0, "vlm_cover": (vlm_n / nv) if nv else 1.0,
            "verbatim_n": sum(dom[d]["verbatim_n"] for d in ("IR_gray", "IR_pseudo")), "verbatim_h0_n": verb_h0,
            "eo_hedge_n": eo_hedge, "contradictions": contradictions(sub, recs), "xmc_n": xmc, "coverage_n": cov,
            "reason_src_hist": dict(sorted(src_hist.items())),
            "sentences_per_cluster": {c: clusters_all.get(c, 0) for c in cids},
            "sentences_per_cluster_nonverbatim": {c: clusters_nv.get(c, 0) for c in cids},
            "non_bank_sentences": clusters_all.get("non_bank", 0),
            "clusters_missing": [c for c in cids if not clusters_all.get(c)]}


def clean_sub(sub: dict, keys_all: list) -> dict:
    """Final object dicts in official key order (floats; reason only on anomalies; [] for images outside the run).
    Point VALUES are never changed (verbatim objects stay identical)."""
    out = {}
    for k in keys_all:
        objs = []
        for o in sub.get(k, []):
            e = {"label": o["label"], "points": [[float(x), float(y)] for x, y in o["points"]]}
            if o["label"] != "solar_panel":
                e["reason"] = o.get("reason") or ""
            objs.append(e)
        out[k] = objs
    return out


def finalize_file(name: str, kind: str, sub: dict, recs: dict, rt: ReasonTable, xm_img: dict, cfg5: dict) -> dict:
    """Steps 1-3 of `write` for one planned file. In place. -> info for the stats node."""
    info = {"reasons": assign_reasons(sub, recs, rt, xm_img)}
    info["xmc_rewrites"] = sentence_constraint(sub, recs)
    cc = cfg5.get("cause_coverage", {})
    if kind == "variant" and name in (cc.get("variants") or []):
        info["cause_coverage"] = cause_coverage(sub, recs, int(cc.get("min_per_cause", 1)), float(cc.get("min_p", 0.0)))
    n_con = contradictions(sub, recs)
    if n_con:
        raise RuntimeError(f"{name}: {n_con} cross-modal contradictions after the sentence constraint (bug: the "
                           f"constraint must make this 0 by construction)")
    blank = [k for k, objs in sub.items() for o in objs
             if o["label"] != "solar_panel" and not (o.get("reason") or "").strip()]
    if blank:
        raise RuntimeError(f"{name}: {len(blank)} anomaly objects without a sentence, e.g. on {blank[0]}")
    return info


def step_write(names: list) -> None:
    import stage5_submit as SS                             # v1: validate, write_submission, official_check, sha256
    t0 = time.time()
    cfg5 = s5cfg()
    gp = cfg5["guard"]
    keys_all, keys = run_keys()
    rt = ReasonTable.load(required=True)
    xm_img = xm_image_map(rt)
    if not FILL_RESULT.exists():
        log(f"WARN {FILL_RESULT} missing (step S5_fill did not run): hotspots without a reason row fall back to "
            f"guard / hedge sentences")
    stats = V.read_json(STATS_JSON) if STATS_JSON.exists() else {}
    files = stats.get("files") if isinstance(stats.get("files"), dict) else {}
    V.SUBS.mkdir(parents=True, exist_ok=True)
    for name in names:
        with V.timed(f"s5v2_submit/write/{name}"):
            sub, recs, pinfo = load_plan(name)
            kind = pinfo.get("kind", "variant" if name in VARIANTS else "ladder")
            winfo = finalize_file(name, kind, sub, recs, rt, xm_img, cfg5)
            cov = {s: G.guard_coverage(sub, s, gp) for s in G.SETS if _set_available(s)}
            pc = cov.get(G.VERBATIM_SET)
            if pc is None or pc["n_verbatim"] != pc["n"] or pc["n_absent"]:
                raise RuntimeError(f"{name}: probeC_gray verbatim coverage {pc and pc['n_verbatim']}/"
                                   f"{pc and pc['n_set']} ({pc and pc['n_absent']} protected objects on images that "
                                   f"are not in the plan) - refusing to write a submission without the cliff guard")
            out = clean_sub(sub, keys_all)
            SS.validate(out, keys_all)
            path = V.guard_write(sub_path(name))
            SS.write_submission(path, out)
            chk = SS.official_check(path)
            if not chk["passed"]:
                raise SystemExit(f"[s5v2_submit] make_submission.py --check FAILED for {path}:\n"
                                 + "\n".join(chk["tail"]))
            V.save_df(G.records_frame(sub, recs), V.TEST / f"stage5_pred_meta_{name}.parquet")
            st = file_stats(sub, recs)
            warns = []
            if (pinfo.get("count_guard") or {}).get("count_guard_unreachable"):
                warns.append("count_guard_unreachable")
            if st["clusters_missing"]:
                warns.append(f"clusters_without_sentence:{','.join(st['clusters_missing'])}")
            if st["hedge_n"]:
                warns.append(f"hedge_sentences:{st['hedge_n']}")
            files[name] = {"path": str(path), "kind": kind, "bytes": path.stat().st_size, "sha256": SS.sha256(path),
                           "check": chk, "objects": SS.sub_stats(out), **st, "guard_coverage": cov,
                           "count_guard": pinfo.get("count_guard"), "plan": {k: v for k, v in pinfo.items()
                                                                             if k != "count_guard"},
                           "write": winfo, "warnings": warns}
        d = st["domains"]
        log(f"  {name:<14} check PASSED  hotspots gray {d['IR_gray']['hotspots']} (verbatim "
            f"{d['IR_gray']['verbatim_n']}) / pseudo {d['IR_pseudo']['hotspots']}  cracks {d['EO']['cracks']}  "
            f"hedge {st['hedge_n']}/{st['nonverbatim_hotspots']}  vlm_cover {st['vlm_cover']:.3f}  xmc "
            f"{st['xmc_n']}  coverage {st['coverage_n']}  contradictions {st['contradictions']}")
    sums = [f"{SS.sha256(p)}  {p.name}" for p in sorted(V.SUBS.glob("sub_*.json"))]
    G.write_text_atomic(V.SUBS / "SHA256SUMS.txt", "\n".join(sums) + "\n")
    gone = [n for n, f in files.items() if not sub_path(n).exists()]
    for n in gone:                                         # entry of an earlier run whose file was removed since
        log(f"stats: dropping the stale entry of {n!r} ({sub_path(n)} no longer exists)")
        del files[n]
    report = {"smoke": V.SMOKE, "n_test_keys": len(keys_all), "n_run_keys": len(keys), "files": files,
              "upload_order": [n for n in UPLOAD_ORDER if n in files],
              "upload_rule": "upload L1 -> L2 -> L3 -> primary, one at a time; stop at the last rung that did not "
                             "drop on the leaderboard (each rung changes one thing). Nothing is uploaded by the "
                             "pipeline.",
              "reference": {n: v1_reference(n, keys) for n in ("primary", "probeB", "probeC")},
              "hedge_sentence_H0": G.uniform_hedge(), "sha256sums": sums,
              "runtime_sec": round(time.time() - t0, 1)}
    V.write_json(STATS_JSON, report)
    log(f"write: {len(names)} files -> {V.SUBS}  stats -> {STATS_JSON}  [{report['runtime_sec']}s]")


def _set_available(name: str) -> bool:
    """A rule-based set needs the v2 test tables; the two inherited sets are always available."""
    if name in ("probeC_gray", "v1_primary_pseudo"):
        return True
    return V.tbl("test", "candidates").exists() and V.tbl("test", "crop_cls_probs").exists()


def v1_reference(which: str, keys: list) -> dict:
    """Hotspot counts of an inherited v1 submission on the run's keys (context for the stats / audit)."""
    sub = {k: G.v1_sub(which).get(k, []) for k in keys}
    return {"IR_gray_hotspots": G.count_hotspots(sub, "IR_gray"),
            "IR_pseudo_hotspots": G.count_hotspots(sub, "IR_pseudo"),
            "cracks": sum(o["label"] == "crack" for objs in sub.values() for o in objs)}


def planned_names(variants: list, ladder: bool) -> list:
    return list(variants) + (list(LADDER) if ladder else [])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="plan", help="plan | write | plan,write (S5_fill runs between the two)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--no-ladder", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in ("plan", "write")]
    if bad or not steps:
        raise SystemExit(f"[s5v2_submit] unknown --steps {bad or args.steps!r} (plan, write)")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad or not variants:
        raise SystemExit(f"[s5v2_submit] unknown --variants {bad or args.variants!r} (known: {VARIANTS})")
    variants = [v for v in VARIANTS if v in variants]
    cfg5 = s5cfg()
    ladder = bool(cfg5.get("ladder", {}).get("enable", True)) and not args.no_ladder
    if ladder and "primary" not in variants:
        log("ladder files are derived from the primary plan: skipped because `primary` is not in --variants")
        ladder = False
    workers = args.workers or int(cfg5.get("workers", 8))
    if "plan" in steps:
        step_plan(variants, ladder, workers)
    if "write" in steps:
        step_write(planned_names(variants, ladder))


if __name__ == "__main__":
    sys.exit(main())
