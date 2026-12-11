# -*- coding: utf-8 -*-
"""Hybrid recall ladder on top of sub_v2_cliff_safe (probe, NOT part of the pipeline; never uploads).

    python -B src/probes/build_hybrid.py --steps plan
    flock /tmp/aicup_gpu.lock env AICUP_GPU_LOCK_HELD=1 python -B src/probes/build_hybrid.py --steps fill
    python -B src/probes/build_hybrid.py --steps write

Only the objects of the 200 pseudo-colour test IR images change; EO and gray-IR entries stay those of the base.

  H1_probeC_union           base pseudo hotspots ∪ every probeC pseudo hotspot matching none of them (IoU >= 0.5)
  H2_probeC_union_official  H1 ∪ the official-baseline pseudo hotspots, same rule
  H3_v2rank_1000            base pseudo hotspots + the best-ranked emitted v2 pseudo modules up to N_RANK hotspots,
                            rank score = 0.5*max(f_anom_seg, f_anom_obb, f_anom_obbg, f_max_anom) + 0.25*p_vis_cal
                            + 0.25*u3 (no label, no probeC information)

Convention (same as the v2 engine and s5v2_guard.guard_records): an anomalous module is emitted ONCE, as `hotspot`
(the `solar_panel` object of the module is relabelled, never kept next to the hotspot). For an external hotspot g:
  matched  an emitted hotspot has IoU >= T_IOU with g                           -> nothing
  relabel  else the emitted solar_panel with the best IoU >= T_IOU              -> hotspot, v2 points + cand_id kept
  cand     else the v2 candidate (consensus poly) with the best IoU >= T_IOU: if an emitted object has IoU >= T_IOU
           with that candidate it is the module's object (hotspot -> matched, panel -> relabel), else the candidate
           polygon is appended (cand_id kept)
  append   else g's own polygon is appended (cand_id = -1)
Reasons of the new hotspots: test_preds/reason_mbr.parquet row with a real VLM output ("pool"), else the pipeline's
own S5_fill code (s4v2_vlm.fill, write=False: the pipeline tables are not touched; adapter cache in the probe's own
scratch dir) -> "fill" (VLM + clf + xm) or "clf-only" (rows beyond the VLM cap); then the cross-modal sentence
constraint of s5v2_submit. Sentences of the base objects are never changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import v2common as V  # noqa: E402  (must precede every v1 import)

import argparse  # noqa: E402
import collections  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s5v2_guard as G  # noqa: E402
import s5v2_submit as SUB  # noqa: E402

C = V.C
BASE = "cliff_safe"
T_IOU = 0.5
N_RANK = 1000
FILL_CAP = 2400                                           # VLM rows of the probe fill (2 adapters, ~1 s / row)
WORK = V.SCRATCH / "probes" / "hybrid"
NAMES = ("H1_probeC_union", "H2_probeC_union_official", "H3_v2rank_1000")
OFFICIAL = V.V1 / "submissions" / "sub_v0_official_baseline.json"
TAG = "hybrid:"


def log(msg: str) -> None:
    print(f"[build_hybrid] {msg}", flush=True)


def pseudo_keys(sub: dict) -> list:
    return [k for k in sub if G.is_ir(k) and V.is_pseudo(k)]


def load_base() -> tuple:
    path = SUB.sub_path(BASE)
    raw = path.read_bytes()
    sub = json.loads(raw.decode("utf-8"))
    if json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") != raw:
        raise RuntimeError(f"{path}: re-serialising the base does not reproduce its bytes")
    recs = G.meta_records(V.load_df(V.TEST / f"stage5_pred_meta_{BASE}.parquet"), sub)
    return sub, recs


def ext_hotspots(sub: dict) -> dict:
    """key -> [points] of the hotspot objects of an external submission on pseudo-colour test IR images."""
    out = collections.OrderedDict()
    for k, objs in sub.items():
        if G.is_ir(k) and C.parse_key(k)[0] == "test" and V.is_pseudo(k):
            hs = [o["points"] for o in objs if o.get("label") == "hotspot"]
            if hs:
                out[k] = hs
    return out


def cand_polys() -> dict:
    """key -> [(cand_id, ready points, geometry)] of the v2 test IR candidates (consensus polygon, view orig)."""
    c = G._test_ir_candidates()
    out = collections.defaultdict(list)
    for key, cid, pj in zip(c["key"].tolist(), c["cand_id"].tolist(), c["poly"].tolist()):
        if not V.is_pseudo(key):
            continue
        q = G._ready_poly(pj, key)
        if q is not None:
            out[key].append((int(cid), q, G.geom(q)))
    return out


def _relabel(objs: list, ms: list, j: int, origin: str) -> None:
    o = objs[j]
    objs[j] = {"label": "hotspot", "points": o["points"], "reason": ""}
    m = dict(ms[j])
    cid = -1 if m.get("cand_id") is None else int(m["cand_id"])
    m.update(cand_id=cid, guard=TAG + origin, reason_pending=True, reason_src=None, vlm_src=None, base_src=origin,
             fill_ref=None if cid >= 0 else G.pts_json(o["points"]))
    ms[j] = m


def add_set(sub: dict, recs: dict, hots: dict, origin: str, cands: dict) -> dict:
    """In place: the union rule of the module docstring. -> counts."""
    info = collections.Counter(n=sum(len(v) for v in hots.values()))
    for key, gs in hots.items():
        objs, ms = sub[key], recs[key]
        P = [G.geom(o["points"]) for o in objs]

        def best(g, label):
            b, bi = 0.0, -1
            for j, o in enumerate(objs):
                if o["label"] == label:
                    iou = G.iou_cover(g, P[j])[0]
                    if iou > b:
                        b, bi = iou, j
            return b, bi

        for pts in gs:
            g = G.geom(pts)
            if best(g, "hotspot")[0] >= T_IOU:
                info["matched"] += 1
                continue
            b, bi = best(g, "solar_panel")
            if b >= T_IOU:
                _relabel(objs, ms, bi, origin)
                info["relabel"] += 1
                continue
            cb, cbest = 0.0, None
            for cid, q, cg in cands.get(key, ()):
                iou = G.iou_cover(g, cg)[0]
                if iou > cb:
                    cb, cbest = iou, (cid, q, cg)
            if cbest is not None and cb >= T_IOU:
                cid, q, cg = cbest
                if best(cg, "hotspot")[0] >= T_IOU:
                    info["matched_via_cand"] += 1
                    continue
                b, bi = best(cg, "solar_panel")
                if b >= T_IOU:
                    _relabel(objs, ms, bi, origin)
                    info["relabel_via_cand"] += 1
                    continue
                q = [[float(x), float(y)] for x, y in q]
                objs.append({"label": "hotspot", "points": q, "reason": ""})
                ms.append(G.new_record(key, cand_id=int(cid), kind="hybrid", guard=TAG + origin, reason_pending=True,
                                       base_src=origin, score=10.0))
                P.append(cg)
                info["append_cand"] += 1
                continue
            q = [[float(x), float(y)] for x, y in pts]
            objs.append({"label": "hotspot", "points": q, "reason": ""})
            ms.append(G.new_record(key, kind="hybrid", guard=TAG + origin, reason_pending=True, base_src=origin,
                                   fill_ref=G.pts_json(q), score=10.0))
            P.append(g)
            info["append_poly"] += 1
    return dict(info)


def rank_table(sub: dict, recs: dict) -> pd.DataFrame:
    """One row per emitted pseudo-colour object with a candidate: key, obj, label, cand_id, det, p_vis_cal, u3, score."""
    rows = [(k, j, o["label"], int(m["cand_id"])) for k in pseudo_keys(sub)
            for j, (o, m) in enumerate(zip(sub[k], recs[k])) if m.get("cand_id") is not None and int(m["cand_id"]) >= 0]
    d = pd.DataFrame(rows, columns=["key", "obj", "label", "cand_id"])
    det_cols = ["f_anom_seg", "f_anom_obb", "f_anom_obbg", "f_max_anom"]
    c = V.load_df(V.tbl("test", "candidates"))
    c = c[(c["mod"] == "IR") & (c["view"] == "orig")][["key", "cand_id"] + det_cols]
    p = pd.read_parquet(V.tbl("test", "crop_cls_probs"), columns=["key", "view", "source", "cand_id", "p_vis_cal", "u3"])
    p = p[(p["source"] == "cand") & (p["view"] == "orig")][["key", "cand_id", "p_vis_cal", "u3"]]
    d = d.merge(c, on=["key", "cand_id"], how="left", validate="1:1").merge(p, on=["key", "cand_id"], how="left",
                                                                           validate="1:1")
    d["det"] = d[det_cols].max(axis=1).fillna(0.0)
    d["score"] = 0.5 * d["det"] + 0.25 * d["p_vis_cal"].fillna(0.0) + 0.25 * d["u3"].fillna(0.0)
    return d


def add_rank(sub: dict, recs: dict, n_total: int) -> dict:
    d = rank_table(sub, recs).sort_values(["score", "key", "obj"], ascending=[False, True, True], kind="stable")
    d["rank"] = np.arange(1, len(d) + 1)
    n_base = int(sum(o["label"] == "hotspot" for k in pseudo_keys(sub) for o in sub[k]))
    pure = d.head(n_total)
    take = d[d["label"] == "solar_panel"].head(max(0, n_total - n_base))
    for k, j in zip(take["key"].tolist(), take["obj"].tolist()):
        _relabel(sub[k], recs[k], int(j), "v2rank")
    d.to_parquet(WORK / "H3_rank_table.parquet", index=False)
    return {"n_base_hotspots": n_base, "relabel": int(len(take)), "n_ranked_objects": int(len(d)),
            "score_min_added": float(take["score"].min()) if len(take) else None,
            "base_hotspots_in_pure_top": int((pure["label"] == "hotspot").sum()),
            "added_within_pure_top": int((take["rank"] <= n_total).sum()),
            "last_rank_added": int(take["rank"].max()) if len(take) else None}


def new_hotspots(sub: dict, recs: dict):
    for k in pseudo_keys(sub):
        for j, (o, m) in enumerate(zip(sub[k], recs[k])):
            if o["label"] == "hotspot" and str(m.get("guard") or "").startswith(TAG):
                yield k, j, o, m


def save_plan(name: str, sub: dict, recs: dict, info: dict) -> None:
    V.write_json(WORK / f"{name}.json", sub)
    V.save_df(G.records_frame(sub, recs), WORK / f"{name}_meta.parquet")
    V.write_json(WORK / f"{name}_info.json", info)


def load_plan(name: str) -> tuple:
    sub = V.read_json(WORK / f"{name}.json")
    return sub, G.meta_records(V.load_df(WORK / f"{name}_meta.parquet"), sub), V.read_json(WORK / f"{name}_info.json")


def reason_table(with_fill: bool) -> SUB.ReasonTable:
    mbr = V.load_df(V.tbl("test", "reason_mbr"))
    polys = [pd.read_parquet(V.tbl("test", "stage4_features"), columns=["key", "fill_id", "poly"])]
    fr = WORK / "fill_result.parquet"
    if with_fill and fr.exists():
        f = pd.read_parquet(fr)
        add = pd.DataFrame({"key": f["key"], "mod": "IR", "source": "cand", "view": "orig", "label": "hotspot",
                            "cand_id": f["cand_id"], "reason": f["reason"], "reason_src": f["reason_src"],
                            "vlm_src": f["vlm_src"], "cause_probs": f["cause_probs"], "xm_e": f["xm_e"],
                            "filled": True, "fill_id": f["fill_id"]})
        cols = list(add.columns)
        mbr = pd.concat([mbr[cols], add], ignore_index=True)
        polys.append(f[["key", "fill_id", "poly"]])
    return SUB.ReasonTable(mbr, pd.concat(polys, ignore_index=True))


# ----------------------------------------------------------------------------- steps
def step_plan() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    base, brecs = load_base()
    probeC = ext_hotspots(G.v1_sub("probeC"))
    official = ext_hotspots(json.loads(OFFICIAL.read_text(encoding="utf-8")))
    cands = cand_polys()
    plans = collections.OrderedDict()
    s1, r1 = copy.deepcopy(base), G.copy_recs(brecs)
    i1 = {"probeC": add_set(s1, r1, probeC, "probeC", cands)}
    plans[NAMES[0]] = (s1, r1, i1)
    s2, r2 = copy.deepcopy(s1), G.copy_recs(r1)
    i2 = {"probeC": i1["probeC"], "official": add_set(s2, r2, official, "official", cands)}
    plans[NAMES[1]] = (s2, r2, i2)
    s3, r3 = copy.deepcopy(base), G.copy_recs(brecs)
    plans[NAMES[2]] = (s3, r3, {"v2rank": add_rank(s3, r3, N_RANK)})
    rt = reason_table(with_fill=False)
    req = collections.OrderedDict()
    for name, (sub, recs, info) in plans.items():
        n_pool = 0
        for k, j, o, m in new_hotspots(sub, recs):
            cid, ref = SUB.fill_ident(k, o, m)
            if cid >= 0 and rt.has_vlm(k, cid):
                n_pool += 1
                continue
            e = req.setdefault((k, cid, ref), {"key": k, "view": "orig", "cand_id": cid,
                                               "poly": ref if ref is not None else G.pts_json(o["points"]),
                                               "origin": m["guard"], "variants": []})
            e["variants"].append(name)
        info["n_new"] = sum(1 for _ in new_hotspots(sub, recs))
        info["n_pool_vlm"] = n_pool
        save_plan(name, sub, recs, info)
        log(f"{name}: pseudo hotspots {G.count_hotspots(sub, 'IR_pseudo')}  {json.dumps(info)}")
    rows = [{**e, "variants": ",".join(e["variants"]), "n_variants": len(e["variants"])} for e in req.values()]
    df = pd.DataFrame(rows, columns=SUB.FILL_COLS)
    df.to_parquet(WORK / "fill_request.parquet", index=False)
    log(f"fill request: {len(df)} rows ({int((df['cand_id'] < 0).sum())} polygons without candidate); by n_variants "
        f"{df['n_variants'].value_counts().to_dict()}")


def step_fill(dry: bool) -> None:
    import s4v2_common as S
    import s4v2_vlm as VL
    req = pd.read_parquet(WORK / "fill_request.parquet")
    scratch = WORK / "fill_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    for j in S.p4("vlm")["test_adapters"]:                 # seed the probe's adapter cache with the pipeline's
        src, dst = S.S5_SCRATCH / f"fill_vlm_a{int(j)}.parquet", scratch / f"fill_vlm_a{int(j)}.parquet"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    S.S5_SCRATCH = scratch                                 # run_cached rewrites its part files: never the pipeline's
    p4 = S.p4

    def p4_cap(name, *a, **kw):
        out = dict(p4(name, *a, **kw))
        if name == "vlm":
            out["fill_max_rows"] = FILL_CAP
        return out

    S.p4 = p4_cap
    out = VL.fill(req, runner=VL.make_runner(True) if dry else None, write=False)
    if dry:
        log(f"DRY fill of {len(out)} rows OK (nothing stored)")
        return
    out.to_parquet(WORK / "fill_result.parquet", index=False)
    log(f"fill result: {len(out)} rows, vlm_src {out['vlm_src'].value_counts().to_dict()}, reason_src "
        f"{out['reason_src'].value_counts().to_dict()}")


def _dups(objs: list, t: float = T_IOU) -> int:
    P = [G.geom(o["points"]) for o in objs]
    n = 0
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if P[a].intersects(P[b]) and G.iou_cover(P[a], P[b])[0] >= t:
                n += 1
    return n


def _match(sub: dict, hots: dict) -> tuple:
    """(#emitted pseudo hotspots with IoU >= T_IOU to a hotspot of `hots`, #hotspots of `hots` matched)."""
    a = b = 0
    for k in pseudo_keys(sub):
        E = [G.geom(o["points"]) for o in sub[k] if o["label"] == "hotspot"]
        H = [G.geom(p) for p in hots.get(k, ())]
        a += sum(any(G.iou_cover(e, h)[0] >= T_IOU for h in H) for e in E)
        b += sum(any(G.iou_cover(h, e)[0] >= T_IOU for e in E) for h in H)
    return a, b


def step_write() -> None:
    import stage5_submit as SS
    keys_all, _ = SUB.run_keys()
    base, _ = load_base()
    rt0 = reason_table(with_fill=False)
    rt = reason_table(with_fill=True)
    probeC = ext_hotspots(G.v1_sub("probeC"))
    pk = set(pseudo_keys(base))
    base_dups = sum(_dups(base[k]) for k in pk)
    report = {}
    for name in NAMES:
        sub, recs, info = load_plan(name)
        src = collections.Counter()
        xmc = 0
        for k, j, o, m in new_hotspots(sub, recs):
            cid, ref = SUB.fill_ident(k, o, m)
            pool = cid >= 0 and rt0.has_vlm(k, cid)
            row = rt.get(k, cid) if cid >= 0 else rt.get_fill(k, ref)[1]
            if row is None or not row["reason"].strip():
                raise RuntimeError(f"{name}: no reason row for {k} cand {cid} (run --steps fill)")
            o["reason"] = row["reason"]
            m.update(reason_src=row["reason_src"] or ("vlm+clf+xm" if row["vlm_src"] in SUB.VLM_OK else "clf+xm"),
                     vlm_src=row["vlm_src"], cause_probs=row["cause_probs"], xm_e=bool(row["xm_e"]),
                     reason_pending=False)
            if m["xm_e"] and SUB.cluster_of(o["reason"]) == SUB.BANNED_XM:
                o["reason"] = SUB.reselect_without_banned(m["cause_probs"])
                m["reason_src"] += SUB.XMC
                xmc += 1
            src["pool" if pool else ("fill" if row["vlm_src"] in SUB.VLM_OK else "clf-only")] += 1
        out = collections.OrderedDict()
        for k in keys_all:
            if k not in pk:
                out[k] = base[k]
                continue
            objs = []
            for o, b in zip(sub[k], base[k] + [None] * (len(sub[k]) - len(base[k]))):
                if b is not None and o["label"] == b["label"]:
                    objs.append(b)                         # untouched object: the base dict itself
                else:
                    objs.append({"label": "hotspot", "points": [[float(x), float(y)] for x, y in o["points"]],
                                 "reason": o["reason"]})
            out[k] = objs
        SS.validate(out, keys_all)
        path = V.guard_write(SUB.sub_path(name))
        SS.write_submission(path, out)
        chk = SS.official_check(path)
        if not chk["passed"]:
            raise SystemExit(f"--check FAILED for {path}:\n" + "\n".join(chk["tail"]))
        V.save_df(G.records_frame(sub, recs), WORK / f"{name}_meta_final.parquet")
        # ---- verification on the written file
        got = json.loads(path.read_bytes().decode("utf-8"))
        same = all(got[k] == base[k] for k in keys_all if k not in pk) and list(got) == list(base)
        ser = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
        same_bytes = all(ser(got[k]) == ser(base[k]) for k in keys_all if k not in pk)
        kept = all(ser(o) == ser(b) for k in pk for o, b in zip(got[k], base[k]) if o["label"] == b["label"])
        hot_kept = all(o["label"] == "hotspot" for k in pk for o, b in zip(got[k], base[k]) if b["label"] == "hotspot")
        cnt = collections.Counter()
        for k, objs in got.items():
            d = V.domain_of(k)
            for o in objs:
                cnt[f"{d}/{o['label']}"] += 1
        blank = sum(1 for objs in got.values() for o in objs if o["label"] != "solar_panel"
                    and not (o.get("reason") or "").strip())
        a, b = _match(got, probeC)
        contra = sum(bool(m.get("xm_e")) and SUB.cluster_of(o.get("reason")) == SUB.BANNED_XM
                     for _, _, o, m in new_hotspots(sub, recs))
        clusters = collections.Counter(SUB.cluster_of(o["reason"]) or "non_bank" for _, _, o, m in new_hotspots(sub, recs))
        report[name] = {"path": str(path), "sha256": SS.sha256(path), "check_passed": chk["passed"],
                        "check_tail": chk["tail"][-2:], "counts": dict(sorted(cnt.items())), "plan": info,
                        "pseudo_hotspots_matching_probeC": a, "probeC_pseudo_hotspots_matched": b,
                        "probeC_pseudo_n": sum(len(v) for v in probeC.values()),
                        "new_hotspots": int(sum(src.values())), "reason_by_source": dict(src), "xmc_rewrites": xmc,
                        "xm_contradictions_new": int(contra), "new_reason_clusters": dict(clusters),
                        "blank_reasons": blank, "non_pseudo_identical": bool(same and same_bytes),
                        "base_pseudo_objects_untouched_identical": bool(kept), "base_pseudo_hotspots_kept": bool(hot_kept),
                        "pairs_iou_ge_0.5_pseudo": sum(_dups(got[k]) for k in pk), "pairs_iou_ge_0.5_pseudo_base": base_dups,
                        "pairs_iou_ge_0.5_hotspot_only": sum(_dups([o for o in got[k] if o["label"] == "hotspot"]) for k in pk)}
        log(f"{name}: {json.dumps(report[name], ensure_ascii=False)}")
    sums_path = V.SUBS / "SHA256SUMS.txt"
    lines = [ln for ln in sums_path.read_text().splitlines() if ln.strip()
             and ln.split()[-1] not in {SUB.sub_path(n).name for n in NAMES}]
    lines += [f"{report[n]['sha256']}  {SUB.sub_path(n).name}" for n in NAMES]
    G.write_text_atomic(sums_path, "\n".join(lines) + "\n")
    V.write_json(WORK / "hybrid_report.json", report)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="plan")
    ap.add_argument("--dry", action="store_true", help="fill: CPU dry run (prompts only, nothing stored)")
    args = ap.parse_args()
    for step in args.steps.split(","):
        if step == "plan":
            step_plan()
        elif step == "fill":
            step_fill(args.dry)
        elif step == "write":
            step_write()
        else:
            raise SystemExit(f"unknown step {step!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
