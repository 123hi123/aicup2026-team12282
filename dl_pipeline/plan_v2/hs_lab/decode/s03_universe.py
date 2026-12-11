# -*- coding: utf-8 -*-
"""s03: common module universe.

Reference modules = IR boxes of the v2 cliff_safe family (identical boxes + order in every v2 file built from
sub_v2_cliff_safe.json, incl. FINAL).  Hotspot boxes of the other box families (v1 family, v2 primary,
official baseline, teammate change lists) are mapped onto reference modules by polygon IoU >= 0.5
(greedy one-to-one over ALL boxes of the image); unmatched hotspot boxes become "extra" universe elements.

Outputs (decode workspace):
  universe_ref.parquet    one row per reference IR module with membership flags + annotations
  universe_extra.parquet  hotspot boxes of other families without a reference counterpart
  s03_universe.log        mapping statistics
CPU only, read-only outside the workspace.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import dlib as D

CK = D.color_keys()
HOME = D.HOME

REF_FILES = {  # column -> file (reference box family)
    "cs": "sub_v2_cliff_safe", "h1": "sub_v2_H1_probeC_union", "h2": "sub_v2_H2_probeC_union_official",
    "h3": "sub_v2_H3_v2rank_1000",
    "v20a": "sub_v2_V20a_replace_h2r", "v20b": "sub_v2_V20b_union_h2r", "tdem": "sub_v2_V20a_crack3_tdemote",
    "grayn": "sub_v2_crack3_graynative", "final": "FINAL_private_sub_v2_crack12_tmhot",
    "n1100": "sub_v2_crack12_tmhot_v20n1100", "norule": "sub_v2_crack12_tmhot_no_rule_gray",
}
FAMS = {
    "v1": {"path": f"{D.V1}/{{}}.json", "files": {"v1p": "sub_v1_primary", "pb": "sub_v1_probeB_ircolor_obb",
                                                   "pc": "sub_v1_probeC_irgray_v2", "d1": "sub_v1_probeD1_color_obb07",
                                                   "d2": "sub_v1_probeD2_color_obb03", "v1cs": "sub_v1_cliff_safe",
                                                   "v1con": "sub_v1_conservative"}},
    "v2p": {"path": f"{D.V2}/{{}}.json", "files": {"v2p": "sub_v2_primary", "v2hp": "sub_v2_high_prec"}},
    "off": {"path": None, "files": {"off": "sub_v0_official_baseline"}},
}

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log_lines.append(s)


ref = D.load(D.REF)
irk = D.ir_keys(ref)
rows = []
for k in irk:
    for i, o in enumerate(ref[k]):
        rows.append((k, i, "col" if k in CK else "gray", o["label"]))
U = pd.DataFrame(rows, columns=["key", "obj", "dom", "label_cs"])
U["mid"] = np.arange(len(U))
mid_of = {(k, i): m for k, i, m in zip(U.key, U.obj, U.mid)}
log("reference IR modules", len(U), U.dom.value_counts().to_dict())

ref_polys = {k: [D.poly_of(o["points"]) for o in ref[k]] for k in irk}
U["area"] = [ref_polys[k][i].area for k, i in zip(U.key, U.obj)]

for col, fn in REF_FILES.items():
    s = D.load(f"{D.V2}/{fn}.json")
    for k in irk:
        assert len(s[k]) == len(ref[k]), (fn, k)
    hs = D.hs_set(s, irk)
    U["in_" + col] = [(k, i) in hs for k, i in zip(U.key, U.obj)]
    log(f"ref file {col:6s} {fn:40s} hotspots {len(hs)}")
    if col == "final":
        reason = {}
        for k in irk:
            for i, o in enumerate(s[k]):
                if o["label"] == "hotspot":
                    reason[(k, i)] = o.get("reason")
        U["reason_final"] = [reason.get((k, i)) for k, i in zip(U.key, U.obj)]

# ---- other box families -------------------------------------------------------------------------
extra_rows = []


def map_boxes(fam_polys_by_key, tag):
    """greedy one-to-one IoU>=0.5 mapping of all family boxes to reference boxes. returns {(key, j): (mid, iou)}"""
    out = {}
    ious = []
    for k, fp in fam_polys_by_key.items():
        rp = ref_polys.get(k, [])
        m = D.iou_matrix(fp, rp)
        mt = D.greedy_match(m, 0.5)
        for j, (i, v) in mt.items():
            out[(k, j)] = (mid_of[(k, i)], v)
            ious.append(v)
    ious = np.array(ious) if ious else np.zeros(0)
    n_all = sum(len(v) for v in fam_polys_by_key.values())
    log(f"  [{tag}] boxes {n_all} mapped {len(ious)} ({len(ious) / max(n_all, 1):.4f}) IoU mean {ious.mean():.4f} "
        f"median {np.median(ious):.4f} p10 {np.percentile(ious, 10):.4f}")
    return out


FAM_MAP = {}
for fam, spec in FAMS.items():
    first = True
    for col, fn in spec["files"].items():
        path = D.OFFICIAL if spec["path"] is None else spec["path"].format(fn)
        s = D.load(path)
        ks = D.ir_keys(s)
        if first:
            fam_polys = {k: [D.poly_of(o["points"]) for o in s[k]] for k in ks}
            mp = map_boxes(fam_polys, fam)
            FAM_MAP[fam] = (mp, fam_polys)
            base_pts = {k: [json.dumps(o["points"]) for o in s[k]] for k in ks}
            first = False
        else:
            # same boxes inside a family?  (v2 primary vs high_prec differ -> map separately)
            same = all(len(s[k]) == len(base_pts[k]) and all(json.dumps(o["points"]) == b for o, b in zip(s[k], base_pts[k])) for k in ks)
            if not same:
                fam_polys2 = {k: [D.poly_of(o["points"]) for o in s[k]] for k in ks}
                mp = map_boxes(fam_polys2, fam + ":" + col)
            else:
                mp = FAM_MAP[fam][0]
        hs = D.hs_set(s, ks)
        flag = np.zeros(len(U), bool)
        n_extra = 0
        dup = 0
        ious = []
        for (k, j) in sorted(hs):
            if (k, j) in mp:
                m, v = mp[(k, j)]
                if flag[m]:
                    dup += 1
                flag[m] = True
                ious.append(v)
            else:
                n_extra += 1
                extra_rows.append(dict(fam=fam, col=col, key=k, fobj=j, dom="col" if k in CK else "gray"))
        U["in_" + col] = flag
        nc = sum(1 for k, _ in hs if k in CK)
        log(f"fam {fam} file {col:6s} {fn:36s} hotspots {len(hs)} (col {nc}, gray {len(hs) - nc}) mapped {int(flag.sum())} "
            f"extra {n_extra} dup {dup} meanIoU {np.mean(ious) if ious else float('nan'):.4f}")

# ---- teammate change lists (their boxes = official-style rectangles) ---------------------------------
for col, fn in (("tm_add", "hotspot_add_v46"), ("tm_dem96", "demote_uniform_strict"), ("tm_dem31", "demote_three_way31")):
    lst = json.load(open(f"{D.WS}/tm46_changes/{fn}.json", encoding="utf-8"))
    flag = np.zeros(len(U), bool)
    best = []
    n_un = 0
    for ch in lst:
        k = ch["key"]
        p = D.poly_of(ch["points"])
        m = D.iou_matrix([p], ref_polys.get(k, []))
        if m.size and m.max() >= 0.5:
            j = int(m.argmax())
            flag[mid_of[(k, j)]] = True
            best.append(float(m.max()))
        else:
            n_un += 1
            extra_rows.append(dict(fam="tm", col=col, key=k, fobj=-1, dom="col" if k in CK else "gray"))
    U["in_" + col] = flag
    log(f"teammate list {fn}: {len(lst)} entries, mapped {int(flag.sum())}, unmatched {n_un}, mean IoU {np.mean(best):.4f}; "
        f"col {int((flag & (U.dom == 'col')).sum())} gray {int((flag & (U.dom == 'gray')).sum())}")

# ---- annotations ----------------------------------------------------------------------------------
cnr = pd.read_parquet(f"{HOME}/aicup/plan_v2/cache/cnr/test_meta.parquet",
                      columns=["key", "obj", "label", "n_px", "peak", "wpeak", "wpeak_k", "A", "M", "W", "score", "sel", "cx", "cy"])
cnr = cnr.rename(columns={"label": "label_cnr", "score": "v20_score", "sel": "v20_sel850"})
U = U.merge(cnr, on=["key", "obj"], how="left")
chk = U[U.dom == "col"]
log("cnr meta joined on colour modules:", int(chk.v20_score.notna().sum()), "of", len(chk),
    "| label agreement with cliff_safe:", float((chk.label_cnr == chk.label_cs).mean()))
log("v20 top-850 flag:", int(U.v20_sel850.fillna(False).sum()), " of which in V20a:", int((U.v20_sel850.fillna(False) & U.in_v20a).sum()),
    " V20a colour not in top-850 (temporal adds):", int((U.in_v20a & (U.dom == 'col') & ~U.v20_sel850.fillna(False)).sum()))
U["v20_rank"] = U.v20_score.rank(ascending=False, method="first")
U["v20_route"] = np.where(U.A >= U.W, "A", "W")

meta = pd.read_parquet(f"{HOME}/aicup/plan_v2/test_preds/stage5_pred_meta_cliff_safe.parquet",
                       columns=["key", "obj", "label", "cand_id", "kind", "domain", "score", "s_anom", "s_fuse", "rescued", "guard",
                                "guard_reason", "base_src", "v2_r", "v2_rank", "u3", "v3_zmax"])
meta = meta[meta.key.str.contains("/IR/")].rename(columns={"label": "label_meta", "score": "meta_score"})
U = U.merge(meta, on=["key", "obj"], how="left")
log("stage5 meta label agreement with cliff_safe file:", float((U.label_meta == U.label_cs).mean()))
log("gray hotspot guard kinds:", U[(U.dom == "gray") & U.in_cs].guard.astype(str).value_counts().to_dict())
log("colour hotspot guard kinds (cliff_safe):", U[(U.dom == "col") & U.in_cs].guard.astype(str).value_counts().to_dict())

U.to_parquet(f"{D.WS}/universe_ref.parquet", index=False)
X = pd.DataFrame(extra_rows)
X.to_parquet(f"{D.WS}/universe_extra.parquet", index=False)
log("extras:", len(X), X.groupby(["fam", "col", "dom"]).size().to_dict() if len(X) else {})
open(f"{D.WS}/s03_universe.log", "w").write("\n".join(log_lines) + "\n")
