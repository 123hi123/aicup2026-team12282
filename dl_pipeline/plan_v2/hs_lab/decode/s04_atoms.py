# -*- coding: utf-8 -*-
"""s04: atoms (Venn membership patterns) + the list of uploads with known public hotspot scores.

Writes atoms.parquet (one row per atom: pattern flags, n, example) and uploads.json (the constraint list).
Each upload: name, family (ref / v1 / off / tm), hotspot column in the universe, N (hotspot predictions in the
uploaded file), public TIoU_hotspot and its number of decimals, and where the number comes from.
"""
import json

import numpy as np
import pandas as pd

import dlib as D

U = pd.read_parquet(f"{D.WS}/universe_ref.parquet")
X = pd.read_parquet(f"{D.WS}/universe_extra.parquet")
for c in U.columns:
    if c.startswith("in_"):
        U[c] = U[c].astype(bool)
U["v20_sel850"] = U["v20_sel850"].fillna(False).astype(bool)
U["col"] = U.dom == "col"

# derived upload sets on the reference universe
U["in_coloronly"] = U.in_v20a & U.col
U["in_grayonly"] = U.in_v20a & ~U.col
U["in_offcol"] = U.in_off & U.col

UPLOADS = [
    # --- reference family (identical boxes) -------------------------------------------------------------
    dict(name="v2_cliff_safe", fam="ref", col="in_cs", F=0.27345, dec=5, src="TRAINING_STRATEGY 7.2",
         panel=0.93155, pdec=5, crack=0.87177, text=1.0, total=0.7846),
    dict(name="v2_H2_union", fam="ref", col="in_h2", F=0.349, dec=3, src="memory plan-v2-status (2026-11-23/24)",
         panel=0.926, pdec=3, crack=0.872, text=1.0, total=0.8009),
    dict(name="V20a_replace_h2r (=V20a_crack3 hotspot set)", fam="ref", col="in_v20a", F=0.45971, dec=5,
         src="write-up 9.1 (V20a, V20a_crack3 both 0.45971); memory: 0.4597", panel=0.9319, pdec=4, crack=0.8718, text=1.0, total=0.8281),
    dict(name="V20a_color_only", fam="ref", col="in_coloronly", F=0.47756, dec=5, src="write-up 9.1", text=0.0),
    dict(name="V20a_gray_only", fam="ref", col="in_grayonly", F=0.04160, dec=5, src="write-up 9.1", total=0.7303),
    dict(name="crack3_graynative", fam="ref", col="in_grayn", F=0.47017, dec=5, src="write-up 9.1", text=1.0, total=0.8422),
    dict(name="V20a_crack3_tdemote", fam="ref", col="in_tdem", F=0.43760, dec=5, src="write-up 9.1", total=0.8344),
    dict(name="crack12_tmhot (FINAL)", fam="ref", col="in_final", F=0.47686, dec=5, src="write-up 9.1",
         panel=0.93179, pdec=5, crack=0.96562, text=1.0, total=0.8540),
    dict(name="crack12_tmhot_v20n1100", fam="ref", col="in_n1100", F=0.45750, dec=5, src="write-up 9.1",
         panel=0.93054, pdec=5, crack=0.96562, total=0.8492),
    # --- v2 primary boxes (IoU 1.0 with the reference boxes for all its hotspots) -----------------------
    dict(name="v2_primary", fam="ref", col="in_v2p", F=0.15737, dec=5, src="TRAINING_STRATEGY 7.2",
         panel=0.93112, pdec=5, crack=0.87177, text=1.0, total=0.7574),
    # --- v1 family boxes (mean IoU 0.98 with reference boxes) -------------------------------------------
    dict(name="v1_primary", fam="v1", col="in_v1p", F=0.1042, dec=4, src="v1_report 6", panel=0.9332, pdec=4, crack=0.8718, text=0.0, total=0.4455),
    dict(name="v1_probeB", fam="v1", col="in_pb", F=0.3492, dec=4, src="v1_report 6", panel=0.9312, pdec=4, crack=0.8718, text=0.0, total=0.5022),
    dict(name="v1_probeC", fam="v1", col="in_pc", F=0.34440, dec=5, src="v1_report 6 (check line)", panel=0.93052, pdec=5, crack=0.87177, text=0.96562, total=0.7906),
    dict(name="v1_probeD1", fam="v1", col="in_d1", F=0.287, dec=3, src="memory plan-v1-status", total=0.7786),
    dict(name="v1_probeD2", fam="v1", col="in_d2", F=0.3446, dec=4, src="memory plan-v1-status", total=0.7884),
    # --- official baseline boxes: teammate uploads, ASSUMING their v0 file == our sub_v0_official_baseline.json
    dict(name="official_v0 (teammate)", fam="off", col="in_off", F=0.207, dec=3, src="原理說明 8.7", n_extra=17,
         panel=0.889, pdec=3, crack=0.500, text=0.876, total=0.6352),
    dict(name="official_v0 pseudo-colour-only probe (teammate)", fam="off", col="in_offcol", F=0.206, dec=3, src="原理說明 8.7", n_extra=0,
         text=0.0, total=0.3621),
]
for u in UPLOADS:
    n_ref = int(U[u["col"]].sum())
    u["n_ref"] = n_ref
    u["N"] = n_ref + int(u.get("n_extra", 0))
    u["n_col"] = int((U[u["col"]] & U.col).sum())
    u["n_gray"] = int((U[u["col"]] & ~U.col).sum())

# atoms: uploaded-file membership pattern + reporting refinements
UP_COLS = ["col", "in_cs", "in_h2", "in_v20a", "in_tdem", "in_grayn", "in_final", "in_n1100", "in_v2p",
           "in_v1p", "in_pb", "in_pc", "in_d1", "in_d2", "in_off", "in_tm_add"]
REF_COLS = ["in_v20b", "v20_sel850", "in_tm_dem96", "in_tm_dem31", "in_h1", "in_h3", "in_norule"]
ALL = UP_COLS + REF_COLS
U["pat_up"] = U[UP_COLS].astype(int).astype(str).agg("".join, axis=1)
U["pat"] = U[ALL].astype(int).astype(str).agg("".join, axis=1)
atoms = U.groupby("pat").agg(n=("mid", "size"), **{c: (c, "first") for c in ALL}, pat_up=("pat_up", "first")).reset_index()
atoms["aid"] = np.arange(len(atoms))
aid_of = dict(zip(atoms.pat, atoms.aid))
U["aid"] = U.pat.map(aid_of)
print("atoms (uploaded files + refinements):", len(atoms), "| upload-level atoms:", atoms.pat_up.nunique())
print("colour atoms", int(atoms.col.sum()), "gray atoms", int((~atoms.col).sum()))
atoms.to_parquet(f"{D.WS}/atoms.parquet", index=False)
U[["mid", "key", "obj", "dom", "aid", "pat", "pat_up"]].to_parquet(f"{D.WS}/module_atoms.parquet", index=False)
json.dump(dict(uploads=UPLOADS, up_cols=UP_COLS, ref_cols=REF_COLS), open(f"{D.WS}/uploads.json", "w"), ensure_ascii=False, indent=1)

pd.set_option("display.width", 250)
print(pd.DataFrame(UPLOADS)[["name", "fam", "N", "n_col", "n_gray", "F", "dec"]].to_string(index=False))
# quick sanity of extras
print("extras:", X.groupby(["fam", "col", "dom"]).size().to_dict())
up = atoms.groupby("pat_up").agg(n=("n", "sum")).sort_values("n", ascending=False)
print("largest upload-level atoms:")
print(up.head(40).to_string())
