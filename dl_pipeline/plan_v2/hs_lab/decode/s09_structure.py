# -*- coding: utf-8 -*-
"""s09: structure of the colour picks: v20 rank bands x membership (counts only, no labels involved)."""
import numpy as np
import pandas as pd

import dlib as D

U = pd.read_parquet(f"{D.WS}/universe_ref.parquet")
for c in U.columns:
    if c.startswith("in_"):
        U[c] = U[c].astype(bool)
U["v20_sel850"] = U["v20_sel850"].fillna(False).astype(bool)
C = U[U.dom == "col"].copy()
C["rank"] = C.v20_score.rank(ascending=False, method="first")
C["rankA"] = C.A.rank(ascending=False, method="first")
C["rankW"] = C.W.rank(ascending=False, method="first")
bins = [0, 200, 400, 600, 850, 1100, 1500, 2500, 5000, 20000]
C["band"] = pd.cut(C["rank"], bins)
C["V"] = C.in_v20a
C["temporal"] = C.in_v20a & ~C.v20_sel850
C["TM"] = C.in_final & ~C.in_v20a
C["X"] = C.in_n1100 & ~C.in_final
C["Dm"] = C.in_v20a & ~C.in_tdem
C["CS"] = C.in_cs
C["PB"] = C.in_pb
C["D1"] = C.in_d1
C["D2only"] = C.in_d2 & ~C.in_pb
C["OFF"] = C.in_off
C["P"] = C.in_v2p
C["tmadd"] = C.in_tm_add
C["H2"] = C.in_h2
C["never"] = ~(C.in_cs | C.in_h2 | C.in_v20a | C.in_final | C.in_n1100 | C.in_v2p | C.in_v1p | C.in_pb | C.in_d1 | C.in_d2 | C.in_off | C.in_tm_add)
cols = ["V", "temporal", "Dm", "TM", "X", "CS", "PB", "D1", "D2only", "OFF", "P", "tmadd", "H2", "never"]
pd.set_option("display.width", 250)
t = C.groupby("band", observed=True)[cols].sum().astype(int)
t.insert(0, "n", C.groupby("band", observed=True).size())
print("colour modules by v20 score rank band (all 16,342 ranked together):")
print(t.to_string())
print("\nwithin V992: band x (in H2 / in cliff_safe / none)")
Vd = C[C.V].copy()
Vd["sup"] = np.where(Vd.CS, "cs", np.where(Vd.H2, "h2-only", "none"))
print(pd.crosstab(Vd.band, Vd.sup, margins=True).to_string())
print("\nwithin V992 top-850: route (A=peak / W=white) x support")
print(pd.crosstab(Vd[Vd.v20_sel850].v20_route, Vd[Vd.v20_sel850].sup, margins=True).to_string())
print("\ntemporal adds (142): score rank quantiles", Vd[Vd.temporal]["rank"].quantile([0, .1, .25, .5, .75, .9, 1]).round(0).tolist())
print("tdemote D120: in top850", int((Vd.Dm & Vd.v20_sel850).sum()), " temporal", int((Vd.Dm & Vd.temporal).sum()),
      " rank quantiles", Vd[Vd.Dm]["rank"].quantile([0, .25, .5, .75, 1]).round(0).tolist())
print("X187 rank quantiles", C[C.X]["rank"].quantile([0, .1, .25, .5, .75, .9, 1]).round(0).tolist())
print("TMc111 rank quantiles", C[C.TM]["rank"].quantile([0, .1, .25, .5, .75, .9, 1]).round(0).tolist(), " A-rank med", C[C.TM].rankA.median(), " W-rank med", C[C.TM].rankW.median())
print("C-V (103) rank quantiles", C[C.CS & ~C.V]["rank"].quantile([0, .1, .25, .5, .75, .9, 1]).round(0).tolist())
print("PB-V (643) rank quantiles", C[C.PB & ~C.V]["rank"].quantile([0, .1, .25, .5, .75, .9, 1]).round(0).tolist())
print("\nimages: colour images with >=1 FINAL hotspot:", C[C.in_final].key.nunique(), "of", C.key.nunique())
per = C.groupby("key").agg(n=("mid", "size"), fin=("in_final", "sum"), v=("V", "sum"), h2=("H2", "sum"))
print("per colour image: modules median", per.n.median(), "FINAL hotspots quantiles", per.fin.quantile([0, .1, .25, .5, .75, .9, 1]).tolist())
G = U[U.dom == "gray"]
perg = G.groupby("key").agg(n=("mid", "size"), fin=("in_final", "sum"))
print("gray images:", len(perg), "with >=1 FINAL hotspot:", int((perg.fin > 0).sum()), " FINAL gray hotspots per image quantiles", perg.fin.quantile([.5, .75, .9, .99, 1]).tolist())
print("gray modules per image median", perg.n.median(), " total gray modules", len(G))
