# -*- coding: utf-8 -*-
"""s02: verify /tmp/batches.json index convention against the v2-family files,
and list how the uploaded files differ from each other (hotspot sets, EO cracks,
any geometry / object-count difference)."""
import json
from collections import Counter

import dlib as D

CK = D.color_keys()
names = ["sub_v2_cliff_safe", "sub_v2_H2_probeC_union_official", "sub_v2_V20a_replace", "sub_v2_V20a_replace_h2r",
         "sub_v2_V20b_union", "sub_v2_V20b_union_h2r",
         "sub_v2_V20a_crack3", "sub_v2_V20a_color_only", "sub_v2_V20a_gray_only", "sub_v2_crack3_graynative",
         "sub_v2_V20a_crack3_tdemote", "sub_v2_crack12", "sub_v2_crack12_tmhot", "sub_v2_crack12_tmhot_v20n1100",
         "sub_v2_crack12_tmhot_no_rule_gray", "sub_v2_crack12_tmhot_grayrule_only", "FINAL_private_sub_v2_crack12_tmhot",
         "sub_v2_H1_probeC_union", "sub_v2_H3_v2rank_1000"]
S = {n: D.load(f"{D.V2}/{n}.json") for n in names}
HS = {n: D.hs_set(S[n]) for n in names}


def split(s):
    c = sum(1 for k, _ in s if k in CK)
    return f"{len(s)} (col {c}, gray {len(s) - c})"


B = json.load(open("/tmp/batches.json"))
BS = {b: {(k, i) for k, v in d.items() for i in v} for b, d in B.items()}
print("== batches.json vs files")
chk = {
    "full_color_992": HS["sub_v2_V20a_replace_h2r"] & {(k, i) for k, i in HS["sub_v2_V20a_replace_h2r"] if k in CK},
    "gray_246": {(k, i) for k, i in HS["sub_v2_V20a_replace_h2r"] if k not in CK},
    "model_gray_87": {(k, i) for k, i in HS["sub_v2_crack3_graynative"] if k not in CK},
    "rule_gray_159": {(k, i) for k, i in HS["sub_v2_V20a_replace_h2r"] if k not in CK} - HS["sub_v2_crack3_graynative"],
    "tdemote_120": HS["sub_v2_V20a_crack3"] - HS["sub_v2_V20a_crack3_tdemote"],
    "tmhot_121": HS["sub_v2_crack12_tmhot"] - HS["sub_v2_crack12"],
    "v20_extra_187": HS["sub_v2_crack12_tmhot_v20n1100"] - HS["sub_v2_crack12_tmhot"],
    "v20b_131": HS["sub_v2_V20b_union_h2r"] - HS["sub_v2_V20a_replace_h2r"],
}
for b, s in chk.items():
    print(f"  {b:16s} batches.json {len(BS[b]):5d}  from files {split(s):28s}  identical={BS[b] == s}")

print("== hotspot sets of files")
for n in names:
    print(f"  {n:40s} {split(HS[n])}")

print("== pairwise identities")
pairs = [("sub_v2_V20a_replace", "sub_v2_V20a_replace_h2r"), ("sub_v2_V20a_replace_h2r", "sub_v2_V20a_crack3"),
         ("sub_v2_V20a_crack3", "sub_v2_crack12"), ("sub_v2_V20b_union", "sub_v2_V20b_union_h2r"),
         ("sub_v2_crack12_tmhot", "FINAL_private_sub_v2_crack12_tmhot")]
for a, b in pairs:
    print(f"  HS[{a}] == HS[{b}] : {HS[a] == HS[b]}")
g = lambda n: {x for x in HS[n] if x[0] not in CK}
c = lambda n: {x for x in HS[n] if x[0] in CK}
print("  gray sets cliff_safe == V20a_h2r == H2:", g("sub_v2_cliff_safe") == g("sub_v2_V20a_replace_h2r") == g("sub_v2_H2_probeC_union_official"))
print("  tdemote removed only colour:", all(k in CK for k, _ in HS["sub_v2_V20a_crack3"] - HS["sub_v2_V20a_crack3_tdemote"]),
      " tdemote added:", len(HS["sub_v2_V20a_crack3_tdemote"] - HS["sub_v2_V20a_crack3"]))
print("  v20n1100 removed:", len(HS["sub_v2_crack12_tmhot"] - HS["sub_v2_crack12_tmhot_v20n1100"]))
print("  tmhot removed:", len(HS["sub_v2_crack12"] - HS["sub_v2_crack12_tmhot"]))
print("  color_only == colour part of V20a:", HS["sub_v2_V20a_color_only"] == c("sub_v2_V20a_replace_h2r"))
print("  gray_only == gray part of V20a:", HS["sub_v2_V20a_gray_only"] == g("sub_v2_V20a_replace_h2r"))
print("  graynative colour == V20a colour:", c("sub_v2_crack3_graynative") == c("sub_v2_V20a_replace_h2r"))
C = c("sub_v2_cliff_safe"); V = c("sub_v2_V20a_replace_h2r"); H2 = c("sub_v2_H2_probeC_union_official")
TM = c("sub_v2_crack12_tmhot") - V; X = c("sub_v2_crack12_tmhot_v20n1100") - c("sub_v2_crack12_tmhot")
print(f"  |C|={len(C)} |V|={len(V)} |C&V|={len(C & V)} |C-V|={len(C - V)} |H2|={len(H2)} C<=H2 {C <= H2} |H2&V|={len(H2 & V)} |H2-V|={len(H2 - V)}")
print(f"  |TMcol|={len(TM)} |TM&C|={len(TM & C)} |TM&H2|={len(TM & H2)} |X|={len(X)} |X&C|={len(X & C)} |X&H2|={len(X & H2)}")
print(f"  (C-V) in FINAL: {len((C - V) & HS['FINAL_private_sub_v2_crack12_tmhot'])}  (H2-V) in FINAL: {len((H2 - V) & HS['FINAL_private_sub_v2_crack12_tmhot'])}")

print("== EO differences (labels) relative to cliff_safe")
ref = S["sub_v2_cliff_safe"]
for n in names:
    s = S[n]
    diff = Counter()
    geom = 0
    for k in s:
        if "/EO/" not in k:
            continue
        a, b = ref[k], s[k]
        if len(a) != len(b):
            diff["len"] += 1
            continue
        for oa, ob in zip(a, b):
            if oa["points"] != ob["points"]:
                geom += 1
            if oa["label"] != ob["label"]:
                diff[(oa["label"], ob["label"])] += 1
    print(f"  {n:40s} EO label changes {dict(diff)} geom-diff {geom}")

print("== reasons of hotspots in FINAL")
rc = Counter()
for k, v in S["FINAL_private_sub_v2_crack12_tmhot"].items():
    for o in v:
        if o["label"] == "hotspot":
            rc[("col" if k in CK else "gray", o.get("reason"))] += 1
for (d, r), n in sorted(rc.items(), key=lambda x: -x[1]):
    print(f"  {d:5s} {n:5d} {r}")
