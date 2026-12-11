# -*- coding: utf-8 -*-
"""Stage 0 / reason bank: platform-exact BERTScore of the 129 distinct train reasons, recovery of the hidden
root-cause categories, hedge-sentence synthesis and the MBR lookup tables consumed by reasonbank.py.

Run from ~/aicup/plan_v1 (uses the GPU for ~1-2 min -> wrap in the shared GPU lock):
    flock /tmp/aicup_gpu.lock python src/stage0_bertbank.py [--force] [--force-matrix] [--force-hedges]

Outputs
    cache/bertscore_129x129.npz          sentences, labels, freq, F (rescaled BERTScore F1; symmetric, diag = 1)
    cache/bertscore_hedges.npz           raw hedge pool x 129 BERTScore cache (re-used unless --force-hedges)
    cache/sentence_bank.json / .npz      clusters + candidate pool (train + kept hedges), BS, S, S_loo
                                         (S_loo: train sentence -> own sentence removed from its cluster;
                                          hedge -> its closest member removed from every cluster)
    diagnostics/bertbank_report.json     cluster-selection evidence, hedge analysis, sanity numbers
    diagnostics/bertbank_{crack,hotspot}.png   dendrogram + ordered BERTScore heat-map

Hidden-cause recovery (documented in the report, key 'cluster_selection'):
  Pure BERTScore silhouette is maximal at k=2 for both labels and decreases monotonically: it only isolates
  the lexically most distinct family (G07 impact / G03 bypass diode) and leaves scene types mixed, so it is
  not used alone. Instead we exploit how the data were evidently produced (each anomaly's reason is drawn
  from the reference set of its cause):
    1. provenance blocks: connected components of the sentence <-> train-group occurrence graph (per label).
       Sentences of one cause drawn in two groups would overlap; disjoint blocks are tested for merging with
       the probability that random draws from a merged reference set avoid the other block entirely.
    2. inside each block, candidate splits come from BERTScore dendrograms (average/complete/weighted linkage,
       k=2..4, plus a semantic medoid-polish of each cut), so candidates are frequency-blind;
    3. a split is accepted only if it is strongly supported by the uniform-reference multinomial model of the
       observed sentence counts (dBIC < -bic_margin) AND is significant against a permutation null in which
       the counts are shuffled across the block's sentences (p < alpha; candidates do not depend on counts,
       so the null is exact for the search);
    4. an accepted split is refined by single-sentence moves that lower the BIC while the moved sentence stays
       semantically admissible (silhouette >= -sil_tol), i.e. counts only arbitrate ambiguous sentences.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import os
import re
import time

import numpy as np

import common
import reasonbank as rb

REPORT = common.DIAG / "bertbank_report.json"
HEDGE_CACHE = common.CACHE / "bertscore_hedges.npz"
ANOM = rb.ANOMALY_LABELS

# default knobs (override in configs/v1.yaml under  stage0: {bertbank: {...}}  -- optional keys)
DEFAULTS = dict(bic_margin=10.0, alpha=0.01, n_perm=2000, max_k_block=4, min_sent=2, sil_tol=0.03,
                hedge_reps=4, perm_seed=2026, simplex_step=0.05)


def knobs() -> dict:
    k = dict(DEFAULTS)
    k.update((common.cfg().get("stage0") or {}).get("bertbank") or {})
    return k


# ============================================================================= 1. collect sentences
def collect_sentences() -> dict:
    """All distinct stripped train reasons (+ provenance) ordered crack-first, frequency-desc."""
    gt, grp = common.load_gt(), common.groups()
    info: dict = {}
    n_blank = n_ws = 0
    for key, objs in gt.items():
        _, mod, stem = common.parse_key(key)
        other = "IR" if mod == "EO" else "EO"
        p_objs = gt.get(common.key_of("train", other, stem), [])
        paired_anom = any(o["label"] == common.ANOM[other] for o in p_objs)
        panels = [common.poly_area(o["points"]) for o in objs if o["label"] == "solar_panel"]
        panel_med = float(np.median(panels)) if panels else float("nan")
        for o in objs:
            if o["label"] not in ANOM:
                continue
            raw = o.get("reason") or ""
            r = raw.strip()
            if not r:
                n_blank += 1
                continue
            n_ws += raw != r
            d = info.setdefault(r, {"labels": collections.Counter(), "freq": 0, "groups": collections.Counter(),
                                    "mods": collections.Counter(), "paired_anom": 0, "keys": set(),
                                    "aspect": [], "rel_area": []})
            d["labels"][o["label"]] += 1
            d["freq"] += 1
            d["groups"][grp[stem]] += 1
            d["mods"][mod] += 1
            d["paired_anom"] += int(paired_anom)
            d["keys"].add(key)
            q = np.asarray(o["points"], dtype=np.float64)
            w, h = np.ptp(q[:, 0]), np.ptp(q[:, 1])
            d["aspect"].append(float(max(w, h) / max(1.0, min(w, h))))
            if panel_med == panel_med and panel_med > 0:
                d["rel_area"].append(common.poly_area(q) / panel_med)
    multi = [r for r, d in info.items() if len(d["labels"]) > 1]
    if multi:
        print(f"WARNING: {len(multi)} sentences used with both labels; majority label is used")
    sents = sorted(info, key=lambda r: (ANOM.index(info[r]["labels"].most_common(1)[0][0]),
                                        -info[r]["freq"], r))
    rows = []
    for r in sents:
        d = info[r]
        rows.append({"sentence": r, "label": d["labels"].most_common(1)[0][0], "freq": d["freq"],
                     "groups": dict(d["groups"].most_common()), "mods": dict(d["mods"]),
                     "paired_anom_frac": d["paired_anom"] / d["freq"], "n_images": len(d["keys"]),
                     "aspect_med": float(np.median(d["aspect"])),
                     "rel_area_med": float(np.median(d["rel_area"])) if d["rel_area"] else None})
    # image-level co-occurrence of different sentences (evidence only; reported)
    si = {r: i for i, r in enumerate(sents)}
    cooc = collections.Counter()
    for key, objs in gt.items():
        ids = sorted({si[(o.get("reason") or "").strip()] for o in objs
                      if o["label"] in ANOM and (o.get("reason") or "").strip()})
        for a, b in itertools.combinations(ids, 2):
            cooc[(a, b)] += 1
    return {"rows": rows, "sentences": sents, "labels": [x["label"] for x in rows],
            "freq": np.array([x["freq"] for x in rows], dtype=np.int64), "n_blank": n_blank,
            "n_whitespace_variants": n_ws, "cooc": cooc,
            "n_instances": {lab: int(sum(x["freq"] for x in rows if x["label"] == lab)) for lab in ANOM}}


# ============================================================================= 2. BERTScore matrix
def bertscore_129(col: dict, force: bool) -> np.ndarray:
    sents = col["sentences"]
    if rb.BS129_NPZ.exists() and not force:
        z = np.load(rb.BS129_NPZ, allow_pickle=False)
        if [str(s) for s in z["sentences"]] == sents:
            print(f"reuse {rb.BS129_NPZ}")
            return z["F"].astype(np.float64)
        print("cached matrix is for a different sentence list -> recompute")
    with common.timed("stage0_bertbank.matrix129"):
        F = rb.bertscore_matrix(sents, sents)
    np.savez_compressed(rb.BS129_NPZ, sentences=np.array(sents), labels=np.array(col["labels"]),
                        freq=col["freq"], F=F.astype(np.float32),
                        setting=np.array(repr(rb.PLATFORM_BS)))
    return F


# ============================================================================= 3. hidden-cause recovery
def _parts(lab: np.ndarray) -> list:
    return [np.flatnonzero(lab == u) for u in np.unique(lab)]


def _ll_uniform(parts, f) -> float:
    """Log-likelihood (up to a partition-independent constant) of the sentence counts under the
    uniform-reference model P(sentence s) = (n_c / N) * 1/|c| for s in cause c."""
    N = f.sum()
    return float(sum(f[p].sum() * np.log(f[p].sum() / (N * len(p))) for p in parts if f[p].sum() > 0))


def _dbic(parts, f) -> float:
    """BIC(partition) - BIC(single cause); K-1 extra prior parameters."""
    whole = [np.arange(len(f))]
    return -2.0 * (_ll_uniform(parts, f) - _ll_uniform(whole, f)) + (len(parts) - 1) * np.log(f.sum())


def _canon(lab) -> tuple:
    """Canonical relabelling (first occurrence order) so identical partitions compare equal."""
    m, out = {}, []
    for x in lab:
        m.setdefault(int(x), len(m))
        out.append(m[int(x)])
    return tuple(out)


def _polish(lab: np.ndarray, sim: np.ndarray, iters: int = 50) -> np.ndarray:
    """Semantic medoid-style polish: move each sentence to the cluster with the highest mean BERTScore
    to its (other) members, until stable. Frequency-blind."""
    lab = lab.copy()
    for _ in range(iters):
        changed = False
        for i in range(len(lab)):
            if (lab == lab[i]).sum() <= 1:
                continue
            sc = {}
            for u in np.unique(lab):
                m = lab == u
                m[i] = False
                if m.any():
                    sc[int(u)] = float(sim[i, m].mean())
            ub = max(sc, key=sc.get)
            if ub != lab[i] and sc[ub] > sc[int(lab[i])] + 1e-12:
                lab[i] = ub
                changed = True
        if not changed:
            break
    return lab


def _silhouette_i(i: int, lab: np.ndarray, D: np.ndarray) -> float:
    own = lab == lab[i]
    own[i] = False
    if not own.any():
        return 0.0
    a = D[i, own].mean()
    b = min(D[i, lab == u].mean() for u in np.unique(lab) if u != lab[i])
    return float((b - a) / max(a, b)) if max(a, b) > 0 else 0.0


def _candidate_partitions(D: np.ndarray, sim: np.ndarray, kmax: int, min_sent: int) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(D)
    out = {}
    for meth in ("average", "complete", "weighted"):
        Z = linkage(squareform(D, checks=False), method=meth)
        for k in range(2, min(kmax, n - 1) + 1):
            raw = fcluster(Z, k, "maxclust") - 1
            if len(np.unique(raw)) < k:
                continue
            for tag, lab in (("cut", raw), ("polish", _polish(raw, sim))):
                if min(np.bincount(lab)[np.unique(lab)]) < min_sent or len(np.unique(lab)) < 2:
                    continue
                out.setdefault(_canon(lab), f"{meth}-k{k}-{tag}")
    return out


def _local_search(lab, f, D, min_sent, sil_tol, max_moves=200):
    """Greedy single-sentence moves lowering dBIC; the moved sentence must keep silhouette >= -sil_tol."""
    lab = lab.copy()
    moves = []
    for _ in range(max_moves):
        cur = _dbic(_parts(lab), f)
        best = None
        for i in range(len(lab)):
            if (lab == lab[i]).sum() <= min_sent:
                continue
            for u in np.unique(lab):
                if u == lab[i]:
                    continue
                new = lab.copy()
                new[i] = u
                d = _dbic(_parts(new), f)
                if d < cur - 1e-9 and _silhouette_i(i, new, D) >= -sil_tol and (best is None or d < best[0]):
                    best = (d, i, int(u))
        if best is None:
            break
        d, i, u = best
        moves.append({"sentence_local_idx": int(i), "from": int(lab[i]), "to": u, "dbic_after": round(d, 3)})
        lab[i] = u
    return lab, moves


def _blocks(idx: list, rows: list) -> list:
    """Connected components of the bipartite sentence <-> train-group occurrence graph."""
    par = {i: i for i in idx}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    by_group = collections.defaultdict(list)
    for i in idx:
        for g in rows[i]["groups"]:
            by_group[g].append(i)
    for members in by_group.values():
        for j in members[1:]:
            par[find(j)] = find(members[0])
    comp = collections.defaultdict(list)
    for i in idx:
        comp[find(i)].append(i)
    return sorted(comp.values(), key=lambda m: -sum(rows[i]["freq"] for i in m))


def recover_causes(col: dict, F: np.ndarray, kn: dict) -> tuple[list, dict]:
    """-> (cluster id per sentence, evidence dict)."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    rows, freq = col["rows"], col["freq"].astype(np.float64)
    kw = _approx_group_fn()
    assign = [None] * len(rows)
    evidence = {}
    rng = np.random.default_rng(kn["perm_seed"])
    for label in ANOM:
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        Dl = np.clip(1.0 - F[np.ix_(idx, idx)], 0.0, None)
        Dl = (Dl + Dl.T) / 2
        np.fill_diagonal(Dl, 0.0)
        ev = {"n_sentences": len(idx), "n_instances": int(freq[idx].sum())}
        # --- (0) pure-BERTScore silhouette scan (reported; not the decision rule)
        Z = linkage(squareform(Dl, checks=False), "average")
        scan = []
        for k in range(2, 11):
            lab = fcluster(Z, k, "maxclust")
            if len(np.unique(lab)) < k:
                continue
            scan.append({"k": k, "silhouette": round(float(silhouette_score(Dl, lab, metric="precomputed")), 4),
                         "sizes_sent": sorted(np.bincount(lab)[1:].tolist(), reverse=True)})
        ev["silhouette_scan_bertscore_only"] = scan
        ev["silhouette_argmax_k"] = max(scan, key=lambda d: d["silhouette"])["k"]
        # --- (1) provenance blocks
        blocks = _blocks(idx, rows)
        ev["blocks"] = []
        final_groups = []           # list of lists of global sentence indices
        for bl in blocks:
            loc = [idx.index(i) for i in bl]
            Db = Dl[np.ix_(loc, loc)]
            Sb = F[np.ix_(bl, bl)]
            fb = freq[bl]
            groups = collections.Counter()
            for i in bl:
                groups.update(rows[i]["groups"])
            bev = {"groups": dict(groups), "n_sentences": len(bl), "n_instances": int(fb.sum()),
                   "decision": "keep (single cause)"}
            cands = _candidate_partitions(Db, Sb, kn["max_k_block"], kn["min_sent"]) if len(bl) >= 2 * kn["min_sent"] else {}
            if cands:
                labs = {c: np.array(c) for c in cands}
                scored = sorted(((_dbic(_parts(l), fb), c) for c, l in labs.items()), key=lambda t: t[0])
                best_dbic, best_c = scored[0]
                parts_all = [_parts(l) for l in labs.values()]
                null = np.empty(kn["n_perm"])
                for t in range(kn["n_perm"]):
                    fp = rng.permutation(fb)
                    null[t] = min(_dbic(p, fp) for p in parts_all)
                pval = float((1 + (null <= best_dbic).sum()) / (1 + len(null)))
                bev.update({"n_candidates": len(cands), "best_candidate": cands[best_c],
                            "best_dbic": round(best_dbic, 3), "perm_p": round(pval, 5),
                            "null_dbic_q01": round(float(np.quantile(null, 0.01)), 3),
                            "top_candidates": [{"name": cands[c], "dbic": round(d, 3),
                                                "sizes_inst": [int(fb[p].sum()) for p in _parts(labs[c])]}
                                               for d, c in scored[:5]]})
                if best_dbic < -kn["bic_margin"] and pval < kn["alpha"]:
                    lab, moves = _local_search(labs[best_c], fb, Db, kn["min_sent"], kn["sil_tol"])
                    for mv in moves:
                        mv["sentence"] = rows[bl[mv.pop("sentence_local_idx")]]["sentence"]
                    bev.update({"decision": f"split into {len(np.unique(lab))}", "local_search_moves": moves,
                                "final_dbic": round(_dbic(_parts(lab), fb), 3),
                                "final_silhouette": round(float(silhouette_score(Db, lab, metric="precomputed")), 4)})
                    for p in _parts(lab):
                        final_groups.append([bl[j] for j in p])
                    ev["blocks"].append(bev)
                    continue
            final_groups.append(list(bl))
            ev["blocks"].append(bev)
        # --- (2) block merge test: P(draws of B avoid all sentences of A | A and B share one reference set)
        merge = []
        for a, b in itertools.combinations(range(len(blocks)), 2):
            A, B = blocks[a], blocks[b]
            nA, nB = len(A), len(B)
            lp = min(freq[B].sum() * np.log10(nB / (nA + nB)), freq[A].sum() * np.log10(nA / (nA + nB)))
            merge.append({"blocks": [a, b], "log10_p_disjoint_if_merged": round(float(lp), 2)})
        ev["block_merge_test"] = merge
        # --- (3) final clusters: ids by descending instance count
        final_groups.sort(key=lambda g: (-freq[g].sum(), min(g)))
        lab_final = np.zeros(len(idx), dtype=int)
        for c, g in enumerate(final_groups):
            for i in g:
                assign[i] = f"{label}_{c}"
                lab_final[idx.index(i)] = c
        ev["k"] = len(final_groups)
        ev["final_silhouette_bertscore"] = round(float(silhouette_score(Dl, lab_final, metric="precomputed")), 4)
        # --- (4) sanity vs the official baseline keyword groups and train groups (instance level)
        kw_inst, cl_inst, grp_inst, cl_inst_g = [], [], [], []
        contingency = collections.defaultdict(collections.Counter)
        for i in idx:
            g_kw = kw(label, rows[i]["sentence"])
            kw_inst += [g_kw] * rows[i]["freq"]
            cl_inst += [assign[i]] * rows[i]["freq"]
            contingency[assign[i]][g_kw] += rows[i]["freq"]
            for g, n in rows[i]["groups"].items():
                grp_inst += [g] * n
                cl_inst_g += [assign[i]] * n
        ev["ari_vs_keyword_groups_inst"] = round(float(adjusted_rand_score(kw_inst, cl_inst)), 4)
        ev["ari_vs_train_groups_inst"] = round(float(adjusted_rand_score(grp_inst, cl_inst_g)), 4)
        ev["contingency_vs_keyword_groups"] = {c: dict(v) for c, v in sorted(contingency.items())}
        evidence[label] = ev
    return assign, evidence


def _approx_group_fn():
    """The official baseline's keyword rule (reason/common.py approx_group), loaded without polluting
    sys.modules (its module name 'common' would shadow ours)."""
    import importlib.util
    p = common.BASELINE / "reason" / "common.py"
    spec = importlib.util.spec_from_file_location("official_baseline_reason_common", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return lambda label, reason: mod.approx_group(label, reason).split("/", 1)[1]


# ============================================================================= 4. cluster summaries
def summarize_clusters(col, F, assign) -> tuple[list, dict]:
    rows, freq = col["rows"], col["freq"].astype(np.float64)
    cids = sorted(set(assign), key=lambda c: (ANOM.index(c.rsplit("_", 1)[0]), int(c.rsplit("_", 1)[1])))
    clusters = {}
    for c in cids:
        mem = [i for i, a in enumerate(assign) if a == c]
        label = rows[mem[0]]["label"]
        n_label = sum(r["freq"] for r in rows if r["label"] == label)
        w = freq[mem]
        sub = F[np.ix_(mem, mem)]
        # frequency-weighted mean BS to the OTHER members (self excluded)
        wm = np.array([(np.dot(sub[j], w) - w[j] * sub[j, j]) / max(1e-9, w.sum() - w[j]) for j in range(len(mem))])
        loo_max = np.array([np.max(np.delete(sub[j], j)) if len(mem) > 1 else 0.0 for j in range(len(mem))])
        order = sorted(range(len(mem)), key=lambda j: (-w[j], rows[mem[j]]["sentence"]))
        groups = collections.Counter()
        pa = asp = ra = 0.0
        ra_n = 0
        for i in mem:
            groups.update(rows[i]["groups"])
            pa += rows[i]["paired_anom_frac"] * rows[i]["freq"]
            asp += rows[i]["aspect_med"] * rows[i]["freq"]
            if rows[i]["rel_area_med"] is not None:
                ra += rows[i]["rel_area_med"] * rows[i]["freq"]
                ra_n += rows[i]["freq"]
        singletons = sum(1 for i in mem if rows[i]["freq"] == 1)
        clusters[c] = {
            "label": label,
            "members": [rows[mem[j]]["sentence"] for j in order],
            "counts": [int(w[j]) for j in order],
            "n_sentences": len(mem), "n_instances": int(w.sum()), "prior": float(w.sum() / n_label),
            "medoid": rows[mem[int(np.argmax(wm))]]["sentence"],
            "medoid_weighted_mean_bs": float(wm.max()),
            "robust_best": rows[mem[int(np.argmax(loo_max))]]["sentence"],
            "robust_best_loo_max_bs": float(loo_max.max()),
            "most_frequent": rows[mem[order[0]]]["sentence"],
            "intra_mean_bs": float(sub[~np.eye(len(mem), dtype=bool)].mean()) if len(mem) > 1 else 1.0,
            "groups": dict(groups.most_common()),
            "paired_anomaly_frac": pa / w.sum(), "aspect_med_wmean": asp / w.sum(),
            "rel_area_med_wmean": (ra / ra_n) if ra_n else None,
            # Good-Turing estimate of the probability mass of references never seen in train
            "good_turing_unseen_mass": singletons / w.sum(),
        }
    return cids, clusters


# ============================================================================= 5. hedge synthesis
_LEAD = re.compile(r"^(初步研判|初步判斷|初步歸因於|研判為|研判|推測為|推測係|推測|判斷為|判斷|疑似|疑為|疑因|疑|可能為|可能係|可能)")


def _body(s: str) -> str:
    return s.strip().rstrip("。．.").strip()


def _clauses(s: str) -> list:
    return [c.strip() for c in re.split(r"[，；,;]", _body(s)) if c.strip()]


def _core(s: str) -> str:
    c = _clauses(s)[0] if _clauses(s) else _body(s)
    c2 = _LEAD.sub("", c).strip()
    return c2 or c


def synthesize_hedges(col, cids, clusters, F, S_train, kn) -> list:
    """-> list of (sentence, label, src). Built from member phrases of confusable cluster pairs/sets."""
    sents, rows = col["sentences"], col["rows"]
    si = {s: i for i, s in enumerate(sents)}
    ci = {c: k for k, c in enumerate(cids)}
    out = {}

    def wmean(s, c):
        """Frequency-weighted mean BS of member s to the other members of cluster c."""
        mem, cnt = clusters[c]["members"], np.asarray(clusters[c]["counts"], dtype=np.float64)
        row = F[si[s], [si[m] for m in mem]]
        j = mem.index(s)
        return float((row @ cnt - cnt[j] * row[j]) / max(1e-9, cnt.sum() - cnt[j]))

    def add(s, label, src):
        s = s.strip()
        if s and s not in si and s not in out and len(s) <= 200:
            out[s] = (label, src)

    R = kn["hedge_reps"]
    for label in ANOM:
        lc = [c for c in cids if clusters[c]["label"] == label]

        def reps(a, b):
            """Members of a: half medoid-like (weighted mean BS), half bridges (highest S to cluster b)."""
            mem = clusters[a]["members"]
            rank_med = sorted(mem, key=lambda s: -wmean(s, a))
            rank_bridge = sorted(mem, key=lambda s: -S_train[si[s], ci[b]])
            out_r = []
            for s in itertools.chain(*itertools.zip_longest(rank_med[:R], rank_bridge[:R])):
                if s is not None and s not in out_r:
                    out_r.append(s)
            return out_r[:R]

        # shortened variants: every clause / clause prefix of every member of this label
        for i, r in enumerate(rows):
            if r["label"] != label:
                continue
            cl = _clauses(r["sentence"])
            for j, c in enumerate(cl):
                add(c + "。", label, f"clause:{i}:{j}")
            if len(cl) > 2:
                add("，".join(cl[:2]) + "。", label, f"prefix2:{i}")
        # pairwise hedges
        for a, b in itertools.permutations(lc, 2):
            ra, rb_ = reps(a, b), reps(b, a)
            for x, y in itertools.product(ra, rb_):
                for conn in ("，", "；", "，或"):
                    add(_body(x) + conn + _body(y) + "。", label, f"concat:{a}+{b}")
                cx, cy = _clauses(x), _clauses(y)
                for p, q in itertools.product(cx, cy):
                    add(p + "，" + q + "。", label, f"clausemix:{a}+{b}")
                ka, kb = _core(x), _core(y)
                add(f"可能為{ka}或{kb}。", label, f"tmpl_or:{a}+{b}")
                add(f"推測為{ka}，亦可能是{kb}。", label, f"tmpl_maybe:{a}+{b}")
                add(f"{ka}，或{kb}所致。", label, f"tmpl_due:{a}+{b}")
        # all-cluster hedges (label level): medoids / cores of every cluster, in prior order
        lc_sorted = sorted(lc, key=lambda c: -clusters[c]["prior"])
        for perm in itertools.permutations(lc_sorted):
            meds = [clusters[c]["medoid"] for c in perm]
            add("，".join(_body(m) for m in meds) + "。", label, "concat_all")
            cores = [_core(m) for m in meds]
            add("可能為" + "、".join(cores[:-1]) + "或" + cores[-1] + "。", label, "tmpl_or_all")
            if len(perm) > 3 and perm[0] != lc_sorted[0]:
                break                                   # cap permutations for 4+ clusters
    return [(s, l, src) for s, (l, src) in out.items()]


def hedge_bertscore(hedges: list, sents: list, force: bool) -> np.ndarray:
    """BS[h, j] for the raw hedge pool, cached by sentence text."""
    texts = [h[0] for h in hedges]
    cached = {}
    if HEDGE_CACHE.exists() and not force:
        z = np.load(HEDGE_CACHE, allow_pickle=False)
        if [str(s) for s in z["refs"]] == sents:
            cached = {str(t): z["BS"][k] for k, t in enumerate(z["texts"])}
    todo = [t for t in texts if t not in cached]
    if todo:
        with common.timed(f"stage0_bertbank.hedge_bs[{len(todo)}x{len(sents)}]"):
            M = rb.bertscore_matrix(todo, sents)
        for t, row in zip(todo, M):
            cached[t] = row.astype(np.float32)
        allt = sorted(cached)
        np.savez_compressed(HEDGE_CACHE, texts=np.array(allt), refs=np.array(sents),
                            BS=np.stack([cached[t] for t in allt]).astype(np.float32))
    else:
        print(f"reuse {HEDGE_CACHE} for {len(texts)} hedges")
    return np.stack([cached[t] for t in texts]).astype(np.float64)


def cluster_max(BS_rows: np.ndarray, assign: list, cids: list, exclude_self_rows: list | None = None,
                drop_closest: bool = False):
    """S[y, c] = max_{m in c} BS[y, m].

    Leave-one-out variants (S_loo, "what y would score if its nearest hidden reference did not exist"):
      exclude_self_rows[y] = sentence index of y (or -1): train sentences, drop y itself from its own cluster;
      drop_closest=True: synthesized hedges, drop in EVERY cluster the member closest to y (= second-best
        member). A hedge is a splice of member phrases, so its max over a cluster is dominated by the member it
        was built from; without this the hedge S_loo equalled S and robust MBR over-rated hedges.
    A cluster left without members under LOO scores 0 (no evidence)."""
    S = np.full((BS_rows.shape[0], len(cids)), -np.inf)
    a = np.array(assign)
    for k, c in enumerate(cids):
        m = np.flatnonzero(a == c)
        sub = BS_rows[:, m].copy()
        if exclude_self_rows is not None:
            for y, j in enumerate(exclude_self_rows):
                if j >= 0 and j in m:
                    sub[y, list(m).index(j)] = -np.inf
        if drop_closest:
            if sub.shape[1] > 1:
                S[:, k] = np.sort(sub, axis=1)[:, -2]
            continue                                    # single member -> stays -inf -> 0
        S[:, k] = sub.max(axis=1)
    S[~np.isfinite(S)] = 0.0       # single-member cluster under LOO -> no evidence
    return S


def simplex_grid(K: int, step: float) -> np.ndarray:
    n = int(round(1 / step))
    pts = [c for c in itertools.product(range(n + 1), repeat=K - 1) if sum(c) <= n]
    return np.array([list(c) + [n - sum(c)] for c in pts], dtype=np.float64) / n


def select_hedges(cand_label, cand_kind, S, S_loo, cids, clusters, kn) -> np.ndarray:
    """Keep a hedge iff it is the MBR argmax (under S or S_loo) for at least one probability vector on a
    simplex grid over its label's clusters (dominated / never-optimal hedges are dropped)."""
    keep = np.array([k == "train" for k in cand_kind])
    for label in ANOM:
        cols = [k for k, c in enumerate(cids) if clusters[c]["label"] == label]
        rows = np.flatnonzero(np.array(cand_label) == label)
        P = simplex_grid(len(cols), kn["simplex_step"])
        for M in (S, S_loo):
            E = M[np.ix_(rows, cols)] @ P.T            # (n_rows, n_grid)
            win = rows[np.unique(E.argmax(axis=0))]
            keep[win] = True
    return keep


# ============================================================================= 6. sanity numbers
def _f1text_from_means(m: dict) -> dict:
    vals = np.array(list(m.values()), dtype=np.float64)
    if len(vals) == 0 or (vals <= 0).any():
        return {"raw": 0.0, "F1_TEXT": 0.0, "means": m, "cliff": True}
    raw = float(len(vals) / np.sum(1.0 / vals))
    return {"raw": raw, "F1_TEXT": float(min(max((raw - 0.30) / 0.40, 0.0), 1.0)), "means": m, "cliff": False}


def sanity_numbers(cands, cand_label, cand_kind, S, S_loo, cids, clusters) -> dict:
    out = {"assumption": "hidden refs of cause c == train sentences clustered into c (S); S_loo excludes the "
                         "emitted sentence itself from the refs (pessimistic). Localization assumed perfect "
                         "(every anomaly GT matched); numbers isolate the text term."}
    cl = np.array(cand_label)
    kind = np.array(cand_kind)
    for tag, M in (("S", S), ("S_loo", S_loo)):
        res = {}
        best_const, uni_pick, prior_pick = {}, {}, {}
        for label in ANOM:
            cols = [k for k, c in enumerate(cids) if clusters[c]["label"] == label]
            pri = np.array([clusters[cids[k]]["prior"] for k in cols])
            per_lab = {}
            for pool in ("train", "all"):
                rows = np.flatnonzero((cl == label) & ((kind == "train") if pool == "train" else True))
                sub = M[np.ix_(rows, cols)]
                exp_prior = sub @ pri
                exp_unif = sub.mean(axis=1)
                with np.errstate(divide="ignore"):
                    harm = np.where((sub > 0).all(axis=1), len(cols) / np.sum(1.0 / np.where(sub > 0, sub, 1), axis=1), 0.0)
                ip, iu, ih = int(exp_prior.argmax()), int(exp_unif.argmax()), int(harm.argmax())
                per_lab[pool] = {
                    "best_by_prior": {"sentence": cands[rows[ip]], "expected_s": float(exp_prior[ip]),
                                      "per_cause": dict(zip([cids[k] for k in cols], sub[ip].round(4).tolist()))},
                    "best_uniform_mbr": {"sentence": cands[rows[iu]], "mean_s": float(exp_unif[iu]),
                                         "per_cause": dict(zip([cids[k] for k in cols], sub[iu].round(4).tolist()))},
                    "best_by_harmonic": {"sentence": cands[rows[ih]], "label_harmonic": float(harm[ih]),
                                         "per_cause": dict(zip([cids[k] for k in cols], sub[ih].round(4).tolist()))},
                }
                best_const[(label, pool)] = sub[ih]
                uni_pick[(label, pool)] = sub[iu]
                prior_pick[(label, pool)] = sub[ip]
            # medoid of every cluster emitted for the whole label
            med = {}
            for k in cols:
                r = cands.index(clusters[cids[k]]["medoid"])
                v = M[r, cols]
                med[cids[k]] = {"sentence": clusters[cids[k]]["medoid"], "expected_s_under_prior": float(v @ pri),
                                "per_cause": dict(zip([cids[j] for j in cols], v.round(4).tolist()))}
            per_lab["always_emit_medoid"] = med
            res[label] = per_lab
        # global F1_TEXT of "one constant sentence per label" strategies (harmonic over ALL causes)
        glob = {}
        for pool in ("train", "all"):
            for name, picks in (("best_harmonic_constant", best_const), ("uniform_probs_mbr", uni_pick),
                                ("best_prior_constant", prior_pick)):
                m = {}
                for label in ANOM:
                    cols = [cids[k] for k, c in enumerate(cids) if clusters[c]["label"] == label]
                    m.update({c: float(v) for c, v in zip(cols, picks[(label, pool)])})
                glob[f"{name}[{pool}]"] = _f1text_from_means(m)
        res["global_constant_strategies"] = glob
        # calibrated-classifier curve: with prob. a the classifier peaks on the true cause, otherwise on a
        # uniformly chosen wrong cause; the peak carries mass a, the rest is spread uniformly (a=1/K -> uniform).
        # m_c = a * S[MBR(peak=c), c] + (1-a)/(K-1) * sum_{w!=c} S[MBR(peak=w), c]
        curve = {}
        for pool in ("train", "all"):
            pts = []
            for a in (None, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
                m = {}
                for label in ANOM:
                    cols = [k for k, c in enumerate(cids) if clusters[c]["label"] == label]
                    K = len(cols)
                    rows = np.flatnonzero((cl == label) & ((kind == "train") if pool == "train" else True))
                    sub = M[np.ix_(rows, cols)]
                    aa = 1.0 / K if a is None else max(a, 1.0 / K)
                    pick = []
                    for w in range(K):                  # MBR decision when the classifier peaks on w
                        p = np.full(K, (1 - aa) / (K - 1)) if K > 1 else np.ones(1)
                        p[w] = aa
                        pick.append(int((sub @ p).argmax()))
                    for t in range(K):
                        wrong = [sub[pick[w], t] for w in range(K) if w != t]
                        m[cids[cols[t]]] = float(aa * sub[pick[t], t] + (1 - aa) * (np.mean(wrong) if wrong else 0))
                r = _f1text_from_means(m)
                pts.append({"accuracy": "uniform(1/K)" if a is None else a, "raw": round(r["raw"], 4),
                            "F1_TEXT": round(r["F1_TEXT"], 4), "min_cause_mean": round(min(m.values()), 4),
                            "argmin_cause": min(m, key=m.get)})
            curve[pool] = pts
        res["calibrated_classifier_curve"] = curve
        out[tag] = res
    return out


# ============================================================================= 7. plots
def plot_label(label, col, F, assign, evidence, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    idx = [i for i, r in enumerate(col["rows"]) if r["label"] == label]
    D = np.clip(1 - F[np.ix_(idx, idx)], 0, None)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform((D + D.T) / 2, checks=False), "average")
    names = [f"{i}|{next(iter(col['rows'][i]['groups']))}|{assign[i].split('_')[1]}|n{col['rows'][i]['freq']}"
             for i in idx]
    fig, ax = plt.subplots(1, 2, figsize=(22, max(8, len(idx) * 0.18)))
    dn = dendrogram(Z, labels=names, orientation="left", ax=ax[0], leaf_font_size=7)
    ax[0].set_title(f"{label}: average linkage on 1-BERTScore (leaf: idx|group|cluster|freq)")
    order = sorted(range(len(idx)), key=lambda j: (assign[idx[j]], -col["rows"][idx[j]]["freq"]))
    im = ax[1].imshow(F[np.ix_([idx[j] for j in order], [idx[j] for j in order])], cmap="viridis", vmin=0, vmax=1)
    ax[1].set_title(f"{label}: BERTScore F1 ordered by final cluster (k={evidence[label]['k']})")
    ticks = [f"{assign[idx[j]]}" for j in order]
    ax[1].set_yticks(range(len(order)))
    ax[1].set_yticklabels(ticks, fontsize=6)
    fig.colorbar(im, ax=ax[1], fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild bank (clusters/hedges/S) even if present")
    ap.add_argument("--force-matrix", action="store_true", help="recompute the 129x129 BERTScore matrix")
    ap.add_argument("--force-hedges", action="store_true", help="recompute hedge BERTScores (ignore cache)")
    args = ap.parse_args()
    kn = knobs()
    if rb.BANK_JSON.exists() and rb.BANK_NPZ.exists() and REPORT.exists() and not (
            args.force or args.force_matrix or args.force_hedges):
        print(f"{rb.BANK_JSON} exists - nothing to do (use --force)")
        return
    t0 = time.time()
    common.seed_everything(common.cfg().get("seed", 2026))

    with common.timed("stage0_bertbank.collect"):
        col = collect_sentences()
    print(f"{len(col['sentences'])} distinct reasons; instances {col['n_instances']}; blank {col['n_blank']}")
    F = bertscore_129(col, args.force_matrix)
    asym = float(np.abs(F - F.T).max())
    print(f"F: diag [{F.diagonal().min():.6f}, {F.diagonal().max():.6f}]  max|F-F^T|={asym:.2e}")

    with common.timed("stage0_bertbank.recover_causes"):
        assign, evidence = recover_causes(col, F, kn)
    cids, clusters = summarize_clusters(col, F, assign)
    for c in cids:
        d = clusters[c]
        print(f"  {c:10s} sent={d['n_sentences']:2d} inst={d['n_instances']:3d} prior={d['prior']:.3f} "
              f"groups={d['groups']} medoid={d['medoid']}")

    # S over the 129 train sentences
    sents = col["sentences"]
    S_train = cluster_max(F, assign, cids)
    S_train_loo = cluster_max(F, assign, cids, exclude_self_rows=list(range(len(sents))))

    with common.timed("stage0_bertbank.hedges"):
        hedges = synthesize_hedges(col, cids, clusters, F, S_train, kn)
        print(f"synthesized {len(hedges)} raw hedges")
        BS_h = hedge_bertscore(hedges, sents, args.force_hedges)
    S_h = cluster_max(BS_h, assign, cids)
    S_h_loo = cluster_max(BS_h, assign, cids, drop_closest=True)   # hedge LOO: drop nearest member per cluster

    cands = list(sents) + [h[0] for h in hedges]
    cand_label = list(col["labels"]) + [h[1] for h in hedges]
    cand_kind = ["train"] * len(sents) + ["hedge"] * len(hedges)
    cand_src = [f"train:{c}" for c in assign] + [h[2] for h in hedges]
    BS_all = np.vstack([F, BS_h])
    S_all = np.vstack([S_train, S_h])
    S_loo_all = np.vstack([S_train_loo, S_h_loo])
    keep = select_hedges(cand_label, cand_kind, S_all, S_loo_all, cids, clusters, kn)
    print(f"kept {int(keep.sum()) - len(sents)} / {len(hedges)} hedges (MBR-optimal somewhere on the simplex)")

    # hedge analysis per confusable pair: best 50/50 expected score with/without hedges
    pair_rep = []
    ci = {c: k for k, c in enumerate(cids)}
    for label in ANOM:
        lc = [c for c in cids if clusters[c]["label"] == label]
        for a, b in itertools.combinations(lc, 2):
            rows_t = [i for i in range(len(cands)) if cand_label[i] == label and cand_kind[i] == "train"]
            rows_a = [i for i in range(len(cands)) if cand_label[i] == label and keep[i]]
            def best(rows, M):
                v = (M[rows, ci[a]] + M[rows, ci[b]]) / 2
                j = int(np.argmax(v))
                return {"sentence": cands[rows[j]], "kind": cand_kind[rows[j]], "mean_s_50_50": float(v[j]),
                        "s_a": float(M[rows[j], ci[a]]), "s_b": float(M[rows[j], ci[b]])}
            mean_ab = float(F[np.ix_([sents.index(s) for s in clusters[a]["members"]],
                                     [sents.index(s) for s in clusters[b]["members"]])].mean())
            pair_rep.append({"pair": [a, b], "inter_mean_bs": mean_ab,
                             "best_train_only": best(rows_t, S_all), "best_with_hedges": best(rows_a, S_all),
                             "best_train_only_loo": best(rows_t, S_loo_all),
                             "best_with_hedges_loo": best(rows_a, S_loo_all)})
    pair_rep.sort(key=lambda d: -d["inter_mean_bs"])

    kidx = np.flatnonzero(keep)
    cands_k = [cands[i] for i in kidx]
    lab_k = [cand_label[i] for i in kidx]
    kind_k = [cand_kind[i] for i in kidx]
    src_k = [cand_src[i] for i in kidx]
    BS_k, S_k, S_loo_k = BS_all[kidx], S_all[kidx], S_loo_all[kidx]

    with common.timed("stage0_bertbank.sanity"):
        sanity = sanity_numbers(cands_k, lab_k, kind_k, S_k, S_loo_k, cids, clusters)

    # ---------------------------------------------------------------- save bank
    # written via tmp + os.replace: other stages may be reading the bank while it is rebuilt
    tmp_npz = rb.BANK_NPZ.with_name(rb.BANK_NPZ.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz, sentences=np.array(sents), labels=np.array(col["labels"]), freq=col["freq"],
        sent_cluster=np.array(assign), F=F.astype(np.float32), cluster_ids=np.array(cids),
        cluster_label=np.array([clusters[c]["label"] for c in cids]), candidates=np.array(cands_k),
        cand_label=np.array(lab_k), cand_kind=np.array(kind_k), cand_src=np.array(src_k),
        BS=BS_k.astype(np.float32), S=S_k.astype(np.float32), S_loo=S_loo_k.astype(np.float32))
    sel_doc = {
        "rule": "provenance blocks (sentence<->train-group components) -> within-block BERTScore-dendrogram "
                "candidate splits accepted iff dBIC(uniform-reference multinomial) < -bic_margin and permutation "
                "p < alpha -> BIC-driven single-sentence refinement restricted to semantically admissible moves",
        "knobs": kn,
        "why_not_silhouette_alone": "BERTScore-only silhouette is maximal at k=2 for both labels and decreases "
                                    "monotonically; k=2 only isolates G07-impact (crack) / G03-bypass (hotspot) "
                                    "and mixes scene types (see silhouette_scan_bertscore_only).",
        "evidence": evidence,
    }
    tmp_json = rb.BANK_JSON.with_name(rb.BANK_JSON.stem + ".tmp.json")
    common.write_json(tmp_json, {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "bertscore_setting": rb.PLATFORM_BS,
        "loo_rule": {"train": "own sentence excluded from its own cluster",
                     "hedge": "closest member excluded in every cluster (drop_closest)"},
        "n_sentences": len(sents), "n_candidates": len(cands_k), "n_hedges_kept": int(keep.sum()) - len(sents),
        "n_hedges_raw": len(hedges), "cluster_ids": cids,
        "k": {lab: evidence[lab]["k"] for lab in ANOM},
        "clusters": clusters,
        "sentences": [{**r, "cluster": assign[i]} for i, r in enumerate(col["rows"])],
        "candidates": [{"text": c, "label": l, "kind": k, "src": s} for c, l, k, s in zip(cands_k, lab_k, kind_k, src_k)],
        "cluster_selection": sel_doc,
        "matrices": "sentence_bank.npz: BS[cand, sentence], S[cand, cluster]=max over members, S_loo = LOO max "
                    "(train: self excluded; hedge: closest member per cluster excluded)",
    })
    os.replace(tmp_npz, rb.BANK_NPZ)
    os.replace(tmp_json, rb.BANK_JSON)
    rb.reload_bank()
    # ---------------------------------------------------------------- report
    common.write_json(REPORT, {
        "settings": {"bertscore": rb.PLATFORM_BS, "knobs": kn},
        "data": {"n_distinct": len(sents), "n_instances": col["n_instances"], "n_blank_reasons": col["n_blank"],
                 "n_reason_with_outer_whitespace": col["n_whitespace_variants"],
                 "F_asymmetry_max": asym, "F_diag_min": float(F.diagonal().min()),
                 "n_image_cooccurring_sentence_pairs": len(col["cooc"])},
        "cluster_selection": sel_doc,
        "clusters": {c: {k: v for k, v in clusters[c].items() if k not in ("members", "counts")} |
                     {"members_with_counts": [f"{n:3d} {s}" for s, n in zip(clusters[c]["members"], clusters[c]["counts"])]}
                     for c in cids},
        "inter_cluster_mean_bs": {f"{a}|{b}": float(F[np.ix_([sents.index(s) for s in clusters[a]["members"]],
                                                              [sents.index(s) for s in clusters[b]["members"]])].mean())
                                  for a, b in itertools.combinations(cids, 2)
                                  if clusters[a]["label"] == clusters[b]["label"]},
        "hedges": {"n_raw": len(hedges), "n_kept": int(keep.sum()) - len(sents),
                   "kept_by_src": dict(collections.Counter(s.split(":")[0] for s, k in zip(src_k, kind_k) if k == "hedge")),
                   "pairs": pair_rep},
        "sanity": sanity,
        "runtime_sec": round(time.time() - t0, 1),
    })
    for label in ANOM:
        plot_label(label, col, F, assign, evidence, common.DIAG / f"bertbank_{label}.png")

    g = sanity["S"]["global_constant_strategies"]
    summ = {"k": {lab: evidence[lab]["k"] for lab in ANOM},
            "cluster_sizes": {c: [clusters[c]["n_sentences"], clusters[c]["n_instances"]] for c in cids},
            "n_candidates": len(cands_k), "n_hedges_kept": int(keep.sum()) - len(sents),
            "F1_TEXT_uniform_mbr_all": round(g["uniform_probs_mbr[all]"]["F1_TEXT"], 4),
            "F1_TEXT_best_constant_all": round(g["best_harmonic_constant[all]"]["F1_TEXT"], 4),
            "runtime_sec": round(time.time() - t0, 1)}
    common.mark_done("STAGE_0_BERTBANK", summ)
    print(json_dumps(summ))


def json_dumps(o):
    import json
    return json.dumps(o, ensure_ascii=False, indent=1, default=common._json_default)


if __name__ == "__main__":
    main()
