# -*- coding: utf-8 -*-
"""Reason-sentence bank: platform-exact BERTScore, recovered hidden-cause clusters, MBR selection.

Built once by `src/stage0_bertbank.py` (-> cache/sentence_bank.{json,npz}, cache/bertscore_129x129.npz);
used by stages 3/4/5 for local F1_TEXT evaluation and for choosing the emitted `reason`.

Scoring model (kit README §7): for a matched anomaly GT of hidden cause c the platform computes
    s = max_{ref in refs(c)} BERTScore_F1(reason.strip(), ref)          (rescaled, may be negative)
with BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True), idf=False.
The refs are hidden. Working assumption of this bank: refs(c) == the train sentences that we cluster into c.
Under it, S[y, c] = max_{m in members(c)} BS[y, m] is the exact s obtained by emitting candidate y for a GT of
cause c.  S_loo is the pessimistic variant that removes y's nearest reference (= the score y would get if it were
NOT one of the hidden references): for a train sentence its own copy is removed from its cluster, for a synthesized
hedge the closest member of EVERY cluster is removed (a hedge is spliced from member phrases). `blend=lam` scores
with lam*S + (1-lam)*S_loo (lam=1 -> S, lam=0 -> S_loo); stage 4 picks lam on OOF (diagnostics/stage4_report.json).

Public API (other stages code against exactly these names):
    load_bank() -> dict
    clusters_for(label) -> list[str]
    cause_of_reason(reason, label=None) -> str | None
    gt_with_causes(gt) -> dict
    refs_of(cause) -> list[str]
    make_sent_score(robust=False, blend=None) -> callable(reason, cause) -> float
    mbr_select(probs, label, ..., blend=None) -> (sentence, expected_score)
    medoid(cause) -> str
Extras: mbr_table(label), mbr_select_batch(P, label), score_matrix(robust, blend), prior(label),
        bertscore_matrix(cands, refs), get_scorer().
"""
from __future__ import annotations

import copy
import json
import threading
from functools import lru_cache

import numpy as np

import common

BANK_JSON = common.CACHE / "sentence_bank.json"
BANK_NPZ = common.CACHE / "sentence_bank.npz"
BS129_NPZ = common.CACHE / "bertscore_129x129.npz"
ANOMALY_LABELS = ("crack", "hotspot")

# Exactly the platform setting (kit README §7.3). idf=False is the BERTScorer default; written out for clarity.
PLATFORM_BS = dict(model_type="bert-base-chinese", num_layers=8, lang="zh",
                   rescale_with_baseline=True, idf=False)

_SCORER = None
_SCORER_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- live BERTScore
def get_scorer(device: str | None = None, batch_size: int = 128):
    """Lazily constructed, process-wide BERTScorer with the platform setting."""
    global _SCORER
    with _SCORER_LOCK:
        if _SCORER is None:
            import warnings

            import torch
            from bert_score import BERTScorer
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # harmless "non-writable numpy array" warning
                _SCORER = BERTScorer(device=dev, batch_size=batch_size, **PLATFORM_BS)
    return _SCORER


def bertscore_pairs(cands, refs) -> np.ndarray:
    """Rescaled BERTScore F1 of aligned pairs (cands[i] vs refs[i]); candidates are str.strip()'ed like the grader."""
    cands = [str(c).strip() for c in cands]
    refs = [str(r) for r in refs]
    if len(cands) != len(refs):
        raise ValueError("cands/refs length mismatch")
    if not cands:
        return np.zeros(0, dtype=np.float64)
    _, _, F = get_scorer().score(cands, refs, verbose=False)
    return F.detach().cpu().numpy().astype(np.float64)


def bertscore_matrix(cands, refs, chunk: int = 50000) -> np.ndarray:
    """M[i, j] = rescaled BERTScore F1(cands[i] vs refs[j]) (single reference each).
    bert_score de-duplicates sentences before embedding, so only the greedy matching scales with |cands|*|refs|."""
    cands, refs = list(cands), list(refs)
    n, m = len(cands), len(refs)
    out = np.zeros(n * m, dtype=np.float64)
    ci = np.repeat(np.arange(n), m)
    rj = np.tile(np.arange(m), n)
    for s in range(0, n * m, chunk):
        e = min(n * m, s + chunk)
        out[s:e] = bertscore_pairs([cands[i] for i in ci[s:e]], [refs[j] for j in rj[s:e]])
    return out.reshape(n, m)


# ----------------------------------------------------------------------------- bank loading
@lru_cache(maxsize=1)
def load_bank() -> dict:
    """Everything stage0_bertbank produced, with convenience indices.

    keys: sentences, labels, freq, sent_cluster, F (129x129), cluster_ids, cluster_label, clusters (dict),
          candidates, cand_label, cand_kind ('train'|'hedge'), cand_src, BS (n_cand x 129),
          S (n_cand x n_clusters), S_loo, sent_index, cand_index, cluster_index, meta.
    """
    if not BANK_JSON.exists() or not BANK_NPZ.exists():
        raise FileNotFoundError(f"{BANK_JSON} / {BANK_NPZ} missing - run `python src/stage0_bertbank.py` first")
    meta = json.loads(BANK_JSON.read_text(encoding="utf-8"))
    z = np.load(BANK_NPZ, allow_pickle=False)
    b = {
        "sentences": [str(s) for s in z["sentences"]],
        "labels": [str(s) for s in z["labels"]],
        "freq": z["freq"].astype(np.int64),
        "sent_cluster": [str(s) for s in z["sent_cluster"]],
        "F": z["F"].astype(np.float64),
        "cluster_ids": [str(s) for s in z["cluster_ids"]],
        "cluster_label": [str(s) for s in z["cluster_label"]],
        "candidates": [str(s) for s in z["candidates"]],
        "cand_label": [str(s) for s in z["cand_label"]],
        "cand_kind": [str(s) for s in z["cand_kind"]],
        "cand_src": [str(s) for s in z["cand_src"]],
        "BS": z["BS"].astype(np.float64),
        "S": z["S"].astype(np.float64),
        "S_loo": z["S_loo"].astype(np.float64),
        "clusters": meta["clusters"],
        "meta": {k: v for k, v in meta.items() if k not in ("clusters", "sentences", "candidates")},
    }
    b["sent_index"] = {s: i for i, s in enumerate(b["sentences"])}
    b["cand_index"] = {s: i for i, s in enumerate(b["candidates"])}
    b["cluster_index"] = {c: i for i, c in enumerate(b["cluster_ids"])}
    return b


def reload_bank() -> dict:
    load_bank.cache_clear()
    _cause_cached.cache_clear()
    return load_bank()


def clusters_for(label: str) -> list:
    """Cluster ids ('crack_0', ...) of one anomaly label, ordered by id."""
    if label not in ANOMALY_LABELS:
        raise ValueError(f"label must be one of {ANOMALY_LABELS}, got {label!r}")
    b = load_bank()
    return [c for c, l in zip(b["cluster_ids"], b["cluster_label"]) if l == label]


def refs_of(cause: str) -> list:
    """Train sentences (assumed hidden references) of a cause cluster, most frequent first."""
    return list(load_bank()["clusters"][cause]["members"])


def medoid(cause: str) -> str:
    """Frequency-weighted BERTScore medoid of the cluster (max weighted mean BS to members)."""
    return load_bank()["clusters"][cause]["medoid"]


def prior(label: str) -> dict:
    """Empirical train prior P(cause | label) (instance counts)."""
    b = load_bank()
    return {c: float(b["clusters"][c]["prior"]) for c in clusters_for(label)}


# ----------------------------------------------------------------------------- cause assignment
@lru_cache(maxsize=4096)
def _cause_cached(reason: str, label: str | None):
    b = load_bank()
    i = b["sent_index"].get(reason)
    if i is not None and (label is None or b["labels"][i] == label):
        return b["sent_cluster"][i]
    # unseen sentence: nearest train sentence (by live BERTScore) within the label
    idx = [j for j, l in enumerate(b["labels"]) if label is None or l == label]
    row = bertscore_matrix([reason], [b["sentences"][j] for j in idx])[0]
    return b["sent_cluster"][idx[int(np.argmax(row))]]


def cause_of_reason(reason: str, label: str | None = None):
    """Cluster id of a reason sentence: exact match on the stripped sentence, otherwise the cluster of the
    nearest train sentence by BERTScore (restricted to `label` if given). Blank reason -> None."""
    r = (reason or "").strip()
    if not r:
        return None
    return _cause_cached(r, label)


def gt_with_causes(gt: dict) -> dict:
    """Deep copy of a GT dict ({key: [obj...]}) where every crack/hotspot object gets obj['cause']."""
    out = copy.deepcopy(gt)
    for objs in out.values():
        for o in objs:
            if o.get("label") in ANOMALY_LABELS:
                o["cause"] = cause_of_reason(o.get("reason") or "", label=o["label"])
    return out


# ----------------------------------------------------------------------------- sentence scoring
def _check_blend(blend):
    if blend is None:
        return None
    lam = float(blend)
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"blend must be in [0, 1], got {blend!r}")
    return lam


def score_matrix(robust: bool = False, blend: float | None = None) -> np.ndarray:
    """(n_cand, n_clusters) scoring matrix: S, S_loo (robust=True) or blend*S + (1-blend)*S_loo (blend overrides
    robust)."""
    b = load_bank()
    lam = _check_blend(blend)
    if lam is not None:
        return lam * b["S"] + (1.0 - lam) * b["S_loo"]
    return b["S_loo"] if robust else b["S"]


def make_sent_score(robust: bool = False, blend: float | None = None):
    """-> sent_score(reason, cause) -> float, the per-sentence s used by fastscore.f1_text.

    Known candidates (train sentences + hedges) are looked up in S / S_loo (robust=True) / the blend.
    Anything else is scored live with the platform BERTScorer against refs_of(cause) (memoised): S = max over the
    refs, S_loo = the second-best ref (the nearest ref is removed, as for hedges); blend mixes the two."""
    b = load_bank()
    lam = _check_blend(blend)
    mat = score_matrix(robust, blend)
    cache: dict = {}

    def sent_score(reason, cause) -> float:
        r = (reason or "").strip() if isinstance(reason, str) else ""
        if not r:
            return 0.0
        ci = b["cluster_index"].get(cause)
        if ci is None:
            raise KeyError(f"unknown cause {cause!r}")
        ri = b["cand_index"].get(r)
        if ri is not None:
            return float(mat[ri, ci])
        key = (r, cause)
        if key not in cache:
            row = np.sort(bertscore_matrix([r], refs_of(cause))[0])
            s_full = float(row[-1])
            s_loo = float(row[-2]) if len(row) > 1 else 0.0
            if lam is not None:
                cache[key] = lam * s_full + (1.0 - lam) * s_loo
            else:
                cache[key] = s_loo if robust else s_full
        return cache[key]

    return sent_score


# ----------------------------------------------------------------------------- MBR
def mbr_table(label: str, pool: str = "all", robust: bool = False, blend: float | None = None):
    """-> (candidate strings, cluster ids, M) with M[i, k] = S[cand_i, cluster_k] for one label
    (S_loo if robust, lam*S + (1-lam)*S_loo if blend=lam).
    pool: 'all' (train sentences + hedges) | 'train' (only the 129 train sentences) | 'hedge'."""
    b = load_bank()
    if pool not in ("all", "train", "hedge"):
        raise ValueError(pool)
    rows = [i for i, (l, k) in enumerate(zip(b["cand_label"], b["cand_kind"]))
            if l == label and (pool == "all" or k == pool)]
    cids = clusters_for(label)
    cols = [b["cluster_index"][c] for c in cids]
    mat = score_matrix(robust, blend)
    return [b["candidates"][i] for i in rows], cids, mat[np.ix_(rows, cols)]


def _prob_vector(probs: dict, cids: list) -> np.ndarray:
    unknown = set(probs) - set(cids)
    if unknown:
        raise KeyError(f"probabilities for clusters not of this label: {sorted(unknown)}")
    p = np.array([max(0.0, float(probs.get(c, 0.0))) for c in cids], dtype=np.float64)
    return p / p.sum() if p.sum() > 0 else np.full(len(cids), 1.0 / len(cids))


def mbr_select(probs: dict, label: str, pool: str = "all", robust: bool = False,
               cause_weights: dict | None = None, blend: float | None = None):
    """Minimum-Bayes-risk sentence: argmax_y sum_c p_c * S[y, c] over the candidates of `label`.

    probs: {cluster_id: p} (missing clusters = 0, renormalised; all-zero -> uniform).
    cause_weights: optional {cluster_id: w} multiplying p_c in the argmax only (e.g. w_c ~ 1/m_c^2 to
    emulate the gradient of the harmonic mean over causes). blend: see mbr_table.
    Returns (sentence, expected s under probs)."""
    cands, cids, M = mbr_table(label, pool, robust, blend)
    p = _prob_vector(probs, cids)
    q = p if cause_weights is None else p * np.array([float(cause_weights.get(c, 1.0)) for c in cids])
    i = int(np.argmax(M @ q))
    return cands[i], float(M[i] @ p)


def mbr_select_batch(P: np.ndarray, label: str, pool: str = "all", robust: bool = False,
                     blend: float | None = None, cause_weights: dict | None = None):
    """Vectorised MBR for many instances. P: (n, K) probabilities over clusters_for(label) (column order!).
    cause_weights / blend as in mbr_select. Returns (list of sentences, expected scores ndarray under P)."""
    cands, cids, M = mbr_table(label, pool, robust, blend)
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != len(cids):
        raise ValueError(f"P must be (n, {len(cids)}) in clusters_for({label!r}) order")
    s = P.sum(axis=1, keepdims=True)
    P = np.where(s > 0, P / np.where(s > 0, s, 1), 1.0 / len(cids))
    E = P @ M.T                                   # (n, n_cand) expected s
    if cause_weights is None:
        best = E.argmax(axis=1)
    else:
        w = np.array([float(cause_weights.get(c, 1.0)) for c in cids])
        best = ((P * w) @ M.T).argmax(axis=1)
    return [cands[i] for i in best], E[np.arange(len(best)), best]


if __name__ == "__main__":     # quick smoke check of a built bank
    b = load_bank()
    print(len(b["sentences"]), "train sentences,", len(b["candidates"]), "candidates,",
          len(b["cluster_ids"]), "clusters")
    for lab in ANOMALY_LABELS:
        pr = prior(lab)
        print(lab, {c: round(v, 3) for c, v in pr.items()})
        print("  MBR under prior :", mbr_select(pr, lab))
        print("  MBR uniform     :", mbr_select({}, lab))
