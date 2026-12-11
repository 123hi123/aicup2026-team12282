# -*- coding: utf-8 -*-
"""Step V20_select: apply the v20 white-point selection (docs/v20_hotspot/原理說明.md 4, 4.1, 4.2, 7) to a base
submission. Only the labels / reasons of the pseudo-colour test IR objects change; boxes, EO and gray-IR entries
are kept byte-identical (verified). CPU only, nothing is trained, nothing is uploaded.

    python -B src/s6v20_select.py [--variant replace|union|both] [--n 850] [--base PATH] [--out PATH] [--h2 PATH]
                                  [--reasons doc|h2_priority] [--fixed-key doc|h2_f1text] [--workers N] [--no-check]

replace (doc 4.1 + 4.2): the top-N modules (global ranking over ALL pseudo-colour modules of the base) are the
        hotspots, every other pseudo-colour module becomes solar_panel (its reason is dropped); then the adjacent-
        frame vote adds hotspots (add only).
union   (doc 7 b + 4.2): the base's pseudo-colour hotspots stay, the top-N solar_panels become hotspots; then 4.2.
Reasons of NEWLY labelled hotspots (reasons.mode):
  doc (default, doc 4.1 literally): the most common hotspot sentence of the image in the base; an image without a
      base hotspot gets the fixed sentence reasons.sentences[fixed_key] (default: the doc's own sentence).
  h2_priority (opt-in, NOT in the doc): first H2's reason of the same module (identical points, else IoU >=
      reasons.h2_iou) when H2 calls it a hotspot, then as doc.
Kept hotspots keep their base sentence; temporal adds take the sentence of the voting hotspot(s) of the adjacent
frame(s) (most common, ties: best IoU).
Outputs: submissions/sub_v2_V20a_replace.json, sub_v2_V20b_union.json (defaults of configs/v20.yaml), SHA256SUMS.txt
lines (replaced if present, else appended), cache/v20/select_stats.json. Each file passes the v1 validator and the
official make_submission.py --check (invoked as s5v2_submit does).
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np

import s6v20_core as K

C = V.C
VARIANTS = ("replace", "union")
REASON_MODES = ("doc", "h2_priority")
STATS_JSON = K.CACHE / "select_stats.json"
SUMS = "SHA256SUMS.txt"


def log(msg: str) -> None:
    K.log(f"[select] {msg}")


# ----------------------------------------------------------------------------- reasons
def reason_sources(c: dict, base: dict, keys: list, h2: dict | None, mode: str | None = None,
                   fixed_key: str | None = None) -> tuple:
    """(h2map, fixed sentence, mode) for apply_v20. mode doc (doc 4.1): no H2 lookup (h2map empty) -> image majority,
    else the fixed sentence; h2_priority: H2's reason of the same module first (h2_reason_map)."""
    r = c["reasons"]
    mode = mode or r.get("mode", "doc")
    if mode not in REASON_MODES:
        raise ValueError(f"reasons.mode must be one of {REASON_MODES}, got {mode!r}")
    fixed_key = fixed_key or r["fixed_key"]
    if fixed_key not in r["sentences"]:
        raise KeyError(f"reasons.fixed_key {fixed_key!r} not in reasons.sentences {sorted(r['sentences'])}")
    h2map = h2_reason_map(base, h2 or {}, keys, float(r["h2_iou"])) if mode == "h2_priority" else {}
    return h2map, r["sentences"][fixed_key], mode
def h2_reason_map(base: dict, h2: dict, keys: list, iou_thr: float) -> dict:
    """(key, obj index in base) -> (reason or None, how) for every base object of the given keys: H2's object with
    identical points, else the H2 object with the best IoU >= iou_thr; reason only when H2 labels it hotspot."""
    out = {}
    for k in keys:
        hobjs = h2.get(k, [])
        by_pts = collections.defaultdict(list)
        for j, o in enumerate(hobjs):
            by_pts[K.dumps_compact(o["points"])].append(j)
        boxes = None
        for i, o in enumerate(base.get(k, [])):
            js = by_pts.get(K.dumps_compact(o["points"]))
            how = "identical"
            if js:
                j = js[0]
            else:
                boxes = boxes or K.ImageBoxes([x["points"] for x in hobjs])
                iou, j = boxes.best(K.geom(o["points"]))
                how = "iou"
                if j < 0 or iou < iou_thr:
                    out[(k, i)] = (None, "none")
                    continue
            ho = hobjs[j]
            r = (ho.get("reason") or "").strip() if ho.get("label") == "hotspot" else ""
            out[(k, i)] = (ho["reason"] if r else None, how)
    return out


def majority_sentence(objs: list) -> str | None:
    c = collections.Counter(o["reason"] for o in objs if o.get("label") == "hotspot" and (o.get("reason") or "").strip())
    return c.most_common(1)[0][0] if c else None


# ----------------------------------------------------------------------------- apply
def apply_v20(base: dict, keys: list, sel: dict, variant: str, adjf: dict, h2map: dict, fixed: str,
              iou_same: float) -> tuple:
    """New submission (dict, same key order; untouched entries are the base's own objects) + stats.
    sel: (key, obj index) -> bool for every solar_panel / hotspot object of the pseudo-colour keys."""
    new = dict(base)
    src = collections.Counter()
    flow = collections.Counter()
    polys, labels, pos = {}, {}, {}                      # per key, by module position (what temporal_adds indexes)
    for k in keys:
        objs = base.get(k, [])
        idx = [i for i, o in enumerate(objs) if o["label"] in K.LABELS_IR]
        lab0 = [objs[i]["label"] for i in idx]
        lab1 = K.relabel(lab0, [bool(sel[(k, i)]) for i in idx], variant)
        maj = majority_sentence(objs)
        out = list(objs)
        for i, a, b in zip(idx, lab0, lab1):
            o = objs[i]
            if a == b:
                if b == "hotspot":
                    flow["hot_kept_sel" if sel[(k, i)] else "hot_kept_union"] += 1
                    src["kept_base"] += 1
                continue
            if b == "solar_panel":                       # demoted (replace only): the reason is dropped
                out[i] = {"label": "solar_panel", "points": o["points"]}
                flow["hot_to_panel"] += 1
                continue
            r, _how = h2map.get((k, i), (None, "none"))
            if r:
                s = "h2"
            elif maj:
                r, s = maj, "image_majority"
            else:
                r, s = fixed, "fixed"
            out[i] = {"label": "hotspot", "points": o["points"], "reason": r}
            flow["panel_to_hot"] += 1
            src[s] += 1
        new[k] = out
        pos[k] = idx
        polys[k] = [out[i]["points"] for i in idx]
        labels[k] = [out[i]["label"] for i in idx]
    # 4.2 temporal adds: votes from the labels after 4.1 only, add only
    adds = K.temporal_adds(polys, labels, adjf, iou_same)
    for (k, n), v in sorted(adds.items()):
        i = pos[k][n]
        cnt = collections.Counter()
        for kb, jb, _ in sorted(v["hot_refs"], key=lambda t: -t[2]):   # most common sentence, ties: best IoU
            cnt[new[kb][pos[kb][jb]]["reason"]] += 1
        new[k][i] = {"label": "hotspot", "points": new[k][i]["points"], "reason": cnt.most_common(1)[0][0]}
        src["temporal_adjacent"] += 1
        flow["temporal_add"] += 1
    n_hot = sum(o["label"] == "hotspot" for k in keys for o in new[k])
    return new, {"variant": variant, "pseudo_hotspots": n_hot, "flow": dict(flow), "reason_src": dict(src),
                 "n_temporal_adds": len(adds),
                 "n_41": int(flow["hot_kept_sel"] + flow["hot_kept_union"] + flow["panel_to_hot"])}


# ----------------------------------------------------------------------------- verification / stats
def verify(new: dict, base: dict, keys: list) -> None:
    """Pseudo-colour boxes unchanged (count, order, points), IR labels only, hotspot reasons non-empty, no reason on
    solar_panel; every other entry equal to the base's."""
    ks = set(keys)
    if list(new) != list(base):
        raise RuntimeError("key order differs from the base")
    for k in base:
        if k not in ks:
            if K.dumps_compact(new[k]) != K.dumps_compact(base[k]):
                raise RuntimeError(f"{k}: an entry outside the pseudo-colour IR images changed")
            continue
        a, b = base[k], new[k]
        if len(a) != len(b) or any(K.dumps_compact(x["points"]) != K.dumps_compact(y["points"])
                                   for x, y in zip(a, b)):
            raise RuntimeError(f"{k}: boxes changed")
        for o in b:
            if o["label"] not in K.LABELS_IR:
                raise RuntimeError(f"{k}: label {o['label']}")
            if o["label"] == "hotspot" and not (o.get("reason") or "").strip():
                raise RuntimeError(f"{k}: hotspot without reason")
            if o["label"] == "solar_panel" and "reason" in o:
                raise RuntimeError(f"{k}: solar_panel with a reason")


def segments(raw: bytes) -> dict:
    """key -> the exact bytes of its `"key":[...]` member in a compact JSON object file (asserts the file is exactly
    the concatenation of those members)."""
    obj = json.loads(raw.decode("utf-8"))
    segs = {k: K.dumps_compact({k: v})[1:-1] for k, v in obj.items()}
    if b"{" + b",".join(segs.values()) + b"}" != raw:
        raise RuntimeError("file is not in the compact serialisation")
    return segs


def verify_bytes(path: Path, raw_base: bytes, keys: list) -> dict:
    """On the WRITTEN file: every entry outside the pseudo-colour IR keys is byte-identical to the base's bytes."""
    sa, sb = segments(raw_base), segments(Path(path).read_bytes())
    if list(sa) != list(sb):
        raise RuntimeError(f"{path}: key order differs from the base")
    ks = set(keys)
    bad = [k for k in sa if k not in ks and sa[k] != sb[k]]
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} untouched entries differ byte-wise from the base, e.g. {bad[0]}")
    return {"untouched_entries_byte_identical": sum(k not in ks for k in sa),
            "pseudo_entries_changed": sum(sa[k] != sb[k] for k in ks), "pseudo_entries": len(ks)}


def hot_sets(sub: dict, keys: list) -> dict:
    return {k: [o["points"] for o in sub.get(k, []) if o.get("label") == "hotspot"] for k in keys}


def overlap(ours: dict, ref: dict, thr: float = 0.5) -> dict:
    """Our pseudo-colour hotspots that match (IoU >= thr) a reference hotspot of the same image, and vice versa."""
    a = b = 0
    for k in ours:
        R = K.ImageBoxes(ref.get(k, []))
        O = K.ImageBoxes(ours[k])
        a += sum(R.best(g)[0] >= thr for g in O.g)
        b += sum(O.best(g)[0] >= thr for g in R.g)
    return {"ours": sum(len(v) for v in ours.values()), "ref": sum(len(ref.get(k, [])) for k in ours),
            "ours_matched": int(a), "ref_matched": int(b)}


def domain_counts(sub: dict, pseudo: set) -> dict:
    c = collections.Counter()
    for k, objs in sub.items():
        mod = C.parse_key(k)[1]
        dom = "EO" if mod == "EO" else ("IR_pseudo" if k in pseudo else "IR_gray")
        for o in objs:
            c[f"{dom}:{o['label']}"] += 1
    return dict(sorted(c.items()))


def update_sums(paths: list) -> None:
    import stage5_submit as SS                             # v1: sha256
    f = V.SUBS / SUMS
    lines = f.read_text(encoding="utf-8").splitlines() if f.exists() else []
    names = {Path(p).name for p in paths}
    keep = [ln for ln in lines if ln.strip() and ln.split()[-1] not in names]
    keep += [f"{SS.sha256(Path(p))}  {Path(p).name}" for p in paths]
    tmp = V.guard_write(f).with_name(f".{SUMS}.tmp")
    tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
    tmp.replace(f)


def write_checked(path: Path, sub: dict, check: bool) -> dict:
    import stage5_submit as SS                             # v1: validate, write_submission, official_check, sha256
    keys_all = C.test_keys()
    SS.validate(sub, keys_all)
    path = V.guard_write(path)
    SS.write_submission(path, sub)
    chk = SS.official_check(path) if check else {"passed": None, "skipped": True}
    if check and not chk["passed"]:
        raise SystemExit(f"[s6v20_select] make_submission.py --check FAILED for {path}:\n" + "\n".join(chk["tail"]))
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": SS.sha256(path), "check": chk}


# ----------------------------------------------------------------------------- main
def run(variants: list, n: int, base_path: Path, out: dict, h2_path: Path, fixed_key: str, workers: int,
        check: bool, reasons: str | None = None) -> dict:
    t0 = time.time()
    c = K.cfg()
    pal = K.load_palette()
    pseudo = K.pseudo_test_keys()
    base, raw, compact = K.load_submission(base_path)
    if not compact:
        raise SystemExit(f"{base_path}: not in the compact serialisation of write_submission (byte identity of the "
                         f"untouched entries could not be guaranteed)")
    keys = [k for k in base if k in set(pseudo)]
    if len(keys) != len(pseudo):
        raise SystemExit(f"{base_path}: {len(pseudo) - len(keys)} pseudo-colour IR keys missing")
    mods = K.pseudo_modules(base, keys)
    df = K.features_frame(mods, pal, workers, c)
    K.rank_frame(df, n=n)
    sel = {(k, int(j)): bool(s) for k, j, s in zip(df["key"], df["obj"], df["sel"])}
    log(f"base {base_path.name}: {len(df)} pseudo-colour modules ({int((~np.isfinite(df['peak'])).sum())} unscored), "
        f"top {n} selected (via A {int((df['sel'] & (df['A'] >= df['W'])).sum())}, via W "
        f"{int((df['sel'] & (df['W'] > df['A'])).sum())}), base hotspots in the top {n}: "
        f"{int((df['sel'] & (df['label'] == 'hotspot')).sum())} of {int((df['label'] == 'hotspot').sum())}")
    h2, _, _ = K.load_submission(h2_path)
    h2map, fixed, rmode = reason_sources(c, base, keys, h2, reasons, fixed_key)
    h2_how = collections.Counter(v[1] for v in h2map.values())
    log(f"reasons of new hotspots: mode {rmode} (doc 4.1 = image majority, else fixed), fixed sentence {fixed_key}: "
        f"{fixed}")
    adj = K.load_adjacency()
    adjf = K.adjacent_frames(adj)
    refs = {"base": hot_sets(base, keys), "H2": hot_sets(h2, keys)}
    for name in ("probeC", "official"):
        refs[name] = hot_sets(K.load_submission(K.resolve(c["paths"][name]))[0], keys)
    stats = {"base": str(base_path), "n": n, "search": c["temporal"]["search"], "reading": c["neighbours"]["reading"],
             "reasons_mode": rmode, "fixed_key": fixed_key, "fixed_sentence": fixed, "h2_match": dict(h2_how),
             "n_modules": int(len(df)),
             "adjacency": {"n_pairs": adj["n_pairs"], "n_with_adj": adj["n_images_with_adjacent"]}, "files": {}}
    written = []
    for v in variants:
        new, st = apply_v20(base, keys, sel, v, adjf, h2map, fixed, float(c["temporal"]["iou_same"]))
        verify(new, base, keys)
        st["domains"] = domain_counts(new, set(pseudo))
        st["domains_base"] = domain_counts(base, set(pseudo))
        st["overlap"] = {name: overlap(hot_sets(new, keys), r) for name, r in refs.items()}
        st["file"] = write_checked(out[v], new, check)
        st["verify"] = verify_bytes(out[v], raw, keys)
        written.append(out[v])
        stats["files"][v] = st
        ov = ", ".join(f"{nm} {o['ours_matched']}/{o['ref']}" for nm, o in st["overlap"].items())
        log(f"{v}: {Path(st['file']['path']).name} pseudo-colour hotspots {st['pseudo_hotspots']} (4.1 {st['n_41']} = "
            f"{st['flow']}; 4.2 +{st['n_temporal_adds']}); reasons {st['reason_src']}; overlap(IoU>=0.5, ours "
            f"matched / ref size) {ov}; check {st['file']['check'].get('passed')}; untouched entries byte-identical "
            f"{st['verify']['untouched_entries_byte_identical']}")
    if check:
        update_sums(written)
    stats["sec"] = round(time.time() - t0, 1)
    V.write_json(STATS_JSON, K.nan_to_none(stats))
    log(f"stats -> {STATS_JSON} [{stats['sec']}s]")
    return stats


def main() -> None:
    c = K.cfg()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="both", help="replace | union | both")
    ap.add_argument("--n", type=int, default=int(c["select"]["n"]))
    ap.add_argument("--base", default=c["paths"]["base"])
    ap.add_argument("--out", default=None, help="output path (single variant only)")
    ap.add_argument("--h2", default=c["paths"]["h2"])
    ap.add_argument("--reasons", default=c["reasons"].get("mode", "doc"), choices=REASON_MODES,
                    help="reason rule of the new hotspots: doc (doc 4.1, default) | h2_priority (opt-in)")
    ap.add_argument("--fixed-key", default=c["reasons"]["fixed_key"], choices=sorted(c["reasons"]["sentences"]))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-check", action="store_true", help="skip the official --check and SHA256SUMS.txt")
    a = ap.parse_args()
    variants = list(VARIANTS) if a.variant == "both" else [a.variant]
    if any(v not in VARIANTS for v in variants):
        raise SystemExit(f"--variant must be replace | union | both, got {a.variant!r}")
    if a.out and len(variants) != 1:
        raise SystemExit("--out needs a single --variant")
    out = {v: K.resolve(a.out) if a.out else K.resolve(c["paths"][f"out_{v}"]) for v in variants}
    run(variants, a.n, K.resolve(a.base), out, K.resolve(a.h2), a.fixed_key, a.workers or K.workers_default(),
        not a.no_check, a.reasons)


if __name__ == "__main__":
    main()
