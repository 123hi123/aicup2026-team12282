# -*- coding: utf-8 -*-
"""Stage 5 test audit, v1 vs v2 (SCHEMAS_V2.md section 9.7, step S5_audit - runs BEFORE the report).

    python src/s5v2_audit.py [--no-vis] [--workers N]

Outputs under diagnostics/v1_vs_v2_test_audit/:
  counts.json / counts.md  per domain (EO, IR_gray, IR_pseudo): objects, hotspots / cracks, images with an anomaly
                           and the per-image distribution for v0 / v1 primary / probeB / probeC / every written v2
                           file; pairwise IoU >= 0.5 agreement matrix of the hotspot sets per IR domain
  named.json               per image of stage5.audit.named: hotspot count per file + PASS / FAIL / WARN per v2 file
  vis/{stem}_{variant}.jpg the named images (every variant) and stage5.audit.n_vis_random random pseudo / gray
                           images (primary): raw | detrend ch1 | v1 probeC boxes | v2 boxes
Label-free (test images have no GT): the audit compares counts and geometry between submissions only.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import sys
import time

import numpy as np

import s5v2_guard as G

C = V.C

OUT = V.DIAG / "v1_vs_v2_test_audit"
V2_FILES = ("L1_pseudo_only", "L2", "L3", "primary", "high_prec", "cliff_safe")
VARIANTS = ("primary", "high_prec", "cliff_safe")
REFS = (("v0", "v0_official_sub.json"), ("v1_primary", "v1_subs/primary.json"), ("v1_probeB", "v1_subs/probeB.json"),
        ("v1_probeC", "v1_subs/probeC.json"))
BINS = ((0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 10 ** 9, ">10"))
ANOM = {"EO": "crack", "IR_gray": "hotspot", "IR_pseudo": "hotspot"}
COL_PANEL, COL_HOT, COL_VERB = (60, 220, 90), (255, 60, 40), (255, 0, 255)       # RGB


def log(msg: str) -> None:
    print(f"[s5v2_audit] {msg}", flush=True)


def run_keys() -> list:
    use = set(V.test_stems())
    return [k for k in C.test_keys() if C.parse_key(k)[2] in use]


def load_files(keys: list) -> dict:
    """{name: {key: objs}} restricted to the run's keys: the inherited references, then the written v2 files."""
    out = collections.OrderedDict()
    for name, rel in REFS:
        sub = V.read_json(V.inh(rel))
        out[name] = {k: sub.get(k, []) for k in keys}
    for name in V2_FILES:
        p = V.SUBS / f"sub_v2_{name}.json"
        if p.exists():
            sub = V.read_json(p)
            out[f"v2_{name}"] = {k: sub.get(k, []) for k in keys}
    return out


# ----------------------------------------------------------------------------- counts
def domain_counts(sub: dict, domain: str) -> dict:
    lab = ANOM[domain]
    per = [sum(o.get("label") == lab for o in objs) for k, objs in sub.items() if V.domain_of(k) == domain]
    n_obj = sum(len(objs) for k, objs in sub.items() if V.domain_of(k) == domain)
    a = np.asarray(per, dtype=np.int64) if per else np.zeros(0, dtype=np.int64)
    pos = a[a > 0]
    return {"images": int(len(a)), "objects": int(n_obj), "anomaly": lab, "n": int(a.sum()),
            "images_with": int((a > 0).sum()),
            "per_image": {"mean": float(a.mean()) if len(a) else 0.0,
                          "p50_nonzero": float(np.median(pos)) if len(pos) else 0.0,
                          "p90_nonzero": float(np.percentile(pos, 90)) if len(pos) else 0.0,
                          "max": int(a.max()) if len(a) else 0,
                          "hist": {name: int(((a >= lo) & (a <= hi)).sum()) for lo, hi, name in BINS}}}


def agreement(files: dict, domain: str, t_iou: float = 0.5) -> dict:
    """M[a][b] = share of a's hotspots that overlap a hotspot of b with IoU >= t_iou (IR domain)."""
    names = list(files)
    geoms = {}
    for n in names:
        g = {}
        for k, objs in files[n].items():
            if V.domain_of(k) == domain:
                hs = [G.geom(o["points"]) for o in objs if o.get("label") == "hotspot"]
                if hs:
                    g[k] = hs
        geoms[n] = g
    M = {}
    for a in names:
        na = sum(len(v) for v in geoms[a].values())
        row = {}
        for b in names:
            hit = 0
            for k, ga in geoms[a].items():
                gb = geoms[b].get(k)
                if not gb:
                    continue
                for x in ga:
                    if any(G.iou_cover(x, y)[0] >= t_iou for y in gb):
                        hit += 1
            row[b] = {"n": na, "matched": hit, "share": (hit / na) if na else None}
        M[a] = row
    return M


# ----------------------------------------------------------------------------- named images
def named_table(files: dict, named: dict, run_stems: set) -> dict:
    """{stem: {rule, in_run, counts: {file: n hotspots}, status: {v2 file: PASS|FAIL|WARN}}}."""
    rules = [(s, "must_hit") for s in named.get("must_hit", [])] + \
            [(s, "must_be_empty") for s in named.get("must_be_empty", [])] + \
            [(s, "warn_only") for s in named.get("warn_only", [])] + [(s, "vis") for s in named.get("vis", [])]
    out = {}
    for stem, rule in rules:
        key = C.key_of("test", "IR", stem)
        e = {"rule": rule, "in_run": stem in run_stems, "domain": V.domain_of(key), "counts": {}, "status": {}}
        if e["in_run"]:
            for name, sub in files.items():
                n = sum(o.get("label") == "hotspot" for o in sub.get(key, []))
                e["counts"][name] = n
                if name.startswith("v2_") and rule != "vis":
                    good = (n == 0) if rule == "must_be_empty" else (n >= 1)
                    e["status"][name] = "PASS" if good else ("WARN" if rule == "warn_only" else "FAIL")
        out[stem] = e
    return out


# ----------------------------------------------------------------------------- visualisation
def _draw(img: np.ndarray, objs: list, scale: float, verbatim: set | None = None) -> np.ndarray:
    import cv2
    out = img.copy()
    for want in ("solar_panel", "hotspot"):
        for o in objs:
            if o.get("label") != want:
                continue
            q = (np.asarray(o["points"], dtype=np.float64) * scale).round().astype(np.int32).reshape(-1, 1, 2)
            if want == "solar_panel":
                cv2.polylines(out, [q], True, COL_PANEL, 1, cv2.LINE_AA)
            else:
                col = COL_VERB if verbatim and G.pts_json(o["points"]) in verbatim else COL_HOT
                cv2.polylines(out, [q], True, col, 2, cv2.LINE_AA)
    return out


def _title(img: np.ndarray, text: str) -> np.ndarray:
    import cv2
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def vis_image(stem: str, variant: str, v1_objs: list, v2_objs: list, out_path, scale: float = 1.5) -> None:
    """2x2 sheet: raw | detrend ch1 | v1 probeC boxes | v2 boxes (verbatim guard objects in magenta)."""
    import cv2
    raw = V.load_ir_rgb("test", stem, "orig")
    d3 = V.load_ir("detrend3", "test", stem)              # stored BGR = [ch2 blob, ch1 rise, ch0 gray]
    ch1 = cv2.cvtColor(d3[..., 1], cv2.COLOR_GRAY2RGB)
    H, W = raw.shape[:2]
    size = (int(round(W * scale)), int(round(H * scale)))
    big = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_LINEAR)  # noqa: E731
    raw_b, ch1_b = big(raw), big(ch1)
    key = C.key_of("test", "IR", stem)
    dom = V.domain_of(key)
    verb = {G.pts_json(o["points"]) for o in v1_objs if o.get("label") == "hotspot"} if dom == "IR_gray" else set()
    n1 = sum(o.get("label") == "hotspot" for o in v1_objs)
    n2 = sum(o.get("label") == "hotspot" for o in v2_objs)
    tiles = [_title(raw_b.copy(), f"{stem} raw ({dom})"), _title(ch1_b, "detrend3 ch1 (rise)"),
             _title(_draw(raw_b, v1_objs, scale), f"v1 probeC: {n1} hotspots / {len(v1_objs)} objects"),
             _title(_draw(raw_b, v2_objs, scale, verb), f"v2 {variant}: {n2} hotspots / {len(v2_objs)} objects "
                                                        f"(magenta = verbatim)")]
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    V.imwrite(out_path, sheet, quality=88)


def vis_plan(files: dict, named: dict, run_stems: set, n_random: int, seed: int) -> list:
    """[(stem, variant)] : every named image x every written variant, + random pseudo / gray images x primary."""
    variants = [v for v in VARIANTS if f"v2_{v}" in files]
    jobs = []
    stems_named = []
    for rule in ("vis", "must_hit", "must_be_empty", "warn_only"):
        stems_named += [s for s in named.get(rule, []) if s in run_stems and s not in stems_named]
    for s in stems_named:
        jobs += [(s, v) for v in variants]
    if "primary" in variants and n_random > 0:
        rng = np.random.default_rng([int(seed), 5150])
        rest = sorted(run_stems - set(stems_named))
        pseudo = [s for s in rest if V.is_pseudo(C.key_of("test", "IR", s))]
        gray = [s for s in rest if not V.is_pseudo(C.key_of("test", "IR", s))]
        for pool, n in ((pseudo, n_random - n_random // 2), (gray, n_random // 2)):
            pick = [pool[i] for i in rng.permutation(len(pool))[:n]]
            jobs += [(s, "primary") for s in sorted(pick)]
    return jobs


# ----------------------------------------------------------------------------- markdown
def counts_md(counts: dict, agree: dict, named: dict, files: list) -> str:
    L = ["# v1 vs v2 test audit (label-free)", "",
         "Counts on the run's test images. `v0` = official baseline, `v1_*` = inherited v1 submissions, `v2_*` = "
         "the files written by `s5v2_submit.py`. Recommended upload order: L1_pseudo_only -> L2 -> L3 -> primary.", ""]
    for dom in V.DOMAINS:
        lab = ANOM[dom]
        L += [f"## {dom} ({lab})", "",
              f"| file | images | objects | {lab}s | images with {lab} | mean / image | p50 (nonzero) | p90 (nonzero) "
              f"| max | hist 0 / 1 / 2 / 3-5 / 6-10 / >10 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for f in files:
            c = counts[dom][f]
            pi = c["per_image"]
            L.append(f"| {f} | {c['images']} | {c['objects']} | {c['n']} | {c['images_with']} | {pi['mean']:.2f} | "
                     f"{pi['p50_nonzero']:.0f} | {pi['p90_nonzero']:.0f} | {pi['max']} | "
                     + " / ".join(str(pi["hist"][b[2]]) for b in BINS) + " |")
        L.append("")
        if dom in agree:
            L += [f"### {dom}: share of the ROW file's hotspots matched (IoU >= 0.5) by a hotspot of the COLUMN file",
                  "", "| row \\ col | n | " + " | ".join(files) + " |", "|---|---|" + "---|" * len(files)]
            for a in files:
                row = agree[dom][a]
                cells = ["-" if row[b]["share"] is None else f"{row[b]['share']:.2f}" for b in files]
                L.append(f"| {a} | {row[a]['n']} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## Named images (acceptance 2; `vis` images are for visual review, acceptance 1)", "",
          "| image | rule | domain | " + " | ".join(files) + " | status (v2 files) |",
          "|---|---|---|" + "---|" * (len(files) + 1)]
    for stem, e in named.items():
        if not e["in_run"]:
            L.append(f"| {stem} | {e['rule']} | {e['domain']} | " + " | ".join("-" for _ in files)
                     + " | outside the run's test stems |")
            continue
        bad = [f"{n}: {s}" for n, s in e["status"].items() if s != "PASS"]
        status = "-" if e["rule"] == "vis" else ("PASS" if not bad else "; ".join(bad))
        L.append(f"| {stem} | {e['rule']} | {e['domain']} | " + " | ".join(str(e["counts"].get(f, "-")) for f in files)
                 + f" | {status} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-vis", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="accepted for driver symmetry; the audit is serial")
    args = ap.parse_args()
    t0 = time.time()
    cfg5 = V.cfg()["stage5"]
    acfg = cfg5["audit"]
    named_cfg = acfg["named"]
    keys = run_keys()
    run_stems = set(V.test_stems())
    files = load_files(keys)
    v2 = [n for n in files if n.startswith("v2_")]
    if not v2:
        raise SystemExit(f"[s5v2_audit] no sub_v2_*.json in {V.SUBS} - run `python src/s5v2_submit.py --steps write` "
                         f"(step S5_submit) first")
    names = list(files)
    log(f"{len(keys)} test images, files: {names}")
    counts = {dom: {n: domain_counts(files[n], dom) for n in names} for dom in V.DOMAINS}
    agree = {dom: agreement(files, dom, float(cfg5["guard"]["iou"])) for dom in ("IR_gray", "IR_pseudo")}
    named = named_table(files, named_cfg, run_stems)
    V.write_json(OUT / "counts.json", {"smoke": V.SMOKE, "n_images": len(keys), "files": names, "counts": counts,
                                       "agreement_iou50": agree})
    V.write_json(OUT / "named.json", named)
    md = counts_md(counts, agree, named, names)
    G.write_text_atomic(OUT / "counts.md", md)
    for stem, e in named.items():
        if e["in_run"] and e["rule"] != "vis":
            bad = {n: s for n, s in e["status"].items() if s != "PASS"}
            log(f"named {stem} ({e['rule']}): " + ("PASS in every v2 file" if not bad else f"{bad}")
                + f"  counts {e['counts']}")
    n_vis = 0
    if not args.no_vis:
        jobs = vis_plan(files, named_cfg, run_stems, int(acfg.get("n_vis_random", 0)), int(V.cfg().get("seed", 2026)))
        base = files["v1_probeC"]
        failed = []
        for stem, variant in jobs:
            key = C.key_of("test", "IR", stem)
            try:
                vis_image(stem, variant, base.get(key, []), files[f"v2_{variant}"].get(key, []),
                          OUT / "vis" / f"{stem}_{variant}.jpg")
                n_vis += 1
            except FileNotFoundError as e:                 # a missing cache image must not hide the audit tables
                failed.append(f"{stem}: {e}")
        if failed:
            log(f"WARN {len(failed)} visualisations skipped (missing image), first: {failed[0]}")
            V.write_json(OUT / "vis_failed.json", failed)
    log(f"done: counts.md / counts.json / named.json, {n_vis} sheets in vis/ -> {OUT}  [{time.time() - t0:.1f}s]")


if __name__ == "__main__":
    sys.exit(main())
