# -*- coding: utf-8 -*-
"""Domain ablation of a submission: keep the hotspots of one IR domain only.

Diagnostic uploads, not final submissions.  Nothing but the label of some IR
hotspots changes (hotspot -> solar_panel, reason dropped); polygons, EO and the
order of the objects are untouched.

  --keep color             gray-IR hotspots    -> solar_panel   (pseudo-colour only)
  --keep gray              pseudo-colour ones  -> solar_panel   (gray only)
  --keep color+graymodel   pseudo-colour ones kept; of the gray ones only those decided by a
                           fused model score stay, the rule-added ones -> solar_panel:
                             rule-added = (v1 probeC gray hotspots - v1 primary's)   [v1 gray rescue]
                                        + (base gray hotspots - v2 primary's)        [cliff_safe rescue]
                           (needs --v2-primary, --v1-probec, --v1-primary; exact key + points identity)
                           WRONG SPLIT, do not use: by the stage-5 meta, 15 of these 'model' boxes are the
                           v2_probeC_rule and 50 v2 model boxes are counted as rule-added. The correct split
                           (v2 meta guard/rescued + v1 meta rescued) is in sub_v2_crack3_graynative.json.

Pseudo-colour test (docs/v20_hotspot/原理說明.md 2.1):
  mean(max(B,G,R) - min(B,G,R)) > 2.0

Usage:
  python make_domain_ablation.py --base SUB.json --keep gray --out OUT.json \
      --test-root /path/to/9_30_test_set
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

PSEUDO_THRESHOLD = 2.0


def is_pseudo_colour(path):
    px = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    return float((px.max(axis=2) - px.min(axis=2)).mean()) > PSEUDO_THRESHOLD


def hot_ids(path):
    with open(path, encoding="utf-8") as f:
        sub = json.load(f)
    return {(k, json.dumps(p["points"])) for k, v in sub.items() if "/IR/" in k
            for p in v if p.get("label") == "hotspot"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--keep", required=True, choices=["color", "gray", "color+graymodel"])
    ap.add_argument("--v2-primary")
    ap.add_argument("--v1-probec")
    ap.add_argument("--v1-primary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-root", required=True,
                    help="folder that contains test/IR/image/*.jpg")
    args = ap.parse_args(argv)

    with open(args.base, encoding="utf-8") as f:
        sub = json.load(f)

    model_gray = None
    if args.keep == "color+graymodel":
        if not (args.v2_primary and args.v1_probec and args.v1_primary):
            ap.error("--keep color+graymodel needs --v2-primary, --v1-probec and --v1-primary")
        model_gray = hot_ids(args.v2_primary) - (hot_ids(args.v1_probec) - hot_ids(args.v1_primary))

    n_img = {"gray": 0, "color": 0}
    n_hot = {"gray": 0, "color": 0}
    n_kept = {"gray": 0, "color": 0}
    n_changed = 0
    out = {}
    for key, preds in sub.items():
        if "/IR/" not in key:
            out[key] = preds
            continue
        domain = "color" if is_pseudo_colour(os.path.join(args.test_root, key)) else "gray"
        n_img[domain] += 1
        new = []
        for p in preds:
            if p.get("label") == "hotspot":
                n_hot[domain] += 1
                if model_gray is None:
                    keep = domain == args.keep
                else:
                    keep = domain == "color" or (key, json.dumps(p["points"])) in model_gray
                if keep:
                    n_kept[domain] += 1
                else:
                    p = {"label": "solar_panel", "points": p["points"]}
                    n_changed += 1
            new.append(p)
        out[key] = new

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

    print(json.dumps({
        "base": args.base, "keep": args.keep, "out": args.out,
        "ir_images": n_img, "hotspots_in_base": n_hot,
        "relabelled_to_solar_panel": n_changed,
        "hotspots_left": n_kept,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
