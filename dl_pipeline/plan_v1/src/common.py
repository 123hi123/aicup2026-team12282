# -*- coding: utf-8 -*-
"""plan_v1 shared foundation: paths, data IO, masks, folds, geometry, stage bookkeeping.

All stages import from here. Runs on the training PC (biglaptop) under ~/aicup.
Contract (do not break without updating every stage):
  * image key   = "{split}/{MOD}/image/{stem}.jpg"   (split in {train,test}, MOD in {EO,IR})
  * GT object   = {"label": str, "points": [[x,y],...], "reason": str|None}
  * quads       = np.ndarray (4,2) float64, clockwise (image coords, y down) starting at top-left-most
  * folds       = splits/folds_v1.json  -> {"fold_of": {stem: int}, ...}
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- paths
ROOT = Path(os.environ.get("AICUP_ROOT", Path.home() / "aicup"))
DATA = ROOT / "shared_data"
WORK = ROOT / "work"
PLAN_MAIN = ROOT / "plan_v1"
# AICUP_PLAN lets a smoke run write all outputs to another tree (e.g. ~/aicup/plan_v1_smoke) while
# re-using the code in plan_v1/src. AICUP_SMOKE=1 tells every stage to shrink data/epochs.
PLAN = Path(os.environ.get("AICUP_PLAN", PLAN_MAIN))
SMOKE = os.environ.get("AICUP_SMOKE", "0") == "1"
SRC = PLAN_MAIN / "src"
CONFIGS = PLAN / "configs"
CACHE = PLAN_MAIN / "cache"          # shared, expensive caches (masks, norm images, BERTScore bank)
SPLITS = PLAN_MAIN / "splits"        # folds are identical for smoke and full runs
SCRATCH = PLAN / "cache" / "scratch" # run-specific derived data (YOLO datasets, crops, tmp); per PLAN tree
CKPT = PLAN / "checkpoints"
OOF = PLAN / "oof"
TEST_PREDS = PLAN / "test_preds"
DIAG = PLAN / "diagnostics"
SUBS = PLAN / "submissions"
LOGS = PLAN / "logs"
MODELS = ROOT / "models"            # pretrained weights download dir (ultralytics *.pt etc.)
EVAL_KIT = DATA / "eval_kit"
BASELINE = DATA / "official_baseline"

for _d in (CONFIGS, CACHE, SPLITS, SCRATCH, CKPT, OOF, TEST_PREDS, DIAG, SUBS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

if str(WORK) not in sys.path:          # work/score.py (verified reference scorer), geom.py, ...
    sys.path.append(str(WORK))

MODS = ("EO", "IR")
SPLIT_NAMES = ("train", "test")
ANOM = {"EO": "crack", "IR": "hotspot"}              # the only anomaly class per modality
CLASS_NAMES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}
ALL_CLASSES = ("solar_panel", "hotspot", "crack")
IMG_WH = {"EO": (1920, 1080), "IR": (640, 512)}
N_FOLDS = 5
BLACK_THR = 14                                       # fg = max(R,G,B) > 14


# ----------------------------------------------------------------------------- config
@lru_cache(maxsize=1)
def cfg() -> dict:
    """plan_v1/configs/v1.yaml (all tunable hyper-parameters / compute budgets).
    In SMOKE mode the `smoke:` section is deep-merged over the top-level values."""
    import yaml
    p = PLAN_MAIN / "configs" / "v1.yaml"
    c = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    if SMOKE and isinstance(c.get("smoke"), dict):
        c = _deep_merge(c, c["smoke"])
    return c


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------------------- keys / files
def key_of(split: str, mod: str, stem: str) -> str:
    return f"{split}/{mod}/image/{stem}.jpg"


def parse_key(key: str):
    split, mod, _, fn = key.split("/")
    return split, mod, fn.rsplit(".", 1)[0]


@lru_cache(maxsize=4)
def stems(split: str) -> tuple:
    d = DATA / split / "EO" / "image"
    return tuple(sorted(p.stem for p in d.glob("*.jpg")))


def raw_path(split: str, mod: str, stem: str) -> Path:
    return DATA / split / mod / "image" / f"{stem}.jpg"


def label_path(mod: str, stem: str) -> Path:
    return DATA / "train" / mod / "label" / f"{stem}.json"


def test_keys() -> list:
    """Exact keys required by the official submission (eval_kit/test_images.csv)."""
    lines = (EVAL_KIT / "test_images.csv").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines[1:] if ln.strip()]


# ----------------------------------------------------------------------------- GT
@lru_cache(maxsize=2)
def _load_gt_mod(mod: str) -> dict:
    out = {}
    for stem in stems("train"):
        d = json.loads(label_path(mod, stem).read_text(encoding="utf-8"))
        objs = []
        for s in d.get("shapes", []):
            objs.append({"label": s["label"],
                         "points": [[float(x), float(y)] for x, y in s["points"]],
                         "reason": s.get("reason")})
        out[key_of("train", mod, stem)] = objs
    return out


def load_gt(mod: str | None = None) -> dict:
    """{key: [ {label, points, reason}, ... ]} for train (both modalities if mod is None)."""
    if mod is not None:
        return dict(_load_gt_mod(mod))
    g = {}
    for m in MODS:
        g.update(_load_gt_mod(m))
    return g


@lru_cache(maxsize=1)
def groups() -> dict:
    """stem -> group id (G01..G12) from supplement/train_groups.csv."""
    out = {}
    lines = (DATA / "supplement" / "train_groups.csv").read_text(encoding="utf-8").splitlines()
    for ln in lines[1:]:
        if ln.strip():
            a, b = ln.strip().split(",")
            out[a] = b
    return out


# ----------------------------------------------------------------------------- folds
def folds_path() -> Path:
    return SPLITS / "folds_v1.json"


@lru_cache(maxsize=1)
def fold_of() -> dict:
    """stem -> fold index (0..4). Created by stage1."""
    return json.loads(folds_path().read_text(encoding="utf-8"))["fold_of"]


def fold_stems(fold: int, part: str) -> list:
    """part='train' -> stems not in fold; part='val' -> stems in fold."""
    fo = fold_of()
    if part == "val":
        return sorted(s for s, f in fo.items() if f == fold)
    return sorted(s for s, f in fo.items() if f != fold)


# ----------------------------------------------------------------------------- images & masks
def read_rgb(path) -> np.ndarray:
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def write_rgb(path, img: np.ndarray, quality: int = 95):
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), bgr, params):
        raise IOError(path)


def fg_mask(img: np.ndarray, thr: int = BLACK_THR) -> np.ndarray:
    """Raw non-black foreground (bool HxW): max(R,G,B) > thr."""
    return img.max(axis=2) > thr


def mask_path(split: str, mod: str, stem: str) -> Path:
    return CACHE / "masks" / split / mod / f"{stem}.png"


def load_mask(split: str, mod: str, stem: str) -> np.ndarray:
    """Cleaned foreground mask from stage1 cache (bool HxW). Falls back to raw fg_mask."""
    import cv2
    p = mask_path(split, mod, stem)
    if p.exists():
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127
    return fg_mask(read_rgb(raw_path(split, mod, stem)))


def norm_path(split: str, mod: str, stem: str) -> Path:
    """Stage1 normalised image: EO glare-suppressed RGB / IR 3-channel thermal map (PNG)."""
    sub = "eo_glare_norm" if mod == "EO" else "ir_thermal_norm"
    return CACHE / sub / split / f"{stem}.png"


def load_norm(split: str, mod: str, stem: str) -> np.ndarray:
    p = norm_path(split, mod, stem)
    return read_rgb(p) if p.exists() else read_rgb(raw_path(split, mod, stem))


# ----------------------------------------------------------------------------- geometry
def poly_area(pts) -> float:
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def to_shapely(pts):
    """Same conversion rule as the grader: 2 pts -> axis-aligned rect, invalid -> buffer(0)."""
    from shapely.geometry import Polygon, box
    pts = [(float(a), float(b)) for a, b in pts]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if len(pts) < 3:
        return Polygon()
    g = Polygon(pts)
    if not g.is_valid:
        g = g.buffer(0)
    return g


def poly_iou(a, b) -> float:
    A, B = to_shapely(a), to_shapely(b)
    if A.is_empty or B.is_empty:
        return 0.0
    i = A.intersection(B).area
    u = A.area + B.area - i
    return float(i / u) if u > 0 else 0.0


def order_quad(pts) -> np.ndarray:
    """4 points -> clockwise order (y down) starting at the point with smallest x+y."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]                       # increasing angle == clockwise on screen
    start = int(np.argmin(p.sum(axis=1)))
    return np.roll(p, -start, axis=0)


def quad_from_points(pts) -> np.ndarray:
    """Any polygon / contour -> best 4-point quad (max-area inscribed quad of the convex hull,
    falls back to minAreaRect). Returns ordered (4,2)."""
    import cv2
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(p) == 4:
        return order_quad(p)
    hull = cv2.convexHull(p).reshape(-1, 2).astype(np.float64)
    if len(hull) < 4:
        return order_quad(cv2.boxPoints(cv2.minAreaRect(p)))
    if len(hull) == 4:
        return order_quad(hull)
    # approxPolyDP with growing epsilon until 4 vertices
    peri = cv2.arcLength(hull.astype(np.float32), True)
    best = None
    for eps in np.linspace(0.005, 0.1, 40):
        ap = cv2.approxPolyDP(hull.astype(np.float32), eps * peri, True).reshape(-1, 2)
        if len(ap) == 4:
            best = ap.astype(np.float64)
            break
        if len(ap) < 4:
            break
    rect = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float64)
    hull_area = poly_area(hull)
    if best is None or poly_area(best) < 0.85 * hull_area:
        # choose whichever of the two has higher IoU with the hull
        cands = [rect] + ([best] if best is not None else [])
        best = max(cands, key=lambda q: poly_iou(q, hull))
    return order_quad(best)


def quad_from_mask(mask: np.ndarray):
    """Largest external contour of a bool mask -> quad (or None)."""
    import cv2
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    return quad_from_points(c.reshape(-1, 2))


def scale_poly(pts, factor: float) -> np.ndarray:
    """Scale polygon about its centroid (factor>1 dilates)."""
    p = np.asarray(pts, dtype=np.float64)
    c = p.mean(axis=0)
    return c + (p - c) * factor


def offset_poly(pts, px: float) -> np.ndarray:
    """Outward offset of a convex quad by px pixels along edge normals (mitre join)."""
    g = to_shapely(pts)
    if g.is_empty:
        return np.asarray(pts, dtype=np.float64)
    o = g.buffer(px, join_style=2, mitre_limit=5.0)
    if o.is_empty or o.geom_type != "Polygon":
        return np.asarray(pts, dtype=np.float64)
    q = np.asarray(o.exterior.coords[:-1], dtype=np.float64)
    return quad_from_points(q) if len(q) != 4 else order_quad(q)


def rectify(img: np.ndarray, quad, out_wh, border_value=0) -> np.ndarray:
    """Perspective-rectify the quad region into an out_wh=(W,H) image.
    The long side of the quad is mapped to the horizontal axis so crops are orientation-consistent."""
    import cv2
    q = order_quad(quad).astype(np.float32)
    w_top = np.linalg.norm(q[1] - q[0]); h_left = np.linalg.norm(q[3] - q[0])
    if h_left > w_top:                       # rotate start so the long edge is horizontal
        q = np.roll(q, -1, axis=0)
    W, H = out_wh
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def poly_to_list(pts) -> list:
    return [[float(x), float(y)] for x, y in np.asarray(pts, dtype=np.float64)]


# ----------------------------------------------------------------------------- parquet helpers
def save_df(df, path):
    """Parquet write via a temp file + os.replace (atomic: a killed process never leaves a truncated table that
    the resumable stages' 'skip if the output exists' checks would accept)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_df(path):
    import pandas as pd
    return pd.read_parquet(path)


def poly_to_json(pts) -> str:
    """Polygons are stored in parquet as JSON strings (column 'poly')."""
    return json.dumps(poly_to_list(pts))


def poly_from_json(s) -> np.ndarray:
    return np.asarray(json.loads(s), dtype=np.float64)


# ----------------------------------------------------------------------------- stage bookkeeping
def done_flag(stage: str) -> Path:
    return LOGS / f"{stage}.DONE"


def is_done(stage: str) -> bool:
    return done_flag(stage).exists()


def mark_done(stage: str, info: dict | None = None):
    _atomic_write_text(done_flag(stage), json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                     **(info or {})}, ensure_ascii=False, indent=1,
                                                    default=_json_default))


def _tmp_path(path: Path) -> Path:
    """Hidden per-process temp file next to `path` (never matched by `*` globs of the stage scripts)."""
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def _atomic_write_text(path, text: str):
    """Write via a temp file + os.replace: an interrupted write never leaves a truncated file behind that a
    resumable 'skip if it exists' step would later trust."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


@contextmanager
def timed(name: str):
    """Logs wall time + peak GPU memory of a block to logs/timing.jsonl."""
    t0 = time.time()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None
    print(f"[{time.strftime('%H:%M:%S')}] >>> {name}", flush=True)
    yield
    rec = {"name": name, "sec": round(time.time() - t0, 1),
           "end": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if torch is not None and torch.cuda.is_available():
            rec["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:
        pass
    with open(LOGS / "timing.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] <<< {name}  {rec['sec']}s", flush=True)


def write_json(path, obj):
    """JSON write via a temp file + os.replace (atomic; see save_df)."""
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
