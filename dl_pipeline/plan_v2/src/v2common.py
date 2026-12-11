# -*- coding: utf-8 -*-
"""plan_v2 shared foundation (contract: SCHEMAS_V2.md section 1): roots, write guard, config, strict folds, domains,
IR image access, table paths.

Every v2 entry point starts with `import v2common as V` BEFORE importing any v1 module (rule R2). Import-time
behaviour, in this order:
  0. no bytecode (R9): sys.dont_write_bytecode + PYTHONDONTWRITEBYTECODE=1 (inherited by spawn workers);
  1. AICUP_PLAN (smoke: ROOT/plan_v2_smoke) / PYTORCH_CUDA_ALLOC_CONF / HF_HUB_OFFLINE defaults;
  2. refuse to run with AICUP_PLAN == plan_v1, with AICUP_SMOKE=1 in the main plan_v2 tree, or without an existing
     plan_v1/cache;
  3. install_write_guard()  (before any v1 import: even import-time writes into plan_v1 are caught);
  4. sys.path: <plan_v2>/src first, plan_v1/src last; `import common as C`;
  5. bootstrap()  (v1 `common.fold_of` now reads the strict v2 folds in this process).

Two trees matter (section 1.1): V1 (= ROOT/plan_v1) is READ-ONLY; V2 (= $AICUP_PLAN, default ROOT/plan_v2) is the
write root of the run; V2_MAIN (= ROOT/plan_v2) owns the shared Stage-0/1 products even in a smoke run.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True                           # step 0 (R9) - before anything touches sys.path
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

# ----------------------------------------------------------------------------- roots (section 1.1)
ROOT = Path(os.environ.get("AICUP_ROOT", Path.home() / "aicup"))
V2_CODE = Path(__file__).resolve().parents[1]            # code + configs/v2.yaml (remote = ROOT/plan_v2)
V1 = ROOT / "plan_v1"                                    # READ root of every v1 asset (== common.PLAN_MAIN)
V1_SRC = Path(os.environ.get("AICUP_V1_SRC", V2_CODE.parent / "plan_v1" / "src"))
V2_MAIN = ROOT / "plan_v2"                               # owner of the shared v2 caches / splits / inherited links

_SMOKE_ENV = os.environ.get("AICUP_SMOKE", "0") == "1"
# step 1: a smoke process never defaults to the main tree (its 1-epoch outputs would be taken for finished work by
# the resumable steps of the full run)
os.environ.setdefault("AICUP_PLAN", str(ROOT / "plan_v2_smoke" if _SMOKE_ENV else V2_MAIN))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
V2 = Path(os.environ["AICUP_PLAN"])                      # WRITE root of the run (smoke: ROOT/plan_v2_smoke)

V2_CACHE = V2_MAIN / "cache"
V2_SPLITS = V2_MAIN / "splits"
INH = V2_MAIN / "inherited"
MAIN_DIAG = V2_MAIN / "diagnostics"
MAIN_LOGS = V2_MAIN / "logs"
SCRATCH = V2 / "cache" / "scratch"
CKPT = V2 / "checkpoints"
OOF = V2 / "oof"
TEST = V2 / "test_preds"
DIAG = V2 / "diagnostics"
SUBS = V2 / "submissions"
LOGS = V2 / "logs"
CONFIGS = V2 / "configs"                                 # PRODUCED json only; the yaml is V2_CODE/configs/v2.yaml
PL_DIR = V2 / "cache" / "pseudo_labels_ir"               # run-specific (built from the run's round-1 candidates):
#                                                          under the WRITE root, never under the shared V2_CACHE
V1_CACHE = V1 / "cache"
V1_OOF = V1 / "oof"
V1_TEST = V1 / "test_preds"
V1_CKPT = V1 / "checkpoints"
V1_SUBS = V1 / "submissions"
V1_SCRATCH = V1 / "cache" / "scratch"
V1_CONFIGS = V1 / "configs"

DOMAINS = ("EO", "IR_gray", "IR_pseudo")
VIEWS = ("orig", "agc")
BRANCHES = ("seg", "obb", "obbg")                        # seg/obb on ir_detrend3, obbg on ir_pure_gray
IR_KINDS = ("gray", "detrend3", "pure_gray", "agc_gray", "agc_rgb", "detrend3_agc", "pure_gray_agc")
GPU_LOCK_FILE = "/tmp/aicup_gpu.lock"
VIOLATION_LOG = MAIN_LOGS / "write_guard_violations.log"

# step 2 ------------------------------------------------------------------------------------------------------
if V2.resolve() == V1.resolve():
    raise RuntimeError(f"v2common: AICUP_PLAN={V2} is the v1 tree - plan_v1 is read-only (rule R1). Unset AICUP_PLAN "
                       f"or point it at {V2_MAIN} / a smoke tree.")
if _SMOKE_ENV and V2.resolve() == V2_MAIN.resolve() and os.environ.get("AICUP_ALLOW_EMPTY_V1") != "1":
    # (unit tests - temp AICUP_ROOT, AICUP_ALLOW_EMPTY_V1=1 - may run smoke code in their throw-away plan_v2)
    raise RuntimeError(f"v2common: AICUP_SMOKE=1 with AICUP_PLAN={V2} (the MAIN plan_v2 tree): smoke outputs would be "
                       f"mistaken for finished work by the resumable full run. Unset AICUP_PLAN (smoke default: "
                       f"{ROOT / 'plan_v2_smoke'}) or point it at another tree.")
if os.environ.get("AICUP_ALLOW_EMPTY_V1") == "1":
    # unit tests (temp AICUP_ROOT): v1 `common` mkdirs plan_v1/{cache,splits} at import; create them HERE, before
    # the write guard exists, so that the guarded import is a no-op exactly as on biglaptop.
    for _d in (V1 / "cache", V1 / "splits"):
        _d.mkdir(parents=True, exist_ok=True)
elif not (V1 / "cache").is_dir():
    raise RuntimeError(f"v2common: {V1 / 'cache'} does not exist. plan_v2 needs the finished plan_v1 tree under "
                       f"AICUP_ROOT={ROOT} (importing v1 `common` would otherwise create directories inside it). "
                       f"Unit tests set AICUP_ALLOW_EMPTY_V1=1 with a temp AICUP_ROOT (tests/_env.py).")
if not (V1_SRC / "common.py").is_file():
    raise RuntimeError(f"v2common: v1 sources not found at {V1_SRC} (set AICUP_V1_SRC)")


# ----------------------------------------------------------------------------- write guard (R1)
def _real(path) -> str | None:
    """realpath of a path-like audit argument (symlinks followed); None for file descriptors / unusable values."""
    if path is None or isinstance(path, int):
        return None
    try:
        p = os.fspath(path)
    except TypeError:
        return None
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    return os.path.realpath(p)


def _loc(path, dir_fd=None) -> str | None:
    """Location of the directory ENTRY `path` (parent resolved, last component kept): what rename / remove /
    symlink / mkdir act on. A symlink that lives outside plan_v1 but points into it is NOT under plan_v1 here.
    `dir_fd` (the audit argument; -1 / None when absent): a relative path is taken relative to that directory."""
    if path is None or isinstance(path, int):
        return None
    try:
        p = os.fspath(path)
    except TypeError:
        return None
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    if not os.path.isabs(p) and isinstance(dir_fd, int) and dir_fd >= 0:
        try:
            p = os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), p)
        except OSError:                                  # no /proc: fall back to the cwd-relative reading
            pass
    p = os.path.abspath(p)
    return os.path.join(os.path.realpath(os.path.dirname(p)), os.path.basename(p))


def _arg(args, i):
    return args[i] if len(args) > i else None


def _protected_roots() -> tuple:
    roots = [os.path.realpath(V1)]
    code_tree = os.path.realpath(V1_SRC.parent)          # the plan_v1 code tree when it is not ROOT/plan_v1 (local)
    if code_tree not in roots and os.path.basename(code_tree) == "plan_v1":
        roots.append(code_tree)
    return tuple(roots)


_GUARD = {"installed": False, "roots": _protected_roots()}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _in_roots(real: str | None) -> bool:
    if real is None:
        return False
    for r in _GUARD["roots"]:
        if real == r or real.startswith(r + os.sep):
            return True
    return False


def under_v1(path) -> bool:
    """True iff `path` resolves (symlinks followed) into the read-only plan_v1 tree. Never a string-prefix test:
    plan_v1_smoke* siblings exist on biglaptop."""
    return _in_roots(_real(path))


def _violation(event: str, path) -> None:
    msg = (f"write guard: {event} on {path} is inside the read-only plan_v1 tree ({', '.join(_GUARD['roots'])}); "
           f"v2 code must write under {V2} (rule R1)")
    try:
        os.makedirs(MAIN_LOGS, exist_ok=True)
        with open(VIOLATION_LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tpid={os.getpid()}\t{event}\t{path}\t"
                    f"{' '.join(sys.argv[:3])}\n")
    except OSError as e:                                 # the violation itself is still raised below
        print(f"[v2common] could not append to {VIOLATION_LOG}: {e!r}", file=sys.stderr, flush=True)
    raise PermissionError(msg)


_EV_FOLLOW = {"os.truncate", "os.chmod", "os.chown", "os.utime", "os.setxattr", "os.removexattr", "shutil.chown"}
_EV_ENTRY = {"os.remove", "os.rmdir", "shutil.rmtree"}
_EV_BOTH_ENTRY = {"os.rename", "shutil.move"}
_EV_DST = {"shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree"}
_EV_ALL = (_EV_FOLLOW | _EV_ENTRY | _EV_BOTH_ENTRY | _EV_DST
           | {"open", "os.mkdir", "os.symlink", "os.link", "shutil.make_archive", "shutil.unpack_archive"})


def _audit(event: str, args) -> None:
    if event not in _EV_ALL:
        return
    if event == "open":
        path, mode = args[0], args[1]
        flags = args[2] if len(args) > 2 else 0
        if isinstance(mode, str):
            if not any(ch in mode for ch in "wax+"):
                return
        elif not (isinstance(flags, int) and flags & _WRITE_FLAGS):
            return
        if _in_roots(_real(path)):
            _violation("open(write)", path)
    elif event == "os.mkdir":                            # args: path, mode, dir_fd
        loc = _loc(args[0], _arg(args, 2))
        if _in_roots(loc) and not os.path.isdir(loc):    # mkdir(exist_ok=True) of an existing v1 dir is a no-op
            _violation(event, loc)
    elif event in _EV_ENTRY:                             # os.remove / os.rmdir: path, dir_fd; shutil.rmtree: path, dir_fd
        loc = _loc(args[0], _arg(args, 1))
        if _in_roots(loc):
            _violation(event, loc)
    elif event in _EV_BOTH_ENTRY:                        # os.rename: src, dst, src_dir_fd, dst_dir_fd; shutil.move: src, dst
        for k in (0, 1):
            loc = _loc(args[k], _arg(args, k + 2) if event == "os.rename" else None)
            if _in_roots(loc):
                _violation(event, loc)
    elif event in ("os.symlink", "os.link"):             # the LOCATION of the new entry, never the link target
        loc = _loc(args[1], _arg(args, 2 if event == "os.symlink" else 3))   # symlink: dir_fd; link: dst_dir_fd
        if _in_roots(loc):
            _violation(event, loc)
    elif event in _EV_DST:
        if _in_roots(_real(args[1])) or _in_roots(_loc(args[1])):
            _violation(event, args[1])
    elif event == "shutil.make_archive":
        if _in_roots(_loc(args[0])):
            _violation(event, args[0])
    elif event == "shutil.unpack_archive":
        dst = args[1] if len(args) > 1 and args[1] is not None else os.getcwd()
        if _in_roots(_real(dst)):
            _violation(event, dst)
    elif _in_roots(_real(args[0])):                      # _EV_FOLLOW
        _violation(event, args[0])


def install_write_guard() -> None:
    """sys.addaudithook, idempotent. Raises PermissionError (and appends one line to
    MAIN_LOGS/write_guard_violations.log) when a Python-level write targets the plan_v1 tree: `open` for writing
    (str mode with any of "wax+", or mode None with write flags: os.open / importlib's pyc writer), `os.mkdir` of a
    directory that does not exist yet, rename / remove / rmdir / truncate / chmod / chown / utime, hard and
    symbolic links CREATED inside plan_v1 (a link elsewhere that points into plan_v1 is fine) and shutil
    destinations (relative paths with dir_fd are resolved against that directory). C-level writers (cv2.imwrite,
    pyarrow, torch.save, ultralytics) are not audited: they go through guard_write(). Not audited either:
    os.open(rel, dir_fd=...), os.mkfifo / os.mknod, child processes - the Stage-0 manifest is the backstop."""
    if _GUARD["installed"]:
        return
    sys.addaudithook(_audit)
    _GUARD["installed"] = True


def guard_write(path) -> Path:
    """Raise PermissionError if `path` resolves into plan_v1; returns Path(path). Call before every C-level write."""
    if under_v1(path) or _in_roots(_loc(path)):
        _violation("guard_write", path)
    return Path(path)


install_write_guard()                                    # step 3

# step 4 ------------------------------------------------------------------------------------------------------
_src = str(V2_CODE / "src")
if _src in sys.path:
    sys.path.remove(_src)
sys.path.insert(0, _src)
if str(V1_SRC) not in sys.path:
    sys.path.append(str(V1_SRC))

import common as C  # noqa: E402  (v1 common, re-exported: geometry, key_of, parse_key, load_gt, ...)

if Path(C.__file__).resolve().parent != V1_SRC.resolve():
    raise RuntimeError(f"v2common: `common` was imported from {C.__file__}, expected {V1_SRC} (a v1 module was "
                       f"imported before v2common, or another `common.py` shadows it on sys.path) - rule R2")
if C.PLAN_MAIN.resolve() != V1.resolve() or C.PLAN.resolve() != V2.resolve():
    raise RuntimeError(f"v2common: v1 common resolved PLAN_MAIN={C.PLAN_MAIN} PLAN={C.PLAN}, expected {V1} / {V2} "
                       f"(`common` was imported before v2common with another environment) - rule R2")

SMOKE: bool = bool(C.SMOKE)


# ----------------------------------------------------------------------------- folds (section 4.1, R8)
def folds_path() -> Path:
    return V2_SPLITS / "folds_v2_strict.json"


@lru_cache(maxsize=1)
def _folds_json() -> dict:
    p = folds_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run Stage 0 first: `bash src/run_v2.sh --only 0` "
                                f"(python src/s0v2_setup.py)")
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def fold_of() -> dict:
    """stem -> strict fold 0..n_folds-1 (0 of the 166 scene segments is split across folds)."""
    return {s: int(f) for s, f in _folds_json()["fold_of"].items()}


@lru_cache(maxsize=1)
def segment_of() -> dict:
    """stem -> "Gxx_sNNN" (the atomic unit of the strict folds)."""
    return dict(_folds_json()["meta"]["segment_of"])


@lru_cache(maxsize=1)
def v1_fold_of() -> dict:
    """stem -> v1 fold (INH/v1_folds.json). ONLY for the inherited EO re-fusion (R8)."""
    return {s: int(f) for s, f in json.loads(inh("v1_folds.json").read_text(encoding="utf-8"))["fold_of"].items()}


def bootstrap() -> None:
    """Idempotent. (a) v1 `common.fold_of` / `common.fold_stems` read the strict folds in this process;
    (b) write guard; (c) one OpenCV thread in pool workers. Also the initializer of V.pool()."""
    C.folds_path = folds_path
    C.fold_of.cache_clear()
    install_write_guard()
    import multiprocessing as mp
    if mp.parent_process() is not None:
        import cv2
        cv2.setNumThreads(1)


bootstrap()                                              # step 5


def pool(workers: int):
    """Spawn-context process pool whose workers import v2common first (strict folds + write guard). Never fork
    after OpenCV / CUDA use (R5)."""
    import multiprocessing as mp
    return mp.get_context("spawn").Pool(max(1, int(workers)), initializer=bootstrap)


# ----------------------------------------------------------------------------- config
def deep_merge(a: dict, b: dict) -> dict:
    """Recursive dict merge (b wins; non-dict values and lists are replaced). Inputs are not modified."""
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _expand_schedule(c: dict, name: str) -> dict:
    sch_all = c.get("schedules") or {}
    if name not in sch_all:
        raise ValueError(f"v2.yaml: unknown schedule {name!r} (available: {sorted(sch_all)})")
    sch = sch_all[name]
    try:
        over = {
            "stage2": {"r1": {"epochs": dict(sch["r1"]["epochs"])},
                       "r2": {"mode": sch["r2"]["mode"], "epochs": dict(sch["r2"]["epochs"])}},
            "stage3": {"epochs": sch["s3"]["epochs"], "normals_per_epoch": sch["s3"]["normals_per_epoch"],
                       "archs": {"swin": {"batch": sch["s3"]["swin_batch"]}}},
            "stage4": {"vlm": {"mode": sch["vlm"]["mode"], "test_adapters": list(sch["vlm"]["test_adapters"])}},
        }
    except KeyError as e:
        raise ValueError(f"v2.yaml: schedules.{name} lacks key {e} (needs r1.epochs, r2.{{mode,epochs}}, "
                         f"s3.{{epochs,normals_per_epoch,swin_batch}}, vlm.{{mode,test_adapters}})") from None
    c = deep_merge(c, over)
    # list / per-branch dict values must be REPLACED, not merged with stale keys of the file section
    c["stage2"]["r1"]["epochs"] = over["stage2"]["r1"]["epochs"]
    c["stage2"]["r2"]["epochs"] = over["stage2"]["r2"]["epochs"]
    c["schedule"] = name
    return c


@lru_cache(maxsize=1)
def cfg() -> dict:
    """V2_CODE/configs/v2.yaml. Layers, in this order: file -> `smoke:` section deep-merged (when SMOKE; this also
    replaces entries of `schedules`) -> schedules[<schedule>] expansion (env AICUP_V2_SCHEDULE overrides `schedule`)
    -> $AICUP_V2_SET (JSON dict, deep-merged last). Treat the result as read-only."""
    import yaml
    p = V2_CODE / "configs" / "v2.yaml"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (plan_v2 configuration)")
    c = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(c, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    name = os.environ.get("AICUP_V2_SCHEDULE") or c.get("schedule") or "reduced"
    if SMOKE:
        if name != "reduced":
            raise ValueError(f"AICUP_SMOKE=1 supports only schedule 'reduced' (got {name!r}): only "
                             f"smoke.schedules.reduced exists")
        if isinstance(c.get("smoke"), dict):
            c = deep_merge(c, c["smoke"])
    c = _expand_schedule(c, name)
    extra = os.environ.get("AICUP_V2_SET", "").strip()
    if extra:
        try:
            d = json.loads(extra)
        except json.JSONDecodeError as e:
            raise ValueError(f"AICUP_V2_SET is not valid JSON: {e}") from None
        if not isinstance(d, dict):
            raise ValueError("AICUP_V2_SET must be a JSON object")
        c = deep_merge(c, d)
    return c


def n_folds() -> int:
    return int(cfg().get("n_folds", C.N_FOLDS))


def run_folds() -> list:
    """Folds of the run: [0..n_folds-1]; SMOKE: cfg.smoke_folds."""
    if SMOKE:
        return [int(f) for f in cfg().get("smoke_folds", [0, 1])]
    return list(range(n_folds()))


def pl_fold(stem: str) -> int:
    """Pseudo-label cross-fit fold of a TEST stem (deterministic, independent of the process hash seed)."""
    return zlib.crc32(stem.encode("utf-8")) % n_folds()


@lru_cache(maxsize=1)
def _anomaly_counts() -> dict:
    gt = C.load_gt()
    return {s: (sum(o["label"] == "crack" for o in gt[C.key_of("train", "EO", s)]),
                sum(o["label"] == "hotspot" for o in gt[C.key_of("train", "IR", s)])) for s in C.stems("train")}


def _smoke_pick(stem_list, n: int, salt: int) -> list:
    """v1 stage2_data._smoke_pick rule on the strict folds: deterministic subset of n stems, anomaly stems first
    (up to n//4 crack images, then up to n//4 hotspot images), the rest drawn at random."""
    import numpy as np
    stem_list = sorted(stem_list)
    if len(stem_list) <= n:
        return stem_list
    rng = np.random.default_rng([int(cfg().get("seed", 2026)), 777, salt])
    cnt = _anomaly_counts()
    pick: list = []
    for j in (0, 1):
        cand = [s for s in stem_list if cnt[s][j] > 0 and s not in pick]
        pick += [cand[i] for i in rng.permutation(len(cand))[:min(len(cand), n // 4)]]
    rest = [s for s in stem_list if s not in pick]
    pick += [rest[i] for i in rng.permutation(len(rest))[:max(0, n - len(pick))]]
    return sorted(pick)


@lru_cache(maxsize=16)
def _fold_lists(fold: int) -> tuple:
    fo = fold_of()
    if fold not in range(n_folds()):
        raise ValueError(f"fold {fold} outside 0..{n_folds() - 1}")
    tr = sorted(s for s, f in fo.items() if f != fold)
    va = sorted(s for s, f in fo.items() if f == fold)
    if SMOKE:
        n = int(cfg().get("smoke_fold_stems", 40))
        tr, va = _smoke_pick(tr, n, 10 + fold), _smoke_pick(va, n, 20 + fold)
    return tuple(tr), tuple(va)


def fold_lists(fold: int) -> tuple:
    """(train_stems, val_stems) of a strict fold. SMOKE: each cut to cfg.smoke_fold_stems (anomaly stems first)."""
    tr, va = _fold_lists(int(fold))
    return list(tr), list(va)


@lru_cache(maxsize=1)
def _test_stems() -> tuple:
    st = list(C.stems("test"))
    if not SMOKE:
        return tuple(st)
    h = int(cfg().get("smoke_fold_stems", 40)) // 2
    pseudo = [s for s in st if is_pseudo(C.key_of("test", "IR", s))]
    gray = [s for s in st if not is_pseudo(C.key_of("test", "IR", s))]
    return tuple(sorted(gray[:h] + pseudo[:h]))


def test_stems() -> list:
    """Test stems of the run. SMOKE: the first smoke_fold_stems//2 gray + smoke_fold_stems//2 pseudo-colour stems."""
    return list(_test_stems())


# ----------------------------------------------------------------------------- domains (section 3)
@lru_cache(maxsize=1)
def _palette_info() -> dict:
    p = V1_CACHE / "ir_palette_info.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (v1 Stage 1 product; needed to tell gray from pseudo-colour IR)")
    return json.loads(p.read_text(encoding="utf-8"))


def is_pseudo(key: str) -> bool:
    """True iff `key` is a pseudo-colour IR image (v1 ir_palette_info). EO keys -> False."""
    if C.parse_key(key)[1] != "IR":
        return False
    info = _palette_info()
    if key not in info:
        raise KeyError(f"{key} not in {V1_CACHE / 'ir_palette_info.json'}")
    return bool(info[key]["pseudo"])


def domain_of(key: str, view: str = "orig") -> str:
    """EO key -> "EO". IR key: view "agc" -> "IR_pseudo"; else pseudo-colour image -> "IR_pseudo", gray -> "IR_gray"."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if C.parse_key(key)[1] == "EO":
        return "EO"
    if view == "agc":
        return "IR_pseudo"
    return "IR_pseudo" if is_pseudo(key) else "IR_gray"


def mod_of(domain: str) -> str:
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}, got {domain!r}")
    return "EO" if domain == "EO" else "IR"


# ----------------------------------------------------------------------------- IR images (R6)
_AGC_KINDS = {"agc_gray", "agc_rgb", "detrend3_agc", "pure_gray_agc"}
_KIND_1CH = {"gray", "agc_gray"}
_KIND_STEP = {"gray": "plan_v1 Stage 1 (read-only v1 cache)", "detrend3": "S1_cache", "pure_gray": "S1_cache",
              "agc_gray": "S1_cache", "agc_rgb": "S1_cache", "detrend3_agc": "S1_cache", "pure_gray_agc": "S1_cache"}


def ir_path(kind: str, split: str, stem: str) -> Path:
    """Cache path of an IR image representation (section 1.2). AGC kinds exist for train only."""
    if kind not in IR_KINDS:
        raise ValueError(f"kind must be one of {IR_KINDS}, got {kind!r}")
    if split not in C.SPLIT_NAMES:
        raise ValueError(f"split must be one of {C.SPLIT_NAMES}, got {split!r}")
    if kind in _AGC_KINDS and split != "train":
        raise ValueError(f"IR kind {kind!r} (AGC copy) exists for split 'train' only, got {split!r}")
    if kind == "gray":
        return V1_CACHE / "ir_gray" / split / f"{stem}.png"
    if kind == "detrend3":
        return V2_CACHE / "ir_detrend3" / split / f"{stem}.png"
    if kind == "pure_gray":
        return V2_CACHE / "ir_pure_gray" / split / f"{stem}.png"
    if kind == "agc_gray":
        return V2_CACHE / "ir_agc" / "gray" / "train" / f"{stem}.png"
    if kind == "agc_rgb":
        return V2_CACHE / "ir_agc" / "rgb" / "train" / f"{stem}.jpg"
    if kind == "detrend3_agc":
        return V2_CACHE / "ir_detrend3_agc" / "train" / f"{stem}.png"
    return V2_CACHE / "ir_pure_gray_agc" / "train" / f"{stem}.png"


def view_kind(base: str, view: str) -> str:
    """("gray", "agc") -> "agc_gray"; ("detrend3", "agc") -> "detrend3_agc"; ("pure_gray", "agc") ->
    "pure_gray_agc"; (base, "orig") -> base."""
    if base not in ("gray", "detrend3", "pure_gray"):
        raise ValueError(f"base must be gray | detrend3 | pure_gray, got {base!r}")
    if view == "orig":
        return base
    if view == "agc":
        return "agc_gray" if base == "gray" else f"{base}_agc"
    raise ValueError(f"view must be one of {VIEWS}, got {view!r}")


def load_ir(kind: str, split: str, stem: str):
    """1-channel kinds (gray, agc_gray): HxW uint8; 3-channel kinds: HxWx3 uint8 in STORED channel order
    (cv2.imread, no conversion). Raises FileNotFoundError - never falls back to the raw image (R6)."""
    import cv2
    p = ir_path(kind, split, stem)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (IR cache '{kind}', produced by {_KIND_STEP[kind]})")
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE if kind in _KIND_1CH else cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"{p} exists but cannot be decoded (truncated file? re-run {_KIND_STEP[kind]})")
    return im


def load_ir_rgb(split: str, stem: str, view: str = "orig"):
    """RGB image for the white-core feature: orig -> the raw IR jpg; agc -> the pseudo-colour JPEG of the AGC copy."""
    if view == "orig":
        return C.read_rgb(C.raw_path(split, "IR", stem))
    if view == "agc":
        p = ir_path("agc_rgb", split, stem)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing (IR cache 'agc_rgb', produced by S1_cache)")
        return C.read_rgb(p)
    raise ValueError(f"view must be one of {VIEWS}, got {view!r}")


def load_mask(split: str, mod: str, stem: str):
    """Cleaned v1 foreground mask (bool HxW). Unlike v1 load_mask it fails loudly when the mask file is missing."""
    p = C.mask_path(split, mod, stem)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (v1 Stage-1 mask; v2 never falls back to the raw foreground)")
    return C.load_mask(split, mod, stem)


def imwrite(path, arr, quality: int = 95) -> None:
    """guard_write + atomic image write (temp name includes os.getpid()). `arr` is RGB (HxWx3; stored BGR on disk
    like v1) or gray (HxW). PNG (lossless, compression 3) by default; .jpg/.jpeg use `quality`."""
    import cv2
    path = guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    else:
        raise ValueError(f"imwrite: unsupported extension {path.suffix!r} ({path})")
    if arr.ndim == 3:
        if arr.shape[2] != 3:
            raise ValueError(f"imwrite: expected HxW or HxWx3, got shape {arr.shape}")
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim != 2:
        raise ValueError(f"imwrite: expected HxW or HxWx3, got shape {arr.shape}")
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        if not cv2.imwrite(str(tmp), arr, params):
            raise IOError(f"cv2.imwrite failed for {tmp}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# ----------------------------------------------------------------------------- tables / json
_PRODUCERS = (                                           # (substring of the posix path, producing step)
    ("/inherited/", "S0_setup (python src/s0v2_setup.py --steps links)"),
    ("folds_v2_strict", "S0_setup"),
    ("ir_detrend_info", "S1_cache"), ("agc_info", "S1_cache"),
    ("thermal_v3_", "S1_thermal"),
    ("pseudo_labels_ir/", "S2_pseudo"),
    ("/parts/det_raw_polys/", "S2_r{1,2}_{oof,test}_{branch}_f{k} (s2v2_detect.py --steps infer_*)"),
    ("/r1/candidates", "S2_r1_cands"),
    ("det_raw_polys", "S2_r2_merge"),
    ("candidates", "S2_cands"),
    ("/crops/", "S3_crops"),
    ("crop_cls_", "S3_assemble"),
    ("stage4_features", "S4_features"), ("stage4_clf_probs", "S4_clf"), ("stage4_vlm_probs", "S4_vlm_merge"),
    ("/stage4/vlm_a", "S4_vlm_a{j}"),
    ("reason_mbr", "S4_mbr"),
    ("fill_request", "S5_plan"), ("submit_plan", "S5_plan"),
    ("stage5_pred_meta_", "S5_search (oof) / S5_submit (test)"), ("stage5_", "S5_search"),
)


def producer_of(path) -> str:
    """Name of the run_v2.sh step that produces `path` (for error messages)."""
    s = Path(path).as_posix()
    for pat, step in _PRODUCERS:
        if pat in s:
            return step
    return "an earlier pipeline step (see SCHEMAS_V2.md section 10)"


def save_df(df, path) -> None:
    """guard_write + v1 common.save_df (atomic parquet write)."""
    C.save_df(df, guard_write(path))


def load_df(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - produced by step {producer_of(p)}")
    return C.load_df(p)


def write_json(path, obj) -> None:
    """guard_write + v1 common.write_json(path, obj) (atomic). Argument order as v1: PATH first."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"write_json(path, obj): path must be a path, got {type(path).__name__} (arguments swapped?)")
    C.write_json(guard_write(path), obj)


def read_json(path):
    return C.read_json(path)


def tbl(which: str, name: str, round: int | None = None) -> Path:
    """which in {"oof", "test"} -> (OOF | TEST) / [f"r{round}" /] f"{name}.parquet"."""
    if which not in ("oof", "test"):
        raise ValueError(f"which must be 'oof' or 'test', got {which!r}")
    base = OOF if which == "oof" else TEST
    if round is not None:
        base = base / f"r{int(round)}"
    return base / f"{name}.parquet"


def inh(name: str) -> Path:
    """INH/<name> (a path below a Stage-0 symlink into plan_v1); raises if the link or its target is missing."""
    p = INH / name
    if not p.exists():
        state = "is a dangling symlink" if p.is_symlink() else "does not exist"
        raise FileNotFoundError(f"{p} {state} - run Stage 0 (`python src/s0v2_setup.py --steps links`); the v1 "
                                f"asset behind it must exist under {V1}")
    return p


def require_gpu_lock() -> None:
    """GPU scripts call this first (R4): the caller must hold /tmp/aicup_gpu.lock."""
    if os.environ.get("AICUP_GPU_LOCK_HELD") != "1":
        raise RuntimeError(f"GPU step started without the shared GPU lock. Run it through `bash src/run_v2.sh`, or "
                           f"by hand as: flock {GPU_LOCK_FILE} env AICUP_GPU_LOCK_HELD=1 python ...")


timed = C.timed                                          # logs/timing.jsonl under V2
mark_done = C.mark_done                                  # V2/logs/<stage>.DONE
is_done = C.is_done
