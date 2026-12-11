# -*- coding: utf-8 -*-
"""CPU unit tests of src/v2common.py (SCHEMAS_V2.md sections 1.1-1.2, WP-A). Synthetic data only, temp AICUP_ROOT.

    python tests/test_v2common.py          # or: python -m pytest -q tests/test_v2common.py
"""
import _env

ROOT = _env.setup()

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import v2common as V  # noqa: E402

C = V.C


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _ok(r):
    assert r.returncode == 0, f"subprocess failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[-3000:]}"
    return r.stdout


def _shell(cmd: str):
    """Mutate the fake plan_v1 from OUTSIDE this interpreter (the write guard forbids it in-process)."""
    subprocess.run(["sh", "-c", cmd], check=True)


def _probe(x):                                           # runs in a V.pool worker
    import multiprocessing as mp
    import cv2
    return (x * 2, str(C.folds_path()), V._GUARD["installed"], cv2.getNumThreads(), mp.parent_process() is not None,
            os.environ.get("PYTHONDONTWRITEBYTECODE"), sys.dont_write_bytecode)


# ----------------------------------------------------------------------------- roots
def test_path_separation():
    assert V.ROOT == ROOT
    assert V.V1 == ROOT / "plan_v1" and V.V2 == ROOT / "plan_v2" and V.V2_MAIN == V.V2
    assert V.V2.resolve() != V.V1.resolve()
    assert C.PLAN_MAIN == V.V1 and C.PLAN == V.V2
    assert C.OOF == V.OOF and C.TEST_PREDS == V.TEST and C.CKPT == V.CKPT and C.LOGS == V.LOGS
    assert C.CACHE == V.V1_CACHE and V.V2_CACHE == V.V2_MAIN / "cache" and V.V2_CACHE != C.CACHE
    assert V.SCRATCH == V.V2 / "cache" / "scratch" and V.INH == V.V2_MAIN / "inherited"
    assert V.PL_DIR == V.V2 / "cache" / "pseudo_labels_ir"               # run-specific, never the shared V2_CACHE
    assert V.V1_SRC == _env.V1_SRC and V.V2_CODE == _env.V2_CODE
    assert sys.path[0] == str(V.V2_CODE / "src") or str(V.V2_CODE / "src") in sys.path[:3]
    assert Path(C.__file__).resolve().parent == V.V1_SRC.resolve()
    assert V.SMOKE is False
    assert V.DOMAINS == ("EO", "IR_gray", "IR_pseudo") and V.VIEWS == ("orig", "agc")
    assert V.BRANCHES == ("seg", "obb", "obbg") and len(V.IR_KINDS) == 7


def test_import_refused_when_plan_is_v1():
    r = _env.run_py("print('IMPORTED')", pre="import os; os.environ['AICUP_PLAN'] = str(ROOT / 'plan_v1')")
    assert r.returncode != 0 and "IMPORTED" not in r.stdout
    assert "RuntimeError" in r.stderr and "read-only" in r.stderr, r.stderr[-800:]
    # ... also through a symlink alias of plan_v1
    r = _env.run_py("print('IMPORTED')",
                    pre="import os; (ROOT / 'plan_v1').mkdir(); os.symlink(ROOT / 'plan_v1', ROOT / 'alias'); "
                        "os.environ['AICUP_PLAN'] = str(ROOT / 'alias')")
    assert r.returncode != 0 and "RuntimeError" in r.stderr, r.stderr[-800:]


def test_import_refused_without_v1_tree():
    r = _env.run_py("print('IMPORTED')", pre="import os; os.environ.pop('AICUP_ALLOW_EMPTY_V1')")
    assert r.returncode != 0 and "IMPORTED" not in r.stdout
    assert "RuntimeError" in r.stderr and "plan_v1" in r.stderr, r.stderr[-800:]
    # nothing may have been created inside the (absent) v1 tree by the failed import
    r = _env.run_py("", pre="import os, sys; os.environ.pop('AICUP_ALLOW_EMPTY_V1')\n"
                            "try:\n    import v2common\nexcept RuntimeError:\n"
                            "    print('V1_EXISTS', (ROOT / 'plan_v1').exists()); sys.exit(0)")
    assert "V1_EXISTS False" in _ok(r)


_PRE_REAL_V1 = ("import os\nfor d in ('cache', 'splits'):\n    (ROOT / 'plan_v1' / d).mkdir(parents=True, exist_ok=True)\n"
                "os.environ.pop('AICUP_ALLOW_EMPTY_V1')\n")      # a tree that looks like the real one


def test_smoke_never_lands_in_main_tree():
    """Regression: AICUP_SMOKE=1 without AICUP_PLAN used to default to the MAIN plan_v2 tree."""
    out = _ok(_env.run_py("print('PLAN', V.V2, V.SMOKE, V.PL_DIR)", env={"AICUP_SMOKE": "1"},
                          pre=_PRE_REAL_V1 + "os.environ.pop('AICUP_PLAN')\n"))
    plan = out.split()[1]
    assert plan.endswith("/plan_v2_smoke") and "True" in out, out
    assert out.split()[3] == plan + "/cache/pseudo_labels_ir", out
    r = _env.run_py("print('IMPORTED')", env={"AICUP_SMOKE": "1"},
                    pre=_PRE_REAL_V1 + "os.environ['AICUP_PLAN'] = str(ROOT / 'plan_v2')\n")
    assert r.returncode != 0 and "IMPORTED" not in r.stdout
    assert "RuntimeError" in r.stderr and "AICUP_SMOKE=1" in r.stderr and "MAIN" in r.stderr, r.stderr[-800:]
    # the full default is unchanged, and the smoke child of the test environment gets its own tree
    out = _ok(_env.run_py("print('PLAN', V.V2, V.SMOKE)", pre=_PRE_REAL_V1 + "os.environ.pop('AICUP_PLAN')\n"))
    assert out.split()[1].endswith("/plan_v2") and "False" in out, out
    out = _ok(_env.run_py("print('PLAN', V.V2, V.V2_MAIN)", env={"AICUP_SMOKE": "1"}))
    assert out.split()[1].endswith("/plan_v2_smoke") and out.split()[2].endswith("/plan_v2"), out


def test_write_guard_dir_fd():
    """Regression: entry operations given relative to a dir_fd inside plan_v1 were judged against the cwd."""
    v1 = V.V1
    _shell(f"echo hi > '{v1}/cache/fd_r.txt'")
    fd = os.open(v1 / "cache", os.O_RDONLY)
    out = os.open(ROOT, os.O_RDONLY)
    try:
        (ROOT / "fd_src.txt").write_text("x")
        raises(PermissionError, os.mkdir, "fd_sub", dir_fd=fd)
        raises(PermissionError, os.remove, "fd_r.txt", dir_fd=fd)
        raises(PermissionError, os.unlink, "fd_r.txt", dir_fd=fd)
        raises(PermissionError, os.rmdir, "fd_r.txt", dir_fd=fd)
        raises(PermissionError, os.rename, "fd_src.txt", "fd_moved.txt", src_dir_fd=out, dst_dir_fd=fd)
        raises(PermissionError, os.rename, "fd_r.txt", "fd_gone.txt", src_dir_fd=fd, dst_dir_fd=out)
        raises(PermissionError, os.symlink, str(ROOT), "fd_link", dir_fd=fd)
        raises(PermissionError, os.link, "fd_src.txt", "fd_hard", src_dir_fd=out, dst_dir_fd=fd)
        assert sorted(os.listdir(v1 / "cache")) == sorted(set(os.listdir(v1 / "cache")) | {"fd_r.txt"})
        assert not any(n in os.listdir(v1 / "cache") for n in ("fd_sub", "fd_moved.txt", "fd_link", "fd_hard"))
        assert (v1 / "cache" / "fd_r.txt").read_text() == "hi\n" and (ROOT / "fd_src.txt").exists()
        os.mkdir("fd_ok", dir_fd=out)                    # the same calls outside plan_v1 are untouched
        os.rename("fd_src.txt", "fd_src2.txt", src_dir_fd=out, dst_dir_fd=out)
        os.remove("fd_src2.txt", dir_fd=out)
        os.rmdir("fd_ok", dir_fd=out)
    finally:
        os.close(fd)
        os.close(out)


def test_check_stat_helpers_ignore_eo():
    """Regression: per-domain submit stats with an EO block made the IR hedge-rate / VLM-cover rules fire."""
    import v2_run_stage as R
    node = {"hedge_rate": {"EO": 0.05, "IR_gray": 0.0, "IR_pseudo": 0.0},
            "domains": {"EO": {"hedge_rate": 0.05, "vlm_cover": 0.0, "contradictions": 0},
                        "IR_gray": {"hedge_rate": 0.0, "vlm_cover": 1.0, "contradictions": 0},
                        "IR_pseudo": {"hedge_rate": float("nan"), "vlm_cover": None, "contradictions": 0}}}
    hr = R._nums(R._find_values(node, "hedge_rate", skip=("EO",)), skip=("EO",))
    assert hr == [0.0, 0.0, 0.0], hr                      # EO values and the NaN (no denominator) are dropped
    assert R._nums(R._find_values(node, "vlm_cover", skip=("EO",)), skip=("EO",)) == [1.0]
    assert R._nums(R._find_values(node, "contradictions")) == [0.0, 0.0, 0.0]
    assert sorted(R._nums(R._find_values(node, "hedge_rate"))) == [0.0, 0.0, 0.0, 0.05, 0.05]
    assert R._file_node({"files": {"sub_v2_primary.json": node}}, "primary") is node
    assert R._file_node({"primary": node}, "primary") is node and R._file_node({"x": 1}, "primary") is None


# ----------------------------------------------------------------------------- write guard
def test_write_guard_blocks_v1_writes():
    v1 = V.V1
    assert (v1 / "cache").is_dir()
    n0 = len(V.VIOLATION_LOG.read_text().splitlines()) if V.VIOLATION_LOG.exists() else 0
    raises(PermissionError, open, v1 / "x", "w")
    raises(PermissionError, open, str(v1 / "x"), "ab")
    raises(PermissionError, open, v1 / "cache" / "x.bin", "r+b")
    raises(PermissionError, os.open, v1 / "x", os.O_WRONLY | os.O_CREAT)
    raises(PermissionError, os.open, str(v1 / "x"), os.O_RDWR | os.O_CREAT, 0o644)
    raises(PermissionError, os.mkdir, v1 / "newdir")
    raises(PermissionError, (v1 / "a" / "b").mkdir, parents=True, exist_ok=True)
    raises(PermissionError, (v1 / "touched").touch)
    assert not (v1 / "x").exists() and not (v1 / "newdir").exists() and not (v1 / "a").exists()
    assert sorted(p.name for p in v1.iterdir()) == ["cache", "splits"]
    # NOT on mkdir(exist_ok=True) of an existing v1 directory (v1 code does that everywhere)
    (v1 / "cache").mkdir(parents=True, exist_ok=True)
    os.makedirs(v1 / "splits", exist_ok=True)
    # reads are free
    _shell(f"echo hi > '{v1}/cache/r.txt'")
    assert open(v1 / "cache" / "r.txt").read() == "hi\n"
    assert os.listdir(v1 / "cache") == ["r.txt"]
    fd = os.open(v1 / "cache" / "r.txt", os.O_RDONLY)
    os.close(fd)
    # every other mutation of an existing v1 file
    raises(PermissionError, os.remove, v1 / "cache" / "r.txt")
    raises(PermissionError, (v1 / "cache" / "r.txt").unlink)
    raises(PermissionError, os.rename, v1 / "cache" / "r.txt", ROOT / "moved.txt")
    raises(PermissionError, os.replace, ROOT / "nope.txt", v1 / "cache" / "r.txt")
    raises(PermissionError, os.truncate, v1 / "cache" / "r.txt", 0)
    raises(PermissionError, os.chmod, v1 / "cache" / "r.txt", 0o600)
    raises(PermissionError, os.rmdir, v1 / "splits")
    raises(PermissionError, shutil.rmtree, v1 / "cache")
    raises(PermissionError, os.symlink, ROOT, v1 / "cache" / "link_inside")
    (ROOT / "src.txt").write_text("x")
    raises(PermissionError, shutil.copyfile, ROOT / "src.txt", v1 / "cache" / "copy.txt")
    raises(PermissionError, shutil.copy, ROOT / "src.txt", v1 / "cache")
    raises(PermissionError, shutil.move, ROOT / "src.txt", v1 / "cache" / "moved.txt")
    assert open(v1 / "cache" / "r.txt").read() == "hi\n" and os.listdir(v1 / "cache") == ["r.txt"]
    assert (ROOT / "src.txt").exists()
    # helpers for C-level writers
    raises(PermissionError, V.guard_write, v1 / "oof" / "t.parquet")
    raises(PermissionError, V.write_json, v1 / "cache" / "j.json", {"a": 1})
    raises(PermissionError, V.imwrite, v1 / "cache" / "i.png", np.zeros((4, 4), np.uint8))
    import pandas as pd
    raises(PermissionError, V.save_df, pd.DataFrame({"a": [1]}), v1 / "oof" / "t.parquet")
    assert V.guard_write(V.OOF / "t.parquet") == V.OOF / "t.parquet"
    assert V.under_v1(v1 / "cache" / "r.txt") and V.under_v1(v1) and not V.under_v1(V.V2 / "x")
    lines = V.VIOLATION_LOG.read_text().splitlines()
    assert len(lines) - n0 >= 20 and "open(write)" in "\n".join(lines) and "os.mkdir" in "\n".join(lines)


def test_write_guard_allows_links_and_siblings():
    v1 = V.V1
    V.INH.mkdir(parents=True, exist_ok=True)
    link = V.INH / "l"
    if link.is_symlink():
        os.remove(link)
    os.symlink(v1 / "cache", link)                       # NOT blocked: the link lives outside plan_v1
    assert link.is_symlink() and V.under_v1(link) and V.under_v1(link / "anything.bin")
    raises(PermissionError, open, link / "through_link.txt", "w")          # ... but writing THROUGH it is
    raises(PermissionError, V.guard_write, link / "t.parquet")
    raises(PermissionError, os.mkdir, link / "sub")
    assert not (v1 / "cache" / "through_link.txt").exists()
    os.replace(link, V.INH / "l2")                       # renaming / removing the link itself is fine
    os.remove(V.INH / "l2")
    assert not (V.INH / "l2").is_symlink() and (v1 / "cache").is_dir()
    # a sibling tree whose name merely starts with "plan_v1" is not protected (never a string-prefix test)
    sib = ROOT / "plan_v1_smoke"
    sib.mkdir(exist_ok=True)
    (sib / "x").write_text("ok")
    assert not V.under_v1(sib / "x") and (sib / "x").read_text() == "ok"
    os.remove(sib / "x")
    V.install_write_guard(); V.install_write_guard()     # idempotent
    V.bootstrap()


def test_no_bytecode_in_v1_src():
    """Importing v1 modules through v2common leaves no __pycache__ in the v1 tree, even without -B / the env var."""
    tmp = Path(tempfile.mkdtemp(prefix="aicup_v2_pyc_"))
    try:
        (tmp / "plan_v2x" / "src").mkdir(parents=True)
        (tmp / "plan_v1" / "src").mkdir(parents=True)
        (tmp / "plan_v1" / "cache").mkdir()
        (tmp / "plan_v1" / "splits").mkdir()
        shutil.copy(V.V2_CODE / "src" / "v2common.py", tmp / "plan_v2x" / "src" / "v2common.py")
        shutil.copy(V.V1_SRC / "common.py", tmp / "plan_v1" / "src" / "common.py")
        (tmp / "plan_v1" / "src" / "v1mod.py").write_text("import common\nVALUE = 41 + 1\n")
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONDONTWRITEBYTECODE", "AICUP_PLAN", "AICUP_ALLOW_EMPTY_V1", "AICUP_V1_SRC",
                            "AICUP_TEST_ROOT", "AICUP_SMOKE")}
        env["AICUP_ROOT"] = str(tmp)
        code = ("import sys, os\n"
                f"sys.path.insert(0, {str(tmp / 'plan_v2x' / 'src')!r})\n"
                "import v2common as V\nimport v1mod\n"
                "assert v1mod.VALUE == 42 and sys.dont_write_bytecode and os.environ['PYTHONDONTWRITEBYTECODE'] == '1'\n"
                "assert V.V1_SRC == V.ROOT / 'plan_v1' / 'src' and V.under_v1(v1mod.__file__)\n"
                "print('OK', V.V2)")
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]
        junk = [str(p) for p in (tmp / "plan_v1").rglob("*") if p.name == "__pycache__" or p.suffix == ".pyc"]
        assert not junk, junk
        assert sorted(p.name for p in (tmp / "plan_v1").iterdir()) == ["cache", "splits", "src"]
        assert sorted(p.name for p in (tmp / "plan_v1" / "src").iterdir()) == ["common.py", "v1mod.py"]
    finally:
        shutil.rmtree(tmp)
    # and in this very process: the real v1 sources were imported (common) without a new / rewritten pyc
    assert sys.dont_write_bytecode and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"


# ----------------------------------------------------------------------------- json / tables / images
def test_write_json_order_and_tables():
    p = V.DIAG / "t" / "a.json"
    V.write_json(p, {"x": np.int64(3), "y": [1.5]})
    assert V.read_json(p) == {"x": 3, "y": [1.5]}
    e = raises(TypeError, V.write_json, {"x": 1}, p)     # swapped arguments are caught, not written somewhere odd
    assert "path" in str(e)
    import pandas as pd
    df = pd.DataFrame({"key": ["a", "b"], "v": [1.0, 2.0]})
    V.save_df(df, V.tbl("oof", "candidates", round=1))
    assert V.tbl("oof", "candidates", round=1) == V.OOF / "r1" / "candidates.parquet"
    assert V.tbl("test", "reason_mbr") == V.TEST / "reason_mbr.parquet"
    assert V.load_df(V.tbl("oof", "candidates", 1)).equals(df)
    raises(ValueError, V.tbl, "val", "x")
    e = raises(FileNotFoundError, V.load_df, V.tbl("test", "candidates"))
    assert "S2_cands" in str(e)
    e = raises(FileNotFoundError, V.load_df, V.tbl("test", "candidates", round=1))
    assert "S2_r1_cands" in str(e)
    assert "S3_assemble" in str(raises(FileNotFoundError, V.load_df, V.tbl("oof", "crop_cls_probs")))
    assert "S1_thermal" in str(raises(FileNotFoundError, V.load_df, V.V2_CACHE / "thermal_v3_train_gt.parquet"))
    e = raises(FileNotFoundError, V.inh, "v1_stage4/missing.parquet")
    assert "Stage 0" in str(e)
    (V.INH / "v1_stage4").mkdir(parents=True, exist_ok=True)
    os.symlink(V.V1 / "cache" / "nonexistent.parquet", V.INH / "v1_stage4" / "dangling.parquet")
    assert "dangling" in str(raises(FileNotFoundError, V.inh, "v1_stage4/dangling.parquet"))
    os.remove(V.INH / "v1_stage4" / "dangling.parquet")


def test_ir_paths_and_images():
    assert V.ir_path("gray", "test", "test_001") == V.V1_CACHE / "ir_gray" / "test" / "test_001.png"
    assert V.ir_path("detrend3", "train", "s") == V.V2_CACHE / "ir_detrend3" / "train" / "s.png"
    assert V.ir_path("pure_gray", "test", "s") == V.V2_CACHE / "ir_pure_gray" / "test" / "s.png"
    assert V.ir_path("agc_gray", "train", "s") == V.V2_CACHE / "ir_agc" / "gray" / "train" / "s.png"
    assert V.ir_path("agc_rgb", "train", "s") == V.V2_CACHE / "ir_agc" / "rgb" / "train" / "s.jpg"
    assert V.ir_path("detrend3_agc", "train", "s") == V.V2_CACHE / "ir_detrend3_agc" / "train" / "s.png"
    assert V.ir_path("pure_gray_agc", "train", "s") == V.V2_CACHE / "ir_pure_gray_agc" / "train" / "s.png"
    raises(ValueError, V.ir_path, "agc_gray", "test", "s")
    raises(ValueError, V.ir_path, "thermal", "train", "s")
    raises(ValueError, V.ir_path, "gray", "val", "s")
    assert [V.view_kind(b, "agc") for b in ("gray", "detrend3", "pure_gray")] == \
        ["agc_gray", "detrend3_agc", "pure_gray_agc"]
    assert V.view_kind("detrend3", "orig") == "detrend3"
    raises(ValueError, V.view_kind, "gray", "rt")
    raises(ValueError, V.view_kind, "agc_gray", "agc")
    e = raises(FileNotFoundError, V.load_ir, "detrend3", "train", "nope")
    assert "S1_cache" in str(e)
    raises(FileNotFoundError, V.load_ir, "gray", "train", "nope")          # never a silent raw-image fallback
    raises(FileNotFoundError, V.load_mask, "train", "IR", "nope")
    raises(FileNotFoundError, V.load_ir_rgb, "train", "nope", "agc")
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    V.imwrite(V.ir_path("detrend3", "train", "s1"), rgb)
    got = V.load_ir("detrend3", "train", "s1")
    assert got.shape == (12, 16, 3) and got.dtype == np.uint8
    assert np.array_equal(got, rgb[..., ::-1])           # stored channel order = BGR of the array given as RGB
    g = rng.integers(0, 256, (12, 16), dtype=np.uint8)
    V.imwrite(V.ir_path("agc_gray", "train", "s1"), g)
    assert np.array_equal(V.load_ir("agc_gray", "train", "s1"), g)
    V.imwrite(V.ir_path("pure_gray", "train", "s1"), np.repeat(g[..., None], 3, axis=2))
    assert np.array_equal(V.load_ir("pure_gray", "train", "s1")[..., 1], g)
    V.imwrite(V.ir_path("agc_rgb", "train", "s1"), np.full((12, 16, 3), (200, 100, 50), np.uint8))
    back = V.load_ir_rgb("train", "s1", "agc")
    assert back.shape == (12, 16, 3) and np.abs(back.astype(int) - np.array([200, 100, 50])).max() <= 6
    left = [p.name for p in V.ir_path("detrend3", "train", "s1").parent.iterdir()]
    assert left == ["s1.png"], left                      # no temp file left behind
    raises(ValueError, V.imwrite, V.V2_CACHE / "x.bmp", g)
    raises(ValueError, V.imwrite, V.V2_CACHE / "x.png", np.zeros((2, 2, 4), np.uint8))


def test_gpu_lock():
    old = os.environ.pop("AICUP_GPU_LOCK_HELD", None)
    try:
        e = raises(RuntimeError, V.require_gpu_lock)
        assert "flock /tmp/aicup_gpu.lock" in str(e)
        os.environ["AICUP_GPU_LOCK_HELD"] = "1"
        V.require_gpu_lock()
    finally:
        os.environ.pop("AICUP_GPU_LOCK_HELD", None)
        if old is not None:
            os.environ["AICUP_GPU_LOCK_HELD"] = old


# ----------------------------------------------------------------------------- config
def test_cfg_default_schedule():
    c = V.cfg()
    assert c is V.cfg()
    assert c["schedule"] == "reduced" and c["seed"] == 2026 and c["n_folds"] == 5
    assert c["stage2"]["r1"]["epochs"] == {"seg": 20, "obb": 26, "obbg": 18}
    assert c["stage2"]["r2"]["mode"] == "finetune" and c["stage2"]["r2"]["epochs"] == {"seg": 6, "obb": 6, "obbg": 6}
    assert c["stage2"]["r2"]["close_mosaic"] == 2 and c["stage2"]["r1"]["close_mosaic"]["obb"] == 8
    assert c["stage3"]["epochs"] == 6 and c["stage3"]["normals_per_epoch"] == 4000
    assert c["stage3"]["archs"]["swin"]["batch"] == 16 and c["stage3"]["archs"]["swin"]["input"] == 384
    assert c["stage4"]["vlm"]["mode"] == "reuse_v1" and c["stage4"]["vlm"]["test_adapters"] == [0, 1]
    assert c["stage2"]["branches"]["seg"]["imgsz"] == 1024
    assert V.run_folds() == [0, 1, 2, 3, 4] and V.n_folds() == 5
    assert V.deep_merge({"a": {"b": 1, "c": [1, 2]}, "d": 1}, {"a": {"c": [3]}, "e": 2}) == \
        {"a": {"b": 1, "c": [3]}, "d": 1, "e": 2}
    a = {"a": {"b": 1}}
    V.deep_merge(a, {"a": {"b": 2}})
    assert a == {"a": {"b": 1}}                          # inputs untouched


_CFG_PRINT = ("import json; c = V.cfg(); print(json.dumps({'ep': c['stage2']['r1']['epochs'], "
              "'r2': c['stage2']['r2'], 's3': [c['stage3']['epochs'], c['stage3']['normals_per_epoch'], "
              "c['stage3']['archs']['swin']['batch']], 'vlm': [c['stage4']['vlm']['mode'], "
              "c['stage4']['vlm']['test_adapters'], c['stage4']['vlm']['fill_max_rows']], "
              "'seg': c['stage2']['branches']['seg'], 'folds': V.run_folds(), 'smoke': V.SMOKE, "
              "'sched': c['schedule'], 'nstems': c.get('smoke_fold_stems'), "
              "'trials': c['stage5']['trials']}))")


def test_cfg_smoke():
    d = json.loads(_ok(_env.run_py(_CFG_PRINT, env={"AICUP_SMOKE": "1"})))
    assert d["smoke"] is True and d["sched"] == "reduced"
    assert d["ep"] == {"seg": 8, "obb": 8, "obbg": 8}   # 1-epoch smoke detectors only emit noise
    assert d["r2"]["mode"] == "finetune" and d["r2"]["epochs"] == {"seg": 2, "obb": 2, "obbg": 2}
    assert d["s3"] == [1, 300, 8]
    assert d["vlm"] == ["reuse_v1", [0], 8]
    assert d["seg"]["imgsz"] == 512 and d["seg"]["weights"] == "yolo11x-seg.pt" and d["seg"]["input"] == "detrend3"
    assert d["folds"] == [0, 1] and d["nstems"] == 40 and d["trials"]["IR_gray"] == 10


def test_cfg_v2_set_wins():
    over = {"stage2": {"r1": {"epochs": {"seg": 3}}}, "stage4": {"vlm": {"test_adapters": [2]}}, "smoke_folds": [3]}
    d = json.loads(_ok(_env.run_py(_CFG_PRINT, env={"AICUP_SMOKE": "1", "AICUP_V2_SET": json.dumps(over)})))
    assert d["ep"] == {"seg": 3, "obb": 8, "obbg": 8} and d["vlm"][1] == [2] and d["folds"] == [3]
    d = json.loads(_ok(_env.run_py(_CFG_PRINT, env={"AICUP_V2_SET": json.dumps(over)})))
    assert d["ep"] == {"seg": 3, "obb": 26, "obbg": 18} and d["folds"] == [0, 1, 2, 3, 4]
    r = _env.run_py("V.cfg()", env={"AICUP_V2_SET": "{not json"})
    assert r.returncode != 0 and "AICUP_V2_SET" in r.stderr


def test_cfg_schedules():
    d = json.loads(_ok(_env.run_py(_CFG_PRINT, env={"AICUP_V2_SCHEDULE": "full"})))
    assert d["sched"] == "full" and d["ep"] == {"seg": 35, "obb": 50, "obbg": 50}
    assert d["r2"]["mode"] == "scratch" and d["s3"] == [8, 6000, 24]
    assert d["vlm"][:2] == ["retrain", [0, 1, 2, 3, 4]]
    r = _env.run_py("V.cfg()", env={"AICUP_SMOKE": "1", "AICUP_V2_SCHEDULE": "full"})
    assert r.returncode != 0 and "ValueError" in r.stderr and "reduced" in r.stderr, r.stderr[-600:]
    r = _env.run_py("V.cfg()", env={"AICUP_V2_SCHEDULE": "nope"})
    assert r.returncode != 0 and "unknown schedule" in r.stderr


# ----------------------------------------------------------------------------- domains / folds
_PRE_DATA = r'''
import json
v1c = ROOT / "plan_v1" / "cache"; v1c.mkdir(parents=True, exist_ok=True)
info = {}
for i in range(1, 21):
    info[f"test/IR/image/test_{i:03d}.jpg"] = {"pseudo": i % 2 == 0}
for i in range(1, 61):
    info[f"train/IR/image/train_{i:04d}.jpg"] = {"pseudo": False}
(v1c / "ir_palette_info.json").write_text(json.dumps(info))
data = ROOT / "shared_data"
for sp, n, fmt in (("train", 60, "train_{:04d}"), ("test", 20, "test_{:03d}")):
    for mod in ("EO", "IR"):
        (data / sp / mod / "image").mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            (data / sp / mod / "image" / (fmt.format(i) + ".jpg")).write_bytes(b"")
for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
    (data / "train" / mod / "label").mkdir(parents=True, exist_ok=True)
    for i in range(1, 61):
        shapes = [{"label": "solar_panel", "points": [[0, 0], [9, 0], [9, 9], [0, 9]]}]
        if (mod == "EO" and i % 7 == 0) or (mod == "IR" and i % 4 == 0):
            shapes.append({"label": lab, "points": [[0, 0], [9, 0], [9, 9], [0, 9]], "reason": "r"})
        (data / "train" / mod / "label" / f"train_{i:04d}.json").write_text(json.dumps({"shapes": shapes}))
sp = ROOT / "plan_v2" / "splits"; sp.mkdir(parents=True, exist_ok=True)
fo = {f"train_{i:04d}": i % 5 for i in range(1, 61)}
(sp / "folds_v2_strict.json").write_text(json.dumps(
    {"fold_of": fo, "meta": {"segment_of": {s: f"G01_s{f:03d}" for s, f in fo.items()}}}))
(ROOT / "plan_v2" / "inherited").mkdir(parents=True, exist_ok=True)
(ROOT / "plan_v2" / "inherited" / "v1_folds.json").write_text(json.dumps(
    {"fold_of": {s: (f + 1) % 5 for s, f in fo.items()}}))
'''

_FOLDS_PRINT = r'''
import json
out = {"is_p": [V.is_pseudo("test/IR/image/test_002.jpg"), V.is_pseudo("test/IR/image/test_001.jpg"),
                V.is_pseudo("test/EO/image/test_002.jpg")],
       "dom": [V.domain_of("test/EO/image/test_002.jpg"), V.domain_of("test/IR/image/test_002.jpg"),
               V.domain_of("test/IR/image/test_001.jpg"), V.domain_of("train/IR/image/train_0001.jpg"),
               V.domain_of("train/IR/image/train_0001.jpg", "agc"), V.domain_of("train/EO/image/train_0001.jpg", "orig")],
       "mods": [V.mod_of(d) for d in V.DOMAINS],
       "fold_of": V.fold_of()["train_0005"], "c_fold_of": V.C.fold_of()["train_0005"],
       "c_val0": V.C.fold_stems(0, "val")[:2], "v1_fold": V.v1_fold_of()["train_0005"],
       "seg": V.segment_of()["train_0007"], "lists": {k: V.fold_lists(k) for k in V.run_folds()},
       "test": V.test_stems(), "run_folds": V.run_folds(), "pl": [V.pl_fold(f"test_{i:03d}") for i in range(1, 21)]}
for bad in ("test/IR/image/test_999.jpg",):
    try:
        V.is_pseudo(bad); out["keyerr"] = False
    except KeyError:
        out["keyerr"] = True
for fn, args in ((V.domain_of, ("test/IR/image/test_001.jpg", "rt")), (V.mod_of, ("IR",)), (V.fold_lists, (7,))):
    try:
        fn(*args); out.setdefault("valerr", []).append(False)
    except ValueError:
        out.setdefault("valerr", []).append(True)
print(json.dumps(out))
'''


def test_domains_and_folds_full():
    d = json.loads(_ok(_env.run_py(_FOLDS_PRINT, pre=_PRE_DATA)))
    assert d["is_p"] == [True, False, False]
    assert d["dom"] == ["EO", "IR_pseudo", "IR_gray", "IR_gray", "IR_pseudo", "EO"]
    assert d["mods"] == ["EO", "IR", "IR"] and d["keyerr"] is True and d["valerr"] == [True, True, True]
    assert d["fold_of"] == 0 and d["c_fold_of"] == 0     # v1 common.fold_of reads the STRICT folds (bootstrap)
    assert d["c_val0"] == ["train_0005", "train_0010"] and d["v1_fold"] == 1 and d["seg"] == "G01_s002"
    assert d["run_folds"] == [0, 1, 2, 3, 4] and len(d["test"]) == 20
    allst = {f"train_{i:04d}" for i in range(1, 61)}
    for k, (tr, va) in d["lists"].items():
        assert len(va) == 12 and len(tr) == 48 and set(tr) | set(va) == allst and not set(tr) & set(va)
        assert all(int(s[-4:]) % 5 == int(k) for s in va) and tr == sorted(tr) and va == sorted(va)
    assert d["pl"] == [zlib.crc32(f"test_{i:03d}".encode()) % 5 for i in range(1, 21)]


def test_domains_and_folds_smoke():
    env = {"AICUP_SMOKE": "1", "AICUP_V2_SET": json.dumps({"smoke_fold_stems": 8})}
    d = json.loads(_ok(_env.run_py(_FOLDS_PRINT, pre=_PRE_DATA, env=env)))
    d2 = json.loads(_ok(_env.run_py(_FOLDS_PRINT, pre=_PRE_DATA, env={**env, "PYTHONHASHSEED": "123"})))
    assert d == d2                                       # deterministic across processes / hash seeds
    assert d["run_folds"] == [0, 1] and sorted(d["lists"]) == ["0", "1"]
    hot = {f"train_{i:04d}" for i in range(1, 61) if i % 4 == 0}
    crack = {f"train_{i:04d}" for i in range(1, 61) if i % 7 == 0}
    for k, (tr, va) in d["lists"].items():
        assert len(tr) == 8 and len(va) == 8 and not set(tr) & set(va)
        assert all(int(s[-4:]) % 5 == int(k) for s in va) and all(int(s[-4:]) % 5 != int(k) for s in tr)
        assert len(set(tr) & hot) >= 2 and len(set(tr) & crack) >= 2      # anomaly stems are picked first
        assert len(set(va) & hot) >= 2
    # test stems: the first 4 gray (odd numbers) + the first 4 pseudo-colour (even numbers) stems
    assert d["test"] == sorted([f"test_{i:03d}" for i in (1, 3, 5, 7)] + [f"test_{i:03d}" for i in (2, 4, 6, 8)])
    assert d["pl"] == [zlib.crc32(f"test_{i:03d}".encode()) % 5 for i in range(1, 21)]


def test_pl_fold_determinism():
    vals = [V.pl_fold(f"test_{i:03d}") for i in range(1, 697)]
    assert vals == [zlib.crc32(f"test_{i:03d}".encode("utf-8")) % 5 for i in range(1, 697)]
    assert set(vals) == {0, 1, 2, 3, 4} and min(np.bincount(vals)) > 100
    assert V.pl_fold("test_330") == V.pl_fold("test_330")


def test_missing_folds_message():
    V._folds_json.cache_clear(); V.fold_of.cache_clear()
    if not V.folds_path().exists():
        e = raises(FileNotFoundError, V.fold_of)
        assert "Stage 0" in str(e) and "folds_v2_strict.json" in str(e)
        e = raises(FileNotFoundError, C.fold_of)         # the patched v1 accessor points at the same file
        assert "folds_v2_strict.json" in str(e)


def test_pool_workers_are_bootstrapped():
    with V.pool(2) as ex:
        res = ex.map(_probe, [1, 2, 3], chunksize=1)
    assert [r[0] for r in res] == [2, 4, 6]
    for r in res:
        assert r[1] == str(V.folds_path()) and r[2] is True and r[3] == 1 and r[4] is True
        assert r[5] == "1" and r[6] is True


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    import time
    failed = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__}  ({time.time() - t0:.1f}s)", flush=True)
        except Exception:                                # noqa: BLE001 - report every test, exit non-zero below
            import traceback
            failed += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}", flush=True)
    print(f"\ntest_v2common: {len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
