# -*- coding: utf-8 -*-
"""Shared environment of the plan_v2 CPU unit tests (SCHEMAS_V2.md section 1.2).

Every test starts with:

    import _env; _env.setup(); import v2common as V

setup() points AICUP_ROOT at a fresh temp directory (so nothing touches ~/aicup or the real plan_v1 tree), sets
AICUP_PLAN=<tmp>/plan_v2 (<tmp>/plan_v2_smoke when AICUP_SMOKE=1 is kept), AICUP_ALLOW_EMPTY_V1=1, AICUP_V1_SRC=<repo>/plan_v1/src, disables bytecode writing and
puts <repo>/plan_v2/src on sys.path. It must run BEFORE `import v2common` (the roots are resolved at import).
Tests are plain `assert` scripts with an `if __name__ == "__main__":` runner (also collectable by pytest) and use
synthetic data only.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).resolve().parent
V2_CODE = TESTS.parent                      # <repo>/plan_v2
REPO = V2_CODE.parent
V1_SRC = REPO / "plan_v1" / "src"
_STATE: dict = {}

# variables of a real run that must not leak into a unit test
_CLEAR = ("AICUP_SMOKE", "AICUP_V2_SET", "AICUP_V2_SCHEDULE", "AICUP_GPU_LOCK_HELD")


def _cleanup(tmp: str) -> None:
    # a child process: the parent's write guard forbids deleting <tmp>/plan_v1 from inside this interpreter
    subprocess.run(["rm", "-rf", "--", tmp], check=False)


def setup(keep_env: tuple = ()) -> Path:
    """Idempotent; returns the temp AICUP_ROOT. `keep_env`: names of _CLEAR variables to leave untouched (used by
    the subprocess-based tests that set AICUP_SMOKE / AICUP_V2_SET on purpose)."""
    if "root" in _STATE:
        return _STATE["root"]
    if "v2common" in sys.modules:
        raise RuntimeError("_env.setup() must be called before `import v2common`")
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if os.environ.get("AICUP_TEST_ROOT"):   # a parent test prepared the tree (see run_py)
        root = Path(os.environ["AICUP_TEST_ROOT"])
        root.mkdir(parents=True, exist_ok=True)
    else:
        root = Path(tempfile.mkdtemp(prefix="aicup_v2_test_"))
        atexit.register(_cleanup, str(root))
    for k in _CLEAR:
        if k not in keep_env:
            os.environ.pop(k, None)
    os.environ["AICUP_ROOT"] = str(root)
    os.environ["AICUP_TEST_ROOT"] = str(root)   # spawn workers re-import the test module: same tree, no 2nd cleanup
    # a smoke process writes to its own tree, as in a real run (V.V2 != V.V2_MAIN; shared products stay in plan_v2)
    smoke = os.environ.get("AICUP_SMOKE") == "1"
    os.environ["AICUP_PLAN"] = str(root / ("plan_v2_smoke" if smoke else "plan_v2"))
    os.environ["AICUP_ALLOW_EMPTY_V1"] = "1"
    os.environ.setdefault("AICUP_V1_SRC", str(V1_SRC))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    src = str(V2_CODE / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    _STATE["root"] = root
    return root


def run_py(code: str, env: dict | None = None, pre: str = "", root: Path | None = None,
           keep_env: tuple = ()) -> subprocess.CompletedProcess:
    """Run `code` in a fresh interpreter after `import _env; _env.setup(); <pre>; import v2common as V` (import-time
    behaviour such as AICUP_SMOKE can only be tested in a new process). `pre` runs before v2common is imported
    (i.e. before the write guard exists: the place to populate a fake plan_v1). `root`: reuse this AICUP_ROOT.
    Returns the CompletedProcess (stdout/stderr captured, text)."""
    e = dict(os.environ)
    for k in _CLEAR + ("AICUP_ROOT", "AICUP_PLAN", "AICUP_TEST_ROOT"):
        e.pop(k, None)
    if root is not None:
        e["AICUP_TEST_ROOT"] = str(root)
    e.update({k: str(v) for k, v in (env or {}).items()})
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    keep = tuple(keep_env) + tuple(k for k in (env or {}) if k in _CLEAR)
    prog = (f"import sys; sys.path.insert(0, {str(TESTS)!r})\n"
            f"import _env; ROOT = _env.setup(keep_env={keep!r})\n"
            f"{pre}\n"
            f"import v2common as V\n"
            f"{code}\n")
    return subprocess.run([sys.executable, "-B", "-c", prog], env=e, capture_output=True, text=True)


class SerialExecutor:
    """Minimal stand-in for the process pool the v1 fold code expects (`ex.map(fn, iterable, chunksize=...)`)."""

    def map(self, fn, iterable, chunksize: int = 1):
        return [fn(x) for x in iterable]
