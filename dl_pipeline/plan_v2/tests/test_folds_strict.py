# -*- coding: utf-8 -*-
"""CPU unit tests of src/s0v2_setup.py (SCHEMAS_V2.md section 4, WP-A): strict fold assignment on a synthetic
3-group / 20-segment table, segment link matrix, cross-fold pair counts, inherited links, v1 isolation manifest.

    python tests/test_folds_strict.py      # or: python -m pytest -q tests/test_folds_strict.py
"""
import _env

ROOT = _env.setup()

import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402


def _make_fake_v1(root: Path) -> None:
    """A miniature plan_v1 tree, written BEFORE v2common installs the write guard (idempotent)."""
    v1 = root / "plan_v1"
    if (v1 / ".fake_ready").exists():
        return
    files = {
        "oof/candidates.parquet": b"cand-v1", "oof/other.bin": b"other", "oof/__pycache__/junk.pyc": b"x",
        "diagnostics/a.txt": b"diag", "diagnostics/sub/b.txt": b"diag2", "logs/x.log": b"log",
        "submissions/s.json": b"{}", "checkpoints/det_eo_seg/fold0/best.pt": b"w" * 10,
        "checkpoints/cls_ir_crop/w.pt": b"w", "cache/masks/train/EO/x.png": b"m", "cache/extra.bin": b"e",
        "cache/ir_palette_info.json": b"{}", "splits/folds_v1.json": b"{}", "configs/v1.yaml": b"seed: 1\n",
        "src/a.py": b"A = 1\n", "src/b.py": b"B = 2\n", "src/__pycache__/a.cpython-312.pyc": b"x",
        "src/probes/p.py": b"P = 0\n", "src/notes.txt": b"n",
    }
    for rel, data in files.items():
        p = v1 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (v1 / ".fake_ready").write_bytes(b"")


_make_fake_v1(ROOT)

import v2common as V  # noqa: E402
import s0v2_setup as S0  # noqa: E402

C = V.C
MCFG = {"fail_paths": ["cache/masks", "cache/ir_palette_info.json", "splits", "configs"],
        "fail_inherited_links": True, "hash_src_py": True,
        "warn_dirs": ["diagnostics", "src/probes", "logs", "submissions", "oof", "checkpoints"]}


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _shell(cmd: str):
    subprocess.run(["sh", "-c", cmd], check=True)


# ----------------------------------------------------------------------------- synthetic train table
def synth_table(seed: int = 0):
    """3 groups, 20 segments of 1..14 frames. -> (rows, segment_of, L_seg in sorted-segment order)."""
    rng = np.random.default_rng(seed)
    plan = {"G01": 8, "G02": 7, "G04": 5}
    rows, segment_of, k = [], {}, 0
    seg_kind = {}
    segs = [f"{g}_s{j:03d}" for g, n in plan.items() for j in range(n)]
    for j, s in enumerate(segs):                         # 8 segments carry cracks, 8 hotspots, 3 both, 7 none
        seg_kind[s] = (j % 5 in (0, 1), j % 5 in (1, 2) or j % 7 == 3)
    for s in segs:
        n = int(rng.integers(1, 15))
        for _ in range(n):
            k += 1
            stem = f"train_{k:04d}"
            crack = int(seg_kind[s][0] and rng.random() < 0.7)
            hot = int(seg_kind[s][1] and rng.random() < 0.7)
            anoms = [("crack", f"c{k % 3}")] * crack + [("hotspot", f"h{k % 4}")] * hot
            rows.append({"stem": stem, "group": s[:3], "n_panel_eo": int(rng.integers(2, 9)), "n_crack": crack,
                         "n_panel_ir": int(rng.integers(4, 40)), "n_hotspot": hot,
                         "reasons": [f"{lb}|{r}" for lb, r in anoms],
                         "causes": [f"{lb}/{r}" for lb, r in anoms]})
            segment_of[stem] = s
    for s in segs:                                       # every anomaly segment has at least one anomaly frame
        rs = [r for r in rows if segment_of[r["stem"]] == s]
        if seg_kind[s][0] and not any(r["n_crack"] for r in rs):
            rs[0]["n_crack"] = 1; rs[0]["reasons"].append("crack|c0"); rs[0]["causes"].append("crack/c0")
        if seg_kind[s][1] and not any(r["n_hotspot"] for r in rs):
            rs[0]["n_hotspot"] = 1; rs[0]["reasons"].append("hotspot|h0"); rs[0]["causes"].append("hotspot/h0")
    order = sorted(segs)
    L = np.zeros((len(order), len(order)))
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            if order[a][:3] == order[b][:3] and rng.random() < 0.5:
                L[a, b] = L[b, a] = float(rng.uniform(0.1, 5.0))
    return rows, segment_of, L


def test_strict_assignment_synthetic():
    rows, segment_of, L = synth_table()
    assert len(set(segment_of.values())) == 20 and len({r["group"] for r in rows}) == 3
    ex = _env.SerialExecutor()
    fold_of, fold_of_seg, opt = S0.strict_assign(rows, segment_of, L, F=5, seed=2026, restarts=6, leak_w=6.0, ex=ex)
    assert set(fold_of) == {r["stem"] for r in rows} and set(fold_of.values()) == {0, 1, 2, 3, 4}
    seg_folds = {}
    for s, f in fold_of.items():
        seg_folds.setdefault(segment_of[s], set()).add(f)
    assert all(len(v) == 1 for v in seg_folds.values())                  # 0 split segments
    assert all(fold_of_seg[seg] == next(iter(v)) for seg, v in seg_folds.items())
    for f in range(5):                                                   # every fold has both anomaly kinds
        rs = [r for r in rows if fold_of[r["stem"]] == f]
        assert sum(r["n_crack"] > 0 for r in rs) >= 1 and sum(r["n_hotspot"] > 0 for r in rs) >= 1 and len(rs) >= 1
    hard = S0.verify_strict(rows, fold_of, segment_of, 5)
    assert hard["segments_split_across_folds"] == "0/20" and sum(hard["fold_sizes"]) == len(rows)
    assert opt["n_units"] == 20 and opt["restarts"] == 6 and opt["leak_weight"] == 6.0
    assert 0.0 <= opt["cut_link_frac"] <= 1.0
    # canonical fold ids (v1 rule): fold 0 holds the smallest stem
    assert fold_of[min(fold_of)] == 0
    # deterministic
    again, _, _ = S0.strict_assign(rows, segment_of, L, F=5, seed=2026, restarts=6, leak_w=6.0, ex=ex)
    assert again == fold_of
    # without a link matrix it still satisfies the hard guarantees
    f2, _, o2 = S0.strict_assign(rows, segment_of, None, F=5, seed=7, restarts=2, leak_w=0.0, ex=ex)
    assert S0.verify_strict(rows, f2, segment_of, 5)["segments_split_across_folds"] == "0/20"
    raises(ValueError, S0.strict_assign, rows, segment_of, np.zeros((3, 3)), 5, 1, 1, 0.0, ex)


def test_verify_strict_rejects_violations():
    rows, segment_of, L = synth_table(1)
    fold_of, _, _ = S0.strict_assign(rows, segment_of, L, 5, 2026, 3, 6.0, _env.SerialExecutor())
    big = max(set(segment_of.values()), key=lambda s: sum(v == s for v in segment_of.values()))
    stems = [s for s, v in segment_of.items() if v == big]
    assert len(stems) >= 2
    bad = dict(fold_of)
    bad[stems[0]] = (fold_of[stems[0]] + 1) % 5          # one frame of a segment moved to another fold
    e = raises(RuntimeError, S0.verify_strict, rows, bad, segment_of, 5)
    assert "segments span two folds" in str(e) and big in str(e)
    no_hot = [dict(r, n_hotspot=0) if fold_of[r["stem"]] == 3 else r for r in rows]
    e = raises(RuntimeError, S0.verify_strict, no_hot, fold_of, segment_of, 5)
    assert "lack a crack image or a hotspot image" in str(e) and "[3]" in str(e)
    # 4 anomaly segments cannot fill 5 folds: the assignment itself must refuse (hard assert), never return
    few = [dict(r, n_crack=r["n_crack"] if segment_of[r["stem"]] < "G01_s004" else 0) for r in rows]
    raises(RuntimeError, S0.strict_assign, few, segment_of, None, 5, 2026, 2, 0.0, _env.SerialExecutor())


def test_segment_links_and_cross_pairs():
    st = ["a", "b", "c", "d", "e"]
    D = np.array([[0.00, 0.03, 0.09, 0.50],
                  [0.03, 0.00, 0.06, 0.50],
                  [0.09, 0.06, 0.00, 0.11],
                  [0.50, 0.50, 0.11, 0.00]])
    Dg = {"G01": D, "G02": np.zeros((1, 1))}
    gidx = {"G01": np.array([0, 1, 2, 3]), "G02": np.array([4])}
    segment_of = {"a": "G01_s000", "b": "G01_s000", "c": "G01_s001", "d": "G01_s002", "e": "G02_s000"}
    segs, L = S0.segment_links(st, Dg, gidx, segment_of, thr=0.12)
    assert segs == ["G01_s000", "G01_s001", "G01_s002", "G02_s000"]
    w = lambda d: (1 - d / 0.12) ** 2                    # noqa: E731
    assert np.allclose(L, L.T) and np.allclose(np.diag(L), 0)
    assert np.isclose(L[0, 1], w(0.09) + w(0.06)) and np.isclose(L[1, 2], w(0.11)) and L[0, 2] == 0 and L[3].sum() == 0
    v1 = {"a": 0, "b": 1, "c": 1, "d": 2, "e": 0}
    v2 = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2}
    p = S0.cross_fold_pairs(st, Dg, gidx, {"v1": v1, "v2": v2}, [0.03, 0.06, 0.12])
    assert sorted(p) == ["0.03", "0.06", "0.12"]
    assert p["0.03"] == {"v1": [0, 0], "v2": [0, 0]}     # strict "<": the 0.03 pair is not closer than 0.03
    assert p["0.06"] == {"v1": [1, 1], "v2": [0, 1]}     # pair (a, b): split by v1, kept together by v2
    assert p["0.12"] == {"v1": [3, 4], "v2": [2, 4]}


# ----------------------------------------------------------------------------- links
def test_links_missing_assets_are_listed():
    e = raises(FileNotFoundError, S0.step_links)
    msg = str(e)
    assert "v1_subs/probeC.json" in msg and "checkpoints/vlm_reason" in msg
    assert "v1_eo_det_oof/oof_candidates.parquet" not in msg             # that one exists in the fake tree
    assert not V.INH.exists() or not any(V.INH.rglob("*.parquet"))       # nothing half-created


def test_links_table_matches_contract():
    L = S0.LINKS
    assert len(L) == 31 and "v1_cache" in L and L["v1_cache"] == "cache"
    assert L["v1_eo_det_oof/oof_parts"] == "oof/parts/det_raw_polys"
    assert L["v1_eo_det_oof/ckpt_obb"] == "checkpoints/det_eo_obb"
    assert L["v1_subs/probeB.json"] == "submissions/sub_v1_probeB_ircolor_obb.json"
    assert L["v1_subs/probeC.json"] == "submissions/sub_v1_probeC_irgray_v2.json"
    assert L["v0_official_sub.json"] == "submissions/sub_v0_official_baseline.json"
    assert L["v1_stage4/vlm_scratch"] == "cache/scratch/stage4"
    assert L["v1_folds.json"] == "splits/folds_v1.json"
    assert all(not rel.startswith("/") and ".." not in rel for rel in L.values())


# ----------------------------------------------------------------------------- manifest
def test_manifest_scopes_and_diff():
    v1 = V.V1
    for name, rel in (("v1_eo_det_oof/oof_candidates.parquet", "oof/candidates.parquet"),
                      ("v1_eo_det_oof/ckpt_seg", "checkpoints/det_eo_seg"), ("v1_cache", "cache")):
        link = V.INH / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            os.symlink(v1 / rel, link)
    m0 = S0.build_manifest(mcfg=MCFG)
    fail, warn = m0["fail"], m0["warn_files"]
    # fail scope: inherited link targets (file + directory walked recursively) + fail_paths
    for rel in ("oof/candidates.parquet", "checkpoints/det_eo_seg/fold0/best.pt", "cache/masks/train/EO/x.png",
                "cache/ir_palette_info.json", "splits/folds_v1.json", "configs/v1.yaml"):
        assert rel in fail, rel
    assert fail["oof/candidates.parquet"][0] == 7 and isinstance(fail["oof/candidates.parquet"][1], int)
    assert "cache/extra.bin" not in fail and "cache/extra.bin" not in warn   # v1_cache is a catch-all, not walked
    # warn scope: the other files of warn_dirs, never duplicating the fail scope
    for rel in ("oof/other.bin", "diagnostics/a.txt", "diagnostics/sub/b.txt", "logs/x.log", "submissions/s.json",
                "checkpoints/cls_ir_crop/w.pt", "src/probes/p.py"):
        assert rel in warn and rel not in fail, rel
    assert not set(fail) & set(warn)
    assert m0["warn"]["oof"] == {"n_files": 1, "total_bytes": 5, "max_mtime": warn["oof/other.bin"][1]}
    assert m0["warn"]["diagnostics"]["n_files"] == 2 and m0["warn"]["checkpoints"]["n_files"] == 1
    assert m0["src_sha256"].keys() == {"a.py", "b.py"}                   # top level *.py only
    assert not any("__pycache__" in k for k in list(fail) + list(warn) + list(m0["src_sha256"]))
    assert m0["missing_fail_paths"] == [] and m0["n_fail_files"] == len(fail)
    assert S0.diff_manifest(m0, S0.build_manifest(mcfg=MCFG))["n_fail"] == 0
    assert S0.diff_manifest(m0, S0.build_manifest(mcfg=MCFG))["n_warn"] == 0

    # changes made by "another job" (outside this interpreter: the write guard forbids them here)
    _shell(f"echo more >> '{v1}/diagnostics/a.txt'; echo new > '{v1}/logs/new.log'; "
           f"echo x > '{v1}/src/__pycache__/b.cpython-312.pyc'; echo x >> '{v1}/oof/__pycache__/junk.pyc'; "
           f"mkdir -p '{v1}/diagnostics/__pycache__' && echo x > '{v1}/diagnostics/__pycache__/z.pyc'")
    d = S0.diff_manifest(m0, S0.build_manifest(mcfg=MCFG))
    assert d["n_fail"] == 0, d                                           # diagnostics/ + __pycache__: never FAIL
    assert d["warn"] == {"added": ["logs/new.log"], "removed": [], "changed": ["diagnostics/a.txt"]}, d["warn"]

    _shell(f"echo tampered >> '{v1}/oof/candidates.parquet'")            # an inherited link target
    d = S0.diff_manifest(m0, S0.build_manifest(mcfg=MCFG))
    assert d["fail"] == {"added": [], "removed": [], "changed": ["oof/candidates.parquet"]}, d["fail"]
    assert d["src"] == {"added": [], "removed": [], "changed": []} and d["n_fail"] == 1 and d["n_warn"] == 2

    _shell(f"echo 'A = 2' > '{v1}/src/a.py'; echo 'C = 3' > '{v1}/src/c.py'; rm '{v1}/splits/folds_v1.json'; "
           f"echo w > '{v1}/checkpoints/det_eo_seg/fold0/extra.pt'; rm '{v1}/submissions/s.json'")
    d = S0.diff_manifest(m0, S0.build_manifest(mcfg=MCFG))
    assert d["src"] == {"added": ["c.py"], "removed": [], "changed": ["a.py"]}
    assert d["fail"] == {"added": ["checkpoints/det_eo_seg/fold0/extra.pt"], "removed": ["splits/folds_v1.json"],
                         "changed": ["oof/candidates.parquet"]}
    assert d["warn"]["removed"] == ["submissions/s.json"] and d["n_fail"] == 5

    m2 = S0.build_manifest(mcfg={**MCFG, "fail_paths": MCFG["fail_paths"] + ["cache/nope"]})
    assert m2["missing_fail_paths"] == ["cache/nope"]
    # the manifest never wrote into the v1 tree
    assert not (v1 / "diagnostics" / "v1_tree_manifest.json").exists()


def test_manifest_rebaseline_keeps_previous():
    """Regression: `--force` used to replace the baseline silently even when fail-scope files had changed."""
    v1 = V.V1
    cfg_m = V.cfg()["stage0"]
    saved = cfg_m["manifest"]
    cfg_m["manifest"] = MCFG                             # the fake tree has only these fail paths
    try:
        if S0.MANIFEST_JSON.exists():
            os.remove(S0.MANIFEST_JSON)
        m0 = S0.step_manifest()
        assert S0.step_manifest()["time"] == m0["time"]                  # exists -> baseline kept
        prev = lambda: sorted(p.name for p in V.MAIN_DIAG.glob("v1_tree_manifest.prev_*.json"))   # noqa: E731
        _shell(f"echo w > '{v1}/logs/rebase.log'")                        # warn scope only
        m1 = S0.step_manifest(force=True)
        assert "logs/rebase.log" in m1["warn_files"] and prev() == []
        _shell(f"echo 'k: 1' > '{v1}/configs/rebase.yaml'")               # fail scope
        m2 = S0.step_manifest(force=True)
        assert "configs/rebase.yaml" in m2["fail"] and len(prev()) == 1
        old = V.read_json(V.MAIN_DIAG / prev()[0])
        assert "configs/rebase.yaml" not in old["fail"] and old["time"] == m1["time"]
        assert S0.diff_manifest(V.read_json(S0.MANIFEST_JSON), S0.build_manifest(mcfg=MCFG))["n_fail"] == 0
    finally:
        cfg_m["manifest"] = saved


def test_stage0_refuses_smoke_and_foreign_plan():
    code = "import s0v2_setup as S0, sys; sys.argv = ['s0v2_setup.py', '--steps', 'links']; sys.exit(S0.main())"
    r = _env.run_py(code, env={"AICUP_SMOKE": "1"})
    assert r.returncode == 2 and "SHARED products" in r.stderr, r.stderr[-800:]
    r = _env.run_py(code, pre="import os; os.environ['AICUP_PLAN'] = str(ROOT / 'plan_v2_smoke')")
    assert r.returncode == 2 and "AICUP_PLAN must be" in r.stderr, r.stderr[-800:]


def test_links_created_idempotent_and_read_only():
    """Runs in a child with a COMPLETE fake v1 tree (every LINKS target present)."""
    pre = (
        "import sys; sys.path.insert(0, %r)\n" % str(_env.V2_CODE / "src") +
        "LINKS = {}\n"
        "src = open(%r, encoding='utf-8').read()\n" % str(_env.V2_CODE / "src" / "s0v2_setup.py") +
        "block = src[src.index('LINKS = {'):]\n"
        "exec(block[:block.index('\\n}\\n') + 3])\n"
        "for name, rel in LINKS.items():\n"
        "    p = ROOT / 'plan_v1' / rel\n"
        "    if '.' in p.name:\n"
        "        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'v1')\n"
        "    else:\n"
        "        p.mkdir(parents=True, exist_ok=True); (p / 'inner.bin').write_bytes(b'v1')\n")
    code = (
        "import os, json, s0v2_setup as S0\n"
        "a = S0.step_links(); b = S0.step_links(); c = S0.step_links(force=True)\n"
        "assert a['created'] == len(S0.LINKS) == a['n_links'] and b == {'n_links': a['n_links'], 'created': 0, "
        "'repointed': 0} and c['repointed'] == a['n_links'], (a, b, c)\n"
        "for name, rel in S0.LINKS.items():\n"
        "    l = V.INH / name\n"
        "    assert l.is_symlink() and os.readlink(l) == str(V.V1 / rel) and V.under_v1(l) and V.inh(name) == l\n"
        "assert V.inh('v1_cache/sentence_bank.json').read_bytes() == b'v1'\n"
        "assert (V.inh('v1_eo_det_oof/oof_parts') / 'inner.bin').read_bytes() == b'v1'\n"
        "for target in (V.inh('v1_subs/probeC.json'), V.INH / 'v1_cache' / 'new.bin'):\n"
        "    try:\n"
        "        open(target, 'w'); raise SystemExit('write through an inherited link was not blocked')\n"
        "    except PermissionError:\n"
        "        pass\n"
        "os.remove(V.INH / 'v1_folds.json'); os.symlink(V.V1 / 'cache', V.INH / 'v1_folds.json')\n"
        "d = S0.step_links(); assert d['repointed'] == 1 and os.readlink(V.INH / 'v1_folds.json').endswith('folds_v1.json')\n"
        "os.remove(V.INH / 'v1_folds.json'); (V.INH / 'v1_folds.json').write_text('{}')\n"
        "try:\n"
        "    S0.step_links(); raise SystemExit('a real file inside inherited/ was accepted')\n"
        "except FileExistsError:\n"
        "    pass\n"
        "m = S0.build_manifest()\n"
        "assert 'submissions/sub_v1_probeC_irgray_v2.json' in m['fail'] and 'oof/parts/det_raw_polys/inner.bin' in m['fail']\n"
        "assert 'cache/scratch/stage4/inner.bin' in m['fail'] and 'cache/sentence_bank.json' in m['fail']\n"
        "assert sorted(os.listdir(V.V1)) == sorted(set(r.split('/')[0] for r in S0.LINKS.values())), os.listdir(V.V1)\n"
        "print('LINKS_OK', len(S0.LINKS))\n")
    r = _env.run_py(code, pre=pre)
    assert r.returncode == 0 and "LINKS_OK 31" in r.stdout, f"{r.stdout}\n{r.stderr[-3000:]}"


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
    print(f"\ntest_folds_strict: {len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
