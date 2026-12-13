"""winshim.py — 在 Linux(5090) 上把隊友 Windows 寫死路徑透明轉成重現樹路徑。
用法：先 `import winshim`（會 patch open/exists/chdir/np.load/cv2.imread 與 sys.path），再 exec 後處理腳本。
重現樹由環境變數 REPRO_BASE 指定（預設 ~/aicup/repro）。"""
import builtins, io, os, sys
BASE = os.environ.get("REPRO_BASE", os.path.expanduser("~/aicup/repro"))
_MAP = {
    "d:\\project": os.path.join(BASE, "project"),
    "d:/project": os.path.join(BASE, "project"),
    "d:\\aicup_pv_baseline": os.path.join(BASE, "aicup_pv_baseline"),
    "d:/aicup_pv_baseline": os.path.join(BASE, "aicup_pv_baseline"),
}

def translate(p):
    if not isinstance(p, (str, os.PathLike)):
        return p
    s = os.fspath(p)
    low = s[:len("d:\\aicup_pv_baseline")].lower()
    for win, lin in _MAP.items():
        if low.startswith(win):
            return (lin + s[len(win):]).replace("\\", "/")
    # 其他含反斜線的 Windows 相對路徑也換成正斜線
    return s.replace("\\", "/") if "\\" in s else s

_open = builtins.open
def _o(f, *a, **k):
    return _open(translate(f), *a, **k)
builtins.open = io.open = _o

_exists = os.path.exists
os.path.exists = lambda p: _exists(translate(p))
_chdir = os.chdir
os.chdir = lambda p: _chdir(translate(p))

try:
    import numpy as _np
    _load = _np.load
    _np.load = lambda f, *a, **k: _load(translate(f), *a, **k)
    _save = _np.save
    _np.save = lambda f, arr, *a, **k: _save(translate(f), arr, *a, **k)
except Exception:
    pass
try:
    import cv2 as _cv2
    _imread = _cv2.imread
    _cv2.imread = lambda p, *a, **k: _imread(translate(p), *a, **k)
    _imwrite = _cv2.imwrite
    _cv2.imwrite = lambda p, *a, **k: _imwrite(translate(p), *a, **k)
except Exception:
    pass

# shutil.copy* 用真實 open+路徑轉換，避免與 make_final 自身的 open patch 遞迴
import shutil as _shutil
def _safecopy(s, d, *a, **k):
    ts, td = translate(s), translate(d)
    os.makedirs(os.path.dirname(td), exist_ok=True)
    with _open(ts, "rb") as fa, _open(td, "wb") as fb:
        fb.write(fa.read())
    return td
_shutil.copy2 = _safecopy
_shutil.copyfile = _safecopy
_shutil.copy = _safecopy

# 讓 import 找得到工具模組（取代腳本裡 sys.path.insert 的 Windows 路徑）
for d in [os.path.join(BASE, "aicup_pv_baseline", "tools"),
          os.path.join(BASE, "project", "給隊友", "pv-hotspot-reflection", "scripts"),
          os.path.join(BASE, "project", "熱斑觀念整理")]:
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)
print("[winshim] REPRO_BASE =", BASE, flush=True)
