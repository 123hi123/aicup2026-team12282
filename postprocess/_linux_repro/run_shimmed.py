"""run_shimmed.py <script.py 或 D:\\...路徑> ——在重現樹內、載入 winshim 後執行一支隊友腳本。"""
import os, sys
BASE = os.environ.get("REPRO_BASE", os.path.expanduser("~/aicup/repro"))
sys.path.insert(0, BASE)
os.chdir(os.path.join(BASE, "aicup_pv_baseline"))   # 腳本預設工作目錄＝D:\aicup_pv_baseline
import winshim
import shutil as _sh
print(f"[run_shimmed] copy2 patched = {_sh.copy2 is winshim._safecopy}", flush=True)
tgt = sys.argv[1]
real = winshim.translate(tgt) if tgt[:2].lower() == "d:" else tgt
src = open(real, encoding="utf-8").read()
print(f"[run_shimmed] exec {tgt} -> {real}", flush=True)
exec(compile(src, real, "exec"), {"__name__": "__main__", "__file__": real})
