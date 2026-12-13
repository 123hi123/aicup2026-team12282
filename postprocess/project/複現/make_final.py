"""複現第一階段：從隊友預測檔重做 v99（Public 0.8610 / Private 0.8575）。

做法：依序執行當初產生 v63 → v63f → v63g → v63h → v98 → v99 的六支腳本（原檔不改），
但把它們讀寫 D:\\project\\submissions 的動作全部導到 work\\submissions（工作區），不碰原本的檔案。
中間檔（v63、v63f、v63g、v63h、v98、v99）一律由本程式重新產生；其他被讀到的檔案視為「固定輸入」，
第一次被讀到時從原位置複製進工作區，並記錄在 work\\fixed_inputs.txt。
最後逐框比對重做的 v99 和原本的 v99。

還沒有被重做的固定輸入（第二階段）：v46.json、v59_lit_r45_refl.json、v80（見 fixed_inputs.txt）、
隊友原檔（要換成隊友在乾淨環境重跑的結果）、changes\\*.json 清單（Public 證實熱斑，報告要揭露）。

用法：D:\\aicup_pv_baseline\\.venv\\Scripts\\python.exe make_final.py [--only 步驟編號開始]
"""
import builtins, io, json, os, shutil, sys, time

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"D:\project\submissions"
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work", "submissions")
REAL = r"D:\project\熱斑觀念整理"
GEN = ["v63_ours_hotspot.json", "v63f_ours_full.json", "v63g_ours_full_agree.json", "v63h_ours_full_protect.json",
       "v98_bump_bright176_on_v63h.json", "v99_drop_v36gray_on_v98.json"]
STEPS = ["exp48_make_v63_ours.py", "exp49_make_v63f.py", "exp50_make_v63g.py", "exp51_make_v63h.py",
         "exp112_make_v98_bump_bright.py", "exp115_make_v99_drop_v36gray.py"]
start = int(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else 1
os.makedirs(WORK, exist_ok=True)
if start == 1:
    for g in GEN:
        if os.path.exists(os.path.join(WORK, g)):
            os.remove(os.path.join(WORK, g))
    open(os.path.join(HERE, "work", "fixed_inputs.txt"), "w", encoding="utf-8").close()
fixed = set(open(os.path.join(HERE, "work", "fixed_inputs.txt"), encoding="utf-8").read().splitlines())

_open, _exists = builtins.open, os.path.exists


def remap(p, writing=False):
    if not isinstance(p, (str, os.PathLike)):
        return p
    s = os.fspath(p).replace("/", "\\")   # Linux 相容：正規化分隔符，讓 os.path.join 產生的混合路徑也能被重導向
    if not s.lower().startswith(ROOT.lower() + "\\") and s.lower() != ROOT.lower():
        return p
    w = WORK + s[len(ROOT):]
    rel = s[len(ROOT) + 1:]
    if not writing and not _exists(w) and _exists(s):
        if rel in GEN:
            raise RuntimeError(f"{rel} 應該由前面的步驟產生，卻在工作區找不到")
        os.makedirs(os.path.dirname(w), exist_ok=True)
        shutil.copy2(s, w)
        if rel not in fixed:
            fixed.add(rel)
            with _open(os.path.join(HERE, "work", "fixed_inputs.txt"), "a", encoding="utf-8") as f:
                f.write(rel + "\n")
    if writing:
        os.makedirs(os.path.dirname(w), exist_ok=True)
    return w


READS = set()


def my_open(file, mode="r", *a, **k):
    if isinstance(file, (str, os.PathLike)) and not any(c in mode for c in "wax+"):
        s = os.path.normpath(os.fspath(file))
        if not s.lower().startswith(os.path.normpath(WORK).lower()):
            READS.add(s)
    return _open(remap(file, any(c in mode for c in "wax+")), mode, *a, **k)


builtins.open = io.open = my_open
def my_exists(p):
    if isinstance(p, (str, os.PathLike)) and os.fspath(p).lower().startswith(ROOT.lower() + "\\"):
        w = WORK + os.fspath(p)[len(ROOT):]
        return _exists(w) or (_exists(p) and os.fspath(p)[len(ROOT) + 1:] not in GEN)
    return _exists(p)


os.path.exists = my_exists

t0 = time.time()
for n, name in enumerate(STEPS, 1):
    if n < start:
        continue
    print(f"\n===== 步驟 {n}/{len(STEPS)}：{name} =====", flush=True)
    os.chdir(r"D:\aicup_pv_baseline")
    src = _open(os.path.join(REAL, name), encoding="utf-8").read()
    exec(compile(src, name, "exec"), {"__name__": "__main__", "__file__": os.path.join(REAL, name)})
    print(f"（{time.time() - t0:.0f}s）", flush=True)

builtins.open = io.open = _open
os.path.exists = _exists
mods = {os.path.normpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
mods = {m for m in mods if (m.startswith("D:\\project") or m.startswith("D:\\aicup_pv_baseline")) and ".venv" not in m}
with _open(os.path.join(HERE, "work", "all_reads.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(sorted(READS | mods)))
a = json.load(_open(os.path.join(WORK, GEN[-1]), encoding="utf-8"))
b = json.load(_open(os.path.join(ROOT, GEN[-1]), encoding="utf-8"))
diff = [(k, i) for k in b for i in range(max(len(a.get(k, [])), len(b[k]))) if (a.get(k, []) + [None] * 999)[i] != (b[k] + [None] * 999)[i]]
print("\n===== 比對 =====")
print(f"圖數 重做 {len(a)} / 原本 {len(b)}；物件總數 重做 {sum(map(len, a.values()))} / 原本 {sum(map(len, b.values()))}")
print(f"不一樣的物件：{len(diff)} 個" + ("（完全相同）" if not diff and set(a) == set(b) else ""))
for k, i in diff[:10]:
    print(" ", k, i, (a.get(k, []) + [None] * 999)[i] and a[k][i]["label"], "vs", b[k][i]["label"])
print("固定輸入：", sorted(fixed))
