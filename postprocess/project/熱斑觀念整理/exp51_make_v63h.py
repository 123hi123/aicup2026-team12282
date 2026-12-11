"""實驗 51：v63h = v63g + 保護 Public 證實的彩色熱斑。
審查：128 個 Public 證實有效的彩色新增（changes/hotspot_add_v46.json）裡，有 17 個隊友是熱斑、v63g 卻是 solar_panel（v59 的 R2 降級帶過來的）。
原則：不刪 Public 證實的熱斑 → 這些框（IoU ≥ 0.5 對到證實清單、隊友是熱斑、v63g 不是）恢復成隊友的物件。
灰階證實的也一起檢查。輸出 D:\\project\\submissions\\v63h_ours_full_protect.json"""
import collections, json, sys
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read()
exec(src.split("# ---- 比對")[0])     # tm、iou、iscol
g = json.load(open(r"D:\project\submissions\v63g_ours_full_agree.json", encoding="utf-8"))
conf = json.load(open(r"D:\project\熱斑觀念整理\changes\hotspot_add_v46.json", encoding="utf-8"))
out = json.loads(json.dumps(g)); log = collections.Counter()
for c in conf:
    k = c["key"]; t = "彩色" if iscol(k) else "灰階"
    cand = [(iou(c["points"], b["points"]), j) for j, b in enumerate(out.get(k, []))]
    if not cand or max(cand)[0] < 0.5: log[t + " 對不到"] += 1; continue
    s, j = max(cand)
    if out[k][j]["label"] == "hotspot": log[t + " 已是熱斑"] += 1; continue
    if tm[k][j]["label"] == "hotspot": out[k][j] = json.loads(json.dumps(tm[k][j])); log[t + " 恢復（隊友是熱斑）"] += 1
    else: log[t + " 兩邊都不是熱斑（不動）"] += 1
lost = {o.get("reason") for x in tm.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and all(len(out[k]) == len(tm[k]) for k in tm)
json.dump(out, open(r"D:\project\submissions\v63h_ours_full_protect.json", "w", encoding="utf-8"), ensure_ascii=False)
print(dict(log)); print("v63h 熱斑", collections.Counter(o["label"] for x in out.values() for o in x)["hotspot"])
