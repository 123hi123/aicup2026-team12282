"""實驗 50：v63g = v63f，但把「兩邊都同意的灰階熱斑」（我們 v63 和隊友都說是熱斑，卻被閘門擋下的）恢復。
審查指出 v63f 擋下的 149 個裡有 107 個隊友也標熱斑 → 兩個獨立模型都同意，多半是真的；閘門只用在『只有我們說是』的熱斑。
彩色 87 個新增保留。輸出 D:\\project\\submissions\\v63g_ours_full_agree.json"""
import json, sys, collections
sys.stdout.reconfigure(encoding="utf-8")
tm = json.load(open(r"D:\project\submissions\隊友_0854\sub_v2_crack12_tmhot.json", encoding="utf-8"))
v63 = json.load(open(r"D:\project\submissions\v63_ours_hotspot.json", encoding="utf-8"))
f = json.load(open(r"D:\project\submissions\v63f_ours_full.json", encoding="utf-8"))
out = json.loads(json.dumps(f)); n = 0
for k in out:
    for i, (a, b, c) in enumerate(zip(tm[k], v63[k], f[k])):
        if b["label"] == "hotspot" and c["label"] == "solar_panel" and a["label"] == "hotspot":
            out[k][i] = json.loads(json.dumps(b)); n += 1
lost = {o.get("reason") for x in tm.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and all(len(out[k]) == len(tm[k]) for k in tm)
json.dump(out, open(r"D:\project\submissions\v63g_ours_full_agree.json", "w", encoding="utf-8"), ensure_ascii=False)
print("恢復兩邊都同意的灰階熱斑", n, "個；v63g 熱斑", collections.Counter(o["label"] for x in out.values() for o in x)["hotspot"])
