"""實驗 48：v63 = 隊友 0.854 檔，但 IR 熱斑判斷全部換成我們 v59 的（使用者決定，第 2 次上傳測試誰的熱斑比較好）。
框、太陽能板、裂紋、EO、文字原因都用隊友的。IR 圖每個隊友的 solar_panel/hotspot 框：
  對到 v59 熱斑（多邊形 IoU ≥ 0.5）→ hotspot；否則 → solar_panel。
新增的熱斑補原因：同圖隊友熱斑最常見原因，沒有就用全檔最常見；降級的拿掉原因。
文字保護：任何改動會讓某句原因從整份檔消失就跳過。隊友原檔不改。輸出 D:\\project\\submissions\\v63_ours_hotspot.json"""
import collections, json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read()
exec(src.split("# ---- 比對")[0])
out = json.loads(json.dumps(tm)); log = collections.Counter()
reasons_all = collections.Counter(o["reason"] for x in tm.values() for o in x if o.get("reason"))
hot_r = collections.Counter(o["reason"] for x in tm.values() for o in x if o["label"] == "hotspot" and o.get("reason")); glob_r = hot_r.most_common(1)[0][0]
for k, objs in tm.items():
    if "/IR/" not in k: continue
    ours = [o["points"] for o in v59.get(k, []) if o["label"] == "hotspot"]
    used = set()
    for i, o in enumerate(objs):
        if o["label"] not in ("solar_panel", "hotspot"): continue
        best = max([(iou(o["points"], p), j) for j, p in enumerate(ours)], default=(0, -1))
        want = "hotspot" if best[0] >= 0.5 else "solar_panel"
        if best[0] >= 0.5: used.add(best[1])
        if want == o["label"]: log["不變 " + want] += 1; continue
        if want == "solar_panel":
            r = o.get("reason")
            if r and reasons_all[r] <= 1: log["降級被文字保護擋下"] += 1; continue
            if r: reasons_all[r] -= 1
            o2 = {kk: vv for kk, vv in o.items() if kk != "reason"}; o2["label"] = "solar_panel"; out[k][i] = o2; log["隊友熱斑 → 正常"] += 1
        else:
            rs = collections.Counter(x["reason"] for x in objs if x["label"] == "hotspot" and x.get("reason")).most_common(1)
            r = rs[0][0] if rs else glob_r; o2 = dict(o); o2["label"] = "hotspot"; o2["reason"] = r; out[k][i] = o2; reasons_all[r] += 1
            log["正常 → 熱斑"] += 1
    log["我們的熱斑對不到隊友框"] += len(ours) - len(used)
lost = {o.get("reason") for x in tm.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and set(out) == set(tm) and all(len(out[k]) == len(tm[k]) for k in tm)
json.dump(out, open(r"D:\project\submissions\v63_ours_hotspot.json", "w", encoding="utf-8"), ensure_ascii=False)
print(dict(log)); print("隊友熱斑", sum(o["label"] == "hotspot" for x in tm.values() for o in x), "→ v63", sum(o["label"] == "hotspot" for x in out.values() for o in x),
      "| v59 熱斑", sum(o["label"] == "hotspot" for x in v59.values() for o in x))
