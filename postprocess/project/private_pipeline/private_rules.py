# -*- coding: utf-8 -*-
"""Private 用：在「任何一份上傳檔 + 對應的測試圖」上自動套用 v57 的三條熱斑規則（不需要答案、不需要人工）。

  R1 灰階 IR：期刊亮點規則判熱斑、上傳檔判 solar_panel → 改 hotspot（補原因句子）
  R2 彩色 IR：上傳檔判熱斑、但整片均勻（uniform_z < 0.64）且獨立一致性模型（只用訓練集答案訓練，約 6 分鐘）
               百分位 < 0.5 → 降級 solar_panel
  R3 框到空氣：solar_panel 框內 > 50% 是黑色遮罩 → 刪除（熱斑/裂紋框不動）
  文字保護：任何改動若會讓某一句原因在整份檔案消失，就跳過。

用法（.venv 在 D:\\aicup_pv_baseline；Colab 上用 --base-dir / --rules-dir 指到對應資料夾）：
  python private_rules.py --base 新預測.json --root 新測試圖資料夾 --out 輸出.json
  --root 底下要有 IR/image/*.jpg（R3 另會讀 EO/image，缺圖就跳過）。預設 <base-dir>/data/test。
  --steps r1,r45,refl,r2,r3 可只開部分規則（r45 = R1 再加「比自己熱 + 不是亮線」，拿掉就是 v57 版；
          refl = R1 新增再擋掉橫桿、單片反光、共享光暈，拿掉就是 v58 版；預設全開 = v59，Public 熱斑 0.4713，含其他改動）；--no-model：R2 不跑模型（R2 整個跳過）。
  原本 v58 版程式備份在 private_rules_v58備份.py。
  --work：工作資料夾（預設 private_pipeline/work_<root 名稱>）。換一份測試圖會自動清掉舊的調色盤快取。
"""
import argparse, collections, glob, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FALLBACK = "推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。"


def setup_paths(base_dir, rules_dir):
    sys.path.insert(0, os.path.join(base_dir, "tools")); sys.path.insert(0, rules_dir)


def link_dir(link, target):
    if os.path.lexists(link):
        if os.path.realpath(link) == os.path.realpath(target):
            return
        os.rmdir(link)  # 只移除連結本身（junction/symlink），不動目標內容；真實非空資料夾會報錯而不刪
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", link, target], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"mklink 失敗：{r.stdout} {r.stderr}")
    else:
        os.symlink(target, link, target_is_directory=True)


def make_work(work, root, base_dir):
    """工作資料夾：data/train 連到訓練集、data/test 連到 --root、outputs 是新的。
    root 和上次不同 → 刪掉工作資料夾內的調色盤快取（prep.npz），避免沿用舊測試圖的配色。"""
    os.makedirs(os.path.join(work, "data"), exist_ok=True)
    if os.path.realpath(work) == os.path.realpath(base_dir):
        raise RuntimeError("--work 不能是 base-dir")
    link_dir(os.path.join(work, "data", "train"), os.path.join(base_dir, "data", "train"))
    link_dir(os.path.join(work, "data", "test"), root)
    shutil.copy(os.path.join(base_dir, "data", "train_groups.csv"), os.path.join(work, "data", "train_groups.csv"))
    stamp = os.path.join(work, "root_stamp.txt")
    old = open(stamp, encoding="utf-8").read() if os.path.exists(stamp) else None
    if old != os.path.realpath(root):
        cache = os.path.join(work, "outputs", "color_cls", "prep.npz")
        if os.path.exists(cache):
            os.remove(cache)
            print("換了測試圖 → 刪除舊的調色盤快取", cache)
        with open(stamp, "w", encoding="utf-8") as f:
            f.write(os.path.realpath(root))
    os.makedirs(os.path.join(work, "outputs"), exist_ok=True)


def consistency_pct(sub_path, work):
    """只用訓練集訓練一致性模型（全部資料，8 epochs），預測上傳檔裡每片彩色 IR 模組；回傳 {(key, i): 百分位}。
    注意：T.OUT 必須保持預設 "outputs/color_cls"（DataLoader 子行程會重新 import，讀預設路徑；cwd = work）。"""
    cwd = os.getcwd(); os.chdir(work)
    try:
        import color_consist as C
        import train_color_cls as T
        assert T.OUT.replace("\\", "/") == "outputs/color_cls"
        T.SUB = sub_path
        from torch.utils.data import DataLoader
        d = T.prep()
        net = C.train(d, np.arange(len(d["m_y"])), 1, "全部")
        rows = T.test_rows()
        p, _, _ = T.predict(net, DataLoader(T.TestSet(rows), batch_size=128, num_workers=0))
    finally:
        os.chdir(cwd)
    pct = np.asarray(p).argsort().argsort() / len(p)
    return {(f"test/IR/image/{s}.jpg", int(i)): float(v) for (s, i, _), v in zip(rows, pct)}


def quad(pts):
    p = np.asarray(pts, np.float32)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return p


def refl_flags(g, quads, pz):
    """v59 三條物理規則（實驗 31–33，門檻在灰階訓練集定，訓練集 0 顆真熱斑被刪）。
    v59（含這三條 + 灰階新增 + R2 + 空框刪除）Public 熱斑 0.4713，高於 v40 0.457；三條單獨的 Public 效果沒有量過。
    回傳每片模組 True = 「不是熱斑」：
      橫桿：最亮點所在熱區（≥ 中位 + 0.6×(峰−中位)）橫跨短邊（高 > 30%）且沿長邊很窄（寬 ≤ 20%）
            —— 橫桿在模組背面橫跨短邊；二極體條狀熱斑沿長邊，方向垂直，不會誤殺
      單片反光：該熱區面積 > 5%，且 0.3 門檻面積 / 0.6 門檻面積 > 1.5（大而柔的光暈）
      共享光暈：模糊 σ3 後最亮點換回原圖座標，0.5 × 模組短邊內有別片偏亮模組（peak_z ≥ 1）的光暈中心（一團反光跨好幾片）
    只能用在灰階 IR（彩色轉灰階後正常模組 60% 會被標記，實驗 35/35b）。"""
    gf = g.astype(np.float32); PX, PY, SH, F = [], [], [], []
    def comp(c, f):
        pk, md = c.max(), np.median(c); m = (c >= md + f * (pk - md)).astype(np.uint8)
        _, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); yy, xx = np.unravel_index(np.argmax(c), c.shape); k = lab[yy, xx]
        return st[k, cv2.CC_STAT_WIDTH] / c.shape[1], st[k, cv2.CC_STAT_HEIGHT] / c.shape[0], st[k, cv2.CC_STAT_AREA] / c.size
    for pts in quads:
        qd = R._order(quad(pts)); M = cv2.getPerspectiveTransform(qd, np.float32([[0, 0], [R.W, 0], [R.W, R.H], [0, R.H]]))
        c = cv2.warpPerspective(gf, M, (R.W, R.H))[3:-3, 5:-5]
        wf, hf, a6 = comp(c, 0.6); _, _, a3 = comp(c, 0.3); F.append((wf, hf, a6, a3))
        cb = cv2.GaussianBlur(c, (0, 0), 3); yy, xx = np.unravel_index(np.argmax(cb), cb.shape)
        pt = cv2.perspectiveTransform(np.float32([[[xx + 5, yy + 3]]]), np.linalg.inv(M))[0, 0]
        PX.append(pt[0]); PY.append(pt[1]); SH.append(min(np.linalg.norm(qd[1] - qd[2]), np.linalg.norm(qd[0] - qd[1])))
    PX, PY, SH = map(np.array, (PX, PY, SH)); out = []
    # 遮掉再檢查（實驗 36，使用者：被橫桿或光暈蓋到的模組，可能還有其他熱斑，不能整片剃除）：
    # 把最亮點所在熱區（0.3 門檻、膨脹 3 像素）遮掉，剩下的 p99.5 仍然 R1 z ≥ 2.0 且 R4 自身 z ≥ 1.5 → 保留熱斑
    CI, C, cents = [], [], []
    for pts in quads:
        p = quad(pts); M = cv2.getPerspectiveTransform(R._order(p), np.float32([[0, 0], [R.W, 0], [R.W, R.H], [0, R.H]]))
        c = cv2.warpPerspective(gf, M, (R.W, R.H)); C.append(c); CI.append(c[3:-3, 5:-5]); cents.append(p.mean(0))
    cents = np.array(cents); peak = np.array([np.percentile(ci, 99.5) for ci in CI]); selfv = peak - np.array([np.median(c) for c in C])
    rz = lambda v, nv: (v - np.median(nv)) / max(1.4826 * np.median(np.abs(nv - np.median(nv))), 1.0)
    for j, (wf, hf, a6, a3) in enumerate(F):
        o = np.arange(len(F)) != j
        flag = (hf > 0.3 and wf <= 0.2) or (a6 > 0.05 and a3 / max(a6, 1e-3) > 1.5) \
            or int(((np.hypot(PX[o] - PX[j], PY[o] - PY[j]) < 0.5 * SH[j]) & (pz[o] >= 1.0)).sum()) >= 1
        if flag and len(F) >= 4:
            ci = CI[j]; pk, md = ci.max(), np.median(ci); m = (ci >= md + 0.3 * (pk - md)).astype(np.uint8)
            _, lab, _, _ = cv2.connectedComponentsWithStats(m, 8); yy, xx = np.unravel_index(np.argmax(ci), ci.shape)
            m = cv2.dilate((lab == lab[yy, xx]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if m.mean() <= 0.8:
                p2 = np.percentile(ci[~m], 99.5); d = np.linalg.norm(cents - cents[j], axis=1); d[j] = np.inf
                nb = np.argsort(d)[:min(R.PEAK_K, len(F) - 1)]
                if rz(p2, peak[nb]) >= R.THRESHOLDS["peak_z"] and rz(p2 - np.median(C[j]), selfv[nb]) >= R.SELF_THR:
                    flag = False
        out.append(flag)
    return out


def main():
    global np, cv2, R, estimate_palette, is_color, palette_gray, read
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work")
    ap.add_argument("--steps", default="r1,r45,refl,r2,r3")  # r45 = R1 新增時另外要求「比自己熱」且「不是細長亮線」；refl = 再擋橫桿/反光/共享光暈（v59）
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--pct-csv", help="（只供 Public 驗證）讀現成的一致性百分位；換測試圖時不可用")
    ap.add_argument("--base-dir", default=r"D:\aicup_pv_baseline")
    ap.add_argument("--rules-dir", default=r"D:\project\熱斑觀念整理")
    a = ap.parse_args()
    setup_paths(a.base_dir, a.rules_dir)
    import cv2, numpy as np  # noqa
    import hotspot_rules as R  # noqa
    from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa
    globals().update(np=np, cv2=cv2)
    steps = set(a.steps.split(","))
    root = os.path.abspath(a.root or os.path.join(a.base_dir, "data", "test"))
    work = os.path.abspath(a.work or os.path.join(HERE, "work_" + os.path.basename(root.rstrip("\\/"))))
    base_path, out_path = os.path.abspath(a.base), os.path.abspath(a.out)
    with open(base_path, encoding="utf-8") as f:
        sub = json.load(f)
    out = json.loads(json.dumps(sub))
    paths = sorted(glob.glob(os.path.join(root, "IR", "image", "*.jpg")))
    ir_keys = {k for k in sub if k.split("/")[1:2] == ["IR"]}
    matched = sum(("test/IR/image/" + os.path.basename(p)) in sub for p in paths)
    print(f"IR 圖 {len(paths)} 張，上傳檔 IR key {len(ir_keys)} 個，對上 {matched}")
    if not paths or matched < 0.9 * max(len(paths), len(ir_keys)):
        raise SystemExit("key 對不上（需要 'test/IR/image/xxx.jpg' 格式，且 --root 是同一批圖）→ 中止，不輸出")
    imgs = {p: read(p) for p in paths}
    col = [p for p in paths if is_color(imgs[p])]
    pal = estimate_palette(col) if col else None
    reasons_all = collections.Counter(o["reason"] for x in sub.values() for o in x if o.get("reason"))
    log = collections.Counter()

    pct = None
    if "r2" in steps and not a.no_model:
        if not col:
            print("沒有彩色 IR → R2 跳過")
        elif a.pct_csv:
            with open(a.pct_csv, encoding="utf-8") as f:
                pct = {(k, int(i)): v for k, i, v in json.load(f)}
        else:
            make_work(work, root, a.base_dir)
            pct = consistency_pct(base_path, work)
            with open(os.path.join(work, "consistency_pct.json"), "w", encoding="utf-8") as f:
                json.dump([[k, i, v] for (k, i), v in pct.items()], f)

    demote, add, drop = [], [], set()
    for p in paths:
        k = "test/IR/image/" + os.path.basename(p)
        objs = sub.get(k, [])
        idx = [i for i, o in enumerate(objs) if o["label"] in ("solar_panel", "hotspot")]
        if len(idx) < 4:
            log["IR 圖模組 < 4 片（跳過）"] += 1
            continue
        colour = p in col
        im = imgs[p]
        g = np.clip(palette_gray(im, pal), 0, 255).astype(np.uint8) if colour else (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im)
        s = R.module_scores(g, [objs[i]["points"] for i in idx])
        rf = refl_flags(g, [objs[i]["points"] for i in idx], s["peak_z"]) if ("refl" in steps and not colour) else None
        for j, i in enumerate(idx):
            pz, uz, b = s["peak_z"][j], s["uniform_z"][j], s["black"][j]
            lab = objs[i]["label"]
            uniform = (not np.isnan(uz)) and uz < R.UNIFORM_THR
            if "r1" in steps and not colour and lab == "solar_panel" and (not np.isnan(pz)) and pz >= R.THRESHOLDS["peak_z"] and not uniform and b <= R.AIR_THR and ("r45" not in steps or R.r45_ok(s, j)):
                if rf is not None and rf[j]:
                    log["R1 新增被 refl 擋下（橫桿/反光/共享光暈）"] += 1
                else:
                    add.append((k, i))
            elif "r2" in steps and pct is not None and colour and lab == "hotspot" and uniform and pct.get((k, i), 1.0) < 0.5:
                demote.append((k, i))
    if "r3" in steps:  # EO + IR 全部影像，原始灰階讀圖（同 exp15b）；缺圖跳過
        for k, objs in sub.items():
            fp = os.path.join(root, *k.split("/")[1:])
            img = cv2.imdecode(np.fromfile(fp, np.uint8), 0) if os.path.exists(fp) else None
            if img is None:
                log["R3 缺圖（跳過）"] += 1
                continue
            for i, o in enumerate(objs):
                if o["label"] != "solar_panel":
                    continue
                m = np.zeros(img.shape, np.uint8); cv2.fillPoly(m, [np.round(quad(o["points"])).astype(np.int32)], 1); m = m > 0
                if (float((img[m] <= 20).mean()) if m.any() else 1.0) > R.AIR_THR:
                    drop.add((k, i))
    add = [x for x in add if x not in drop]

    def lose(r):  # 這句原因若只剩 1 次，不能拿掉
        return bool(r) and reasons_all[r] <= 1
    hot_reasons = collections.Counter(o["reason"] for x in sub.values() for o in x if o["label"] == "hotspot" and o.get("reason"))
    glob_reason = hot_reasons.most_common(1)[0][0] if hot_reasons else FALLBACK
    for k, i in add:
        o = out[k][i]
        if lose(o.get("reason")):
            log["R1 跳過（文字保護）"] += 1; continue
        if o.get("reason"):
            reasons_all[o["reason"]] -= 1
        rs = collections.Counter(x["reason"] for x in sub[k] if x["label"] == "hotspot" and x.get("reason")).most_common(1)
        r = rs[0][0] if rs else glob_reason
        o2 = dict(o); o2["label"] = "hotspot"; o2["reason"] = r
        out[k][i] = o2; reasons_all[r] += 1; log["R1 新增"] += 1
    for k, i in demote:
        o = out[k][i]
        if lose(o.get("reason")):
            log["R2 跳過（文字保護）"] += 1; continue
        if o.get("reason"):
            reasons_all[o["reason"]] -= 1
        o2 = dict(o); o2["label"] = "solar_panel"; o2.pop("reason", None)
        out[k][i] = o2; log["R2 降級"] += 1
    dk = collections.defaultdict(set)
    for k, i in drop:
        r = out[k][i].get("reason")
        if lose(r):
            log["R3 跳過（文字保護）"] += 1; continue
        if r:
            reasons_all[r] -= 1
        dk[k].add(i)
    for k, ii in dk.items():
        out[k] = [o for j, o in enumerate(out[k]) if j not in ii]; log["R3 刪除"] += len(ii)
    if set(out) != set(sub):
        raise SystemExit("輸出的影像 key 和輸入不同 → 中止")
    lost = {o.get("reason") for x in sub.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
    if lost:
        raise SystemExit(f"有原因句子消失 {lost} → 中止")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(dict(log), collections.Counter(o["label"] for x in out.values() for o in x))


if __name__ == "__main__":
    main()
