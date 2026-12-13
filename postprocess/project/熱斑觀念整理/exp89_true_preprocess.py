"""實驗 89：真正的『資料前處理』（使用者：你好像都不是資料前處理，你在塞規則）。
使用者說得對：實驗 83–88 只有規則讀處理後的影像；小波被當成『量法』（取代 R4），重建器、傅立葉、條狀三個閘門還是讀原圖；
  最後『兩個都說是才算』又是加一條規則。
這次（計算前固定，不再改）：
  前處理 P(影像) = 小波去雜訊（db4、3 層、BayesShrink，實驗 80）( 導向濾波（r 4、eps (0.1·255)²，實驗 83）( 原圖 ) )。
  之後『整條流程』全部改讀 P(影像)，沒有新增任何規則：
    規則七條（R3 黑色遮罩仍用原圖，因為那是遮罩偵測）；門檻定義平移（每一組只用其他組換算）。
    重建器：用 P(影像) 的正常模組重新訓練（留組：每一組的分數來自沒看過該組的模型）。
    傅立葉帶阻殘差、條狀（STRIPE_L）：在 P(影像) 上重算。閘門門檻留組挑。
  對照：同一份程式跑原圖（應重現約 0.864），公平比較。
判斷（兩關都要過才做上傳候選）：
  1. 訓練集留組 F1 ≥ 原圖 + 0.02，G03、G04 不比原圖差超過 0.03。
  2. 測試圖真實答案：v63h 灰階熱斑裡 65 個 Public 證實的真熱斑，前處理流程留下的數量不能比原圖流程少。
執行：seed 0、RTX 3070、batch 256、Adam 1e-3、最多 30 epoch、驗證損失 patience 3（同實驗 37）。
只新增 exp89 程式與 outputs/exp89，不改任何既有檔案、不建上傳檔。"""
import collections, json, os, sys, time
import cv2, numpy as np, torch, torch.nn as nn
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp80_wavelet_denoise.py", encoding="utf-8").read()
exec(src.split("\n# ---------------- a. 注入測試 ----------------\n")[0])     # denoise、FILT、quad4、extras、R、files、load、pv_mask；cwd = D:\aicup_pv_baseline
sys.path.insert(0, r"D:\project\熱斑觀念整理"); import exp81_common as C81
ns = {}; s44 = open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read()
exec(s44.split("# ---- 比對")[0], ns); tm, iou = ns["tm"], ns["iou"]
os.chdir(r"D:\aicup_pv_baseline"); sys.path.insert(0, "tools")
from ir_preprocess_view import read
O89 = "outputs/exp89"; os.makedirs(O89, exist_ok=True); t0 = time.time()
torch.manual_seed(0); np.random.seed(0)

def guided(u, r=4, eps=(0.1 * 255) ** 2):
    I = u.astype(np.float32); k = (2 * r + 1, 2 * r + 1); box = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mI = box(I); vI = box(I * I) - mI ** 2; a = vI / (vI + eps); b = mI - a * mI; return (box(a) * I + box(b)).astype(np.float64)
def prep(g0, mask): return denoise(guided(g0), FILT["db4"], mask, 3)[0]
IS, IF = C81.NAMES.index("STRL"), C81.NAMES.index("FOUR"); KK = ("pz", "uz", "sz", "WF", "HF", "AF6", "AF3", "PX", "PY", "SH")

def feats(g0, quads):
    """回傳 {版本: {特徵}}、黑色比例（原圖）。版本 O = 原圖，P = 前處理後。"""
    ims = {"O": g0, "P": prep(g0, pv_mask(g0.shape, quads))}; out = {}; black = None
    for t, x in ims.items():
        xf = x.astype(np.float32); s = R.module_scores(xf, quads); ex = extras(xf, quads)
        if t == "O": black = s["black"]
        cr = [C81.crop(xf, q, R._order) for q in quads]; raw = np.array([C81.stats(c) for c, _ in cr]); z = C81.zall(raw, np.array([ce for _, ce in cr]))
        rc = np.array([np.clip((c[3:-3, 5:-5] - np.median(c[3:-3, 5:-5])) / 32, -3, 3) for c, _ in cr], np.float32)
        d = dict(pz=s["peak_z"], uz=s["uniform_z"], sz=s["self_z"], FOUR=raw[:, IF], STRL=z[:, IS])
        for jj, kk in enumerate(KK[3:]): d[kk] = ex[:, jj]
        out[t] = (d, rc)
    return out, black

def collect(items, path):
    """items：(影像 id, 灰階影像, 框) 的產生器。存 npz（特徵）與兩份重建器裁切。"""
    if os.path.exists(path): return dict(np.load(path))
    acc = collections.defaultdict(list); ii = 0
    for _, g, quads in items:
        out, black = feats(g.astype(np.float64), quads); acc["black"].append(black); acc["imgid"].append(np.full(len(quads), ii)); ii += 1
        for t, (d, rc) in out.items():
            for k, v in d.items(): acc[f"{t}_{k}"].append(v)
            acc[f"{t}_X"].append(rc)
    D = {k: np.concatenate(v) for k, v in acc.items()}; np.savez(path, **D); print(f"特徵完成 {path} {time.time() - t0:.0f}s", flush=True); return D

def train_items():
    for lp in files:
        sh, g = load(lp)
        if g is None: continue
        yield lp, g, [x["points"] for x in sh]
h = json.load(open(r"D:\project\submissions\v63h_ours_full_protect.json", encoding="utf-8")); TEST_META = []
def test_items():
    for k in sorted(h):
        if "/IR/" not in k: continue
        im = read(os.path.join("data", *k.split("/"))); px = im.astype(np.int16)
        if float((px.max(2) - px.min(2)).mean()) > 2.0: continue
        idx = [i for i, o in enumerate(h[k]) if o["label"] in ("solar_panel", "hotspot")]
        if len(idx) < 4: continue
        TEST_META.extend((k, i) for i in idx); yield k, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), [h[k][i]["points"] for i in idx]
TR = collect(train_items(), O89 + "/train.npz")
d29 = np.load("outputs/exp29/features.npz"); y, G = d29["y"].astype(bool), d29["grp"]; assert len(TR["O_pz"]) == len(y)
X29 = np.load("outputs/exp29/crops.npy"); print(f"重建器裁切和 exp37 一致（原圖）：最大差 {np.abs(X29[:2000] - TR['O_X'][:2000]).max():.4f}")

# ---------------- 重建器（同實驗 37）----------------
dev = "cuda"
class AE(nn.Module):
    def __init__(s):
        super().__init__()
        s.e = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 8 * 12, 32))
        s.d = nn.Sequential(nn.Linear(32, 64 * 8 * 12), nn.ReLU(), nn.Unflatten(1, (64, 8, 12)),
                            nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                            nn.ConvTranspose2d(32, 1, 4, 2, 1))
    def forward(s, x):
        x = nn.functional.interpolate(x, (64, 96)); r = s.d(s.e(x)); return nn.functional.interpolate(r, (58, 96))
pad = lambda X: torch.tensor(np.pad(X, ((0, 0), (2, 2), (3, 3))))[:, None]
def fit(Xt, idx):
    torch.manual_seed(0); rng = np.random.default_rng(0); idx = rng.permutation(idx); nv = len(idx) // 10; va, tr = idx[:nv], idx[nv:]
    net = AE().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); best, bad, state = 1e9, 0, None
    for ep in range(30):
        net.train()
        for i in range(0, len(tr), 256):
            b = Xt[tr[i:i + 256]].to(dev); l = ((net(b) - b) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = np.mean([((net(Xt[va[i:i + 512]].to(dev)) - Xt[va[i:i + 512]].to(dev)) ** 2).mean().item() for i in range(0, len(va), 512)])
        if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3: break
    net.load_state_dict(state); return net
def score(net, Xt, idx):
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            b = Xt[idx[i:i + 512]].to(dev); r = (b - net(b)).clamp(min=0)[:, 0, 2:-2, 3:-3].cpu().numpy()
            out += list(np.percentile(r.reshape(len(r), -1), 99.5, axis=1))
    return np.array(out)
NO = np.isin(G, [f"G{i:02d}" for i in range(5, 13)]); gid = np.where(NO, "G05-12", G); GR = ["G01", "G02", "G03", "G04", "G05-12"]
FR = O89 + "/recon_logo.npz"
if not os.path.exists(FR):
    RC = {}
    for t in ("O", "P"):
        Xt = pad(TR[f"{t}_X"]); S = np.full(len(y), np.nan)
        for g in GR:
            net = fit(Xt, np.where((gid != g) & ~y)[0]); te = np.where(gid == g)[0]; S[te] = score(net, Xt, te)
            print(f"  重建器 {t} 留出 {g} 完成 {time.time() - t0:.0f}s", flush=True)
        RC[t] = S
    np.savez(FR, **RC)
RC = dict(np.load(FR)); print(f"重建器（原圖）和 exp29 快取的相關：{np.corrcoef(RC['O'], np.load('outputs/exp29/recon_score_all.npy'))[0, 1]:.3f}")

# ---------------- 流程（同實驗 77）----------------
def maxpz(pz, PX, PY, SH, r, imgid):
    out = np.full(len(pz), -np.inf); pzc = np.nan_to_num(pz, nan=-np.inf)
    for i in np.unique(imgid):
        ii = np.nonzero(imgid == i)[0]; dd = np.hypot(PX[ii][:, None] - PX[ii][None], PY[ii][:, None] - PY[ii][None]); np.fill_diagonal(dd, np.inf)
        out[ii] = np.where(dd < r * SH[ii][:, None], pzc[ii][None, :], -np.inf).max(1)
    return out
V59 = dict(r1=2.0, r2=0.64, r4=1.5, r5=(0.4, 0.15), cross=(0.3, 0.2), refl=(0.05, 1.5), glow=(0.5, 1.0))
def mapv(x, a_O, a_V, tr, lower=False):
    o, v = a_O[tr & np.isfinite(a_O)], a_V[tr & np.isfinite(a_V)]; fr = np.mean(o < x) if lower else np.mean(o >= x)
    return float(np.quantile(v, fr)) if lower else float(np.quantile(v, 1 - fr))
def thr(t, tr):
    if t == "O": return V59
    O, V = lambda k: TR[f"O_{k}"], lambda k: TR[f"P_{k}"]
    return dict(V59, r1=mapv(2.0, O("pz"), V("pz"), tr), r2=mapv(0.64, O("uz"), V("uz"), tr, True), r4=mapv(1.5, O("sz"), V("sz"), tr),
                glow=(0.5, mapv(1.0, O("pz"), V("pz"), tr)))
def cand(D, t, th):
    g = lambda k: D[f"{t}_{k}"]; pz, uz, sz = np.nan_to_num(g("pz"), nan=-np.inf), np.nan_to_num(g("uz"), nan=np.inf), np.nan_to_num(g("sz"), nan=-np.inf)
    SOFT = g("AF3") / np.maximum(g("AF6"), 1e-3)
    c = (D["black"] <= 0.5) & (pz >= th["r1"]) & ~(uz < th["r2"]) & (sz >= th["r4"])
    c &= ~((g("WF") > th["r5"][0]) & (g("HF") <= th["r5"][1])); c &= ~((g("HF") > th["cross"][0]) & (g("WF") <= th["cross"][1]))
    c &= ~((g("AF6") > th["refl"][0]) & (SOFT > th["refl"][1]))
    return c & ~(maxpz(g("pz"), g("PX"), g("PY"), g("SH"), th["glow"][0], D["imgid"]) >= th["glow"][1])
def f1(p, m=None):
    m = np.ones(len(y), bool) if m is None else m; t = (p & y & m).sum(); f = (p & ~y & m).sum(); n = (y & m).sum(); return 2 * t / max(2 * t + f + n - t, 1)
def gate_fit(c, sc, tr):
    cs = np.unique(np.percentile(sc[c & tr], np.linspace(0, 99, 100))) if (c & tr).any() else np.array([-np.inf])
    return max(cs, key=lambda q: f1(c & tr & (sc >= q), tr))
def gates(t, D, rec): return np.nan_to_num(rec, nan=-9), np.nan_to_num(D[f"{t}_FOUR"], nan=-9), np.nan_to_num(D[f"{t}_STRL"], nan=-9)
print("\n== 1. 訓練集留組（同一份程式，原圖 vs 前處理）==")
RES = {}
for t in ("O", "P"):
    P = np.zeros(len(y), bool); PST = np.zeros(len(y), bool); RE, FO, ST = gates(t, TR, RC[t])
    for g in GR:
        te, tr = gid == g, gid != g; c = cand(TR, t, thr(t, tr)); P |= c & te
        tR, tF, tS = gate_fit(c, RE, tr), gate_fit(c, FO, tr), gate_fit(c, ST, tr)
        PST |= ((c & (ST >= tS)) | (c & (RE >= tR) & (FO >= tF))) & te
    pg = {g: f1(PST, G == g) for g in ["G01", "G02", "G03", "G04"]}; RES[t] = dict(rules=f1(P), full=f1(PST), groups=pg)
    print(f"  {'原圖' if t == 'O' else '前處理（導向 → 小波）'}：規則 {f1(P):.3f}｜整條流程 {f1(PST):.3f}（抓 {(PST & y).sum()}/{y.sum()} 誤 {(PST & ~y).sum()}）"
          f"｜G01 {pg['G01']:.2f} G02 {pg['G02']:.2f} G03 {pg['G03']:.2f} G04 {pg['G04']:.2f}")
ok1 = RES["P"]["full"] >= RES["O"]["full"] + 0.02 and all(RES["P"]["groups"][g] >= RES["O"]["groups"][g] - 0.03 for g in ("G03", "G04"))
print(f"  第 1 關：{'過' if ok1 else '沒過'}")

print("\n== 2. 測試灰階（v63h 的框），用 Public 證實熱斑當真實答案 ==")
TE = collect(test_items(), O89 + "/test.npz")
meta = TEST_META if TEST_META else None
if meta is None:      # 快取已存在時重建索引（只讀框，不重算特徵）
    meta = []
    for k in sorted(h):
        if "/IR/" not in k: continue
        im = read(os.path.join("data", *k.split("/"))); px = im.astype(np.int16)
        if float((px.max(2) - px.min(2)).mean()) > 2.0: continue
        idx = [i for i, o in enumerate(h[k]) if o["label"] in ("solar_panel", "hotspot")]
        if len(idx) >= 4: meta += [(k, i) for i in idx]
assert len(meta) == len(TE["O_pz"])
conf = json.load(open(r"D:\project\熱斑觀念整理\changes\hotspot_add_v46.json", encoding="utf-8"))
hot = np.array([h[k][i]["label"] == "hotspot" for k, i in meta])
cf = np.array([any(c["key"] == k and iou(c["points"], h[k][i]["points"]) >= 0.5 for c in conf) for k, i in meta])
alltr = np.ones(len(y), bool); DEC = {}
for t in ("O", "P"):
    net = fit(pad(TR[f"{t}_X"]), np.where(~y)[0]); rec_te = score(net, pad(TE[f"{t}_X"]), np.arange(len(meta)))
    REt, FOt, STt = gates(t, TR, RC[t]); c_tr = cand(TR, t, thr(t, alltr))
    tR, tF, tS = gate_fit(c_tr, REt, alltr), gate_fit(c_tr, FOt, alltr), gate_fit(c_tr, STt, alltr)
    RE, FO, ST = gates(t, TE, rec_te); c = cand(TE, t, thr(t, alltr)); DEC[t] = (c & (ST >= tS)) | (c & (RE >= tR) & (FO >= tF))
    print(f"  {'原圖' if t == 'O' else '前處理'}：證實真熱斑 {(hot & cf).sum()} 個中留下 {(hot & cf & DEC[t]).sum()}；"
          f"非證實熱斑 {(hot & ~cf).sum()} 個中留下 {(hot & ~cf & DEC[t]).sum()}；另外新選 {(~hot & DEC[t]).sum()} 個；共選 {DEC[t].sum()}")
ok2 = (hot & cf & DEC["P"]).sum() >= (hot & cf & DEC["O"]).sum()
print(f"  第 2 關：{'過' if ok2 else '沒過'}｜兩個流程意見不同的模組 {(DEC['O'] != DEC['P']).sum()} 個")
json.dump(dict(train={t: dict(rules=float(v["rules"]), full=float(v["full"]), groups={g: float(x) for g, x in v["groups"].items()}) for t, v in RES.items()},
               test={t: dict(conf_kept=int((hot & cf & DEC[t]).sum()), conf_total=int((hot & cf).sum()), unconf_kept=int((hot & ~cf & DEC[t]).sum()),
                             unconf_total=int((hot & ~cf).sum()), new=int((~hot & DEC[t]).sum())) for t in DEC}, pass1=bool(ok1), pass2=bool(ok2)),
          open(O89 + "/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n完成 {time.time() - t0:.0f}s")
