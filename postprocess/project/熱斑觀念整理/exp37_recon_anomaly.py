"""實驗 37：重建誤差異常偵測（Defense-GAN / AnoGAN 的想法，用卷積自編碼器實作，比 GAN 穩定）。
只用正常模組訓練「重畫器」，熱斑重畫不出來 → 重畫誤差大 = 異常。先在灰階訓練集測，過關才談彩色。

驗證鎖定（計算前寫下，不再更改）
- 資料：灰階訓練集模組（同 exp29：拉正 100×60、切邊 [3:-3,5:-5]），每片先減自己的中位數，再除以 32 並截到 [-3, 3]。
- 分組：G01–G04（有熱斑的組）輪流留一組當測試；自編碼器只用「其他組的正常模組」訓練（不看留出組的任何東西）。
  訓練集裡再切 10% 正常模組當驗證，用重建損失做 early stop（patience 3，最多 30 epoch）。
- 分數：重建誤差的正值部分（原圖 − 重畫，只算比重畫更亮的地方），取 p99.5。
- 指標：
  A. 全部模組 熱斑 vs 正常 的 AUC（池化四組的留出結果），和現有 peak_z、self_z 比。
  B. 只看「現行規則判成熱斑」的模組，真熱斑 vs 誤判 的 AUC（這才是能不能減誤判的關鍵）。
- 通過條件：B ≥ 0.70，而且 A 不低於 peak_z 的 A − 0.02。不通過就停，不做彩色。
- 執行條件：seed 0，RTX 3070，batch 256，Adam lr 1e-3。只算分數，不改任何檔案。"""
import csv, glob, json, os, sys, time
import cv2, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\project\熱斑觀念整理"); import hotspot_rules as R
torch.manual_seed(0); np.random.seed(0)
os.chdir(r"D:\aicup_pv_baseline"); t0 = time.time()
cache = r"D:\aicup_pv_baseline\outputs\exp29\crops.npy"
d = np.load("outputs/exp29/features.npz"); y, G, base = d["y"].astype(bool), d["grp"], d["base"].astype(bool)
if os.path.exists(cache):
    X = np.load(cache)
else:
    X = []
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        stem = os.path.splitext(os.path.basename(lp))[0]
        sh = [s for s in json.load(open(lp, encoding="utf-8"))["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        if len(sh) < 4: continue
        g = cv2.imdecode(np.fromfile(f"data/train/IR/image/{stem}.jpg", np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        for x in sh:
            p = np.asarray(x["points"], np.float32)
            if len(p) == 2: p = np.float32([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]])
            M = cv2.getPerspectiveTransform(R._order(p), np.float32([[0, 0], [R.W, 0], [R.W, R.H], [0, R.H]]))
            c = cv2.warpPerspective(g, M, (R.W, R.H))[3:-3, 5:-5]
            X.append(np.clip((c - np.median(c)) / 32, -3, 3))
    X = np.array(X, np.float32); np.save(cache, X)
assert len(X) == len(y), (len(X), len(y))
X = np.pad(X, ((0, 0), (2, 2), (3, 3)))   # 54×90 → 58×96（方便下採樣）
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
def fit(idx):
    rng = np.random.default_rng(0); idx = rng.permutation(idx); nv = len(idx) // 10; va, tr = idx[:nv], idx[nv:]
    net = AE().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); best, bad, state = 1e9, 0, None
    Xt = torch.tensor(X)[:, None]
    for ep in range(30):
        net.train()
        for i in range(0, len(tr), 256):
            b = Xt[tr[rng.permutation(len(tr))[:256]] if False else tr[i:i + 256]].to(dev)
            l = ((net(b) - b) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = np.mean([((net(Xt[va[i:i + 512]].to(dev)) - Xt[va[i:i + 512]].to(dev)) ** 2).mean().item() for i in range(0, len(va), 512)])
        if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3: break
    net.load_state_dict(state); return net, ep + 1, best
def score(net, idx):
    Xt = torch.tensor(X)[:, None]; out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            b = Xt[idx[i:i + 512]].to(dev); r = (b - net(b)).clamp(min=0)[:, 0, 2:-2, 3:-3].cpu().numpy()
            out += list(np.percentile(r.reshape(len(r), -1), 99.5, axis=1))
    return np.array(out)
S = np.full(len(y), np.nan)
for g in ["G01", "G02", "G03", "G04"]:
    te = np.where(G == g)[0]; tr = np.where((G != g) & ~y)[0]
    net, ep, vl = fit(tr); S[te] = score(net, te); print(f"留出 {g}：訓練正常模組 {len(tr)}，{ep} epoch，驗證損失 {vl:.4f}", flush=True)
m = ~np.isnan(S); pz, sz = d["peak_z"], d["self_z"]
def auc(v, msk): v = np.nan_to_num(v, nan=-9); return roc_auc_score(y[msk], v[msk])
mb = m & base
print(f"\nA 全部模組（G01–G04，{m.sum()} 片，熱斑 {(y & m).sum()}）AUC：重建誤差 {auc(S, m):.3f} | peak_z {auc(pz, m):.3f} | self_z {auc(sz, m):.3f}")
print(f"B 規則判熱斑的模組（{mb.sum()} 片，真 {(y & mb).sum()}、誤判 {(~y & mb).sum()}）AUC：重建誤差 {auc(S, mb):.3f} | peak_z {auc(pz, mb):.3f} | self_z {auc(sz, mb):.3f}")
for g in ["G01", "G02", "G03", "G04"]:
    mg = mb & (G == g)
    if (y & mg).any() and (~y & mg).any(): print(f"   {g} B：重建 {auc(S, mg):.3f} peak_z {auc(pz, mg):.3f}（真 {(y & mg).sum()} 誤 {(~y & mg).sum()}）")
ok = auc(S, mb) >= 0.70 and auc(S, m) >= auc(pz, m) - 0.02
print("→", "通過（可以考慮下一步）" if ok else "不通過（停，不做彩色）", f"| run {time.time() - t0:.0f}s")
np.save(r"D:\aicup_pv_baseline\outputs\exp29\recon_score.npy", S)
