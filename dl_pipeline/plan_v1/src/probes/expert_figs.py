"""Figures for the PV-expert review pack (CPU only). Writes PNGs to /tmp/expert_pack/."""
import sys, json, collections; sys.path.insert(0, "src")
import numpy as np, cv2, pandas as pd, common as C, reasonbank as RB, preproc as P
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Noto Sans CJK TC"; OUT = "/tmp/expert_pack"
pal = json.load(open("cache/ir_palette_info.json")); iscol = lambda k: bool((pal.get(k) or {}).get("pseudo"))
gt = RB.gt_with_causes(C.load_gt()); G = C.groups()
NAME = {"hotspot_0": "板破裂發熱 (G04)", "hotspot_1": "隱裂/電性異常 (G02,G01)", "hotspot_2": "旁路二極體/電池串 (G03)", "hotspot_3": "電池片裂紋 (G04)"}

def crop(img, q, pad=1.2, size=230, color=(0, 255, 0)):
    img = img.copy(); q = np.asarray(q); x0, y0 = q.min(0); x1, y1 = q.max(0); p = pad * max(x1 - x0, y1 - y0) + 6
    H, W = img.shape[:2]; X0, Y0, X1, Y1 = int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(W, x1 + p)), int(min(H, y1 + p))
    cv2.polylines(img, [q.astype(np.int32).reshape(-1, 1, 2)], True, color, 1)
    c = img[Y0:Y1, X0:X1]; s = size / max(c.shape[:2]); return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
rgb = lambda split, mod, stem: cv2.cvtColor(cv2.imread(str(C.raw_path(split, mod, stem))), cv2.COLOR_BGR2RGB)

# Fig 1: training IR hotspot examples per cause (gray, the only domain seen in training)
fig, ax = plt.subplots(4, 5, figsize=(15, 12.5))
for r, cl in enumerate(["hotspot_0", "hotspot_1", "hotspot_2", "hotspot_3"]):
    seen = []
    for k, objs in gt.items():
        if "/IR/" not in k: continue
        for o in objs:
            if o.get("cause") == cl and k not in seen and len(seen) < 5: seen.append(k); 
            if o.get("cause") == cl and seen and seen[-1] == k and len(seen) <= 5 and not hasattr(o, "_d"):
                pass
    for c_, k in enumerate(seen):
        sp, mod, stem = C.parse_key(k); o = next(o for o in gt[k] if o.get("cause") == cl)
        ax[r, c_].imshow(crop(rgb(sp, mod, stem), o["points"], color=(255, 0, 0))); ax[r, c_].set_title(f"{stem}", fontsize=9); ax[r, c_].axis("off")
    ax[r, 0].text(-0.15, 0.5, NAME[cl], transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=12)
fig.suptitle("圖 1　訓練集 IR 熱斑範例（依成因群，紅框為標註模組）——訓練集 IR 100% 為灰階", fontsize=14); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_train_hotspots.png", dpi=110); plt.close(fig)

# Fig 2: domain gap — train gray vs simulated pseudo-colour vs real test pseudo-colour
rng = np.random.default_rng(0); tr = ["train_0001", "train_0003", "train_0020"]
te = [s for s in C.stems("test") if iscol(C.key_of("test", "IR", s))][:3]
fig, ax = plt.subplots(3, 3, figsize=(15, 13))
for i, s in enumerate(tr):
    g = cv2.cvtColor(cv2.imread(str(C.raw_path("train", "IR", s))), cv2.COLOR_BGR2GRAY); m = C.load_mask("train", "IR", s)
    sim = P.random_colormap(g, rng, mask=m, palettes=("ironbow",), p_clip=1.0)
    ax[i, 0].imshow(g, cmap="gray"); ax[i, 0].set_title(f"訓練 {s}（原始灰階）", fontsize=10)
    ax[i, 1].imshow(sim); ax[i, 1].set_title("我們的模擬偽彩色（ironbow + AGC 截頂 + JPEG）", fontsize=10)
    ax[i, 2].imshow(rgb("test", "IR", te[i])); ax[i, 2].set_title(f"真實測試偽彩色 {te[i]}", fontsize=10)
for a in ax.ravel(): a.axis("off")
fig.suptitle("圖 2　領域落差：訓練灰階 vs 模擬偽彩色 vs 真實測試偽彩色", fontsize=14); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_domain_gap.png", dpi=100); plt.close(fig)

# Fig 3: intensity statistics (in-mask) train gray vs test inverted gray (pseudo-colour) vs test gray
def stats(split, stems):
    v = []; sat = []
    for s in stems:
        g = cv2.imread(str(C.CACHE / "ir_gray" / split / f"{s}.png"), 0); m = C.load_mask(split, "IR", s)
        x = g[m]; v.append(np.histogram(x, bins=64, range=(0, 256))[0] / max(1, x.size)); sat.append((x >= 250).mean())
    return np.mean(v, 0), np.array(sat)
trs = list(C.stems("train"))[::8]; tes = list(C.stems("test")); tc = [s for s in tes if iscol(C.key_of("test", "IR", s))]; tg = [s for s in tes if s not in tc][::4]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5)); xs = np.arange(64) * 4
for lab, ss, sp in [("訓練灰階", trs, "train"), ("測試灰階", tg, "test"), ("測試偽彩色(反演後)", tc, "test")]:
    h, sat = stats(sp, ss); ax[0].plot(xs, h, label=lab); ax[1].hist(sat * 100, bins=30, alpha=0.5, label=f"{lab} 中位數 {np.median(sat)*100:.2f}%")
ax[0].set_title("遮罩內灰階強度分布"); ax[0].set_xlabel("灰階值（越亮越熱）"); ax[0].legend()
ax[1].set_title("每張圖飽和像素比例（灰階 ≥ 250）"); ax[1].set_xlabel("%"); ax[1].legend()
fig.suptitle("圖 3　測試偽彩色影像的高溫端被相機自動增益（AGC）截頂", fontsize=13); fig.tight_layout(); fig.savefig(f"{OUT}/fig3_intensity.png", dpi=110); plt.close(fig)

# Fig 4: failure mode — warm region on a dense pseudo-colour array (our OBB vs official baseline) + rise channel
base = json.load(open("submissions/sub_v0_official_baseline.json")); c = pd.read_parquet("test_preds/candidates.parquet")
for s in ("test_330", "test_543"):
    k = C.key_of("test", "IR", s); im = rgb("test", "IR", s); th = cv2.imread(str(C.norm_path("test", "IR", s)))
    a = im.copy()
    for r in c[(c.key == k) & (c.f_anom_obb >= 0.5)].itertuples(): cv2.polylines(a, [C.poly_from_json(r.poly).astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 0), 2)
    for o in base[k]:
        if o["label"] == "hotspot": cv2.polylines(a, [np.asarray(o["points"], np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    ax[0].imshow(im); ax[0].set_title(f"{s} 原圖（偽彩色）"); ax[1].imshow(a); ax[1].set_title("紅：我們的 OBB 熱斑信心≥0.5　青：官方 baseline 熱斑")
    ax[2].imshow(th[:, :, 1], cmap="magma"); ax[2].set_title("我們的『相對全圖中位數溫升』通道（輸入給模型）")
    for x in ax: x.axis("off")
    fig.suptitle(f"圖 4　大型陣列上的整片暖區：是真熱斑還是視角/日照/AGC 造成？（{s}）", fontsize=13); fig.tight_layout(); fig.savefig(f"{OUT}/fig4_{s}.png", dpi=95); plt.close(fig)
print("done")
