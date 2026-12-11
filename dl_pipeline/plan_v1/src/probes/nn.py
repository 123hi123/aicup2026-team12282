import sys; sys.path.insert(0, "src")
import numpy as np, cv2, common as C, collections
def th(split, stem):
    m = cv2.imread(str(C.mask_path(split, "EO", stem)), 0); g = cv2.imread(str(C.raw_path(split, "EO", stem)), 0)
    return np.concatenate([cv2.resize(m, (48, 27), interpolation=cv2.INTER_AREA).ravel() / 255.0,
                           cv2.resize(g, (48, 27), interpolation=cv2.INTER_AREA).ravel() / 255.0]).astype(np.float32)
tr = list(C.stems("train")); te = list(C.stems("test"))
A = np.stack([th("train", s) for s in tr]); B = np.stack([th("test", s) for s in te])
D = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).mean(-1))
nn = D.argmin(1); dmin = D.min(1)
# within-train nearest-neighbour distance as reference
Dt = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).mean(-1)); np.fill_diagonal(Dt, 9); dtr = Dt.min(1)
print("train->train NN dist p50/p90:", np.round(np.percentile(dtr, [50, 90]), 3))
print("test ->train NN dist p10/p50/p90:", np.round(np.percentile(dmin, [10, 50, 90]), 3))
thr = np.percentile(dtr, 90)
print(f"test images with a train near-duplicate (dist <= train p90 {thr:.3f}): {(dmin <= thr).sum()}/{len(te)}")
G = C.groups(); print("nearest-train group histogram:", collections.Counter(G[tr[i]] for i in nn).most_common())
gt = C.load_gt("EO")
for s in ["test_046", "test_562", "test_501", "test_074", "test_201", "test_524", "test_114", "test_512"]:
    i = te.index(s); j = nn[i]; objs = gt[C.key_of("train", "EO", tr[j])]
    print(s, "->", tr[j], G[tr[j]], f"d={dmin[i]:.3f}", "cracks:", sum(o["label"] == "crack" for o in objs), "panels:", len(objs))
