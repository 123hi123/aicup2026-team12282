"""實驗 108：使用者質疑『整片均勻就拿掉這招已經用在 v63h』→ 查清楚 v63h 裡還剩多少『整片均勻』的彩色熱斑。
均勻 = hotspot_rules.module_scores 的 uniform_z < UNIFORM_THR（R2 同一個量），在隊友框（= v63h 的框）上算（實驗 97 的 uz80）；
另看 v46 框上的 UZ（R2 當初用的框）。和已知的批比：S2（R2 降掉、隊友說是，真 0.10）、S1 證實（真 0.44，分均勻 / 不均勻）。
只新增 exp108。"""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp97_fourier_wavelet_public.py", encoding="utf-8").read()
exec(src.split("SC = {}")[0])          # T、A、S2、F84、D83、n、F68、m2b、uz80、UZ、v80、SUB、R
E20 = np.load("outputs/exp20_color.npz"); F20 = E20["F"]
L = lambda f: json.load(open(os.path.join(SUB, f), encoding="utf-8"))
v63, tm = L("v63h_ours_full_protect.json"), L(r"隊友_0854\sub_v2_crack12_tmhot.json")
lab = lambda d, i: d[m2b[i][0]][m2b[i][1]]["label"] if i in m2b else None
h63 = np.array([lab(v63, i) == "hotspot" for i in range(n)]); htm = np.array([lab(tm, i) == "hotspot" for i in range(n)])
uz = np.array([uz80.get(f"{m2b[i][0]}|{m2b[i][1]}", np.nan) if i in m2b else np.nan for i in range(n)])
THR = R.UNIFORM_THR; u80 = uz < THR; u46 = UZ < THR
print(f"均勻門檻 UNIFORM_THR = {THR}")
print(f"v63h 彩色熱斑（對得到 v46 框的）{h63.sum()}：隊友框上均勻 {int((h63 & u80).sum())}、v46 框上均勻 {int((h63 & u46).sum())}、兩套框都均勻 {int((h63 & u80 & u46).sum())}")
G = {"S2（R2 降掉、隊友說是）真 0.10": S2, "S1 證實 真 0.44：均勻（隊友框）": A & u80, "S1 證實 真 0.44：不均勻": A & ~u80,
     "v63h 均勻 + 隊友說是 + 非證實（v77 那批）": h63 & htm & u80 & ~A, "v63h 均勻 + 隊友不是（v70 那批）": h63 & ~htm & u80 & ~A,
     "v63h 兩套框都均勻 + 隊友說是 + 非證實": h63 & htm & u80 & u46 & ~A, "v63h 不均勻（其餘）": h63 & ~u80 & ~A}
print(f"\n{'':40s} | 片數 | uz 隊友框 | uz v46框 | R1_O | ZE_O | 白點 | 同圖亮度 abs")
for nm, M in G.items():
    print(f"{nm:40s} | {M.sum():4d} | {np.nanmedian(uz[M]):6.2f} | {np.nanmedian(UZ[M]):6.2f} | {np.median(F68['R1_O'][M]):5.2f} | {np.median(F68['ZE_O'][M]):5.2f} | {np.median(F20[M, 0]):5.1f} | {np.median(F20[M, 2]):5.1f}")
print(f"\nS2 在隊友框上也均勻的比例：{np.mean(u80[S2]):.0%}；S1 證實在隊友框上均勻：{np.mean(u80[A]):.0%}（v46 框：{np.mean(u46[A]):.0%}）")
np.save("outputs/exp108_v77set_mask.npy", h63 & htm & u80 & ~A)
