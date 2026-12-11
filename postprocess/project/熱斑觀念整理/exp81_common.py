"""實驗 81 共用：多尺度（小波）偵測統計量。模擬（exp81b）與真實資料（exp81c）呼叫同一份程式，保證定義完全一樣。
每片模組先用和 hotspot_rules 相同的方式拉正成 100×60（R.W × R.H），切邊 [3:-3, 5:-5] → 54×90。

統計量（原始值；之後另外做『和 16 片鄰居比』的 robust z）：
  現有（照抄定義）：
    P995    切邊後 p99.5（R1 的原始值）
    R4RAW   p99.5 − 整片（未切邊）中位數（R4 的原始值）
    SELF    p99.5 − 切邊後中位數（彩色白點）
    STRO    最亮的長邊 1/3 帶平均 − 其他兩帶平均（exp68a STRIPE_O）
    STRL    同上，在低頻影像（2D FFT 半徑 1–3，不含直流）上算（exp68a STRIPE_L）
    FOUR    現用閘門『傅立葉帶阻殘差』（exp40 原式，只當對照）
  多尺度候選（小波與 LoG 之前先減最小平方平面，避免鏡射邊界把斜坡變成假峰）：
    ATW{j}  à trous（不抽樣、B3 樣條）小波第 j 層細節係數的最大值，j = 1..4（尺度約 2^j 像素）；灰階單位
    ATWS{j} 同上 ÷ 這片模組自己第 j 層係數的 robust σ（1.4826 × MAD）→ 模組內信雜比（無單位）
    ATWC    跨尺度一致：每個像素取 min(ATW2/σ2, ATW3/σ3)，再取最大值（只有兩個尺度都亮的地方才算）
    LOG     尺度正規化 LoG（σ² × −∇²G_σ）在 σ = 1.5, 2.5, 4, 6 的最大反應（灰階單位）
    CELL1   電池片格（6 × 10 格、每格取中間 6 × 6 像素平均）去掉最小平方平面後，最熱一格 ÷ 殘差 robust σ
    CELL4   同上，2 × 2 格平均的最大值 ÷ (σ / 2)
    SUB     子串（短邊 3 等分 = 每帶 2 列電池片）GLRT：電池格平均對 [1, 長邊座標, 短邊座標, 帶指標] 回歸，
            帶指標係數的 t 值（σ 用殘差 robust σ），三帶取最大 → 一起估平面，邊緣帶不會被斜率吃掉太多
"""
import cv2
import numpy as np

W, H = 100, 60
WD = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16
LOG_SIG = (1.5, 2.5, 4.0, 6.0)
_h, _w = H - 6, W - 10
_rad = np.hypot(np.fft.fftfreq(_h)[:, None] * _h, np.fft.fftfreq(_w)[None, :] * _w)
LOWMASK = (_rad > 0) & (_rad <= 3)
# 電池格座標（6 列 × 10 行）
_cr, _cc = np.mgrid[0:6, 0:10]
XC = np.column_stack([np.ones(60), (_cc.ravel() - 4.5) / 4.5, (_cr.ravel() - 2.5) / 2.5])
PXC = np.linalg.pinv(XC)
SUBX = []
for _b in range(3):
    s = ((_cr.ravel() // 2) == _b).astype(float)
    X4 = np.column_stack([XC, s]); SUBX.append((X4, np.linalg.pinv(X4), float(np.linalg.inv(X4.T @ X4)[3, 3])))
NAMES = ["P995", "R4RAW", "SELF", "STRO", "STRL"] + [f"ATW{j}" for j in range(1, 5)] + [f"ATWS{j}" for j in range(1, 5)] + \
        ["ATWC", "LOG", "CELL1", "CELL4", "SUB", "FOUR"]
_rad54 = np.hypot(np.fft.fftfreq(_h)[:, None] * _h, np.fft.fftfreq(_w)[None, :] * _w)


def fourier40(ci):
    """現用閘門『傅立葉帶阻殘差』（exp40 原式；crop 先照 exp29 減中位數 ÷ 32、截到 ±3）——只當對照。"""
    c = np.clip((ci - np.median(ci)) / 32, -3, 3).astype(np.float32)
    Fc = np.fft.fft2(c); mag = np.abs(Fc); m = np.ones_like(mag); m[_rad54 <= 3] = 0; mm = mag * m
    r0 = np.argmax(mm.max(1)); c0 = np.argmax(mm.max(0)); m[r0, :] = 0; m[(-r0) % _h, :] = 0; m[:, c0] = 0; m[:, (-c0) % _w] = 0
    return float(np.percentile(np.clip(np.real(np.fft.ifft2(Fc * m)), 0, None), 99.5))
# 小波與 LoG 之前先減掉最小平方平面（鏡射邊界遇到斜坡會在邊上造出假的峰；平面本來就是要去掉的干擾）
_yy, _xx = np.mgrid[0:_h, 0:_w]
A54 = np.column_stack([np.ones(_h * _w), (_xx.ravel() - (_w - 1) / 2) / _w, (_yy.ravel() - (_h - 1) / 2) / _h])
P54 = np.linalg.pinv(A54)


def detrend(ci):
    v = ci.astype(np.float64).ravel(); return (v - A54 @ (P54 @ v)).reshape(ci.shape).astype(np.float32)


def rmad(v):
    v = np.asarray(v, np.float64).ravel(); return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def atrous(x, J=4):
    """不抽樣小波（à trous，B3 樣條，鏡射邊界）。回傳細節層 w_1..w_J 與最後的平滑層。"""
    c = x.astype(np.float32); ws = []
    for j in range(J):
        st = 2 ** j; k = np.zeros(4 * st + 1, np.float32); k[::st] = B3
        cn = cv2.sepFilter2D(c, -1, k, k, borderType=cv2.BORDER_REFLECT)
        ws.append(c - cn); c = cn
    return ws, c


def log_max(x):
    best = -np.inf
    for s in LOG_SIG:
        g = cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT)
        best = max(best, float((-(s ** 2) * cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)).max()))
    return best


def stripe(x):
    th = x.shape[0] // 3; b = [x[j * th:(j + 1) * th].mean() for j in range(3)]; jb = int(np.argmax(b))
    return float(b[jb] - np.mean([b[j] for j in range(3) if j != jb]))


def crop(g, pts, order_fn):
    p = np.asarray(pts, np.float32)
    if len(p) == 2: (x0, y0), (x1, y1) = p; p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    M = cv2.getPerspectiveTransform(order_fn(p), WD)
    return cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_LINEAR), p.mean(0)


def stats(c):
    """c = 拉正後 60×100（float32）。回傳 NAMES 順序的原始統計量。"""
    ci = c[3:-3, 5:-5]; p995 = float(np.percentile(ci, 99.5)); out = [p995, p995 - float(np.median(c)), p995 - float(np.median(ci)), stripe(ci)]
    out.append(stripe(np.real(np.fft.ifft2(np.fft.fft2(ci) * LOWMASK))))
    dt = detrend(ci); ws, _ = atrous(dt, 4); sg = [max(rmad(w), 0.25) for w in ws]
    out += [float(w.max()) for w in ws] + [float(w.max()) / s for w, s in zip(ws, sg)]
    out.append(float(np.minimum(ws[1] / sg[1], ws[2] / sg[2]).max()))
    out.append(log_max(dt))
    cm = c.reshape(6, 10, 10, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3)).ravel().astype(np.float64)
    r = cm - XC @ (PXC @ cm); s_r = max(rmad(r), 0.25); R6 = r.reshape(6, 10)
    out.append(float(r.max()) / s_r)
    b4 = (R6[:-1, :-1] + R6[1:, :-1] + R6[:-1, 1:] + R6[1:, 1:]) / 4; out.append(float(b4.max()) / (s_r / 2))
    ts = []
    for X4, P4, v33 in SUBX:
        beta = P4 @ cm; e = cm - X4 @ beta; ts.append(beta[3] / (max(rmad(e), 0.25) * np.sqrt(v33)))
    out.append(float(max(ts)))
    out.append(fourier40(ci))
    return np.array(out, np.float64)


def robust_z(v, cents, k=16, floor=1.0):
    """和 hotspot_rules._robust_z 相同（最近 k 片、中位數、1.4826 × MAD，分母下限 floor）。"""
    v = np.asarray(v, float); n = len(v); out = np.full(n, np.nan)
    if n < 4: return out
    D = np.linalg.norm(cents[:, None] - cents[None], axis=2); np.fill_diagonal(D, np.inf)
    for i in range(n):
        nv = v[np.argsort(D[i])[:min(k, n - 1)]]; nv = nv[~np.isnan(nv)]
        if len(nv) < 3 or np.isnan(v[i]): continue
        m = np.median(nv); out[i] = (v[i] - m) / max(1.4826 * np.median(np.abs(nv - m)), floor)
    return out


# 鄰居 z 的分母下限：灰階單位的量 = 1 灰階（同 R1/R4）；無單位的信雜比 = 0.1
FLOOR = {n: (0.1 if n.startswith("ATWS") or n in ("ATWC", "CELL1", "CELL4", "SUB") else (0.03 if n == "FOUR" else 1.0)) for n in NAMES}


def zall(raw, cents):
    """raw：n × len(NAMES)；回傳每個統計量的鄰居 robust z（n × len(NAMES)）。"""
    return np.column_stack([robust_z(raw[:, j], cents, 16, FLOOR[n]) for j, n in enumerate(NAMES)])
