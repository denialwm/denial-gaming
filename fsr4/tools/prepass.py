# FSR 4 INT8 prepass (shader 0302) in NumPy, compared with a dump.
# Usage: prepass.py DUMPDIR [IDX]
# Per output pixel: 7 features (color luma, reprojected history luma, chroma
# difference, 4 recurrent channels, all mapped to [-1, 1] in fp16), then a
# 2x2 stride-2 fp16 conv to 16 channels, (acc + bias) * 64 rounded to int8.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsr4lib import *

f32, f16 = np.float32, np.float16
OW, OH = 1920, 1080


def r11g11b10(u):
    def dec(v, mb):
        e = (v >> mb) & 31; m = v & ((1 << mb) - 1)
        return np.where(e == 0, m / f32(1 << mb) * f32(2.0 ** -14),
                        (1 + m / f32(1 << mb)) * np.exp2(e.astype(f32) - 15)).astype(f32)
    return np.stack([dec(u & 2047, 6), dec((u >> 11) & 2047, 6), dec(u >> 22, 5)], -1)


def run(D, idx, hist=None, rec=None, W=None):
    """The prepass of the dispatch idx. hist (H, W, 4 fp16) and rec (H, W, 4
    uint8) are last frame's History and Recurrent, by default the dumped
    ones. Returns the int8 tensor (540, 960, 16) and HistoryReprojected
    (H, W, 3 float32)."""
    img = lambda name, dt, ch: D.raw(idx, name).view(dt).reshape(OH, OW, ch)
    cb = D.raw(idx, "va_").view(f32)[:28].reshape(7, 4)
    cbu = cb.view(np.uint32)
    RW, RH = int(cbu[4, 3]), int(cbu[5, 0])
    color = r11g11b10(D.raw(idx, "HDR11Color").view(np.uint32).reshape(OH, OW))
    depth = img("DepthTarget", f32, 1)[..., 0]
    mv = img("MotionVectorTarget", f16, 4).astype(f32)
    hist = img("FSR4UPSCALER_History", f16, 4) if hist is None else hist
    rec = (img("FSR4UPSCALER_Recurrent", np.uint8, 4) if rec is None else rec).astype(f32) / f32(255)
    expo = D.raw(idx, "FSR4UPSCALER_AutoExposure").view(f32)

    py, px = np.mgrid[0:OH, 0:OW].astype(f32)
    s1 = cb[1]
    p94 = (s1[0] * f32(0.5) + f32(-0.5)) + s1[0] * px
    p95 = (s1[1] * f32(0.5) + f32(-0.5)) + s1[1] * py
    p98, p99 = p94 + s1[2], p95 + s1[3]
    x0, y0 = np.floor(p98).astype(np.int64), np.floor(p99).astype(np.int64)

    # Color: 2x2 Gaussian-weighted log encode.
    k125 = expo[0] / cb[5, 1] * f32(150)
    enc = lambda c: np.maximum(np.log2(c * k125 + f32(1)) * f32(0.08137547969818115), f32(0))
    def gw(d, s):
        t = s * np.abs(d)
        return np.exp2(t * t * f32(-3.2654933929443359))
    wx0, wx1 = gw(x0.astype(f32) - p98, cb[0, 2]), gw((x0 + 1).astype(f32) - p98, cb[0, 2])
    wy0, wy1 = gw(y0.astype(f32) - p99, cb[0, 3]), gw((y0 + 1).astype(f32) - p99, cb[0, 3])
    w242, w243, w244, w245 = wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1
    w249 = (w244 + wy0 * (wx1 + wx0)) + w245
    cx = lambda x: np.clip(x, 0, RW - 1); cy = lambda y: np.clip(y, 0, RH - 1)
    c00, c01 = color[cy(y0), cx(x0)], color[cy(y0), cx(x0 + 1)]
    c10, c11 = color[cy(y0 + 1), cx(x0)], color[cy(y0 + 1), cx(x0 + 1)]
    col = ((((w242[..., None] * enc(c00)) + w243[..., None] * enc(c01)) + w244[..., None] * enc(c10)) + w245[..., None] * enc(c11)) / w249[..., None]
    w277 = np.maximum(np.maximum(np.maximum(w242, w243), w244), w245) * f32(0.1)

    # Motion vector at the nearest depth (largest value) of the 3x3 render texels.
    def rpos(o, s, p):
        return np.round(((s * f32(0.5) + f32(-0.5)) + s * (p + f32(o)))).astype(np.int64)
    xs = [rpos(o, s1[0], px) for o in (-1, 0, 1)]; ys = [rpos(o, s1[1], py) for o in (-1, 0, 1)]
    order = [(1, 1), (0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]
    def fetch(a, y, x):
        ok = (x >= 0) & (y >= 0) & (x < OW) & (y < OH)
        return np.where(ok[..., None] if a.ndim == 3 else ok, a[np.clip(y, 0, OH - 1), np.clip(x, 0, OW - 1)], 0)
    dz = np.stack([fetch(depth, ys[j], xs[i]) for i, j in order])
    best = np.argmax(dz, axis=0)
    bx = np.choose(best, [xs[i] for i, j in order]); by = np.choose(best, [ys[j] for i, j in order])
    m = fetch(mv, by, bx)
    m373, m374 = cb[2, 0] * m[..., 0], cb[2, 1] * m[..., 1]
    valid = ~(np.isnan(m373) | np.isnan(m374) | np.isinf(m373) | np.isinf(m374) | (m373 > 1e6) | (m374 > 1e6))
    m373 = np.where(valid, m373, 0); m374 = np.where(valid, m374, 0)
    q415 = np.where(np.abs(m373) <= cb[0, 0] * f32(0.03125), f32(0), m373) * f32(OW) + px
    q416 = np.where(np.abs(m374) <= cb[0, 1] * f32(0.03125), f32(0), m374) * f32(OH) + py
    inside = valid & (q415 >= 0) & (q415 <= f32(OW - 1)) & (q416 >= 0) & (q416 <= f32(OH - 1))

    def bilinear(a, u, v):
        """Linear clamp-to-edge sample at normalized (u, v)."""
        x, y = u * f32(OW) - f32(0.5), v * f32(OH) - f32(0.5)
        xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = (x - xi)[..., None], (y - yi)[..., None]
        g = lambda yy, xx: a[np.clip(yy, 0, OH - 1), np.clip(xx, 0, OW - 1)].astype(f32)
        return (g(yi, xi) * (1 - fx) + g(yi, xi + 1) * fx) * (1 - fy) + (g(yi + 1, xi) * (1 - fx) + g(yi + 1, xi + 1) * fx) * fy

    # Catmull-Rom history in 9 bilinear taps.
    def cr(q):
        p = q + f32(0.5); b = np.floor(p + f32(-0.5)); c = b + f32(0.5); t = p - c
        w0 = (((1 - t * f32(0.5)) * t) + f32(-0.5)) * t
        w2 = (((f32(2) - t * f32(1.5)) * t) + f32(0.5)) * t
        w3 = (t * f32(0.5) + f32(-0.5)) * (t * t)
        w12 = (((t * f32(1.5) + f32(-2.5)) * (t * t)) + f32(1)) + w2
        return b, c, w0, w12, w3, w2
    bx_, cx_, w0x, w12x, w3x, w2x = cr(q415); by_, cy_, w0y, w12y, w3y, w2y = cr(q416)
    ux = [(bx_ + f32(-0.5)) / f32(OW), ((w2x / w12x) + cx_) / f32(OW), (bx_ + f32(2.5)) / f32(OW)]
    vy = [(by_ + f32(-0.5)) / f32(OH), ((w2y / w12y) + cy_) / f32(OH), (by_ + f32(2.5)) / f32(OH)]
    S = [[bilinear(hist, ux[i], vy[j]).astype(f16).astype(f32) for i in range(3)] for j in range(3)]
    Wf = lambda a: a[..., None]
    row = lambda j: ((S[j][1] * Wf(w12x)) + S[j][0] * Wf(w0x)) + S[j][2] * Wf(w3x)
    h = (((row(1) * Wf(w12y)) + row(0) * Wf(w0y)) + row(2) * Wf(w3y))[..., :3]
    r = bilinear(rec, (q415 + f32(0.5)) / f32(OW), (q416 + f32(0.5)) / f32(OH)).astype(f16).astype(f32)
    h = np.where(inside[..., None], h, 0); r = np.where(inside[..., None], r, 0)
    k684 = expo[1] / cb[5, 2]
    dec = np.maximum((np.exp2(np.maximum(h, 0) * f32(12.28870391845703125)) + f32(-1)) * f32(0.006666666828095913), f32(0)) / k684
    hp = np.where(valid[..., None], enc(dec) * Wf(f32(1) - w277) + Wf(w277) * col, 0)

    # Features and the 2x2 fp16 conv.
    lum = lambda c: ((c[..., 1] * f32(0.7152000069618225)) + c[..., 0] * f32(0.2125999927520752)) + c[..., 2] * f32(0.0722000002861023)
    l734, l739 = lum(col), lum(hp)
    a743 = (((col[..., 2] - l734) - hp[..., 2]) + l739) * f32(0.5389092564582825)
    a749 = (((col[..., 0] - l734) - hp[..., 0]) + l739) * f32(0.6350012421607971)
    one = f16(1); two = f16(2)
    F = np.stack([l734.astype(f16) * two - one, l739.astype(f16) * two - one,
                  np.sqrt(((a749 * a749) + f32(1e-6)) + a743 * a743).astype(f16)]
                 + [r[..., c].astype(f16) * two - one for c in range(4)] + [np.zeros((OH, OW), f16)], -1)
    Wt = D.weights() if W is None else W
    wq = Wt[:1024].view(f16).reshape(2, 16, 2, 8)  # [dy][out][dx][feature]
    bias = Wt[1024:1088].view(f32)
    v = np.zeros((OH, OW, 16), f32)
    for dy in range(2):
        for dx in range(2):
            sub = F[dy::2, dx::2][:, :, None, :]
            p = (sub * wq[dy, :, dx][None, None]).astype(f32)
            v[dy::2, dx::2] = (((f32(0) + (p[..., 0] + p[..., 1])) + (p[..., 2] + p[..., 3])) + (p[..., 4] + p[..., 5])) + (p[..., 6] + p[..., 7])
    acc = (v[0::2, 0::2] + v[0::2, 1::2]) + (v[1::2, 0::2] + v[1::2, 1::2])
    return np.clip(f32round((acc + bias) * f32(64)), -128, 127), hp


if __name__ == "__main__":
    D = Dump(sys.argv[1]); idx = int(sys.argv[2]) if len(sys.argv) > 2 else 8701
    out, hp = run(D, idx)
    got_hr = D.raw(idx, "FSR4UPSCALER_HistoryReprojected").view(f16).reshape(OH, OW, 4)[:, :, :3].astype(f32)
    d = np.abs(hp.astype(f16).astype(f32) - got_hr)
    print("HistoryReprojected: exact %.4f, max diff %.5f" % ((d == 0).mean(), d.max()))
    got = tensor(D.scratch(idx), 0, 540, 960)[1:541, 1:961]
    dd = np.abs(out - got)
    print("tensor: exact %.5f, off by 1 %.5f, worse %d of %d" % ((dd == 0).mean(), (dd == 1).mean(), (dd > 1).sum(), dd.size))
