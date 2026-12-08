# FSR 4 INT8 final pass (shader 0022) in NumPy, compared with a dump.
# Usage: final.py DUMPDIR [IDX]
# Residual block 12 on the 540 tensor, then a 1x1 head 16 -> 4 sub-pixels x
# 8 values (biases shared): 4 sigmoids for Recurrent, and kernel shape
# (tanh correlation, two 2*sigmoid axis scales) plus a sigmoid history weight
# for a 3x3 anisotropic Gaussian upsample of the log-encoded render color.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsr4lib import *
from prepass import r11g11b10

f32, f16 = np.float32, np.float16
OW, OH = 1920, 1080
K = f32(0.0007044409285299479961395263671875)


def head(W, x):
    """Block 12 and the head on the pass 11 tensor (540, 960, 16): the head
    values (540, 960, 4 sub-pixels, 8)."""
    y, _ = block(np.pad(x.astype(np.int64), ((1, 1), (1, 1), (0, 0))), W, 126720, 16, 16, 8, 7,
                 f32(1 / 16), f32(1 / 1024), f32(16))
    hw = W[130432:130944].view(np.int8).reshape(4, 8, 16).astype(np.int64)  # [sub][out][in]
    hb = W[130944:130976].view(np.int32).astype(np.int64)
    return np.einsum("hwi,soi->hwso", y, hw) + hb


def run(D, idx, acc, hr=None):
    """The float tail of the final pass of dispatch idx, from the head values
    acc (540, 960, 4, 8) and HistoryReprojected hr (H, W, 3), by default the
    dumped one. Returns History (H, W, 3 float32, before its fp16 store),
    Recurrent (H, W, 4 uint8) and the history weight alpha."""
    cb = D.raw(idx, "va_*root2").view(f32)[:28].reshape(7, 4)
    cbu = cb.view(np.uint32)
    RW, RH = int(cbu[4, 3]), int(cbu[5, 0])
    a = np.zeros((OH, OW, 8), f32)
    for s in range(4):
        a[s // 2::2, s % 2::2] = acc[:, :, s].astype(f32)
    sig = lambda v: f32(1) / (np.exp2(v * -K) + f32(1))

    # Recurrent: 4 sigmoids, fp16, stored as RGBA8 unorm.
    rec = np.round(sig(a[..., 4:8]).astype(f16).astype(f32) * 255).astype(np.uint8)

    # Kernel shape and history weight.
    ep, em = np.exp2(a[..., 0] * K), np.exp2(a[..., 0] * -K)
    sx = f32(2) / (np.exp2(a[..., 1] * -K) + f32(1)); sy = f32(2) / (np.exp2(a[..., 2] * -K) + f32(1))
    sx2, sy2 = sx * sx, sy * sy
    corr = (((ep - em) / (em + ep)) * f32(2)) * sx * sy
    alpha = sig(a[..., 3])

    py, px = np.mgrid[0:OH, 0:OW].astype(f32)
    qx = (cb[1, 2] + f32(-0.5)) + cb[1, 0] * (px + f32(0.5))
    qy = (cb[1, 3] + f32(-0.5)) + cb[1, 1] * (py + f32(0.5))
    rx, ry = np.round(qx).astype(np.int64), np.round(qy).astype(np.int64)
    color = r11g11b10(D.raw(idx, "HDR11Color").view(np.uint32).reshape(OH, OW))
    k = D.raw(idx, "FSR4UPSCALER_AutoExposure").view(f32)[0] / cb[5, 1]
    enc = lambda c: np.maximum(np.log2(c * (k * f32(150)) + f32(1)) * f32(0.08137547969818115), f32(0))
    num = np.zeros((OH, OW, 3), f32); den = np.zeros((OH, OW), f32)
    for ox, oy in [(0, -1), (-1, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]:
        dx = ((rx + ox).astype(f32) - qx) * cb[0, 2]
        dy = ((ry + oy).astype(f32) - qy) * cb[0, 3]
        w = np.exp2((((dy * corr) + dx * sx2) * dx + (dy * dy) * sy2) * f32(-3.2654933929443359))
        c = color[np.clip(ry + oy, 0, RH - 1), np.clip(rx + ox, 0, RW - 1)]
        num = num + enc(c) * w[..., None]; den = den + w
    up = num / den[..., None]
    if hr is None:
        hr = D.raw(idx, "FSR4UPSCALER_HistoryReprojected").view(f16).reshape(OH, OW, 4)[..., :3]
    hr = hr.astype(f16).astype(f32)
    hist = hr * alpha[..., None] + (f32(1) - alpha)[..., None] * up
    return hist, rec, alpha


def history4(hist):
    """History as the texture stores it: RGBA fp16, alpha = red."""
    h = hist.astype(f16)
    return np.concatenate([h, h[..., :1]], -1)


if __name__ == "__main__":
    D = Dump(sys.argv[1]); idx = int(sys.argv[2]) if len(sys.argv) > 2 else 8727
    acc = head(D.weights(), tensor(D.scratch(idx), 0, 540, 960)[1:541, 1:961])
    hist, rec, alpha = run(D, idx, acc)
    got = D.raw(idx, "FSR4UPSCALER_Recurrent").reshape(OH, OW, 4).astype(np.int64)
    d = np.abs(rec.astype(np.int64) - got)
    print("Recurrent: exact %.5f, max diff %d" % ((d == 0).mean(), d.max()))
    gh = D.raw(idx, "FSR4UPSCALER_History").view(f16).reshape(OH, OW, 4)[..., :3].astype(f32)
    d = np.abs(hist.astype(f16).astype(f32) - gh)
    print("History: exact %.5f, max diff %.5f, mean %.2e" % ((d == 0).mean(), d.max(), d.mean()))
    if not glob.glob("%s/%04d_*/FSR4UPSCALER_DebugInformation*" % (D.d, idx)): sys.exit()
    gd = D.raw(idx, "FSR4UPSCALER_DebugInformation").view(np.uint16).reshape(OH, OW).astype(np.int64)
    d = np.abs(np.round((f32(1) - alpha) * 65535).astype(np.int64) - gd)
    print("DebugInformation (1 - alpha): exact %.5f, max diff %d" % ((d == 0).mean(), d.max()))
    gr = D.raw(idx, "FSR4UPSCALER_RcasIntermediary").view(f16).reshape(OH, OW, 4)[..., :3].astype(f32)
    d = np.abs(np.clip(hist, 0, 64000).astype(f16).astype(f32) - gr)
    print("RcasIntermediary: exact %.5f, max diff %.5f" % ((d == 0).mean(), d.max()))
