# Helpers to rebuild FSR 4 INT8 passes in NumPy and compare them with a
# frame dumped by the vkd3d fsrdump hook.
import glob, os, re
import numpy as np

GLSL = os.environ.get("FSR4_GLSL", "/tmp/claude-1000/fsr4/glsl")


class Dump:
    def __init__(self, d):
        self.d = d

    def raw(self, idx, name):
        f = glob.glob("%s/%04d_*/%s.*.mip0.bin" % (self.d, idx, name))
        if not f:
            f = glob.glob("%s/%04d_*/%s*.mip0.bin" % (self.d, idx, name))
        return np.fromfile(f[0], dtype=np.uint8)

    def scratch(self, idx):
        return self.raw(idx, "FSR4UPSCALER_ScratchBuffer").view(np.int8)

    def weights(self):
        """The InitializerBuffer of whichever dispatch has it."""
        f = sorted(glob.glob("%s/*/FSR4UPSCALER_InitializerBuffer*.mip0.bin" % self.d))
        return np.fromfile(f[0], dtype=np.uint8)


def tensor(buf, off, h, w, c=16, row=None):
    """Padded NHWC int8 tensor at byte offset off: (h+2, w+2, c)."""
    row = row or (w + 2) * c
    return buf[off:off + (h + 2) * row].reshape(h + 2, row)[:, :(w + 2) * c].reshape(h + 2, w + 2, c)


def seg(W, off, n, dt):
    return W[off:off + n * np.dtype(dt).itemsize].view(dt)


def a128(x):
    return (x + 127) // 128 * 128


def rq(acc, shift, relu):
    """Optional ReLU, then round-half-even(acc / 2^shift), clamp to int8."""
    r = np.maximum(acc, 0) if relu else acc
    return np.clip((r + ((1 << (shift - 1)) - 1) + ((r >> shift) & 1)) >> shift, -128, 127)


def conv(x, w, b):
    """x: (H+kh-1, W+kw-1, Cin) int32, w: (kh, kw, Cout, Cin), b: (Cout,)."""
    kh, kw = w.shape[:2]
    H, Wd = x.shape[0] - kh + 1, x.shape[1] - kw + 1
    acc = np.broadcast_to(b.astype(np.int64), (H, Wd, w.shape[2])).copy()
    for ky in range(kh):
        for kx in range(kw):
            acc += np.einsum("hwi,oi->hwo", x[ky:ky + H, kx:kx + Wd].astype(np.int64), w[ky, kx].astype(np.int64))
    return acc


def f32round(v):
    return np.round(v.astype(np.float32)).astype(np.int64)  # numpy rounds half to even


class Shader:
    def __init__(self, num):
        self.num = num
        self.s = open(os.path.join(GLSL, num + ".glsl")).read()

    def bias_offsets(self):
        v = [int(x) for x in re.findall(r"\(_\d+ \+ (\d+)u\) >> 2u", self.s)]
        return sorted(set(x for x in v if x < (1 << 17)))

    def requants(self):
        pat = re.compile(r"int\(\((_\d+(?:\[\d+u\])?) \+ (\d+)u\) \+ \(\(\1 >> (\d+)u\) & 1u\)\) >> int\((\d+)u\)")
        out = []
        for m in pat.finditer(self.s):
            src = m.group(1)
            relu = bool(re.search(r"uint %s = uint\(max\(int\(" % re.escape(src), self.s)) or \
                bool(re.search(r"%s = uint\(max\(int\(" % re.escape(src.split("[")[0]), self.s))
            out.append((src.split("[")[0], int(m.group(3)), relu))
        return out

    def store_scales(self):
        m = re.search(r"roundEven\(\(\(float\(int\(_\d+(?:\.\w)?\)\) \* ([0-9.e-]+)\) \+ \(float\(int\(_\d+\[\d+u\]\)\) \* ([0-9.e-]+)\)\) \* ([0-9.]+)\)", self.s)
        return tuple(float(x) for x in m.groups()) if m else None

    def addr_consts(self):
        return sorted(set(int(x) for x in re.findall(r"\+ (\d{6,})u", self.s)))


def ptensor(buf, off, h, w, c, plane):
    """C channels stored as c/16 padded planes of 16: returns (h+2, w+2, c)."""
    return np.concatenate([tensor(buf, off + p * plane, h, w, 16) for p in range(c // 16)], axis=2)


def _num(sh, tok):
    """A float literal, or a variable set by a (z << k) < N ternary: z is 0."""
    try:
        return float(tok)
    except ValueError:
        m = re.search(r"float %s = \(\(gl_GlobalInvocationID\.z << \d+u\) < \d+u\) \? ([0-9.]+) : ([0-9.]+);" % tok, sh)
        return float(m.group(1))


def channel_scales(sh):
    """Per stored channel (sx, sa, so), in store order. Any factor may be a
    z-ternary variable."""
    out = []
    num = r"(_\d+|[0-9.e-]+)"
    pat = r"roundEven\(\(\(float\(int\(([^)]*)\)\) \* %s\) \+ \(float\(int\(([^)]*)\)\) \* %s\)\) \* %s\)" % (num, num, num)
    for m in re.finditer(pat, sh):
        a, fa, b, fb, fo = m.groups()
        if "[" in a:
            a, fa, b, fb = b, fb, a, fa
        out.append((_num(sh, fa), _num(sh, fb), _num(sh, fo)))
    return out


def gconv3(x, w, b, g=16):
    """Grouped 3x3 conv, groups of g channels: w (3, 3, P, g)."""
    P = w.shape[2]
    return np.concatenate([conv(x[:, :, k:k + g], w[:, :, k:k + g], b[k:k + g]) for k in range(0, P, g)], axis=2)


def block(x, Wt, w1o, P, C, s1, s2, sx, sa, so, g=16):
    """FSR 4 residual block on a padded (H+2, W+2, C) int tensor.
    Grouped 3x3 on the first P channels (no ReLU), concat the rest, 1x1 C->2C
    ReLU, 1x1 2C->C, out = roundEven((x*sx + acc*sa)*so) per channel. Weights
    are [tap][out][in] then int32 bias, each 128-byte aligned."""
    w1 = seg(Wt, w1o, 9 * P * g, np.int8).reshape(3, 3, P, g)
    b1o = w1o + 9 * P * g
    b1 = seg(Wt, b1o, P, np.int32)
    w2o = a128(b1o + 4 * P)
    w2 = seg(Wt, w2o, 2 * C * C, np.int8).reshape(1, 1, 2 * C, C)
    b2o = w2o + 2 * C * C
    b2 = seg(Wt, b2o, 2 * C, np.int32)
    w3o = a128(b2o + 8 * C)
    w3 = seg(Wt, w3o, 2 * C * C, np.int8).reshape(1, 1, C, 2 * C)
    b3o = w3o + 2 * C * C
    b3 = seg(Wt, b3o, C, np.int32)
    H, Wd = x.shape[0] - 2, x.shape[1] - 2
    h1 = rq(gconv3(x[:, :, :P], w1, b1, g), s1, False)
    mid = np.concatenate([h1, x[1:H + 1, 1:Wd + 1, P:]], axis=2)
    acc = conv(rq(conv(mid, w2, b2), s2, True), w3, b3)
    skip = x[1:H + 1, 1:Wd + 1].astype(np.float32)
    out = np.clip(f32round((skip * sx + acc.astype(np.float32) * sa) * so), -128, 127)
    return out, (b1o, b2o, b3o)


def down(x, Wt, wo, Cin, Cout, scale):
    """2x2 stride-2 conv on a padded (2H+2, 2W+2, Cin) tensor, then
    roundEven(acc * scale), no ReLU. Weights [tap][out][in], int32 bias."""
    w = seg(Wt, wo, 4 * Cout * Cin, np.int8).reshape(2, 2, Cout, Cin)
    b = seg(Wt, wo + 4 * Cout * Cin, Cout, np.int32)
    H, Wd = (x.shape[0] - 2) // 2, (x.shape[1] - 2) // 2
    acc = np.broadcast_to(b.astype(np.int64), (H, Wd, Cout)).copy()
    for ky in range(2):
        for kx in range(2):
            t = x[1 + ky:1 + ky + 2 * H:2, 1 + kx:1 + kx + 2 * Wd:2].astype(np.int64)
            acc += np.einsum("hwi,oi->hwo", t, w[ky, kx].astype(np.int64))
    return np.clip(f32round(acc.astype(np.float32) * np.float32(scale)), -128, 127)


def up(y, skip, Wt, wo, Cin, Cout, sx, sa, so):
    """2x2 stride-2 transposed conv of y (H, W, Cin) to (2H, 2W, Cout), plus
    bias, then roundEven((skip*sx + acc*sa)*so) with the encoder tensor skip
    (2H, 2W, Cout). Weights [dy][dx][out][in], int32 bias after."""
    w = seg(Wt, wo, 4 * Cout * Cin, np.int8).reshape(2, 2, Cout, Cin).astype(np.int64)
    b = seg(Wt, wo + 4 * Cout * Cin, Cout, np.int32).astype(np.int64)
    H, Wd = y.shape[:2]
    acc = np.empty((2 * H, 2 * Wd, Cout), np.int64)
    for dy in range(2):
        for dx in range(2):
            acc[dy::2, dx::2] = np.einsum("hwi,oi->hwo", y.astype(np.int64), w[dy, dx]) + b
    v = skip.astype(np.float32) * np.float32(sx) + acc.astype(np.float32) * np.float32(sa)
    return np.clip(f32round(v * np.float32(so)), -128, 127)
