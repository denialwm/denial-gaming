# Exports the FSR 4 INT8 network (chain.NET) as a list of plain QNN ops for
# tests/npu/fsr4-npu.c, checks the export in NumPy against chain.run, and
# writes a test input and the expected head output.
#   qnn_graph.py DUMPDIR OUTDIR [NOPS]
# NOPS cuts the graph after that many ops (to find which op the NPU gets
# wrong); expected.bin is then that op's output from the NumPy emulation.
# OUTDIR gets graph.bin, input.bin (540x960x16 int8, the dumped prepass
# tensor) and expected.bin (540x960x32 int16, head accumulators, channel
# sub_pixel * 8 + value).
#
# Every activation is int8 at scale 1, so a tensor holds the very integers
# the shaders compute. A conv's weight scale carries the requantization:
# output = round(acc * scale). The blocks' 3x3 runs over all C channels with
# zero weights outside its groups, the 1x1s take concat(h1, x) with zero
# weights for the channels the 3x3 replaced, and the skip goes into the last
# 1x1 as extra input channels: out = so * sa * (acc + x * sx / sa), where
# sx / sa (64, 128 or 256) is split into int8 parts over copies of x. The up
# passes do the same at low resolution: SpaceToDepth of the skip, 1x1 to 4
# sub-pixels, DepthToSpace.
#
# graph.bin, little-endian: "FSR4QNN1", u32 op count, then per op u32 kind:
#   1 conv: u32 out, in, kh, kw, cin, cout, stride, pad, relu, out_bits,
#      nscales; f32 scales[nscales]; i8 w[kh][kw][cin][cout]; i32 bias[cout]
#   2 concat: u32 out, n, in[n]   (channel axis)
#   3 space_to_depth, 4 depth_to_space: u32 out, in   (block 2, DCR)
# Tensor 0 is the input; the last op's output is the graph output.
import sys, os, struct; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsr4lib import *
import chain

f32 = np.float32


class Graph:
    def __init__(self):
        self.ops = []; self.n = 1

    def new(self):
        self.n += 1
        return self.n - 1

    def conv(self, x, w, b, scales, stride=1, pad=0, relu=False, bits=8):
        o = self.new()
        self.ops.append(("conv", o, x, np.ascontiguousarray(w, np.int8), np.asarray(b, np.int32),
                         np.atleast_1d(np.asarray(scales, f32)), stride, pad, relu, bits))
        return o

    def concat(self, xs):
        o = self.new(); self.ops.append(("concat", o, list(xs))); return o

    def s2d(self, x):
        o = self.new(); self.ops.append(("s2d", o, x)); return o

    def d2s(self, x):
        o = self.new(); self.ops.append(("d2s", o, x)); return o

    def write(self, path):
        with open(path, "wb") as f:
            f.write(b"FSR4QNN1" + struct.pack("<I", len(self.ops)))
            for op in self.ops:
                if op[0] == "conv":
                    _, o, x, w, b, sc, st, pd, relu, bits = op
                    kh, kw, ci, co = w.shape
                    f.write(struct.pack("<12I", 1, o, x, kh, kw, ci, co, st, pd, relu, bits, len(sc)))
                    f.write(sc.astype("<f4").tobytes() + w.tobytes() + b.astype("<i4").tobytes())
                elif op[0] == "concat":
                    f.write(struct.pack("<3I", 2, op[1], len(op[2])) + struct.pack("<%dI" % len(op[2]), *op[2]))
                else:
                    f.write(struct.pack("<3I", 3 if op[0] == "s2d" else 4, op[1], op[2]))


def parts(r):
    """Splits an integer ratio into int8 weights that sum to it."""
    assert r == int(r) and r > 0, r
    r = int(r); p = []
    while r:
        p.append(min(r, 127)); r -= p[-1]
    return p


def skip_weights(ratios, C):
    """Weights (m * C, C) applying x * ratio_c through m copies of x."""
    ps = [parts(r) for r in ratios]; m = max(map(len, ps))
    w = np.zeros((m * C, C), np.int64)
    for c, p in enumerate(ps):
        for k, v in enumerate(p):
            w[k * C + c, c] = v
    return w, m


def block(g, W, x, w1o, P, C, s1, s2, sx, sa, so, grp=16):
    sx = np.broadcast_to(np.asarray(sx, f32), (C,)); so = np.broadcast_to(np.asarray(so, f32), (C,))
    w1 = seg(W, w1o, 9 * P * grp, np.int8).reshape(3, 3, P, grp)
    b1o = w1o + 9 * P * grp; b1 = seg(W, b1o, P, np.int32)
    w2o = a128(b1o + 4 * P); w2 = seg(W, w2o, 2 * C * C, np.int8).reshape(2 * C, C)
    b2o = w2o + 2 * C * C; b2 = seg(W, b2o, 2 * C, np.int32)
    w3o = a128(b2o + 8 * C); w3 = seg(W, w3o, 2 * C * C, np.int8).reshape(C, 2 * C)
    b3 = seg(W, w3o + 2 * C * C, C, np.int32)
    k1 = np.zeros((3, 3, C, P), np.int8)
    for o in range(P):
        g0 = o // grp * grp
        k1[:, :, g0:g0 + grp, o] = w1[:, :, o, :]
    h1 = g.conv(x, k1, b1, 2.0 ** -s1, pad=1)
    k2 = np.zeros((1, 1, P + C, 2 * C), np.int8)
    k2[0, 0, :P] = w2[:, :P].T
    k2[0, 0, P + P:] = w2[:, P:].T
    h2 = g.conv(g.concat([h1, x]), k2, b2, 2.0 ** -s2, relu=True)
    sw, m = skip_weights(sx / f32(sa), C)
    k3 = np.concatenate([w3.T, sw], 0)[None, None].astype(np.int8)
    return g.conv(g.concat([h2] + [x] * m), k3, b3, f32(sa) * so)


def down(g, W, x, wo, ci, co, sc):
    w = seg(W, wo, 4 * co * ci, np.int8).reshape(2, 2, co, ci)
    return g.conv(x, w.transpose(0, 1, 3, 2), seg(W, wo + 4 * co * ci, co, np.int32), sc, stride=2)


def up(g, W, y, skip, wo, ci, co, sx, sa, so):
    w = seg(W, wo, 4 * co * ci, np.int8).reshape(2, 2, co, ci)
    b = seg(W, wo + 4 * co * ci, co, np.int32)
    sw, m = skip_weights([sx / sa] * (4 * co), 4 * co)
    k = np.zeros((ci + m * 4 * co, 4 * co), np.int64)
    for dy in range(2):
        for dx in range(2):
            s = (dy * 2 + dx) * co
            k[:ci, s:s + co] = w[dy, dx].T
    k[ci:] = sw
    s2d = g.s2d(skip)
    t = g.conv(g.concat([y] + [s2d] * m), k[None, None].astype(np.int8), np.tile(b, 4), f32(sa) * f32(so))
    return g.d2s(t)


def build(W):
    g = Graph(); t = 0; outs = []
    for kind, *p in chain.NET:
        if kind == "block":
            t = block(g, W, t, *p)
        elif kind == "down":
            t = down(g, W, t, *p)
        else:
            wo, ci, co, si, sx, sa, so = p
            t = up(g, W, t, outs[si], wo, ci, co, sx, sa, so)
        outs.append(t)
    hw = W[130432:130944].view(np.int8).reshape(4, 8, 16)            # [sub][out][in]
    k = hw.reshape(32, 16).T[None, None]                              # out = sub * 8 + value
    hb = np.tile(W[130944:130976].view(np.int32), 4)
    g.conv(t, k, hb, 1.0, bits=16)
    return g


def rnd(v, mode):
    if mode == "even":
        return np.round(v).astype(np.int64)
    if mode == "up":
        return np.floor(v + 0.5).astype(np.int64)
    return (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int64)  # away from zero


def emulate(g, x, mode="even"):
    """Runs the exported ops in NumPy, rounding ties as mode says: even (the
    shaders), up or away."""
    T = {0: x.astype(np.int64)}
    for op in g.ops:
        if op[0] == "conv":
            _, o, i, w, b, sc, st, pd, relu, bits = op
            a = np.pad(T[i], ((pd, pd), (pd, pd), (0, 0))) if pd else T[i]
            kh, kw, ci, co = w.shape
            H, Wd = (a.shape[0] - kh) // st + 1, (a.shape[1] - kw) // st + 1
            acc = np.broadcast_to(b.astype(np.int64), (H, Wd, co)).copy()
            for ky in range(kh):
                for kx in range(kw):
                    acc += np.einsum("hwi,io->hwo", a[ky:ky + st * H:st, kx:kx + st * Wd:st], w[ky, kx].astype(np.int64))
            lim = (1 << (bits - 1))
            v = np.clip(rnd(acc.astype(np.float64) * sc.astype(np.float64), mode), -lim, lim - 1)
            T[o] = np.maximum(v, 0) if relu else v
        elif op[0] == "concat":
            T[op[1]] = np.concatenate([T[i] for i in op[2]], axis=2)
        elif op[0] == "s2d":
            a = T[op[2]]; H, Wd, C = a.shape
            T[op[1]] = a.reshape(H // 2, 2, Wd // 2, 2, C).transpose(0, 2, 1, 3, 4).reshape(H // 2, Wd // 2, 4 * C)
        else:
            a = T[op[2]]; H, Wd, C4 = a.shape; C = C4 // 4
            T[op[1]] = a.reshape(H, Wd, 2, 2, C).transpose(0, 2, 1, 3, 4).reshape(2 * H, 2 * Wd, C)
    return T[g.ops[-1][1]]


if __name__ == "__main__":
    D = Dump(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    W = D.weights()
    x = tensor(D.scratch(8701), 0, 540, 960)[1:541, 1:961].astype(np.int8)
    g = build(W)
    _, acc = chain.run(x, W)
    ref = acc.reshape(540, 960, 32)
    print("head accumulators: min %d, max %d" % (ref.min(), ref.max()))
    ref16 = np.clip(ref, -32768, 32767).astype("<i2")
    got = emulate(g, x)
    print("export vs chain: %d of %d differ" % ((got != ref16).sum(), ref16.size))
    convs = sum(op[0] == "conv" for op in g.ops)
    print("ops %d (%d convs)" % (len(g.ops), convs))
    if len(sys.argv) > 3:
        g.ops = g.ops[:int(sys.argv[3])]
        ref16 = emulate(g, x, os.environ.get("FSR4_ROUND", "even")).astype("<i2" if g.ops[-1][0] == "conv" and g.ops[-1][9] == 16 else "i1")
        print("cut after op %d (%s), output %s" % (len(g.ops), g.ops[-1][0], ref16.shape))
    g.write(os.path.join(out, "graph.bin"))
    x.tofile(os.path.join(out, "input.bin")); ref16.tofile(os.path.join(out, "expected.bin"))
