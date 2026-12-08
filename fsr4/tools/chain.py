# The whole FSR 4 INT8 network in NumPy: prepass tensor (960x540x16) to the
# head accumulators, every pass from fsr4lib, compared with a dump.
# Usage: chain.py DUMPDIR
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsr4lib import *

f32 = np.float32
def per(C, split, lo, hi):
    return np.where(np.arange(C) < split, lo, hi).astype(f32)

# (kind, w1_offset, P, C, s1, s2, sx, sa, so): a residual block, see fsr4lib.block.
NET = [
    ("block", 1152, 16, 16, 7, 8, 1 / 64, 1 / 4096, 64),                   # 0, 540
    ("block", 4864, 16, 16, 8, 7, 1 / 64, 1 / 4096, 32),                   # 1
    ("down", 8576, 16, 32, 1 / 128),                                       # 2, to 270
    ("block", 10752, 16, 32, 7, 8, 1 / 64, 1 / 16384, per(32, 16, 64, 32)),  # 3
    ("block", 17664, 16, 32, 8, 8, per(32, 16, 1 / 64, 1 / 32), 1 / 8192, 32),  # 4
    ("down", 24576, 32, 64, 1 / 256),                                      # 5, to 135
    ("block", 33024, 32, 64, 7, 7, 1 / 32, 1 / 4096, per(64, 32, 32, 16)),  # 6
    ("block", 54912, 32, 64, 9, 6, per(64, 32, 1 / 32, 1 / 16), 1 / 4096, 16),  # 7
    ("block", 76800, 32, 64, 8, 7, 1 / 16, 1 / 2048, 16),                  # 8, then up
    ("up", 98688, 64, 32, 4, 1 / 32, 1 / 8192, 16),                        #   + skip of pass 4
    ("block", 107008, 16, 32, 8, 7, 1 / 16, 1 / 2048, 16),                 # 9
    ("block", 113920, 16, 32, 8, 8, 1 / 16, 1 / 4096, 8),                  # 10, then up
    ("up", 120832, 32, 16, 1, 1 / 32, 1 / 4096, 32),                       #   + skip of pass 1
    ("block", 123008, 16, 16, 7, 8, 1 / 32, 1 / 2048, 16),                 # 11
    ("block", 126720, 16, 16, 8, 7, 1 / 16, 1 / 1024, 16),                 # 12 (in the final pass)
]


def pad(t):
    return np.pad(t, ((1, 1), (1, 1), (0, 0)))


def run(x, W, trace=None):
    """x: (540, 960, 16) int8 prepass tensor. Returns the block 12 output and
    the head accumulators (540, 960, 4 sub-pixels, 8)."""
    outs = []; t = x.astype(np.int64)
    for i, (kind, *p) in enumerate(NET):
        if kind == "block":
            w1o, P, C, s1, s2, sx, sa, so = p
            t, _ = block(pad(t), W, w1o, P, C, s1, s2, f32(sx), f32(sa), np.asarray(so, f32))
        elif kind == "down":
            wo, ci, co, sc = p
            t = down(pad(t), W, wo, ci, co, sc)
        else:
            wo, ci, co, skip, sx, sa, so = p
            t = up(t, outs[skip], W, wo, ci, co, sx, sa, so)
        outs.append(t)
        if trace: trace(i, kind, t)
    hw = W[130432:130944].view(np.int8).reshape(4, 8, 16).astype(np.int64)
    hb = W[130944:130976].view(np.int32).astype(np.int64)
    return t, np.einsum("hwi,soi->hwso", t, hw) + hb


if __name__ == "__main__":
    D = Dump(sys.argv[1]); W = D.weights()
    # Golden tensors after each dumped pass, keyed by NET index.
    gold = {0: (8703, 8342464, 540, 960, 16, 0), 1: (8705, 0, 540, 960, 16, 0),
            2: (8707, 8342464, 270, 480, 32, 2097664), 3: (8709, 12537792, 270, 480, 32, 2097664),
            4: (8711, 8342464, 270, 480, 32, 2097664), 5: (8713, 12537792, 135, 240, 64, 530464),
            6: (8715, 14659648, 135, 240, 64, 530464), 7: (8717, 12537792, 135, 240, 64, 530464),
            9: (8719, 14659648, 270, 480, 32, 2097664), 10: (8721, 8342464, 270, 480, 32, 2097664),
            12: (8723, 12537792, 540, 960, 16, 0), 13: (8725, 0, 540, 960, 16, 0)}
    def trace(i, kind, t):
        if i in gold:
            idx, off, h, w, c, pl = gold[i]
            g = ptensor(D.scratch(idx), off, h, w, c, pl)[1:h + 1, 1:w + 1]
            print("NET %2d %-5s vs dispatch %d: %d of %d differ" % (i, kind, idx, (g != t).sum(), g.size))
    x = tensor(D.scratch(8701), 0, 540, 960)[1:541, 1:961]
    y, acc = run(x, W, trace)
    # Recurrent from the head, against the final pass output.
    K = f32(0.0007044409285299479961395263671875)
    a = np.zeros((1080, 1920, 4), f32)
    for s in range(4):
        a[s // 2::2, s % 2::2] = acc[:, :, s, 4:8].astype(f32)
    rec = np.round((f32(1) / (np.exp2(a * -K) + f32(1))).astype(np.float16).astype(f32) * 255)
    got = D.raw(8727, "FSR4UPSCALER_Recurrent").reshape(1080, 1920, 4)
    d = np.abs(rec.astype(np.int64) - got)
    print("Recurrent after the full chain: exact %.5f, max diff %d" % ((d == 0).mean(), d.max()))
