# Runs FSR 4 over consecutive dumped frames in a closed loop: our History
# and Recurrent feed our next frame, as they would in a game, and every
# frame is compared with AMD's. Shows whether small differences (the NPU's
# rounding) build up through the recurrent state or fade.
#   loop.py DUMPDIR exact            network in NumPy, bit-exact
#   loop.py DUMPDIR npu HOST DIR     network on the NPU through
#                                    fsr4-npu DIR stream on HOST (DIR holds
#                                    graph.bin); also runs every frame open
#                                    loop, from AMD's state, for comparison
# FSR4_LOOP_SAVE=FILE.npy keeps the last frame's closed-loop History.
# FSR4_LOOP_CLOSED_ONLY=1 skips the open loop.
# DUMPDIR: fsrdump of consecutive frames, prepass at even indices from 600,
# final pass right after it.
import sys, os, subprocess; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsr4lib import *
import chain, prepass, final

f16, f32 = np.float16, np.float32
OH, OW = 1080, 1920
NOUT = 540 * 960 * 32 * 2


def network(x, W, npu):
    if npu is None:
        return chain.run(x, W)[1]
    npu.stdin.write(x.astype(np.int8).tobytes()); npu.stdin.flush()
    b = npu.stdout.read(NOUT)
    assert len(b) == NOUT, "fsr4-npu stopped"
    return np.frombuffer(b, "<i2").astype(np.int64).reshape(540, 960, 4, 8)


def frame(D, k, W, hist, rec, npu):
    pre, fin = 600 + 2 * k, 601 + 2 * k
    x, hp = prepass.run(D, pre, hist, rec, W)
    h, r, _ = final.run(D, fin, network(x, W, npu), hp)
    return final.history4(h), r


def compare(D, k, hist, rec):
    fin = 601 + 2 * k
    gh = D.raw(fin, "FSR4UPSCALER_History").view(f16).reshape(OH, OW, 4)[..., :3].astype(np.float64)
    gr = D.raw(fin, "FSR4UPSCALER_Recurrent").reshape(OH, OW, 4).astype(np.int64)
    mse = ((hist[..., :3].astype(np.float64) - gh) ** 2).mean()
    return 10 * np.log10(1 / mse) if mse else float("inf"), np.abs(rec.astype(np.int64) - gr).mean() / 255


if __name__ == "__main__":
    D = Dump(sys.argv[1]); mode = sys.argv[2]; W = D.weights()
    n = len([d for d in os.listdir(D.d) if d[:4].isdigit() and int(d[:4]) % 2 == 1])
    npu = None
    if mode == "npu":
        host, ndir = sys.argv[3], sys.argv[4]
        npu = subprocess.Popen(["ssh", host, "cd /home/logix/qnn-test && sudo -n env LD_LIBRARY_PATH=$PWD "
                                "ADSP_LIBRARY_PATH=\"$PWD/dsp;/usr/lib/rfsa/adsp\" ./fsr4-npu %s stream dmabuf burst "
                                "2>/dev/null" % ndir], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    hist = D.raw(600, "FSR4UPSCALER_History").view(f16).reshape(OH, OW, 4)
    rec = D.raw(600, "FSR4UPSCALER_Recurrent").reshape(OH, OW, 4)
    print("frame  closed: History dB  Recurrent" + ("   open: History dB  Recurrent" if npu and not os.environ.get("FSR4_LOOP_CLOSED_ONLY") else ""), flush=True)
    for k in range(n):
        hist, rec = frame(D, k, W, hist, rec, npu)
        line = "%5d  %18.2f  %9.5f" % ((k,) + compare(D, k, hist, rec))
        if npu and not os.environ.get("FSR4_LOOP_CLOSED_ONLY"):
            # Open loop: this frame alone, from AMD's state.
            pre = 600 + 2 * k
            oh, orc = frame(D, k, W, D.raw(pre, "FSR4UPSCALER_History").view(f16).reshape(OH, OW, 4),
                            D.raw(pre, "FSR4UPSCALER_Recurrent").reshape(OH, OW, 4), npu)
            line += "  %16.2f  %9.5f" % compare(D, k, oh, orc)
        print(line, flush=True)
    if os.environ.get("FSR4_LOOP_SAVE"):
        np.save(os.environ["FSR4_LOOP_SAVE"], hist)
    if npu:
        npu.stdin.close(); npu.wait()
