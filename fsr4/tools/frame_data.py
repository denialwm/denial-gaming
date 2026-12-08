# Writes one dumped frame's inputs and references for tests/npu/fsr4-frame.c.
#   frame_data.py DUMPDIR OUTDIR [PREPASS_IDX FINAL_IDX]
# Inputs (as the game and last frame leave them, before the prepass):
#   color.bin (B10G11R11 u32), depth.bin (f32), mv.bin (RGBA f16),
#   history.bin (RGBA f16), recurrent.bin (RGBA8), exposure.bin (2 f32),
#   cb_pre.bin, cb_fin.bin (28 f32 constants each), prepass_w.bin (the
#   prepass weights: 512 f16, 16 f32 bias)
# References:
#   ref_tensor.bin (int8 540x960x16) and ref_hr.bin (f32 x3): prepass.py
#   amd_tensor.bin, amd_hr.bin (f16 x4): what AMD's prepass wrote
#   head.bin (int16 540x960x32): the exact network on AMD's tensor
#   ref_history.bin (f32 x3), ref_recurrent.bin: final.py on head.bin and
#   AMD's HistoryReprojected
#   amd_history.bin (f16 x4), amd_recurrent.bin: what AMD's final pass wrote
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsr4lib import *
import chain, prepass, final

D = Dump(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
pre, fin = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (8701, 8727)
W = D.weights()
put = lambda name, a: np.ascontiguousarray(a).tofile(os.path.join(out, name))
put("color.bin", D.raw(pre, "HDR11Color"))
put("depth.bin", D.raw(pre, "DepthTarget"))
put("mv.bin", D.raw(pre, "MotionVectorTarget"))
put("history.bin", D.raw(pre, "FSR4UPSCALER_History"))
put("recurrent.bin", D.raw(pre, "FSR4UPSCALER_Recurrent"))
put("exposure.bin", D.raw(pre, "FSR4UPSCALER_AutoExposure").view(np.float32)[:2])
put("cb_pre.bin", D.raw(pre, "va_").view(np.float32)[:28])
put("cb_fin.bin", D.raw(fin, "va_*root2").view(np.float32)[:28])
put("prepass_w.bin", W[:1088])

x, hp = prepass.run(D, pre, W=W)
put("ref_tensor.bin", x.astype(np.int8)); put("ref_hr.bin", hp.astype(np.float32))
amd = tensor(D.scratch(pre), 0, 540, 960)[1:541, 1:961]
put("amd_tensor.bin", amd.astype(np.int8)); put("amd_hr.bin", D.raw(pre, "FSR4UPSCALER_HistoryReprojected"))
_, acc = chain.run(amd, W)
put("head.bin", np.clip(acc.reshape(540, 960, 32), -32768, 32767).astype("<i2"))
hist, rec, _ = final.run(D, fin, acc)
put("ref_history.bin", hist.astype(np.float32)); put("ref_recurrent.bin", rec)
put("amd_history.bin", D.raw(fin, "FSR4UPSCALER_History"))
put("amd_recurrent.bin", D.raw(fin, "FSR4UPSCALER_Recurrent"))
print("prepass tensor vs AMD: %.4f exact" % (x == amd).mean())
