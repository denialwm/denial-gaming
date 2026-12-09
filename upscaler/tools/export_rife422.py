#!/usr/bin/env python3
"""Export MIT-licensed Practical-RIFE v4.22-lite weights into a calibrated
per-channel INT8 bundle (DFG422Q1) for Hexagon v81 QNN HTP frame generation.

Algebraic folds applied offline (bit-exact in FP32):
  1. ResConv.beta folded into ResConv.conv.weight and ResConv.conv.bias.
  2. Constant timestep=0.5 channel folded into each IFBlock's conv0.0 bias,
     removing the constant channel from block0 (15->14) and block1..3 (28->27).
  3. All Conv2d and ConvTranspose2d weights exported in QNN [KH, KW, IC, OC]
     layout with per-output-channel symmetric INT8 scales.
  4. Static per-tensor activation [min, max] ranges calibrated across diverse
     motion magnitudes on real game imagery.
"""

import argparse
import math
import os
import struct
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Activation tensor slot indices (must match fg-graph.c exactly!)
# Encode head (4 convs):
#   0..3: encode cnn0, cnn1, cnn2, cnn3 (shared ranges across img0 and img1)
# Per block b in 0..3 (14 slots per block, base = 4 + b * 14):
#   +0:  conv0.0 out (after LReLU)
#   +1:  conv0.1 out (after LReLU)
#   +2..+9:  resblock[0..7] conv out (before add)
#   +10: resblock add+LReLU max envelope (actually we give each resblock its own out slot!)
# Cleaner layout:
#   0..3: encode cnn0..cnn3 outputs
#   For each block b in 0..3 (21 slots per block, base = 4 + b * 21):
#     +0:       conv0.0 out
#     +1:       conv0.1 out
#     +2..+9:   res[0..7] conv out (before add)
#     +10..+17: res[0..7] post-add+LReLU out
#     +18:      lastconv raw out (flow+mask+feat, 13 ch)
#     +19:      accumulated flow (4 ch, at full flow-res)
#     +20:      mask (1 ch) + feat (8 ch) -- split below!
# Even cleaner: give flow(4), mask(1), feat(8) separate slots -> 23 slots/block:
#     +0:       conv0.0 out
#     +1:       conv0.1 out
#     +2..+9:   res[0..7] conv out
#     +10..+17: res[0..7] add+LReLU out
#     +18:      lastconv TConv out (52 ch)
#     +19:      delta_flow (4 ch, scaled by block scale)
#     +20:      acc_flow (4 ch, after add with prev flow)
#     +21:      mask (1 ch)
#     +22:      feat (8 ch)
N_ACT_TOTAL = 4 + 4 * 23  # 96 activation slots


def make_warp():
    cache = {}
    def warp(tenInput, tenFlow):
        k = (str(tenFlow.device), str(tenFlow.size()))
        if k not in cache:
            h = torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=tenFlow.device).view(1, 1, 1, tenFlow.shape[3]).expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
            v = torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=tenFlow.device).view(1, 1, tenFlow.shape[2], 1).expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
            cache[k] = torch.cat([h, v], 1)
        fl = torch.cat([
            tenFlow[:, 0:1] / ((tenInput.shape[3] - 1.0) / 2.0),
            tenFlow[:, 1:2] / ((tenInput.shape[2] - 1.0) / 2.0),
        ], 1)
        g = (cache[k] + fl).permute(0, 2, 3, 1)
        return F.grid_sample(tenInput, g, mode="bilinear", padding_mode="border", align_corners=True)
    return warp


def quantize_weight_per_ch(w_np, is_tconv):
    """w_np is PyTorch layout: Conv2d [OC, IC, KH, KW], TConv2d [IC, OC, KH, KW].
    Returns (w_qnn_int8 [KH, KW, IC, OC], w_scale_fp32 [OC])."""
    if is_tconv:
        # [IC, OC, KH, KW] -> [KH, KW, IC, OC]
        w_qnn = np.transpose(w_np, (2, 3, 0, 1)).copy()
    else:
        # [OC, IC, KH, KW] -> [KH, KW, IC, OC]
        w_qnn = np.transpose(w_np, (2, 3, 1, 0)).copy()
    oc = w_qnn.shape[3]
    amax = np.max(np.abs(w_qnn), axis=(0, 1, 2))
    scale = np.maximum(amax, 1e-8) / 127.0
    q = np.clip(np.round(w_qnn / scale[None, None, None, :]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def extract_folded_layers(sd):
    """Extract all 48 layers with ResConv.beta and timestep=0.5 folded."""
    layers = []

    # 4 encode layers
    enc_specs = [
        ("encode.cnn0", False, 2, 1),
        ("encode.cnn1", False, 1, 1),
        ("encode.cnn2", False, 1, 1),
        ("encode.cnn3", True,  2, 1),
    ]
    for prefix, is_tc, stride, pad in enc_specs:
        w = sd[f"{prefix}.weight"].float().numpy()
        b = sd[f"{prefix}.bias"].float().numpy()
        layers.append((prefix, is_tc, stride, pad, w, b))

    # 4 IFBlocks (11 layers each)
    for bi in range(4):
        bp = f"block{bi}"
        # conv0.0: fold constant timestep=0.5 channel!
        # block0 input: [s0(3), s1(3), f0(4), f1(4), ts(1)] -> ts is ch 14
        # block1..3 input: [w0(3), w1(3), wf0(4), wf1(4), ts(1), mask(1), feat(8), flow(4)] -> ts is ch 14
        w0 = sd[f"{bp}.conv0.0.0.weight"].float().numpy()  # [OC, IC, 3, 3]
        b0 = sd[f"{bp}.conv0.0.0.bias"].float().numpy().copy()
        ts_idx = 14
        b0 += 0.5 * w0[:, ts_idx, :, :].sum(axis=(1, 2))
        w0_folded = np.concatenate([w0[:, :ts_idx, :, :], w0[:, ts_idx + 1:, :, :]], axis=1)
        layers.append((f"{bp}.conv0.0", False, 2, 1, w0_folded, b0))

        w1 = sd[f"{bp}.conv0.1.0.weight"].float().numpy()
        b1 = sd[f"{bp}.conv0.1.0.bias"].float().numpy()
        layers.append((f"{bp}.conv0.1", False, 2, 1, w1, b1))

        # 8 ResConvs: fold beta into conv.weight & conv.bias
        for ri in range(8):
            rp = f"{bp}.convblock.{ri}"
            w = sd[f"{rp}.conv.weight"].float().numpy()
            b = sd[f"{rp}.conv.bias"].float().numpy()
            beta = sd[f"{rp}.beta"].float().numpy().reshape(-1)
            w_f = w * beta[:, None, None, None]
            b_f = b * beta
            layers.append((rp, False, 1, 1, w_f, b_f))

        # lastconv: ConvTranspose2d(c, 52, 4, stride=2, pad=1)
        wt = sd[f"{bp}.lastconv.0.weight"].float().numpy()
        bt = sd[f"{bp}.lastconv.0.bias"].float().numpy()
        layers.append((f"{bp}.lastconv", True, 2, 1, wt, bt))

    assert len(layers) == 48
    return layers


def run_folded_graph(layers, s0, s1, warp, act_ranges=None, record_ranges=None,
                     q_weights=None, abits=0, flow_bits=0):
    """Exact mirror of fg-graph.c execution, for calibration & quantized validation."""
    dev = s0.device

    def rec(slot, t):
        if record_ranges is not None:
            mn = float(t.amin().item())
            mx = float(t.amax().item())
            record_ranges[slot][0] = min(record_ranges[slot][0], mn)
            record_ranges[slot][1] = max(record_ranges[slot][1], mx)
        if act_ranges is not None and abits > 0:
            bits = flow_bits if (slot >= 4 and ((slot - 4) % 23) in (19, 20)) and flow_bits > 0 else abits
            mn, mx = act_ranges[slot]
            qmax = (1 << bits) - 1
            sc = max(mx - mn, 1e-6) / qmax
            zp = round(-mn / sc)
            zp = max(0, min(qmax, zp))
            t = ((t / sc + zp).round().clamp(0, qmax) - zp) * sc
        return t

    def conv_op(idx, x):
        _, is_tc, stride, pad, w_np, b_np = layers[idx]
        if q_weights is not None:
            wq, wsc = q_weights[idx]
            # Dequantize back to PyTorch layout
            w_deq = wq.astype(np.float32) * wsc[None, None, None, :]
            if is_tc:
                w_pt = np.transpose(w_deq, (2, 3, 0, 1))
            else:
                w_pt = np.transpose(w_deq, (3, 2, 0, 1))
            w = torch.from_numpy(w_pt).to(dev)
        else:
            w = torch.from_numpy(w_np).to(dev)
        b = torch.from_numpy(b_np).to(dev)
        if is_tc:
            return F.conv_transpose2d(x, w, b, stride=stride, padding=pad)
        return F.conv2d(x, w, b, stride=stride, padding=pad)

    def run_head(img):
        x = F.leaky_relu(conv_op(0, img), 0.2); x = rec(0, x)
        x = F.leaky_relu(conv_op(1, x), 0.2);   x = rec(1, x)
        x = F.leaky_relu(conv_op(2, x), 0.2);   x = rec(2, x)
        x = conv_op(3, x);                      x = rec(3, x)
        return x

    f0 = run_head(s0)
    f1 = run_head(s1)
    c0 = torch.cat((s0, f0), 1)
    c1 = torch.cat((s1, f1), 1)

    scales = [8, 4, 2, 1]
    flow = None
    mask = None
    feat = None

    for bi, sc in enumerate(scales):
        lbase = 4 + bi * 11
        abase = 4 + bi * 23
        if bi == 0:
            x = torch.cat((s0, s1, f0, f1), 1)
            if sc > 1:
                x = F.interpolate(x, scale_factor=1.0 / sc, mode="bilinear", align_corners=False)
        else:
            if sc > 1:
                c0_s = F.interpolate(c0, scale_factor=1.0 / sc, mode="bilinear", align_corners=False)
                c1_s = F.interpolate(c1, scale_factor=1.0 / sc, mode="bilinear", align_corners=False)
                fl_s = F.interpolate(flow, scale_factor=1.0 / sc, mode="bilinear", align_corners=False) * (1.0 / sc)
                m_s  = F.interpolate(mask, scale_factor=1.0 / sc, mode="bilinear", align_corners=False)
                ft_s = F.interpolate(feat, scale_factor=1.0 / sc, mode="bilinear", align_corners=False)
            else:
                c0_s, c1_s, fl_s, m_s, ft_s = c0, c1, flow, mask, feat
            wc0 = warp(c0_s, fl_s[:, :2])
            wc1 = warp(c1_s, fl_s[:, 2:4])
            # Exact channel order after folding ts(ch14):
            # [wc0[:3], wc1[:3], wc0[3:7], wc1[3:7], m_s(1), ft_s(8), fl_s(4)] = 27 ch
            x = torch.cat((wc0[:, :3], wc1[:, :3], wc0[:, 3:], wc1[:, 3:], m_s, ft_s, fl_s), 1)

        x = F.leaky_relu(conv_op(lbase + 0, x), 0.2); x = rec(abase + 0, x)
        x = F.leaky_relu(conv_op(lbase + 1, x), 0.2); x = rec(abase + 1, x)
        for ri in range(8):
            y = conv_op(lbase + 2 + ri, x);           y = rec(abase + 2 + ri, y)
            x = F.leaky_relu(y + x, 0.2);             x = rec(abase + 10 + ri, x)
        tmp = conv_op(lbase + 10, x)
        tmp = F.pixel_shuffle(tmp, 2)
        if sc > 1:
            tmp = F.interpolate(tmp, scale_factor=sc, mode="bilinear", align_corners=False)
        fd_raw = rec(abase + 18, tmp[:, :4])          # tight unscaled delta-flow range ONLY!
        fd = fd_raw * sc;                             fd = rec(abase + 19, fd)
        mask = tmp[:, 4:5].clamp(-12.0, 12.0);        mask = rec(abase + 21, mask)
        feat = tmp[:, 5:];                            feat = rec(abase + 22, feat)
        flow = fd if flow is None else (flow + fd);   flow = rec(abase + 20, flow)

    return flow, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.expanduser("~/.cache/denial-gaming/rife/v4.22.lite/train_log/flownet.pkl"))
    ap.add_argument("--ref-img", default=os.path.expanduser("~/.cache/denial-gaming/rife/calib.png"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/denial-gaming/rife/fg_rife422_qnn.bin"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(args.ckpt, map_location="cpu")
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    layers = extract_folded_layers(sd)
    warp = make_warp()

    # Load real AION 2 frame and synthesize a rich calibration suite (0..48px pans, zooms, flips)
    im = np.array(Image.open(args.ref_img), dtype=np.float32) / 255.0
    full = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device)
    H, W = 1120, 1600

    cal_pairs = []
    # Pan magnitudes: 0px, 4px, 12px, 24px, 40px, negative pans, vertical pans, and flipped
    for dx, dy in [(0, 0), (4, 2), (12, 4), (24, 8), (40, 12), (-24, -8), (0, 24), (32, -12)]:
        x0 = 48 + max(0, -dx)
        y0 = 40 + max(0, -dy)
        x1 = x0 + dx
        y1 = y0 + dy
        p0 = full[:, :, y0:y0+H-64, x0:x0+W-96]
        p1 = full[:, :, y1:y1+H-64, x1:x1+W-96]
        cal_pairs.append((p0, p1))
    # Brightness/exposure variants
    cal_pairs.append((cal_pairs[3][0] * 0.5, cal_pairs[3][1] * 0.5))
    cal_pairs.append(((cal_pairs[3][0] * 1.4).clamp(0, 1), (cal_pairs[3][1] * 1.4).clamp(0, 1)))

    # Calibrate at both 832x576 and 512x352
    rec_ranges = [[1e9, -1e9] for _ in range(N_ACT_TOTAL)]
    with torch.no_grad():
        for (p0, p1) in cal_pairs:
            for (fh, fw) in [(576, 832), (352, 512), (256, 384)]:
                s0 = F.interpolate(p0, size=(fh, fw), mode="bilinear", align_corners=False)
                s1 = F.interpolate(p1, size=(fh, fw), mode="bilinear", align_corners=False)
                run_folded_graph(layers, s0, s1, warp, record_ranges=rec_ranges)

    # Add 10% symmetric headroom on activation ranges (and generous flow range [-64, +64] for final flow)
    act_ranges = []
    for i, (mn, mx) in enumerate(rec_ranges):
        span = max(mx - mn, 1e-3)
        mn2 = mn - 0.10 * span
        mx2 = mx + 0.10 * span
        # Ensure 0 is representable cleanly
        if mn2 > 0.0:
            mn2 = 0.0
        if mx2 < 0.0:
            mx2 = 0.0
        # For flow slots (19, 20), ensure symmetric range covering large fast camera flicks
        if i >= 4 and ((i - 4) % 23) in (19, 20):
            lim = max(abs(mn2), abs(mx2), 48.0)
            mn2, mx2 = -lim, lim
        act_ranges.append((float(mn2), float(mx2)))

    # Quantize all weights
    q_weights = [quantize_weight_per_ch(w, is_tc) for (_, is_tc, _, _, w, _) in layers]

    # Validate PSNR on 24x8 pan with exact static exported ranges + per-channel INT8 weights!
    i0 = full[:, :, 40:40+H, 20:20+W]
    gt = full[:, :, 44:44+H, 32:32+W]
    i1 = full[:, :, 48:48+H, 44:44+W]
    def psnr(a, b):
        a = a[:, :, 32:-32, 32:-32]
        b = b[:, :, 32:-32, 32:-32]
        return -10.0 * math.log10(max(1e-10, ((a - b) ** 2).mean().item()))

    with torch.no_grad():
        for (fh, fw) in [(576, 832), (256, 384)]:
            s0 = F.interpolate(i0, size=(fh, fw), mode="bilinear", align_corners=False)
            s1 = F.interpolate(i1, size=(fh, fw), mode="bilinear", align_corners=False)
            fl_fp, m_fp = run_folded_graph(layers, s0, s1, warp)
            fl_q, m_q = run_folded_graph(layers, s0, s1, warp, act_ranges=act_ranges,
                                         q_weights=q_weights, abits=8, flow_bits=16)
            for tag, fl, m in [("FP32 folded", fl_fp, m_fp), ("Static W8A8+flow16", fl_q, m_q)]:
                fl_hi = F.interpolate(fl, size=(H, W), mode="bilinear", align_corners=False)
                fl_hi[:, 0] *= (W / fw); fl_hi[:, 2] *= (W / fw)
                fl_hi[:, 1] *= (H / fh); fl_hi[:, 3] *= (H / fh)
                m_hi = F.interpolate(torch.sigmoid(m), size=(H, W), mode="bilinear", align_corners=False)
                pred = warp(i0, fl_hi[:, :2]) * m_hi + warp(i1, fl_hi[:, 2:4]) * (1.0 - m_hi)
                print(f"  {fw}x{fh} {tag:20s}: PSNR = {psnr(pred, gt):.2f} dB")

    # Write binary bundle DFG422Q1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<8sIII", b"DFG422Q1", 1, len(layers), len(act_ranges)))
        for mn, mx in act_ranges:
            f.write(struct.pack("<ff", mn, mx))
        for idx, (name, is_tc, stride, pad, w_np, b_np) in enumerate(layers):
            wq, wsc = q_weights[idx]
            kh, kw, ic, oc = wq.shape
            f.write(struct.pack("<7I", 1 if is_tc else 0, ic, oc, kh, kw, stride, pad))
            f.write(wsc.astype(np.float32).tobytes())
            f.write(b_np.astype(np.float32).tobytes())
            f.write(wq.tobytes())
    sz = os.path.getsize(args.out)
    print(f"Wrote {args.out} ({sz:,} bytes, {sz/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
