# FSR 4 INT8 reference capture

Tools to capture AMD's FSR 4.1.1 INT8 network running for real, and to
rebuild it pass by pass, so it can be run on the Hexagon NPU. The network
comes from `amd_fidelityfx_upscaler_dx12.dll` (FidelityFX SDK 2.3.0), which
AMD's `docs/license.md` lists under MIT.

## How the capture works

The FidelityFX FSR sample runs on the workstation's RX 9070 under GE-Proton,
fully off-screen:

- `run-offscreen` starts it inside `gamescope --backend headless` and calls
  Proton's `proton run` directly. umu's Steam Linux Runtime container keeps
  host Vulkan layers out, so it is not used.
- `WINEDLLOVERRIDES=amdxc64=d` hides Proton's AMD driver extension. Without
  WMMA, FSR 4.1.1 takes its INT8 path (no FP8 shaders are compiled).
- RenderDoc 1.46 cannot capture it: under RenderDoc the sample offers only
  FSR 2 and 3.

The capture is a debug hook in our own vkd3d-proton build,
`vkd3d-fsrdump.patch`, against vkd3d-proton `16ff748b` (v3.2):

- Every resource named through `SetName` is listed in `names.txt`. Those
  whose name starts with one of `VKD3D_FSRDUMP_PREFIXES` are tracked.
- A dispatch whose compute shader hash is in `VKD3D_FSRDUMP_HASHES` is
  listed in `dispatches.txt`, with its root constants and root descriptor
  addresses.
- For the dispatches chosen by `VKD3D_FSRDUMP_SKIP` and
  `VKD3D_FSRDUMP_COUNT`, every tracked resource and every root descriptor
  range is copied into host memory after the dispatch (and once before the
  first one). A thread writes the copies once the GPU is done.

vkd3d labels each dispatch `[CS <hash>]`. The hash is FNV-1 64 over the
whole DXBC container (`vkd3d_shader_hash`), so `tools/vkd3d_hash.py` over
the containers that `tools/dxbc_extract.py` pulls out of the DLL maps every
dispatch to its shader.

Build (llvm-mingw, x86_64): apply the patch to a copy of the vkd3d-proton
source, `meson setup --cross-file build-dump-win64.txt --buildtype release
-Denable_tests=false build-dump`, `ninja -C build-dump`. Put `d3d12.dll` and
`d3d12core.dll` beside `FidelityFX_FSR.exe` (move the sample's Agility
`D3D12Core.dll` aside): Proton rewrites system32 on every start.

Then `./dump OUTDIR 8700 29` dumps frame 301, all 29 FSR dispatches
(3.7 GB, about 15 s).

## What one frame does (1920x1080 output, 1280x720 render)

| Dispatch | Groups | Writes |
|---|---|---|
| auto exposure (SPD) | 20x12 | exposure |
| prepass | 120x68 | HistoryReprojected, scratch tensor A, 960x540x16 |
| pass 0 | 15x540 | B = residual block(A) |
| pass 1 | 15x540 | A = block(B) |
| pass 2 to 4 | 8x270 | 480x270, 32 channels |
| pass 5 to 7 | 4x135 | 240x135, 64 channels |
| pass 8 to 10 | up | back to 540 rows |
| pass 11 | 15x540 | 960x540x16 |
| final | 60x34 | History, Recurrent, RcasIntermediary |
| RCAS | 120x68 | output |

Each network pass is followed by a small `_post` dispatch (32 threads) that
refreshes the 1-pixel padding of the tensor it wrote.

Tensors live in `FSR4UPSCALER_ScratchBuffer` (20.9 MB): int8, 16 channels
per pixel, 1-pixel zero padding, row stride 15392 bytes at 960 wide.

Weights: `FSR4UPSCALER_InitializerBuffer`, 128 KB, a straight copy of the
DLL at file offset 0xC04A00. Per layer: `int8 weight[tap][out][in]` then
`int32 bias[out]`, each segment 128-byte aligned. The shaders also carry the
same weights inline as constants.

## The network, decoded

`tools/chain.py DUMPDIR` runs the whole INT8 network in NumPy from the
prepass tensor and compares every pass with the dump: all twelve dumped
tensors match bit for bit (0 differing values). The network is defined in
the `NET` table there; the building blocks are in `tools/fsr4lib.py`. Plain
zero padding reproduces the `_post` passes.

It is a small U-Net on int8 NHWC tensors, 16 channels per plane:

| Level | Size | Channels | Passes |
|---|---|---|---|
| 540 | 960x540 | 16 | blocks 0, 1; block 11 |
| 270 | 480x270 | 32 | down 2; blocks 3, 4; block 9; block 10 + up |
| 135 | 240x135 | 64 | down 5; blocks 6, 7; block 8 + up |
| head | 960x540 | 16 | block 12 + 1x1 head, inside the final pass |

Residual block (every block): grouped 3x3 conv on the first P channels
(groups of 16; P = 16 at 540 and 270, 32 at 135), no ReLU, requantized
round-half-even `>> s1`; concatenated with the untouched channels P..C;
1x1 C to 2C, ReLU, `>> s2`; 1x1 2C to C; output
`roundEven((x * sx + acc * sa) * so)` per channel, clamped to int8.

Down: 2x2 stride-2 conv, output `roundEven(acc * scale)`. Up: 2x2 stride-2
transposed conv plus bias, added to the encoder tensor of the same level
(`roundEven((skip * sx + acc * sa) * so)`).

Weights: `int8 [tap][out][in]` then `int32 bias`, 128-byte aligned, in pass
order in `FSR4UPSCALER_InitializerBuffer`. The prepass's fp16 weights and
fp32 biases are the first 1088 bytes; the head is at 130432 (`[sub-pixel][8
out][16 in]`, 8 biases shared by the 4 sub-pixels).

## Prepass and final pass

These do the float image work around the network and will run as our own
GPU shaders.

Prepass (`tools/prepass.py`, shader 0302), per output pixel:

- render color, 2x2 Gaussian weights around the jittered position,
  log-encoded: `log2(c * exposure * 150 + 1) / 12.2887`;
- motion vector at the nearest depth of the 3x3 render texels; the history
  sampled there with a 9-tap Catmull-Rom, decoded with last frame's exposure
  and encoded with this one's, mixed with the color by the largest Gaussian
  weight / 10 (written as `HistoryReprojected`);
- last frame's `Recurrent` (4 channels) sampled bilinearly at the same spot;
- features: color luma, history luma, chroma difference length, the 4
  recurrent channels, mapped to [-1, 1] in fp16;
- 2x2 stride-2 fp16 conv to 16 channels, `roundEven((acc + bias) * 64)`.

Against the dump: 99.6 % of the tensor is exact, the rest is off by 1.
`HistoryReprojected` differs only in fp16 rounding.

Final pass (`tools/final.py`, shader 0022): block 12, then the head gives 8
values per output pixel (4 sub-pixels per tensor pixel), with `K = 1/1419.6`:

- 4 sigmoids `1 / (exp2(-K a) + 1)`: the new `Recurrent` (RGBA8);
- kernel shape: correlation `2 tanh`, two axis scales `2 sigmoid`, for a
  3x3 anisotropic Gaussian over the log-encoded render color;
- history weight `alpha = sigmoid`: `History = alpha * HistoryReprojected +
  (1 - alpha) * upsampled color`; `DebugInformation = 1 - alpha`;
  `RcasIntermediary` is `History` clamped to [0, 64000].

Against the dump: `Recurrent` 97 % exact, otherwise off by 1 of 255;
`DebugInformation` 99.95 % exact; `History` within fp16 rounding. Those
differences come from GPU float math (fused multiply-add, `exp2`), not from
the network: the integer path is exact.

So the NPU part is the integer network, prepass tensor in, 32 head
accumulators per tensor pixel out; the GPU keeps the float prepass and the
blend.

## On the NPU

`tools/qnn_graph.py DUMPDIR OUTDIR` exports the network as a list of plain
QNN ops (checked against `chain.py` in NumPy: 0 values differ), with a test
input and the expected head output. `tests/npu/fsr4-npu.c` runs it on the
Hexagon NPU: 5.5 ms per frame on the Pad 4 (dma-buf, burst vote). The NPU
rounds ties differently from the shaders, so its frame is close but not
identical: 63.5 dB PSNR against AMD's History. Over many frames the
difference builds up through History and Recurrent for about six frames,
then holds near 48 dB, with no visible change (`tools/loop.py`). Details in
`tests/README.md`.

## On the GPU

`shaders/prepass.comp` and `shaders/final.comp` are our Vulkan compute
versions of the prepass and the final pass, written from `tools/prepass.py`
and `tools/final.py`. `tests/npu/fsr4-npu.c` runs them with the network on
the NPU, sharing its input and output as dma-bufs: a whole frame in 9.2 ms
on the Pad 4 at full GPU clock (5 ms GPU, 4.2 ms NPU), History at 63.1 dB
against AMD's. `tools/frame_data.py DUMPDIR OUTDIR` writes the frame's
inputs and references it checks against.

## AMD's own FSR 4 on the Adreno

The sample offers FSR 4 only on AMD GPUs. `amd_fidelityfx_upscaler_dx12.dll`
gates its INT8 provider at `0x180008d70`: AMD's private kernel driver data
(`D3DKMTQueryAdapterInfo`) must name an RDNA 4 part, or the device id must
be `0x7481`. A copy with that function returning true (`b0 01 c3` at file
offset `0x8170`) runs the INT8 path on the Pad 4 under vkd3d-proton with no
pipeline failures and no visible glitch. The other INT8 check
(`0x180009790`) and context creation (`0x18001242f`) belong to the WMMA
variant, which needs `amdxc64.dll` and does not build on Turnip.

The sample's benchmark, 1280x705 to 1920x1058, 300 frames:

| Upscaler | GPU time per frame | Rendered fps |
|---|---|---|
| FSR 3.1.5 | 3.2 ms | 24.3 |
| AMD's FSR 4 INT8, all on the GPU | 15.0 ms (same with the GPU floor at 1.2 GHz) | 18.9 |
| Ours: prepass and final on the GPU, network on the NPU | 5.0 ms GPU + 4.2 ms NPU | |

AMD's figure also covers auto exposure and RCAS, which ours does not run
yet (both are small). The network costs the Adreno about 10 ms a frame;
on the NPU it costs the GPU nothing.

`tools/passes.py DUMPDIR HASHES GLSLDIR` lists each dispatch, its shader and
which resources and scratch ranges it changed. `tools/outline.py` prints a
compact outline of one decompiled shader.
