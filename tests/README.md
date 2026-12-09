# Tests

Small programs that check one layer each, built on this computer with
llvm-mingw (`tools/llvm-mingw`) or gcc.

| Program | Checks | Build |
|---|---|---|
| `cpu/bench.c` | FEX on Linux: x86-64 ELF through binfmt_misc | `gcc -O2 -static` |
| `cpu/winbench.c` | FEX in Wine (ARM64EC); build it for aarch64 too to compare | `x86_64-w64-mingw32-clang -O2` |
| `d3d/d3d11test.cpp` | DXVK: device, swapchain, clears for 5 s, prints adapter and fps | `x86_64-w64-mingw32-clang++ -O2 -static d3d11test.cpp -ld3d11 -ldxgi` |
| `npu/qnn-conv.c` | The Hexagon NPU through QNN: FP16 or INT8 3x3 convolutions (16 channels), LAYERS chained in one graph, against a CPU reference. aarch64 | see below |
| `npu/fsr4-npu.c`, `npu/fsr4-gpu.c` | FSR 4's INT8 network on the Hexagon NPU, built from the op list `fsr4/tools/qnn_graph.py` exports, against the NumPy reference; with `frame`, the whole frame: prepass and final pass on the GPU (Vulkan), network on the NPU, dma-bufs between them. aarch64 | as qnn-conv, plus Vulkan |
| `fex-smc/xpatch.c` | FEX: code written into a child through `/proc/PID/mem` reaches the child (cross-process SMC) | `gcc -O2 -static` |
| `fex-smc/tfint3.c` | FEX: int3 under the trap flag gives the same signal as native | `gcc -O2 -static` |
| `aion2/` | Not a program: scripts and the handoff for AION 2's crash under FEX on the Pad 4 (README.md) | |
| `d3d/d3d12test.cpp` | vkd3d-proton: the same on D3D12, plus feature level and shader model | `x86_64-w64-mingw32-clang++ -O2 -static d3d12test.cpp -ld3d12 -ldxgi -ldxguid` |

Every program prints the same prime count and hash on every architecture.
The D3D tests need the DLLs of denial-dxvk and denial-vkd3d-proton in the
prefix's system32 and `WINEDLLOVERRIDES="d3d11,dxgi,d3d10core,d3d9,d3d8,d3d12,d3d12core=n"`.

## NPU

`npu/qnn-conv.c` is our own code; it only includes the public headers of
Qualcomm's AI Runtime SDK (QAIRT), which nobody may redistribute on its own:
keep the SDK out of every repository, in `~/.cache/denial-gaming/qairt`.
The phone needs the `fastrpc` package (Phonewave) and its CDSP running.

    Q=~/.cache/denial-gaming/qairt/qairt/2.44.0.260225
    S=/mnt/development/denial-os/cross/alarm-sysroot
    aarch64-linux-gnu-gcc -O2 --sysroot=$S -isystem $S/usr/include -I$Q/include/QNN \
      -B$S/usr/lib -L$S/usr/lib npu/qnn-conv.c -o qnn-conv -ldl -lm

On the phone, a folder with `qnn-conv` and, from `$Q/lib/aarch64-oe-linux-gcc11.2`,
`libQnnHtp.so libQnnHtpPrepare.so libQnnHtpV81Stub.so libQnnSystem.so`, and a
`dsp/` subfolder with `$Q/lib/hexagon-v81/unsigned/*` (it has its own
libQnnSystem.so, so never the same folder). As root or a member of `fastrpc`:

    LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH="$PWD/dsp;/usr/lib/rfsa/adsp" \
      ./qnn-conv fp16|int8 HEIGHT WIDTH RUNS LAYERS [copy|dmabuf] [default|burst|poll]

FP16 passes when every output is within FP16 tolerance of the CPU's. INT8
(activations with zero point 128, symmetric weights, 32-bit biases) is
requantized after every layer; the NPU rounds a few values differently, and
those differences carry through a chain, so it passes when its distance
from the exact float result is no worse than a CPU INT8 chain's.

Pad 4 (v81), 2026-12-08, all PASS:

| Size | Layers | FP16 | INT8 | Note |
|---|---|---|---|---|
| 256x256 | 1 | 1.58 ms | 0.96 ms | |
| 256x256 | 8 | 3.69 ms | 1.43 ms | |
| 1280x720 | 1 | 14.8 ms | 6.97 ms | most of it copies the input and output (59 MB FP16, 29 MB INT8) |
| 1280x720 | 8 | 44.2 ms | 12.1 ms | per extra layer: FP16 4.2 ms, INT8 0.73 ms (5.7 times faster) |
| 1920x1080 | 1 | 30.7 ms | 14.1 ms | |
| 1920x1080 | 8 | | 33.5 ms | INT8 2.77 ms per extra layer, 3.8 times 720p's for 2.25 times the pixels |

INT8 after 8 layers: NPU 0.439 output steps from exact float, the CPU's own
INT8 chain 0.438. An upscaler should be INT8 and keep most layers at a lower
resolution than the output (720p and below run well; 1080p falls off).

`dmabuf` (zero copy) allocates the input and output from
`/dev/dma_heap/system`, as a GPU's exported frame would be, registers them
with FastRPC (`remote_register_buf` in libcdsprpc, for buffers it did not
allocate) and with QNN as `QNN_MEM_TYPE_ION`. The HTP backend takes shared
buffers only as ION, whatever allocated them: `QNN_MEM_TYPE_DMA_BUF` is for
the LPAI backend and crashes in the HTP's memRegister. CPU access to the
buffers is bracketed with `DMA_BUF_IOCTL_SYNC`, outside the timed runs.

Pad 4, INT8, all PASS:

| Size | Layers | copy | dmabuf |
|---|---|---|---|
| 16x16 | 1 | | 0.97 ms |
| 64x64 | 1 | | 0.86 ms |
| 1280x720 | 1 | 7.04 ms | 3.90 ms |
| 1280x720 | 8 | 12.1 ms | 8.63 ms |
| 1920x1080 | 1 | 13.6 ms | 7.22 ms |

FP16 at 720p, one layer: 15.4 ms copied, 9.6 ms in place. About 0.9 ms of
every call is fixed (the round trip to the CDSP at QNN's default power
vote); at 720p the first layer adds about 2.3 ms for moving 16 channels in
and out of the HTP's own layout, which a 3 or 4 channel frame makes
smaller; every further layer costs 0.73 ms.

### Power vote

QNN's default vote leaves the HTP at low clocks. `burst` sets a DCVS v3
vote (performance mode, DCVS off, bus and core at the maximum voltage
corner, sleep disabled, 40 us sleep latency) and FastRPC's control latency
to 100 us; `poll` adds FastRPC polling (9999 us), a CPU core spinning for
each answer.

Pad 4, dmabuf, all PASS:

| Size | Type | Layers | default | burst | poll |
|---|---|---|---|---|---|
| 64x64 | INT8 | 1 | 0.76 ms | 0.16 ms | 0.08 ms |
| 1280x720 | INT8 | 1 | 3.04 ms | 0.95 ms | 0.71 ms |
| 1280x720 | INT8 | 8 | 7.56 ms | 1.49 ms | 1.31 ms |
| 1280x720 | INT8 | 32 | | 6.78 ms | |
| 1920x1080 | INT8 | 1 | | 1.72 ms | |
| 1920x1080 | INT8 | 8 | | 5.43 ms | |
| 1280x720 | FP16 | 1 | | 1.82 ms | |
| 1280x720 | FP16 | 8 | | 6.80 ms | |

Under burst an extra 720p INT8 layer costs 0.077 ms in an 8-layer chain
(about 11 TMAC/s) and 0.19 ms in a 32-layer one; 1080p 0.53 ms; FP16 at
720p 0.71 ms. (At 32 layers the test's random weights saturate the
activations, 9.4 steps from exact float for both the NPU and the CPU INT8
chain.) Polling saves under 0.25 ms a call for a spinning CPU core. Burst
keeps the NPU at its top clock and awake: an upscaler should vote it only
while frames come, and its power draw is not measured yet.

### FSR 4 network

`npu/fsr4-npu.c` builds AMD's FSR 4.1.1 INT8 network (decoded in
`fsr4/README.md`) from `graph.bin`, the op list `fsr4/tools/qnn_graph.py
DUMPDIR OUTDIR` writes from a frame dump, with `input.bin` (a prepass tensor)
and `expected.bin` (the reference head output). It only reads them; the
weights come from AMD's DLL through the dump, never from this repository.

    ./fsr4-npu DIR [RUNS|stream] [copy|dmabuf] [default|burst]

Every activation is int8 at scale 1, so the NPU holds the shaders' own
integers, and a conv's weight scale carries the requantization. 38
convolutions plus concats, SpaceToDepth and DepthToSpace; the 3x3 of a
block runs over all channels with zero weights outside its groups, and the
residual skip enters the last 1x1 as extra input channels. The head converts
to int16 first: the HTP has no int8-in, int16-out conv.

Pad 4, 960x540x16 in, 960x540x32 int16 out (1920x1080 output frame), 30 runs:

| Buffers | Vote | Mean | Best |
|---|---|---|---|
| copy | burst | 9.22 ms | 6.60 ms |
| dmabuf | burst | 5.53 ms | 4.23 ms |
| dmabuf | default | 22.24 ms | 20.32 ms |

Graph preparation takes 4.1 s. The runner keeps the prepared graph as a QNN
context binary in `DIR/context.bin` (1.1 MB, tagged with a hash of
`graph.bin`), and the next start loads it in 16 ms with the same output byte
for byte. A changed `graph.bin`, or a binary the QNN libraries no longer
accept, is prepared again. The prepared graph spills 22.6 MB to DDR.

The NPU does not match the shaders bit for bit, and cannot: it rounds ties
up where AMD's shaders round them to even (one op alone matches exactly
when emulated with ties up), and in convs over concatenated inputs it rounds
some ties down. Every flipped step travels through the network: after 65
ops the tensor is off by 2 steps on average, and the head values by 0.2 on
the log2 scale of its sigmoids. In the frame that comes out (History, the
final pass from `fsr4/tools/final.py` fed with the NPU's head), that is
63.5 dB PSNR against AMD's, mean error 0.0002 of the encoded range, against
77 dB for the exact integer path. The history weight differs by more than
0.05 on 3 % of pixels, the kernel scale on 14 %.

`stream` in place of RUNS reads input tensors from stdin and writes the
head values to stdout, one frame each, for `fsr4/tools/loop.py`, which runs
16 consecutive frames in a closed loop (our History and Recurrent feed our
next frame) and compares every frame with AMD's:

| Frame | Exact path, History | NPU closed loop | NPU from AMD's state |
|---|---|---|---|
| 0 | 65.0 dB | 62.9 dB | 62.9 dB |
| 3 | 58.9 dB | 51.3 dB | 63.1 dB |
| 7 | 56.7 dB | 48.7 dB | 62.6 dB |
| 15 | 54.3 dB | 47.9 dB | 62.8 dB |

The difference builds up for about six frames, then holds near 48 dB: the
history weight forgets old frames as fast as new differences come in. The
recurrent channels settle at a mean difference of 0.068 (0.038 on the exact
path). The exact path drifts too, because our prepass is off by one on
0.4 % of its tensor (fp16 rounding order): that alone costs 12 dB in one
frame, so the network reacts strongly to its input, and the game's own
prepass on another GPU would drift the same way. At frame 15 the NPU's
History differs from AMD's by more than 2/255 of the encoded range on 4 %
of pixels and by more than 8/255 on 0.2 %, all on thin high-contrast edges;
side by side the frames look the same.

### The whole frame: GPU and NPU

`frame DATA` in place of RUNS runs one frame on the phone end to end: the
prepass on the GPU (`fsr4/shaders/prepass.comp`), the network on the NPU,
the final pass on the GPU (`fsr4/shaders/final.comp`). The network's input
and output are dma-bufs from `/dev/dma_heap/system` that both sides use:
Vulkan imports them (`VK_EXT_external_memory_dma_buf`) and QNN registers
them, so nothing is copied between GPU and NPU. DATA is one frame's inputs
and references from `fsr4/tools/frame_data.py DUMPDIR OUTDIR`; DIR also
holds the shaders as `prepass.spv` and `final.spv`. Build:

    glslc --target-env=vulkan1.2 -O fsr4/shaders/prepass.comp -o prepass.spv
    glslc --target-env=vulkan1.2 -O fsr4/shaders/final.comp -o final.spv
    aarch64-linux-gnu-gcc -O2 --sysroot=$S -isystem $S/usr/include -I$Q/include/QNN \
      -I$Q/include -B$S/usr/lib -L$S/usr/lib npu/fsr4-npu.c npu/fsr4-gpu.c \
      -o fsr4-npu -ldl -lm -lvulkan
    ./fsr4-npu DIR frame DATA [RUNS]

It checks each pass against the NumPy references and AMD's frame (frame 301
of the FSR 4 sample, Pad 4, Turnip on the Adreno 840):

| Check | Result |
|---|---|
| Prepass tensor vs `prepass.py` | 99.59 % exact, the rest off by 1 |
| HistoryReprojected vs AMD | 87.9 dB |
| Final pass on the exact head: History vs AMD | 101.8 dB |
| Final pass: Recurrent vs `final.py` | 100 % exact |
| Whole frame with the NPU: History vs AMD | 63.1 dB, as the NumPy run |

The shaders keep the references' order of float operations (`precise`, no
fused multiply-add). The prepass conv multiplies in native fp16, which
rounds like the reference; rounding the products in software instead took
3 ms more. Bilinear history and Recurrent use the hardware sampler, as
AMD's shaders do: closer to AMD than to the NumPy model.

Time per frame (prepass, network and final run one after another, each
waited for):

| GPU clock | Frame | Prepass | Network | Final |
|---|---|---|---|---|
| floor pinned at 1200 MHz | 9.21 ms | 3.43 ms | 4.20 ms | 1.58 ms |
| stock governor (idles at 160 MHz) | 19.01 ms | 11.68 ms | 4.39 ms | 2.94 ms |

The stock governor does not ramp for short bursts on an idle GPU; in a game
the GPU is busy and runs higher. The GPU's share is about 5 ms at full
clock, and the network's 4.2 ms can overlap the game rendering the next
frame.
