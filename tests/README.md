# Tests

Small programs that check one layer each, built on this computer with
llvm-mingw (`tools/llvm-mingw`) or gcc.

| Program | Checks | Build |
|---|---|---|
| `cpu/bench.c` | FEX on Linux: x86-64 ELF through binfmt_misc | `gcc -O2 -static` |
| `cpu/winbench.c` | FEX in Wine (ARM64EC); build it for aarch64 too to compare | `x86_64-w64-mingw32-clang -O2` |
| `d3d/d3d11test.cpp` | DXVK: device, swapchain, clears for 5 s, prints adapter and fps | `x86_64-w64-mingw32-clang++ -O2 -static d3d11test.cpp -ld3d11 -ldxgi` |
| `npu/qnn-conv.c` | The Hexagon NPU through QNN: FP16 or INT8 3x3 convolutions (16 channels), LAYERS chained in one graph, against a CPU reference. aarch64 | see below |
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
