# denial-gaming/upscaler (`denial-ffx`)

FidelityFX NPU upscaling and frame generation bridge for Direct3D 12 games
under vkd3d-proton (both `denial-wine` ARM64EC and Steam / Proton x86-64 over
FEX). Talks to Phonewave's Hexagon NPU daemon (`npud` on `@denial-npud`) when
available, and transparently forwards to the game's original DLLs otherwise.

## Components

- `shaders/`: GLSL 450 compute shaders compiled to SPIR-V and embedded into
  the Vulkan layer:
  - FSR 4.1.1 upscaler: `exposure.comp`, `prepass.comp`, `final.comp`, `rcas.comp`
  - RIFE v4.22-lite frame generation: `fg_down.comp` (4x4 box downsample to
    NPU dma-buf) and `fg_warp.comp` (shared-memory tiled flow cache + full-res
    bidirectional warp + reset passthrough)
- `layer/`: Dual-arch Vulkan implicit layer (`libVkLayer_denial_ffx.so` for
  `aarch64` and `x86_64`, zero QNN dependency). Connects to `@denial-npud`,
  imports zero-copy `/dev/dma_heap/system` dma-bufs, splits the active
  `VkCommandBuffer` mid-recording into GPU pre/post segments, and synchronizes
  NPU execution via `VK_SEMAPHORE_TYPE_TIMELINE` and a shared-memory futex
  doorbell.
- `dll/`: Wine/Proton builtin DX12 shims (`amd_fidelityfx_upscaler_dx12.dll`
  and `amd_fidelityfx_framegeneration_dx12.dll`, built with `llvm-mingw` and
  stamped with Wine's builtin PE header). Loaded automatically via
  `WINEDLLPATH` + `WINEDLLOVERRIDES="...=b"` without touching game directories;
  discovers each game's unmodified DLL via zero-byte hardlinks in
  `~/.cache/denial-ffx/`.
- `tools/export_rife422.py`: folds and calibrates MIT-licensed RIFE v4.22-lite
  into the INT8 `fg_rife422_qnn.bin` file packaged by Phonewave's `npud`.

## Environment variables

- `DENIAL_FSR4_DISABLE=1`: disable NPU upscaler (forward to original DLL)
- `DENIAL_FSR4_FG_DISABLE=1`: disable NPU frame generation (forward to original DLL)
- `DISABLE_DENIAL_FFX=1`: disable the Vulkan implicit layer completely
- `DENIAL_FSR4_SCALE=2.0` (or `~/.config/denial-fsr4/scale`): override FSR
  upscale ratio for games without a quality slider
- `DENIAL_FSR4_FG_RES=384x256`: override optical-flow grid resolution (default `384x256`)

No Qualcomm QAIRT runtime libraries, no AMD FSR 4 weights, and no binary model
checkpoints are kept in this repository.
