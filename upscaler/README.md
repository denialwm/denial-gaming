# denial-gaming/upscaler

Live FSR 4.1.1 INT8 upscaling bridge for Direct3D 12 games under vkd3d-proton
(both `denial-wine` ARM64EC and Steam / GE-Proton x86-64 over FEX), offloading
the 38-conv INT8 U-Net to Phonewave's Hexagon NPU daemon (`fsr4-npud`) when
available and falling back to AMD's original DLL otherwise.

## Components

- `shaders/`: Parameterized GLSL 450 compute passes (`exposure.comp`,
  `prepass.comp`, `final.comp`, `rcas.comp`) compiled to SPIR-V and embedded
  into the Vulkan layer. Supports arbitrary output/render resolutions,
  reversed or standard depth, auto/game exposure, frame reset, and optional
  RCAS sharpening.
- `layer/`: Vulkan implicit layer (`libVkLayer_denial_fsr4.so`, built for both
  `aarch64` and `x86_64`, zero QNN dependency). Intercepts the standard
  Vulkan 1.0 control channel, connects to `@denial-fsr4-npu`, imports
  zero-copy `/dev/dma_heap/system` dma-bufs, splits the active
  `VkCommandBuffer` mid-recording into `seg0` (scene + exposure + prepass) and
  `seg1` (final + optional RCAS + post/UI), and synchronizes a background NPU
  worker thread via `VK_SEMAPHORE_TYPE_TIMELINE`.
- `dll/`: Drop-in `amd_fidelityfx_upscaler_dx12.dll` (built with
  `llvm-mingw`). Exports the 5 FidelityFX API v2.3.0 functions, queries
  `ID3D12DXVKInteropDevice1`, extracts the 128 KB FSR 4.1.1 INT8 weights at
  runtime from `amd_fidelityfx_upscaler_dx12_orig.dll` (or falls back to
  local `weights.bin`), and delegates back to `_orig.dll` whenever the layer
  or NPU daemon is unavailable (or `DENIAL_FSR4_DISABLE=1`).

No Qualcomm QAIRT runtime libraries and no AMD FSR 4 weights are kept in this
repository.
