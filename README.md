# denial-gaming

PC games on aarch64 Linux: phones, tablets and ARM laptops. Pacman
packages, built here for Arch Linux ARM. They work on any compositor and
are at their best on [Denial](https://github.com/denialwm/denial).

## Packages

| Package | What it is | State |
|---|---|---|
| `denial-fex` | [FEX](https://github.com/FEX-Emu/FEX) 2612, the x86 and x86-64 emulator: runs x86 Linux programs through binfmt_misc | Tested on roadstr and the Pad 4 |
| `denial-fex-wine` | FEX as Wine's emulator DLLs: `libarm64ecfex.dll` (x86-64, ARM64EC) and `libwow64fex.dll` (32-bit, WOW64) | x86-64 tested on the Pad 4 |
| `denial-wine` | Wine 12.0-rc1 for aarch64 with ARM64EC: Wine runs as aarch64 code, only the program's x86 code goes through FEX. 64-bit only for now | x86-64 console program tested on the Pad 4 |
| `denial-dxvk` | [DXVK](https://github.com/doitsujin/dxvk) 3.2, Direct3D 8 to 11 on Vulkan, ARM64X DLLs in `/usr/lib/dxvk/arm64x` | D3D11 test on the Pad 4: 119 fps at 120 Hz |
| `denial-vkd3d-proton` | [vkd3d-proton](https://github.com/HansKristian-Work/vkd3d-proton) 3.2, Direct3D 12 on Vulkan, ARM64X DLLs in `/usr/lib/vkd3d-proton/arm64x` | D3D12 test on the Pad 4: feature level 12_0, shader model 6.6, 119 fps |
| `denial-ffx` | FidelityFX NPU bridge: Vulkan implicit layer (`aarch64` + `x86_64`) and Wine/Proton builtin DX12 shims for FSR 4.1.1 INT8 upscaling and RIFE v4.22-lite frame generation (talks to Phonewave's `npud` when present, falls back to stock DLLs otherwise) | Tested live on the Pad 4 (AION 2: FSR 4 + RIFE FG simultaneously on Hexagon v81) |
| `denial-steam` | `steam`: installs Valve's ARM64 Steam client from Valve on first start, then runs it; loads `ntsync` at boot | Fresh install to the sign-in window on the Pad 4 |
| `denial-fex-guestos` | The x86 root Steam's FEX tool runs Windows games in, fetched from FEX after install and mounted at `/usr/share/guestos/fex-mesa` | Image fetched, checked and mounted on the Pad 4 |
| `denial-gaming` | All of the above, and `denial-wine-prefix [PREFIX]`: creates a prefix or updates one, links the Direct3D DLLs into its system32 and makes Wine prefer them | Fresh prefix in 16 s on the Pad 4 |

ARM64X DLLs hold ARM64 and ARM64EC code in one file: an x86-64 game calls
them as native code. `denial-wine-prefix` links them, so a package update
reaches every prefix; run it again after installing or removing one.

On the Pad 4, AMD's FidelityFX FSR sample (v2.3.0, DX12, Sponza) runs with
FSR 3.1.5 upscaling and frame generation. Its benchmark mode
(`-benchmark duration=300 path=DIR`, 300 frames):

| Display | Render | Rendered fps | CPU work | Waiting in present | Biggest GPU passes |
|---|---|---|---|---|---|
| 3392x2328 (panel) | 2261x1552 | 9.3 | 8.0 ms | 98 ms | lighting 17.5, G-buffer 14.7, FSR 14.1, shadows 13.9 ms |
| 1280x698 (virtual desktop) | 853x465 | 30.0 | 5.5 ms | 28 ms | shadows 10.9, G-buffer 5.6 ms; FSR 1.5 ms |

The GPU sets the pace; at 1280x698 the sample's own 60 fps display limit
does (30 rendered + 30 generated). The main thread still shows 100 % of a
core: it busy-waits in present, crossing into native code each time.
`FEX_HOSTFEATURES=disableafp` changed nothing measurable.

## Steam

`pacman -S denial-steam`, start Steam, sign in. Windows games then run with
Steam's own tools; nothing to set up by hand.

- **The client.** `denial-steam` holds no file of Valve's. The first start
  of `steam` reads Valve's `steam_client_linuxarm64` manifest, downloads the
  platform-independent and `_linuxarm64_linuxarm64` parts (about 360 MB),
  checks each against the manifest's SHA-256 and unpacks them into
  `~/.local/share/Steam` (Valve's zips use backslash paths and no Unix
  modes, so a plain `unzip` gets them wrong). GTK 2 and the tray libraries,
  which Arch Linux ARM lacks, come from Valve's arm64 Steam Runtime
  (`steamrt3c`, latest client release, checked against its `SHA256SUMS`)
  into `Steam/runtime-libs`. Then the client updates itself.
  `DENIAL_STEAM_BETA=1 steam` installs the beta. It needs 4 KiB pages.
- **`~/.steam` links**, made at every start: `root`, `steam`, `bin64`,
  `sdkarm64`, and `sdk64`/`sdk32` to the x86 `linux64`/`linux32`, without
  which Proton's lsteamclient asserts.
- **Windows games.** Steam runs them through its own FEX tool (app
  3127680), SteamLinuxRuntime_4 and an x86 Proton, all downloaded by Steam.
  The FEX tool needs an x86 root at `/usr/share/guestos/fex-mesa` with a
  `graphics_provider.json`: `denial-fex-guestos` fetches FEX's official
  ArchLinux EroFS image (2026-08-11, x86 Mesa with Turnip) into
  `/var/lib/denial-fex-guestos`, checks its SHA-256 and mounts it
  read-only. Disk: 2.2 GB (unpacked it would be 4.4 GB). It needs a kernel
  with erofs and LZ4; FEX's SquashFS image is zstd, which many kernels
  cannot mount. A root unpacked by hand in that folder is left alone.
  Removing the package deletes the image.
- **ntsync** loads at boot (`/usr/lib/modules-load.d/ntsync.conf`) and on
  install.

Our own FEX (with `cross-process-smc.patch`) cannot take the place of
Valve's in Steam today. Steam adds FEX to SteamLinuxRuntime 2.0, 3.0 and 4.0
as a dependency on app id 3127680 itself, and a tool in
`compatibilitytools.d` registers with app id 0 and can only name a tool it
needs by app id (`require_tool_appid`), so it cannot stand in for that
layer. The only way without faking Valve's app id is a whole tool of our
own (FEX, then SteamLinuxRuntime_4, then Proton, chained in its own
script), which needs a FEX built with `BUILD_STEAM_SUPPORT` and
`FEXCompatTool`, which `denial-fex` is not.

## FidelityFX on the NPU (`denial-ffx`)

`denial-ffx` ships a dual-arch Vulkan implicit layer
(`/usr/share/vulkan/implicit_layer.d/VkLayer_denial_ffx_*.json`) and two
Wine/Proton builtin DX12 shims (`amd_fidelityfx_upscaler_dx12.dll` and
`amd_fidelityfx_framegeneration_dx12.dll`) under
`/usr/lib/denial-ffx/x86_64-windows/`.

It wires `WINEDLLPATH` and `WINEDLLOVERRIDES` automatically via
`/usr/lib/environment.d/60-denial-ffx.conf`, `/etc/profile.d/denial-ffx.sh`,
and `/usr/bin/steam` (supporting both native `denial-wine` and Steam/Proton
inside `SteamLinuxRuntime_4` / `pressure-vessel`). Game folders are never
modified: the shims locate the game's unmodified original DLLs automatically
via zero-byte hardlinks in `~/.cache/denial-ffx/`, extract FSR 4's 128 KB
weights directly from the game's DLL, and wrap AMD's FrameGen swapchain with
FEX-friendly pacing (`allowHybridSpin=1`, `allowWaitForSingleObjectOnFence=1`).

When Phonewave's `npud` service is running on a Qualcomm Snapdragon device
(`@denial-npud`), both FSR 4.1.1 INT8 upscaling and RIFE v4.22-lite frame
generation execute on the Hexagon NPU. On systems without `npud`, or when
disabled (`DENIAL_FSR4_DISABLE=1`, `DENIAL_FSR4_FG_DISABLE=1`, or
`DISABLE_DENIAL_FFX=1`), the shims transparently forward to the game's stock
DLLs. See [upscaler/README.md](upscaler/README.md).

Planned: 32-bit (i386) in `denial-wine`.

## Building

```sh
tools/pack denial-fex                   # builds into ~/.cache/denial-gaming/packages
tools/install HOST denial-fex           # builds and installs on HOST over SSH
```

The recipes cross-build with clang against the Arch Linux ARM root that
`denial/tools/alarm-sysroot` keeps in `cross/alarm-sysroot`. The Windows
parts build with llvm-mingw, which `tools/llvm-mingw` fetches pinned and
checked (Arch's and CachyOS's packages lack the ARM64EC runtimes). Wine's
first build takes about 8 minutes; ccache brings a rebuild under one.

Wine's loader reads the x86 emulator from the registry
(`HKLM\Software\Microsoft\Wow64\amd64` and `\x86`); `denial-wine`'s
default registry names FEX's DLLs there.
