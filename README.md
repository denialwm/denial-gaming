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

Planned: 32-bit (i386) in `denial-wine`, a Steam
installer that fetches Valve's own ARM64 client, an upscaler, and
`denial-gaming`, the package that pulls them in.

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
