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

Planned: 32-bit (i386) in `denial-wine`, DXVK and vkd3d-proton, a Steam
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
