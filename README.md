# denial-gaming

PC games on aarch64 Linux: phones, tablets and ARM laptops. Pacman
packages, built here for Arch Linux ARM. They work on any compositor and
are at their best on [Denial](https://github.com/denialwm/denial).

## Packages

| Package | What it is | State |
|---|---|---|
| `denial-fex` | [FEX](https://github.com/FEX-Emu/FEX) 2612, the x86 and x86-64 emulator: runs x86 Linux programs through binfmt_misc | Linux part built and tested |

Planned: the FEX DLLs for an ARM64 Wine, that Wine, a Steam installer
that fetches Valve's own ARM64 client, an upscaler, and `denial-gaming`,
the package that pulls them in.

## Building

```sh
tools/pack denial-fex                   # builds into ~/.cache/denial-gaming/packages
tools/install HOST denial-fex           # builds and installs on HOST over SSH
```

The recipes cross-build with clang against the Arch Linux ARM root that
`denial/tools/alarm-sysroot` keeps in `cross/alarm-sysroot`.
