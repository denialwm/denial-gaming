# Tests

Small x86-64 programs that check one layer each, built on this computer with
llvm-mingw (`tools/llvm-mingw`) or gcc.

| Program | Checks | Build |
|---|---|---|
| `cpu/bench.c` | FEX on Linux: x86-64 ELF through binfmt_misc | `gcc -O2 -static` |
| `cpu/winbench.c` | FEX in Wine (ARM64EC); build it for aarch64 too to compare | `x86_64-w64-mingw32-clang -O2` |
| `d3d/d3d11test.cpp` | DXVK: device, swapchain, clears for 5 s, prints adapter and fps | `x86_64-w64-mingw32-clang++ -O2 -static d3d11test.cpp -ld3d11 -ldxgi` |
| `d3d/d3d12test.cpp` | vkd3d-proton: the same on D3D12, plus feature level and shader model | `x86_64-w64-mingw32-clang++ -O2 -static d3d12test.cpp -ld3d12 -ldxgi -ldxguid` |

Every program prints the same prime count and hash on every architecture.
The D3D tests need the DLLs of denial-dxvk and denial-vkd3d-proton in the
prefix's system32 and `WINEDLLOVERRIDES="d3d11,dxgi,d3d10core,d3d9,d3d8,d3d12,d3d12core=n"`.
