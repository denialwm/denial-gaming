# Cross-build settings for aarch64 (Arch Linux ARM). Sourced by the recipes.
# Links against the Arch Linux ARM root that denial/tools/alarm-sysroot keeps,
# so no newer glibc symbols from this workstation leak in. DENIAL_GAMING_SYSROOT
# names another copy, as on a package builder.
sysroot=${DENIAL_GAMING_SYSROOT:-/mnt/development/denial-os/cross/alarm-sysroot}
target=aarch64-unknown-linux-gnu

# A CMake toolchain file for clang and lld against that root, written to $1.
# clang finds GCC's libstdc++ under the root's usr/lib/gcc/$target.
cmake_toolchain() {
  cat > "$1" <<TOOLCHAIN
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_SYSROOT $sysroot)
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_ASM_COMPILER clang)
set(CMAKE_C_COMPILER_TARGET $target)
set(CMAKE_CXX_COMPILER_TARGET $target)
set(CMAKE_ASM_COMPILER_TARGET $target)
set(CMAKE_LINKER_TYPE LLD)
set(CMAKE_AR llvm-ar)
set(CMAKE_RANLIB llvm-ranlib)
set(CMAKE_FIND_ROOT_PATH $sysroot)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
TOOLCHAIN
}
export PKG_CONFIG_SYSROOT_DIR=$sysroot
export PKG_CONFIG_LIBDIR=$sysroot/usr/lib/pkgconfig:$sysroot/usr/share/pkgconfig

# llvm-mingw for the Windows parts (ARM64EC, WOW64), fetched pinned by
# tools/llvm-mingw.
llvm_mingw=$("$(dirname "${BASH_SOURCE[0]}")/tools/llvm-mingw")
