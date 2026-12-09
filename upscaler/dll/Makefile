LLVM_MINGW ?= $(HOME)/.cache/denial-gaming/llvm-mingw
CC_X86_64 := $(LLVM_MINGW)/bin/x86_64-w64-mingw32-clang
CC_ARM64EC := $(LLVM_MINGW)/bin/arm64ec-w64-mingw32-clang
CFLAGS := -O2 -Wall -Wextra -std=gnu11 -Ibuild/vkinc

all: build/x86_64/amd_fidelityfx_upscaler_dx12.dll \
     build/x86_64/amd_fidelityfx_framegeneration_dx12.dll \
     build/aarch64/amd_fidelityfx_upscaler_dx12.dll \
     build/aarch64/amd_fidelityfx_framegeneration_dx12.dll

build/vkinc/vulkan:
	@mkdir -p build/vkinc
	@ln -sfn /usr/include/vulkan build/vkinc/vulkan
	@ln -sfn /usr/include/vk_video build/vkinc/vk_video

build/x86_64/amd_fidelityfx_upscaler_dx12.dll: amd_fidelityfx_upscaler_dx12.c ffx_abi.h ffx_orig_loader.h amd_fidelityfx_upscaler_dx12.def ../layer/fsr4_vk_ctl.h stamp_wine_builtin.py build/vkinc/vulkan
	@mkdir -p build/x86_64
	$(CC_X86_64) $(CFLAGS) -shared -o $@ amd_fidelityfx_upscaler_dx12.c amd_fidelityfx_upscaler_dx12.def -lm
	python3 stamp_wine_builtin.py $@

build/x86_64/amd_fidelityfx_framegeneration_dx12.dll: amd_fidelityfx_framegeneration_dx12.c ffx_fg_abi.h ffx_abi.h ffx_orig_loader.h amd_fidelityfx_framegeneration_dx12.def ../layer/fsr4_vk_ctl.h stamp_wine_builtin.py build/vkinc/vulkan
	@mkdir -p build/x86_64
	$(CC_X86_64) $(CFLAGS) -shared -o $@ amd_fidelityfx_framegeneration_dx12.c amd_fidelityfx_framegeneration_dx12.def -lm
	python3 stamp_wine_builtin.py $@

build/aarch64/amd_fidelityfx_upscaler_dx12.dll: amd_fidelityfx_upscaler_dx12.c ffx_abi.h ffx_orig_loader.h amd_fidelityfx_upscaler_dx12.def ../layer/fsr4_vk_ctl.h stamp_wine_builtin.py build/vkinc/vulkan
	@mkdir -p build/aarch64
	$(CC_ARM64EC) $(CFLAGS) -shared -o $@ amd_fidelityfx_upscaler_dx12.c amd_fidelityfx_upscaler_dx12.def -lm
	python3 stamp_wine_builtin.py $@

build/aarch64/amd_fidelityfx_framegeneration_dx12.dll: amd_fidelityfx_framegeneration_dx12.c ffx_fg_abi.h ffx_abi.h ffx_orig_loader.h amd_fidelityfx_framegeneration_dx12.def ../layer/fsr4_vk_ctl.h stamp_wine_builtin.py build/vkinc/vulkan
	@mkdir -p build/aarch64
	$(CC_ARM64EC) $(CFLAGS) -shared -o $@ amd_fidelityfx_framegeneration_dx12.c amd_fidelityfx_framegeneration_dx12.def -lm
	python3 stamp_wine_builtin.py $@

clean:
	rm -rf build

.PHONY: all clean
