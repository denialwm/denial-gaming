LLVM_MINGW ?= $(HOME)/.cache/denial-gaming/llvm-mingw
CC := $(LLVM_MINGW)/bin/x86_64-w64-mingw32-clang
CFLAGS := -O2 -Wall -Wextra -std=gnu11 -Ibuild/vkinc

all: build/x86_64/amd_fidelityfx_upscaler_dx12.dll

build/vkinc/vulkan:
	@mkdir -p build/vkinc
	@ln -sfn /usr/include/vulkan build/vkinc/vulkan
	@ln -sfn /usr/include/vk_video build/vkinc/vk_video

build/x86_64/amd_fidelityfx_upscaler_dx12.dll: amd_fidelityfx_upscaler_dx12.c ffx_abi.h amd_fidelityfx_upscaler_dx12.def ../layer/fsr4_vk_ctl.h build/vkinc/vulkan
	@mkdir -p build/x86_64
	$(CC) $(CFLAGS) -shared -o $@ amd_fidelityfx_upscaler_dx12.c amd_fidelityfx_upscaler_dx12.def -lm

clean:
	rm -rf build

.PHONY: all clean
