SYSROOT ?= /mnt/development/denial-os/cross/alarm-sysroot
AARCH64_CC ?= clang --target=aarch64-unknown-linux-gnu --sysroot=$(SYSROOT) -fuse-ld=lld
X86_64_CC ?= clang --target=x86_64-pc-linux-gnu

COMMON_CFLAGS := -O2 -Wall -Wextra -std=gnu11 -fPIC -fvisibility=hidden -pthread
AARCH64_VK_HDR := $(SYSROOT)/usr/include/vulkan/vulkan_core.h
X86_64_VK_HDR := /usr/include/vulkan/vulkan_core.h

all: build/aarch64/libVkLayer_denial_ffx.so build/x86_64/libVkLayer_denial_ffx.so build/aarch64/layer-test build/aarch64/fsr4-bench build/aarch64/fg-bench build/x86_64/fg-bench

layers: build/aarch64/libVkLayer_denial_ffx.so build/x86_64/libVkLayer_denial_ffx.so

../shaders/fsr4_shaders_spv.h:
	$(MAKE) -C ../shaders

build/aarch64/vk_cmd_wrappers.inc: gen_cmd_wrappers.py $(AARCH64_VK_HDR)
	@mkdir -p build/aarch64
	python3 gen_cmd_wrappers.py $(AARCH64_VK_HDR) $@

build/x86_64/vk_cmd_wrappers.inc: gen_cmd_wrappers.py $(X86_64_VK_HDR)
	@mkdir -p build/x86_64
	python3 gen_cmd_wrappers.py $(X86_64_VK_HDR) $@

build/aarch64/libVkLayer_denial_ffx.so: layer.c fsr4_vk_ctl.h npud-proto.h ../shaders/fsr4_shaders_spv.h build/aarch64/vk_cmd_wrappers.inc
	@mkdir -p build/aarch64
	$(AARCH64_CC) $(COMMON_CFLAGS) -Ibuild/aarch64 -shared -o $@ layer.c -ldl -lpthread

build/x86_64/libVkLayer_denial_ffx.so: layer.c fsr4_vk_ctl.h npud-proto.h ../shaders/fsr4_shaders_spv.h build/x86_64/vk_cmd_wrappers.inc
	@mkdir -p build/x86_64
	$(X86_64_CC) $(COMMON_CFLAGS) -Ibuild/x86_64 -shared -o $@ layer.c -ldl -lpthread

build/aarch64/layer-test: layer-test.c fsr4_vk_ctl.h npud-proto.h
	@mkdir -p build/aarch64
	$(AARCH64_CC) -O2 -Wall -Wextra -std=gnu11 -o $@ layer-test.c -lvulkan -lm

build/aarch64/fsr4-bench: fsr4-bench.c fsr4_vk_ctl.h npud-proto.h fsr4_cap.h
	@mkdir -p build/aarch64
	$(AARCH64_CC) -O2 -Wall -Wextra -std=gnu11 -o $@ fsr4-bench.c -lvulkan -lm

build/aarch64/fg-bench: fg-bench.c fsr4_vk_ctl.h
	@mkdir -p build/aarch64
	$(AARCH64_CC) -O2 -Wall -Wextra -std=gnu11 -o $@ fg-bench.c -lvulkan -lm

build/x86_64/fg-bench: fg-bench.c fsr4_vk_ctl.h
	@mkdir -p build/x86_64
	$(X86_64_CC) -O2 -Wall -Wextra -std=gnu11 -o $@ fg-bench.c -lvulkan -lm

clean:
	rm -rf build vk_cmd_wrappers.inc

.PHONY: all layers clean
