GLSLC ?= glslc
GLSLC_FLAGS ?= --target-env=vulkan1.2 -O

NAMES := exposure prepass final rcas dump_in fg_down fg_warp
SPVS := $(addsuffix .spv,$(NAMES))

all: $(SPVS) fsr4_shaders_spv.h

%.spv: %.comp common.glsl
	$(GLSLC) $(GLSLC_FLAGS) $< -o $@

fsr4_shaders_spv.h: $(SPVS) gen_spv_header.py
	python3 gen_spv_header.py $@ $(NAMES)

clean:
	rm -f $(SPVS) fsr4_shaders_spv.h

.PHONY: all clean
