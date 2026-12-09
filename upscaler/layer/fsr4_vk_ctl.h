/* Shared control-channel ABI between the Windows FidelityFX DLL
 * (amd_fidelityfx_upscaler_dx12.dll) and the Linux Vulkan implicit layer
 * (libVkLayer_denial_fsr4.so).
 *
 * Uses only standard Vulkan 1.0 calls so winevulkan.dll thunks every struct
 * and unwraps VkImageView / VkBuffer / VkCommandBuffer handles transparently:
 *   1. vkCreateShaderModule(dev, pCode = fsr4_vk_create_blob)  -> create FSR4 ctx
 *   2. vkUpdateDescriptorSets(dev, 6 writes on dummy set)      -> bind frame views to tag_buf
 *   3. vkCmdUpdateBuffer(cmd, tag_buf, 0, sizeof(params), &p)  -> split CB + record FSR4
 *   4. vkDestroyShaderModule(dev, ctx_mod)                     -> destroy FSR4 ctx
 */
#ifndef FSR4_VK_CTL_H
#define FSR4_VK_CTL_H

#include <stdint.h>

#define FSR4_VK_CREATE_MAGIC   "DFSR4CT1"
#define FSR4_VK_DISPATCH_MAGIC "DFSR4DSP"
#define FG_VK_CREATE_MAGIC     "DFG4CT1\0"
#define FG_VK_DISPATCH_MAGIC   "DFG4DSP\0"

/* Frame Generation flags */
#define FG_FLAG_RESET          (1u << 0)

/* Flags matching common.glsl */
#define FSR4_FLAG_DEPTH_INVERTED    (1u << 0)
#define FSR4_FLAG_RESET             (1u << 1)
#define FSR4_FLAG_ENABLE_SHARPENING (1u << 2)
#define FSR4_FLAG_MV_DISPLAY_RES    (1u << 3)
#define FSR4_FLAG_USE_GAME_EXPOSURE (1u << 6)
#define FSR4_FLAG_AUTO_EXPOSURE     (1u << 7)
#define FSR4_FLAG_FIXED_EXPOSURE    (1u << 8)

/* Passed as VkShaderModuleCreateInfo.pCode (codeSize = sizeof(fsr4_vk_create_blob),
 * multiple of 4 bytes). If weights_len == 0, fsr4-npud loads its local weights.bin
 * and prepass_w[1088] may be populated separately or loaded from local weights.bin.
 */
struct fsr4_vk_create_blob {
	char     magic[8];        /* "DFSR4CT1" */
	uint64_t ctx_token;       /* caller-chosen unique token */
	uint32_t out_w;           /* max output width */
	uint32_t out_h;           /* max output height */
	uint32_t flags;           /* static context flags */
	uint32_t weights_len;     /* 0 or 131072 */
	float    init_expo[2];    /* optional initial (curr, prev) for FIXED_EXPOSURE */
	uint32_t reserved[2];
	uint8_t  weights[131072]; /* FSR4UPSCALER_InitializerBuffer (if weights_len == 131072) */
};

/* Passed as pData to vkCmdUpdateBuffer(cmd, tag_buf, 0, sizeof(params), &params).
 * Must be a multiple of 4 bytes and <= 65536 bytes.
 */
struct fsr4_vk_dispatch_params {
	char     magic[8];        /* "DFSR4DSP" */
	uint64_t ctx_token;       /* matches fsr4_vk_create_blob.ctx_token */
	float    cb[28];          /* 7 x vec4 shader constants */
	uint32_t flags;           /* per-frame FSR4_FLAG_* */
	uint32_t color_layout;    /* incoming VkImageLayout of color image */
	uint32_t depth_layout;    /* incoming VkImageLayout of depth image */
	uint32_t mv_layout;       /* incoming VkImageLayout of mv image */
	uint32_t expo_layout;     /* incoming VkImageLayout of game exposure image */
	uint32_t output_layout;   /* incoming VkImageLayout of output image */
	uint32_t reserved[2];
};

/* Binding indices used in the 6-write vkUpdateDescriptorSets frame bind call */
enum fsr4_vk_bind_slot {
	FSR4_BIND_COLOR   = 0,
	FSR4_BIND_DEPTH   = 1,
	FSR4_BIND_MV      = 2,
	FSR4_BIND_EXPO    = 3,
	FSR4_BIND_OUTPUT  = 4,
	FSR4_BIND_TAG_BUF = 5,
	FSR4_BIND_COUNT   = 6,
};

/* Frame Generation context creation blob passed as VkShaderModuleCreateInfo.pCode */
struct fg_vk_create_blob {
	char     magic[8];        /* "DFG4CT1\0" */
	uint64_t ctx_token;       /* caller-chosen unique token */
	uint32_t disp_w;          /* display/backbuffer width */
	uint32_t disp_h;          /* display/backbuffer height */
	uint32_t flags;           /* static context flags */
	uint32_t reserved[3];
};

/* Frame Generation per-frame dispatch params passed via vkCmdUpdateBuffer(tag_buf) */
struct fg_vk_dispatch_params {
	char     magic[8];        /* "DFG4DSP\0" */
	uint64_t ctx_token;       /* matches fg_vk_create_blob.ctx_token */
	uint32_t disp_w;
	uint32_t disp_h;
	uint32_t rect_x;
	uint32_t rect_y;
	uint32_t rect_w;
	uint32_t rect_h;
	uint32_t flags;           /* FG_FLAG_* */
	uint32_t transfer_fn;     /* 0=PQ, 1=linear/scRGB, 2=sRGB */
	uint32_t in_layout;       /* incoming VkImageLayout of presentColor */
	uint32_t out_layout;      /* incoming VkImageLayout of outputs[0] */
	uint32_t reserved[2];
};

#endif /* FSR4_VK_CTL_H */
