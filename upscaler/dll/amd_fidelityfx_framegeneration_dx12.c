/* Drop-in amd_fidelityfx_framegeneration_dx12.dll bridging D3D12 games under
 * vkd3d-proton (denial-wine / Steam / GE-Proton) to our Hexagon v81 NPU
 * Frame Generation stack (libVkLayer_denial_fsr4.so + fsr4-npud RIFE v4.22-lite).
 *
 * Architecture:
 *   - FrameGenerationSwapChain contexts (0x30000+): forwarded directly to
 *     amd_fidelityfx_framegeneration_dx12_orig.dll for DXGI swapchain wrapping,
 *     UI composition, HUDless capture, and frame pacing. Immediately configures
 *     allowHybridSpin=true and allowWaitForSingleObjectOnFence=true to eliminate
 *     AMD's 100% CPU busy-spin loops under FEX emulation.
 *   - FrameGeneration contexts (0x20001): creates both our Vulkan NPU FG context
 *     (DFG4CT1 -> Hexagon v81 RIFE v4.22-lite) and an orig context for swapchain
 *     callback wiring. Intercepts PREPARE/PREPARE_V2 (no-op, zero GPU work) and
 *     FRAMEGENERATION dispatch (routes presentColor -> outputs[0] through
 *     DFG4DSP on the Hexagon v81 NPU).
 *   - Falls back cleanly to amd_fidelityfx_framegeneration_dx12_orig.dll whenever
 *     the Vulkan layer or NPU daemon is unavailable or DENIAL_FSR4_FG_DISABLE=1.
 */
#include "ffx_fg_abi.h"
#include "ffx_orig_loader.h"
#include "../layer/fsr4_vk_ctl.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define DENIAL_FG_CTX_MAGIC 0x4446473443545831ULL
#define MAX_DENIAL_FG_CTXS  16
#define FG_VIEW_CACHE_SIZE  64

typedef ffxReturnCode_t (*PFN_ffxCreateContext)(ffxContext *, ffxApiHeader *, const ffxAllocationCallbacks *);
typedef ffxReturnCode_t (*PFN_ffxDestroyContext)(ffxContext *, const ffxAllocationCallbacks *);
typedef ffxReturnCode_t (*PFN_ffxConfigure)(ffxContext *, const ffxApiHeader *);
typedef ffxReturnCode_t (*PFN_ffxQuery)(ffxContext *, ffxApiHeader *);
typedef ffxReturnCode_t (*PFN_ffxDispatch)(ffxContext *, const ffxApiHeader *);

static CRITICAL_SECTION g_cs;
static HMODULE g_self_mod = NULL;
static HMODULE g_orig_mod = NULL;
static int g_orig_tried = 0;
static wchar_t g_orig_real_path[MAX_PATH];
static wchar_t g_orig_tmp_path[MAX_PATH];

static PFN_ffxCreateContext  orig_ffxCreateContext  = NULL;
static PFN_ffxDestroyContext orig_ffxDestroyContext = NULL;
static PFN_ffxConfigure      orig_ffxConfigure      = NULL;
static PFN_ffxQuery          orig_ffxQuery          = NULL;
static PFN_ffxDispatch       orig_ffxDispatch       = NULL;

static volatile LONG64 g_fg_token_seq = 0x5000;

struct fg_cached_view {
	VkImage image;
	VkFormat format;
	VkImageView view;
};

struct denial_fg_ctx {
	uint64_t magic;
	uint64_t token;
	CRITICAL_SECTION ctx_cs;

	ffxContext orig_fg_ctx;
	uint32_t disp_w, disp_h;
	uint32_t ffx_flags;
	int pending_reset;
	int has_last_frame_id;
	uint64_t last_frame_id;
	uint64_t dispatch_count;

	ID3D12DXVKInteropDevice1 *interop;
	VkInstance vk_inst;
	VkPhysicalDevice vk_phys;
	VkDevice vk_dev;

	PFN_vkCreateShaderModule vkCreateShaderModule;
	PFN_vkDestroyShaderModule vkDestroyShaderModule;
	PFN_vkCreateBuffer vkCreateBuffer;
	PFN_vkDestroyBuffer vkDestroyBuffer;
	PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
	PFN_vkAllocateMemory vkAllocateMemory;
	PFN_vkFreeMemory vkFreeMemory;
	PFN_vkBindBufferMemory vkBindBufferMemory;
	PFN_vkCreateImageView vkCreateImageView;
	PFN_vkDestroyImageView vkDestroyImageView;
	PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
	PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
	PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
	PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
	PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
	PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
	PFN_vkCmdUpdateBuffer vkCmdUpdateBuffer;
	PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;

	VkShaderModule ctx_mod;
	VkBuffer tag_buf;
	VkDeviceMemory tag_mem;
	VkDescriptorSetLayout bind_dsl;
	VkDescriptorPool bind_pool;
	VkDescriptorSet bind_set;

	struct fg_cached_view view_cache[FG_VIEW_CACHE_SIZE];
	uint32_t view_cursor;
};

static struct denial_fg_ctx *g_fg_ctxs[MAX_DENIAL_FG_CTXS];

static void fg_log(const char *fmt, ...)
{
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	fprintf(stderr, "denial-fg-dll: %s\n", buf);
	OutputDebugStringA(buf);
	FILE *f = fopen("Z:\\tmp\\denial-fg-dll.log", "a");
	if (f) {
		fprintf(f, "[pid=%lu] %s\n", (unsigned long)GetCurrentProcessId(), buf);
		fclose(f);
	}
}

static void ensure_orig_loaded(void)
{
	EnterCriticalSection(&g_cs);
	if (!g_orig_tried) {
		g_orig_tried = 1;
		g_orig_mod = ffx_load_orig_dll(
			g_self_mod,
			L"amd_fidelityfx_framegeneration_dx12.dll",
			L"amd_fidelityfx_framegeneration_dx12_orig.dll",
			L"fg",
			g_orig_real_path, MAX_PATH,
			g_orig_tmp_path, MAX_PATH);
		if (g_orig_mod) {
			orig_ffxCreateContext  = (PFN_ffxCreateContext)GetProcAddress(g_orig_mod, "ffxCreateContext");
			orig_ffxDestroyContext = (PFN_ffxDestroyContext)GetProcAddress(g_orig_mod, "ffxDestroyContext");
			orig_ffxConfigure      = (PFN_ffxConfigure)GetProcAddress(g_orig_mod, "ffxConfigure");
			orig_ffxQuery          = (PFN_ffxQuery)GetProcAddress(g_orig_mod, "ffxQuery");
			orig_ffxDispatch       = (PFN_ffxDispatch)GetProcAddress(g_orig_mod, "ffxDispatch");
			fg_log("loaded orig framegen DLL (%ls)", g_orig_real_path);
		} else {
			fg_log("WARNING: failed to locate/load orig framegen DLL (err=%lu)",
			       (unsigned long)GetLastError());
		}
	}
	LeaveCriticalSection(&g_cs);
}

static struct denial_fg_ctx *find_our_fg_ctx(ffxContext handle)
{
	if (!handle)
		return NULL;
	EnterCriticalSection(&g_cs);
	for (int i = 0; i < MAX_DENIAL_FG_CTXS; i++) {
		if (g_fg_ctxs[i] == (struct denial_fg_ctx *)handle &&
		    g_fg_ctxs[i]->magic == DENIAL_FG_CTX_MAGIC) {
			struct denial_fg_ctx *c = g_fg_ctxs[i];
			LeaveCriticalSection(&g_cs);
			return c;
		}
	}
	LeaveCriticalSection(&g_cs);
	return NULL;
}

static uint32_t ffx_state_to_d3d12(uint32_t st)
{
	switch (st) {
	case FFX_API_RESOURCE_STATE_COMMON:
	case FFX_API_RESOURCE_STATE_PRESENT:            return 0;
	case FFX_API_RESOURCE_STATE_UNORDERED_ACCESS:   return 0x8;
	case FFX_API_RESOURCE_STATE_COMPUTE_READ:       return 0x40;
	case FFX_API_RESOURCE_STATE_PIXEL_READ:         return 0x80;
	case FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ: return 0xC0;
	case FFX_API_RESOURCE_STATE_COPY_SRC:           return 0x800;
	case FFX_API_RESOURCE_STATE_COPY_DEST:          return 0x400;
	case FFX_API_RESOURCE_STATE_GENERIC_READ:       return 0xAC3;
	case FFX_API_RESOURCE_STATE_RENDER_TARGET:      return 0x4;
	case FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT:   return 0x10;
	default:                                        return 0;
	}
}

static VkFormat normalize_color_vk_format(VkFormat fmt)
{
	switch (fmt) {
	case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
	case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
	default: return fmt;
	}
}

static VkImageView fg_get_cached_view(struct denial_fg_ctx *c, VkImage image, VkFormat fmt)
{
	VkFormat vfmt = normalize_color_vk_format(fmt);
	for (int i = 0; i < FG_VIEW_CACHE_SIZE; i++) {
		if (c->view_cache[i].view &&
		    c->view_cache[i].image == image &&
		    c->view_cache[i].format == vfmt) {
			return c->view_cache[i].view;
		}
	}
	VkImageViewCreateInfo vi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = vfmt,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	VkImageView view = VK_NULL_HANDLE;
	if (c->vkCreateImageView(c->vk_dev, &vi, NULL, &view) != VK_SUCCESS) {
		if (vfmt != fmt) {
			vi.format = fmt;
			if (c->vkCreateImageView(c->vk_dev, &vi, NULL, &view) != VK_SUCCESS)
				return VK_NULL_HANDLE;
			vfmt = fmt;
		} else {
			return VK_NULL_HANDLE;
		}
	}
	uint32_t slot = c->view_cursor++ % FG_VIEW_CACHE_SIZE;
	if (c->view_cache[slot].view)
		c->vkDestroyImageView(c->vk_dev, c->view_cache[slot].view, NULL);
	c->view_cache[slot].image = image;
	c->view_cache[slot].format = vfmt;
	c->view_cache[slot].view = view;
	return view;
}

static void destroy_our_fg_ctx(struct denial_fg_ctx *c)
{
	if (!c)
		return;
	for (int i = 0; i < FG_VIEW_CACHE_SIZE; i++) {
		if (c->view_cache[i].view)
			c->vkDestroyImageView(c->vk_dev, c->view_cache[i].view, NULL);
	}
	if (c->bind_pool) c->vkDestroyDescriptorPool(c->vk_dev, c->bind_pool, NULL);
	if (c->bind_dsl)  c->vkDestroyDescriptorSetLayout(c->vk_dev, c->bind_dsl, NULL);
	if (c->tag_buf)   c->vkDestroyBuffer(c->vk_dev, c->tag_buf, NULL);
	if (c->tag_mem)   c->vkFreeMemory(c->vk_dev, c->tag_mem, NULL);
	if (c->ctx_mod)   c->vkDestroyShaderModule(c->vk_dev, c->ctx_mod, NULL);
	if (c->interop)   c->interop->lpVtbl->Release(c->interop);
	DeleteCriticalSection(&c->ctx_cs);
	c->magic = 0;
	free(c);
}

static int try_create_npu_fg_ctx(const ffxCreateContextDescFrameGeneration *fg,
				 const ffxCreateBackendDX12Desc *be,
				 ffxContext orig_fg_ctx,
				 struct denial_fg_ctx **out_ctx)
{
	const char *dis = getenv("DENIAL_FSR4_FG_DISABLE");
	if (dis && strcmp(dis, "1") == 0) {
		fg_log("DENIAL_FSR4_FG_DISABLE=1 -> using stock _orig.dll");
		return 0;
	}
	if (!be || !be->device || !fg || fg->displaySize.width < 64 || fg->displaySize.height < 64)
		return 0;

	ID3D12DXVKInteropDevice1 *interop = NULL;
	MiniUnknown *dev_unk = (MiniUnknown *)be->device;
	if (FAILED(dev_unk->lpVtbl->QueryInterface(be->device, &IID_ID3D12DXVKInteropDevice1_local,
						   (void **)&interop)) || !interop) {
		fg_log("ID3D12DXVKInteropDevice1 not supported; falling back to _orig.dll");
		return 0;
	}

	VkInstance vk_inst = VK_NULL_HANDLE;
	VkPhysicalDevice vk_phys = VK_NULL_HANDLE;
	VkDevice vk_dev = VK_NULL_HANDLE;
	if (FAILED(interop->lpVtbl->GetVulkanHandles(interop, &vk_inst, &vk_phys, &vk_dev)) || !vk_dev) {
		interop->lpVtbl->Release(interop);
		return 0;
	}

	HMODULE vkmod = LoadLibraryA("vulkan-1.dll");
	if (!vkmod) {
		interop->lpVtbl->Release(interop);
		return 0;
	}
	PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(vkmod, "vkGetInstanceProcAddr");
	PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)GetProcAddress(vkmod, "vkGetDeviceProcAddr");
	if (!gipa || !gdpa) {
		interop->lpVtbl->Release(interop);
		return 0;
	}

	struct denial_fg_ctx *c = calloc(1, sizeof(*c));
	if (!c) {
		interop->lpVtbl->Release(interop);
		return 0;
	}
	InitializeCriticalSection(&c->ctx_cs);
	c->magic = DENIAL_FG_CTX_MAGIC;
	c->token = (uint64_t)InterlockedIncrement64(&g_fg_token_seq) ^ ((uint64_t)GetCurrentProcessId() << 32);
	c->orig_fg_ctx = orig_fg_ctx;
	c->disp_w = fg->displaySize.width;
	c->disp_h = fg->displaySize.height;
	c->ffx_flags = fg->flags;
	c->pending_reset = 1;
	c->interop = interop;
	c->vk_inst = vk_inst;
	c->vk_phys = vk_phys;
	c->vk_dev = vk_dev;

#define LOAD_VK(fn) c->fn = (PFN_##fn)gdpa(vk_dev, #fn)
	LOAD_VK(vkCreateShaderModule);
	LOAD_VK(vkDestroyShaderModule);
	LOAD_VK(vkCreateBuffer);
	LOAD_VK(vkDestroyBuffer);
	LOAD_VK(vkGetBufferMemoryRequirements);
	LOAD_VK(vkAllocateMemory);
	LOAD_VK(vkFreeMemory);
	LOAD_VK(vkBindBufferMemory);
	LOAD_VK(vkCreateImageView);
	LOAD_VK(vkDestroyImageView);
	LOAD_VK(vkCreateDescriptorSetLayout);
	LOAD_VK(vkDestroyDescriptorSetLayout);
	LOAD_VK(vkCreateDescriptorPool);
	LOAD_VK(vkDestroyDescriptorPool);
	LOAD_VK(vkAllocateDescriptorSets);
	LOAD_VK(vkUpdateDescriptorSets);
	LOAD_VK(vkCmdUpdateBuffer);
#undef LOAD_VK
	c->vkGetPhysicalDeviceMemoryProperties =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(vk_inst, "vkGetPhysicalDeviceMemoryProperties");

	if (!c->vkCreateShaderModule || !c->vkCmdUpdateBuffer || !c->vkUpdateDescriptorSets) {
		destroy_our_fg_ctx(c);
		return 0;
	}

	/* Create Hexagon v81 NPU FG context via DFG4CT1 */
	struct fg_vk_create_blob blob;
	memset(&blob, 0, sizeof(blob));
	memcpy(blob.magic, FG_VK_CREATE_MAGIC, 8);
	blob.ctx_token = c->token;
	blob.disp_w = c->disp_w;
	blob.disp_h = c->disp_h;
	blob.flags = 0;

	VkShaderModuleCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(blob),
		.pCode = (const uint32_t *)&blob,
	};
	VkResult vr = c->vkCreateShaderModule(vk_dev, &sci, NULL, &c->ctx_mod);
	if (vr != VK_SUCCESS) {
		fg_log("DFG4CT1 rejected by Vulkan layer (VkResult=%d); falling back to _orig.dll", vr);
		destroy_our_fg_ctx(c);
		return 0;
	}

	/* Create tag_buf + dummy 6-binding descriptor set */
	VkBufferCreateInfo bi = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 256,
		.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	if (c->vkCreateBuffer(vk_dev, &bi, NULL, &c->tag_buf) != VK_SUCCESS)
		goto fail;
	VkMemoryRequirements mr;
	c->vkGetBufferMemoryRequirements(vk_dev, c->tag_buf, &mr);
	VkPhysicalDeviceMemoryProperties mp;
	c->vkGetPhysicalDeviceMemoryProperties(vk_phys, &mp);
	uint32_t mt = 0;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		if (mr.memoryTypeBits & (1u << i)) {
			mt = i;
			break;
		}
	}
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = mr.size,
		.memoryTypeIndex = mt,
	};
	if (c->vkAllocateMemory(vk_dev, &ai, NULL, &c->tag_mem) != VK_SUCCESS ||
	    c->vkBindBufferMemory(vk_dev, c->tag_buf, c->tag_mem, 0) != VK_SUCCESS)
		goto fail;

	VkDescriptorSetLayoutBinding lb[FSR4_BIND_COUNT] = {
		{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	};
	VkDescriptorSetLayoutCreateInfo dlci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = FSR4_BIND_COUNT,
		.pBindings = lb,
	};
	VkDescriptorPoolSize ps[3] = {
		{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4},
		{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
	};
	VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 3,
		.pPoolSizes = ps,
	};
	if (c->vkCreateDescriptorSetLayout(vk_dev, &dlci, NULL, &c->bind_dsl) != VK_SUCCESS ||
	    c->vkCreateDescriptorPool(vk_dev, &dpci, NULL, &c->bind_pool) != VK_SUCCESS)
		goto fail;
	VkDescriptorSetAllocateInfo dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = c->bind_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &c->bind_dsl,
	};
	if (c->vkAllocateDescriptorSets(vk_dev, &dsai, &c->bind_set) != VK_SUCCESS)
		goto fail;

	fg_log("Hexagon NPU Frame Generation active: disp=%ux%u flags=0x%x fmt=%u",
	       c->disp_w, c->disp_h, c->ffx_flags, fg->backBufferFormat);
	*out_ctx = c;
	return 1;

fail:
	destroy_our_fg_ctx(c);
	return 0;
}

static int resolve_fg_res(struct denial_fg_ctx *c, const FfxApiResource *res,
			  VkImageView *out_view, VkImageLayout *out_layout, VkFormat *out_fmt)
{
	if (!res || !res->resource)
		return 0;
	UINT64 vk_img_u64 = 0, buf_off = 0;
	VkFormat fmt = VK_FORMAT_UNDEFINED;
	if (FAILED(c->interop->lpVtbl->GetVulkanResourceInfo1(c->interop, res->resource,
							      &vk_img_u64, &buf_off, &fmt)) || !vk_img_u64)
		return 0;
	VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
	c->interop->lpVtbl->GetVulkanImageLayout(c->interop, res->resource,
						 ffx_state_to_d3d12(res->state), &layout);
	VkImageView view = fg_get_cached_view(c, (VkImage)(uintptr_t)vk_img_u64, fmt);
	if (!view)
		return 0;
	*out_view = view;
	*out_layout = layout;
	if (out_fmt)
		*out_fmt = fmt;
	return 1;
}

static uint32_t translate_transfer_fn(uint32_t ffx_tf)
{
	switch (ffx_tf) {
	case FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ:    return 0; /* PQ */
	case FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SCRGB: return 1; /* linear/scRGB */
	case FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB:
	default:                                         return 2; /* sRGB UNORM */
	}
}

static ffxReturnCode_t dispatch_npu_fg(struct denial_fg_ctx *c, const ffxDispatchDescFrameGeneration *d)
{
	if (!d || !d->commandList)
		return FFX_API_RETURN_ERROR_PARAMETER;
	if (d->numGeneratedFrames == 0)
		return FFX_API_RETURN_OK;
	if (!d->presentColor.resource || !d->outputs[0].resource) {
		fg_log("dispatch missing presentColor=%p or outputs[0]=%p",
		       d->presentColor.resource, d->outputs[0].resource);
		return FFX_API_RETURN_ERROR_PARAMETER;
	}

	EnterCriticalSection(&c->ctx_cs);

	VkImageView v_in = VK_NULL_HANDLE, v_out = VK_NULL_HANDLE;
	VkImageLayout l_in = VK_IMAGE_LAYOUT_GENERAL, l_out = VK_IMAGE_LAYOUT_GENERAL;
	VkFormat f_in = VK_FORMAT_UNDEFINED, f_out = VK_FORMAT_UNDEFINED;

	if (!resolve_fg_res(c, &d->presentColor, &v_in, &l_in, &f_in) ||
	    !resolve_fg_res(c, &d->outputs[0], &v_out, &l_out, &f_out)) {
		LeaveCriticalSection(&c->ctx_cs);
		fg_log("resolve_fg_res failed (in=%p out=%p)", d->presentColor.resource, d->outputs[0].resource);
		return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
	}

	VkCommandBuffer vk_cb = VK_NULL_HANDLE;
	if (FAILED(c->interop->lpVtbl->BeginVkCommandBufferInterop(c->interop, d->commandList, &vk_cb)) || !vk_cb) {
		LeaveCriticalSection(&c->ctx_cs);
		fg_log("BeginVkCommandBufferInterop failed on cmdList=%p", d->commandList);
		return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
	}

	/* Bind presentColor (slot 0) and outputs[0] (slot 4) + tag_buf (slot 5) */
	VkDescriptorImageInfo ii_in  = {VK_NULL_HANDLE, v_in,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii_out = {VK_NULL_HANDLE, v_out, VK_IMAGE_LAYOUT_GENERAL};
	VkDescriptorBufferInfo bi    = {c->tag_buf, 0, VK_WHOLE_SIZE};
	VkWriteDescriptorSet wr[FSR4_BIND_COUNT] = {
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  &ii_out, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL,    &bi,  NULL},
	};
	c->vkUpdateDescriptorSets(c->vk_dev, FSR4_BIND_COUNT, wr, 0, NULL);

	int do_reset = d->reset || c->pending_reset ||
		       (c->has_last_frame_id && d->frameID != c->last_frame_id + 1u);
	c->pending_reset = 0;
	c->last_frame_id = d->frameID;
	c->has_last_frame_id = 1;

	uint32_t disp_w = d->presentColor.description.width  ? d->presentColor.description.width  : c->disp_w;
	uint32_t disp_h = d->presentColor.description.height ? d->presentColor.description.height : c->disp_h;
	uint32_t rx = d->generationRect.left > 0 ? (uint32_t)d->generationRect.left : 0u;
	uint32_t ry = d->generationRect.top  > 0 ? (uint32_t)d->generationRect.top  : 0u;
	uint32_t rw = d->generationRect.width  > 0 ? (uint32_t)d->generationRect.width  : disp_w;
	uint32_t rh = d->generationRect.height > 0 ? (uint32_t)d->generationRect.height : disp_h;

	struct fg_vk_dispatch_params p;
	memset(&p, 0, sizeof(p));
	memcpy(p.magic, FG_VK_DISPATCH_MAGIC, 8);
	p.ctx_token = c->token;
	p.disp_w = disp_w;
	p.disp_h = disp_h;
	p.rect_x = rx;
	p.rect_y = ry;
	p.rect_w = rw;
	p.rect_h = rh;
	p.flags = do_reset ? FG_FLAG_RESET : 0u;
	p.transfer_fn = translate_transfer_fn(d->backbufferTransferFunction);
	p.in_layout = (uint32_t)l_in;
	p.out_layout = (uint32_t)l_out;

	c->vkCmdUpdateBuffer(vk_cb, c->tag_buf, 0, sizeof(p), &p);
	c->interop->lpVtbl->EndVkCommandBufferInterop(c->interop, d->commandList);

	uint64_t cnt = ++c->dispatch_count;
	if (cnt <= 5) {
		fg_log("dispatch #%llu: disp=%ux%u rect=%u,%u+%ux%u fmt=(%d->%d) lay=(%u->%u) tf=%u reset=%d fid=%llu",
		       (unsigned long long)cnt, disp_w, disp_h, rx, ry, rw, rh,
		       (int)f_in, (int)f_out, p.in_layout, p.out_layout,
		       p.transfer_fn, do_reset, (unsigned long long)d->frameID);
	}

	LeaveCriticalSection(&c->ctx_cs);
	return FFX_API_RETURN_OK;
}

/* Fallback callback registered with AMD SwapChain when game passes callback == NULL */
static ffxReturnCode_t denial_fg_default_callback(ffxDispatchDescFrameGeneration *params, void *pUserCtx)
{
	struct denial_fg_ctx *c = (struct denial_fg_ctx *)pUserCtx;
	if (!c || c->magic != DENIAL_FG_CTX_MAGIC)
		return FFX_API_RETURN_ERROR_PARAMETER;
	return dispatch_npu_fg(c, params);
}

static void apply_no_spinlock_pacing(ffxContext *sc_ctx)
{
	if (!orig_ffxConfigure || !sc_ctx || !*sc_ctx)
		return;
	FfxApiSwapchainFramePacingTuning tuning = {
		.safetyMarginInMs = 0.1f,
		.varianceFactor = 0.1f,
		.allowHybridSpin = true,
		.hybridSpinTime = 2,
		.allowWaitForSingleObjectOnFence = true,
	};
	ffxConfigureDescFrameGenerationSwapChainKeyValueDX12 kv = {
		.header = {FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_KEYVALUE_DX12, NULL},
		.key = FFX_API_CONFIGURE_FG_SWAPCHAIN_KEY_FRAMEPACINGTUNING,
		.u64 = 0,
		.ptr = &tuning,
	};
	ffxReturnCode_t rc = orig_ffxConfigure(sc_ctx, &kv.header);
	fg_log("applied FEX-friendly swapchain pacing (allowHybridSpin=1 allowWFSO=1) -> rc=%u", rc);
}

/* ---- Exported FidelityFX API Functions ---- */

__declspec(dllexport)
ffxReturnCode_t ffxCreateContext(ffxContext *context, ffxApiHeader *desc,
				 const ffxAllocationCallbacks *memCb)
{
	ensure_orig_loaded();
	if (!context || !desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	const ffxCreateContextDescFrameGeneration *fg = NULL;
	const ffxCreateBackendDX12Desc *be = NULL;
	int is_swapchain = 0;

	for (const ffxApiHeader *h = desc; h; h = h->pNext) {
		if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION)
			fg = (const ffxCreateContextDescFrameGeneration *)h;
		else if (h->type == FFX_API_CREATE_BACKEND_DX12_DESC)
			be = (const ffxCreateBackendDX12Desc *)h;
		else if ((h->type & 0x00ff0000u) == FFX_API_EFFECT_ID_FRAMEGENERATIONSWAPCHAIN)
			is_swapchain = 1;
	}

	fg_log("ffxCreateContext(descType=0x%llx fg=%p be=%p sc=%d)",
	       (unsigned long long)desc->type, (void *)fg, (void *)be, is_swapchain);

	if (is_swapchain) {
		if (!orig_ffxCreateContext)
			return FFX_API_RETURN_NO_PROVIDER;
		ffxReturnCode_t rc = orig_ffxCreateContext(context, desc, memCb);
		if (rc == FFX_API_RETURN_OK && *context)
			apply_no_spinlock_pacing(context);
		return rc;
	}

	if (fg && be) {
		/* Create orig context so orig_ffxConfigure wires up FrameInterpolationSwapChainDX12 */
		ffxContext orig_ctx = NULL;
		if (orig_ffxCreateContext) {
			ffxReturnCode_t orc = orig_ffxCreateContext(&orig_ctx, desc, memCb);
			if (orc != FFX_API_RETURN_OK) {
				fg_log("orig_ffxCreateContext(FG) failed (%u)", orc);
				orig_ctx = NULL;
			}
		}

		struct denial_fg_ctx *c = NULL;
		if (try_create_npu_fg_ctx(fg, be, orig_ctx, &c)) {
			EnterCriticalSection(&g_cs);
			int placed = 0;
			for (int i = 0; i < MAX_DENIAL_FG_CTXS; i++) {
				if (!g_fg_ctxs[i]) {
					g_fg_ctxs[i] = c;
					placed = 1;
					break;
				}
			}
			LeaveCriticalSection(&g_cs);
			if (placed) {
				*context = (ffxContext)c;
				return FFX_API_RETURN_OK;
			}
			destroy_our_fg_ctx(c);
		}
		if (orig_ctx) {
			*context = orig_ctx;
			return FFX_API_RETURN_OK;
		}
		return FFX_API_RETURN_NO_PROVIDER;
	}

	if (orig_ffxCreateContext)
		return orig_ffxCreateContext(context, desc, memCb);
	return FFX_API_RETURN_NO_PROVIDER;
}

__declspec(dllexport)
ffxReturnCode_t ffxDestroyContext(ffxContext *context, const ffxAllocationCallbacks *memCb)
{
	ensure_orig_loaded();
	if (!context || !*context)
		return FFX_API_RETURN_ERROR_PARAMETER;

	struct denial_fg_ctx *c = find_our_fg_ctx(*context);
	if (c) {
		EnterCriticalSection(&g_cs);
		for (int i = 0; i < MAX_DENIAL_FG_CTXS; i++)
			if (g_fg_ctxs[i] == c)
				g_fg_ctxs[i] = NULL;
		LeaveCriticalSection(&g_cs);
		ffxContext orig_ctx = c->orig_fg_ctx;
		fg_log("destroying NPU FG context (%llu dispatches)", (unsigned long long)c->dispatch_count);
		destroy_our_fg_ctx(c);
		if (orig_ctx && orig_ffxDestroyContext)
			orig_ffxDestroyContext(&orig_ctx, memCb);
		*context = NULL;
		return FFX_API_RETURN_OK;
	}

	if (orig_ffxDestroyContext)
		return orig_ffxDestroyContext(context, memCb);
	return FFX_API_RETURN_NO_PROVIDER;
}

__declspec(dllexport)
ffxReturnCode_t ffxConfigure(ffxContext *context, const ffxApiHeader *desc)
{
	ensure_orig_loaded();
	if (!desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	/* Intercept swapchain frame pacing tuning to prevent AMD busy-spinloops under FEX */
	if (desc->type == FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_KEYVALUE_DX12) {
		const ffxConfigureDescFrameGenerationSwapChainKeyValueDX12 *kv =
			(const ffxConfigureDescFrameGenerationSwapChainKeyValueDX12 *)desc;
		if (kv->key == FFX_API_CONFIGURE_FG_SWAPCHAIN_KEY_FRAMEPACINGTUNING && kv->ptr && orig_ffxConfigure) {
			FfxApiSwapchainFramePacingTuning patched =
				*(const FfxApiSwapchainFramePacingTuning *)kv->ptr;
			patched.allowHybridSpin = true;
			patched.allowWaitForSingleObjectOnFence = true;
			ffxConfigureDescFrameGenerationSwapChainKeyValueDX12 kv_copy = *kv;
			kv_copy.ptr = &patched;
			static volatile LONG g_pacing_logged = 0;
			if (InterlockedIncrement(&g_pacing_logged) == 1)
				fg_log("patched app frame pacing tuning -> allowHybridSpin=1 allowWFSO=1");
			return orig_ffxConfigure(context, &kv_copy.header);
		}
	}

	struct denial_fg_ctx *c = (context && *context) ? find_our_fg_ctx(*context) : NULL;
	if (c) {
		if (desc->type == FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION) {
			const ffxConfigureDescFrameGeneration *cfg =
				(const ffxConfigureDescFrameGeneration *)desc;
			ffxConfigureDescFrameGeneration cfg_copy = *cfg;

			if (!cfg_copy.frameGenerationEnabled) {
				EnterCriticalSection(&c->ctx_cs);
				c->pending_reset = 1;
				LeaveCriticalSection(&c->ctx_cs);
			}
			/* If the game left frameGenerationCallback NULL, install ours so
			 * FrameInterpolationSwapChainDX12 invokes our NPU path instead of AMD's GPU shaders. */
			if (!cfg_copy.frameGenerationCallback) {
				cfg_copy.frameGenerationCallback = denial_fg_default_callback;
				cfg_copy.frameGenerationCallbackUserContext = c;
			}
			const char *sync_env = getenv("DENIAL_FSR4_FG_SYNC");
			if (sync_env && strcmp(sync_env, "1") == 0)
				cfg_copy.allowAsyncWorkloads = false;

			static volatile LONG g_cfg_log = 0;
			LONG n = InterlockedIncrement(&g_cfg_log);
			if (n <= 10) {
				fg_log("ffxConfigure(FG #%ld): enabled=%d async=%d cb=%p hudless=%p rect=%d,%d+%dx%d fid=%llu",
				       n, cfg_copy.frameGenerationEnabled, cfg_copy.allowAsyncWorkloads,
				       (void *)cfg->frameGenerationCallback, cfg_copy.HUDLessColor.resource,
				       cfg_copy.generationRect.left, cfg_copy.generationRect.top,
				       cfg_copy.generationRect.width, cfg_copy.generationRect.height,
				       (unsigned long long)cfg_copy.frameID);
			}

			if (c->orig_fg_ctx && orig_ffxConfigure)
				return orig_ffxConfigure(&c->orig_fg_ctx, &cfg_copy.header);
			return FFX_API_RETURN_OK;
		}
		if (c->orig_fg_ctx && orig_ffxConfigure)
			return orig_ffxConfigure(&c->orig_fg_ctx, desc);
		return FFX_API_RETURN_OK;
	}

	if (orig_ffxConfigure)
		return orig_ffxConfigure(context, desc);
	return FFX_API_RETURN_NO_PROVIDER;
}

__declspec(dllexport)
ffxReturnCode_t ffxQuery(ffxContext *context, ffxApiHeader *desc)
{
	ensure_orig_loaded();
	if (!desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	struct denial_fg_ctx *c = (context && *context) ? find_our_fg_ctx(*context) : NULL;
	if (c) {
		for (ffxApiHeader *h = desc; h; h = h->pNext) {
			if (h->type == FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION) {
				ffxQueryGetProviderVersion *q = (ffxQueryGetProviderVersion *)h;
				q->versionId = 0xf5a3f90400020001ULL;
				q->versionName = "4.0.2-npu";
				return FFX_API_RETURN_OK;
			}
			if (h->type == FFX_API_QUERY_DESC_TYPE_FRAMEGENERATION_GPU_MEMORY_USAGE) {
				ffxQueryDescFrameGenerationGetGPUMemoryUsage *q =
					(ffxQueryDescFrameGenerationGetGPUMemoryUsage *)h;
				if (q->gpuMemoryUsageFrameGeneration) {
					uint64_t bytes = (uint64_t)c->disp_w * c->disp_h * 4u + (4ULL << 20);
					q->gpuMemoryUsageFrameGeneration->totalUsageInBytes = bytes;
					q->gpuMemoryUsageFrameGeneration->aliasableUsageInBytes = 0;
				}
				return FFX_API_RETURN_OK;
			}
		}
		if (c->orig_fg_ctx && orig_ffxQuery)
			return orig_ffxQuery(&c->orig_fg_ctx, desc);
		return FFX_API_RETURN_OK;
	}

	if (orig_ffxQuery)
		return orig_ffxQuery(context, desc);
	return FFX_API_RETURN_NO_PROVIDER;
}

__declspec(dllexport)
ffxReturnCode_t ffxDispatch(ffxContext *context, const ffxApiHeader *desc)
{
	ensure_orig_loaded();
	if (!context || !desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	struct denial_fg_ctx *c = find_our_fg_ctx(*context);
	if (!c) {
		if (orig_ffxDispatch)
			return orig_ffxDispatch(context, desc);
		return FFX_API_RETURN_NO_PROVIDER;
	}

	for (const ffxApiHeader *h = desc; h; h = h->pNext) {
		if (h->type == FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE) {
			/* Skip AMD's GPU optical flow / MV dilation prepare completely! */
			return FFX_API_RETURN_OK;
		}
		if (h->type == FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2) {
			const ffxDispatchDescFrameGenerationPrepareV2 *p2 =
				(const ffxDispatchDescFrameGenerationPrepareV2 *)h;
			if (p2->reset) {
				EnterCriticalSection(&c->ctx_cs);
				c->pending_reset = 1;
				LeaveCriticalSection(&c->ctx_cs);
			}
			/* Skip AMD's GPU optical flow / MV dilation prepare completely! */
			return FFX_API_RETURN_OK;
		}
		if (h->type == FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION) {
			return dispatch_npu_fg(c, (const ffxDispatchDescFrameGeneration *)h);
		}
	}

	if (c->orig_fg_ctx && orig_ffxDispatch)
		return orig_ffxDispatch(&c->orig_fg_ctx, desc);
	return FFX_API_RETURN_OK;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved)
{
	(void)reserved;
	if (reason == DLL_PROCESS_ATTACH) {
		g_self_mod = hinst;
		InitializeCriticalSection(&g_cs);
		DisableThreadLibraryCalls(hinst);
	} else if (reason == DLL_PROCESS_DETACH) {
		if (!reserved && g_orig_mod)
			FreeLibrary(g_orig_mod);
		if (g_orig_tmp_path[0])
			DeleteFileW(g_orig_tmp_path);
		DeleteCriticalSection(&g_cs);
	}
	return TRUE;
}
