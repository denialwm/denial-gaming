/* Drop-in amd_fidelityfx_upscaler_dx12.dll bridging D3D12 games under
 * vkd3d-proton (both denial-wine and Steam/GE-Proton) to our Linux Vulkan
 * implicit layer (libVkLayer_denial_fsr4.so) and Hexagon NPU daemon
 * (fsr4-npud).
 *
 * Falls back cleanly to amd_fidelityfx_upscaler_dx12_orig.dll whenever the
 * Vulkan layer or NPU daemon is unavailable or DENIAL_FSR4_DISABLE=1.
 */
#include "ffx_abi.h"
#include "ffx_orig_loader.h"
#include "../layer/fsr4_vk_ctl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define DENIAL_CTX_MAGIC 0x4446535234435458ULL
#define MAX_DENIAL_CTXS  32
#define VIEW_CACHE_SIZE  64
#define WEIGHTS_SIZE     131072u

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

static uint8_t g_weights[WEIGHTS_SIZE];
static uint32_t g_weights_len = 0;
static int g_weights_tried = 0;

static volatile LONG64 g_token_seq = 0x1000;

struct cached_view {
	VkImage image;
	VkFormat format;
	VkImageAspectFlags aspect;
	VkImageView view;
};

struct denial_fsr4_ctx {
	uint64_t magic;
	uint64_t token;
	uint32_t max_render_w, max_render_h;
	uint32_t max_upscale_w, max_upscale_h;
	uint32_t ffx_flags;
	uint32_t frame_index;
	float prev_pre_exposure;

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

	struct cached_view view_cache[VIEW_CACHE_SIZE];
	uint32_t view_cursor;
};

static struct denial_fsr4_ctx *g_ctxs[MAX_DENIAL_CTXS];

static void log_msg(const char *fmt, ...)
{
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	fprintf(stderr, "denial-fsr4-dll: %s\n", buf);
	OutputDebugStringA(buf);
	FILE *f = fopen("Z:\\tmp\\denial-fsr4-dll.log", "a");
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
			L"amd_fidelityfx_upscaler_dx12.dll",
			L"amd_fidelityfx_upscaler_dx12_orig.dll",
			L"up",
			g_orig_real_path, MAX_PATH,
			g_orig_tmp_path, MAX_PATH);
		if (g_orig_mod) {
			orig_ffxCreateContext  = (PFN_ffxCreateContext)GetProcAddress(g_orig_mod, "ffxCreateContext");
			orig_ffxDestroyContext = (PFN_ffxDestroyContext)GetProcAddress(g_orig_mod, "ffxDestroyContext");
			orig_ffxConfigure      = (PFN_ffxConfigure)GetProcAddress(g_orig_mod, "ffxConfigure");
			orig_ffxQuery          = (PFN_ffxQuery)GetProcAddress(g_orig_mod, "ffxQuery");
			orig_ffxDispatch       = (PFN_ffxDispatch)GetProcAddress(g_orig_mod, "ffxDispatch");
			log_msg("loaded orig upscaler DLL (%ls)", g_orig_real_path);
		}
	}
	LeaveCriticalSection(&g_cs);
}

static void ensure_weights_extracted(void)
{
	ensure_orig_loaded();
	EnterCriticalSection(&g_cs);
	if (g_weights_tried) {
		LeaveCriticalSection(&g_cs);
		return;
	}
	g_weights_tried = 1;

	/* 16-byte signature at start of FSR 4.1.1 INT8 InitializerBuffer */
	static const uint8_t sig[16] = {
		0x13, 0xb4, 0xca, 0x34, 0x82, 0x31, 0x0b, 0xad,
		0x07, 0x2c, 0x07, 0x20, 0x95, 0xa8, 0x00, 0x00
	};

	const wchar_t *path = g_orig_real_path;
	if (path[0]) {
		HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL,
				       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
		if (h != INVALID_HANDLE_VALUE) {
			LARGE_INTEGER fsz;
			if (GetFileSizeEx(h, &fsz) && fsz.QuadPart > (LONGLONG)WEIGHTS_SIZE &&
			    fsz.QuadPart < (64LL << 20)) {
				HANDLE hm = CreateFileMappingW(h, NULL, PAGE_READONLY, 0, 0, NULL);
				if (hm) {
					const uint8_t *base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
					if (base) {
						size_t lim = (size_t)fsz.QuadPart - WEIGHTS_SIZE;
						/* Fast scan aligned to 16 bytes first (PE data sections are aligned) */
						for (size_t off = 0; off <= lim; off += 16) {
							if (memcmp(base + off, sig, 16) == 0) {
								memcpy(g_weights, base + off, WEIGHTS_SIZE);
								g_weights_len = WEIGHTS_SIZE;
								log_msg("extracted 128 KB FSR 4.1.1 INT8 weights from _orig.dll @ 0x%zx", off);
								break;
							}
						}
						UnmapViewOfFile(base);
					}
					CloseHandle(hm);
				}
			}
			CloseHandle(h);
		}
	}
	if (g_weights_len == 0)
		log_msg("_orig.dll has no FSR 4.1.1 INT8 weights; layer/daemon will use local weights.bin");
	LeaveCriticalSection(&g_cs);
}

static struct denial_fsr4_ctx *find_our_ctx(ffxContext ctx_handle)
{
	if (!ctx_handle)
		return NULL;
	EnterCriticalSection(&g_cs);
	for (int i = 0; i < MAX_DENIAL_CTXS; i++) {
		if (g_ctxs[i] == (struct denial_fsr4_ctx *)ctx_handle &&
		    g_ctxs[i]->magic == DENIAL_CTX_MAGIC) {
			struct denial_fsr4_ctx *c = g_ctxs[i];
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
	case FFX_API_RESOURCE_STATE_COMMON:             return 0;
	case FFX_API_RESOURCE_STATE_UNORDERED_ACCESS:   return 0x8;
	case FFX_API_RESOURCE_STATE_COMPUTE_READ:       return 0x40;
	case FFX_API_RESOURCE_STATE_PIXEL_READ:         return 0x80;
	case FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ: return 0xC0;
	case FFX_API_RESOURCE_STATE_COPY_SRC:           return 0x800;
	case FFX_API_RESOURCE_STATE_COPY_DEST:          return 0x400;
	case FFX_API_RESOURCE_STATE_GENERIC_READ:       return 0xAC3;
	case FFX_API_RESOURCE_STATE_RENDER_TARGET:      return 0x4;
	case FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT:   return 0x10;
	default:                                        return 0x40;
	}
}

static int is_depth_vk_format(VkFormat fmt)
{
	switch (fmt) {
	case VK_FORMAT_D16_UNORM:
	case VK_FORMAT_X8_D24_UNORM_PACK32:
	case VK_FORMAT_D32_SFLOAT:
	case VK_FORMAT_D16_UNORM_S8_UINT:
	case VK_FORMAT_D24_UNORM_S8_UINT:
	case VK_FORMAT_D32_SFLOAT_S8_UINT:
		return 1;
	default:
		return 0;
	}
}

static VkImageView get_cached_view(struct denial_fsr4_ctx *c, VkImage image, VkFormat fmt, int want_depth)
{
	VkImageAspectFlags aspect = (want_depth && is_depth_vk_format(fmt))
					    ? VK_IMAGE_ASPECT_DEPTH_BIT
					    : VK_IMAGE_ASPECT_COLOR_BIT;
	for (int i = 0; i < VIEW_CACHE_SIZE; i++) {
		if (c->view_cache[i].view &&
		    c->view_cache[i].image == image &&
		    c->view_cache[i].format == fmt &&
		    c->view_cache[i].aspect == aspect) {
			return c->view_cache[i].view;
		}
	}
	VkImageViewCreateInfo vi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = fmt,
		.subresourceRange = {aspect, 0, 1, 0, 1},
	};
	VkImageView view = VK_NULL_HANDLE;
	if (c->vkCreateImageView(c->vk_dev, &vi, NULL, &view) != VK_SUCCESS)
		return VK_NULL_HANDLE;

	uint32_t slot = c->view_cursor++ % VIEW_CACHE_SIZE;
	if (c->view_cache[slot].view)
		c->vkDestroyImageView(c->vk_dev, c->view_cache[slot].view, NULL);
	c->view_cache[slot].image = image;
	c->view_cache[slot].format = fmt;
	c->view_cache[slot].aspect = aspect;
	c->view_cache[slot].view = view;
	return view;
}

static void destroy_our_ctx(struct denial_fsr4_ctx *c)
{
	if (!c)
		return;
	for (int i = 0; i < VIEW_CACHE_SIZE; i++) {
		if (c->view_cache[i].view)
			c->vkDestroyImageView(c->vk_dev, c->view_cache[i].view, NULL);
	}
	if (c->bind_pool) c->vkDestroyDescriptorPool(c->vk_dev, c->bind_pool, NULL);
	if (c->bind_dsl)  c->vkDestroyDescriptorSetLayout(c->vk_dev, c->bind_dsl, NULL);
	if (c->tag_buf)   c->vkDestroyBuffer(c->vk_dev, c->tag_buf, NULL);
	if (c->tag_mem)   c->vkFreeMemory(c->vk_dev, c->tag_mem, NULL);
	if (c->ctx_mod)   c->vkDestroyShaderModule(c->vk_dev, c->ctx_mod, NULL);
	if (c->interop)   c->interop->lpVtbl->Release(c->interop);
	c->magic = 0;
	free(c);
}

static int try_create_npu_ctx(const ffxCreateContextDescUpscale *up,
			      const ffxCreateBackendDX12Desc *be,
			      struct denial_fsr4_ctx **out_ctx)
{
	const char *dis = getenv("DENIAL_FSR4_DISABLE");
	if (dis && strcmp(dis, "1") == 0)
		return 0;
	if (!be || !be->device || !up || up->maxUpscaleSize.width < 32 || up->maxUpscaleSize.height < 32)
		return 0;

	ID3D12DXVKInteropDevice1 *interop = NULL;
	MiniUnknown *dev_unk = (MiniUnknown *)be->device;
	if (FAILED(dev_unk->lpVtbl->QueryInterface(be->device, &IID_ID3D12DXVKInteropDevice1_local, (void **)&interop)) || !interop) {
		log_msg("ID3D12DXVKInteropDevice1 not supported; falling back to _orig.dll");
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

	ensure_weights_extracted();

	struct denial_fsr4_ctx *c = calloc(1, sizeof(*c));
	if (!c) {
		interop->lpVtbl->Release(interop);
		return 0;
	}
	c->magic = DENIAL_CTX_MAGIC;
	c->token = (uint64_t)InterlockedIncrement64(&g_token_seq) ^ ((uint64_t)GetCurrentProcessId() << 32);
	c->max_render_w = up->maxRenderSize.width;
	c->max_render_h = up->maxRenderSize.height;
	c->max_upscale_w = up->maxUpscaleSize.width;
	c->max_upscale_h = up->maxUpscaleSize.height;
	c->ffx_flags = up->flags;
	c->prev_pre_exposure = 1.0f;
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
		destroy_our_ctx(c);
		return 0;
	}

	/* Build DFSR4CT1 creation blob */
	struct fsr4_vk_create_blob *blob = calloc(1, sizeof(*blob));
	if (!blob) {
		destroy_our_ctx(c);
		return 0;
	}
	memcpy(blob->magic, FSR4_VK_CREATE_MAGIC, 8);
	blob->ctx_token = c->token;
	blob->out_w = c->max_upscale_w;
	blob->out_h = c->max_upscale_h;
	uint32_t lflags = 0;
	if (up->flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED)
		lflags |= FSR4_FLAG_DEPTH_INVERTED;
	if (up->flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS)
		lflags |= FSR4_FLAG_MV_DISPLAY_RES;
	if (up->flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE)
		lflags |= FSR4_FLAG_AUTO_EXPOSURE;
	blob->flags = lflags;
	blob->weights_len = g_weights_len;
	if (g_weights_len == WEIGHTS_SIZE)
		memcpy(blob->weights, g_weights, WEIGHTS_SIZE);

	VkShaderModuleCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(*blob),
		.pCode = (const uint32_t *)blob,
	};
	VkResult vr = c->vkCreateShaderModule(vk_dev, &sci, NULL, &c->ctx_mod);
	free(blob);
	if (vr != VK_SUCCESS) {
		log_msg("DFSR4CT1 rejected by Vulkan layer (VkResult=%d); falling back to _orig.dll", vr);
		destroy_our_ctx(c);
		return 0;
	}

	/* Create tag_buf + dummy bind descriptor set */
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

	VkDescriptorSetLayoutBinding lb[6] = {
		{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	};
	VkDescriptorSetLayoutCreateInfo dlci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 6,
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

	log_msg("FSR 4 Hexagon NPU context active: maxRender=%ux%u maxUpscale=%ux%u flags=0x%x",
		c->max_render_w, c->max_render_h, c->max_upscale_w, c->max_upscale_h, c->ffx_flags);
	*out_ctx = c;
	return 1;

fail:
	destroy_our_ctx(c);
	return 0;
}

/* ---- Exported FidelityFX API Functions ---- */

__declspec(dllexport)
ffxReturnCode_t ffxCreateContext(ffxContext *context, ffxApiHeader *desc,
				 const ffxAllocationCallbacks *memCb)
{
	ensure_orig_loaded();
	if (!context || !desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	const ffxCreateContextDescUpscale *up = NULL;
	const ffxCreateBackendDX12Desc *be = NULL;
	for (const ffxApiHeader *h = desc; h; h = h->pNext) {
		if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE)
			up = (const ffxCreateContextDescUpscale *)h;
		else if (h->type == FFX_API_CREATE_BACKEND_DX12_DESC)
			be = (const ffxCreateBackendDX12Desc *)h;
	}
	log_msg("ffxCreateContext(descType=0x%llx up=%p be=%p)",
		(unsigned long long)desc->type, (void *)up, (void *)be);

	if (up && be) {
		struct denial_fsr4_ctx *c = NULL;
		if (try_create_npu_ctx(up, be, &c)) {
			EnterCriticalSection(&g_cs);
			int placed = 0;
			for (int i = 0; i < MAX_DENIAL_CTXS; i++) {
				if (!g_ctxs[i]) {
					g_ctxs[i] = c;
					placed = 1;
					break;
				}
			}
			LeaveCriticalSection(&g_cs);
			if (placed) {
				*context = (ffxContext)c;
				return FFX_API_RETURN_OK;
			}
			destroy_our_ctx(c);
		}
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

	struct denial_fsr4_ctx *c = find_our_ctx(*context);
	if (c) {
		EnterCriticalSection(&g_cs);
		for (int i = 0; i < MAX_DENIAL_CTXS; i++)
			if (g_ctxs[i] == c)
				g_ctxs[i] = NULL;
		LeaveCriticalSection(&g_cs);
		destroy_our_ctx(c);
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
	if (context && find_our_ctx(*context))
		return FFX_API_RETURN_OK;
	if (orig_ffxConfigure)
		return orig_ffxConfigure(context, desc);
	return FFX_API_RETURN_NO_PROVIDER;
}

static float get_scale_override(void)
{
	char buf[64] = {0};
	const char *env = getenv("DENIAL_FSR4_SCALE");
	if (env && env[0]) {
		snprintf(buf, sizeof(buf), "%s", env);
	} else {
		wchar_t wpaths[2][MAX_PATH];
		int npaths = 0;
		const char *home = getenv("HOME");
		if (home && home[0] == '/') {
			wchar_t whome[MAX_PATH];
			if (ffx_unix_to_wine_path(home, whome, MAX_PATH) &&
			    _snwprintf(wpaths[npaths], MAX_PATH, L"%ls\\.config\\denial-fsr4\\scale", whome) > 0)
				npaths++;
		}
		wcscpy(wpaths[npaths++], L"Z:\\tmp\\denial-fsr4-scale");
		for (int i = 0; i < npaths; i++) {
			FILE *f = _wfopen(wpaths[i], L"r");
			if (f) {
				size_t n = fread(buf, 1, sizeof(buf) - 1, f);
				buf[n] = '\0';
				fclose(f);
				if (buf[0])
					break;
			}
		}
	}
	if (!buf[0])
		return 0.0f;
	float s = (float)atof(buf);
	if (s < 1.0f || s > 3.5f)
		return 0.0f;
	return s;
}

__declspec(dllexport)
ffxReturnCode_t ffxQuery(ffxContext *context, ffxApiHeader *desc)
{
	ensure_orig_loaded();
	if (!desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	static volatile LONG g_qlog = 0;
	if (InterlockedIncrement(&g_qlog) <= 20) {
		log_msg("ffxQuery(ctx=%p type=0x%llx)",
			context ? *context : NULL, (unsigned long long)desc->type);
	}

	float scale_ov = get_scale_override();
	if (scale_ov > 0.0f) {
		for (ffxApiHeader *h = desc; h; h = h->pNext) {
			if (h->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE) {
				ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode *q =
					(ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode *)h;
				if (q->pOutUpscaleRatio)
					*q->pOutUpscaleRatio = scale_ov;
				log_msg("ffxQuery(0x10002): qualityMode=%u -> override upscaleRatio=%.2f",
					q->qualityMode, scale_ov);
				return FFX_API_RETURN_OK;
			}
			if (h->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE) {
				ffxQueryDescUpscaleGetRenderResolutionFromQualityMode *q =
					(ffxQueryDescUpscaleGetRenderResolutionFromQualityMode *)h;
				uint32_t rw = (uint32_t)((float)q->displayWidth / scale_ov + 0.5f);
				uint32_t rh = (uint32_t)((float)q->displayHeight / scale_ov + 0.5f);
				if (rw < 2) rw = 2;
				if (rh < 2) rh = 2;
				if (q->pOutRenderWidth)
					*q->pOutRenderWidth = rw;
				if (q->pOutRenderHeight)
					*q->pOutRenderHeight = rh;
				log_msg("ffxQuery(0x10003): %ux%u qualityMode=%u -> override render=%ux%u (scale=%.2f)",
					q->displayWidth, q->displayHeight, q->qualityMode, rw, rh, scale_ov);
				return FFX_API_RETURN_OK;
			}
		}
	}

	struct denial_fsr4_ctx *c = (context && *context) ? find_our_ctx(*context) : NULL;
	if (c) {
		for (ffxApiHeader *h = desc; h; h = h->pNext) {
			if (h->type == FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION) {
				ffxQueryGetProviderVersion *q = (ffxQueryGetProviderVersion *)h;
				q->versionId = 0xf5a5ca1e01001001ULL;
				q->versionName = "4.1.1-npu";
				return FFX_API_RETURN_OK;
			}
			if (h->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GETGPUMEMORYUSAGE) {
				ffxQueryDescUpscaleGetGPUMemoryUsage *q = (ffxQueryDescUpscaleGetGPUMemoryUsage *)h;
				if (q->gpuMemoryUsageUpscaler) {
					uint64_t pix = (uint64_t)c->max_upscale_w * c->max_upscale_h;
					q->gpuMemoryUsageUpscaler->totalUsageInBytes = pix * 20;
					q->gpuMemoryUsageUpscaler->aliasableUsageInBytes = 0;
				}
				return FFX_API_RETURN_OK;
			}
			if (h->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRESOURCEREQUIREMENTS) {
				ffxQueryDescUpscaleGetResourceRequirements *q = (ffxQueryDescUpscaleGetResourceRequirements *)h;
				q->required_resources = 15;
				q->optional_resources = 0;
				return FFX_API_RETURN_OK;
			}
		}
		/* Stateless queries (jitter, render res, ratio): forward with NULL context */
		if (orig_ffxQuery)
			return orig_ffxQuery(NULL, desc);
		return FFX_API_RETURN_OK;
	}

	if (orig_ffxQuery)
		return orig_ffxQuery(context, desc);
	return FFX_API_RETURN_NO_PROVIDER;
}

static int resolve_res(struct denial_fsr4_ctx *c, const FfxApiResource *res, int want_depth,
		       VkImageView *out_view, VkImageLayout *out_layout)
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
	VkImageView view = get_cached_view(c, (VkImage)(uintptr_t)vk_img_u64, fmt, want_depth);
	if (!view)
		return 0;
	*out_view = view;
	*out_layout = layout;
	return 1;
}

__declspec(dllexport)
ffxReturnCode_t ffxDispatch(ffxContext *context, const ffxApiHeader *desc)
{
	ensure_orig_loaded();
	if (!context || !desc)
		return FFX_API_RETURN_ERROR_PARAMETER;

	struct denial_fsr4_ctx *c = find_our_ctx(*context);
	if (!c) {
		if (orig_ffxDispatch)
			return orig_ffxDispatch(context, desc);
		return FFX_API_RETURN_NO_PROVIDER;
	}

	/* GenerateReactiveMask is a no-op for FSR 4.1.1 INT8 */
	if (desc->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK)
		return FFX_API_RETURN_OK;

	const ffxDispatchDescUpscale *d = NULL;
	for (const ffxApiHeader *h = desc; h; h = h->pNext) {
		if (h->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE) {
			d = (const ffxDispatchDescUpscale *)h;
			break;
		}
	}
	if (!d || !d->commandList)
		return FFX_API_RETURN_ERROR_PARAMETER;

	VkImageView v_color = VK_NULL_HANDLE, v_depth = VK_NULL_HANDLE, v_mv = VK_NULL_HANDLE;
	VkImageView v_expo = VK_NULL_HANDLE, v_out = VK_NULL_HANDLE;
	VkImageLayout l_color = VK_IMAGE_LAYOUT_GENERAL, l_depth = VK_IMAGE_LAYOUT_GENERAL;
	VkImageLayout l_mv = VK_IMAGE_LAYOUT_GENERAL, l_expo = VK_IMAGE_LAYOUT_GENERAL;
	VkImageLayout l_out = VK_IMAGE_LAYOUT_GENERAL;

	if (!resolve_res(c, &d->color, 0, &v_color, &l_color) ||
	    !resolve_res(c, &d->depth, 1, &v_depth, &l_depth) ||
	    !resolve_res(c, &d->motionVectors, 0, &v_mv, &l_mv) ||
	    !resolve_res(c, &d->output, 0, &v_out, &l_out)) {
		log_msg("ffxDispatch: failed to resolve Vulkan resource handles");
		return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
	}
	int has_game_expo = resolve_res(c, &d->exposure, 0, &v_expo, &l_expo);
	if (!has_game_expo) {
		v_expo = v_color;
		l_expo = l_color;
	}

	/* Push the 5 VkImageViews + tag_buf through winevulkan via vkUpdateDescriptorSets */
	VkDescriptorImageInfo ii0 = {VK_NULL_HANDLE, v_color, l_color};
	VkDescriptorImageInfo ii1 = {VK_NULL_HANDLE, v_depth, l_depth};
	VkDescriptorImageInfo ii2 = {VK_NULL_HANDLE, v_mv,    l_mv};
	VkDescriptorImageInfo ii3 = {VK_NULL_HANDLE, v_expo,  l_expo};
	VkDescriptorImageInfo ii4 = {VK_NULL_HANDLE, v_out,   VK_IMAGE_LAYOUT_GENERAL};
	VkDescriptorBufferInfo bi5 = {c->tag_buf, 0, 256};
	VkWriteDescriptorSet wr[6] = {
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii0, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii1, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii2, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii3, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii4, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, c->bind_set, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi5, NULL},
	};
	c->vkUpdateDescriptorSets(c->vk_dev, 6, wr, 0, NULL);

	/* Compute shader constants cb[0..6] */
	uint32_t rw = d->renderSize.width ? d->renderSize.width : c->max_render_w;
	uint32_t rh = d->renderSize.height ? d->renderSize.height : c->max_render_h;
	uint32_t ow = d->upscaleSize.width ? d->upscaleSize.width : c->max_upscale_w;
	uint32_t oh = d->upscaleSize.height ? d->upscaleSize.height : c->max_upscale_h;
	if (ow > c->max_upscale_w) ow = c->max_upscale_w;
	if (oh > c->max_upscale_h) oh = c->max_upscale_h;

	uint32_t reset = (d->reset || c->frame_index == 0) ? 1u : 0u;
	float pre_exp = (d->preExposure > 0.0f && isfinite(d->preExposure)) ? d->preExposure : 1.0f;
	float prev_pre_exp = (reset || c->prev_pre_exposure <= 0.0f) ? pre_exp : c->prev_pre_exposure;
	c->prev_pre_exposure = pre_exp;
	uint32_t fidx = c->frame_index++;

	float mv_denom_x = (c->ffx_flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) ? (float)ow : (float)rw;
	float mv_denom_y = (c->ffx_flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) ? (float)oh : (float)rh;

	struct fsr4_vk_dispatch_params dp;
	memset(&dp, 0, sizeof(dp));
	memcpy(dp.magic, FSR4_VK_DISPATCH_MAGIC, 8);
	dp.ctx_token = c->token;

	dp.cb[0] = 1.0f / (float)ow;
	dp.cb[1] = 1.0f / (float)oh;
	dp.cb[2] = (float)ow / (float)rw;
	dp.cb[3] = (float)oh / (float)rh;

	dp.cb[4] = (float)rw / (float)ow;
	dp.cb[5] = (float)rh / (float)oh;
	dp.cb[6] = d->jitterOffset.x;
	dp.cb[7] = d->jitterOffset.y;

	dp.cb[8]  = d->motionVectorScale.x / mv_denom_x;
	dp.cb[9]  = d->motionVectorScale.y / mv_denom_y;
	dp.cb[10] = (float)ow;
	dp.cb[11] = (float)oh;

	dp.cb[12] = (float)rw;
	dp.cb[13] = (float)rh;
	dp.cb[14] = 0.0f;
	dp.cb[15] = 0.0f;

	memcpy(&dp.cb[16], &ow, 4);
	memcpy(&dp.cb[17], &oh, 4);
	memcpy(&dp.cb[18], &reset, 4);
	memcpy(&dp.cb[19], &rw, 4);

	memcpy(&dp.cb[20], &rh, 4);
	dp.cb[21] = pre_exp;
	dp.cb[22] = prev_pre_exp;
	memcpy(&dp.cb[23], &fidx, 4);

	dp.cb[24] = d->sharpness;

	uint32_t dflags = 0;
	if (reset)
		dflags |= FSR4_FLAG_RESET;
	if (d->enableSharpening && d->sharpness > 0.0f)
		dflags |= FSR4_FLAG_ENABLE_SHARPENING;
	if (has_game_expo && !(c->ffx_flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE))
		dflags |= FSR4_FLAG_USE_GAME_EXPOSURE;
	dp.flags = dflags;

	dp.color_layout  = (uint32_t)l_color;
	dp.depth_layout  = (uint32_t)l_depth;
	dp.mv_layout     = (uint32_t)l_mv;
	dp.expo_layout   = (uint32_t)l_expo;
	dp.output_layout = (uint32_t)l_out;

	VkCommandBuffer vk_cmd = VK_NULL_HANDLE;
	if (FAILED(c->interop->lpVtbl->BeginVkCommandBufferInterop(c->interop, d->commandList, &vk_cmd)) || !vk_cmd) {
		log_msg("BeginVkCommandBufferInterop failed");
		return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
	}
	if (fidx == 0) {
		log_msg("first ffxDispatch: render=%ux%u upscale=%ux%u layouts=(%u,%u,%u,%u,%u) sharp=%d(%.2f) flags=0x%x",
			rw, rh, ow, oh, (unsigned)l_color, (unsigned)l_depth, (unsigned)l_mv,
			(unsigned)l_expo, (unsigned)l_out, (int)d->enableSharpening, d->sharpness, dflags);
	}
	c->vkCmdUpdateBuffer(vk_cmd, c->tag_buf, 0, sizeof(dp), &dp);
	c->interop->lpVtbl->EndVkCommandBufferInterop(c->interop, d->commandList);
	return FFX_API_RETURN_OK;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved)
{
	(void)reserved;
	if (reason == DLL_PROCESS_ATTACH) {
		g_self_mod = hinst;
		DisableThreadLibraryCalls(hinst);
		InitializeCriticalSection(&g_cs);
		log_msg("DllMain PROCESS_ATTACH");
	} else if (reason == DLL_PROCESS_DETACH) {
		if (!reserved && g_orig_mod)
			FreeLibrary(g_orig_mod);
		if (g_orig_tmp_path[0])
			DeleteFileW(g_orig_tmp_path);
		DeleteCriticalSection(&g_cs);
	}
	return TRUE;
}
