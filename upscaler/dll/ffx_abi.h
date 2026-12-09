/* Exact FidelityFX API v2.3.0 C ABI (verified against FidelityFX_FSR.pdb)
 * and vkd3d-proton ID3D12DXVKInteropDevice1 COM interface definition.
 */
#ifndef FFX_ABI_H
#define FFX_ABI_H

#include <stdbool.h>
#include <stdint.h>
#include <windows.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

typedef void *ffxContext;
typedef uint32_t ffxReturnCode_t;

enum {
	FFX_API_RETURN_OK = 0,
	FFX_API_RETURN_ERROR = 1,
	FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE = 2,
	FFX_API_RETURN_ERROR_RUNTIME_ERROR = 3,
	FFX_API_RETURN_NO_PROVIDER = 4,
	FFX_API_RETURN_ERROR_MEMORY = 5,
	FFX_API_RETURN_ERROR_PARAMETER = 6,
	FFX_API_RETURN_PROVIDER_NO_SUPPORT_NEW_DESCTYPE = 7,
};

enum {
	FFX_API_CREATE_BACKEND_DX12_DESC                                 = 2,
	FFX_API_QUERY_DESC_TYPE_GET_VERSIONS                             = 4,
	FFX_API_DESC_TYPE_OVERRIDE_VERSION                               = 5,
	FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION                     = 6,
	FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE                         = 0x10000,
	FFX_API_DISPATCH_DESC_TYPE_UPSCALE                               = 0x10001,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE   = 0x10002,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE = 0x10003,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT              = 0x10004,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET                  = 0x10005,
	FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK          = 0x10006,
	FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE                     = 0x10007,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETGPUMEMORYUSAGE                = 0x10008,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETGPUMEMORYUSAGE_V2             = 0x10009,
	FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRESOURCEREQUIREMENTS          = 0x1000A,
};

enum {
	FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE                  = 1u << 0,
	FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS   = 1u << 1,
	FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION  = 1u << 2,
	FFX_UPSCALE_ENABLE_DEPTH_INVERTED                      = 1u << 3,
	FFX_UPSCALE_ENABLE_DEPTH_INFINITE                      = 1u << 4,
	FFX_UPSCALE_ENABLE_AUTO_EXPOSURE                       = 1u << 5,
	FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION                  = 1u << 6,
};

enum {
	FFX_API_RESOURCE_STATE_COMMON           = 1,
	FFX_API_RESOURCE_STATE_UNORDERED_ACCESS = 2,
	FFX_API_RESOURCE_STATE_COMPUTE_READ     = 4,
	FFX_API_RESOURCE_STATE_PIXEL_READ       = 8,
	FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ = 12,
	FFX_API_RESOURCE_STATE_COPY_SRC         = 16,
	FFX_API_RESOURCE_STATE_COPY_DEST        = 32,
	FFX_API_RESOURCE_STATE_GENERIC_READ     = 20,
	FFX_API_RESOURCE_STATE_INDIRECT_ARGUMENT = 64,
	FFX_API_RESOURCE_STATE_PRESENT          = 128,
	FFX_API_RESOURCE_STATE_RENDER_TARGET    = 256,
	FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT = 512,
};

typedef struct ffxApiHeader {
	uint64_t type;
	struct ffxApiHeader *pNext;
} ffxApiHeader;

typedef struct ffxAllocationCallbacks {
	void *pUserData;
	void *(*alloc)(void *pUserData, uint64_t size);
	void (*dealloc)(void *pUserData, void *pMem);
} ffxAllocationCallbacks;

typedef struct FfxApiDimensions2D {
	uint32_t width;
	uint32_t height;
} FfxApiDimensions2D;

typedef struct FfxApiFloatCoords2D {
	float x;
	float y;
} FfxApiFloatCoords2D;

typedef struct FfxApiResourceDescription {
	uint32_t type;
	uint32_t format;
	uint32_t width;
	uint32_t height;
	uint32_t depth;
	uint32_t mipCount;
	uint32_t flags;
	uint32_t usage;
} FfxApiResourceDescription;

typedef struct FfxApiResource {
	void *resource; /* ID3D12Resource* */
	FfxApiResourceDescription description;
	uint32_t state;
	uint32_t _pad;
} FfxApiResource;

typedef struct ffxCreateBackendDX12Desc {
	ffxApiHeader header;
	void *device; /* ID3D12Device* */
} ffxCreateBackendDX12Desc;

typedef struct ffxCreateContextDescUpscale {
	ffxApiHeader header;
	uint32_t flags;
	FfxApiDimensions2D maxRenderSize;
	FfxApiDimensions2D maxUpscaleSize;
	void *fpMessage;
} ffxCreateContextDescUpscale;

typedef struct ffxDispatchDescUpscale {
	ffxApiHeader header;
	void *commandList; /* ID3D12GraphicsCommandList* */
	FfxApiResource color;
	FfxApiResource depth;
	FfxApiResource motionVectors;
	FfxApiResource exposure;
	FfxApiResource reactive;
	FfxApiResource transparencyAndComposition;
	FfxApiResource output;
	FfxApiFloatCoords2D jitterOffset;
	FfxApiFloatCoords2D motionVectorScale;
	FfxApiDimensions2D renderSize;
	FfxApiDimensions2D upscaleSize;
	bool enableSharpening;
	float sharpness;
	float frameTimeDelta;
	float preExposure;
	bool reset;
	float cameraNear;
	float cameraFar;
	float cameraFovAngleVertical;
	float viewSpaceToMetersFactor;
	uint32_t flags;
} ffxDispatchDescUpscale;

typedef struct ffxQueryGetProviderVersion {
	ffxApiHeader header;
	uint64_t versionId;
	const char *versionName;
} ffxQueryGetProviderVersion;

typedef struct ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode {
	ffxApiHeader header;
	uint32_t qualityMode;
	uint32_t _pad;
	float *pOutUpscaleRatio;
} ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode;

typedef struct ffxQueryDescUpscaleGetRenderResolutionFromQualityMode {
	ffxApiHeader header;
	uint32_t displayWidth;
	uint32_t displayHeight;
	uint32_t qualityMode;
	uint32_t _pad;
	uint32_t *pOutRenderWidth;
	uint32_t *pOutRenderHeight;
} ffxQueryDescUpscaleGetRenderResolutionFromQualityMode;

typedef struct ffxQueryDescUpscaleGetResourceRequirements {
	ffxApiHeader header;
	uint64_t required_resources;
	uint64_t optional_resources;
} ffxQueryDescUpscaleGetResourceRequirements;

typedef struct FfxApiEffectMemoryUsage {
	uint64_t totalUsageInBytes;
	uint64_t aliasableUsageInBytes;
} FfxApiEffectMemoryUsage;

typedef struct ffxQueryDescUpscaleGetGPUMemoryUsage {
	ffxApiHeader header;
	FfxApiEffectMemoryUsage *gpuMemoryUsageUpscaler;
} ffxQueryDescUpscaleGetGPUMemoryUsage;

typedef struct ffxQueryDescUpscaleGetGPUMemoryUsageV2 {
	ffxApiHeader header;
	void *device;
	FfxApiDimensions2D maxRenderSize;
	FfxApiDimensions2D maxUpscaleSize;
	uint32_t flags;
	uint32_t _pad;
	FfxApiEffectMemoryUsage *gpuMemoryUsageUpscaler;
} ffxQueryDescUpscaleGetGPUMemoryUsageV2;

/* Compile-time layout assertions against FidelityFX_FSR.pdb */
_Static_assert(sizeof(ffxApiHeader) == 16, "ffxApiHeader size");
_Static_assert(sizeof(FfxApiResourceDescription) == 32, "FfxApiResourceDescription size");
_Static_assert(sizeof(FfxApiResource) == 48, "FfxApiResource size");
_Static_assert(sizeof(ffxCreateContextDescUpscale) == 48, "ffxCreateContextDescUpscale size");
_Static_assert(sizeof(ffxDispatchDescUpscale) == 432, "ffxDispatchDescUpscale size");

/* ---- vkd3d-proton ID3D12DXVKInteropDevice1 COM C vtable ---- */

static const GUID IID_ID3D12DXVKInteropDevice1_local = {
	0x902d8115, 0x59eb, 0x4406, {0x95, 0x18, 0xfe, 0x00, 0xf9, 0x91, 0xee, 0x65}
};

typedef struct ID3D12DXVKInteropDevice1Vtbl ID3D12DXVKInteropDevice1Vtbl;
typedef struct ID3D12DXVKInteropDevice1 {
	const ID3D12DXVKInteropDevice1Vtbl *lpVtbl;
} ID3D12DXVKInteropDevice1;

struct ID3D12DXVKInteropDevice1Vtbl {
	/* IUnknown */
	HRESULT (STDMETHODCALLTYPE *QueryInterface)(ID3D12DXVKInteropDevice1 *, REFIID, void **);
	ULONG   (STDMETHODCALLTYPE *AddRef)(ID3D12DXVKInteropDevice1 *);
	ULONG   (STDMETHODCALLTYPE *Release)(ID3D12DXVKInteropDevice1 *);
	/* ID3D12DXVKInteropDevice */
	HRESULT (STDMETHODCALLTYPE *GetDXGIAdapter)(ID3D12DXVKInteropDevice1 *, REFIID, void **);
	HRESULT (STDMETHODCALLTYPE *GetInstanceExtensions)(ID3D12DXVKInteropDevice1 *, UINT *, const char **);
	HRESULT (STDMETHODCALLTYPE *GetDeviceExtensions)(ID3D12DXVKInteropDevice1 *, UINT *, const char **);
	HRESULT (STDMETHODCALLTYPE *GetDeviceFeatures)(ID3D12DXVKInteropDevice1 *, const void **);
	HRESULT (STDMETHODCALLTYPE *GetVulkanHandles)(ID3D12DXVKInteropDevice1 *, VkInstance *, VkPhysicalDevice *, VkDevice *);
	HRESULT (STDMETHODCALLTYPE *GetVulkanQueueInfo)(ID3D12DXVKInteropDevice1 *, void *, VkQueue *, UINT32 *);
	void    (STDMETHODCALLTYPE *GetVulkanImageLayout)(ID3D12DXVKInteropDevice1 *, void *, UINT, VkImageLayout *);
	HRESULT (STDMETHODCALLTYPE *GetVulkanResourceInfo)(ID3D12DXVKInteropDevice1 *, void *, UINT64 *, UINT64 *);
	HRESULT (STDMETHODCALLTYPE *LockCommandQueue)(ID3D12DXVKInteropDevice1 *, void *);
	HRESULT (STDMETHODCALLTYPE *UnlockCommandQueue)(ID3D12DXVKInteropDevice1 *, void *);
	/* ID3D12DXVKInteropDevice1 */
	HRESULT (STDMETHODCALLTYPE *GetVulkanResourceInfo1)(ID3D12DXVKInteropDevice1 *, void *, UINT64 *, UINT64 *, VkFormat *);
	HRESULT (STDMETHODCALLTYPE *CreateInteropCommandQueue)(ID3D12DXVKInteropDevice1 *, const void *, UINT32, void **);
	HRESULT (STDMETHODCALLTYPE *CreateInteropCommandAllocator)(ID3D12DXVKInteropDevice1 *, UINT, UINT32, void **);
	HRESULT (STDMETHODCALLTYPE *BeginVkCommandBufferInterop)(ID3D12DXVKInteropDevice1 *, void *, VkCommandBuffer *);
	HRESULT (STDMETHODCALLTYPE *EndVkCommandBufferInterop)(ID3D12DXVKInteropDevice1 *, void *);
};

/* Minimal IUnknown vtable for QueryInterface on ID3D12Device */
typedef struct MiniUnknownVtbl {
	HRESULT (STDMETHODCALLTYPE *QueryInterface)(void *, REFIID, void **);
	ULONG   (STDMETHODCALLTYPE *AddRef)(void *);
	ULONG   (STDMETHODCALLTYPE *Release)(void *);
} MiniUnknownVtbl;

typedef struct MiniUnknown {
	const MiniUnknownVtbl *lpVtbl;
} MiniUnknown;

#endif /* FFX_ABI_H */
