/* Exact FidelityFX 4.0.2 Frame Generation & SwapChain DX12 C ABI
 * (verified against official FidelityFX SDK headers: ffx_framegeneration.h,
 * ffx_framegeneration_api_types.h, ffx_api_framegeneration_dx12.h, ffx_api_types.h).
 */
#ifndef FFX_FG_ABI_H
#define FFX_FG_ABI_H

#include "ffx_abi.h"

enum {
	FFX_API_EFFECT_ID_FRAMEGENERATION          = 0x00020000u,
	FFX_API_EFFECT_ID_FRAMEGENERATIONSWAPCHAIN = 0x00030000u,

	FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION               = 0x00020001u,
	FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION                    = 0x00020002u,
	FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION                     = 0x00020003u,
	FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE             = 0x00020004u,
	FFX_API_CALLBACK_DESC_TYPE_FRAMEGENERATION_PRESENT             = 0x00020005u,
	FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION_KEYVALUE           = 0x00020006u,
	FFX_API_QUERY_DESC_TYPE_FRAMEGENERATION_GPU_MEMORY_USAGE       = 0x00020007u,
	FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION_REGISTERDISTORTION = 0x00020008u,
	FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_HUDLESS       = 0x00020009u,
	FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_CAMERAINFO  = 0x0002000au,
	FFX_API_QUERY_DESC_TYPE_FRAMEGENERATION_GPU_MEMORY_USAGE_V2    = 0x0002000bu,
	FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2          = 0x0002000cu,
	FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION       = 0x0002000eu,

	FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WRAP_DX12     = 0x00030001u,
	FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_REGISTERUI_DX12    = 0x00030002u,
	FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_INTERP_CMDLIST_DX12    = 0x00030003u,
	FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_INTERP_TEXTURE_DX12    = 0x00030004u,
	FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_NEW_DX12      = 0x00030005u,
	FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_FOR_HWND_DX12 = 0x00030006u,
	FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WAIT_PRESENTS_DX12  = 0x00030007u,
	FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_KEYVALUE_DX12      = 0x00030008u,
	FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_GPU_MEMORY_DX12        = 0x00030009u,
	FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_GPU_MEMORY_DX12_V2     = 0x0003000au,
};

enum {
	FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB  = 0,
	FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ    = 1,
	FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SCRGB = 2,
};

enum {
	FFX_API_CONFIGURE_FG_SWAPCHAIN_KEY_WAITCALLBACK      = 0,
	FFX_API_CONFIGURE_FG_SWAPCHAIN_KEY_FRAMEPACINGTUNING = 2,
};

typedef struct FfxApiRect2D {
	int32_t left;
	int32_t top;
	int32_t width;
	int32_t height;
} FfxApiRect2D;

typedef struct FfxApiSwapchainFramePacingTuning {
	float    safetyMarginInMs;
	float    varianceFactor;
	bool     allowHybridSpin;
	uint32_t hybridSpinTime;
	bool     allowWaitForSingleObjectOnFence;
} FfxApiSwapchainFramePacingTuning;

typedef struct ffxCreateContextDescFrameGeneration {
	ffxApiHeader       header;
	uint32_t           flags;
	FfxApiDimensions2D displaySize;
	FfxApiDimensions2D maxRenderSize;
	uint32_t           backBufferFormat;
} ffxCreateContextDescFrameGeneration;

typedef struct ffxDispatchDescFrameGeneration {
	ffxApiHeader   header;
	void          *commandList;
	FfxApiResource presentColor;
	FfxApiResource outputs[4];
	uint32_t       numGeneratedFrames;
	bool           reset;
	uint32_t       backbufferTransferFunction;
	float          minMaxLuminance[2];
	FfxApiRect2D   generationRect;
	uint64_t       frameID;
} ffxDispatchDescFrameGeneration;

typedef ffxReturnCode_t (*FfxApiPresentCallbackFunc)(void *params, void *pUserCtx);
typedef ffxReturnCode_t (*FfxApiFrameGenerationDispatchFunc)(ffxDispatchDescFrameGeneration *params, void *pUserCtx);

typedef struct ffxConfigureDescFrameGeneration {
	ffxApiHeader                      header;
	void                             *swapChain;
	FfxApiPresentCallbackFunc         presentCallback;
	void                             *presentCallbackUserContext;
	FfxApiFrameGenerationDispatchFunc frameGenerationCallback;
	void                             *frameGenerationCallbackUserContext;
	bool                              frameGenerationEnabled;
	bool                              allowAsyncWorkloads;
	FfxApiResource                    HUDLessColor;
	uint32_t                          flags;
	bool                              onlyPresentGenerated;
	FfxApiRect2D                      generationRect;
	uint64_t                          frameID;
} ffxConfigureDescFrameGeneration;

typedef struct ffxDispatchDescFrameGenerationPrepare {
	ffxApiHeader        header;
	uint64_t            frameID;
	uint32_t            flags;
	void               *commandList;
	FfxApiDimensions2D  renderSize;
	FfxApiFloatCoords2D jitterOffset;
	FfxApiFloatCoords2D motionVectorScale;
	float               frameTimeDelta;
	bool                unused_reset;
	float               cameraNear;
	float               cameraFar;
	float               cameraFovAngleVertical;
	float               viewSpaceToMetersFactor;
	FfxApiResource      depth;
	FfxApiResource      motionVectors;
} ffxDispatchDescFrameGenerationPrepare;

typedef struct ffxDispatchDescFrameGenerationPrepareV2 {
	ffxApiHeader        header;
	uint64_t            frameID;
	uint32_t            flags;
	void               *commandList;
	FfxApiDimensions2D  renderSize;
	FfxApiFloatCoords2D jitterOffset;
	FfxApiFloatCoords2D motionVectorScale;
	float               frameTimeDelta;
	bool                reset;
	float               cameraNear;
	float               cameraFar;
	float               cameraFovAngleVertical;
	float               viewSpaceToMetersFactor;
	FfxApiResource      depth;
	FfxApiResource      motionVectors;
	float               cameraPosition[3];
	float               cameraUp[3];
	float               cameraRight[3];
	float               cameraForward[3];
} ffxDispatchDescFrameGenerationPrepareV2;

typedef struct ffxQueryDescFrameGenerationGetGPUMemoryUsage {
	ffxApiHeader             header;
	FfxApiEffectMemoryUsage *gpuMemoryUsageFrameGeneration;
} ffxQueryDescFrameGenerationGetGPUMemoryUsage;

typedef struct ffxConfigureDescFrameGenerationSwapChainKeyValueDX12 {
	ffxApiHeader header;
	uint64_t     key;
	uint64_t     u64;
	void        *ptr;
} ffxConfigureDescFrameGenerationSwapChainKeyValueDX12;

_Static_assert(sizeof(FfxApiRect2D) == 16, "FfxApiRect2D size");
_Static_assert(sizeof(FfxApiSwapchainFramePacingTuning) == 20, "FfxApiSwapchainFramePacingTuning size");
_Static_assert(sizeof(ffxCreateContextDescFrameGeneration) == 40, "ffxCreateContextDescFrameGeneration size");
_Static_assert(sizeof(ffxDispatchDescFrameGeneration) == 312, "ffxDispatchDescFrameGeneration size");
_Static_assert(sizeof(ffxConfigureDescFrameGeneration) == 144, "ffxConfigureDescFrameGeneration size");
_Static_assert(sizeof(ffxConfigureDescFrameGenerationSwapChainKeyValueDX12) == 40, "SwapChainKeyValue size");

#endif /* FFX_FG_ABI_H */
