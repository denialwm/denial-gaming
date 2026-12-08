// Vulkan side of fsr4-npu's frame mode: the FSR 4 prepass and final pass as
// compute shaders (fsr4/shaders), on the frame's images, sharing the network's
// input and output with the NPU as dma-bufs.
#pragma once
#include <stddef.h>

enum gpu_image { G_COLOR, G_DEPTH, G_MV, G_HISTORY, G_RECURRENT, G_HR, G_COUNT };

// shaders: directory with prepass.spv and final.spv. data: one frame's
// inputs as fsr4/tools/frame_data.py writes them. tensor_fd and head_fd:
// dma-bufs for the int8 960x540x16 tensor and the int16 960x540x32 head.
void gpu_init(const char *shaders, const char *data, int tensor_fd, size_t tensor_size, int head_fd,
	      size_t head_size);
// Loads DATA/file into an image (raw texels).
void gpu_upload(enum gpu_image which, const char *file);
// Copies an image's raw texels out; returns their size.
size_t gpu_download(enum gpu_image which, void *out);
// Run one pass and wait for it; return the wall time in seconds.
double gpu_prepass(void);
double gpu_final(void);
