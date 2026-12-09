/* End-to-end test for libVkLayer_denial_fsr4.so + fsr4-npud.
 *
 * Records [FSR4 dispatch -> copy output image to staging] into ONE single
 * VkCommandBuffer and submits via vkQueueSubmit2, proving the layer splits
 * the CB, runs exposure+prepass on GPU, runs the 38-conv INT8 U-Net on the
 * Hexagon NPU via timeline semaphore, runs final(+rcas) on GPU, and routes
 * post-dispatch vkCmdCopyImageToBuffer into seg1 seamlessly.
 *
 * Usage:
 *   VK_LAYER_PATH=... VK_INSTANCE_LAYERS=VK_LAYER_DENIAL_fsr4 \
 *     layer-test WEIGHTS.bin FRAME_DIR [RUNS] [SHARP]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "fsr4-npu-proto.h"
#include "fsr4_vk_ctl.h"

#define W 1920
#define H 1080

static void vk_ok(VkResult r, const char *what)
{
	if (r != VK_SUCCESS) {
		fprintf(stderr, "layer-test: %s failed (%d)\n", what, r);
		exit(1);
	}
}

static double now_ms(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static void *slurp(const char *path, size_t *sz)
{
	FILE *f = fopen(path, "rb");
	if (!f) {
		perror(path);
		exit(1);
	}
	fseek(f, 0, SEEK_END);
	*sz = (size_t)ftell(f);
	fseek(f, 0, SEEK_SET);
	void *p = malloc(*sz ? *sz : 1);
	if (!p || fread(p, 1, *sz, f) != *sz) {
		perror(path);
		exit(1);
	}
	fclose(f);
	return p;
}

static float h2f(uint16_t h)
{
	uint32_t s = (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
	float v = e == 0 ? m * (1.0f / 16777216.0f) : e == 31 ? (m ? NAN : INFINITY) : ldexpf(1024 + m, (int)e - 25);
	return s ? -v : v;
}

static uint32_t find_mt(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want)
{
	VkPhysicalDeviceMemoryProperties mp;
	vkGetPhysicalDeviceMemoryProperties(phys, &mp);
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
			return i;
	fprintf(stderr, "layer-test: no mem type\n");
	exit(1);
}

struct img {
	VkImage image;
	VkDeviceMemory mem;
	VkImageView view;
};

static struct img mk_img(VkPhysicalDevice phys, VkDevice dev, VkFormat fmt, VkImageUsageFlags usage)
{
	struct img im = {0};
	VkImageCreateInfo ii = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = fmt,
		.extent = {W, H, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	vk_ok(vkCreateImage(dev, &ii, NULL, &im.image), "vkCreateImage");
	VkMemoryRequirements mr;
	vkGetImageMemoryRequirements(dev, im.image, &mr);
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = mr.size,
		.memoryTypeIndex = find_mt(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
	};
	vk_ok(vkAllocateMemory(dev, &ai, NULL, &im.mem), "vkAllocateMemory");
	vk_ok(vkBindImageMemory(dev, im.image, im.mem, 0), "vkBindImageMemory");
	VkImageViewCreateInfo vi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = im.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = fmt,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vk_ok(vkCreateImageView(dev, &vi, NULL, &im.view), "vkCreateImageView");
	return im;
}

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: layer-test WEIGHTS.bin FRAME_DIR [RUNS] [SHARP]\n");
		return 2;
	}
	const char *wpath = argv[1];
	const char *fdir = argv[2];
	int runs = argc > 3 ? atoi(argv[3]) : 10;
	int sharp = argc > 4 ? atoi(argv[4]) : 0;

	VkApplicationInfo app = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = "layer-test",
		.apiVersion = VK_API_VERSION_1_3,
	};
	VkInstanceCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo = &app,
	};
	VkInstance inst;
	vk_ok(vkCreateInstance(&ici, NULL, &inst), "vkCreateInstance");

	uint32_t ndev = 1;
	VkPhysicalDevice phys;
	VkResult r = vkEnumeratePhysicalDevices(inst, &ndev, &phys);
	if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !ndev) {
		fprintf(stderr, "no Vulkan GPU\n");
		return 1;
	}
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(phys, &props);
	printf("GPU: %s\n", props.deviceName);

	/* Intentionally create a minimal VkDevice (synchronization2 only) to verify
	 * our layer automatically enables dmabuf, shaderFloat16, timelineSemaphore,
	 * and shaderStorageImageWriteWithoutFormat! */
	float prio = 1.0f;
	VkDeviceQueueCreateInfo qi = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceVulkan13Features f13 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.synchronization2 = VK_TRUE,
	};
	VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &f13,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qi,
	};
	VkDevice dev;
	vk_ok(vkCreateDevice(phys, &dci, NULL, &dev), "vkCreateDevice");

	VkQueue queue;
	vkGetDeviceQueue(dev, 0, 0, &queue);

	VkCommandPoolCreateInfo pci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool pool;
	vk_ok(vkCreateCommandPool(dev, &pci, NULL, &pool), "vkCreateCommandPool");

	VkCommandBuffer cmd;
	VkCommandBufferAllocateInfo cai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	vk_ok(vkAllocateCommandBuffers(dev, &cai, &cmd), "vkAllocateCommandBuffers");

	VkFence fence;
	VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	vk_ok(vkCreateFence(dev, &fi, NULL, &fence), "vkCreateFence");

	/* Load test data */
	size_t wsz, csz, dsz, msz, cbsz, exsz;
	char pbuf[512];
	void *weights = slurp(wpath, &wsz);
	snprintf(pbuf, sizeof(pbuf), "%s/color.bin", fdir); void *color_data = slurp(pbuf, &csz);
	snprintf(pbuf, sizeof(pbuf), "%s/depth.bin", fdir); void *depth_data = slurp(pbuf, &dsz);
	snprintf(pbuf, sizeof(pbuf), "%s/mv.bin", fdir);    void *mv_data = slurp(pbuf, &msz);
	snprintf(pbuf, sizeof(pbuf), "%s/cb_pre.bin", fdir); float *cb_data = slurp(pbuf, &cbsz);
	snprintf(pbuf, sizeof(pbuf), "%s/exposure.bin", fdir); float *ex_data = slurp(pbuf, &exsz);

	/* 1) Create FSR4 context via DFSR4CT1 vkCreateShaderModule */
	struct fsr4_vk_create_blob *blob = calloc(1, sizeof(*blob));
	memcpy(blob->magic, FSR4_VK_CREATE_MAGIC, 8);
	blob->ctx_token = 0x123456789abcdef0ULL;
	blob->out_w = W;
	blob->out_h = H;
	blob->flags = FSR4_FLAG_DEPTH_INVERTED | FSR4_FLAG_AUTO_EXPOSURE | (sharp ? FSR4_FLAG_ENABLE_SHARPENING : 0);
	blob->weights_len = (uint32_t)wsz;
	blob->init_expo[0] = ex_data[0];
	blob->init_expo[1] = ex_data[1];
	memcpy(blob->weights, weights, wsz);

	VkShaderModuleCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(*blob),
		.pCode = (const uint32_t *)blob,
	};
	VkShaderModule ctx_mod = VK_NULL_HANDLE;
	vk_ok(vkCreateShaderModule(dev, &sci, NULL, &ctx_mod), "vkCreateShaderModule(DFSR4CT1)");
	free(blob);
	printf("DFSR4CT1 context created ok\n");

	/* Create game images + staging + dummy bind descriptor set + tag_buf */
	struct img im_color = mk_img(phys, dev, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_USAGE_SAMPLED_BIT);
	struct img im_depth = mk_img(phys, dev, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
	struct img im_mv    = mk_img(phys, dev, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);
	struct img im_out   = mk_img(phys, dev, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);

	VkBuffer staging, tag_buf;
	VkDeviceMemory staging_mem, tag_mem;
	void *staging_map;
	{
		VkBufferCreateInfo bi = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = (VkDeviceSize)W * H * 8,
			.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		};
		vk_ok(vkCreateBuffer(dev, &bi, NULL, &staging), "staging buf");
		VkMemoryRequirements mr;
		vkGetBufferMemoryRequirements(dev, staging, &mr);
		VkMemoryAllocateInfo ai = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.allocationSize = mr.size,
			.memoryTypeIndex = find_mt(phys, mr.memoryTypeBits,
						   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
		};
		vk_ok(vkAllocateMemory(dev, &ai, NULL, &staging_mem), "staging mem");
		vk_ok(vkBindBufferMemory(dev, staging, staging_mem, 0), "staging bind");
		vk_ok(vkMapMemory(dev, staging_mem, 0, bi.size, 0, &staging_map), "staging map");

		bi.size = 256;
		bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		vk_ok(vkCreateBuffer(dev, &bi, NULL, &tag_buf), "tag buf");
		vkGetBufferMemoryRequirements(dev, tag_buf, &mr);
		ai.allocationSize = mr.size;
		ai.memoryTypeIndex = find_mt(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
		vk_ok(vkAllocateMemory(dev, &ai, NULL, &tag_mem), "tag mem");
		vk_ok(vkBindBufferMemory(dev, tag_buf, tag_mem, 0), "tag bind");
	}

	/* Upload color, depth, mv and transition to SHADER_READ_ONLY_OPTIMAL, output to GENERAL */
	struct { struct img *im; void *data; size_t sz; VkImageLayout final_l; } uploads[4] = {
		{&im_color, color_data, csz, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
		{&im_depth, depth_data, dsz, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
		{&im_mv,    mv_data,    msz, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
		{&im_out,   NULL,       0,   VK_IMAGE_LAYOUT_GENERAL},
	};
	for (int u = 0; u < 4; u++) {
		if (uploads[u].data)
			memcpy(staging_map, uploads[u].data, uploads[u].sz);
		VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		vk_ok(vkBeginCommandBuffer(cmd, &bi), "begin upload");
		VkImageMemoryBarrier ib = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = uploads[u].data ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : uploads[u].final_l,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = uploads[u].im->image,
			.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
				     0, 0, NULL, 0, NULL, 1, &ib);
		if (uploads[u].data) {
			VkBufferImageCopy reg = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
			vkCmdCopyBufferToImage(cmd, staging, uploads[u].im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
			ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			ib.newLayout = uploads[u].final_l;
			ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			ib.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
			vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
					     0, 0, NULL, 0, NULL, 1, &ib);
		}
		vk_ok(vkEndCommandBuffer(cmd), "end upload");
		VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
		vk_ok(vkQueueSubmit(queue, 1, &si, fence), "submit upload");
		vk_ok(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait upload");
		vk_ok(vkResetFences(dev, 1, &fence), "reset upload");
	}

	/* Dummy descriptor set for DFSR4 frame binding */
	VkDescriptorSetLayoutBinding lb[6] = {
		{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	};
	VkDescriptorSetLayout dsl;
	VkDescriptorSetLayoutCreateInfo dlci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = lb};
	vk_ok(vkCreateDescriptorSetLayout(dev, &dlci, NULL, &dsl), "dsl");
	VkDescriptorPoolSize ps[3] = {
		{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4},
		{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
	};
	VkDescriptorPool dpool;
	VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 3, .pPoolSizes = ps};
	vk_ok(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool), "dpool");
	VkDescriptorSet dset;
	VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl};
	vk_ok(vkAllocateDescriptorSets(dev, &dsai, &dset), "dset");

	VkDescriptorImageInfo ii0 = {VK_NULL_HANDLE, im_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii1 = {VK_NULL_HANDLE, im_depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii2 = {VK_NULL_HANDLE, im_mv.view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii3 = {VK_NULL_HANDLE, im_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii4 = {VK_NULL_HANDLE, im_out.view,   VK_IMAGE_LAYOUT_GENERAL};
	VkDescriptorBufferInfo bi5 = {tag_buf, 0, 256};
	VkWriteDescriptorSet wr[6] = {
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii0, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii1, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dset, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii2, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dset, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii3, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dset, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii4, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dset, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi5, NULL},
	};
	vkUpdateDescriptorSets(dev, 6, wr, 0, NULL);

	/* Run `runs` full frames through ONE single VkCommandBuffer + vkQueueSubmit2! */
	double sum_ms = 0.0, best_ms = 1e9;
	for (int r_i = 0; r_i < runs; r_i++) {
		struct fsr4_vk_dispatch_params dp;
		memset(&dp, 0, sizeof(dp));
		memcpy(dp.magic, FSR4_VK_DISPATCH_MAGIC, 8);
		dp.ctx_token = 0x123456789abcdef0ULL;
		memcpy(dp.cb, cb_data, 28 * 4);
		dp.cb[24] = 0.8f; /* sharpness if enabled */
		dp.flags = (r_i == 0) ? FSR4_FLAG_RESET : 0;
		dp.color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.mv_layout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.expo_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.output_layout = VK_IMAGE_LAYOUT_GENERAL;

		double t0 = now_ms();
		VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		vk_ok(vkBeginCommandBuffer(cmd, &bi), "begin frame");
		/* Trigger FSR4 split right inside the command buffer */
		vkCmdUpdateBuffer(cmd, tag_buf, 0, sizeof(dp), &dp);
		/* On the last run, record a post-FSR4 command (copy output to staging) to prove
		 * commands after DFSR4DSP route cleanly into seg1 after NPU + final! */
		if (r_i == runs - 1) {
			VkBufferImageCopy reg = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
			vkCmdCopyImageToBuffer(cmd, im_out.image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &reg);
		}
		vk_ok(vkEndCommandBuffer(cmd), "end frame");

		VkCommandBufferSubmitInfo cbsi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
		VkSubmitInfo2 s2 = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.commandBufferInfoCount = 1,
			.pCommandBufferInfos = &cbsi,
		};
		vk_ok(vkQueueSubmit2(queue, 1, &s2, fence), "vkQueueSubmit2");
		vk_ok(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait frame");
		vk_ok(vkResetFences(dev, 1, &fence), "reset frame");
		double dt = now_ms() - t0;
		if (r_i > 0 || runs == 1) {
			sum_ms += dt;
			if (dt < best_ms) best_ms = dt;
		}
	}
	int counted = runs > 1 ? runs - 1 : 1;
	printf("Full split frame (GPU prepass + NPU + GPU final%s): mean %.2f ms, best %.2f ms\n",
	       sharp ? " + RCAS" : "", sum_ms / counted, best_ms);

	/* Inspect downloaded output image from seg1! */
	const uint16_t *out16 = staging_map;
	double rsum = 0, gsum = 0, bsum = 0;
	int nans = 0, nonzero = 0;
	for (size_t i = 0; i < (size_t)W * H; i++) {
		float rv = h2f(out16[i * 4 + 0]);
		float gv = h2f(out16[i * 4 + 1]);
		float bv = h2f(out16[i * 4 + 2]);
		if (isnan(rv) || isnan(gv) || isnan(bv) || isinf(rv) || isinf(gv) || isinf(bv)) {
			nans++;
		} else {
			rsum += rv; gsum += gv; bsum += bv;
			if (rv > 1e-4f || gv > 1e-4f || bv > 1e-4f) nonzero++;
		}
	}
	printf("Output image (seg1 readback): nonzero=%d/%d, nans=%d, mean RGB=(%.4f, %.4f, %.4f)\n",
	       nonzero, W * H, nans, rsum / (W * H), gsum / (W * H), bsum / (W * H));

	vkDestroyShaderModule(dev, ctx_mod, NULL);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
	return (nans == 0 && nonzero > W * H / 2) ? 0 : 1;
}
