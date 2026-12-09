/* Offline multi-frame FSR 4 replay, benchmark, and PSNR validator.
 *
 * Replays real captured game frames (written by libVkLayer_denial_fsr4 with
 * DENIAL_FSR4_DUMP_DIR) directly through the live Vulkan layer + fsr4-npud
 * without launching any game. All input frames are pre-uploaded to device-local
 * Vulkan images before timing so measurements reflect pure upscaler cost.
 *
 * Usage:
 *   VK_IMPLICIT_LAYER_PATH=... fsr4-bench WEIGHTS.bin CAP_DIR \
 *     [--loops N] [--sharp 0|1] [--save-ref FILE] [--ref FILE] [--save-ppm FILE]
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
#include "fsr4_cap.h"

#define MAX_FRAMES 64

static void vk_ok(VkResult r, const char *what)
{
	if (r != VK_SUCCESS) {
		fprintf(stderr, "fsr4-bench: %s failed (%d)\n", what, r);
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
	if (!f)
		return NULL;
	fseek(f, 0, SEEK_END);
	long len = ftell(f);
	if (len < 0) {
		fclose(f);
		return NULL;
	}
	fseek(f, 0, SEEK_SET);
	void *p = malloc(len ? (size_t)len : 1);
	if (!p || (len > 0 && fread(p, 1, (size_t)len, f) != (size_t)len)) {
		free(p);
		fclose(f);
		return NULL;
	}
	fclose(f);
	*sz = (size_t)len;
	return p;
}

static float h2f(uint16_t h)
{
	uint32_t s = (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
	float v = e == 0 ? m * (1.0f / 16777216.0f) : e == 31 ? (m ? NAN : INFINITY) : ldexpf(1024 + m, (int)e - 25);
	return s ? -v : v;
}

static uint8_t lin_to_srgb_u8(float x)
{
	if (!(x > 0.0f))
		return 0;
	/* Simple Reinhard HDR -> [0,1] -> sRGB for visual inspection */
	float t = x / (1.0f + x);
	float s = t <= 0.0031308f ? 12.92f * t : 1.055f * powf(t, 1.0f / 2.4f) - 0.055f;
	int v = (int)(s * 255.0f + 0.5f);
	return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

static uint32_t find_mt(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want)
{
	VkPhysicalDeviceMemoryProperties mp;
	vkGetPhysicalDeviceMemoryProperties(phys, &mp);
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
			return i;
	fprintf(stderr, "fsr4-bench: no mem type\n");
	exit(1);
}

struct img {
	VkImage image;
	VkDeviceMemory mem;
	VkImageView view;
};

static struct img mk_img(VkPhysicalDevice phys, VkDevice dev, uint32_t w, uint32_t h,
			 VkFormat fmt, VkImageUsageFlags usage)
{
	struct img im = {0};
	VkImageCreateInfo ii = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = fmt,
		.extent = {w, h, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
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

struct cap_frame {
	struct fsr4_cap_hdr hdr;
	struct img color;
	struct img depth;
	struct img mv;
	struct img expo;
	VkDescriptorSet dset;
};

static void upload_img(VkDevice dev, VkQueue queue, VkCommandBuffer cmd, VkFence fence,
		       VkBuffer staging, void *staging_map,
		       struct img *im, uint32_t w, uint32_t h, const void *data, size_t sz,
		       VkImageLayout final_l)
{
	if (data && sz)
		memcpy(staging_map, data, sz);
	VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	vk_ok(vkBeginCommandBuffer(cmd, &bi), "begin upload");
	VkImageMemoryBarrier ib = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = data ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : final_l,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = im->image,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			     0, 0, NULL, 0, NULL, 1, &ib);
	if (data) {
		VkBufferImageCopy reg = {
			.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.imageExtent = {w, h, 1},
		};
		vkCmdCopyBufferToImage(cmd, staging, im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
		ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		ib.newLayout = final_l;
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

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr,
			"usage: fsr4-bench WEIGHTS.bin CAP_DIR [--loops N] [--sharp 0|1] "
			"[--save-ref FILE] [--ref FILE] [--save-ppm FILE]\n");
		return 2;
	}
	const char *wpath = argv[1];
	const char *cdir = argv[2];
	int loops = 5;
	int sharp_override = -1;
	const char *save_ref = NULL;
	const char *ref_path = NULL;
	const char *save_ppm = NULL;
	for (int i = 3; i < argc; i++) {
		if (strcmp(argv[i], "--loops") == 0 && i + 1 < argc) loops = atoi(argv[++i]);
		else if (strcmp(argv[i], "--sharp") == 0 && i + 1 < argc) sharp_override = atoi(argv[++i]);
		else if (strcmp(argv[i], "--save-ref") == 0 && i + 1 < argc) save_ref = argv[++i];
		else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) ref_path = argv[++i];
		else if (strcmp(argv[i], "--save-ppm") == 0 && i + 1 < argc) save_ppm = argv[++i];
	}

	size_t wsz = 0;
	void *weights = slurp(wpath, &wsz);
	if (!weights || wsz != FSR4_NPU_WEIGHTS_SIZE) {
		fprintf(stderr, "fsr4-bench: bad weights %s (%zu bytes)\n", wpath, wsz);
		return 1;
	}

	/* Load captured frames from CAP_DIR/frame_000.bin ... */
	void *raw_frames[MAX_FRAMES];
	size_t raw_sizes[MAX_FRAMES];
	int nframes = 0;
	for (int i = 0; i < MAX_FRAMES; i++) {
		char p[512];
		snprintf(p, sizeof(p), "%s/frame_%03d.bin", cdir, i);
		size_t sz = 0;
		void *buf = slurp(p, &sz);
		if (!buf)
			break;
		if (sz < sizeof(struct fsr4_cap_hdr) || memcmp(buf, FSR4_CAP_MAGIC, 8) != 0) {
			fprintf(stderr, "fsr4-bench: invalid capture %s\n", p);
			return 1;
		}
		raw_frames[nframes] = buf;
		raw_sizes[nframes] = sz;
		nframes++;
	}
	if (nframes == 0) {
		fprintf(stderr, "fsr4-bench: no frame_000.bin in %s\n", cdir);
		return 1;
	}

	const struct fsr4_cap_hdr *h0 = (const struct fsr4_cap_hdr *)raw_frames[0];
	uint32_t OW = h0->out_w, OH = h0->out_h;
	printf("Loaded %d captured frames: render=%ux%u -> out=%ux%u (mv=%ux%u, static_flags=0x%x, sharp=%.3f)\n",
	       nframes, h0->rw, h0->rh, OW, OH, h0->mv_w, h0->mv_h, h0->static_flags, h0->params.cb[24]);

	VkApplicationInfo app = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = "fsr4-bench",
		.apiVersion = VK_API_VERSION_1_3,
	};
	VkInstanceCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo = &app,
	};
	VkInstance inst;
	vk_ok(vkCreateInstance(&ici, NULL, &inst), "vkCreateInstance");

	uint32_t nd = 1;
	VkPhysicalDevice phys;
	vk_ok(vkEnumeratePhysicalDevices(inst, &nd, &phys), "vkEnumeratePhysicalDevices");
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(phys, &props);
	printf("GPU: %s\n", props.deviceName);

	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .synchronization2 = VK_TRUE};
	VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderFloat16 = VK_TRUE, .timelineSemaphore = VK_TRUE};
	VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
	VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
	const char *dexts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
	VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &f2,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
		.enabledExtensionCount = 2,
		.ppEnabledExtensionNames = dexts,
	};
	VkDevice dev;
	vk_ok(vkCreateDevice(phys, &dci, NULL, &dev), "vkCreateDevice");
	VkQueue queue;
	vkGetDeviceQueue(dev, 0, 0, &queue);

	VkCommandPool pool;
	VkCommandPoolCreateInfo pci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	vk_ok(vkCreateCommandPool(dev, &pci, NULL, &pool), "vkCreateCommandPool");
	VkCommandBuffer cmd;
	VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	vk_ok(vkAllocateCommandBuffers(dev, &cbai, &cmd), "vkAllocateCommandBuffers");
	VkFence fence;
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	vk_ok(vkCreateFence(dev, &fci, NULL, &fence), "vkCreateFence");

	/* Create FSR 4 context through layer */
	struct fsr4_vk_create_blob *blob = calloc(1, sizeof(*blob));
	memcpy(blob->magic, FSR4_VK_CREATE_MAGIC, 8);
	blob->ctx_token = 0xfeedfacecafebeefULL;
	blob->out_w = OW;
	blob->out_h = OH;
	blob->flags = h0->static_flags;
	if (sharp_override == 0)
		blob->flags &= ~FSR4_FLAG_ENABLE_SHARPENING;
	else if (sharp_override == 1)
		blob->flags |= FSR4_FLAG_ENABLE_SHARPENING;
	blob->weights_len = (uint32_t)wsz;
	blob->init_expo[0] = h0->expo_curr > 0.0f ? h0->expo_curr : 1.0f;
	blob->init_expo[1] = h0->expo_prev > 0.0f ? h0->expo_prev : 1.0f;
	memcpy(blob->weights, weights, wsz);

	VkShaderModuleCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(*blob),
		.pCode = (const uint32_t *)blob,
	};
	VkShaderModule ctx_mod;
	vk_ok(vkCreateShaderModule(dev, &sci, NULL, &ctx_mod), "create FSR4 context");
	free(blob);

	/* Staging + tag buffer + output image */
	size_t max_stage = (size_t)OW * OH * 8;
	VkBuffer staging, tag_buf;
	VkDeviceMemory staging_mem, tag_mem;
	void *staging_map = NULL;
	{
		VkBufferCreateInfo bi = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = max_stage,
			.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		};
		vk_ok(vkCreateBuffer(dev, &bi, NULL, &staging), "staging");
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
		vk_ok(vkMapMemory(dev, staging_mem, 0, max_stage, 0, &staging_map), "staging map");

		bi.size = 256;
		bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		vk_ok(vkCreateBuffer(dev, &bi, NULL, &tag_buf), "tag_buf");
		vkGetBufferMemoryRequirements(dev, tag_buf, &mr);
		ai.allocationSize = mr.size;
		ai.memoryTypeIndex = find_mt(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
		vk_ok(vkAllocateMemory(dev, &ai, NULL, &tag_mem), "tag mem");
		vk_ok(vkBindBufferMemory(dev, tag_buf, tag_mem, 0), "tag bind");
	}

	struct img im_out = mk_img(phys, dev, OW, OH, VK_FORMAT_R16G16B16A16_SFLOAT,
				   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
	upload_img(dev, queue, cmd, fence, staging, staging_map, &im_out, OW, OH, NULL, 0, VK_IMAGE_LAYOUT_GENERAL);

	/* Descriptor layout + pool for per-frame bind */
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
		{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4 * (uint32_t)nframes},
		{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (uint32_t)nframes},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)nframes},
	};
	VkDescriptorPool dpool;
	VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = (uint32_t)nframes,
		.poolSizeCount = 3,
		.pPoolSizes = ps,
	};
	vk_ok(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool), "dpool");

	struct cap_frame frames[MAX_FRAMES];
	memset(frames, 0, sizeof(frames));
	for (int i = 0; i < nframes; i++) {
		const struct fsr4_cap_hdr *h = (const struct fsr4_cap_hdr *)raw_frames[i];
		const uint8_t *pay = (const uint8_t *)raw_frames[i] + sizeof(*h);
		size_t csz = (size_t)h->rw * h->rh * 8u;
		size_t dsz = (size_t)h->rw * h->rh * 4u;
		size_t msz = (size_t)h->mv_w * h->mv_h * 4u;
		if (raw_sizes[i] < sizeof(*h) + csz + dsz + msz) {
			fprintf(stderr, "fsr4-bench: truncated frame %d\n", i);
			return 1;
		}
		frames[i].hdr = *h;
		frames[i].color = mk_img(phys, dev, h->rw, h->rh, VK_FORMAT_R16G16B16A16_SFLOAT,
					 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
		frames[i].depth = mk_img(phys, dev, h->rw, h->rh, VK_FORMAT_R32_SFLOAT,
					 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
		frames[i].mv    = mk_img(phys, dev, h->mv_w, h->mv_h, VK_FORMAT_R16G16_SFLOAT,
					 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
		frames[i].expo  = mk_img(phys, dev, 1, 1, VK_FORMAT_R32_SFLOAT,
					 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

		upload_img(dev, queue, cmd, fence, staging, staging_map, &frames[i].color, h->rw, h->rh, pay, csz, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		upload_img(dev, queue, cmd, fence, staging, staging_map, &frames[i].depth, h->rw, h->rh, pay + csz, dsz, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		upload_img(dev, queue, cmd, fence, staging, staging_map, &frames[i].mv, h->mv_w, h->mv_h, pay + csz + dsz, msz, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		upload_img(dev, queue, cmd, fence, staging, staging_map, &frames[i].expo, 1, 1, &h->game_expo, 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

		VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl};
		vk_ok(vkAllocateDescriptorSets(dev, &dsai, &frames[i].dset), "alloc dset");
		free(raw_frames[i]);
	}

	/* Run 1 deterministic accuracy pass over frames 0..nframes-1 (frame 0 with RESET) */
	for (int i = 0; i < nframes; i++) {
		VkDescriptorImageInfo ii0 = {VK_NULL_HANDLE, frames[i].color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii1 = {VK_NULL_HANDLE, frames[i].depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii2 = {VK_NULL_HANDLE, frames[i].mv.view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii3 = {VK_NULL_HANDLE, frames[i].expo.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii4 = {VK_NULL_HANDLE, im_out.view,          VK_IMAGE_LAYOUT_GENERAL};
		VkDescriptorBufferInfo bi5 = {tag_buf, 0, 256};
		VkWriteDescriptorSet wr[6] = {
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii0, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii1, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii2, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii3, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii4, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi5, NULL},
		};
		vkUpdateDescriptorSets(dev, 6, wr, 0, NULL);

		struct fsr4_vk_dispatch_params dp = frames[i].hdr.params;
		memcpy(dp.magic, FSR4_VK_DISPATCH_MAGIC, 8);
		dp.ctx_token = 0xfeedfacecafebeefULL;
		if (i == 0)
			dp.flags |= FSR4_FLAG_RESET;
		else
			dp.flags &= ~FSR4_FLAG_RESET;
		if (sharp_override == 0)
			dp.flags &= ~FSR4_FLAG_ENABLE_SHARPENING;
		else if (sharp_override == 1)
			dp.flags |= FSR4_FLAG_ENABLE_SHARPENING;
		dp.color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.mv_layout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.expo_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.output_layout = VK_IMAGE_LAYOUT_GENERAL;

		VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		vk_ok(vkBeginCommandBuffer(cmd, &bi), "begin");
		vkCmdUpdateBuffer(cmd, tag_buf, 0, sizeof(dp), &dp);
		if (i == nframes - 1) {
			VkBufferImageCopy reg = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {OW, OH, 1}};
			vkCmdCopyImageToBuffer(cmd, im_out.image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &reg);
		}
		vk_ok(vkEndCommandBuffer(cmd), "end");
		VkCommandBufferSubmitInfo cbsi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
		VkSubmitInfo2 s2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi};
		vk_ok(vkQueueSubmit2(queue, 1, &s2, fence), "submit");
		vk_ok(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait");
		vk_ok(vkResetFences(dev, 1, &fence), "reset");
	}

	/* Inspect accuracy / save ref / save PPM from deterministic pass */
	const uint16_t *out16 = (const uint16_t *)staging_map;
	size_t npix = (size_t)OW * OH;
	int nans = 0, nonzero = 0;
	double rsum = 0, gsum = 0, bsum = 0;
	for (size_t i = 0; i < npix; i++) {
		float r = h2f(out16[i * 4 + 0]);
		float g = h2f(out16[i * 4 + 1]);
		float b = h2f(out16[i * 4 + 2]);
		if (isnan(r) || isnan(g) || isnan(b) || isinf(r) || isinf(g) || isinf(b)) {
			nans++;
		} else {
			rsum += r; gsum += g; bsum += b;
			if (r > 1e-4f || g > 1e-4f || b > 1e-4f) nonzero++;
		}
	}
	printf("Deterministic %d-frame output: nonzero=%d/%zu, nans=%d, mean RGB=(%.4f, %.4f, %.4f)\n",
	       nframes, nonzero, npix, nans, rsum / npix, gsum / npix, bsum / npix);

	if (save_ref) {
		FILE *rf = fopen(save_ref, "wb");
		if (rf) {
			fwrite(out16, 8, npix, rf);
			fclose(rf);
			printf("Saved ground-truth reference to %s (%zu MB)\n", save_ref, (npix * 8) >> 20);
		}
	}
	if (ref_path) {
		size_t rsz = 0;
		uint16_t *ref16 = slurp(ref_path, &rsz);
		if (ref16 && rsz == npix * 8) {
			double mse_tm = 0.0, max_tm = 0.0;
			double mse_lin = 0.0;
			for (size_t i = 0; i < npix; i++) {
				for (int c = 0; c < 3; c++) {
					float a = h2f(out16[i * 4 + c]);
					float b = h2f(ref16[i * 4 + c]);
					if (!isfinite(a) || !isfinite(b)) continue;
					double dl = (double)a - (double)b;
					mse_lin += dl * dl;
					/* Reinhard tone-mapped [0,1] perceptual error */
					double ta = a > 0.0f ? a / (1.0 + a) : 0.0;
					double tb = b > 0.0f ? b / (1.0 + b) : 0.0;
					double dt = fabs(ta - tb);
					mse_tm += dt * dt;
					if (dt > max_tm) max_tm = dt;
				}
			}
			mse_tm /= (double)(npix * 3);
			mse_lin /= (double)(npix * 3);
			double psnr_tm = mse_tm > 0.0 ? -10.0 * log10(mse_tm) : 99.99;
			printf("Accuracy vs ref: tone-mapped PSNR = %.2f dB (max diff = %.5f, linear RMSE = %.5f)\n",
			       psnr_tm, max_tm, sqrt(mse_lin));
		} else {
			fprintf(stderr, "fsr4-bench: could not load ref %s\n", ref_path);
		}
		free(ref16);
	}
	if (save_ppm) {
		FILE *pf = fopen(save_ppm, "wb");
		if (pf) {
			fprintf(pf, "P6\n%u %u\n255\n", OW, OH);
			uint8_t *row = malloc(OW * 3);
			for (uint32_t y = 0; y < OH; y++) {
				for (uint32_t x = 0; x < OW; x++) {
					size_t idx = ((size_t)y * OW + x) * 4;
					row[x * 3 + 0] = lin_to_srgb_u8(h2f(out16[idx + 0]));
					row[x * 3 + 1] = lin_to_srgb_u8(h2f(out16[idx + 1]));
					row[x * 3 + 2] = lin_to_srgb_u8(h2f(out16[idx + 2]));
				}
				fwrite(row, 1, OW * 3, pf);
			}
			free(row);
			fclose(pf);
			printf("Saved visual preview to %s\n", save_ppm);
		}
	}

	/* Steady-state timing loops over the captured sequence */
	double sum_ms = 0.0, best_ms = 1e9;
	int total_runs = loops * nframes;
	for (int iter = 0; iter < total_runs; iter++) {
		int i = iter % nframes;
		VkDescriptorImageInfo ii0 = {VK_NULL_HANDLE, frames[i].color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii1 = {VK_NULL_HANDLE, frames[i].depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii2 = {VK_NULL_HANDLE, frames[i].mv.view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii3 = {VK_NULL_HANDLE, frames[i].expo.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkDescriptorImageInfo ii4 = {VK_NULL_HANDLE, im_out.view,          VK_IMAGE_LAYOUT_GENERAL};
		VkDescriptorBufferInfo bi5 = {tag_buf, 0, 256};
		VkWriteDescriptorSet wr[6] = {
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii0, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii1, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii2, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii3, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii4, NULL, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, frames[i].dset, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi5, NULL},
		};
		vkUpdateDescriptorSets(dev, 6, wr, 0, NULL);

		struct fsr4_vk_dispatch_params dp = frames[i].hdr.params;
		memcpy(dp.magic, FSR4_VK_DISPATCH_MAGIC, 8);
		dp.ctx_token = 0xfeedfacecafebeefULL;
		dp.flags &= ~FSR4_FLAG_RESET;
		if (sharp_override == 0)
			dp.flags &= ~FSR4_FLAG_ENABLE_SHARPENING;
		else if (sharp_override == 1)
			dp.flags |= FSR4_FLAG_ENABLE_SHARPENING;
		dp.color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.mv_layout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.expo_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dp.output_layout = VK_IMAGE_LAYOUT_GENERAL;

		double t0 = now_ms();
		VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		vk_ok(vkBeginCommandBuffer(cmd, &bi), "begin");
		vkCmdUpdateBuffer(cmd, tag_buf, 0, sizeof(dp), &dp);
		vk_ok(vkEndCommandBuffer(cmd), "end");
		VkCommandBufferSubmitInfo cbsi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
		VkSubmitInfo2 s2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi};
		vk_ok(vkQueueSubmit2(queue, 1, &s2, fence), "submit");
		vk_ok(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait");
		vk_ok(vkResetFences(dev, 1, &fence), "reset");
		double dt = now_ms() - t0;
		sum_ms += dt;
		if (dt < best_ms) best_ms = dt;
	}
	if (total_runs > 0)
		printf("Timing (%d frames): mean %.2f ms (%.1f fps), best %.2f ms\n",
		       total_runs, sum_ms / total_runs, 1000.0 / (sum_ms / total_runs), best_ms);

	vkDestroyShaderModule(dev, ctx_mod, NULL);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
	return nans == 0 ? 0 : 1;
}
