/* End-to-end offline benchmark & verification for Hexagon v81 NPU Frame Generation
 * through libVkLayer_denial_fsr4.so + fsr4-npud.
 *
 * Tests:
 *   1. Reset/first-frame passthrough path (copies curr -> out with zero NPU wait)
 *   2. Real interpolated frame: GPU fg_down -> Hexagon v81 RIFE v4.22-lite -> GPU fg_warp
 *   3. Exact PSNR vs ground truth + GPU timestamp breakdown + total wall time
 *
 * Usage:
 *   VK_LAYER_PATH=... VK_INSTANCE_LAYERS=VK_LAYER_DENIAL_fsr4 \
 *     fg-bench INPUT.ppm [OUT.ppm] [RUNS] [DX] [DY]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "fsr4_vk_ctl.h"

static void vk_ok(VkResult r, const char *what)
{
	if (r != VK_SUCCESS) {
		fprintf(stderr, "fg-bench: %s failed (%d)\n", what, r);
		exit(1);
	}
}

static double now_ms(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static uint8_t *load_ppm(const char *path, uint32_t *out_w, uint32_t *out_h)
{
	FILE *f = fopen(path, "rb");
	if (!f) {
		perror(path);
		exit(1);
	}
	char magic[4] = {0};
	unsigned w = 0, h = 0, maxv = 0;
	if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P6") != 0) {
		fprintf(stderr, "fg-bench: %s is not P6 PPM\n", path);
		exit(1);
	}
	int c;
	while ((c = fgetc(f)) != EOF) {
		if (c == '#') {
			while ((c = fgetc(f)) != EOF && c != '\n') {}
		} else if (c > ' ') {
			ungetc(c, f);
			break;
		}
	}
	if (fscanf(f, "%u %u %u", &w, &h, &maxv) != 3 || maxv != 255) {
		fprintf(stderr, "fg-bench: invalid PPM header in %s\n", path);
		exit(1);
	}
	fgetc(f);
	size_t n = (size_t)w * h * 3u;
	uint8_t *buf = malloc(n);
	if (!buf || fread(buf, 1, n, f) != n) {
		fprintf(stderr, "fg-bench: short read on %s\n", path);
		exit(1);
	}
	fclose(f);
	*out_w = w;
	*out_h = h;
	return buf;
}

static void save_ppm_bgra(const char *path, const uint8_t *bgra, uint32_t w, uint32_t h)
{
	FILE *f = fopen(path, "wb");
	if (!f) {
		perror(path);
		return;
	}
	fprintf(f, "P6\n%u %u\n255\n", w, h);
	uint8_t *row = malloc((size_t)w * 3u);
	for (uint32_t y = 0; y < h; y++) {
		const uint8_t *s = bgra + (size_t)y * w * 4u;
		for (uint32_t x = 0; x < w; x++) {
			row[x * 3 + 0] = s[x * 4 + 2];
			row[x * 3 + 1] = s[x * 4 + 1];
			row[x * 3 + 2] = s[x * 4 + 0];
		}
		fwrite(row, 1, (size_t)w * 3u, f);
	}
	free(row);
	fclose(f);
}

static void crop_rgb_to_bgra(const uint8_t *src, uint32_t sw, uint32_t ox, uint32_t oy,
			     uint8_t *dst, uint32_t dw, uint32_t dh)
{
	for (uint32_t y = 0; y < dh; y++) {
		const uint8_t *sr = src + ((size_t)(y + oy) * sw + ox) * 3u;
		uint8_t *dr = dst + (size_t)y * dw * 4u;
		for (uint32_t x = 0; x < dw; x++) {
			dr[x * 4 + 0] = sr[x * 3 + 2]; /* B */
			dr[x * 4 + 1] = sr[x * 3 + 1]; /* G */
			dr[x * 4 + 2] = sr[x * 3 + 0]; /* R */
			dr[x * 4 + 3] = 255;           /* A */
		}
	}
}

static double bgra_psnr(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h, uint32_t margin)
{
	double mse = 0.0;
	uint64_t cnt = 0;
	for (uint32_t y = margin; y + margin < h; y++) {
		for (uint32_t x = margin; x + margin < w; x++) {
			size_t i = ((size_t)y * w + x) * 4u;
			for (int c = 0; c < 3; c++) {
				double d = (double)a[i + c] - (double)b[i + c];
				mse += d * d;
				cnt++;
			}
		}
	}
	mse /= (double)cnt;
	if (mse <= 1e-12)
		return 99.99;
	return 10.0 * log10((255.0 * 255.0) / mse);
}

static uint32_t find_mt(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want)
{
	VkPhysicalDeviceMemoryProperties mp;
	vkGetPhysicalDeviceMemoryProperties(phys, &mp);
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
			return i;
	fprintf(stderr, "fg-bench: no matching memory type\n");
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

struct buf {
	VkBuffer b;
	VkDeviceMemory m;
	void *map;
};

static struct buf mk_buf(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize sz, VkBufferUsageFlags usage)
{
	struct buf r = {0};
	VkBufferCreateInfo bi = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sz,
		.usage = usage,
	};
	vk_ok(vkCreateBuffer(dev, &bi, NULL, &r.b), "vkCreateBuffer");
	VkMemoryRequirements mr;
	vkGetBufferMemoryRequirements(dev, r.b, &mr);
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = mr.size,
		.memoryTypeIndex = find_mt(phys, mr.memoryTypeBits,
					   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
					   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
	};
	vk_ok(vkAllocateMemory(dev, &ai, NULL, &r.m), "vkAllocateMemory(buf)");
	vk_ok(vkBindBufferMemory(dev, r.b, r.m, 0), "vkBindBufferMemory");
	vk_ok(vkMapMemory(dev, r.m, 0, sz, 0, &r.map), "vkMapMemory");
	return r;
}

static void upload_bgra(VkDevice dev, VkQueue q, VkCommandPool pool, struct buf *stg,
			VkImage img, uint32_t w, uint32_t h, const uint8_t *bgra)
{
	memcpy(stg->map, bgra, (size_t)w * h * 4u);
	VkCommandBuffer cb;
	VkCommandBufferAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	vk_ok(vkAllocateCommandBuffers(dev, &ai, &cb), "alloc upload cb");
	VkCommandBufferBeginInfo bi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vk_ok(vkBeginCommandBuffer(cb, &bi), "begin upload cb");
	VkImageMemoryBarrier b1 = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = img,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			     0, 0, NULL, 0, NULL, 1, &b1);
	VkBufferImageCopy bic = {
		.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.imageExtent = {w, h, 1},
	};
	vkCmdCopyBufferToImage(cb, stg->b, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
	VkImageMemoryBarrier b2 = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = img,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			     0, 0, NULL, 0, NULL, 1, &b2);
	vk_ok(vkEndCommandBuffer(cb), "end upload cb");
	VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
	vk_ok(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE), "submit upload");
	vk_ok(vkQueueWaitIdle(q), "wait upload");
	vkFreeCommandBuffers(dev, pool, 1, &cb);
}

static void bind_fg_views(VkDevice dev, VkDescriptorSet dummy_ds, VkSampler samp,
			  VkImageView in_view, VkImageView out_view, VkBuffer tag_buf)
{
	VkDescriptorImageInfo ii_in  = {samp, in_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii_out = {VK_NULL_HANDLE, out_view, VK_IMAGE_LAYOUT_GENERAL};
	VkDescriptorBufferInfo bi    = {tag_buf, 0, VK_WHOLE_SIZE};
	VkWriteDescriptorSet wr[FSR4_BIND_COUNT] = {
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dummy_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dummy_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dummy_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dummy_ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_in,  NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dummy_ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &ii_out, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dummy_ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         NULL,    &bi,  NULL},
	};
	vkUpdateDescriptorSets(dev, FSR4_BIND_COUNT, wr, 0, NULL);
}

int main(int argc, char **argv)
{
	if (argc < 2) {
		fprintf(stderr, "usage: fg-bench INPUT.ppm [OUT.ppm] [RUNS] [DX] [DY]\n");
		return 2;
	}
	const char *in_path = argv[1];
	const char *out_path = argc > 2 ? argv[2] : NULL;
	int runs = argc > 3 ? atoi(argv[3]) : 30;
	uint32_t dx = argc > 4 ? (uint32_t)atoi(argv[4]) : 24u;
	uint32_t dy = argc > 5 ? (uint32_t)atoi(argv[5]) : 8u;

	uint32_t src_w = 0, src_h = 0;
	uint8_t *src_rgb = load_ppm(in_path, &src_w, &src_h);
	if (src_w <= dx + 64 || src_h <= dy + 64) {
		fprintf(stderr, "fg-bench: input %ux%u too small for pan %ux%u\n", src_w, src_h, dx, dy);
		return 1;
	}
	uint32_t W = (src_w - dx) & ~15u;
	uint32_t H = (src_h - dy) & ~15u;

	size_t frame_bytes = (size_t)W * H * 4u;
	uint8_t *bgra_i0 = malloc(frame_bytes);
	uint8_t *bgra_gt = malloc(frame_bytes);
	uint8_t *bgra_i1 = malloc(frame_bytes);
	crop_rgb_to_bgra(src_rgb, src_w, dx, dy, bgra_i0, W, H);
	crop_rgb_to_bgra(src_rgb, src_w, dx / 2, dy / 2, bgra_gt, W, H);
	crop_rgb_to_bgra(src_rgb, src_w, 0, 0, bgra_i1, W, H);
	free(src_rgb);

	printf("fg-bench: src=%ux%u crop=%ux%u pan=(%u,%u) runs=%d\n", src_w, src_h, W, H, dx, dy, runs);
	printf("  baseline repeat PSNR: %.2f dB\n", bgra_psnr(bgra_i0, bgra_gt, W, H, 32));

	VkApplicationInfo app = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = "fg-bench",
		.apiVersion = VK_API_VERSION_1_3,
	};
	VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
	VkInstance inst;
	vk_ok(vkCreateInstance(&ici, NULL, &inst), "vkCreateInstance");

	uint32_t ndev = 1;
	VkPhysicalDevice phys;
	VkResult r = vkEnumeratePhysicalDevices(inst, &ndev, &phys);
	if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !ndev) {
		fprintf(stderr, "fg-bench: no Vulkan GPU\n");
		return 1;
	}
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(phys, &props);
	double ts_ms = (double)props.limits.timestampPeriod * 1e-6;
	printf("  GPU: %s (ts_period=%.3f ns)\n", props.deviceName, props.limits.timestampPeriod);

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
	VkQueue q;
	vkGetDeviceQueue(dev, 0, 0, &q);

	VkCommandPool pool;
	VkCommandPoolCreateInfo pci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	vk_ok(vkCreateCommandPool(dev, &pci, NULL, &pool), "vkCreateCommandPool");

	/* Create FG context through our Vulkan layer */
	struct fg_vk_create_blob blob;
	memset(&blob, 0, sizeof(blob));
	memcpy(blob.magic, FG_VK_CREATE_MAGIC, 8);
	blob.ctx_token = 0x5249464534323201ULL;
	blob.disp_w = W;
	blob.disp_h = H;
	VkShaderModuleCreateInfo smci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(blob),
		.pCode = (const uint32_t *)&blob,
	};
	VkShaderModule ctx_mod = VK_NULL_HANDLE;
	double t0 = now_ms();
	vk_ok(vkCreateShaderModule(dev, &smci, NULL, &ctx_mod), "vkCreateShaderModule(DFG4CT1)");
	printf("  FG context created in %.1f ms\n", now_ms() - t0);

	/* Dummy descriptor set + tag_buf for view binding channel */
	VkDescriptorSetLayoutBinding lb[FSR4_BIND_COUNT] = {
		{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	};
	VkDescriptorSetLayout dsl;
	VkDescriptorSetLayoutCreateInfo dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = FSR4_BIND_COUNT,
		.pBindings = lb,
	};
	vk_ok(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl), "dsl");
	VkDescriptorPoolSize ps[3] = {
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
		{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
	};
	VkDescriptorPool dp;
	VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 3,
		.pPoolSizes = ps,
	};
	vk_ok(vkCreateDescriptorPool(dev, &dpci, NULL, &dp), "dpool");
	VkDescriptorSet dummy_ds;
	VkDescriptorSetAllocateInfo dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = dp,
		.descriptorSetCount = 1,
		.pSetLayouts = &dsl,
	};
	vk_ok(vkAllocateDescriptorSets(dev, &dsai, &dummy_ds), "alloc ds");

	VkSampler samp;
	VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
	vk_ok(vkCreateSampler(dev, &sci, NULL, &samp), "sampler");

	struct buf tag_buf = mk_buf(phys, dev, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	struct buf stg = mk_buf(phys, dev, frame_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

	struct img img_i0  = mk_img(phys, dev, W, H, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT);
	struct img img_i1  = mk_img(phys, dev, W, H, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT);
	struct img img_out = mk_img(phys, dev, W, H, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT);

	upload_bgra(dev, q, pool, &stg, img_i0.image, W, H, bgra_i0);
	upload_bgra(dev, q, pool, &stg, img_i1.image, W, H, bgra_i1);

	VkQueryPool qpool;
	VkQueryPoolCreateInfo qpci = {
		.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.queryType = VK_QUERY_TYPE_TIMESTAMP,
		.queryCount = 4,
	};
	vk_ok(vkCreateQueryPool(dev, &qpci, NULL, &qpool), "qpool");

	VkCommandBuffer cb;
	VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	vk_ok(vkAllocateCommandBuffers(dev, &cbai, &cb), "alloc cb");

	struct fg_vk_dispatch_params dp_p;
	memset(&dp_p, 0, sizeof(dp_p));
	memcpy(dp_p.magic, FG_VK_DISPATCH_MAGIC, 8);
	dp_p.ctx_token = blob.ctx_token;
	dp_p.disp_w = W;
	dp_p.disp_h = H;
	dp_p.rect_x = 0;
	dp_p.rect_y = 0;
	dp_p.rect_w = W;
	dp_p.rect_h = H;
	dp_p.transfer_fn = 2; /* sRGB UNORM */
	dp_p.in_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	dp_p.out_layout = VK_IMAGE_LAYOUT_UNDEFINED;

	/* ---- Frame 0: RESET path (curr = i0 -> out == i0, fg_prev = i0) ---- */
	dp_p.flags = FG_FLAG_RESET;
	bind_fg_views(dev, dummy_ds, samp, img_i0.view, img_out.view, tag_buf.b);
	VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	vk_ok(vkBeginCommandBuffer(cb, &cbbi), "begin f0");
	vkCmdUpdateBuffer(cb, tag_buf.b, 0, sizeof(dp_p), &dp_p);
	/* Readback out -> stg */
	VkImageMemoryBarrier rb1 = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_GENERAL,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = img_out.image,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			     0, 0, NULL, 0, NULL, 1, &rb1);
	VkBufferImageCopy bic = {
		.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.imageExtent = {W, H, 1},
	};
	vkCmdCopyImageToBuffer(cb, img_out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.b, 1, &bic);
	vk_ok(vkEndCommandBuffer(cb), "end f0");
	VkCommandBufferSubmitInfo cbsi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
	VkSubmitInfo2 s2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi};
	double tr0 = now_ms();
	vk_ok(vkQueueSubmit2(q, 1, &s2, VK_NULL_HANDLE), "submit f0");
	vk_ok(vkQueueWaitIdle(q), "wait f0");
	double reset_ms = now_ms() - tr0;
	double psnr_reset = bgra_psnr((const uint8_t *)stg.map, bgra_i0, W, H, 0);
	printf("  Frame 0 (RESET passthrough): %.2f ms, PSNR vs i0 = %.2f dB\n", reset_ms, psnr_reset);

	/* ---- Frame 1: REAL NPU interpolation (fg_prev=i0, curr=i1 -> out ~= gt) ---- */
	dp_p.flags = 0;
	dp_p.out_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	bind_fg_views(dev, dummy_ds, samp, img_i1.view, img_out.view, tag_buf.b);
	vk_ok(vkResetCommandBuffer(cb, 0), "reset cb f1");
	vk_ok(vkBeginCommandBuffer(cb, &cbbi), "begin f1");
	vkCmdUpdateBuffer(cb, tag_buf.b, 0, sizeof(dp_p), &dp_p);
	/* Note: out_layout was restored to TRANSFER_SRC_OPTIMAL by layer! */
	vkCmdCopyImageToBuffer(cb, img_out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.b, 1, &bic);
	vk_ok(vkEndCommandBuffer(cb), "end f1");
	double ti0 = now_ms();
	vk_ok(vkQueueSubmit2(q, 1, &s2, VK_NULL_HANDLE), "submit f1");
	vk_ok(vkQueueWaitIdle(q), "wait f1");
	double f1_ms = now_ms() - ti0;
	double psnr_interp = bgra_psnr((const uint8_t *)stg.map, bgra_gt, W, H, 32);
	printf("  Frame 1 (NPU interpolated):  %.2f ms, PSNR vs GT = %.2f dB (border margin 32)\n",
	       f1_ms, psnr_interp);
	if (out_path && out_path[0]) {
		save_ppm_bgra(out_path, (const uint8_t *)stg.map, W, H);
		printf("  saved interpolated output -> %s\n", out_path);
	}

	/* ---- Benchmark steady-state alternating (i0, i1) without readback ---- */
	dp_p.out_layout = VK_IMAGE_LAYOUT_GENERAL;
	/* Transition img_out to GENERAL once */
	vk_ok(vkResetCommandBuffer(cb, 0), "reset cb tr");
	vk_ok(vkBeginCommandBuffer(cb, &cbbi), "begin tr");
	VkImageMemoryBarrier tg = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_GENERAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = img_out.image,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			     0, 0, NULL, 0, NULL, 1, &tg);
	vk_ok(vkEndCommandBuffer(cb), "end tr");
	vk_ok(vkQueueSubmit2(q, 1, &s2, VK_NULL_HANDLE), "submit tr");
	vk_ok(vkQueueWaitIdle(q), "wait tr");

	double wall_sum = 0.0, wall_min = 1e9, gpu_total_sum = 0.0;
	int warmup = 5;
	for (int it = 0; it < warmup + runs; it++) {
		VkImageView cur_v = (it & 1) ? img_i1.view : img_i0.view;
		bind_fg_views(dev, dummy_ds, samp, cur_v, img_out.view, tag_buf.b);
		vk_ok(vkResetCommandBuffer(cb, 0), "reset bench cb");
		vk_ok(vkBeginCommandBuffer(cb, &cbbi), "begin bench cb");
		vkCmdResetQueryPool(cb, qpool, 0, 2);
		vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
		vkCmdUpdateBuffer(cb, tag_buf.b, 0, sizeof(dp_p), &dp_p);
		vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
		vk_ok(vkEndCommandBuffer(cb), "end bench cb");

		double bt0 = now_ms();
		vk_ok(vkQueueSubmit2(q, 1, &s2, VK_NULL_HANDLE), "submit bench");
		vk_ok(vkQueueWaitIdle(q), "wait bench");
		double dt = now_ms() - bt0;

		uint64_t ts[2] = {0, 0};
		vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
				      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
		double span_ms = (ts[1] >= ts[0]) ? (double)(ts[1] - ts[0]) * ts_ms : 0.0;
		if (it >= warmup) {
			wall_sum += dt;
			if (dt < wall_min) wall_min = dt;
			gpu_total_sum += span_ms;
		}
	}
	printf("  Steady-state (%d runs, %ux%u): wall mean=%.3f ms, min=%.3f ms (%.1f fps), GPU span=%.3f ms\n",
	       runs, W, H, wall_sum / runs, wall_min, 1000.0 / (wall_sum / runs), gpu_total_sum / runs);

	vkDestroyShaderModule(dev, ctx_mod, NULL);
	vkDestroyQueryPool(dev, qpool, NULL);
	vkDestroyCommandPool(dev, pool, NULL);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
	free(bgra_i0);
	free(bgra_gt);
	free(bgra_i1);
	return 0;
}
