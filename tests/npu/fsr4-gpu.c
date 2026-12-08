// Vulkan side of fsr4-npu's frame mode. See fsr4-gpu.h.
#include "fsr4-gpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define W 1920
#define H 1080

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static VkCommandPool pool;
static VkFence fence;
static VkCommandBuffer cmd_pre, cmd_fin, cmd_once;

struct img {
	VkImage image;
	VkDeviceMemory mem;
	VkImageView view;
	VkFormat format;
	uint32_t bpp;
};
static struct img imgs[G_COUNT];

struct buf {
	VkBuffer buffer;
	VkDeviceMemory mem;
	void *map;
	VkDeviceSize size;
};
static struct buf weights, tensor, head, staging;
static float cb_pre[30], cb_fin[30]; // 28 constants, then the exposure pair
static const char *data_dir;

static void vk(VkResult r, const char *what) {
	if (r != VK_SUCCESS) {
		fprintf(stderr, "fsr4-gpu: %s failed (%d)\n", what, r);
		exit(1);
	}
}

static double now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *load(const char *dir, const char *name, size_t *size) {
	char path[512];
	snprintf(path, sizeof path, "%s/%s", dir, name);
	FILE *f = fopen(path, "rb");
	if (!f) {
		perror(path);
		exit(1);
	}
	fseek(f, 0, SEEK_END);
	*size = ftell(f);
	fseek(f, 0, SEEK_SET);
	void *p = malloc(*size ? *size : 1);
	if (!p || fread(p, 1, *size, f) != *size) {
		fprintf(stderr, "fsr4-gpu: cannot read %s\n", path);
		exit(1);
	}
	fclose(f);
	return p;
}

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
	VkPhysicalDeviceMemoryProperties mp;
	vkGetPhysicalDeviceMemoryProperties(phys, &mp);
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
			return i;
	fprintf(stderr, "fsr4-gpu: no memory type for bits %x\n", bits);
	exit(1);
}

static struct buf make_buf(VkDeviceSize size, VkBufferUsageFlags usage) {
	struct buf b = {.size = size};
	VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
	vk(vkCreateBuffer(dev, &bi, NULL, &b.buffer), "vkCreateBuffer");
	VkMemoryRequirements r;
	vkGetBufferMemoryRequirements(dev, b.buffer, &r);
	VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size,
				   .memoryTypeIndex = mem_type(r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
										   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
	vk(vkAllocateMemory(dev, &ai, NULL, &b.mem), "vkAllocateMemory");
	vk(vkBindBufferMemory(dev, b.buffer, b.mem, 0), "vkBindBufferMemory");
	vk(vkMapMemory(dev, b.mem, 0, size, 0, &b.map), "vkMapMemory");
	return b;
}

// A storage buffer over a dma-buf the NPU also uses: no copy between them.
static struct buf import_buf(int fd, VkDeviceSize size) {
	struct buf b = {.size = size};
	VkExternalMemoryBufferCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
						.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
	VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &ext, .size = size,
				 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
	vk(vkCreateBuffer(dev, &bi, NULL, &b.buffer), "vkCreateBuffer (dma-buf)");
	VkMemoryRequirements r;
	vkGetBufferMemoryRequirements(dev, b.buffer, &r);
	PFN_vkGetMemoryFdPropertiesKHR fdprops =
		(PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
	VkMemoryFdPropertiesKHR fp = {VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
	vk(fdprops(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp), "vkGetMemoryFdPropertiesKHR");
	VkImportMemoryFdInfoKHR imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
				       .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = dup(fd)};
	VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp,
				   .allocationSize = r.size > size ? r.size : size,
				   .memoryTypeIndex = mem_type(r.memoryTypeBits & fp.memoryTypeBits, 0)};
	vk(vkAllocateMemory(dev, &ai, NULL, &b.mem), "vkAllocateMemory (dma-buf import)");
	vk(vkBindBufferMemory(dev, b.buffer, b.mem, 0), "vkBindBufferMemory (dma-buf)");
	return b;
}

static struct img make_img(VkFormat format, uint32_t bpp, VkImageUsageFlags usage) {
	struct img m = {.format = format, .bpp = bpp};
	VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = format,
				.extent = {W, H, 1},
				.mipLevels = 1,
				.arrayLayers = 1,
				.samples = VK_SAMPLE_COUNT_1_BIT,
				.tiling = VK_IMAGE_TILING_OPTIMAL,
				.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
				.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
	vk(vkCreateImage(dev, &ii, NULL, &m.image), "vkCreateImage");
	VkMemoryRequirements r;
	vkGetImageMemoryRequirements(dev, m.image, &r);
	VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size,
				   .memoryTypeIndex = mem_type(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
	vk(vkAllocateMemory(dev, &ai, NULL, &m.mem), "vkAllocateMemory (image)");
	vk(vkBindImageMemory(dev, m.image, m.mem, 0), "vkBindImageMemory");
	VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				    .image = m.image,
				    .viewType = VK_IMAGE_VIEW_TYPE_2D,
				    .format = format,
				    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
	vk(vkCreateImageView(dev, &vi, NULL, &m.view), "vkCreateImageView");
	return m;
}

// Everything is in GENERAL layout; each pass starts and ends with a full
// memory barrier, so transfers, shaders, the host and the NPU see each
// other's writes.
static void barrier(VkCommandBuffer c) {
	VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
			      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
	vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
			     NULL, 0, NULL);
}

static void begin(VkCommandBuffer c, VkCommandBufferUsageFlags flags) {
	VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = flags};
	vk(vkBeginCommandBuffer(c, &bi), "vkBeginCommandBuffer");
}

static double submit(VkCommandBuffer c) {
	double t = now();
	VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c};
	vk(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit");
	vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
	vk(vkResetFences(dev, 1, &fence), "vkResetFences");
	return now() - t;
}

static void copy_image(struct img *m, int to_image) {
	begin(cmd_once, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
	barrier(cmd_once);
	VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
	if (to_image)
		vkCmdCopyBufferToImage(cmd_once, staging.buffer, m->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
	else
		vkCmdCopyImageToBuffer(cmd_once, m->image, VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &r);
	barrier(cmd_once);
	vk(vkEndCommandBuffer(cmd_once), "vkEndCommandBuffer");
	submit(cmd_once);
}

void gpu_upload(enum gpu_image which, const char *file) {
	struct img *m = &imgs[which];
	size_t size, want = (size_t)W * H * m->bpp;
	void *p = load(data_dir, file, &size);
	if (size != want) {
		fprintf(stderr, "fsr4-gpu: %s is %zu bytes, the image takes %zu\n", file, size, want);
		exit(1);
	}
	memcpy(staging.map, p, size);
	free(p);
	copy_image(m, 1);
}

size_t gpu_download(enum gpu_image which, void *out) {
	struct img *m = &imgs[which];
	copy_image(m, 0);
	size_t size = (size_t)W * H * m->bpp;
	memcpy(out, staging.map, size);
	return size;
}

static VkPipeline pipeline(const char *dir, const char *name, VkPipelineLayout layout) {
	size_t size;
	uint32_t *code = load(dir, name, &size);
	VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
	VkShaderModule mod;
	vk(vkCreateShaderModule(dev, &si, NULL, &mod), name);
	VkComputePipelineCreateInfo ci = {
		VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
			  .module = mod, .pName = "main"},
		.layout = layout};
	VkPipeline p;
	vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p), name);
	vkDestroyShaderModule(dev, mod, NULL);
	free(code);
	return p;
}

static void record(VkCommandBuffer c, VkPipeline p, VkPipelineLayout layout, VkDescriptorSet set,
		   const float *consts, uint32_t gx, uint32_t gy) {
	begin(c, 0);
	barrier(c);
	vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
	vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
	vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 30 * 4, consts);
	vkCmdDispatch(c, gx, gy, 1);
	barrier(c);
	vk(vkEndCommandBuffer(c), "vkEndCommandBuffer");
}

static void constants(const char *file, float *out) {
	size_t n, m;
	float *cb = load(data_dir, file, &n), *ex = load(data_dir, "exposure.bin", &m);
	if (n != 28 * 4 || m != 8) {
		fprintf(stderr, "fsr4-gpu: %s or exposure.bin has the wrong size\n", file);
		exit(1);
	}
	memcpy(out, cb, 28 * 4);
	memcpy(out + 28, ex, 8);
	free(cb);
	free(ex);
}

void gpu_init(const char *shaders, const char *data, int tensor_fd, size_t tensor_size, int head_fd,
	      size_t head_size) {
	data_dir = data;
	VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "fsr4-npu",
				 .apiVersion = VK_API_VERSION_1_2};
	VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
	VkInstance inst;
	vk(vkCreateInstance(&ici, NULL, &inst), "vkCreateInstance");
	uint32_t n = 1;
	VkResult r = vkEnumeratePhysicalDevices(inst, &n, &phys);
	if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !n) {
		fprintf(stderr, "fsr4-gpu: no Vulkan device\n");
		exit(1);
	}
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(phys, &props);
	printf("gpu: %s\n", props.deviceName);
	uint32_t nq;
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
	VkQueueFamilyProperties qp[8];
	nq = nq > 8 ? 8 : nq;
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qp);
	uint32_t qf = 0;
	while (qf < nq && !(qp[qf].queueFlags & VK_QUEUE_COMPUTE_BIT))
		qf++;
	float prio = 1;
	VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf,
				      .queueCount = 1, .pQueuePriorities = &prio};
	const char *exts[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
	// The prepass conv multiplies in fp16.
	VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
						.shaderFloat16 = VK_TRUE};
	VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f12, .queueCreateInfoCount = 1,
				  .pQueueCreateInfos = &qi, .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts};
	vk(vkCreateDevice(phys, &dci, NULL, &dev), "vkCreateDevice");
	vkGetDeviceQueue(dev, qf, 0, &queue);
	VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				       .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf};
	vk(vkCreateCommandPool(dev, &pci, NULL, &pool), "vkCreateCommandPool");
	VkCommandBuffer cbs[3];
	VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
					   .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3};
	vk(vkAllocateCommandBuffers(dev, &cai, cbs), "vkAllocateCommandBuffers");
	cmd_pre = cbs[0], cmd_fin = cbs[1], cmd_once = cbs[2];
	VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	vk(vkCreateFence(dev, &fi, NULL, &fence), "vkCreateFence");

	const VkImageUsageFlags S = VK_IMAGE_USAGE_SAMPLED_BIT, ST = VK_IMAGE_USAGE_STORAGE_BIT;
	imgs[G_COLOR] = make_img(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, S);
	imgs[G_DEPTH] = make_img(VK_FORMAT_R32_SFLOAT, 4, S);
	imgs[G_MV] = make_img(VK_FORMAT_R16G16B16A16_SFLOAT, 8, S);
	imgs[G_HISTORY] = make_img(VK_FORMAT_R16G16B16A16_SFLOAT, 8, S | ST);
	imgs[G_RECURRENT] = make_img(VK_FORMAT_R8G8B8A8_UNORM, 4, S | ST);
	imgs[G_HR] = make_img(VK_FORMAT_R16G16B16A16_SFLOAT, 8, ST);
	staging = make_buf((VkDeviceSize)W * H * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	tensor = import_buf(tensor_fd, tensor_size);
	head = import_buf(head_fd, head_size);
	size_t wsize;
	void *w = load(data, "prepass_w.bin", &wsize);
	if (wsize != 1088) {
		fprintf(stderr, "fsr4-gpu: prepass_w.bin is not 1088 bytes\n");
		exit(1);
	}
	weights = make_buf(wsize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
	memcpy(weights.map, w, wsize);
	free(w);

	// Every image to GENERAL once.
	begin(cmd_once, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
	for (int i = 0; i < G_COUNT; i++) {
		VkImageMemoryBarrier ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
					   .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
					   .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
					   .newLayout = VK_IMAGE_LAYOUT_GENERAL,
					   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
					   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
					   .image = imgs[i].image,
					   .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
		vkCmdPipelineBarrier(cmd_once, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
				     0, NULL, 0, NULL, 1, &ib);
	}
	vk(vkEndCommandBuffer(cmd_once), "vkEndCommandBuffer");
	submit(cmd_once);

	// Samplers: nearest for texel fetches, linear clamp-to-edge for history
	// and Recurrent, as the reference samples them.
	VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
				   .magFilter = VK_FILTER_NEAREST,
				   .minFilter = VK_FILTER_NEAREST,
				   .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
				   .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
				   .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
	VkSampler nearest, linear;
	vk(vkCreateSampler(dev, &sci, NULL, &nearest), "vkCreateSampler");
	sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
	vk(vkCreateSampler(dev, &sci, NULL, &linear), "vkCreateSampler");

	VkDescriptorType types[11] = {
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,	   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,	   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
		VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
	VkDescriptorSetLayoutBinding lb[11];
	for (int i = 0; i < 11; i++)
		lb[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
	VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 11,
					       .pBindings = lb};
	VkDescriptorSetLayout dsl;
	vk(vkCreateDescriptorSetLayout(dev, &lci, NULL, &dsl), "vkCreateDescriptorSetLayout");
	VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 30 * 4};
	VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
					   .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
	VkPipelineLayout layout;
	vk(vkCreatePipelineLayout(dev, &plci, NULL, &layout), "vkCreatePipelineLayout");
	VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5},
				      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
				      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3}};
	VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
					   .poolSizeCount = 3, .pPoolSizes = ps};
	VkDescriptorPool dp;
	vk(vkCreateDescriptorPool(dev, &dpci, NULL, &dp), "vkCreateDescriptorPool");
	VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp,
					    .descriptorSetCount = 1, .pSetLayouts = &dsl};
	VkDescriptorSet set;
	vk(vkAllocateDescriptorSets(dev, &dsai, &set), "vkAllocateDescriptorSets");

	VkDescriptorImageInfo ii[11];
	VkDescriptorBufferInfo bi[11];
	VkWriteDescriptorSet wr[11];
	const int img_of[11] = {G_COLOR, G_DEPTH, G_MV, G_HISTORY, G_RECURRENT, -1, -1, G_HR, -1, G_HISTORY, G_RECURRENT};
	struct buf *buf_of[11] = {[5] = &weights, [6] = &tensor, [8] = &head};
	for (int i = 0; i < 11; i++) {
		wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i,
					       .descriptorCount = 1, .descriptorType = types[i]};
		if (img_of[i] >= 0) {
			ii[i] = (VkDescriptorImageInfo){i == 3 || i == 4 ? linear : nearest, imgs[img_of[i]].view,
							VK_IMAGE_LAYOUT_GENERAL};
			wr[i].pImageInfo = &ii[i];
		} else {
			bi[i] = (VkDescriptorBufferInfo){buf_of[i]->buffer, 0, VK_WHOLE_SIZE};
			wr[i].pBufferInfo = &bi[i];
		}
	}
	vkUpdateDescriptorSets(dev, 11, wr, 0, NULL);

	constants("cb_pre.bin", cb_pre);
	constants("cb_fin.bin", cb_fin);
	VkPipeline pre = pipeline(shaders, "prepass.spv", layout), fin = pipeline(shaders, "final.spv", layout);
	record(cmd_pre, pre, layout, set, cb_pre, W / 2 / 8, (H / 2 + 7) / 8);
	record(cmd_fin, fin, layout, set, cb_fin, W / 8, (H + 7) / 8);

	gpu_upload(G_COLOR, "color.bin");
	gpu_upload(G_DEPTH, "depth.bin");
	gpu_upload(G_MV, "mv.bin");
	gpu_upload(G_HISTORY, "history.bin");
	gpu_upload(G_RECURRENT, "recurrent.bin");
}

double gpu_prepass(void) { return submit(cmd_pre); }
double gpu_final(void) { return submit(cmd_fin); }
