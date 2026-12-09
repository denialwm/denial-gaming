/* libVkLayer_denial_fsr4.so: Vulkan implicit layer bridging D3D12/Vulkan games
 * to fsr4-npud on the Hexagon NPU.
 *
 * - Zero overhead when inactive (no FSR4 context created).
 * - Works identically on aarch64 (native / denial-wine) and x86_64 (FEX / Proton).
 * - Splits a single recorded VkCommandBuffer at FSR4 dispatch into:
 *     seg0: [game scene] -> exposure.comp -> prepass.comp -> dma-buf flush
 *     NPU:  background thread waits on timeline sem, calls @denial-fsr4-npu RUN,
 *           signals timeline sem
 *     seg1: dma-buf inv -> final.comp -> [rcas.comp] -> [game UI/post]
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include "npud-proto.h"
#include "fsr4_vk_ctl.h"
#include "fsr4_cap.h"
#include "../shaders/fsr4_shaders_spv.h"

#define MAX_INSTS       16
#define MAX_DEVS        16
#define MAX_CTXS        16
#define MAX_TAG_BINDS   32
#define MAX_SPLIT_JOBS  16
#define DS_RING         4
#define NPU_JOB_RING    8
#define VIEW_TABLE_INIT 1024
#define CB_TABLE_INIT   512

struct fsr4_inst {
	void *key;
	VkInstance inst;
	PFN_vkGetInstanceProcAddr next_gipa;
	PFN_vkDestroyInstance DestroyInstance;
	PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
	PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
	PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
	PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
};

struct view_info {
	VkImageView view;
	VkImage image;
	VkFormat format;
	VkImageSubresourceRange range;
	int used;
};

struct tag_bind {
	VkBuffer tag_buf;
	VkImageView views[5]; /* color, depth, mv, game_expo, output */
	int used;
};

struct cb_state {
	VkCommandBuffer logical;
	VkCommandPool pool;
	VkCommandBuffer pre_cbs[NPUD_MAX_SLOTS - 1]; /* strips 1..n-1 prepass */
	VkCommandBuffer fin_cbs[NPUD_MAX_SLOTS - 1]; /* strips 0..n-2 final */
	VkCommandBuffer seg1;     /* final(n-1) + rcas + post-FSR4 game commands */
	VkCommandBuffer active;   /* logical or seg1 */
	VkCommandBufferUsageFlags begin_flags;
	int has_split;
	uint32_t split_strips;
	struct fsr4_ctx *split_ctx;
	int dump_idx;
	struct fsr4_vk_dispatch_params dump_params;
	int used;
};

struct npu_job {
	uint32_t n_strips;
	uint64_t v_pre[NPUD_MAX_SLOTS];
	uint64_t v_post[NPUD_MAX_SLOTS];
	int dump_idx;
	struct fsr4_vk_dispatch_params dump_params;
};

struct fsr4_buf {
	VkBuffer buf;
	VkDeviceMemory mem;
	void *map;
	VkDeviceSize size;
};

struct fsr4_img {
	VkImage img;
	VkDeviceMemory mem;
	VkImageView view;
	VkImageView nearest_view;
	VkFormat format;
};

struct fsr4_dev;

struct fsr4_ctx {
	struct fsr4_dev *dev;
	uint64_t token;
	VkShaderModule mod_handle; /* real dummy VkShaderModule returned to caller */
	uint32_t out_w, out_h;
	uint32_t tw, th;
	uint32_t n_strips;
	uint32_t strip_h;
	uint32_t strip_y0[NPUD_MAX_SLOTS];
	uint32_t valid_y0[NPUD_MAX_SLOTS];
	uint32_t valid_y1[NPUD_MAX_SLOTS];
	uint32_t static_flags;
	int npu_fd;
	int db_fd;
	struct npud_doorbell *db;
	uint32_t db_seq;

	struct fsr4_buf tensor_buf[NPUD_MAX_SLOTS];
	struct fsr4_buf head_buf[NPUD_MAX_SLOTS];
	struct fsr4_buf weights_buf;
	struct fsr4_buf expo_buf;
	struct fsr4_buf dump_buf;

	struct fsr4_img history;
	struct fsr4_img recurrent;
	struct fsr4_img hr;
	struct fsr4_img dummy_expo;
	int internal_initialized;

	VkSampler nearest_sampler;
	VkSampler linear_sampler;
	VkDescriptorSetLayout dsl;
	VkPipelineLayout pipe_layout;
	VkDescriptorPool dpool;
	VkDescriptorSet dsets[DS_RING][NPUD_MAX_SLOTS];
	uint32_t ds_cursor;

	VkPipeline pipe_exposure;
	VkPipeline pipe_prepass;
	VkPipeline pipe_final;
	VkPipeline pipe_rcas;
	VkPipeline pipe_dump_in;

	/* Frame Generation (RIFE v4.22-lite on Hexagon v81 NPU) fields */
	int is_fg;
	VkPipeline pipe_fg_down;
	VkPipeline pipe_fg_warp;
	struct fsr4_img fg_prev;
	int fg_prev_valid;

	VkSemaphore sem_pre;   /* GPU signals when prepass(s) completes */
	VkSemaphore sem_post;  /* NPU signals when NPU(s) completes */
	uint64_t sem_pre_val;
	uint64_t sem_post_val;

	pthread_t worker;
	pthread_mutex_t job_mu;
	pthread_cond_t job_cv;
	pthread_cond_t dump_cv;
	struct npu_job jobs[NPU_JOB_RING];
	int job_head, job_tail, job_count;
	int worker_stop;
	int worker_started;
	uint64_t dispatch_count;
	uint64_t npu_frames;
	double npu_ms_acc;
	double wait_ms_acc;
	struct timespec last_stat_ts;

	char dump_dir[256];
	int dump_target;
	int dump_written;
	int dump_armed;
	int dump_busy;

	int profile_on;
	VkQueryPool profile_pool;
	double ts_period_ms;
	uint64_t prof_frames;
	double prof_expo_ms;
	double prof_prepass_ms;
	double prof_gap_ms;
	double prof_final_ms;
	double prof_rcas_ms;
	double prof_npu_dsp_ms;
	double prof_npu_ipc_ms;
	double prof_wait_ms;
	double prof_strip_wait[NPUD_MAX_SLOTS];
	double prof_strip_dsp[NPUD_MAX_SLOTS];
	uint64_t prof_npu_cnt;
};

/* Forward declarations needed by generated vk_cmd_wrappers.inc */
static struct fsr4_dev *fsr4_dev_from_handle(void *h);
static VkCommandBuffer fsr4_active_cb(struct fsr4_dev *d, VkCommandBuffer cb);

/* Include auto-generated dispatch struct & wrappers after struct fsr4_dev forward decl?
 * We need struct fsr4_cmd_dispatch inside struct fsr4_dev, so declare dispatch table first
 * via a tiny trick: include wrappers after struct fsr4_dev definition.
 * Actually gen_cmd_wrappers.py emits struct fsr4_cmd_dispatch + wrappers together, so
 * put struct fsr4_cmd_dispatch inside a forward-included or split form?
 * Even simpler: forward declare only the helper functions, and define struct fsr4_dev
 * with `struct fsr4_cmd_dispatch *cmd_next;`? No, inline struct is faster if we declare
 * struct fsr4_dev after struct fsr4_cmd_dispatch! Wait: wrap_vkCmd* accesses d->cmd_next.
 * So we can keep `cmd_next` fetched via a 1-line helper `fsr4_cmd_next(d)` or put
 * gen_cmd_wrappers.py's struct at the top. Let's check: wrap_vkCmd* only accesses `d->cmd_next`.
 */

/* We'll define fsr4_dev below and include vk_cmd_wrappers.inc right after it,
 * storing `void *cmd_next_storage` or splitting struct fsr4_cmd_dispatch?
 * Better: update gen_cmd_wrappers.py? No need, just use a helper or generate two
 * sections guarded by macros FSR4_CMD_DECLS / FSR4_CMD_IMPL! Let's check if
 * gen_cmd_wrappers.py is ours -- YES, we literally just wrote it!
 */
#define FSR4_CMD_DECLS
#include "vk_cmd_wrappers.inc"
#undef FSR4_CMD_DECLS

struct fsr4_dev {
	void *key;
	VkDevice dev;
	VkPhysicalDevice phys;
	struct fsr4_inst *inst;
	PFN_vkGetDeviceProcAddr next_gdpa;

	/* Core device functions used by the layer */
	PFN_vkDestroyDevice DestroyDevice;
	PFN_vkCreateShaderModule CreateShaderModule;
	PFN_vkDestroyShaderModule DestroyShaderModule;
	PFN_vkCreateImageView CreateImageView;
	PFN_vkDestroyImageView DestroyImageView;
	PFN_vkCreateBuffer CreateBuffer;
	PFN_vkDestroyBuffer DestroyBuffer;
	PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
	PFN_vkAllocateMemory AllocateMemory;
	PFN_vkFreeMemory FreeMemory;
	PFN_vkBindBufferMemory BindBufferMemory;
	PFN_vkMapMemory MapMemory;
	PFN_vkCreateImage CreateImage;
	PFN_vkDestroyImage DestroyImage;
	PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
	PFN_vkBindImageMemory BindImageMemory;
	PFN_vkCreateSampler CreateSampler;
	PFN_vkDestroySampler DestroySampler;
	PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout;
	PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
	PFN_vkCreatePipelineLayout CreatePipelineLayout;
	PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
	PFN_vkCreateDescriptorPool CreateDescriptorPool;
	PFN_vkDestroyDescriptorPool DestroyDescriptorPool;
	PFN_vkAllocateDescriptorSets AllocateDescriptorSets;
	PFN_vkUpdateDescriptorSets UpdateDescriptorSets;
	PFN_vkCreateComputePipelines CreateComputePipelines;
	PFN_vkDestroyPipeline DestroyPipeline;
	PFN_vkCreateSemaphore CreateSemaphore;
	PFN_vkDestroySemaphore DestroySemaphore;
	PFN_vkWaitSemaphores WaitSemaphores;
	PFN_vkSignalSemaphore SignalSemaphore;
	PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
	PFN_vkFreeCommandBuffers FreeCommandBuffers;
	PFN_vkBeginCommandBuffer BeginCommandBuffer;
	PFN_vkEndCommandBuffer EndCommandBuffer;
	PFN_vkResetCommandBuffer ResetCommandBuffer;
	PFN_vkResetCommandPool ResetCommandPool;
	PFN_vkDestroyCommandPool DestroyCommandPool;
	PFN_vkQueueSubmit QueueSubmit;
	PFN_vkQueueSubmit2 QueueSubmit2;
	PFN_vkQueueSubmit2 QueueSubmit2KHR;
	PFN_vkDeviceWaitIdle DeviceWaitIdle;
	PFN_vkGetMemoryFdPropertiesKHR GetMemoryFdPropertiesKHR;
	PFN_vkCmdUpdateBuffer CmdUpdateBuffer;
	PFN_vkCreateQueryPool CreateQueryPool;
	PFN_vkDestroyQueryPool DestroyQueryPool;
	PFN_vkGetQueryPoolResults GetQueryPoolResults;

	struct fsr4_cmd_dispatch cmd_next;

	int has_dmabuf;
	int has_timeline;
	int has_fp16;

	pthread_mutex_t mu;
	struct fsr4_ctx *ctxs[MAX_CTXS];
	struct tag_bind tag_binds[MAX_TAG_BINDS];

	struct view_info *views;
	size_t view_cap;

	struct cb_state *cbs;
	size_t cb_cap;

	/* Fast lock-free split lookup for active recording command buffers */
	_Atomic int active_splits;
	struct {
		VkCommandBuffer logical;
		VkCommandBuffer seg1;
	} split_map[MAX_SPLIT_JOBS];
};

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static struct fsr4_inst *g_insts[MAX_INSTS];
static struct fsr4_dev *g_devs[MAX_DEVS];
static _Atomic(struct fsr4_dev *) g_single_dev = NULL;
static _Atomic int g_dev_count = 0;

static struct fsr4_inst *inst_from_handle(void *h)
{
	void *key = *(void **)h;
	pthread_mutex_lock(&g_mu);
	for (int i = 0; i < MAX_INSTS; i++) {
		if (g_insts[i] && g_insts[i]->key == key) {
			struct fsr4_inst *r = g_insts[i];
			pthread_mutex_unlock(&g_mu);
			return r;
		}
	}
	pthread_mutex_unlock(&g_mu);
	return NULL;
}

static struct fsr4_dev *fsr4_dev_from_handle(void *h)
{
	void *key = *(void **)h;
	if (__builtin_expect(atomic_load_explicit(&g_dev_count, memory_order_relaxed) == 1, 1)) {
		struct fsr4_dev *sd = atomic_load_explicit(&g_single_dev, memory_order_acquire);
		if (__builtin_expect(sd && sd->key == key, 1))
			return sd;
	}
	pthread_mutex_lock(&g_mu);
	for (int i = 0; i < MAX_DEVS; i++) {
		if (g_devs[i] && g_devs[i]->key == key) {
			struct fsr4_dev *r = g_devs[i];
			pthread_mutex_unlock(&g_mu);
			return r;
		}
	}
	pthread_mutex_unlock(&g_mu);
	return NULL;
}

static VkCommandBuffer fsr4_active_cb(struct fsr4_dev *d, VkCommandBuffer cb)
{
	if (__builtin_expect(atomic_load_explicit(&d->active_splits, memory_order_relaxed) == 0, 1))
		return cb;
	pthread_mutex_lock(&d->mu);
	for (int i = 0; i < MAX_SPLIT_JOBS; i++) {
		if (d->split_map[i].logical == cb) {
			VkCommandBuffer seg1 = d->split_map[i].seg1;
			pthread_mutex_unlock(&d->mu);
			return seg1;
		}
	}
	pthread_mutex_unlock(&d->mu);
	return cb;
}

#define FSR4_CMD_IMPL
#include "vk_cmd_wrappers.inc"
#undef FSR4_CMD_IMPL

/* ---- Socket IPC to @denial-fsr4-npu ---- */

static int read_full(int fd, void *buf, size_t len)
{
	uint8_t *p = buf;
	while (len > 0) {
		ssize_t n = recv(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (n == 0)
			return -EPIPE;
		p += n;
		len -= (size_t)n;
	}
	return 0;
}

static int write_full(int fd, const void *buf, size_t len)
{
	const uint8_t *p = buf;
	while (len > 0) {
		ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		p += n;
		len -= (size_t)n;
	}
	return 0;
}

static int recv_rsp_fds(int fd, struct npud_rsp *rsp, int *fds, int max_fds, int *got_fds)
{
	struct iovec iov = {.iov_base = rsp, .iov_len = sizeof(*rsp)};
	union {
		char buf[CMSG_SPACE(sizeof(int) * 20)];
		struct cmsghdr align;
	} cbuf;
	struct msghdr msg;
	memset(&msg, 0, sizeof(msg));
	msg.msg_iov = &iov;
	msg.msg_iovlen = 1;
	msg.msg_control = cbuf.buf;
	msg.msg_controllen = sizeof(cbuf.buf);
	ssize_t n;
	do {
		n = recvmsg(fd, &msg, 0);
	} while (n < 0 && errno == EINTR);
	if (n <= 0)
		return n < 0 ? -errno : -EPIPE;
	if ((size_t)n < sizeof(*rsp)) {
		int rc = read_full(fd, (uint8_t *)rsp + n, sizeof(*rsp) - (size_t)n);
		if (rc < 0)
			return rc;
	}
	int nf = 0;
	for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
		if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
			int count = (int)((cm->cmsg_len - CMSG_LEN(0)) / sizeof(int));
			if (count > max_fds)
				count = max_fds;
			memcpy(fds, CMSG_DATA(cm), (size_t)count * sizeof(int));
			nf = count;
		}
	}
	if (got_fds)
		*got_fds = nf;
	return 0;
}

static int npu_connect(void)
{
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return -errno;
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	addr.sun_path[0] = '\0';
	size_t nlen = strlen(NPUD_SOCK_NAME);
	memcpy(addr.sun_path + 1, NPUD_SOCK_NAME, nlen);
	socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + nlen);
	if (connect(fd, (struct sockaddr *)&addr, alen) < 0) {
		int e = -errno;
		close(fd);
		return e;
	}
	return fd;
}

static int load_local_prepass_weights(uint8_t out[1088])
{
	const char *env = getenv("DENIAL_FSR4_WEIGHTS");
	char home_path[512] = {0};
	const char *home = getenv("HOME");
	if (home && home[0])
		snprintf(home_path, sizeof(home_path), "%s/.local/share/denial-fsr4/weights.bin", home);
	const char *cands[] = {
		env,
		home_path[0] ? home_path : NULL,
		"/var/lib/fsr4-npud/weights.bin",
		"/home/logix/.local/share/denial-fsr4/weights.bin",
	};
	for (int i = 0; i < 4; i++) {
		if (!cands[i] || !cands[i][0])
			continue;
		FILE *f = fopen(cands[i], "rb");
		if (!f)
			continue;
		size_t n = fread(out, 1, 1088, f);
		fclose(f);
		if (n == 1088)
			return 0;
	}
	return -ENOENT;
}

/* ---- Per-device lookup tables (caller holds d->mu) ---- */

static size_t ptr_hash(uint64_t v)
{
	v ^= v >> 33;
	v *= 0xff51afd7ed558ccdULL;
	v ^= v >> 33;
	v *= 0xc4ceb9fe1a85ec53ULL;
	v ^= v >> 33;
	return (size_t)v;
}

static void view_table_put(struct fsr4_dev *d, VkImageView view, VkImage img,
			   VkFormat fmt, VkImageSubresourceRange range)
{
	if (!d->views) {
		d->view_cap = VIEW_TABLE_INIT;
		d->views = calloc(d->view_cap, sizeof(*d->views));
		if (!d->views)
			return;
	}
	size_t mask = d->view_cap - 1;
	size_t idx = ptr_hash((uint64_t)(uintptr_t)view) & mask;
	for (size_t n = 0; n < d->view_cap; n++) {
		struct view_info *e = &d->views[(idx + n) & mask];
		if (!e->used || e->view == view) {
			e->view = view;
			e->image = img;
			e->format = fmt;
			e->range = range;
			e->used = 1;
			return;
		}
	}
	/* Grow if full */
	size_t ncap = d->view_cap * 2;
	struct view_info *nv = calloc(ncap, sizeof(*nv));
	if (!nv)
		return;
	for (size_t i = 0; i < d->view_cap; i++) {
		if (d->views[i].used) {
			size_t ni = ptr_hash((uint64_t)(uintptr_t)d->views[i].view) & (ncap - 1);
			while (nv[ni].used)
				ni = (ni + 1) & (ncap - 1);
			nv[ni] = d->views[i];
		}
	}
	free(d->views);
	d->views = nv;
	d->view_cap = ncap;
	view_table_put(d, view, img, fmt, range);
}

static struct view_info *view_table_get(struct fsr4_dev *d, VkImageView view)
{
	if (!d->views || !view)
		return NULL;
	size_t mask = d->view_cap - 1;
	size_t idx = ptr_hash((uint64_t)(uintptr_t)view) & mask;
	for (size_t n = 0; n < d->view_cap; n++) {
		struct view_info *e = &d->views[(idx + n) & mask];
		if (!e->used)
			return NULL;
		if (e->view == view)
			return e;
	}
	return NULL;
}

static void view_table_del(struct fsr4_dev *d, VkImageView view)
{
	if (!d->views || !view)
		return;
	/* Linear rehash delete */
	size_t mask = d->view_cap - 1;
	size_t idx = ptr_hash((uint64_t)(uintptr_t)view) & mask;
	for (size_t n = 0; n < d->view_cap; n++) {
		size_t pos = (idx + n) & mask;
		if (!d->views[pos].used)
			return;
		if (d->views[pos].view == view) {
			d->views[pos].used = 0;
			/* Reinsert following cluster */
			size_t cur = (pos + 1) & mask;
			while (d->views[cur].used) {
				struct view_info tmp = d->views[cur];
				d->views[cur].used = 0;
				view_table_put(d, tmp.view, tmp.image, tmp.format, tmp.range);
				cur = (cur + 1) & mask;
			}
			return;
		}
	}
}

static struct cb_state *cb_table_get_or_add(struct fsr4_dev *d, VkCommandBuffer cb, int create)
{
	if (!d->cbs) {
		if (!create)
			return NULL;
		d->cb_cap = CB_TABLE_INIT;
		d->cbs = calloc(d->cb_cap, sizeof(*d->cbs));
		if (!d->cbs)
			return NULL;
	}
	size_t mask = d->cb_cap - 1;
	size_t idx = ptr_hash((uint64_t)(uintptr_t)cb) & mask;
	for (size_t n = 0; n < d->cb_cap; n++) {
		struct cb_state *e = &d->cbs[(idx + n) & mask];
		if (!e->used) {
			if (!create)
				return NULL;
			memset(e, 0, sizeof(*e));
			e->logical = cb;
			e->active = cb;
			e->used = 1;
			return e;
		}
		if (e->logical == cb)
			return e;
	}
	if (!create)
		return NULL;
	size_t ncap = d->cb_cap * 2;
	struct cb_state *nc = calloc(ncap, sizeof(*nc));
	if (!nc)
		return NULL;
	for (size_t i = 0; i < d->cb_cap; i++) {
		if (d->cbs[i].used) {
			size_t ni = ptr_hash((uint64_t)(uintptr_t)d->cbs[i].logical) & (ncap - 1);
			while (nc[ni].used)
				ni = (ni + 1) & (ncap - 1);
			nc[ni] = d->cbs[i];
		}
	}
	free(d->cbs);
	d->cbs = nc;
	d->cb_cap = ncap;
	return cb_table_get_or_add(d, cb, 1);
}

static void cb_table_del(struct fsr4_dev *d, VkCommandBuffer cb)
{
	if (!d->cbs || !cb)
		return;
	size_t mask = d->cb_cap - 1;
	size_t idx = ptr_hash((uint64_t)(uintptr_t)cb) & mask;
	for (size_t n = 0; n < d->cb_cap; n++) {
		size_t pos = (idx + n) & mask;
		if (!d->cbs[pos].used)
			return;
		if (d->cbs[pos].logical == cb) {
			d->cbs[pos].used = 0;
			size_t cur = (pos + 1) & mask;
			while (d->cbs[cur].used) {
				struct cb_state tmp = d->cbs[cur];
				d->cbs[cur].used = 0;
				struct cb_state *dst = cb_table_get_or_add(d, tmp.logical, 1);
				if (dst)
					*dst = tmp;
				cur = (cur + 1) & mask;
			}
			return;
		}
	}
}

static void split_map_add(struct fsr4_dev *d, VkCommandBuffer logical, VkCommandBuffer seg1)
{
	for (int i = 0; i < MAX_SPLIT_JOBS; i++) {
		if (d->split_map[i].logical == logical) {
			d->split_map[i].seg1 = seg1;
			return;
		}
	}
	for (int i = 0; i < MAX_SPLIT_JOBS; i++) {
		if (d->split_map[i].logical == VK_NULL_HANDLE) {
			d->split_map[i].logical = logical;
			d->split_map[i].seg1 = seg1;
			atomic_fetch_add_explicit(&d->active_splits, 1, memory_order_release);
			return;
		}
	}
}

static void split_map_remove(struct fsr4_dev *d, VkCommandBuffer logical)
{
	for (int i = 0; i < MAX_SPLIT_JOBS; i++) {
		if (d->split_map[i].logical == logical) {
			d->split_map[i].logical = VK_NULL_HANDLE;
			d->split_map[i].seg1 = VK_NULL_HANDLE;
			atomic_fetch_sub_explicit(&d->active_splits, 1, memory_order_release);
			return;
		}
	}
}

/* ---- Vulkan resource helpers ---- */

static int find_mem_type(struct fsr4_dev *d, uint32_t bits, VkMemoryPropertyFlags want)
{
	VkPhysicalDeviceMemoryProperties mp;
	d->inst->GetPhysicalDeviceMemoryProperties(d->phys, &mp);
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
			return (int)i;
	}
	return -1;
}

static VkResult make_host_buf(struct fsr4_dev *d, VkDeviceSize size, VkBufferUsageFlags usage,
			      struct fsr4_buf *b)
{
	memset(b, 0, sizeof(*b));
	b->size = size;
	VkBufferCreateInfo bi = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	VkResult r = d->CreateBuffer(d->dev, &bi, NULL, &b->buf);
	if (r != VK_SUCCESS)
		return r;
	VkMemoryRequirements mr;
	d->GetBufferMemoryRequirements(d->dev, b->buf, &mr);
	int mt = find_mem_type(d, mr.memoryTypeBits,
			       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	if (mt < 0)
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = mr.size,
		.memoryTypeIndex = (uint32_t)mt,
	};
	r = d->AllocateMemory(d->dev, &ai, NULL, &b->mem);
	if (r != VK_SUCCESS)
		return r;
	r = d->BindBufferMemory(d->dev, b->buf, b->mem, 0);
	if (r != VK_SUCCESS)
		return r;
	return d->MapMemory(d->dev, b->mem, 0, size, 0, &b->map);
}

static VkResult import_dmabuf(struct fsr4_dev *d, int fd, VkDeviceSize size, VkDeviceSize alloc_size,
			      struct fsr4_buf *b)
{
	memset(b, 0, sizeof(*b));
	b->size = size;
	VkExternalMemoryBufferCreateInfo ext = {
		.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
	};
	VkBufferCreateInfo bi = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.pNext = &ext,
		.size = size,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	VkResult r = d->CreateBuffer(d->dev, &bi, NULL, &b->buf);
	if (r != VK_SUCCESS)
		return r;
	VkMemoryRequirements mr;
	d->GetBufferMemoryRequirements(d->dev, b->buf, &mr);
	VkMemoryFdPropertiesKHR fp = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
	r = d->GetMemoryFdPropertiesKHR(d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp);
	if (r != VK_SUCCESS)
		return r;
	int mt = find_mem_type(d, mr.memoryTypeBits & fp.memoryTypeBits, 0);
	if (mt < 0)
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	int dup_fd = dup(fd);
	if (dup_fd < 0)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	VkImportMemoryFdInfoKHR imp = {
		.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
		.fd = dup_fd,
	};
	VkDeviceSize asz = mr.size > alloc_size ? mr.size : alloc_size;
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &imp,
		.allocationSize = asz,
		.memoryTypeIndex = (uint32_t)mt,
	};
	r = d->AllocateMemory(d->dev, &ai, NULL, &b->mem);
	if (r != VK_SUCCESS) {
		close(dup_fd);
		return r;
	}
	return d->BindBufferMemory(d->dev, b->buf, b->mem, 0);
}

static VkResult make_internal_img(struct fsr4_dev *d, uint32_t w, uint32_t h,
				  VkFormat fmt, VkImageUsageFlags usage, struct fsr4_img *im)
{
	memset(im, 0, sizeof(*im));
	im->format = fmt;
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
	VkResult r = d->CreateImage(d->dev, &ii, NULL, &im->img);
	if (r != VK_SUCCESS)
		return r;
	VkMemoryRequirements mr;
	d->GetImageMemoryRequirements(d->dev, im->img, &mr);
	int mt = find_mem_type(d, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (mt < 0)
		mt = find_mem_type(d, mr.memoryTypeBits, 0);
	if (mt < 0)
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = mr.size,
		.memoryTypeIndex = (uint32_t)mt,
	};
	r = d->AllocateMemory(d->dev, &ai, NULL, &im->mem);
	if (r != VK_SUCCESS)
		return r;
	r = d->BindImageMemory(d->dev, im->img, im->mem, 0);
	if (r != VK_SUCCESS)
		return r;
	VkImageViewCreateInfo vi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = im->img,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = fmt,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	return d->CreateImageView(d->dev, &vi, NULL, &im->view);
}

static VkResult make_compute_pipe(struct fsr4_dev *d, const uint32_t *code, size_t code_bytes,
				  VkPipelineLayout layout, VkPipeline *out)
{
	VkShaderModuleCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code_bytes,
		.pCode = code,
	};
	VkShaderModule mod = VK_NULL_HANDLE;
	VkResult r = d->CreateShaderModule(d->dev, &sci, NULL, &mod);
	if (r != VK_SUCCESS)
		return r;
	VkComputePipelineCreateInfo pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = mod,
			.pName = "main",
		},
		.layout = layout,
	};
	r = d->CreateComputePipelines(d->dev, VK_NULL_HANDLE, 1, &pci, NULL, out);
	d->DestroyShaderModule(d->dev, mod, NULL);
	return r;
}

static void destroy_buf(struct fsr4_dev *d, struct fsr4_buf *b)
{
	if (b->buf)
		d->DestroyBuffer(d->dev, b->buf, NULL);
	if (b->mem)
		d->FreeMemory(d->dev, b->mem, NULL);
	memset(b, 0, sizeof(*b));
}

static void destroy_img(struct fsr4_dev *d, struct fsr4_img *im)
{
	if (im->view)
		d->DestroyImageView(d->dev, im->view, NULL);
	if (im->img)
		d->DestroyImage(d->dev, im->img, NULL);
	if (im->mem)
		d->FreeMemory(d->dev, im->mem, NULL);
	memset(im, 0, sizeof(*im));
}

/* ---- Background NPU worker thread per FSR4 context ---- */

static int npu_run_strip(struct fsr4_ctx *ctx, uint32_t slot, double *dsp_ms_out)
{
	if (ctx->db) {
		struct npud_doorbell *db = ctx->db;
		uint32_t seq = ++ctx->db_seq;
		__atomic_store_n(&db->slot, slot, __ATOMIC_RELAXED);
		__atomic_store_n(&db->req_seq, seq, __ATOMIC_SEQ_CST);
		if (__atomic_load_n(&db->daemon_sleeping, __ATOMIC_SEQ_CST))
			syscall(SYS_futex, &db->req_seq, FUTEX_WAKE, 1, NULL, NULL, 0);

		/* Sleep in futex_wait while the NPU executes the strip (~0.43 ms) so we
		 * never burn an emulated x86_64 CPU core busy-spinning under FEX. */
		while (__atomic_load_n(&db->rsp_seq, __ATOMIC_ACQUIRE) != seq) {
			__atomic_store_n(&db->client_sleeping, 1u, __ATOMIC_SEQ_CST);
			if (__atomic_load_n(&db->rsp_seq, __ATOMIC_SEQ_CST) != seq) {
				struct timespec wts = {.tv_sec = 1, .tv_nsec = 0};
				syscall(SYS_futex, &db->rsp_seq, FUTEX_WAIT, seq - 1u, &wts, NULL, 0);
			}
			__atomic_store_n(&db->client_sleeping, 0u, __ATOMIC_RELEASE);
		}
		*dsp_ms_out = db->time_ns * 1e-6;
		return db->status;
	}
	if (ctx->npu_fd >= 0) {
		struct npud_req req = {.op = NPUD_OP_RUN};
		struct npud_rsp rsp;
		if (write_full(ctx->npu_fd, &req, sizeof(req)) < 0 ||
		    recv_rsp_fds(ctx->npu_fd, &rsp, NULL, 0, NULL) < 0 ||
		    rsp.status != 0)
			return -EIO;
		*dsp_ms_out = rsp.time_ns * 1e-6;
		return 0;
	}
	return -EINVAL;
}

static void *npu_worker_main(void *arg)
{
	struct fsr4_ctx *ctx = arg;
	struct fsr4_dev *d = ctx->dev;
	for (;;) {
		pthread_mutex_lock(&ctx->job_mu);
		while (ctx->job_count == 0 && !ctx->worker_stop)
			pthread_cond_wait(&ctx->job_cv, &ctx->job_mu);
		if (ctx->job_count == 0 && ctx->worker_stop) {
			pthread_mutex_unlock(&ctx->job_mu);
			break;
		}
		struct npu_job job = ctx->jobs[ctx->job_head];
		ctx->job_head = (ctx->job_head + 1) % NPU_JOB_RING;
		ctx->job_count--;
		pthread_mutex_unlock(&ctx->job_mu);

		double frame_wait_ms = 0.0, frame_ipc_ms = 0.0, frame_dsp_ms = 0.0;
		struct timespec tw0, tw1, tr1;
		for (uint32_t s = 0; s < job.n_strips; s++) {
			clock_gettime(CLOCK_MONOTONIC, &tw0);
			VkSemaphoreWaitInfo wi = {
				.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
				.semaphoreCount = 1,
				.pSemaphores = &ctx->sem_pre,
				.pValues = &job.v_pre[s],
			};
			VkResult wr = d->WaitSemaphores(d->dev, &wi, UINT64_MAX);
			clock_gettime(CLOCK_MONOTONIC, &tw1);
			if (s == 0 && wr == VK_SUCCESS && job.dump_idx >= 0 && ctx->dump_buf.map) {
				const uint32_t *u = (const uint32_t *)ctx->dump_buf.map;
				uint32_t rw = u[0], rh = u[1], ow = u[2], oh = u[3];
				uint32_t mvw = u[4], mvh = u[5];
				struct fsr4_cap_hdr hdr;
				memset(&hdr, 0, sizeof(hdr));
				memcpy(hdr.magic, FSR4_CAP_MAGIC, 8);
				hdr.frame_idx = (uint32_t)job.dump_idx;
				hdr.out_w = ow;
				hdr.out_h = oh;
				hdr.rw = rw;
				hdr.rh = rh;
				hdr.mv_w = mvw;
				hdr.mv_h = mvh;
				hdr.static_flags = ctx->static_flags;
				memcpy(&hdr.game_expo, &u[6], 4);
				memcpy(&hdr.expo_curr, &u[7], 4);
				memcpy(&hdr.expo_prev, &u[8], 4);
				hdr.params = job.dump_params;

				char path[320];
				snprintf(path, sizeof(path), "%s/frame_%03d.bin", ctx->dump_dir, job.dump_idx);
				FILE *fp = fopen(path, "wb");
				if (fp) {
					size_t color_bytes = (size_t)rw * rh * 8u;
					size_t depth_bytes = (size_t)rw * rh * 4u;
					size_t mv_bytes    = (size_t)mvw * mvh * 4u;
					const uint8_t *base = (const uint8_t *)(u + 16);
					fwrite(&hdr, sizeof(hdr), 1, fp);
					fwrite(base, 1, color_bytes + depth_bytes + mv_bytes, fp);
					fclose(fp);
					FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
					if (lf) {
						fprintf(lf, "[pid=%d] captured %s (%ux%u -> %ux%u, mv=%ux%u, gexp=%.4f)\n",
							(int)getpid(), path, rw, rh, ow, oh, mvw, mvh, hdr.game_expo);
						fclose(lf);
					}
				}
				pthread_mutex_lock(&ctx->job_mu);
				ctx->dump_busy = 0;
				pthread_cond_broadcast(&ctx->dump_cv);
				pthread_mutex_unlock(&ctx->job_mu);
			}
			double dsp_ms = 0.0;
			if (wr == VK_SUCCESS) {
				if (npu_run_strip(ctx, s, &dsp_ms) < 0)
					fprintf(stderr, "vk-fsr4: NPU strip %u failed\n", s);
			}
			clock_gettime(CLOCK_MONOTONIC, &tr1);

			VkSemaphoreSignalInfo si = {
				.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
				.semaphore = ctx->sem_post,
				.value = job.v_post[s],
			};
			d->SignalSemaphore(d->dev, &si);

			double sw = (tw1.tv_sec - tw0.tv_sec) * 1e3 + (tw1.tv_nsec - tw0.tv_nsec) * 1e-6;
			double si_ms = (tr1.tv_sec - tw1.tv_sec) * 1e3 + (tr1.tv_nsec - tw1.tv_nsec) * 1e-6;
			frame_wait_ms += sw;
			frame_ipc_ms  += si_ms;
			frame_dsp_ms  += dsp_ms;
			if (ctx->profile_on && ctx->npu_frames >= 12) {
				ctx->prof_strip_wait[s] += sw;
				ctx->prof_strip_dsp[s]  += dsp_ms;
			}
		}

		ctx->npu_frames++;
		ctx->wait_ms_acc += frame_wait_ms;
		ctx->npu_ms_acc  += frame_ipc_ms;
		if (ctx->profile_on && ctx->npu_frames > 12) {
			ctx->prof_npu_dsp_ms += frame_dsp_ms;
			ctx->prof_npu_ipc_ms += frame_ipc_ms;
			ctx->prof_wait_ms += frame_wait_ms;
			ctx->prof_npu_cnt++;
		}
		if (ctx->npu_frames == 1) {
			ctx->last_stat_ts = tr1;
		} else if ((ctx->npu_frames % 60) == 0) {
			double wall_s = (tr1.tv_sec - ctx->last_stat_ts.tv_sec) +
					(tr1.tv_nsec - ctx->last_stat_ts.tv_nsec) * 1e-9;
			double fps = wall_s > 0.001 ? 60.0 / wall_s : 0.0;
			FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
			if (lf) {
				fprintf(lf, "[pid=%d] %s %llu frames: %.1f fps, avg npu=%.2f ms, avg wait=%.2f ms (out=%ux%u tensor=%ux%u strips=%u)\n",
					(int)getpid(), ctx->is_fg ? "FG stats" : "stats",
					(unsigned long long)ctx->npu_frames, fps,
					ctx->npu_ms_acc / 60.0, ctx->wait_ms_acc / 60.0,
					ctx->out_w, ctx->out_h, ctx->tw, ctx->th, ctx->n_strips);
				fclose(lf);
			}
			ctx->npu_ms_acc = 0.0;
			ctx->wait_ms_acc = 0.0;
			ctx->last_stat_ts = tr1;
		}
	}
	return NULL;
}

static void fsr4_ctx_destroy(struct fsr4_ctx *ctx)
{
	if (!ctx)
		return;
	struct fsr4_dev *d = ctx->dev;
	if (ctx->worker_started) {
		pthread_mutex_lock(&ctx->job_mu);
		ctx->worker_stop = 1;
		ctx->dump_busy = 0;
		pthread_cond_broadcast(&ctx->job_cv);
		pthread_cond_broadcast(&ctx->dump_cv);
		pthread_mutex_unlock(&ctx->job_mu);
		pthread_join(ctx->worker, NULL);
	}
	pthread_cond_destroy(&ctx->dump_cv);
	pthread_cond_destroy(&ctx->job_cv);
	pthread_mutex_destroy(&ctx->job_mu);

	if (d->DeviceWaitIdle)
		d->DeviceWaitIdle(d->dev);

	if (ctx->profile_on && ctx->prof_frames > 0) {
		double nf = (double)ctx->prof_frames;
		double nn = ctx->prof_npu_cnt > 0 ? (double)ctx->prof_npu_cnt : 1.0;
		double tot = (ctx->prof_expo_ms + ctx->prof_prepass_ms + ctx->prof_gap_ms + ctx->prof_final_ms + ctx->prof_rcas_ms) / nf;
		fprintf(stderr,
			"vk-fsr4 PROFILE (%llu GPU / %llu NPU steady frames, %u strips of %ux%u):\n"
			"  exposure:    %.3f ms\n"
			"  prepass[0]:  %.3f ms\n"
			"  overlap_mid: %.3f ms  (npu_dsp=%.3f ms, npu_ipc=%.3f ms, wait=%.3f ms)\n"
			"  final[last]: %.3f ms\n"
			"  rcas:        %.3f ms\n"
			"  TOTAL GPU-END-TO-END: %.3f ms\n",
			(unsigned long long)ctx->prof_frames, (unsigned long long)ctx->prof_npu_cnt,
			ctx->n_strips, ctx->tw, ctx->strip_h,
			ctx->prof_expo_ms / nf,
			ctx->prof_prepass_ms / nf,
			ctx->prof_gap_ms / nf,
			ctx->prof_npu_dsp_ms / nn,
			ctx->prof_npu_ipc_ms / nn,
			ctx->prof_wait_ms / nn,
			ctx->prof_final_ms / nf,
			ctx->prof_rcas_ms / nf,
			tot);
		for (uint32_t s = 0; s < ctx->n_strips; s++)
			fprintf(stderr, "    strip[%u]: wait=%.3f ms, dsp=%.3f ms\n",
				s, ctx->prof_strip_wait[s] / nn, ctx->prof_strip_dsp[s] / nn);
	}
	if (ctx->profile_pool)
		d->DestroyQueryPool(d->dev, ctx->profile_pool, NULL);

	if (ctx->pipe_exposure) d->DestroyPipeline(d->dev, ctx->pipe_exposure, NULL);
	if (ctx->pipe_prepass)  d->DestroyPipeline(d->dev, ctx->pipe_prepass, NULL);
	if (ctx->pipe_final)    d->DestroyPipeline(d->dev, ctx->pipe_final, NULL);
	if (ctx->pipe_rcas)     d->DestroyPipeline(d->dev, ctx->pipe_rcas, NULL);
	if (ctx->pipe_dump_in)  d->DestroyPipeline(d->dev, ctx->pipe_dump_in, NULL);
	if (ctx->pipe_fg_down)  d->DestroyPipeline(d->dev, ctx->pipe_fg_down, NULL);
	if (ctx->pipe_fg_warp)  d->DestroyPipeline(d->dev, ctx->pipe_fg_warp, NULL);
	if (ctx->dpool)         d->DestroyDescriptorPool(d->dev, ctx->dpool, NULL);
	if (ctx->pipe_layout)   d->DestroyPipelineLayout(d->dev, ctx->pipe_layout, NULL);
	if (ctx->dsl)           d->DestroyDescriptorSetLayout(d->dev, ctx->dsl, NULL);
	if (ctx->nearest_sampler) d->DestroySampler(d->dev, ctx->nearest_sampler, NULL);
	if (ctx->linear_sampler)  d->DestroySampler(d->dev, ctx->linear_sampler, NULL);
	if (ctx->sem_pre)       d->DestroySemaphore(d->dev, ctx->sem_pre, NULL);
	if (ctx->sem_post)      d->DestroySemaphore(d->dev, ctx->sem_post, NULL);

	destroy_img(d, &ctx->history);
	destroy_img(d, &ctx->recurrent);
	destroy_img(d, &ctx->hr);
	destroy_img(d, &ctx->dummy_expo);
	destroy_img(d, &ctx->fg_prev);
	for (uint32_t s = 0; s < NPUD_MAX_SLOTS; s++) {
		destroy_buf(d, &ctx->tensor_buf[s]);
		destroy_buf(d, &ctx->head_buf[s]);
	}
	destroy_buf(d, &ctx->weights_buf);
	destroy_buf(d, &ctx->expo_buf);
	destroy_buf(d, &ctx->dump_buf);

	if (ctx->db) {
		__atomic_store_n(&ctx->db->stop, 1u, __ATOMIC_RELEASE);
		__atomic_fetch_add(&ctx->db->req_seq, 1u, __ATOMIC_RELEASE);
		syscall(SYS_futex, &ctx->db->req_seq, FUTEX_WAKE, 1, NULL, NULL, 0);
		munmap(ctx->db, 4096);
	}
	if (ctx->db_fd >= 0)
		close(ctx->db_fd);
	if (ctx->npu_fd >= 0)
		close(ctx->npu_fd);
	fprintf(stderr, "vk-fsr4: destroyed context %ux%u (tensor %ux%u)\n",
		ctx->out_w, ctx->out_h, ctx->tw, ctx->th);
	free(ctx);
}

static VkResult fsr4_ctx_create(struct fsr4_dev *d, const struct fsr4_vk_create_blob *blob,
				VkShaderModule *out_mod)
{
	if (!d->has_dmabuf || !d->has_timeline || !d->has_fp16 ||
	    !d->GetMemoryFdPropertiesKHR || !d->WaitSemaphores || !d->SignalSemaphore) {
		fprintf(stderr, "vk-fsr4: missing required Vulkan features (dmabuf=%d timeline=%d fp16=%d)\n",
			d->has_dmabuf, d->has_timeline, d->has_fp16);
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}
	if (blob->out_w < 32 || blob->out_h < 32 || blob->out_w > 4096 || blob->out_h > 4096)
		return VK_ERROR_INITIALIZATION_FAILED;

	uint32_t tw = ((blob->out_w + 7u) / 8u) * 4u;
	uint32_t th = ((blob->out_h + 7u) / 8u) * 4u;

	int npu_fd = npu_connect();
	if (npu_fd < 0) {
		fprintf(stderr, "vk-fsr4: @%s unavailable (%s); falling back\n",
			NPUD_SOCK_NAME, strerror(-npu_fd));
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}

	uint8_t prepass_w[1088];
	if (blob->weights_len == NPUD_FSR4_WEIGHTS_SIZE) {
		memcpy(prepass_w, blob->weights, 1088);
	} else if (blob->weights_len == 0) {
		if (load_local_prepass_weights(prepass_w) < 0) {
			fprintf(stderr, "vk-fsr4: weights_len=0 and no local weights.bin found\n");
			close(npu_fd);
			return VK_ERROR_EXTENSION_NOT_PRESENT;
		}
	} else {
		close(npu_fd);
		return VK_ERROR_INITIALIZATION_FAILED;
	}

	/* Choose zero-spill horizontal strip count (target tw * strip_h <= 112000 for peak HTP throughput) */
	uint32_t n_strips = 1u;
	uint32_t strip_h = th;
	const char *env_strips = getenv("DENIAL_FSR4_STRIPS");
	if (env_strips && atoi(env_strips) >= 1 && atoi(env_strips) <= (int)NPUD_MAX_SLOTS) {
		n_strips = (uint32_t)atoi(env_strips);
	} else if ((uint64_t)tw * th > 112000ULL) {
		uint32_t max_sh = (112000u / tw) & ~15u;
		if (max_sh < 64u) max_sh = 64u;
		uint32_t eff = max_sh > 16u ? (max_sh - 8u) : max_sh;
		n_strips = (th + eff - 1u) / eff;
		if (n_strips < 2u) n_strips = 2u;
		if (n_strips > NPUD_MAX_SLOTS) n_strips = NPUD_MAX_SLOTS;
	}
	if (n_strips > 1u) {
		uint32_t tile_h = (th + n_strips - 1u) / n_strips;
		uint32_t halo = 4u; /* 4 tensor rows = 8 output pixels per seam */
		/* Align strip_h to a multiple of 16 for optimal Hexagon HMX/HVX tile scheduling! */
		strip_h = ((tile_h + 2u * halo + 15u) & ~15u);
		if (strip_h > th) strip_h = th;
	}

	struct npud_req req = {
		.op = NPUD_OP_INIT_FSR4_STRIP,
		.flags = (blob->weights_len & 0x00ffffffu) | (n_strips << 24),
		.tw = tw,
		.th = strip_h,
	};
	if (write_full(npu_fd, &req, sizeof(req)) < 0 ||
	    (blob->weights_len > 0 && write_full(npu_fd, blob->weights, blob->weights_len) < 0)) {
		close(npu_fd);
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}
	struct npud_rsp rsp;
	int want_fds = (int)(2u * n_strips + 1u);
	int fds[NPUD_MAX_SLOTS * 2 + 1];
	for (int i = 0; i < (int)(NPUD_MAX_SLOTS * 2 + 1); i++) fds[i] = -1;
	int nfds = 0;
	if (recv_rsp_fds(npu_fd, &rsp, fds, want_fds, &nfds) < 0 || rsp.status != 0 || nfds != want_fds) {
		fprintf(stderr, "vk-fsr4: NPU INIT_STRIP %ux%u x%u failed (status=%d nfds=%d/%d)\n",
			tw, strip_h, n_strips, rsp.status, nfds, want_fds);
		for (int i = 0; i < nfds; i++) if (fds[i] >= 0) close(fds[i]);
		close(npu_fd);
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}

	struct fsr4_ctx *ctx = calloc(1, sizeof(*ctx));
	if (!ctx) {
		for (int i = 0; i < nfds; i++) if (fds[i] >= 0) close(fds[i]);
		close(npu_fd);
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	}
	ctx->dev = d;
	ctx->token = blob->ctx_token;
	ctx->out_w = blob->out_w;
	ctx->out_h = blob->out_h;
	ctx->tw = tw;
	ctx->th = th;
	ctx->n_strips = n_strips;
	ctx->strip_h = strip_h;
	for (uint32_t s = 0; s < n_strips; s++) {
		uint32_t v0 = (s * th) / n_strips;
		uint32_t v1 = ((s + 1u) * th) / n_strips;
		uint32_t y0 = 0;
		if (n_strips > 1u) {
			uint32_t extra = strip_h > (v1 - v0) ? (strip_h - (v1 - v0)) : 0u;
			uint32_t top = extra / 2u;
			y0 = v0 > top ? (v0 - top) : 0u;
			if (y0 + strip_h > th)
				y0 = th - strip_h;
		}
		ctx->strip_y0[s] = y0;
		ctx->valid_y0[s] = v0;
		ctx->valid_y1[s] = v1;
	}
	ctx->static_flags = blob->flags;
	ctx->npu_fd = npu_fd;
	VkResult r = VK_ERROR_OUT_OF_HOST_MEMORY;
	ctx->db_fd = fds[2 * n_strips];
	ctx->db = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->db_fd, 0);
	if (ctx->db == MAP_FAILED) {
		ctx->db = NULL;
		for (uint32_t i = 0; i < 2 * n_strips; i++) close(fds[i]);
		goto fail;
	}
	pthread_mutex_init(&ctx->job_mu, NULL);
	pthread_cond_init(&ctx->job_cv, NULL);
	pthread_cond_init(&ctx->dump_cv, NULL);
	const char *ddir = getenv("DENIAL_FSR4_DUMP_DIR");
	if (ddir && ddir[0]) {
		snprintf(ctx->dump_dir, sizeof(ctx->dump_dir), "%s", ddir);
		mkdir(ctx->dump_dir, 0755);
		const char *df = getenv("DENIAL_FSR4_DUMP_FRAMES");
		ctx->dump_target = (df && atoi(df) > 0) ? atoi(df) : 12;
	}

	r = VK_SUCCESS;
	for (uint32_t s = 0; s < n_strips; s++) {
		if (r == VK_SUCCESS)
			r = import_dmabuf(d, fds[s], rsp.tensor_bytes, rsp.alloc_tensor, &ctx->tensor_buf[s]);
		if (r == VK_SUCCESS)
			r = import_dmabuf(d, fds[n_strips + s], rsp.head_bytes, rsp.alloc_head, &ctx->head_buf[s]);
		close(fds[s]);
		close(fds[n_strips + s]);
	}
	if (r != VK_SUCCESS)
		goto fail;

	r = make_host_buf(d, 1088, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ctx->weights_buf);
	if (r != VK_SUCCESS)
		goto fail;
	memcpy(ctx->weights_buf.map, prepass_w, 1088);

	r = make_host_buf(d, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ctx->expo_buf);
	if (r != VK_SUCCESS)
		goto fail;
	float init_ex[2] = {
		blob->init_expo[0] > 0.0f ? blob->init_expo[0] : 1.0f,
		blob->init_expo[1] > 0.0f ? blob->init_expo[1] : 1.0f,
	};
	memcpy(ctx->expo_buf.map, init_ex, sizeof(init_ex));

	const VkImageUsageFlags S = VK_IMAGE_USAGE_SAMPLED_BIT, ST = VK_IMAGE_USAGE_STORAGE_BIT;
	const VkImageUsageFlags X = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	if ((r = make_internal_img(d, blob->out_w, blob->out_h, VK_FORMAT_A2B10G10R10_UNORM_PACK32, S | ST | X, &ctx->history)) != VK_SUCCESS ||
	    (r = make_internal_img(d, blob->out_w, blob->out_h, VK_FORMAT_R8G8B8A8_UNORM, S | ST | X, &ctx->recurrent)) != VK_SUCCESS ||
	    (r = make_internal_img(d, blob->out_w, blob->out_h, VK_FORMAT_A2B10G10R10_UNORM_PACK32, ST | X, &ctx->hr)) != VK_SUCCESS ||
	    (r = make_internal_img(d, 1, 1, VK_FORMAT_R32_SFLOAT, S | X, &ctx->dummy_expo)) != VK_SUCCESS)
		goto fail;

	VkSamplerCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	if ((r = d->CreateSampler(d->dev, &sci, NULL, &ctx->nearest_sampler)) != VK_SUCCESS)
		goto fail;
	sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
	if ((r = d->CreateSampler(d->dev, &sci, NULL, &ctx->linear_sampler)) != VK_SUCCESS)
		goto fail;

	static const VkDescriptorType dtypes[16] = {
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 0 color */
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 1 depth */
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 2 mv */
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 3 history (linear) */
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 4 recurrent (linear) */
		VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         /* 5 prepass weights (UBO -> constant file!) */
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         /* 6 tensor */
		VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          /* 7 hr */
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         /* 8 head */
		VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          /* 9 history_img */
		VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          /* 10 recurrent_img */
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         /* 11 expo_buf */
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 12 game_expo_tex */
		VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          /* 13 output_img */
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, /* 14 history_nearest_tex */
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         /* 15 dump_buf */
	};
	VkDescriptorSetLayoutBinding lb[16];
	for (int i = 0; i < 16; i++)
		lb[i] = (VkDescriptorSetLayoutBinding){(uint32_t)i, dtypes[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
	VkDescriptorSetLayoutCreateInfo lci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 16,
		.pBindings = lb,
	};
	if ((r = d->CreateDescriptorSetLayout(d->dev, &lci, NULL, &ctx->dsl)) != VK_SUCCESS)
		goto fail;

	VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
	VkPipelineLayoutCreateInfo plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &ctx->dsl,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pcr,
	};
	if ((r = d->CreatePipelineLayout(d->dev, &plci, NULL, &ctx->pipe_layout)) != VK_SUCCESS)
		goto fail;

	if (ctx->dump_dir[0]) {
		VkDeviceSize dsz = (VkDeviceSize)blob->out_w * blob->out_h * 16u + 256u;
		if ((r = make_host_buf(d, dsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ctx->dump_buf)) != VK_SUCCESS)
			goto fail;
	}

	uint32_t total_sets = DS_RING * n_strips;
	VkDescriptorPoolSize ps[4] = {
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 7 * total_sets},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1 * total_sets},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         4 * total_sets},
		{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          4 * total_sets},
	};
	VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = total_sets,
		.poolSizeCount = 4,
		.pPoolSizes = ps,
	};
	if ((r = d->CreateDescriptorPool(d->dev, &dpci, NULL, &ctx->dpool)) != VK_SUCCESS)
		goto fail;

	VkDescriptorSetLayout dsls[DS_RING * NPUD_MAX_SLOTS];
	VkDescriptorSet flat_sets[DS_RING * NPUD_MAX_SLOTS];
	for (uint32_t i = 0; i < total_sets; i++)
		dsls[i] = ctx->dsl;
	VkDescriptorSetAllocateInfo dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = ctx->dpool,
		.descriptorSetCount = total_sets,
		.pSetLayouts = dsls,
	};
	if ((r = d->AllocateDescriptorSets(d->dev, &dsai, flat_sets)) != VK_SUCCESS)
		goto fail;
	for (uint32_t ring = 0; ring < DS_RING; ring++)
		for (uint32_t s = 0; s < n_strips; s++)
			ctx->dsets[ring][s] = flat_sets[ring * n_strips + s];

	/* Pre-populate static internal bindings on all ring x strip sets */
	for (uint32_t ring = 0; ring < DS_RING; ring++) {
		for (uint32_t s = 0; s < n_strips; s++) {
			VkDescriptorSet ds_cur = ctx->dsets[ring][s];
			VkDescriptorImageInfo i3 = {ctx->linear_sampler, ctx->history.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorImageInfo i4 = {ctx->linear_sampler, ctx->recurrent.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorBufferInfo b5 = {ctx->weights_buf.buf, 0, VK_WHOLE_SIZE};
			VkDescriptorBufferInfo b6 = {ctx->tensor_buf[s].buf, 0, VK_WHOLE_SIZE};
			VkDescriptorImageInfo i7 = {VK_NULL_HANDLE, ctx->hr.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorBufferInfo b8 = {ctx->head_buf[s].buf, 0, VK_WHOLE_SIZE};
			VkDescriptorImageInfo i9 = {VK_NULL_HANDLE, ctx->history.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorImageInfo i10 = {VK_NULL_HANDLE, ctx->recurrent.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorBufferInfo b11 = {ctx->expo_buf.buf, 0, VK_WHOLE_SIZE};
			VkDescriptorImageInfo i12 = {ctx->nearest_sampler, ctx->dummy_expo.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorImageInfo i14 = {ctx->nearest_sampler, ctx->history.view, VK_IMAGE_LAYOUT_GENERAL};
			VkDescriptorBufferInfo b15 = {ctx->dump_buf.buf ? ctx->dump_buf.buf : ctx->expo_buf.buf, 0, VK_WHOLE_SIZE};
			VkWriteDescriptorSet wr[12] = {
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 3, 0, 1, dtypes[3], &i3, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 4, 0, 1, dtypes[4], &i4, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 5, 0, 1, dtypes[5], NULL, &b5, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 6, 0, 1, dtypes[6], NULL, &b6, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 7, 0, 1, dtypes[7], &i7, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 8, 0, 1, dtypes[8], NULL, &b8, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 9, 0, 1, dtypes[9], &i9, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 10, 0, 1, dtypes[10], &i10, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 11, 0, 1, dtypes[11], NULL, &b11, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 12, 0, 1, dtypes[12], &i12, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 14, 0, 1, dtypes[14], &i14, NULL, NULL},
				{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_cur, 15, 0, 1, dtypes[15], NULL, &b15, NULL},
			};
			d->UpdateDescriptorSets(d->dev, 12, wr, 0, NULL);
		}
	}

	if ((r = make_compute_pipe(d, fsr4_spv_exposure, fsr4_spv_exposure_size, ctx->pipe_layout, &ctx->pipe_exposure)) != VK_SUCCESS ||
	    (r = make_compute_pipe(d, fsr4_spv_prepass, fsr4_spv_prepass_size, ctx->pipe_layout, &ctx->pipe_prepass)) != VK_SUCCESS ||
	    (r = make_compute_pipe(d, fsr4_spv_final, fsr4_spv_final_size, ctx->pipe_layout, &ctx->pipe_final)) != VK_SUCCESS ||
	    (r = make_compute_pipe(d, fsr4_spv_rcas, fsr4_spv_rcas_size, ctx->pipe_layout, &ctx->pipe_rcas)) != VK_SUCCESS)
		goto fail;
	if (ctx->dump_buf.buf &&
	    (r = make_compute_pipe(d, fsr4_spv_dump_in, fsr4_spv_dump_in_size, ctx->pipe_layout, &ctx->pipe_dump_in)) != VK_SUCCESS)
		goto fail;

	VkSemaphoreTypeCreateInfo stci = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
		.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
		.initialValue = 0,
	};
	VkSemaphoreCreateInfo smci = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
		.pNext = &stci,
	};
	if ((r = d->CreateSemaphore(d->dev, &smci, NULL, &ctx->sem_pre)) != VK_SUCCESS ||
	    (r = d->CreateSemaphore(d->dev, &smci, NULL, &ctx->sem_post)) != VK_SUCCESS)
		goto fail;

	const char *prof_env = getenv("DENIAL_FSR4_PROFILE");
	if (prof_env && atoi(prof_env) > 0 && d->CreateQueryPool && d->GetQueryPoolResults &&
	    d->inst && d->inst->GetPhysicalDeviceProperties) {
		VkPhysicalDeviceProperties pp;
		d->inst->GetPhysicalDeviceProperties(d->phys, &pp);
		if (pp.limits.timestampPeriod > 0.0f) {
			VkQueryPoolCreateInfo qpci = {
				.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
				.queryType = VK_QUERY_TYPE_TIMESTAMP,
				.queryCount = 12,
			};
			if (d->CreateQueryPool(d->dev, &qpci, NULL, &ctx->profile_pool) == VK_SUCCESS) {
				ctx->profile_on = 1;
				ctx->ts_period_ms = (double)pp.limits.timestampPeriod * 1e-6;
			}
		}
	}

	/* Create a real tiny dummy VkShaderModule so winevulkan gets a valid native handle */
	VkShaderModuleCreateInfo dummy_sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = fsr4_spv_exposure_size,
		.pCode = fsr4_spv_exposure,
	};
	if ((r = d->CreateShaderModule(d->dev, &dummy_sci, NULL, &ctx->mod_handle)) != VK_SUCCESS)
		goto fail;

	if (pthread_create(&ctx->worker, NULL, npu_worker_main, ctx) != 0) {
		r = VK_ERROR_OUT_OF_HOST_MEMORY;
		d->DestroyShaderModule(d->dev, ctx->mod_handle, NULL);
		goto fail;
	}
	ctx->worker_started = 1;

	pthread_mutex_lock(&d->mu);
	int slot = -1;
	for (int i = 0; i < MAX_CTXS; i++) {
		if (!d->ctxs[i]) {
			d->ctxs[i] = ctx;
			slot = i;
			break;
		}
	}
	pthread_mutex_unlock(&d->mu);
	if (slot < 0) {
		r = VK_ERROR_TOO_MANY_OBJECTS;
		d->DestroyShaderModule(d->dev, ctx->mod_handle, NULL);
		goto fail;
	}

	*out_mod = ctx->mod_handle;
	fprintf(stderr, "vk-fsr4: created context %ux%u (tensor %ux%u, %u strips of %ux%u, npu init %.1f ms)\n",
		ctx->out_w, ctx->out_h, ctx->tw, ctx->th, ctx->n_strips, ctx->tw, ctx->strip_h, rsp.time_ns / 1e6);
	{
		FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
		if (lf) {
			fprintf(lf, "[pid=%d] created context %ux%u (tensor %ux%u, npu init %.1f ms)\n",
				getpid(), ctx->out_w, ctx->out_h, ctx->tw, ctx->th, rsp.time_ns / 1e6);
			fclose(lf);
		}
	}
	return VK_SUCCESS;

fail:
	fsr4_ctx_destroy(ctx);
	return r;
}

/* ---- Command recording helpers ---- */

static void emit_compute_barrier(struct fsr4_dev *d, VkCommandBuffer cb)
{
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
	};
	d->cmd_next.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
					 1, &mb, 0, NULL, 0, NULL);
}

static void emit_full_barrier(struct fsr4_dev *d, VkCommandBuffer cb)
{
	VkMemoryBarrier mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
	};
	d->cmd_next.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
					 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
					 1, &mb, 0, NULL, 0, NULL);
}

static void emit_img_transition(struct fsr4_dev *d, VkCommandBuffer cb, VkImage img,
				VkFormat fmt, VkImageSubresourceRange range,
				VkImageLayout old_l, VkImageLayout new_l)
{
	if (!img || old_l == new_l)
		return;
	if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
	    fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
	    fmt == VK_FORMAT_D16_UNORM_S8_UINT) {
		range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
	}
	VkImageMemoryBarrier ib = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
		.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
		.oldLayout = old_l,
		.newLayout = new_l,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = img,
		.subresourceRange = range,
	};
	d->cmd_next.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
					 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
					 0, NULL, 0, NULL, 1, &ib);
}

static void record_fsr4_split(struct fsr4_dev *d, VkCommandBuffer logical_cb,
			      VkBuffer tag_buf, const struct fsr4_vk_dispatch_params *p)
{
	pthread_mutex_lock(&d->mu);
	struct fsr4_ctx *ctx = NULL;
	for (int i = 0; i < MAX_CTXS; i++) {
		if (d->ctxs[i] && d->ctxs[i]->token == p->ctx_token) {
			ctx = d->ctxs[i];
			break;
		}
	}
	VkImageView views[5] = {0};
	int found_bind = 0;
	for (int i = 0; i < MAX_TAG_BINDS; i++) {
		if (d->tag_binds[i].used && d->tag_binds[i].tag_buf == tag_buf) {
			memcpy(views, d->tag_binds[i].views, sizeof(views));
			found_bind = 1;
			break;
		}
	}
	struct view_info vinfos[5];
	memset(vinfos, 0, sizeof(vinfos));
	for (int i = 0; i < 5; i++) {
		struct view_info *vi = view_table_get(d, views[i]);
		if (vi)
			vinfos[i] = *vi;
	}
	struct cb_state *cbs = cb_table_get_or_add(d, logical_cb, 1);
	if (!ctx || !found_bind || !cbs || !cbs->pool) {
		fprintf(stderr, "vk-fsr4: dispatch missing state (ctx=%p bind=%d cbs=%p pool=%p)\n",
			(void *)ctx, found_bind, (void *)cbs, cbs ? (void *)cbs->pool : NULL);
		pthread_mutex_unlock(&d->mu);
		return;
	}

	/* Lazily allocate seg1 + multi-strip aux command buffers from the same pool */
	uint32_t n_strips = ctx->n_strips;
	if (cbs->seg1 == VK_NULL_HANDLE) {
		VkCommandBufferAllocateInfo cai = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = cbs->pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		if (d->AllocateCommandBuffers(d->dev, &cai, &cbs->seg1) != VK_SUCCESS) {
			fprintf(stderr, "vk-fsr4: failed to allocate seg1 command buffer\n");
			pthread_mutex_unlock(&d->mu);
			return;
		}
	}
	if (n_strips > 1u && cbs->pre_cbs[0] == VK_NULL_HANDLE) {
		VkCommandBufferAllocateInfo cai = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = cbs->pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = n_strips - 1u,
		};
		if (d->AllocateCommandBuffers(d->dev, &cai, cbs->pre_cbs) != VK_SUCCESS ||
		    d->AllocateCommandBuffers(d->dev, &cai, cbs->fin_cbs) != VK_SUCCESS) {
			fprintf(stderr, "vk-fsr4: failed to allocate strip command buffers\n");
			pthread_mutex_unlock(&d->mu);
			return;
		}
	}
	VkCommandBuffer seg0 = cbs->active;
	VkCommandBuffer seg1 = cbs->seg1;
	VkCommandBuffer pre_cbs[NPUD_MAX_SLOTS - 1];
	VkCommandBuffer fin_cbs[NPUD_MAX_SLOTS - 1];
	memcpy(pre_cbs, cbs->pre_cbs, sizeof(pre_cbs));
	memcpy(fin_cbs, cbs->fin_cbs, sizeof(fin_cbs));
	VkCommandBufferUsageFlags bflags = cbs->begin_flags;
	uint32_t ring = ctx->ds_cursor++ % DS_RING;
	VkDescriptorSet ds_arr[NPUD_MAX_SLOTS];
	for (uint32_t s = 0; s < n_strips; s++)
		ds_arr[s] = ctx->dsets[ring][s];
	int need_init_internal = !ctx->internal_initialized;
	ctx->internal_initialized = 1;
	pthread_mutex_unlock(&d->mu);

	/* Update frame bindings on all strip descriptor sets in this ring slot */
	uint32_t eff_flags = p->flags | ctx->static_flags;
	VkImageLayout in_layouts[5] = {
		(VkImageLayout)p->color_layout,
		(VkImageLayout)p->depth_layout,
		(VkImageLayout)p->mv_layout,
		(VkImageLayout)p->expo_layout,
		(VkImageLayout)p->output_layout,
	};
	VkImageLayout work_layouts[5];
	for (int i = 0; i < 4; i++) {
		if (in_layouts[i] == VK_IMAGE_LAYOUT_GENERAL ||
		    in_layouts[i] == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
		    in_layouts[i] == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
		    in_layouts[i] == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL)
			work_layouts[i] = in_layouts[i];
		else
			work_layouts[i] = VK_IMAGE_LAYOUT_GENERAL;
	}
	work_layouts[4] = VK_IMAGE_LAYOUT_GENERAL;

	VkDescriptorImageInfo ii0 = {ctx->nearest_sampler, views[0], work_layouts[0]};
	VkDescriptorImageInfo ii1 = {ctx->nearest_sampler, views[1], work_layouts[1]};
	VkDescriptorImageInfo ii2 = {ctx->nearest_sampler, views[2], work_layouts[2]};
	VkDescriptorImageInfo ii12 = {
		ctx->nearest_sampler,
		(eff_flags & FSR4_FLAG_USE_GAME_EXPOSURE) && views[3] ? views[3] : ctx->dummy_expo.view,
		(eff_flags & FSR4_FLAG_USE_GAME_EXPOSURE) && views[3] ? work_layouts[3] : VK_IMAGE_LAYOUT_GENERAL,
	};
	VkDescriptorImageInfo ii13 = {VK_NULL_HANDLE, views[4], VK_IMAGE_LAYOUT_GENERAL};
	VkWriteDescriptorSet wr[5 * NPUD_MAX_SLOTS];
	for (uint32_t s = 0; s < n_strips; s++) {
		VkWriteDescriptorSet *w = &wr[s * 5u];
		w[0] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_arr[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii0, NULL, NULL};
		w[1] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_arr[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii1, NULL, NULL};
		w[2] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_arr[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii2, NULL, NULL};
		w[3] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_arr[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii12, NULL, NULL};
		w[4] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_arr[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii13, NULL, NULL};
	}
	d->UpdateDescriptorSets(d->dev, 5u * n_strips, wr, 0, NULL);

	/* Build 128-byte push constants template */
	struct {
		float cb[28];
		uint32_t tw, th;
		uint32_t flags, res;
	} pc;
	memcpy(pc.cb, p->cb, sizeof(pc.cb));
	pc.tw = ctx->tw;
	pc.th = ctx->th;
	pc.flags = eff_flags;
	pc.res = 0;

	uint32_t ow, oh, rw, rh;
	memcpy(&ow, &p->cb[16], 4);
	memcpy(&oh, &p->cb[17], 4);
	memcpy(&rw, &p->cb[19], 4);
	memcpy(&rh, &p->cb[20], 4);
	if (ow == 0 || ow > ctx->out_w) ow = ctx->out_w;
	if (oh == 0 || oh > ctx->out_h) oh = ctx->out_h;
	uint64_t dcnt = ctx->dispatch_count++;
	if (dcnt == 0) {
		FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
		if (lf) {
			fprintf(lf, "[pid=%d] first dispatch: render=%ux%u -> out=%ux%u (ctx=%ux%u tensor=%ux%u strips=%ux%u flags=0x%x sharp=%.3f)\n",
				(int)getpid(), rw, rh, ow, oh, ctx->out_w, ctx->out_h, ctx->tw, ctx->th,
				n_strips, ctx->strip_h, eff_flags, p->cb[24]);
			fclose(lf);
		}
	}

	uint32_t prof_base = 0;
	if (ctx->profile_on) {
		uint32_t cur_slot = (uint32_t)(dcnt & 1u);
		uint32_t prev_slot = cur_slot ^ 1u;
		prof_base = cur_slot * 6u;
		if (dcnt >= 14) {
			uint64_t ts[6] = {0};
			if (d->GetQueryPoolResults(d->dev, ctx->profile_pool, prev_slot * 6u, 6,
						   sizeof(ts), ts, sizeof(uint64_t),
						   VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
			    ts[5] >= ts[0]) {
				double pms = ctx->ts_period_ms;
				ctx->prof_expo_ms    += (double)(ts[1] - ts[0]) * pms;
				ctx->prof_prepass_ms += (double)(ts[2] - ts[1]) * pms;
				ctx->prof_gap_ms     += (double)(ts[3] - ts[2]) * pms;
				ctx->prof_final_ms   += (double)(ts[4] - ts[3]) * pms;
				ctx->prof_rcas_ms    += (double)(ts[5] - ts[4]) * pms;
				ctx->prof_frames++;
			}
		}
		d->cmd_next.vkCmdResetQueryPool(seg0, ctx->profile_pool, prof_base, 6);
	}

	/* ---- Record end of seg0: transitions + exposure + prepass(strip 0) ---- */
	if (need_init_internal) {
		VkImageSubresourceRange cr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
		emit_img_transition(d, seg0, ctx->history.img, ctx->history.format, cr, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
		emit_img_transition(d, seg0, ctx->recurrent.img, ctx->recurrent.format, cr, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
		emit_img_transition(d, seg0, ctx->hr.img, ctx->hr.format, cr, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
		emit_img_transition(d, seg0, ctx->dummy_expo.img, ctx->dummy_expo.format, cr, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
	}
	for (int i = 0; i < 5; i++) {
		if (i == 3 && !(eff_flags & FSR4_FLAG_USE_GAME_EXPOSURE))
			continue;
		if (vinfos[i].used && in_layouts[i] != work_layouts[i])
			emit_img_transition(d, seg0, vinfos[i].image, vinfos[i].format, vinfos[i].range, in_layouts[i], work_layouts[i]);
	}
	emit_full_barrier(d, seg0);

	/* Helper macro to set strip push constants for strip s */
#define SET_STRIP_PC(S) do { \
		uint32_t _sy0 = ctx->strip_y0[(S)]; \
		uint32_t _sh  = ctx->strip_h; \
		uint32_t _vy0 = ctx->valid_y0[(S)]; \
		memcpy(&pc.cb[25], &_sy0, 4); \
		memcpy(&pc.cb[26], &_sh,  4); \
		memcpy(&pc.cb[27], &_vy0, 4); \
		pc.res = ctx->valid_y1[(S)]; \
	} while (0)

	SET_STRIP_PC(0);
	d->cmd_next.vkCmdBindDescriptorSets(seg0, VK_PIPELINE_BIND_POINT_COMPUTE,
					    ctx->pipe_layout, 0, 1, &ds_arr[0], 0, NULL);
	d->cmd_next.vkCmdPushConstants(seg0, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &pc);

	int dump_idx = -1;
	if (ctx->pipe_dump_in && ctx->dump_written < ctx->dump_target) {
		if (!ctx->dump_armed && access("/tmp/fsr4-capture-go", F_OK) == 0) {
			unlink("/tmp/fsr4-capture-go");
			ctx->dump_armed = 1;
		}
		if (ctx->dump_armed) {
			pthread_mutex_lock(&ctx->job_mu);
			while (ctx->dump_busy && !ctx->worker_stop)
				pthread_cond_wait(&ctx->dump_cv, &ctx->job_mu);
			ctx->dump_busy = 1;
			dump_idx = ctx->dump_written++;
			pthread_mutex_unlock(&ctx->job_mu);

			uint32_t mvw = (eff_flags & FSR4_FLAG_MV_DISPLAY_RES) ? ow : rw;
			uint32_t mvh = (eff_flags & FSR4_FLAG_MV_DISPLAY_RES) ? oh : rh;
			uint32_t dw = rw > mvw ? rw : mvw;
			uint32_t dh = rh > mvh ? rh : mvh;
			d->cmd_next.vkCmdBindPipeline(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_dump_in);
			d->cmd_next.vkCmdDispatch(seg0, (dw + 7u) / 8u, (dh + 7u) / 8u, 1);
		}
	}

	if (ctx->profile_on)
		d->cmd_next.vkCmdWriteTimestamp(seg0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->profile_pool, prof_base + 0u);

	if (!(eff_flags & FSR4_FLAG_FIXED_EXPOSURE)) {
		d->cmd_next.vkCmdBindPipeline(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_exposure);
		d->cmd_next.vkCmdDispatch(seg0, 1, 1, 1);
		emit_compute_barrier(d, seg0);
	}

	if (ctx->profile_on)
		d->cmd_next.vkCmdWriteTimestamp(seg0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->profile_pool, prof_base + 1u);

	VkMemoryBarrier flush_mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT,
	};
	VkMemoryBarrier inv_mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
	};

	d->cmd_next.vkCmdBindPipeline(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_prepass);
	d->cmd_next.vkCmdDispatch(seg0, (ctx->tw + 7u) / 8u, (ctx->strip_h + 7u) / 8u, 1);
	d->cmd_next.vkCmdPipelineBarrier(seg0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
					 1, &flush_mb, 0, NULL, 0, NULL);
	if (ctx->profile_on)
		d->cmd_next.vkCmdWriteTimestamp(seg0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->profile_pool, prof_base + 2u);
	d->EndCommandBuffer(seg0);

	VkCommandBufferBeginInfo bi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = bflags,
	};

	/* ---- Record prepass(strips 1..n-1) in pre_cbs[0..n-2] ---- */
	for (uint32_t s = 1u; s < n_strips; s++) {
		VkCommandBuffer pcb = pre_cbs[s - 1u];
		d->BeginCommandBuffer(pcb, &bi);
		SET_STRIP_PC(s);
		d->cmd_next.vkCmdBindDescriptorSets(pcb, VK_PIPELINE_BIND_POINT_COMPUTE,
						    ctx->pipe_layout, 0, 1, &ds_arr[s], 0, NULL);
		d->cmd_next.vkCmdPushConstants(pcb, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &pc);
		d->cmd_next.vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_prepass);
		d->cmd_next.vkCmdDispatch(pcb, (ctx->tw + 7u) / 8u, (ctx->strip_h + 7u) / 8u, 1);
		d->cmd_next.vkCmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
						 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
						 1, &flush_mb, 0, NULL, 0, NULL);
		d->EndCommandBuffer(pcb);
	}

	/* ---- Record final(strips 0..n-2) + pipelined rcas(strips 0..n-2) in fin_cbs[0..n-2] ---- */
	uint32_t rcas_y0[NPUD_MAX_SLOTS], rcas_y1[NPUD_MAX_SLOTS];
	for (uint32_t s = 0u; s < n_strips; s++) {
		rcas_y0[s] = (s == 0u) ? 0u : rcas_y1[s - 1u];
		if (s + 1u < n_strips) {
			uint32_t lim = ctx->valid_y1[s] * 2u;
			rcas_y1[s] = lim > 8u ? ((lim - 1u) & ~7u) : 0u;
			if (rcas_y1[s] > oh) rcas_y1[s] = oh;
		} else {
			rcas_y1[s] = oh;
		}
	}

	for (uint32_t s = 0u; s + 1u < n_strips; s++) {
		VkCommandBuffer fcb = fin_cbs[s];
		d->BeginCommandBuffer(fcb, &bi);
		d->cmd_next.vkCmdPipelineBarrier(fcb, VK_PIPELINE_STAGE_HOST_BIT,
						 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
						 1, &inv_mb, 0, NULL, 0, NULL);
		SET_STRIP_PC(s);
		d->cmd_next.vkCmdBindDescriptorSets(fcb, VK_PIPELINE_BIND_POINT_COMPUTE,
						    ctx->pipe_layout, 0, 1, &ds_arr[s], 0, NULL);
		d->cmd_next.vkCmdPushConstants(fcb, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &pc);
		d->cmd_next.vkCmdBindPipeline(fcb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_final);
		uint32_t out_rows = (ctx->valid_y1[s] - ctx->valid_y0[s]) * 2u;
		d->cmd_next.vkCmdDispatch(fcb, (ow + 7u) / 8u, (out_rows + 7u) / 8u, 1);

		if ((eff_flags & FSR4_FLAG_ENABLE_SHARPENING) && rcas_y1[s] > rcas_y0[s]) {
			emit_compute_barrier(d, fcb);
			memcpy(&pc.cb[27], &rcas_y0[s], 4);
			pc.res = rcas_y1[s];
			d->cmd_next.vkCmdPushConstants(fcb, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &pc);
			d->cmd_next.vkCmdBindPipeline(fcb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_rcas);
			uint32_t rrows = rcas_y1[s] - rcas_y0[s];
			d->cmd_next.vkCmdDispatch(fcb, (ow + 15u) / 16u, (rrows + 7u) / 8u, 1);
		}
		d->EndCommandBuffer(fcb);
	}

	/* ---- Record start of seg1: final(last strip) + optional rcas(last strip) + layout restore ---- */
	uint32_t last_s = n_strips - 1u;
	d->BeginCommandBuffer(seg1, &bi);
	d->cmd_next.vkCmdPipelineBarrier(seg1, VK_PIPELINE_STAGE_HOST_BIT,
					 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
					 1, &inv_mb, 0, NULL, 0, NULL);
	if (ctx->profile_on)
		d->cmd_next.vkCmdWriteTimestamp(seg1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->profile_pool, prof_base + 3u);

	SET_STRIP_PC(last_s);
	d->cmd_next.vkCmdBindDescriptorSets(seg1, VK_PIPELINE_BIND_POINT_COMPUTE,
					    ctx->pipe_layout, 0, 1, &ds_arr[last_s], 0, NULL);
	d->cmd_next.vkCmdPushConstants(seg1, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &pc);
	d->cmd_next.vkCmdBindPipeline(seg1, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_final);
	{
		uint32_t out_rows = (ctx->valid_y1[last_s] - ctx->valid_y0[last_s]) * 2u;
		d->cmd_next.vkCmdDispatch(seg1, (ow + 7u) / 8u, (out_rows + 7u) / 8u, 1);
	}
#undef SET_STRIP_PC

	if (ctx->profile_on)
		d->cmd_next.vkCmdWriteTimestamp(seg1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->profile_pool, prof_base + 4u);

	if ((eff_flags & FSR4_FLAG_ENABLE_SHARPENING) && rcas_y1[last_s] > rcas_y0[last_s]) {
		emit_compute_barrier(d, seg1);
		memcpy(&pc.cb[27], &rcas_y0[last_s], 4);
		pc.res = rcas_y1[last_s];
		d->cmd_next.vkCmdPushConstants(seg1, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &pc);
		d->cmd_next.vkCmdBindPipeline(seg1, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_rcas);
		uint32_t rrows = rcas_y1[last_s] - rcas_y0[last_s];
		d->cmd_next.vkCmdDispatch(seg1, (ow + 15u) / 16u, (rrows + 7u) / 8u, 1);
	}
	if (ctx->profile_on)
		d->cmd_next.vkCmdWriteTimestamp(seg1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->profile_pool, prof_base + 5u);

	for (int i = 0; i < 5; i++) {
		if (i == 3 && !(eff_flags & FSR4_FLAG_USE_GAME_EXPOSURE))
			continue;
		if (vinfos[i].used && in_layouts[i] != work_layouts[i] && in_layouts[i] != VK_IMAGE_LAYOUT_UNDEFINED)
			emit_img_transition(d, seg1, vinfos[i].image, vinfos[i].format, vinfos[i].range, work_layouts[i], in_layouts[i]);
	}
	emit_full_barrier(d, seg1);

	pthread_mutex_lock(&d->mu);
	cbs->active = seg1;
	cbs->has_split = 1;
	cbs->split_strips = n_strips;
	cbs->split_ctx = ctx;
	cbs->dump_idx = dump_idx;
	if (dump_idx >= 0)
		cbs->dump_params = *p;
	split_map_add(d, logical_cb, seg1);
	pthread_mutex_unlock(&d->mu);
}

static void enqueue_npu_job(struct fsr4_ctx *ctx, int dump_idx, const struct fsr4_vk_dispatch_params *dp,
			    uint64_t v_pre_out[NPUD_MAX_SLOTS], uint64_t v_post_out[NPUD_MAX_SLOTS])
{
	pthread_mutex_lock(&ctx->job_mu);
	uint32_t ns = ctx->n_strips;
	struct npu_job j;
	memset(&j, 0, sizeof(j));
	j.n_strips = ns;
	j.dump_idx = dump_idx;
	if (dump_idx >= 0 && dp)
		j.dump_params = *dp;
	for (uint32_t s = 0; s < ns; s++) {
		j.v_pre[s] = ++ctx->sem_pre_val;
		j.v_post[s] = ++ctx->sem_post_val;
		v_pre_out[s] = j.v_pre[s];
		v_post_out[s] = j.v_post[s];
	}
	if (ctx->job_count < NPU_JOB_RING) {
		ctx->jobs[ctx->job_tail] = j;
		ctx->job_tail = (ctx->job_tail + 1) % NPU_JOB_RING;
		ctx->job_count++;
		pthread_cond_signal(&ctx->job_cv);
	} else {
		fprintf(stderr, "vk-fsr4: NPU job ring overflow!\n");
	}
	pthread_mutex_unlock(&ctx->job_mu);
}

static VkResult fg_ctx_create(struct fsr4_dev *d, const struct fg_vk_create_blob *blob,
			      VkShaderModule *out_mod)
{
	if (!d->has_dmabuf || !d->has_timeline ||
	    !d->GetMemoryFdPropertiesKHR || !d->WaitSemaphores || !d->SignalSemaphore)
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	if (blob->disp_w < 64 || blob->disp_h < 64 || blob->disp_w > 4096 || blob->disp_h > 4096)
		return VK_ERROR_INITIALIZATION_FAILED;

	uint32_t fw = 384u, fh = 256u;
	const char *env_res = getenv("DENIAL_FSR4_FG_RES");
	if (env_res && env_res[0]) {
		unsigned ew = 0, eh = 0;
		if (sscanf(env_res, "%ux%u", &ew, &eh) == 2 &&
		    ew >= 64 && eh >= 64 && ew <= 1024 && eh <= 1024 &&
		    (ew % 32u) == 0 && (eh % 32u) == 0) {
			fw = ew;
			fh = eh;
		}
	}

	int npu_fd = npu_connect();
	if (npu_fd < 0) {
		fprintf(stderr, "vk-fsr4: FG @%s unavailable (%s); falling back\n",
			NPUD_SOCK_NAME, strerror(-npu_fd));
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}

	struct npud_req req = {
		.op = NPUD_OP_INIT_FG,
		.flags = 0,
		.tw = fw,
		.th = fh,
	};
	struct npud_rsp rsp;
	int fds[3] = {-1, -1, -1};
	int nfds = 0;
	if (write_full(npu_fd, &req, sizeof(req)) < 0 ||
	    recv_rsp_fds(npu_fd, &rsp, fds, 3, &nfds) < 0 ||
	    rsp.status != 0 || nfds != 3) {
		fprintf(stderr, "vk-fsr4: NPU INIT_FG %ux%u failed (status=%d nfds=%d)\n",
			fw, fh, rsp.status, nfds);
		for (int i = 0; i < nfds; i++) if (fds[i] >= 0) close(fds[i]);
		close(npu_fd);
		return VK_ERROR_INITIALIZATION_FAILED;
	}

	struct fsr4_ctx *ctx = calloc(1, sizeof(*ctx));
	if (!ctx) {
		for (int i = 0; i < 3; i++) close(fds[i]);
		close(npu_fd);
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	}
	ctx->dev = d;
	ctx->is_fg = 1;
	ctx->token = blob->ctx_token;
	ctx->out_w = blob->disp_w;
	ctx->out_h = blob->disp_h;
	ctx->tw = fw;
	ctx->th = fh;
	ctx->n_strips = 1;
	ctx->strip_h = fh;
	ctx->static_flags = blob->flags;
	ctx->npu_fd = npu_fd;
	ctx->db_fd = fds[2];
	ctx->db = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->db_fd, 0);
	VkResult r = VK_ERROR_OUT_OF_HOST_MEMORY;
	if (ctx->db == MAP_FAILED) {
		ctx->db = NULL;
		close(fds[0]); close(fds[1]);
		goto fail;
	}
	pthread_mutex_init(&ctx->job_mu, NULL);
	pthread_cond_init(&ctx->job_cv, NULL);
	pthread_cond_init(&ctx->dump_cv, NULL);

	r = import_dmabuf(d, fds[0], rsp.tensor_bytes, rsp.alloc_tensor, &ctx->tensor_buf[0]);
	if (r == VK_SUCCESS)
		r = import_dmabuf(d, fds[1], rsp.head_bytes, rsp.alloc_head, &ctx->head_buf[0]);
	close(fds[0]);
	close(fds[1]);
	if (r != VK_SUCCESS)
		goto fail;

	VkSamplerCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	if ((r = d->CreateSampler(d->dev, &sci, NULL, &ctx->linear_sampler)) != VK_SUCCESS)
		goto fail;

	VkDescriptorSetLayoutBinding bnd[5] = {
		{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
		{4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	};
	VkDescriptorSetLayoutCreateInfo dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 5,
		.pBindings = bnd,
	};
	if ((r = d->CreateDescriptorSetLayout(d->dev, &dslci, NULL, &ctx->dsl)) != VK_SUCCESS)
		goto fail;

	VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 40};
	VkPipelineLayoutCreateInfo plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &ctx->dsl,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pcr,
	};
	if ((r = d->CreatePipelineLayout(d->dev, &plci, NULL, &ctx->pipe_layout)) != VK_SUCCESS)
		goto fail;

	VkDescriptorPoolSize ps[3] = {
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * DS_RING},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         2 * DS_RING},
		{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1 * DS_RING},
	};
	VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = DS_RING,
		.poolSizeCount = 3,
		.pPoolSizes = ps,
	};
	if ((r = d->CreateDescriptorPool(d->dev, &dpci, NULL, &ctx->dpool)) != VK_SUCCESS)
		goto fail;

	VkDescriptorSetLayout dsls[DS_RING];
	VkDescriptorSet flat_sets[DS_RING];
	for (uint32_t i = 0; i < DS_RING; i++) dsls[i] = ctx->dsl;
	VkDescriptorSetAllocateInfo dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = ctx->dpool,
		.descriptorSetCount = DS_RING,
		.pSetLayouts = dsls,
	};
	if ((r = d->AllocateDescriptorSets(d->dev, &dsai, flat_sets)) != VK_SUCCESS)
		goto fail;
	for (uint32_t ring = 0; ring < DS_RING; ring++) {
		ctx->dsets[ring][0] = flat_sets[ring];
		VkDescriptorBufferInfo b2 = {ctx->tensor_buf[0].buf, 0, VK_WHOLE_SIZE};
		VkDescriptorBufferInfo b3 = {ctx->head_buf[0].buf, 0, VK_WHOLE_SIZE};
		VkWriteDescriptorSet wr[2] = {
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, flat_sets[ring], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &b2, NULL},
			{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, flat_sets[ring], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &b3, NULL},
		};
		d->UpdateDescriptorSets(d->dev, 2, wr, 0, NULL);
	}

	if ((r = make_compute_pipe(d, fsr4_spv_fg_down, fsr4_spv_fg_down_size, ctx->pipe_layout, &ctx->pipe_fg_down)) != VK_SUCCESS ||
	    (r = make_compute_pipe(d, fsr4_spv_fg_warp, fsr4_spv_fg_warp_size, ctx->pipe_layout, &ctx->pipe_fg_warp)) != VK_SUCCESS)
		goto fail;

	VkSemaphoreTypeCreateInfo stci = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
		.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
		.initialValue = 0,
	};
	VkSemaphoreCreateInfo smci = {
		.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
		.pNext = &stci,
	};
	if ((r = d->CreateSemaphore(d->dev, &smci, NULL, &ctx->sem_pre)) != VK_SUCCESS ||
	    (r = d->CreateSemaphore(d->dev, &smci, NULL, &ctx->sem_post)) != VK_SUCCESS)
		goto fail;

	VkShaderModuleCreateInfo dummy_sci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = fsr4_spv_fg_down_size,
		.pCode = fsr4_spv_fg_down,
	};
	if ((r = d->CreateShaderModule(d->dev, &dummy_sci, NULL, &ctx->mod_handle)) != VK_SUCCESS)
		goto fail;

	if (pthread_create(&ctx->worker, NULL, npu_worker_main, ctx) != 0) {
		r = VK_ERROR_OUT_OF_HOST_MEMORY;
		d->DestroyShaderModule(d->dev, ctx->mod_handle, NULL);
		goto fail;
	}
	ctx->worker_started = 1;

	pthread_mutex_lock(&d->mu);
	int slot = -1;
	for (int i = 0; i < MAX_CTXS; i++) {
		if (!d->ctxs[i]) {
			d->ctxs[i] = ctx;
			slot = i;
			break;
		}
	}
	pthread_mutex_unlock(&d->mu);
	if (slot < 0) {
		r = VK_ERROR_TOO_MANY_OBJECTS;
		d->DestroyShaderModule(d->dev, ctx->mod_handle, NULL);
		goto fail;
	}

	*out_mod = ctx->mod_handle;
	fprintf(stderr, "vk-fsr4: created FG context %ux%u (flow %ux%u, npu init %.1f ms)\n",
		ctx->out_w, ctx->out_h, ctx->tw, ctx->th, rsp.time_ns / 1e6);
	{
		FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
		if (lf) {
			fprintf(lf, "[pid=%d] created FG context %ux%u (flow %ux%u, npu init %.1f ms)\n",
				getpid(), ctx->out_w, ctx->out_h, ctx->tw, ctx->th, rsp.time_ns / 1e6);
			fclose(lf);
		}
	}
	return VK_SUCCESS;

fail:
	fsr4_ctx_destroy(ctx);
	return r;
}

static void record_fg_split(struct fsr4_dev *d, VkCommandBuffer logical_cb,
			    VkBuffer tag_buf, const struct fg_vk_dispatch_params *p)
{
	pthread_mutex_lock(&d->mu);
	struct fsr4_ctx *ctx = NULL;
	for (int i = 0; i < MAX_CTXS; i++) {
		if (d->ctxs[i] && d->ctxs[i]->is_fg && d->ctxs[i]->token == p->ctx_token) {
			ctx = d->ctxs[i];
			break;
		}
	}
	VkImageView v_in = VK_NULL_HANDLE, v_out = VK_NULL_HANDLE;
	for (int i = 0; i < MAX_TAG_BINDS; i++) {
		if (d->tag_binds[i].used && d->tag_binds[i].tag_buf == tag_buf) {
			v_in  = d->tag_binds[i].views[FSR4_BIND_COLOR];
			v_out = d->tag_binds[i].views[FSR4_BIND_OUTPUT];
			break;
		}
	}
	struct view_info vi_in = {0}, vi_out = {0};
	if (v_in) {
		struct view_info *vi = view_table_get(d, v_in);
		if (vi) vi_in = *vi;
	}
	if (v_out) {
		struct view_info *vi = view_table_get(d, v_out);
		if (vi) vi_out = *vi;
	}
	struct cb_state *cbs = cb_table_get_or_add(d, logical_cb, 0);
	if (!ctx || !v_in || !v_out || !vi_in.used || !vi_out.used || !cbs || cbs->has_split) {
		fprintf(stderr, "vk-fsr4: FG dispatch skipped (ctx=%p in=%d out=%d cbs=%p)\n",
			(void *)ctx, vi_in.used, vi_out.used, (void *)cbs);
		pthread_mutex_unlock(&d->mu);
		return;
	}

	/* Lazily create fg_prev matching presentColor's exact VkFormat */
	if (!ctx->fg_prev.img || ctx->fg_prev.format != vi_in.format) {
		destroy_img(d, &ctx->fg_prev);
		ctx->fg_prev_valid = 0;
		if (make_internal_img(d, ctx->out_w, ctx->out_h, vi_in.format,
				      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
				      &ctx->fg_prev) != VK_SUCCESS) {
			fprintf(stderr, "vk-fsr4: failed to create fg_prev (fmt=%d)\n", vi_in.format);
			pthread_mutex_unlock(&d->mu);
			return;
		}
	}

	int do_reset = ((p->flags & FG_FLAG_RESET) != 0) || !ctx->fg_prev_valid;
	int first_prev_init = !ctx->fg_prev_valid;
	ctx->fg_prev_valid = 1;

	uint32_t disp_w = p->disp_w ? p->disp_w : ctx->out_w;
	uint32_t disp_h = p->disp_h ? p->disp_h : ctx->out_h;
	if (disp_w > ctx->out_w) disp_w = ctx->out_w;
	if (disp_h > ctx->out_h) disp_h = ctx->out_h;
	uint32_t rx = p->rect_x, ry = p->rect_y;
	uint32_t rw = p->rect_w ? p->rect_w : disp_w;
	uint32_t rh = p->rect_h ? p->rect_h : disp_h;
	if (rx >= disp_w) rx = 0;
	if (ry >= disp_h) ry = 0;
	if (rx + rw > disp_w) rw = disp_w - rx;
	if (ry + rh > disp_h) rh = disp_h - ry;

	uint32_t ring = ctx->ds_cursor++ % DS_RING;
	VkDescriptorSet ds = ctx->dsets[ring][0];
	VkCommandBuffer seg0 = cbs->active;
	VkCommandBuffer seg1 = VK_NULL_HANDLE;
	VkCommandBufferUsageFlags bflags = cbs->begin_flags;

	if (!do_reset) {
		if (cbs->seg1 == VK_NULL_HANDLE) {
			VkCommandBufferAllocateInfo cai = {
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = cbs->pool,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 1,
			};
			if (d->AllocateCommandBuffers(d->dev, &cai, &cbs->seg1) != VK_SUCCESS) {
				pthread_mutex_unlock(&d->mu);
				return;
			}
		}
		seg1 = cbs->seg1;
	}
	uint64_t fnum = ++ctx->dispatch_count;
	pthread_mutex_unlock(&d->mu);

	if (fnum == 1) {
		FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
		if (lf) {
			fprintf(lf, "[pid=%d] first FG dispatch: disp=%ux%u rect=%u,%u+%ux%u flow=%ux%u fmt=%d tf=%u\n",
				getpid(), disp_w, disp_h, rx, ry, rw, rh, ctx->tw, ctx->th,
				(int)vi_in.format, p->transfer_fn);
			fclose(lf);
		}
	}

	VkImageLayout in_lay  = (VkImageLayout)p->in_layout;
	VkImageLayout out_lay = (VkImageLayout)p->out_layout;
	VkImageSubresourceRange color_sr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

	VkDescriptorImageInfo ii0 = {ctx->linear_sampler, ctx->fg_prev.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii1 = {ctx->linear_sampler, v_in, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo ii4 = {VK_NULL_HANDLE, v_out, VK_IMAGE_LAYOUT_GENERAL};
	VkWriteDescriptorSet wr[3] = {
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii0, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii1, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii4, NULL, NULL},
	};
	d->UpdateDescriptorSets(d->dev, 3, wr, 0, NULL);

	uint32_t pc[10] = {
		disp_w, disp_h, ctx->tw, ctx->th,
		rx, ry, rw, rh,
		do_reset ? FG_FLAG_RESET : 0u, p->transfer_fn,
	};

	VkImageCopy cpy = {
		.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.extent = {disp_w, disp_h, 1},
	};

	if (do_reset) {
		/* First frame or scene cut: copy curr -> outputs[0] and curr -> fg_prev without NPU wait */
		if (in_lay != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
			emit_img_transition(d, seg0, vi_in.image, vi_in.format, vi_in.range, in_lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		if (out_lay != VK_IMAGE_LAYOUT_GENERAL)
			emit_img_transition(d, seg0, vi_out.image, vi_out.format, vi_out.range, out_lay, VK_IMAGE_LAYOUT_GENERAL);
		d->cmd_next.vkCmdBindDescriptorSets(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout, 0, 1, &ds, 0, NULL);
		d->cmd_next.vkCmdPushConstants(seg0, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, pc);
		d->cmd_next.vkCmdBindPipeline(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_fg_warp);
		d->cmd_next.vkCmdDispatch(seg0, (disp_w + 15u) / 16u, (disp_h + 7u) / 8u, 1);

		emit_img_transition(d, seg0, vi_in.image, vi_in.format, vi_in.range,
				    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		emit_img_transition(d, seg0, ctx->fg_prev.img, ctx->fg_prev.format, color_sr,
				    first_prev_init ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		d->cmd_next.vkCmdCopyImage(seg0, vi_in.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					   ctx->fg_prev.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cpy);
		emit_img_transition(d, seg0, ctx->fg_prev.img, ctx->fg_prev.format, color_sr,
				    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		if (in_lay != VK_IMAGE_LAYOUT_UNDEFINED)
			emit_img_transition(d, seg0, vi_in.image, vi_in.format, vi_in.range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, in_lay);
		if (out_lay != VK_IMAGE_LAYOUT_GENERAL && out_lay != VK_IMAGE_LAYOUT_UNDEFINED)
			emit_img_transition(d, seg0, vi_out.image, vi_out.format, vi_out.range, VK_IMAGE_LAYOUT_GENERAL, out_lay);
		emit_full_barrier(d, seg0);
		return;
	}

	/* ---- seg0: downsample (fg_prev, presentColor) -> NPU dma-buf ---- */
	if (in_lay != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		emit_img_transition(d, seg0, vi_in.image, vi_in.format, vi_in.range, in_lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	d->cmd_next.vkCmdBindDescriptorSets(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout, 0, 1, &ds, 0, NULL);
	d->cmd_next.vkCmdPushConstants(seg0, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, pc);
	d->cmd_next.vkCmdBindPipeline(seg0, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_fg_down);
	d->cmd_next.vkCmdDispatch(seg0, (ctx->tw / 2u + 7u) / 8u, (ctx->th + 7u) / 8u, 1);

	VkMemoryBarrier flush_mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT,
	};
	d->cmd_next.vkCmdPipelineBarrier(seg0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
					 1, &flush_mb, 0, NULL, 0, NULL);
	d->EndCommandBuffer(seg0);

	/* ---- seg1: after NPU RIFE v4.22-lite -> warp + save presentColor into fg_prev ---- */
	VkCommandBufferBeginInfo bi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = bflags,
	};
	d->BeginCommandBuffer(seg1, &bi);
	VkMemoryBarrier inv_mb = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
	};
	d->cmd_next.vkCmdPipelineBarrier(seg1, VK_PIPELINE_STAGE_HOST_BIT,
					 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
					 1, &inv_mb, 0, NULL, 0, NULL);
	if (out_lay != VK_IMAGE_LAYOUT_GENERAL)
		emit_img_transition(d, seg1, vi_out.image, vi_out.format, vi_out.range, out_lay, VK_IMAGE_LAYOUT_GENERAL);

	d->cmd_next.vkCmdBindDescriptorSets(seg1, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout, 0, 1, &ds, 0, NULL);
	d->cmd_next.vkCmdPushConstants(seg1, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 40, pc);
	d->cmd_next.vkCmdBindPipeline(seg1, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_fg_warp);
	d->cmd_next.vkCmdDispatch(seg1, (disp_w + 15u) / 16u, (disp_h + 7u) / 8u, 1);

	/* Save curr -> fg_prev for next frame */
	emit_img_transition(d, seg1, vi_in.image, vi_in.format, vi_in.range,
			    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	emit_img_transition(d, seg1, ctx->fg_prev.img, ctx->fg_prev.format, color_sr,
			    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	d->cmd_next.vkCmdCopyImage(seg1, vi_in.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				   ctx->fg_prev.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cpy);
	emit_img_transition(d, seg1, ctx->fg_prev.img, ctx->fg_prev.format, color_sr,
			    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	if (in_lay != VK_IMAGE_LAYOUT_UNDEFINED)
		emit_img_transition(d, seg1, vi_in.image, vi_in.format, vi_in.range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, in_lay);
	if (out_lay != VK_IMAGE_LAYOUT_GENERAL && out_lay != VK_IMAGE_LAYOUT_UNDEFINED)
		emit_img_transition(d, seg1, vi_out.image, vi_out.format, vi_out.range, VK_IMAGE_LAYOUT_GENERAL, out_lay);
	emit_full_barrier(d, seg1);

	pthread_mutex_lock(&d->mu);
	cbs->active = seg1;
	cbs->has_split = 1;
	cbs->split_strips = 1;
	cbs->split_ctx = ctx;
	cbs->dump_idx = -1;
	split_map_add(d, logical_cb, seg1);
	pthread_mutex_unlock(&d->mu);
}

/* ---- Hooked Vulkan Device Functions ---- */

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateShaderModule(
	VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkShaderModule *pShaderModule)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	if (pCreateInfo && pCreateInfo->pCode &&
	    pCreateInfo->codeSize >= offsetof(struct fsr4_vk_create_blob, weights) &&
	    memcmp(pCreateInfo->pCode, FSR4_VK_CREATE_MAGIC, 8) == 0) {
		return fsr4_ctx_create(d, (const struct fsr4_vk_create_blob *)pCreateInfo->pCode, pShaderModule);
	}
	if (pCreateInfo && pCreateInfo->pCode &&
	    pCreateInfo->codeSize == sizeof(struct fg_vk_create_blob) &&
	    memcmp(pCreateInfo->pCode, FG_VK_CREATE_MAGIC, 8) == 0) {
		return fg_ctx_create(d, (const struct fg_vk_create_blob *)pCreateInfo->pCode, pShaderModule);
	}
	return d->CreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyShaderModule(
	VkDevice device, VkShaderModule shaderModule, const VkAllocationCallbacks *pAllocator)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	struct fsr4_ctx *found = NULL;
	pthread_mutex_lock(&d->mu);
	for (int i = 0; i < MAX_CTXS; i++) {
		if (d->ctxs[i] && d->ctxs[i]->mod_handle == shaderModule) {
			found = d->ctxs[i];
			d->ctxs[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&d->mu);
	if (found)
		fsr4_ctx_destroy(found);
	d->DestroyShaderModule(device, shaderModule, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateImageView(
	VkDevice device, const VkImageViewCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	VkResult r = d->CreateImageView(device, pCreateInfo, pAllocator, pView);
	if (r == VK_SUCCESS && pCreateInfo && pView) {
		pthread_mutex_lock(&d->mu);
		view_table_put(d, *pView, pCreateInfo->image, pCreateInfo->format, pCreateInfo->subresourceRange);
		pthread_mutex_unlock(&d->mu);
	}
	return r;
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyImageView(
	VkDevice device, VkImageView imageView, const VkAllocationCallbacks *pAllocator)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	if (imageView) {
		pthread_mutex_lock(&d->mu);
		view_table_del(d, imageView);
		pthread_mutex_unlock(&d->mu);
	}
	d->DestroyImageView(device, imageView, pAllocator);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyBuffer(
	VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *pAllocator)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	if (buffer) {
		pthread_mutex_lock(&d->mu);
		for (int i = 0; i < MAX_TAG_BINDS; i++) {
			if (d->tag_binds[i].used && d->tag_binds[i].tag_buf == buffer) {
				d->tag_binds[i].used = 0;
				break;
			}
		}
		pthread_mutex_unlock(&d->mu);
	}
	d->DestroyBuffer(device, buffer, pAllocator);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkUpdateDescriptorSets(
	VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet *pDescriptorWrites,
	uint32_t descriptorCopyCount, const VkCopyDescriptorSet *pDescriptorCopies)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	if (descriptorWriteCount == FSR4_BIND_COUNT && pDescriptorWrites &&
	    pDescriptorWrites[FSR4_BIND_TAG_BUF].dstBinding == FSR4_BIND_TAG_BUF &&
	    pDescriptorWrites[FSR4_BIND_TAG_BUF].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
	    pDescriptorWrites[FSR4_BIND_TAG_BUF].pBufferInfo != NULL &&
	    pDescriptorWrites[0].dstBinding == 0 && pDescriptorWrites[0].pImageInfo != NULL &&
	    pDescriptorWrites[1].dstBinding == 1 && pDescriptorWrites[1].pImageInfo != NULL &&
	    pDescriptorWrites[2].dstBinding == 2 && pDescriptorWrites[2].pImageInfo != NULL &&
	    pDescriptorWrites[3].dstBinding == 3 && pDescriptorWrites[3].pImageInfo != NULL &&
	    pDescriptorWrites[4].dstBinding == 4 && pDescriptorWrites[4].pImageInfo != NULL) {
		VkBuffer tag_buf = pDescriptorWrites[FSR4_BIND_TAG_BUF].pBufferInfo->buffer;
		pthread_mutex_lock(&d->mu);
		int slot = -1;
		for (int i = 0; i < MAX_TAG_BINDS; i++) {
			if (d->tag_binds[i].used && d->tag_binds[i].tag_buf == tag_buf) {
				slot = i;
				break;
			}
			if (!d->tag_binds[i].used && slot < 0)
				slot = i;
		}
		if (slot >= 0) {
			d->tag_binds[slot].used = 1;
			d->tag_binds[slot].tag_buf = tag_buf;
			for (int k = 0; k < 5; k++)
				d->tag_binds[slot].views[k] = pDescriptorWrites[k].pImageInfo->imageView;
		}
		pthread_mutex_unlock(&d->mu);
	}
	d->UpdateDescriptorSets(device, descriptorWriteCount, pDescriptorWrites,
				descriptorCopyCount, pDescriptorCopies);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkAllocateCommandBuffers(
	VkDevice device, const VkCommandBufferAllocateInfo *pAllocateInfo,
	VkCommandBuffer *pCommandBuffers)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	VkResult r = d->AllocateCommandBuffers(device, pAllocateInfo, pCommandBuffers);
	if (r == VK_SUCCESS && pAllocateInfo && pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
		pthread_mutex_lock(&d->mu);
		for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++) {
			struct cb_state *cbs = cb_table_get_or_add(d, pCommandBuffers[i], 1);
			if (cbs)
				cbs->pool = pAllocateInfo->commandPool;
		}
		pthread_mutex_unlock(&d->mu);
	}
	return r;
}

static VKAPI_ATTR void VKAPI_CALL hook_vkFreeCommandBuffers(
	VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
	const VkCommandBuffer *pCommandBuffers)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	pthread_mutex_lock(&d->mu);
	for (uint32_t i = 0; i < commandBufferCount; i++) {
		if (!pCommandBuffers[i])
			continue;
		split_map_remove(d, pCommandBuffers[i]);
		struct cb_state *cbs = cb_table_get_or_add(d, pCommandBuffers[i], 0);
		if (cbs) {
			VkCommandBuffer to_free[1 + 2 * (NPUD_MAX_SLOTS - 1)];
			uint32_t nf = 0;
			if (cbs->seg1 != VK_NULL_HANDLE)
				to_free[nf++] = cbs->seg1;
			for (uint32_t k = 0; k < NPUD_MAX_SLOTS - 1; k++) {
				if (cbs->pre_cbs[k] != VK_NULL_HANDLE) to_free[nf++] = cbs->pre_cbs[k];
				if (cbs->fin_cbs[k] != VK_NULL_HANDLE) to_free[nf++] = cbs->fin_cbs[k];
			}
			cb_table_del(d, pCommandBuffers[i]);
			if (nf > 0)
				d->FreeCommandBuffers(device, commandPool, nf, to_free);
		}
	}
	pthread_mutex_unlock(&d->mu);
	d->FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkResetCommandPool(
	VkDevice device, VkCommandPool commandPool, VkCommandPoolResetFlags flags)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	pthread_mutex_lock(&d->mu);
	for (size_t i = 0; i < d->cb_cap; i++) {
		if (d->cbs && d->cbs[i].used && d->cbs[i].pool == commandPool) {
			split_map_remove(d, d->cbs[i].logical);
			d->cbs[i].active = d->cbs[i].logical;
			d->cbs[i].has_split = 0;
			d->cbs[i].split_ctx = NULL;
			d->cbs[i].dump_idx = -1;
		}
	}
	pthread_mutex_unlock(&d->mu);
	return d->ResetCommandPool(device, commandPool, flags);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyCommandPool(
	VkDevice device, VkCommandPool commandPool, const VkAllocationCallbacks *pAllocator)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	pthread_mutex_lock(&d->mu);
	for (size_t i = 0; i < d->cb_cap; i++) {
		if (d->cbs && d->cbs[i].used && d->cbs[i].pool == commandPool) {
			split_map_remove(d, d->cbs[i].logical);
			d->cbs[i].used = 0;
		}
	}
	pthread_mutex_unlock(&d->mu);
	d->DestroyCommandPool(device, commandPool, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkBeginCommandBuffer(
	VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo *pBeginInfo)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(commandBuffer);
	pthread_mutex_lock(&d->mu);
	split_map_remove(d, commandBuffer);
	struct cb_state *cbs = cb_table_get_or_add(d, commandBuffer, 0);
	if (cbs) {
		cbs->active = commandBuffer;
		cbs->has_split = 0;
		cbs->split_ctx = NULL;
		cbs->dump_idx = -1;
		cbs->begin_flags = pBeginInfo ? pBeginInfo->flags : 0;
	}
	pthread_mutex_unlock(&d->mu);
	return d->BeginCommandBuffer(commandBuffer, pBeginInfo);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkEndCommandBuffer(VkCommandBuffer commandBuffer)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(commandBuffer);
	VkCommandBuffer real_cb = fsr4_active_cb(d, commandBuffer);
	if (real_cb != commandBuffer) {
		pthread_mutex_lock(&d->mu);
		split_map_remove(d, commandBuffer);
		pthread_mutex_unlock(&d->mu);
	}
	return d->EndCommandBuffer(real_cb);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkResetCommandBuffer(
	VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(commandBuffer);
	VkCommandBuffer aux[1 + 2 * (NPUD_MAX_SLOTS - 1)];
	uint32_t na = 0;
	pthread_mutex_lock(&d->mu);
	split_map_remove(d, commandBuffer);
	struct cb_state *cbs = cb_table_get_or_add(d, commandBuffer, 0);
	if (cbs) {
		if (cbs->seg1 != VK_NULL_HANDLE) aux[na++] = cbs->seg1;
		for (uint32_t k = 0; k < NPUD_MAX_SLOTS - 1; k++) {
			if (cbs->pre_cbs[k] != VK_NULL_HANDLE) aux[na++] = cbs->pre_cbs[k];
			if (cbs->fin_cbs[k] != VK_NULL_HANDLE) aux[na++] = cbs->fin_cbs[k];
		}
		cbs->active = commandBuffer;
		cbs->has_split = 0;
		cbs->split_ctx = NULL;
		cbs->dump_idx = -1;
	}
	pthread_mutex_unlock(&d->mu);
	for (uint32_t k = 0; k < na; k++)
		d->ResetCommandBuffer(aux[k], flags);
	return d->ResetCommandBuffer(commandBuffer, flags);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkCmdUpdateBuffer(
	VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset,
	VkDeviceSize dataSize, const void *pData)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(commandBuffer);
	if (dstOffset == 0 && dataSize == sizeof(struct fsr4_vk_dispatch_params) && pData &&
	    memcmp(pData, FSR4_VK_DISPATCH_MAGIC, 8) == 0) {
		record_fsr4_split(d, commandBuffer, dstBuffer, (const struct fsr4_vk_dispatch_params *)pData);
		return;
	}
	if (dstOffset == 0 && dataSize == sizeof(struct fg_vk_dispatch_params) && pData &&
	    memcmp(pData, FG_VK_DISPATCH_MAGIC, 8) == 0) {
		record_fg_split(d, commandBuffer, dstBuffer, (const struct fg_vk_dispatch_params *)pData);
		return;
	}
	VkCommandBuffer real_cb = fsr4_active_cb(d, commandBuffer);
	d->CmdUpdateBuffer(real_cb, dstBuffer, dstOffset, dataSize, pData);
}

/* ---- Queue submission with timeline-semaphore NPU splice ---- */

static int find_split_in_cbs(struct fsr4_dev *d, const VkCommandBuffer *cbs, uint32_t count,
			     uint32_t start, struct cb_state *out_copy)
{
	pthread_mutex_lock(&d->mu);
	for (uint32_t i = start; i < count; i++) {
		struct cb_state *s = cb_table_get_or_add(d, cbs[i], 0);
		if (s && s->has_split && s->split_ctx) {
			*out_copy = *s;
			pthread_mutex_unlock(&d->mu);
			return (int)i;
		}
	}
	pthread_mutex_unlock(&d->mu);
	return -1;
}

static const VkTimelineSemaphoreSubmitInfo *find_timeline_info(const void *pNext)
{
	for (const VkBaseInStructure *s = pNext; s; s = s->pNext) {
		if (s->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
			return (const VkTimelineSemaphoreSubmitInfo *)s;
	}
	return NULL;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit(
	VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(queue);
	/* Fast path: check if any command buffer in any submit is split */
	int any_split = 0;
	for (uint32_t i = 0; i < submitCount && !any_split; i++) {
		struct cb_state tmp;
		if (find_split_in_cbs(d, pSubmits[i].pCommandBuffers, pSubmits[i].commandBufferCount, 0, &tmp) >= 0)
			any_split = 1;
	}
	if (__builtin_expect(!any_split, 1))
		return d->QueueSubmit(queue, submitCount, pSubmits, fence);

	for (uint32_t i = 0; i < submitCount; i++) {
		const VkSubmitInfo *si = &pSubmits[i];
		VkFence end_fence = (i == submitCount - 1) ? fence : VK_NULL_HANDLE;
		struct cb_state sp;
		int idx = find_split_in_cbs(d, si->pCommandBuffers, si->commandBufferCount, 0, &sp);
		if (idx < 0) {
			VkResult r = d->QueueSubmit(queue, 1, si, end_fence);
			if (r != VK_SUCCESS)
				return r;
			continue;
		}

		/* Pipelined strip split: seg0(pre0) -> pre1..n-1 -> fin0..n-2 -> seg1(fin_last+rcas) */
		const VkTimelineSemaphoreSubmitInfo *orig_tl = find_timeline_info(si->pNext);
		uint64_t v_pre[NPUD_MAX_SLOTS], v_post[NPUD_MAX_SLOTS];
		uint32_t ns = sp.split_strips ? sp.split_strips : 1u;
		enqueue_npu_job(sp.split_ctx, sp.dump_idx, &sp.dump_params, v_pre, v_post);

		/* Batch 0: original waits, CBs [0..idx(seg0)], signal sem_pre = v_pre[0] */
		VkTimelineSemaphoreSubmitInfo tl0 = {
			.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
			.waitSemaphoreValueCount = orig_tl ? orig_tl->waitSemaphoreValueCount : 0,
			.pWaitSemaphoreValues = orig_tl ? orig_tl->pWaitSemaphoreValues : NULL,
			.signalSemaphoreValueCount = 1,
			.pSignalSemaphoreValues = &v_pre[0],
		};
		VkSubmitInfo s0 = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.pNext = &tl0,
			.waitSemaphoreCount = si->waitSemaphoreCount,
			.pWaitSemaphores = si->pWaitSemaphores,
			.pWaitDstStageMask = si->pWaitDstStageMask,
			.commandBufferCount = (uint32_t)idx + 1,
			.pCommandBuffers = si->pCommandBuffers,
			.signalSemaphoreCount = 1,
			.pSignalSemaphores = &sp.split_ctx->sem_pre,
		};
		VkResult r = d->QueueSubmit(queue, 1, &s0, VK_NULL_HANDLE);
		if (r != VK_SUCCESS)
			return r;

		/* Prepass strips 1..ns-1 (run immediately on GPU in parallel with NPU strip 0!) */
		for (uint32_t s = 1u; s < ns; s++) {
			VkTimelineSemaphoreSubmitInfo tlp = {
				.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
				.signalSemaphoreValueCount = 1,
				.pSignalSemaphoreValues = &v_pre[s],
			};
			VkSubmitInfo sp_i = {
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
				.pNext = &tlp,
				.commandBufferCount = 1,
				.pCommandBuffers = &sp.pre_cbs[s - 1u],
				.signalSemaphoreCount = 1,
				.pSignalSemaphores = &sp.split_ctx->sem_pre,
			};
			r = d->QueueSubmit(queue, 1, &sp_i, VK_NULL_HANDLE);
			if (r != VK_SUCCESS)
				return r;
		}

		/* Final strips 0..ns-2 (run in parallel with NPU strips 1..ns-1!) */
		VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
		for (uint32_t s = 0u; s + 1u < ns; s++) {
			VkTimelineSemaphoreSubmitInfo tlf = {
				.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
				.waitSemaphoreValueCount = 1,
				.pWaitSemaphoreValues = &v_post[s],
			};
			VkSubmitInfo sf_i = {
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
				.pNext = &tlf,
				.waitSemaphoreCount = 1,
				.pWaitSemaphores = &sp.split_ctx->sem_post,
				.pWaitDstStageMask = &wait_stage,
				.commandBufferCount = 1,
				.pCommandBuffers = &sp.fin_cbs[s],
			};
			r = d->QueueSubmit(queue, 1, &sf_i, VK_NULL_HANDLE);
			if (r != VK_SUCCESS)
				return r;
		}

		/* Final batch: wait sem_post = v_post[ns-1], CBs [seg1, idx+1..n-1], original signals + fence */
		uint32_t rem = si->commandBufferCount - (uint32_t)idx;
		VkCommandBuffer stack_cbs[16];
		VkCommandBuffer *cb1 = rem <= 16 ? stack_cbs : malloc(rem * sizeof(*cb1));
		cb1[0] = sp.seg1;
		for (uint32_t k = 1; k < rem; k++)
			cb1[k] = si->pCommandBuffers[(uint32_t)idx + k];

		VkTimelineSemaphoreSubmitInfo tl1 = {
			.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
			.waitSemaphoreValueCount = 1,
			.pWaitSemaphoreValues = &v_post[ns - 1u],
			.signalSemaphoreValueCount = orig_tl ? orig_tl->signalSemaphoreValueCount : 0,
			.pSignalSemaphoreValues = orig_tl ? orig_tl->pSignalSemaphoreValues : NULL,
		};
		VkSubmitInfo s1 = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.pNext = &tl1,
			.waitSemaphoreCount = 1,
			.pWaitSemaphores = &sp.split_ctx->sem_post,
			.pWaitDstStageMask = &wait_stage,
			.commandBufferCount = rem,
			.pCommandBuffers = cb1,
			.signalSemaphoreCount = si->signalSemaphoreCount,
			.pSignalSemaphores = si->pSignalSemaphores,
		};
		r = d->QueueSubmit(queue, 1, &s1, end_fence);
		if (cb1 != stack_cbs)
			free(cb1);
		if (r != VK_SUCCESS)
			return r;
	}
	return VK_SUCCESS;
}

static VkResult submit2_common(struct fsr4_dev *d, PFN_vkQueueSubmit2 next_fn,
			       VkQueue queue, uint32_t submitCount,
			       const VkSubmitInfo2 *pSubmits, VkFence fence)
{
	int any_split = 0;
	for (uint32_t i = 0; i < submitCount && !any_split; i++) {
		pthread_mutex_lock(&d->mu);
		for (uint32_t j = 0; j < pSubmits[i].commandBufferInfoCount; j++) {
			struct cb_state *s = cb_table_get_or_add(d, pSubmits[i].pCommandBufferInfos[j].commandBuffer, 0);
			if (s && s->has_split && s->split_ctx) {
				any_split = 1;
				break;
			}
		}
		pthread_mutex_unlock(&d->mu);
	}
	if (__builtin_expect(!any_split, 1))
		return next_fn(queue, submitCount, pSubmits, fence);

	for (uint32_t i = 0; i < submitCount; i++) {
		const VkSubmitInfo2 *si = &pSubmits[i];
		VkFence end_fence = (i == submitCount - 1) ? fence : VK_NULL_HANDLE;
		struct cb_state sp;
		int idx = -1;
		pthread_mutex_lock(&d->mu);
		for (uint32_t j = 0; j < si->commandBufferInfoCount; j++) {
			struct cb_state *s = cb_table_get_or_add(d, si->pCommandBufferInfos[j].commandBuffer, 0);
			if (s && s->has_split && s->split_ctx) {
				sp = *s;
				idx = (int)j;
				break;
			}
		}
		pthread_mutex_unlock(&d->mu);

		if (idx < 0) {
			VkResult r = next_fn(queue, 1, si, end_fence);
			if (r != VK_SUCCESS)
				return r;
			continue;
		}

		uint64_t v_pre[NPUD_MAX_SLOTS], v_post[NPUD_MAX_SLOTS];
		uint32_t ns = sp.split_strips ? sp.split_strips : 1u;
		enqueue_npu_job(sp.split_ctx, sp.dump_idx, &sp.dump_params, v_pre, v_post);

		/* Build all pipelined submits in one single vkQueueSubmit2 batch array! */
		VkSubmitInfo2 batches[2 * NPUD_MAX_SLOTS];
		VkSemaphoreSubmitInfo sigs[NPUD_MAX_SLOTS];
		VkSemaphoreSubmitInfo waits[NPUD_MAX_SLOTS];
		VkCommandBufferSubmitInfo pre_cbsi[NPUD_MAX_SLOTS - 1];
		VkCommandBufferSubmitInfo fin_cbsi[NPUD_MAX_SLOTS - 1];
		uint32_t nb = 0;

		sigs[0] = (VkSemaphoreSubmitInfo){
			.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
			.semaphore = sp.split_ctx->sem_pre,
			.value = v_pre[0],
			.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		};
		batches[nb++] = (VkSubmitInfo2){
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.flags = si->flags,
			.waitSemaphoreInfoCount = si->waitSemaphoreInfoCount,
			.pWaitSemaphoreInfos = si->pWaitSemaphoreInfos,
			.commandBufferInfoCount = (uint32_t)idx + 1,
			.pCommandBufferInfos = si->pCommandBufferInfos,
			.signalSemaphoreInfoCount = 1,
			.pSignalSemaphoreInfos = &sigs[0],
		};

		for (uint32_t s = 1u; s < ns; s++) {
			sigs[s] = (VkSemaphoreSubmitInfo){
				.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
				.semaphore = sp.split_ctx->sem_pre,
				.value = v_pre[s],
				.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			};
			pre_cbsi[s - 1u] = (VkCommandBufferSubmitInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
				.commandBuffer = sp.pre_cbs[s - 1u],
			};
			batches[nb++] = (VkSubmitInfo2){
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
				.flags = si->flags,
				.commandBufferInfoCount = 1,
				.pCommandBufferInfos = &pre_cbsi[s - 1u],
				.signalSemaphoreInfoCount = 1,
				.pSignalSemaphoreInfos = &sigs[s],
			};
		}

		for (uint32_t s = 0u; s + 1u < ns; s++) {
			waits[s] = (VkSemaphoreSubmitInfo){
				.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
				.semaphore = sp.split_ctx->sem_post,
				.value = v_post[s],
				.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			};
			fin_cbsi[s] = (VkCommandBufferSubmitInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
				.commandBuffer = sp.fin_cbs[s],
			};
			batches[nb++] = (VkSubmitInfo2){
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
				.flags = si->flags,
				.waitSemaphoreInfoCount = 1,
				.pWaitSemaphoreInfos = &waits[s],
				.commandBufferInfoCount = 1,
				.pCommandBufferInfos = &fin_cbsi[s],
			};
		}

		uint32_t rem = si->commandBufferInfoCount - (uint32_t)idx;
		VkCommandBufferSubmitInfo stack_cbs[16];
		VkCommandBufferSubmitInfo *cb1 = rem <= 16 ? stack_cbs : malloc(rem * sizeof(*cb1));
		cb1[0] = si->pCommandBufferInfos[idx];
		cb1[0].commandBuffer = sp.seg1;
		for (uint32_t k = 1; k < rem; k++)
			cb1[k] = si->pCommandBufferInfos[(uint32_t)idx + k];

		waits[ns - 1u] = (VkSemaphoreSubmitInfo){
			.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
			.semaphore = sp.split_ctx->sem_post,
			.value = v_post[ns - 1u],
			.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		};
		batches[nb++] = (VkSubmitInfo2){
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.flags = si->flags,
			.waitSemaphoreInfoCount = 1,
			.pWaitSemaphoreInfos = &waits[ns - 1u],
			.commandBufferInfoCount = rem,
			.pCommandBufferInfos = cb1,
			.signalSemaphoreInfoCount = si->signalSemaphoreInfoCount,
			.pSignalSemaphoreInfos = si->pSignalSemaphoreInfos,
		};
		/* Submit each batch independently so Turnip executes prepass(0) immediately and
		 * dispatches fin_cbs[s]+rcas[s] as soon as each strip's v_post[s] signals! */
		VkResult r = VK_SUCCESS;
		for (uint32_t b = 0; b < nb && r == VK_SUCCESS; b++)
			r = next_fn(queue, 1, &batches[b], (b + 1u == nb) ? end_fence : VK_NULL_HANDLE);
		if (cb1 != stack_cbs)
			free(cb1);
		if (r != VK_SUCCESS)
			return r;
	}
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit2(
	VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(queue);
	return submit2_common(d, d->QueueSubmit2, queue, submitCount, pSubmits, fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkQueueSubmit2KHR(
	VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(queue);
	return submit2_common(d, d->QueueSubmit2KHR, queue, submitCount, pSubmits, fence);
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyDevice(
	VkDevice device, const VkAllocationCallbacks *pAllocator)
{
	struct fsr4_dev *d = fsr4_dev_from_handle(device);
	if (!d)
		return;
	for (int i = 0; i < MAX_CTXS; i++) {
		if (d->ctxs[i]) {
			fsr4_ctx_destroy(d->ctxs[i]);
			d->ctxs[i] = NULL;
		}
	}
	PFN_vkDestroyDevice next_destroy = d->DestroyDevice;
	pthread_mutex_lock(&g_mu);
	int count = 0;
	struct fsr4_dev *last = NULL;
	for (int i = 0; i < MAX_DEVS; i++) {
		if (g_devs[i] == d)
			g_devs[i] = NULL;
		if (g_devs[i]) {
			count++;
			last = g_devs[i];
		}
	}
	atomic_store_explicit(&g_single_dev, count == 1 ? last : NULL, memory_order_release);
	atomic_store_explicit(&g_dev_count, count, memory_order_release);
	pthread_mutex_unlock(&g_mu);

	free(d->views);
	free(d->cbs);
	pthread_mutex_destroy(&d->mu);
	free(d);
	next_destroy(device, pAllocator);
}

/* ---- Instance / Device Creation Hooks ---- */

static int has_ext(const VkExtensionProperties *props, uint32_t n, const char *name)
{
	for (uint32_t i = 0; i < n; i++)
		if (strcmp(props[i].extensionName, name) == 0)
			return 1;
	return 0;
}

static int list_has(const char *const *list, uint32_t n, const char *name)
{
	for (uint32_t i = 0; i < n; i++)
		if (strcmp(list[i], name) == 0)
			return 1;
	return 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateDevice(
	VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
	VkLayerDeviceCreateInfo *chain = (VkLayerDeviceCreateInfo *)pCreateInfo->pNext;
	while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
			  chain->function == VK_LAYER_LINK_INFO)) {
		chain = (VkLayerDeviceCreateInfo *)chain->pNext;
	}
	if (!chain || !chain->u.pLayerInfo)
		return VK_ERROR_INITIALIZATION_FAILED;

	PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
	PFN_vkGetDeviceProcAddr gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
	chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

	struct fsr4_inst *inst = inst_from_handle(physicalDevice);
	PFN_vkCreateDevice next_create = (PFN_vkCreateDevice)gipa(inst ? inst->inst : VK_NULL_HANDLE, "vkCreateDevice");
	if (!next_create)
		return VK_ERROR_INITIALIZATION_FAILED;

	/* Probe physical device support for dmabuf + fp16 + timelineSemaphore + writeWithoutFormat */
	int phys_dmabuf = 0, phys_fp16 = 0, phys_timeline = 0, phys_wof = 0;
	if (inst && inst->EnumerateDeviceExtensionProperties) {
		uint32_t n = 0;
		inst->EnumerateDeviceExtensionProperties(physicalDevice, NULL, &n, NULL);
		if (n > 0) {
			VkExtensionProperties *ep = malloc(n * sizeof(*ep));
			if (ep) {
				inst->EnumerateDeviceExtensionProperties(physicalDevice, NULL, &n, ep);
				if (has_ext(ep, n, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
				    has_ext(ep, n, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME))
					phys_dmabuf = 1;
				free(ep);
			}
		}
	}
	if (inst && inst->GetPhysicalDeviceFeatures2) {
		VkPhysicalDeviceVulkan12Features f12 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		};
		VkPhysicalDeviceFeatures2 f2 = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
			.pNext = &f12,
		};
		inst->GetPhysicalDeviceFeatures2(physicalDevice, &f2);
		phys_fp16 = f12.shaderFloat16 ? 1 : 0;
		phys_timeline = f12.timelineSemaphore ? 1 : 0;
		phys_wof = f2.features.shaderStorageImageWriteWithoutFormat ? 1 : 0;
	}

	/* Build augmented VkDeviceCreateInfo without breaking caller's pNext chain */
	VkDeviceCreateInfo dci = *pCreateInfo;
	const char **exts = NULL;
	if (phys_dmabuf) {
		uint32_t cnt = pCreateInfo->enabledExtensionCount;
		exts = malloc((cnt + 3) * sizeof(*exts));
		if (exts) {
			for (uint32_t i = 0; i < cnt; i++)
				exts[i] = pCreateInfo->ppEnabledExtensionNames[i];
			if (!list_has(exts, cnt, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME))
				exts[cnt++] = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
			if (!list_has(exts, cnt, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME))
				exts[cnt++] = VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME;
			dci.enabledExtensionCount = cnt;
			dci.ppEnabledExtensionNames = exts;
		}
	}

	/* Inspect existing pNext feature structs */
	VkPhysicalDeviceFeatures2 *exist_f2 = NULL;
	VkPhysicalDeviceVulkan12Features *exist_v12 = NULL;
	VkPhysicalDeviceShaderFloat16Int8Features *exist_fp16 = NULL;
	VkPhysicalDeviceTimelineSemaphoreFeatures *exist_tl = NULL;
	for (VkBaseOutStructure *s = (VkBaseOutStructure *)dci.pNext; s; s = s->pNext) {
		if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
			exist_f2 = (VkPhysicalDeviceFeatures2 *)s;
		else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
			exist_v12 = (VkPhysicalDeviceVulkan12Features *)s;
		else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES)
			exist_fp16 = (VkPhysicalDeviceShaderFloat16Int8Features *)s;
		else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
			exist_tl = (VkPhysicalDeviceTimelineSemaphoreFeatures *)s;
	}

	VkBool32 saved_wof = 0, saved_v12_fp16 = 0, saved_v12_tl = 0, saved_fp16 = 0, saved_tl = 0;
	VkPhysicalDeviceFeatures local_f1;
	VkPhysicalDeviceShaderFloat16Int8Features add_fp16 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
		.shaderFloat16 = VK_TRUE,
	};
	VkPhysicalDeviceTimelineSemaphoreFeatures add_tl = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
		.timelineSemaphore = VK_TRUE,
	};

	if (phys_wof) {
		if (exist_f2) {
			saved_wof = exist_f2->features.shaderStorageImageWriteWithoutFormat;
			exist_f2->features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
		} else {
			if (pCreateInfo->pEnabledFeatures)
				local_f1 = *pCreateInfo->pEnabledFeatures;
			else
				memset(&local_f1, 0, sizeof(local_f1));
			local_f1.shaderStorageImageWriteWithoutFormat = VK_TRUE;
			dci.pEnabledFeatures = &local_f1;
		}
	}
	if (exist_v12) {
		saved_v12_fp16 = exist_v12->shaderFloat16;
		saved_v12_tl = exist_v12->timelineSemaphore;
		if (phys_fp16) exist_v12->shaderFloat16 = VK_TRUE;
		if (phys_timeline) exist_v12->timelineSemaphore = VK_TRUE;
	} else {
		if (phys_fp16) {
			if (exist_fp16) {
				saved_fp16 = exist_fp16->shaderFloat16;
				exist_fp16->shaderFloat16 = VK_TRUE;
			} else {
				add_fp16.pNext = (void *)dci.pNext;
				dci.pNext = &add_fp16;
			}
		}
		if (phys_timeline) {
			if (exist_tl) {
				saved_tl = exist_tl->timelineSemaphore;
				exist_tl->timelineSemaphore = VK_TRUE;
			} else {
				add_tl.pNext = (void *)dci.pNext;
				dci.pNext = &add_tl;
			}
		}
	}

	VkResult res = next_create(physicalDevice, &dci, pAllocator, pDevice);

	/* Restore any temporarily mutated caller feature flags */
	if (phys_wof && exist_f2) exist_f2->features.shaderStorageImageWriteWithoutFormat = saved_wof;
	if (exist_v12) {
		exist_v12->shaderFloat16 = saved_v12_fp16;
		exist_v12->timelineSemaphore = saved_v12_tl;
	} else {
		if (phys_fp16 && exist_fp16) exist_fp16->shaderFloat16 = saved_fp16;
		if (phys_timeline && exist_tl) exist_tl->timelineSemaphore = saved_tl;
	}
	free(exts);

	if (res != VK_SUCCESS) {
		/* Safety net: retry unmodified so layer never breaks unrelated apps */
		res = next_create(physicalDevice, pCreateInfo, pAllocator, pDevice);
		if (res != VK_SUCCESS)
			return res;
		phys_dmabuf = phys_fp16 = phys_timeline = 0;
	}

	struct fsr4_dev *d = calloc(1, sizeof(*d));
	if (!d)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	d->key = *(void **)(*pDevice);
	d->dev = *pDevice;
	d->phys = physicalDevice;
	d->inst = inst;
	d->next_gdpa = gdpa;
	d->has_dmabuf = phys_dmabuf;
	d->has_fp16 = phys_fp16;
	d->has_timeline = phys_timeline;
	pthread_mutex_init(&d->mu, NULL);

#define LOAD_DEV(fn) d->fn = (PFN_vk##fn)gdpa(*pDevice, "vk" #fn)
	LOAD_DEV(DestroyDevice);
	LOAD_DEV(CreateShaderModule);
	LOAD_DEV(DestroyShaderModule);
	LOAD_DEV(CreateImageView);
	LOAD_DEV(DestroyImageView);
	LOAD_DEV(CreateBuffer);
	LOAD_DEV(DestroyBuffer);
	LOAD_DEV(GetBufferMemoryRequirements);
	LOAD_DEV(AllocateMemory);
	LOAD_DEV(FreeMemory);
	LOAD_DEV(BindBufferMemory);
	LOAD_DEV(MapMemory);
	LOAD_DEV(CreateImage);
	LOAD_DEV(DestroyImage);
	LOAD_DEV(GetImageMemoryRequirements);
	LOAD_DEV(BindImageMemory);
	LOAD_DEV(CreateSampler);
	LOAD_DEV(DestroySampler);
	LOAD_DEV(CreateDescriptorSetLayout);
	LOAD_DEV(DestroyDescriptorSetLayout);
	LOAD_DEV(CreatePipelineLayout);
	LOAD_DEV(DestroyPipelineLayout);
	LOAD_DEV(CreateDescriptorPool);
	LOAD_DEV(DestroyDescriptorPool);
	LOAD_DEV(AllocateDescriptorSets);
	LOAD_DEV(UpdateDescriptorSets);
	LOAD_DEV(CreateComputePipelines);
	LOAD_DEV(DestroyPipeline);
	LOAD_DEV(CreateSemaphore);
	LOAD_DEV(DestroySemaphore);
	LOAD_DEV(WaitSemaphores);
	if (!d->WaitSemaphores)
		d->WaitSemaphores = (PFN_vkWaitSemaphores)gdpa(*pDevice, "vkWaitSemaphoresKHR");
	LOAD_DEV(SignalSemaphore);
	if (!d->SignalSemaphore)
		d->SignalSemaphore = (PFN_vkSignalSemaphore)gdpa(*pDevice, "vkSignalSemaphoreKHR");
	LOAD_DEV(AllocateCommandBuffers);
	LOAD_DEV(FreeCommandBuffers);
	LOAD_DEV(BeginCommandBuffer);
	LOAD_DEV(EndCommandBuffer);
	LOAD_DEV(ResetCommandBuffer);
	LOAD_DEV(ResetCommandPool);
	LOAD_DEV(DestroyCommandPool);
	LOAD_DEV(QueueSubmit);
	LOAD_DEV(QueueSubmit2);
	d->QueueSubmit2KHR = (PFN_vkQueueSubmit2)gdpa(*pDevice, "vkQueueSubmit2KHR");
	LOAD_DEV(DeviceWaitIdle);
	LOAD_DEV(GetMemoryFdPropertiesKHR);
	LOAD_DEV(CmdUpdateBuffer);
	LOAD_DEV(CreateQueryPool);
	LOAD_DEV(DestroyQueryPool);
	LOAD_DEV(GetQueryPoolResults);
#undef LOAD_DEV

	fsr4_load_cmd_dispatch(*pDevice, gdpa, &d->cmd_next);

	pthread_mutex_lock(&g_mu);
	int count = 0;
	for (int i = 0; i < MAX_DEVS; i++) {
		if (!g_devs[i]) {
			g_devs[i] = d;
			break;
		}
	}
	for (int i = 0; i < MAX_DEVS; i++)
		if (g_devs[i])
			count++;
	atomic_store_explicit(&g_single_dev, count == 1 ? d : NULL, memory_order_release);
	atomic_store_explicit(&g_dev_count, count, memory_order_release);
	pthread_mutex_unlock(&g_mu);
	{
		FILE *lf = fopen("/tmp/denial-fsr4-layer.log", "a");
		if (lf) {
			fprintf(lf, "[pid=%d] vkCreateDevice loaded (dmabuf=%d fp16=%d timeline=%d)\n",
				getpid(), d->has_dmabuf, d->has_fp16, d->has_timeline);
			fclose(lf);
		}
	}
	return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateInstance(
	const VkInstanceCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkInstance *pInstance)
{
	VkLayerInstanceCreateInfo *chain = (VkLayerInstanceCreateInfo *)pCreateInfo->pNext;
	while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
			  chain->function == VK_LAYER_LINK_INFO)) {
		chain = (VkLayerInstanceCreateInfo *)chain->pNext;
	}
	if (!chain || !chain->u.pLayerInfo)
		return VK_ERROR_INITIALIZATION_FAILED;

	PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
	chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

	PFN_vkCreateInstance next_create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
	if (!next_create)
		return VK_ERROR_INITIALIZATION_FAILED;

	VkResult r = next_create(pCreateInfo, pAllocator, pInstance);
	if (r != VK_SUCCESS)
		return r;

	struct fsr4_inst *in = calloc(1, sizeof(*in));
	if (!in)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	in->key = *(void **)(*pInstance);
	in->inst = *pInstance;
	in->next_gipa = gipa;
	in->DestroyInstance = (PFN_vkDestroyInstance)gipa(*pInstance, "vkDestroyInstance");
	in->EnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
	in->GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties");
	in->GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pInstance, "vkGetPhysicalDeviceFeatures2");
	if (!in->GetPhysicalDeviceFeatures2)
		in->GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pInstance, "vkGetPhysicalDeviceFeatures2KHR");
	in->GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)gipa(*pInstance, "vkGetPhysicalDeviceProperties");

	pthread_mutex_lock(&g_mu);
	for (int i = 0; i < MAX_INSTS; i++) {
		if (!g_insts[i]) {
			g_insts[i] = in;
			break;
		}
	}
	pthread_mutex_unlock(&g_mu);
	return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_vkDestroyInstance(
	VkInstance instance, const VkAllocationCallbacks *pAllocator)
{
	struct fsr4_inst *in = inst_from_handle(instance);
	if (!in)
		return;
	PFN_vkDestroyInstance next_destroy = in->DestroyInstance;
	pthread_mutex_lock(&g_mu);
	for (int i = 0; i < MAX_INSTS; i++)
		if (g_insts[i] == in)
			g_insts[i] = NULL;
	pthread_mutex_unlock(&g_mu);
	free(in);
	next_destroy(instance, pAllocator);
}

/* ---- Layer Entry Points ---- */

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL denial_fsr4_GetDeviceProcAddr(VkDevice device, const char *pName)
{
	if (!pName)
		return NULL;
	if (strcmp(pName, "vkGetDeviceProcAddr") == 0)     return (PFN_vkVoidFunction)denial_fsr4_GetDeviceProcAddr;
	if (strcmp(pName, "vkDestroyDevice") == 0)         return (PFN_vkVoidFunction)hook_vkDestroyDevice;
	if (strcmp(pName, "vkCreateShaderModule") == 0)    return (PFN_vkVoidFunction)hook_vkCreateShaderModule;
	if (strcmp(pName, "vkDestroyShaderModule") == 0)   return (PFN_vkVoidFunction)hook_vkDestroyShaderModule;
	if (strcmp(pName, "vkCreateImageView") == 0)       return (PFN_vkVoidFunction)hook_vkCreateImageView;
	if (strcmp(pName, "vkDestroyImageView") == 0)      return (PFN_vkVoidFunction)hook_vkDestroyImageView;
	if (strcmp(pName, "vkDestroyBuffer") == 0)         return (PFN_vkVoidFunction)hook_vkDestroyBuffer;
	if (strcmp(pName, "vkUpdateDescriptorSets") == 0)  return (PFN_vkVoidFunction)hook_vkUpdateDescriptorSets;
	if (strcmp(pName, "vkAllocateCommandBuffers") == 0) return (PFN_vkVoidFunction)hook_vkAllocateCommandBuffers;
	if (strcmp(pName, "vkFreeCommandBuffers") == 0)    return (PFN_vkVoidFunction)hook_vkFreeCommandBuffers;
	if (strcmp(pName, "vkResetCommandPool") == 0)      return (PFN_vkVoidFunction)hook_vkResetCommandPool;
	if (strcmp(pName, "vkDestroyCommandPool") == 0)    return (PFN_vkVoidFunction)hook_vkDestroyCommandPool;
	if (strcmp(pName, "vkBeginCommandBuffer") == 0)    return (PFN_vkVoidFunction)hook_vkBeginCommandBuffer;
	if (strcmp(pName, "vkEndCommandBuffer") == 0)      return (PFN_vkVoidFunction)hook_vkEndCommandBuffer;
	if (strcmp(pName, "vkResetCommandBuffer") == 0)    return (PFN_vkVoidFunction)hook_vkResetCommandBuffer;
	if (strcmp(pName, "vkCmdUpdateBuffer") == 0)       return (PFN_vkVoidFunction)hook_vkCmdUpdateBuffer;
	if (strcmp(pName, "vkQueueSubmit") == 0)           return (PFN_vkVoidFunction)hook_vkQueueSubmit;

	struct fsr4_dev *d = device ? fsr4_dev_from_handle(device) : NULL;
	if (!d)
		return NULL;
	PFN_vkVoidFunction next_fn = d->next_gdpa(device, pName);
	if (!next_fn)
		return NULL;

	if (strcmp(pName, "vkQueueSubmit2") == 0)    return (PFN_vkVoidFunction)hook_vkQueueSubmit2;
	if (strcmp(pName, "vkQueueSubmit2KHR") == 0) return (PFN_vkVoidFunction)hook_vkQueueSubmit2KHR;

	if (strncmp(pName, "vkCmd", 5) == 0) {
		PFN_vkVoidFunction wrap = fsr4_lookup_cmd_wrapper(pName);
		if (wrap)
			return wrap;
	}
	return next_fn;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL denial_fsr4_GetInstanceProcAddr(VkInstance instance, const char *pName)
{
	if (!pName)
		return NULL;
	if (strcmp(pName, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)denial_fsr4_GetInstanceProcAddr;
	if (strcmp(pName, "vkCreateInstance") == 0)      return (PFN_vkVoidFunction)hook_vkCreateInstance;
	if (strcmp(pName, "vkDestroyInstance") == 0)     return (PFN_vkVoidFunction)hook_vkDestroyInstance;
	if (strcmp(pName, "vkCreateDevice") == 0)        return (PFN_vkVoidFunction)hook_vkCreateDevice;
	if (strcmp(pName, "vkGetDeviceProcAddr") == 0)   return (PFN_vkVoidFunction)denial_fsr4_GetDeviceProcAddr;

	struct fsr4_inst *in = instance ? inst_from_handle(instance) : NULL;
	if (!in)
		return NULL;
	return in->next_gipa(instance, pName);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pVersionStruct)
{
	if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT)
		return VK_ERROR_INITIALIZATION_FAILED;
	if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
		pVersionStruct->loaderLayerInterfaceVersion = 2;
		pVersionStruct->pfnGetInstanceProcAddr = denial_fsr4_GetInstanceProcAddr;
		pVersionStruct->pfnGetDeviceProcAddr = denial_fsr4_GetDeviceProcAddr;
		pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
	}
	return VK_SUCCESS;
}
