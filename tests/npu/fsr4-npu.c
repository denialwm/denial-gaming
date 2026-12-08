// Runs the FSR 4 INT8 network on the Hexagon NPU through QNN's HTP backend
// and compares its output with the NumPy reference.
//   fsr4-npu DIR [RUNS|stream] [copy|dmabuf] [default|burst]
//   fsr4-npu DIR frame DATA [RUNS]   (GPU passes too, see fsr4-gpu.h)
// DIR holds what fsr4/tools/qnn_graph.py writes: graph.bin (the network as
// plain ops), input.bin (a 960x540x16 int8 prepass tensor) and expected.bin
// (960x540x32 int16 head values). Every activation is int8 at scale 1; a
// conv's weight scale carries its requantization, so the NPU computes the
// same integers as the shaders, up to its rounding of ties. The prepared
// graph is kept in DIR/context.bin for the next start.
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "QnnInterface.h"
#include "QnnMem.h"
#include "HTP/QnnHtpDevice.h"
#include "QnnTypes.h"
#include "QnnOpDef.h"
#include "fsr4-gpu.h"
#include <math.h>

#define MAX_TENSORS 256

static QNN_INTERFACE_VER_TYPE q;
static Qnn_GraphHandle_t g;

static double now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec / 1e9;
}

static void check(Qnn_ErrorHandle_t e, const char *what) {
	if (e != QNN_SUCCESS) {
		fprintf(stderr, "fsr4-npu: %s failed: %lu\n", what, (unsigned long)e);
		exit(1);
	}
}

static void logcb(const char *fmt, QnnLog_Level_t level, uint64_t ts, va_list args) {
	(void)ts;
	if (level > QNN_LOG_LEVEL_WARN)
		return;
	fprintf(stderr, "qnn: ");
	vfprintf(stderr, fmt, args);
	fprintf(stderr, "\n");
}

static void *xmalloc(size_t n) {
	void *p = calloc(1, n);
	if (!p) {
		fprintf(stderr, "fsr4-npu: out of memory\n");
		exit(1);
	}
	return p;
}

static void *readfile(const char *dir, const char *name, size_t *size) {
	char path[4096];
	snprintf(path, sizeof path, "%s/%s", dir, name);
	FILE *f = fopen(path, "rb");
	if (!f) {
		perror(path);
		exit(1);
	}
	fseek(f, 0, SEEK_END);
	*size = ftell(f);
	fseek(f, 0, SEEK_SET);
	void *p = xmalloc(*size);
	if (fread(p, 1, *size, f) != *size) {
		perror(path);
		exit(1);
	}
	fclose(f);
	return p;
}

// Reader over graph.bin.
static const uint8_t *rp;
static uint32_t rd32(void) {
	uint32_t v;
	memcpy(&v, rp, 4);
	rp += 4;
	return v;
}

// Every graph tensor by id: its QNN tensor (dims stay allocated).
static Qnn_Tensor_t T[MAX_TENSORS];
static uint32_t *dims_of(uint32_t id) { return T[id].v1.dimensions; }

static char *name(const char *fmt, uint32_t a, uint32_t b) {
	char *s = xmalloc(32);
	snprintf(s, 32, fmt, a, b);
	return s;
}

static Qnn_Tensor_t mk(const char *nm, Qnn_TensorType_t type, Qnn_DataType_t dt, uint32_t rank,
		       uint32_t *dims, void *data, uint32_t bytes) {
	Qnn_Tensor_t t = QNN_TENSOR_INIT;
	t.version = QNN_TENSOR_VERSION_1;
	t.v1.name = nm;
	t.v1.type = type;
	t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_DENSE;
	t.v1.dataType = dt;
	t.v1.rank = rank;
	t.v1.dimensions = dims;
	t.v1.memType = QNN_TENSORMEMTYPE_RAW;
	t.v1.clientBuf.data = data;
	t.v1.clientBuf.dataSize = bytes;
	return t;
}

static void scale1(Qnn_Tensor_t *t, float s) {
	t->v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
	t->v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
	t->v1.quantizeParams.scaleOffsetEncoding.scale = s;
	t->v1.quantizeParams.scaleOffsetEncoding.offset = 0;
}

static void scales_axis(Qnn_Tensor_t *t, const float *s, uint32_t n, int32_t axis) {
	if (n == 1) {
		scale1(t, s[0]);
		return;
	}
	Qnn_ScaleOffset_t *so = xmalloc(n * sizeof *so);
	for (uint32_t i = 0; i < n; i++)
		so[i].scale = s[i], so[i].offset = 0;
	t->v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
	t->v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
	t->v1.quantizeParams.axisScaleOffsetEncoding.axis = axis;
	t->v1.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets = n;
	t->v1.quantizeParams.axisScaleOffsetEncoding.scaleOffset = so;
}

// An activation: NHWC, int8 or int16, scale 1. The graph's output is APP_READ.
static void act(uint32_t id, uint32_t h, uint32_t w, uint32_t c, int bits, Qnn_TensorType_t type) {
	uint32_t *d = xmalloc(16);
	d[0] = 1, d[1] = h, d[2] = w, d[3] = c;
	T[id] = mk(id ? name("t%u", id, 0) : "in", type,
		   bits == 16 ? QNN_DATATYPE_SFIXED_POINT_16 : QNN_DATATYPE_SFIXED_POINT_8, 4, d, NULL, 0);
	scale1(&T[id], 1.0f);
	check(q.tensorCreateGraphTensor(g, &T[id]), "activation tensor");
}

static Qnn_Param_t tparam(const char *pname, uint32_t id, uint32_t rank, uint32_t d0, uint32_t d1,
			  const uint32_t *vals) {
	uint32_t *d = xmalloc(8), n = rank == 1 ? d0 : d0 * d1;
	d[0] = d0, d[1] = d1;
	uint32_t *v = xmalloc(n * 4);
	memcpy(v, vals, n * 4);
	Qnn_Param_t p = QNN_PARAM_INIT;
	p.paramType = QNN_PARAMTYPE_TENSOR;
	p.name = pname;
	p.tensorParam = mk(name("p%u", id, 0), QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_UINT_32, rank,
			   d, v, n * 4);
	snprintf((char *)p.tensorParam.v1.name, 32, "p%u_%.20s", id, pname);
	check(q.tensorCreateGraphTensor(g, &p.tensorParam), "param tensor");
	return p;
}

static void node(const char *type, uint32_t id, Qnn_Param_t *params, uint32_t np,
		 Qnn_Tensor_t *ins, uint32_t ni, uint32_t out) {
	Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
	op.version = QNN_OPCONFIG_VERSION_1;
	op.v1.name = name("op%u", id, 0);
	op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
	op.v1.typeName = type;
	op.v1.numOfParams = np;
	op.v1.params = params;
	op.v1.numOfInputs = ni;
	op.v1.inputTensors = ins;
	op.v1.numOfOutputs = 1;
	op.v1.outputTensors = &T[out];
	check(q.graphAddNode(g, op), type);
}

// Builds the graph from graph.bin. Returns the output tensor id.
static uint32_t build(const uint8_t *buf, size_t size, uint32_t *convs) {
	if (size < 12 || memcmp(buf, "FSR4QNN1", 8)) {
		fprintf(stderr, "fsr4-npu: not a graph.bin\n");
		exit(1);
	}
	rp = buf + 8;
	uint32_t nops = rd32(), out = 0;
	act(0, 540, 960, 16, 8, QNN_TENSOR_TYPE_APP_WRITE);
	*convs = 0;
	for (uint32_t k = 0; k < nops; k++) {
		uint32_t kind = rd32();
		uint32_t o = rd32();
		int last = k == nops - 1;
		if (o >= MAX_TENSORS) {
			fprintf(stderr, "fsr4-npu: too many tensors\n");
			exit(1);
		}
		Qnn_TensorType_t ot = last ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
		if (kind == 1) {
			uint32_t in = rd32(), kh = rd32(), kw = rd32(), ci = rd32(), co = rd32(), st = rd32(),
				 pd = rd32(), relu = rd32(), bits = rd32(), ns = rd32();
			const float *sc = (const float *)rp;
			rp += ns * 4;
			void *w = (void *)rp;
			rp += kh * kw * ci * co;
			void *b = (void *)rp;
			rp += co * 4;
			uint32_t *id = dims_of(in);
			if (id[3] != ci) {
				fprintf(stderr, "fsr4-npu: op %u: %u input channels, weights take %u\n", k, id[3], ci);
				exit(1);
			}
			uint32_t h = (id[1] + 2 * pd - kh) / st + 1, wd = (id[2] + 2 * pd - kw) / st + 1;
			uint32_t *wdim = xmalloc(16), *bdim = xmalloc(4);
			wdim[0] = kh, wdim[1] = kw, wdim[2] = ci, wdim[3] = co, bdim[0] = co;
			Qnn_Tensor_t tw = mk(name("w%u", o, 0), QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_SFIXED_POINT_8,
					     4, wdim, w, kh * kw * ci * co);
			scales_axis(&tw, sc, ns, 3);
			Qnn_Tensor_t tb = mk(name("b%u", o, 0), QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_SFIXED_POINT_32,
					     1, bdim, b, co * 4);
			scales_axis(&tb, sc, ns, 0);	// input scale 1 times the weight scale
			check(q.tensorCreateGraphTensor(g, &tw), "weights");
			check(q.tensorCreateGraphTensor(g, &tb), "bias");
			uint32_t stv[2] = {st, st}, pv[4] = {pd, pd, pd, pd};
			Qnn_Param_t p[2] = {tparam(QNN_OP_CONV_2D_PARAM_STRIDE, o, 1, 2, 0, stv),
					    tparam(QNN_OP_CONV_2D_PARAM_PAD_AMOUNT, o, 2, 2, 2, pv)};
			uint32_t co_id = o;
			if (relu) {	// the conv writes a hidden tensor, Relu the real one
				co_id = MAX_TENSORS - 1 - k;
				act(co_id, h, wd, co, bits, QNN_TENSOR_TYPE_NATIVE);
			}
			act(o, h, wd, co, bits, ot);
			if (bits == 16) {	// the HTP has no int8-in, int16-out conv
				uint32_t c16 = MAX_TENSORS - 128 + k % 64;
				act(c16, id[1], id[2], ci, 16, QNN_TENSOR_TYPE_NATIVE);
				Qnn_Tensor_t cin[1] = {T[in]};
				node(QNN_OP_CONVERT, c16, NULL, 0, cin, 1, c16);
				in = c16;
			}
			Qnn_Tensor_t ins[3] = {T[in], tw, tb};
			node(QNN_OP_CONV_2D, co_id, p, 2, ins, 3, co_id);
			if (relu) {
				Qnn_Tensor_t rin[1] = {T[co_id]};
				node(QNN_OP_RELU, o, NULL, 0, rin, 1, o);
			}
			(*convs)++;
		} else if (kind == 2) {
			uint32_t n = rd32(), c = 0;
			Qnn_Tensor_t *ins = xmalloc(n * sizeof *ins);
			uint32_t *d0 = NULL;
			for (uint32_t i = 0; i < n; i++) {
				uint32_t id = rd32();
				ins[i] = T[id];
				d0 = dims_of(id);
				c += d0[3];
			}
			act(o, d0[1], d0[2], c, 8, ot);
			Qnn_Param_t p = QNN_PARAM_INIT;
			p.paramType = QNN_PARAMTYPE_SCALAR;
			p.name = QNN_OP_CONCAT_PARAM_AXIS;
			p.scalarParam.dataType = QNN_DATATYPE_UINT_32;
			p.scalarParam.uint32Value = 3;
			node(QNN_OP_CONCAT, o, &p, 1, ins, n, o);
		} else if (kind == 3 || kind == 4) {
			uint32_t in = rd32(), *d = dims_of(in);
			if (kind == 3)
				act(o, d[1] / 2, d[2] / 2, d[3] * 4, 8, ot);
			else
				act(o, d[1] * 2, d[2] * 2, d[3] / 4, 8, ot);
			uint32_t bs[2] = {2, 2};
			Qnn_Param_t p = tparam(kind == 3 ? QNN_OP_SPACE_TO_DEPTH_PARAM_BLOCK_SIZE
							 : QNN_OP_DEPTH_TO_SPACE_PARAM_BLOCK_SIZE, o, 1, 2, 0, bs);
			Qnn_Tensor_t ins[1] = {T[in]};
			node(kind == 3 ? QNN_OP_SPACE_TO_DEPTH : QNN_OP_DEPTH_TO_SPACE, o, &p, 1, ins, 1, o);
		} else {
			fprintf(stderr, "fsr4-npu: unknown op kind %u\n", kind);
			exit(1);
		}
		out = o;
	}
	return out;
}

static int heap_alloc(size_t size, void **map) {
	int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
	if (heap < 0) {
		perror("fsr4-npu: /dev/dma_heap/system");
		exit(1);
	}
	struct dma_heap_allocation_data a = {.len = size, .fd_flags = O_RDWR | O_CLOEXEC};
	if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &a) < 0) {
		perror("fsr4-npu: DMA_HEAP_IOCTL_ALLOC");
		exit(1);
	}
	close(heap);
	*map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0);
	if (*map == MAP_FAILED) {
		perror("fsr4-npu: mmap");
		exit(1);
	}
	return a.fd;
}

static void cpu_access(int fd, int end, int write) {
	struct dma_buf_sync s = {
		.flags = (end ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START) |
			 (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ)};
	ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

static void (*remote_register_buf)(void *buf, int size, int fd);

static Qnn_MemHandle_t mem_register(Qnn_ContextHandle_t ctx, int fd, void *map, size_t size,
				    uint32_t *dims, Qnn_DataType_t dtype) {
	if (!remote_register_buf) {
		void *rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
		remote_register_buf = rpc ? dlsym(rpc, "remote_register_buf") : NULL;
		if (!remote_register_buf) {
			fprintf(stderr, "fsr4-npu: no remote_register_buf in libcdsprpc.so\n");
			exit(1);
		}
	}
	remote_register_buf(map, (int)size, fd);
	Qnn_MemDescriptor_t d = QNN_MEM_DESCRIPTOR_INIT;
	d.memShape.numDim = 4;
	d.memShape.dimSize = dims;
	d.dataType = dtype;
	d.memType = QNN_MEM_TYPE_ION;
	d.ionInfo.fd = fd;
	Qnn_MemHandle_t h = NULL;
	check(q.memRegister(ctx, &d, 1, &h), "memRegister");
	return h;
}

static void power_vote(void) {
	QnnDevice_Infrastructure_t infra = NULL;
	check(q.deviceGetInfrastructure(&infra), "deviceGetInfrastructure");
	QnnHtpDevice_PerfInfrastructure_t perf = ((QnnHtpDevice_Infrastructure_t *)infra)->perfInfra;
	uint32_t id;
	check(perf.createPowerConfigId(0, 0, &id), "createPowerConfigId");
	QnnHtpPerfInfrastructure_PowerConfig_t dcvs;
	memset(&dcvs, 0, sizeof dcvs);
	dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
	QnnHtpPerfInfrastructure_DcvsV3_t *v = &dcvs.dcvsV3Config;
	v->contextId = id;
	v->setDcvsEnable = 1;
	v->dcvsEnable = 0;
	v->powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
	v->setSleepLatency = 1;
	v->sleepLatency = 40;
	v->setSleepDisable = 1;
	v->sleepDisable = 1;
	v->setBusParams = 1;
	v->busVoltageCornerMin = v->busVoltageCornerTarget = v->busVoltageCornerMax =
		DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
	v->setCoreParams = 1;
	v->coreVoltageCornerMin = v->coreVoltageCornerTarget = v->coreVoltageCornerMax =
		DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
	QnnHtpPerfInfrastructure_PowerConfig_t latency;
	memset(&latency, 0, sizeof latency);
	latency.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
	latency.rpcControlLatencyConfig = 100;
	const QnnHtpPerfInfrastructure_PowerConfig_t *configs[] = {&dcvs, &latency, NULL};
	check(perf.setPowerConfig(id, configs), "setPowerConfig");
}

// The prepared graph is kept in DIR/context.bin (a QNN context binary behind
// our header): preparing takes seconds, loading it back a fraction of that.
// The header names the graph.bin it came from (FNV-1a hash) and the ids of
// the input and output tensors, which a graph retrieved from a binary still
// uses. A binary QNN no longer accepts is prepared again.
struct cache_head {
	char magic[8];
	uint32_t graph_hash, in_id, out_id, out_type, out_dims[4];
	uint64_t size;
};

static uint32_t fnv1a(const uint8_t *p, size_t n) {
	uint32_t h = 2166136261u;
	while (n--)
		h = (h ^ *p++) * 16777619u;
	return h;
}

static Qnn_Tensor_t io_tensor(uint32_t id, const char *nm, Qnn_TensorType_t type, uint32_t dt,
			      const uint32_t *dims) {
	uint32_t *d = xmalloc(16);
	memcpy(d, dims, 16);
	Qnn_Tensor_t t = mk(nm, type, dt, 4, d, NULL, 0);
	scale1(&t, 1.0f);
	t.v1.id = id;
	return t;
}

static int load_cache(const char *path, uint32_t hash, Qnn_BackendHandle_t be, Qnn_DeviceHandle_t dev,
		      Qnn_ContextHandle_t *ctx, Qnn_Tensor_t *tin, Qnn_Tensor_t *tout) {
	FILE *f = fopen(path, "rb");
	if (!f)
		return 0;
	struct cache_head h;
	void *bin = NULL;
	int ok = fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "FSR4CTX1", 8) && h.graph_hash == hash;
	if (ok) {
		bin = xmalloc(h.size);
		ok = fread(bin, 1, h.size, f) == h.size;
	}
	fclose(f);
	if (ok)
		ok = q.contextCreateFromBinary(be, dev, NULL, bin, h.size, ctx, NULL) == QNN_SUCCESS &&
		     q.graphRetrieve(*ctx, "fsr4", &g) == QNN_SUCCESS;
	free(bin);
	if (!ok)
		return 0;
	static const uint32_t in_dims[4] = {1, 540, 960, 16};
	*tin = io_tensor(h.in_id, "in", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_SFIXED_POINT_8, in_dims);
	*tout = io_tensor(h.out_id, name("t%u", h.out_id, 0), QNN_TENSOR_TYPE_APP_READ, h.out_type, h.out_dims);
	return 1;
}

static void save_cache(const char *path, uint32_t hash, Qnn_ContextHandle_t ctx, const Qnn_Tensor_t *tin,
		       const Qnn_Tensor_t *tout) {
	Qnn_ContextBinarySize_t size, written;
	if (q.contextGetBinarySize(ctx, &size) != QNN_SUCCESS)
		return;
	void *bin = xmalloc(size);
	if (q.contextGetBinary(ctx, bin, size, &written) != QNN_SUCCESS) {
		free(bin);
		return;
	}
	struct cache_head h = {"FSR4CTX1", hash, tin->v1.id, tout->v1.id, tout->v1.dataType, {0}, written};
	memcpy(h.out_dims, tout->v1.dimensions, 16);
	char tmp[600];
	snprintf(tmp, sizeof tmp, "%s.tmp", path);
	FILE *f = fopen(tmp, "wb");
	int ok = f && fwrite(&h, sizeof h, 1, f) == 1 && fwrite(bin, 1, written, f) == written;
	if (f && fclose(f))
		ok = 0;
	if (ok && !rename(tmp, path))
		fprintf(stderr, "fsr4-npu: kept the prepared graph in %s (%.1f MB)\n", path, written / 1e6);
	else
		perror(tmp), unlink(tmp);
	free(bin);
}

// Frame mode. Compares what the GPU and NPU make with the references
// fsr4/tools/frame_data.py wrote, then times whole frames.
#define NPIX (1920 * 1080)

static float h2f(uint16_t h) {
	uint32_t s = (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
	float v = e == 0 ? m * (1.0f / 16777216.0f) : e == 31 ? (m ? NAN : INFINITY) : ldexpf(1024 + m, (int)e - 25);
	return s ? -v : v;
}

static void *data_file(const char *dir, const char *name, size_t want) {
	size_t n;
	void *p = readfile(dir, name, &n);
	if (n != want) {
		fprintf(stderr, "fsr4-npu: %s/%s is %zu bytes, not %zu\n", dir, name, n, want);
		exit(1);
	}
	return p;
}

// RGB of an RGBA fp16 image as floats.
static float *rgb_of_half(const uint16_t *h) {
	float *f = xmalloc(NPIX * 12);
	for (size_t i = 0; i < NPIX; i++)
		for (int c = 0; c < 3; c++)
			f[i * 3 + c] = h2f(h[i * 4 + c]);
	return f;
}

static void report_i8(const char *what, const int8_t *got, const int8_t *ref, size_t n) {
	size_t same = 0;
	int maxd = 0;
	for (size_t i = 0; i < n; i++) {
		int d = abs(got[i] - ref[i]);
		same += d == 0;
		maxd = d > maxd ? d : maxd;
	}
	printf("  %-34s %.4f%% exact, max diff %d\n", what, 100.0 * same / n, maxd);
}

static void report_u8(const char *what, const uint8_t *got, const uint8_t *ref, size_t n) {
	size_t same = 0;
	int maxd = 0;
	double sum = 0;
	for (size_t i = 0; i < n; i++) {
		int d = abs(got[i] - ref[i]);
		same += d == 0;
		maxd = d > maxd ? d : maxd;
		sum += d;
	}
	printf("  %-34s %.4f%% exact, max diff %d, mean %.5f of 255\n", what, 100.0 * same / n, maxd, sum / n);
}

// Two RGB float images, values in the encoded range (peak 1).
static void report_rgb(const char *what, const float *got, const float *ref) {
	double sum = 0, sq = 0, maxd = 0;
	for (size_t i = 0; i < NPIX * 3; i++) {
		double d = fabs((double)got[i] - ref[i]);
		sum += d;
		sq += d * d;
		maxd = d > maxd ? d : maxd;
	}
	double mse = sq / (NPIX * 3);
	printf("  %-34s %.2f dB, mean diff %.2e, max %.5f\n", what, mse ? 10 * log10(1 / mse) : INFINITY,
	       sum / (NPIX * 3), maxd);
}

static int run_frame(const char *dir, const char *data, int runs, Qnn_Tensor_t *tin, Qnn_Tensor_t *tout, int infd,
		     void *inmap, size_t insize, int outfd, void *outmap, size_t outsize) {
	gpu_init(dir, data, infd, insize, outfd, outsize);
	uint16_t *half4 = xmalloc(NPIX * 8);
	uint8_t *rec = xmalloc(NPIX * 4);

	printf("prepass on the GPU (%.2f ms):\n", gpu_prepass() * 1e3);
	cpu_access(infd, 0, 0);
	report_i8("tensor vs prepass.py", inmap, data_file(data, "ref_tensor.bin", insize), insize);
	report_i8("tensor vs AMD", inmap, data_file(data, "amd_tensor.bin", insize), insize);
	cpu_access(infd, 1, 0);
	gpu_download(G_HR, half4);
	float *hr = rgb_of_half(half4);
	report_rgb("HistoryReprojected vs prepass.py", hr, data_file(data, "ref_hr.bin", NPIX * 12));
	report_rgb("HistoryReprojected vs AMD", hr, rgb_of_half(data_file(data, "amd_hr.bin", NPIX * 8)));

	// The final pass alone: the exact network's head and AMD's reprojection.
	gpu_upload(G_HR, "amd_hr.bin");
	void *headv = data_file(data, "head.bin", outsize);
	cpu_access(outfd, 0, 1);
	memcpy(outmap, headv, outsize);
	cpu_access(outfd, 1, 1);
	printf("final pass on the GPU, exact head (%.2f ms):\n", gpu_final() * 1e3);
	gpu_download(G_HISTORY, half4);
	float *hist = rgb_of_half(half4);
	report_rgb("History vs final.py", hist, data_file(data, "ref_history.bin", NPIX * 12));
	float *amd_hist = rgb_of_half(data_file(data, "amd_history.bin", NPIX * 8));
	report_rgb("History vs AMD", hist, amd_hist);
	gpu_download(G_RECURRENT, rec);
	report_u8("Recurrent vs final.py", rec, data_file(data, "ref_recurrent.bin", NPIX * 4), NPIX * 4);
	uint8_t *amd_rec = data_file(data, "amd_recurrent.bin", NPIX * 4);
	report_u8("Recurrent vs AMD", rec, amd_rec, NPIX * 4);

	// The whole frame from last frame's state: GPU, NPU, GPU, no copies.
	gpu_upload(G_HISTORY, "history.bin");
	gpu_upload(G_RECURRENT, "recurrent.bin");
	double tp = gpu_prepass(), t0 = now();
	check(q.graphExecute(g, tin, 1, tout, 1, NULL, NULL), "graphExecute");
	double tn = now() - t0, tf = gpu_final();
	printf("whole frame (prepass %.2f ms, network %.2f ms, final %.2f ms):\n", tp * 1e3, tn * 1e3, tf * 1e3);
	gpu_download(G_HISTORY, half4);
	report_rgb("History vs AMD", rgb_of_half(half4), amd_hist);
	gpu_download(G_RECURRENT, rec);
	report_u8("Recurrent vs AMD", rec, amd_rec, NPIX * 4);

	// Timing: the frame loop over its own state.
	double sum[3] = {0}, best = 1e9, all = now();
	for (int r = 0; r < runs; r++) {
		double a = now();
		sum[0] += gpu_prepass();
		double b = now();
		check(q.graphExecute(g, tin, 1, tout, 1, NULL, NULL), "graphExecute");
		sum[1] += now() - b;
		sum[2] += gpu_final();
		double d = now() - a;
		best = d < best ? d : best;
	}
	all = (now() - all) / (runs ? runs : 1);
	printf("%d frames: %.2f ms mean (prepass %.2f, network %.2f, final %.2f), best %.2f ms\n", runs, all * 1e3,
	       sum[0] / runs * 1e3, sum[1] / runs * 1e3, sum[2] / runs * 1e3, best * 1e3);
	return 0;
}

int main(int argc, char **argv) {
	if (argc < 2) {
		fprintf(stderr, "usage: fsr4-npu DIR [RUNS|stream] [copy|dmabuf] [default|burst]\n"
				"       fsr4-npu DIR frame DATA [RUNS]\n");
		return 2;
	}
	const char *dir = argv[1];
	// stream: read input tensors from stdin, write head values to stdout,
	// one per frame, for a closed loop driven from elsewhere.
	int stream = argc > 2 && !strcmp(argv[2], "stream");
	// frame DATA: the whole frame on this phone, prepass and final pass on
	// the GPU, the network on the NPU, checked against DATA's references.
	int frame = argc > 3 && !strcmp(argv[2], "frame");
	const char *data = frame ? argv[3] : NULL;
	int runs = frame ? (argc > 4 ? atoi(argv[4]) : 20) : argc > 2 && !stream ? atoi(argv[2]) : 20;
	// The HTP library prints its progress on stdout: keep the real stdout for
	// frames and send everything else to stderr.
	FILE *frames_out = stdout;
	if (stream) {
		frames_out = fdopen(dup(1), "wb");
		dup2(2, 1);
	}
	int dmabuf = frame || (argc > 3 && !strcmp(argv[3], "dmabuf"));
	int burst = frame || (argc > 4 && !strcmp(argv[4], "burst"));
	size_t gsize, insize, expsize;
	uint8_t *gbuf = readfile(dir, "graph.bin", &gsize);
	int8_t *in = readfile(dir, "input.bin", &insize);
	void *expv = readfile(dir, "expected.bin", &expsize);

	void *so = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "fsr4-npu: %s\n", dlerror());
		return 1;
	}
	typedef Qnn_ErrorHandle_t (*Providers)(const QnnInterface_t ***, uint32_t *);
	Providers get = (Providers)dlsym(so, "QnnInterface_getProviders");
	const QnnInterface_t **prov;
	uint32_t n;
	check(get(&prov, &n), "getProviders");
	q = prov[0]->QNN_INTERFACE_VER_NAME;
	Qnn_LogHandle_t log = NULL;
	if (q.logCreate)
		q.logCreate(logcb, QNN_LOG_LEVEL_WARN, &log);
	Qnn_BackendHandle_t be;
	check(q.backendCreate(log, NULL, &be), "backendCreate");
	Qnn_DeviceHandle_t dev = NULL;
	if (q.deviceCreate && q.deviceCreate(log, NULL, &dev) != QNN_SUCCESS)
		dev = NULL;
	if (burst)
		power_vote();
	Qnn_ContextHandle_t ctx;
	Qnn_Tensor_t tin, tout;
	char cpath[512];
	snprintf(cpath, sizeof cpath, "%s/context.bin", dir);
	uint32_t hash = fnv1a(gbuf, gsize);
	double t0 = now();
	if (load_cache(cpath, hash, be, dev, &ctx, &tin, &tout)) {
		printf("graph: loaded prepared graph in %.0f ms\n", (now() - t0) * 1e3);
	} else {
		check(q.contextCreate(be, dev, NULL, &ctx), "contextCreate");
		check(q.graphCreate(ctx, "fsr4", NULL, &g), "graphCreate");
		uint32_t convs;
		uint32_t oid = build(gbuf, gsize, &convs);
		tin = T[0], tout = T[oid];
		t0 = now();
		check(q.graphFinalize(g, NULL, NULL), "graphFinalize");
		printf("graph: %u convs, finalize %.0f ms\n", convs, (now() - t0) * 1e3);
		save_cache(cpath, hash, ctx, &tin, &tout);
	}
	uint32_t *od = tout.v1.dimensions;
	size_t nout = (size_t)od[1] * od[2] * od[3];
	// A graph cut short for debugging ends on an int8 tensor.
	size_t osz = tout.v1.dataType == QNN_DATATYPE_SFIXED_POINT_16 ? 2 : 1;
	if (insize != 540 * 960 * 16 || expsize != nout * osz) {
		fprintf(stderr, "fsr4-npu: input or expected size does not match the graph\n");
		return 1;
	}

	void *outv = xmalloc(nout * 2);
	int infd = -1, outfd = -1;
	void *inmap = NULL, *outmap = NULL;
	if (dmabuf) {
		infd = heap_alloc(insize, &inmap);
		outfd = heap_alloc(nout * osz, &outmap);
		cpu_access(infd, 0, 1);
		memcpy(inmap, in, insize);
		cpu_access(infd, 1, 1);
		tin.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
		tin.v1.memHandle = mem_register(ctx, infd, inmap, insize, tin.v1.dimensions,
						QNN_DATATYPE_SFIXED_POINT_8);
		tout.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
		tout.v1.memHandle = mem_register(ctx, outfd, outmap, nout * osz, od, tout.v1.dataType);
	} else {
		tin.v1.clientBuf.data = in;
		tin.v1.clientBuf.dataSize = insize;
		tout.v1.clientBuf.data = outv;
		tout.v1.clientBuf.dataSize = nout * osz;
	}
	check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
	if (frame) {
		if (osz != 2) {
			fprintf(stderr, "fsr4-npu: frame mode needs the whole graph\n");
			return 1;
		}
		return run_frame(dir, data, runs, &tin, &tout, infd, inmap, insize, outfd, outmap, nout * osz);
	}
	if (stream) {
		int frames = 0;
		if (dmabuf)
			cpu_access(infd, 0, 1);
		while (fread(dmabuf ? inmap : (void *)in, 1, insize, stdin) == insize) {
			if (dmabuf)
				cpu_access(infd, 1, 1);
			check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
			if (dmabuf) {
				cpu_access(outfd, 0, 0);
				memcpy(outv, outmap, nout * osz);
				cpu_access(outfd, 1, 0);
			}
			if (fwrite(outv, osz, nout, frames_out) != nout || fflush(frames_out))
				break;
			if (dmabuf)
				cpu_access(infd, 0, 1);
			frames++;
		}
		fprintf(stderr, "fsr4-npu: %d frames streamed\n", frames);
		q.contextFree(ctx, NULL);
		return 0;
	}
	t0 = now();
	double best = 1e9;
	for (int r = 0; r < runs; r++) {
		double t1 = now();
		check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
		double d = now() - t1;
		if (d < best)
			best = d;
	}
	double mean = (now() - t0) / (runs ? runs : 1);
	if (dmabuf) {
		cpu_access(outfd, 0, 0);
		memcpy(outv, outmap, nout * osz);
		cpu_access(outfd, 1, 0);
	}

	const char *save = getenv("FSR4_SAVE");	// debugging: keep the NPU's output
	if (save) {
		FILE *f = fopen(save, "wb");
		if (!f || fwrite(outv, osz, nout, f) != nout)
			perror(save);
		if (f)
			fclose(f);
	}
	// The head values feed sigmoids with slope 1/1420: off by a few is
	// invisible, but every value should be close.
	size_t same = 0, small = 0;
	int maxd = 0;
	double sum = 0;
	for (size_t i = 0; i < nout; i++) {
		int o = osz == 2 ? ((int16_t *)outv)[i] : ((int8_t *)outv)[i];
		int e = osz == 2 ? ((int16_t *)expv)[i] : ((int8_t *)expv)[i];
		int d = abs(o - e);
		same += d == 0;
		small += d <= 16;
		if (d > maxd)
			maxd = d;
		sum += d;
	}
	printf("%s %s: %.2f ms mean, %.2f ms best over %d runs\n", dmabuf ? "dmabuf" : "copy",
	       burst ? "burst" : "default", mean * 1e3, best * 1e3, runs);
	printf("head values: %.4f%% exact, %.4f%% within 16, max diff %d, mean diff %.3f (%zu values)\n",
	       100.0 * same / nout, 100.0 * small / nout, maxd, sum / nout, nout);
	q.contextFree(ctx, NULL);
	if (dev && q.deviceFree)
		q.deviceFree(dev);
	q.backendFree(be);
	return 0;
}
