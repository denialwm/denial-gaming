// 3x3 convolutions on the Hexagon NPU through QNN's HTP backend, checked
// against the CPU. The layer an image upscaler is built from: NHWC, 16 to
// 16 channels, stride 1, same padding, LAYERS of them chained in one graph so
// the middle layers stay on the NPU.
//   qnn-conv fp16|int8 [HEIGHT WIDTH] [RUNS] [LAYERS] [copy|dmabuf] [default|burst|poll]
// copy hands QNN client buffers, which it copies to the NPU on every run.
// dmabuf allocates the input and output from /dev/dma_heap/system, as a GPU
// frame would be, registers them with FastRPC (libcdsprpc's
// remote_register_buf, as for any buffer it did not allocate) and with QNN
// as shared buffers: the NPU reads and writes them in place.
// burst votes the HTP's clocks and bus to their maximum and keeps it awake
// between calls; poll adds FastRPC polling, a CPU core spinning for each
// answer instead of sleeping on it. default leaves QNN's own vote.
// fp16: half floats throughout; passes when every output is within FP16
// tolerance of the CPU's. int8: 8-bit activations (zero point 128) and
// weights (symmetric), 32-bit biases, requantized after every layer. The CPU
// computes the same int8 chain and the exact float one; the NPU passes when
// its distance from the float result is no worse than the CPU int8 chain's
// (one layer: at least 99.9% of outputs within one step of the CPU's).
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <math.h>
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

#define C 16
#define K 3
#define MAX_LAYERS 64

static QNN_INTERFACE_VER_TYPE q;
static int int8;

// Scales of the int8 graph. Input in [-1, 1], every later activation in
// [-2, 2], weights in [-1/8, 1/8].
#define IN_SCALE (2.0f / 255)
#define ACT_SCALE (4.0f / 255)
#define ACT_OFFSET (-128)
#define W_SCALE (0.125f / 127)

static double now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec / 1e9;
}

static void check(Qnn_ErrorHandle_t e, const char *what) {
	if (e != QNN_SUCCESS) {
		fprintf(stderr, "qnn-conv: %s failed: %lu\n", what, (unsigned long)e);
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

static Qnn_Tensor_t tensor(const char *name, Qnn_TensorType_t type, Qnn_DataType_t dtype,
			   float scale, int32_t offset, uint32_t *dims, uint32_t rank, void *data,
			   uint32_t bytes) {
	Qnn_Tensor_t t = QNN_TENSOR_INIT;
	t.version = QNN_TENSOR_VERSION_1;
	t.v1.name = name;
	t.v1.type = type;
	t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_DENSE;
	t.v1.dataType = dtype;
	if (scale != 0) {
		t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
		t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
		t.v1.quantizeParams.scaleOffsetEncoding.scale = scale;
		t.v1.quantizeParams.scaleOffsetEncoding.offset = offset;
	}
	t.v1.rank = rank;
	t.v1.dimensions = dims;
	t.v1.memType = QNN_TENSORMEMTYPE_RAW;
	t.v1.clientBuf.data = data;
	t.v1.clientBuf.dataSize = bytes;
	return t;
}

// An activation tensor: half floats, or unsigned 8-bit at the layer's scale.
static Qnn_Tensor_t act(const char *name, Qnn_TensorType_t type, float scale, uint32_t *dims) {
	return int8 ? tensor(name, type, QNN_DATATYPE_UFIXED_POINT_8, scale, ACT_OFFSET, dims, 4, NULL, 0)
		    : tensor(name, type, QNN_DATATYPE_FLOAT_16, 0, 0, dims, 4, NULL, 0);
}

static Qnn_Tensor_t u32param(const char *name, uint32_t *dims, uint32_t rank, uint32_t *data,
			     uint32_t count) {
	return tensor(name, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_UINT_32, 0, 0, dims, rank, data,
		      count * 4);
}

static uint8_t quant_act(float real, float scale) {
	long v = lrintf(real / scale) - ACT_OFFSET;
	return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
}

// A dma-buf from the system heap, mapped. Returns its fd.
static int heap_alloc(size_t size, void **map) {
	int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
	if (heap < 0) {
		perror("qnn-conv: /dev/dma_heap/system");
		exit(1);
	}
	struct dma_heap_allocation_data a = {.len = size, .fd_flags = O_RDWR | O_CLOEXEC};
	if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &a) < 0) {
		perror("qnn-conv: DMA_HEAP_IOCTL_ALLOC");
		exit(1);
	}
	close(heap);
	*map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0);
	if (*map == MAP_FAILED) {
		perror("qnn-conv: mmap");
		exit(1);
	}
	return a.fd;
}

// Brackets CPU access to a dma-buf, so caches and the device agree.
static void cpu_access(int fd, int end, int write) {
	struct dma_buf_sync s = {
		.flags = (end ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START) |
			 (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ)};
	ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

// FastRPC's registration of a buffer it did not allocate; fd -1 removes it.
static void (*remote_register_buf)(void *buf, int size, int fd);

static Qnn_MemHandle_t mem_register(Qnn_ContextHandle_t ctx, int fd, void *map, size_t size,
				    uint32_t *dims, Qnn_DataType_t dtype) {
	if (!remote_register_buf) {
		void *rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
		remote_register_buf = rpc ? dlsym(rpc, "remote_register_buf") : NULL;
		if (!remote_register_buf) {
			fprintf(stderr, "qnn-conv: no remote_register_buf in libcdsprpc.so\n");
			exit(1);
		}
	}
	remote_register_buf(map, (int)size, fd);
	// The HTP backend takes shared buffers as QNN_MEM_TYPE_ION, whatever
	// allocated them; QNN_MEM_TYPE_DMA_BUF is for other backends.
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

// Votes the HTP to its maximum clocks and keeps it from sleeping; with poll,
// FastRPC also spins for each answer.
static void power_vote(int poll) {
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
	QnnHtpPerfInfrastructure_PowerConfig_t polling;
	memset(&polling, 0, sizeof polling);
	polling.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
	polling.rpcPollingTimeConfig = 9999;
	const QnnHtpPerfInfrastructure_PowerConfig_t *configs[] = {&dcvs, &latency,
								     poll ? &polling : NULL, NULL};
	check(perf.setPowerConfig(id, configs), "setPowerConfig");
}

// One reference layer in float: same padding, NHWC, weights [ky][kx][in][out].
static void conv_ref(const float *in, float *out, const float *w, const float *b, uint32_t H,
		     uint32_t W) {
	for (uint32_t y = 0; y < H; y++)
		for (uint32_t x = 0; x < W; x++)
			for (int o = 0; o < C; o++) {
				float s = b[o];
				for (int ky = 0; ky < K; ky++)
					for (int kx = 0; kx < K; kx++) {
						int yy = (int)y + ky - 1, xx = (int)x + kx - 1;
						if (yy < 0 || xx < 0 || yy >= (int)H || xx >= (int)W)
							continue;
						const float *p = in + ((size_t)yy * W + xx) * C;
						const float *k = w + ((size_t)(ky * K + kx) * C) * C + o;
						for (int i = 0; i < C; i++)
							s += p[i] * k[(size_t)i * C];
					}
				out[((size_t)y * W + x) * C + o] = s;
			}
}

int main(int argc, char **argv) {
	if (argc < 2 || (strcmp(argv[1], "fp16") && strcmp(argv[1], "int8"))) {
		fprintf(stderr, "usage: qnn-conv fp16|int8 [HEIGHT WIDTH] [RUNS] [LAYERS]\n");
		return 2;
	}
	int8 = !strcmp(argv[1], "int8");
	uint32_t H = argc > 3 ? atoi(argv[2]) : 256, W = argc > 3 ? atoi(argv[3]) : 256;
	int runs = argc > 4 ? atoi(argv[4]) : 50;
	int layers = argc > 5 ? atoi(argv[5]) : 1;
	if (layers < 1 || layers > MAX_LAYERS)
		layers = 1;
	int dmabuf = argc > 6 && !strcmp(argv[6], "dmabuf");
	const char *power = argc > 7 ? argv[7] : "default";

	void *so = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "qnn-conv: %s\n", dlerror());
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
	if (strcmp(power, "default"))
		power_vote(!strcmp(power, "poll"));
	Qnn_ContextHandle_t ctx;
	check(q.contextCreate(be, dev, NULL, &ctx), "contextCreate");
	Qnn_GraphHandle_t g;
	check(q.graphCreate(ctx, "conv", NULL, &g), "graphCreate");

	// The same data for both types: real values, then each type's encoding.
	size_t nin = (size_t)H * W * C, nw = K * K * C * C;
	float *rin = malloc(nin * 4), *rw = malloc(nw * 4), rb[C];
	srand(1);
	for (size_t i = 0; i < nin; i++)
		rin[i] = (rand() % 2001 - 1000) / 1000.0f;
	for (size_t i = 0; i < nw; i++)
		rw[i] = (rand() % 2001 - 1000) / 8000.0f;
	for (int i = 0; i < C; i++)
		rb[i] = (rand() % 201 - 100) / 1000.0f;

	size_t esize = int8 ? 1 : 2;
	void *in = malloc(nin * esize), *out = malloc(nin * esize), *w = malloc(nw * esize);
	_Float16 hb[C];
	static int32_t qb[MAX_LAYERS][C];
	for (size_t i = 0; i < nin; i++) {
		if (int8)
			((uint8_t *)in)[i] = quant_act(rin[i], IN_SCALE);
		else
			((_Float16 *)in)[i] = (_Float16)rin[i];
	}
	for (size_t i = 0; i < nw; i++) {
		if (int8)
			((int8_t *)w)[i] = (int8_t)lrintf(rw[i] / W_SCALE);
		else
			((_Float16 *)w)[i] = (_Float16)rw[i];
	}
	for (int i = 0; i < C; i++)
		hb[i] = (_Float16)rb[i];
	for (int l = 0; l < layers; l++)
		for (int i = 0; i < C; i++)
			qb[l][i] = lrintf(rb[i] / ((l ? ACT_SCALE : IN_SCALE) * W_SCALE));

	uint32_t din[4] = {1, H, W, C}, dw[4] = {K, K, C, C}, db[1] = {C};
	Qnn_Tensor_t tin = act("in", QNN_TENSOR_TYPE_APP_WRITE, IN_SCALE, din);
	Qnn_Tensor_t tw = int8
		? tensor("w", QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_SFIXED_POINT_8, W_SCALE, 0, dw, 4, w, nw)
		: tensor("w", QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_16, 0, 0, dw, 4, w, nw * 2);
	check(q.tensorCreateGraphTensor(g, &tin), "tensor in");
	check(q.tensorCreateGraphTensor(g, &tw), "tensor w");
	Qnn_Tensor_t tout;

	uint32_t dstride[1] = {2}, stride[2] = {1, 1}, dpad[2] = {2, 2}, pad[4] = {1, 1, 1, 1};
	Qnn_Tensor_t prev = tin;
	static char names[MAX_LAYERS][4][24];
	for (int l = 0; l < layers; l++) {
		snprintf(names[l][0], 24, "stride%d", l);
		snprintf(names[l][1], 24, "pad%d", l);
		snprintf(names[l][2], 24, "conv%d", l);
		snprintf(names[l][3], 24, "b%d", l);
		Qnn_Tensor_t tb = int8
			? tensor(names[l][3], QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_SFIXED_POINT_32,
				 (l ? ACT_SCALE : IN_SCALE) * W_SCALE, 0, db, 1, qb[l], sizeof qb[l])
			: tensor(names[l][3], QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_16, 0, 0, db, 1,
				 hb, sizeof hb);
		check(q.tensorCreateGraphTensor(g, &tb), "tensor b");
		Qnn_Param_t params[2] = {QNN_PARAM_INIT, QNN_PARAM_INIT};
		params[0].paramType = QNN_PARAMTYPE_TENSOR;
		params[0].name = QNN_OP_CONV_2D_PARAM_STRIDE;
		params[0].tensorParam = u32param(names[l][0], dstride, 1, stride, 2);
		params[1].paramType = QNN_PARAMTYPE_TENSOR;
		params[1].name = QNN_OP_CONV_2D_PARAM_PAD_AMOUNT;
		params[1].tensorParam = u32param(names[l][1], dpad, 2, pad, 4);
		check(q.tensorCreateGraphTensor(g, &params[0].tensorParam), "tensor stride");
		check(q.tensorCreateGraphTensor(g, &params[1].tensorParam), "tensor pad");
		int last = l == layers - 1;
		Qnn_Tensor_t next = act(last ? "out" : names[l][2],
					last ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE, ACT_SCALE, din);
		check(q.tensorCreateGraphTensor(g, &next), "tensor out");
		Qnn_Tensor_t ins[3] = {prev, tw, tb}, outs[1] = {next};
		Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
		op.version = QNN_OPCONFIG_VERSION_1;
		op.v1.name = names[l][2];
		op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
		op.v1.typeName = QNN_OP_CONV_2D;
		op.v1.numOfParams = 2;
		op.v1.params = params;
		op.v1.numOfInputs = 3;
		op.v1.inputTensors = ins;
		op.v1.numOfOutputs = 1;
		op.v1.outputTensors = outs;
		check(q.graphAddNode(g, op), "graphAddNode");
		prev = next;
	}
	tout = prev;
	double t0 = now();
	check(q.graphFinalize(g, NULL, NULL), "graphFinalize");
	printf("finalize %.1f ms\n", (now() - t0) * 1e3);

	int infd = -1, outfd = -1;
	void *inmap = NULL, *outmap = NULL;
	if (dmabuf) {
		Qnn_DataType_t dt = int8 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
		infd = heap_alloc(nin * esize, &inmap);
		outfd = heap_alloc(nin * esize, &outmap);
		cpu_access(infd, 0, 1);
		memcpy(inmap, in, nin * esize);
		cpu_access(infd, 1, 1);
		tin.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
		tin.v1.memHandle = mem_register(ctx, infd, inmap, nin * esize, din, dt);
		tout.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
		tout.v1.memHandle = mem_register(ctx, outfd, outmap, nin * esize, din, dt);
	} else {
		tin.v1.clientBuf.data = in;
		tin.v1.clientBuf.dataSize = nin * esize;
		tout.v1.clientBuf.data = out;
		tout.v1.clientBuf.dataSize = nin * esize;
	}
	check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
	if (dmabuf) {	// clear it: the timed runs must write it again
		cpu_access(outfd, 0, 1);
		memset(outmap, 0, nin * esize);
		cpu_access(outfd, 1, 1);
	}
	t0 = now();
	for (int r = 0; r < runs; r++)
		check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
	double npu = (now() - t0) / runs;
	if (dmabuf) {
		cpu_access(outfd, 0, 0);
		memcpy(out, outmap, nin * esize);
		cpu_access(outfd, 1, 0);
	}

	// The CPU reference, from the values the NPU was given: dequantized (or
	// half-float) inputs and weights, then each layer rounded to the type.
	float *cur = malloc(nin * 4), *ref = malloc(nin * 4), *fw = malloc(nw * 4), fb[MAX_LAYERS][C];
	float *exact = malloc(nin * 4), *eref = malloc(nin * 4);
	for (size_t i = 0; i < nin; i++)
		cur[i] = int8 ? IN_SCALE * (((uint8_t *)in)[i] + ACT_OFFSET) : (float)((_Float16 *)in)[i];
	for (size_t i = 0; i < nw; i++)
		fw[i] = int8 ? W_SCALE * ((int8_t *)w)[i] : (float)((_Float16 *)w)[i];
	for (int l = 0; l < layers; l++)
		for (int i = 0; i < C; i++)
			fb[l][i] = int8 ? qb[l][i] * (l ? ACT_SCALE : IN_SCALE) * W_SCALE : (float)hb[i];
	memcpy(exact, cur, nin * 4);
	t0 = now();
	for (int l = 0; l < layers; l++) {
		conv_ref(cur, ref, fw, fb[l], H, W);
		if (int8)
			conv_ref(exact, eref, fw, fb[l], H, W);
		for (size_t i = 0; i < nin; i++) {
			cur[i] = int8 ? ACT_SCALE * (quant_act(ref[i], ACT_SCALE) + ACT_OFFSET)
				      : (float)(_Float16)ref[i];
			exact[i] = eref[i];
		}
	}
	double cpu = now() - t0;
	// int8: distances in output steps; fp16: absolute.
	double maxerr = 0, sumerr = 0, npu_exact = 0, cpu_exact = 0;
	size_t bad = 0;
	for (size_t i = 0; i < nin; i++) {
		double e;
		if (int8) {
			int o = ((uint8_t *)out)[i], r = quant_act(ref[i], ACT_SCALE);
			e = abs(o - r);
			if (e > 1)
				bad++;
			double x = exact[i] / ACT_SCALE - ACT_OFFSET;
			npu_exact += fabs(o - x);
			cpu_exact += fabs(r - x);
		} else {
			e = fabs((double)((_Float16 *)out)[i] - ref[i]);
			if (e > 0.02 + 0.01 * fabs(ref[i]))
				bad++;
		}
		if (e > maxerr)
			maxerr = e;
		sumerr += e;
	}
	double macs = (double)H * W * C * C * K * K * layers;
	printf("%s %s %s %ux%u, %d channels, %d layers: NPU %.3f ms (%.1f GMAC/s), CPU reference %.1f ms (one core, scalar)\n",
	       argv[1], dmabuf ? "dmabuf" : "copy", power, H, W, C, layers, npu * 1e3, macs / npu / 1e9, cpu * 1e3);
	printf("against the CPU %s chain: max %.5f%s, mean %.6f, %zu of %zu beyond %s\n", argv[1],
	       maxerr, int8 ? " steps" : "", sumerr / nin, bad, nin, int8 ? "one step" : "tolerance");
	if (int8)
		printf("against exact float: NPU mean %.3f steps, CPU int8 chain %.3f steps\n",
		       npu_exact / nin, cpu_exact / nin);
	if (dmabuf) {
		Qnn_MemHandle_t h[2] = {tin.v1.memHandle, tout.v1.memHandle};
		q.memDeRegister(h, 2);
		remote_register_buf(inmap, (int)(nin * esize), -1);
		remote_register_buf(outmap, (int)(nin * esize), -1);
	}
	q.contextFree(ctx, NULL);
	if (dev && q.deviceFree)
		q.deviceFree(dev);
	q.backendFree(be);
	int pass = !int8 ? bad == 0
		: layers == 1 ? bad * 1000 <= nin
			      : npu_exact <= cpu_exact * 1.05;
	puts(pass ? "PASS" : "FAIL");
	return pass ? 0 : 1;
}
