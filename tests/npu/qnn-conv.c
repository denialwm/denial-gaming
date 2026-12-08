// FP16 3x3 convolutions on the Hexagon NPU through QNN, checked against the
// CPU. The layer an image upscaler is built from: NHWC, 16 to 16 channels,
// stride 1, same padding, LAYERS of them chained in one graph so the middle
// layers stay on the NPU.
//   qnn-conv [BACKEND_LIB] [HEIGHT WIDTH] [RUNS] [LAYERS]
// BACKEND_LIB defaults to libQnnHtp.so (QNN's CPU backend has no FP16).
// Exits 0 when every output is within FP16 tolerance of the CPU's result.
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnOpDef.h"

#define C 16
#define K 3

static QNN_INTERFACE_VER_TYPE q;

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

static Qnn_Tensor_t tensor(const char *name, Qnn_TensorType_t type, uint32_t *dims, uint32_t rank,
			   void *data, uint32_t bytes) {
	Qnn_Tensor_t t = QNN_TENSOR_INIT;
	t.version = QNN_TENSOR_VERSION_1;
	t.v1.name = name;
	t.v1.type = type;
	t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_DENSE;
	t.v1.dataType = QNN_DATATYPE_FLOAT_16;
	t.v1.rank = rank;
	t.v1.dimensions = dims;
	t.v1.memType = QNN_TENSORMEMTYPE_RAW;
	t.v1.clientBuf.data = data;
	t.v1.clientBuf.dataSize = bytes;
	return t;
}

static Qnn_Tensor_t u32param(const char *name, uint32_t *dims, uint32_t rank, uint32_t *data,
			     uint32_t count) {
	Qnn_Tensor_t t = tensor(name, QNN_TENSOR_TYPE_STATIC, dims, rank, data, count * 4);
	t.v1.dataType = QNN_DATATYPE_UINT_32;
	return t;
}

int main(int argc, char **argv) {
	const char *lib = argc > 1 ? argv[1] : "libQnnHtp.so";
	uint32_t H = argc > 3 ? atoi(argv[2]) : 256, W = argc > 3 ? atoi(argv[3]) : 256;
	int runs = argc > 4 ? atoi(argv[4]) : 50;
	int layers = argc > 5 ? atoi(argv[5]) : 1;
	if (layers < 1 || layers > 64)
		layers = 1;

	void *so = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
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
	printf("backend %s, API %u.%u\n", prov[0]->providerName ? prov[0]->providerName : lib,
	       prov[0]->apiVersion.coreApiVersion.major, prov[0]->apiVersion.coreApiVersion.minor);

	Qnn_LogHandle_t log = NULL;
	if (q.logCreate)
		q.logCreate(logcb, QNN_LOG_LEVEL_WARN, &log);
	Qnn_BackendHandle_t be;
	check(q.backendCreate(log, NULL, &be), "backendCreate");
	Qnn_DeviceHandle_t dev = NULL;
	// The CPU backend has no device to create.
	if (q.deviceCreate && q.deviceCreate(log, NULL, &dev) != QNN_SUCCESS)
		dev = NULL;
	Qnn_ContextHandle_t ctx;
	check(q.contextCreate(be, dev, NULL, &ctx), "contextCreate");
	Qnn_GraphHandle_t g;
	check(q.graphCreate(ctx, "conv", NULL, &g), "graphCreate");

	size_t nin = (size_t)H * W * C, nw = K * K * C * C;
	_Float16 *in = malloc(nin * 2), *out = malloc(nin * 2), *w = malloc(nw * 2), b[C];
	float *ref = malloc(nin * 4);
	srand(1);
	for (size_t i = 0; i < nin; i++)
		in[i] = (_Float16)((rand() % 2001 - 1000) / 1000.0f);
	for (size_t i = 0; i < nw; i++)
		w[i] = (_Float16)((rand() % 2001 - 1000) / 8000.0f);
	for (int i = 0; i < C; i++)
		b[i] = (_Float16)((rand() % 201 - 100) / 1000.0f);

	uint32_t din[4] = {1, H, W, C}, dw[4] = {K, K, C, C}, db[1] = {C}, dout[4] = {1, H, W, C};
	Qnn_Tensor_t tin = tensor("in", QNN_TENSOR_TYPE_APP_WRITE, din, 4, NULL, 0);
	Qnn_Tensor_t tw = tensor("w", QNN_TENSOR_TYPE_STATIC, dw, 4, w, nw * 2);
	Qnn_Tensor_t tb = tensor("b", QNN_TENSOR_TYPE_STATIC, db, 1, b, sizeof b);
	Qnn_Tensor_t tout = tensor("out", QNN_TENSOR_TYPE_APP_READ, dout, 4, NULL, 0);
	check(q.tensorCreateGraphTensor(g, &tin), "tensor in");
	check(q.tensorCreateGraphTensor(g, &tw), "tensor w");
	check(q.tensorCreateGraphTensor(g, &tb), "tensor b");

	uint32_t dstride[1] = {2}, stride[2] = {1, 1}, dpad[2] = {2, 2}, pad[4] = {1, 1, 1, 1};
	Qnn_Tensor_t prev = tin;
	for (int l = 0; l < layers; l++) {
		static char names[64][3][24];
		snprintf(names[l][0], 24, "stride%d", l);
		snprintf(names[l][1], 24, "pad%d", l);
		snprintf(names[l][2], 24, "conv%d", l);
		Qnn_Param_t params[2] = {QNN_PARAM_INIT, QNN_PARAM_INIT};
		params[0].paramType = QNN_PARAMTYPE_TENSOR;
		params[0].name = QNN_OP_CONV_2D_PARAM_STRIDE;
		params[0].tensorParam = u32param(names[l][0], dstride, 1, stride, 2);
		params[1].paramType = QNN_PARAMTYPE_TENSOR;
		params[1].name = QNN_OP_CONV_2D_PARAM_PAD_AMOUNT;
		params[1].tensorParam = u32param(names[l][1], dpad, 2, pad, 4);
		check(q.tensorCreateGraphTensor(g, &params[0].tensorParam), "tensor stride");
		check(q.tensorCreateGraphTensor(g, &params[1].tensorParam), "tensor pad");
		Qnn_Tensor_t next = l == layers - 1 ? tout
			: tensor(names[l][2], QNN_TENSOR_TYPE_NATIVE, dout, 4, NULL, 0);
		check(q.tensorCreateGraphTensor(g, &next), "tensor out");
		if (l == layers - 1)
			tout = next;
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
	double t0 = now();
	check(q.graphFinalize(g, NULL, NULL), "graphFinalize");
	printf("finalize %.1f ms\n", (now() - t0) * 1e3);

	tin.v1.clientBuf.data = in;
	tin.v1.clientBuf.dataSize = nin * 2;
	tout.v1.clientBuf.data = out;
	tout.v1.clientBuf.dataSize = nin * 2;
	check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
	t0 = now();
	for (int r = 0; r < runs; r++)
		check(q.graphExecute(g, &tin, 1, &tout, 1, NULL, NULL), "graphExecute");
	double npu = (now() - t0) / runs;

	_Float16 *cur = malloc(nin * 2);
	memcpy(cur, in, nin * 2);
	t0 = now();
	for (int l = 0; l < layers; l++) {
		for (uint32_t y = 0; y < H; y++)
			for (uint32_t x = 0; x < W; x++)
				for (int o = 0; o < C; o++) {
					float s = b[o];
					for (int ky = 0; ky < K; ky++)
						for (int kx = 0; kx < K; kx++) {
							int yy = (int)y + ky - 1, xx = (int)x + kx - 1;
							if (yy < 0 || xx < 0 || yy >= (int)H || xx >= (int)W)
								continue;
							const _Float16 *p = cur + ((size_t)yy * W + xx) * C;
							const _Float16 *k = w + ((size_t)(ky * K + kx) * C) * C + o;
							for (int i = 0; i < C; i++)
								s += (float)p[i] * (float)k[(size_t)i * C];
						}
					ref[((size_t)y * W + x) * C + o] = s;
				}
		for (size_t i = 0; i < nin; i++)
			cur[i] = (_Float16)ref[i];
	}
	double cpu = now() - t0;

	double maxerr = 0, sumerr = 0;
	size_t bad = 0;
	for (size_t i = 0; i < nin; i++) {
		double e = fabs((double)out[i] - ref[i]);
		if (e > maxerr)
			maxerr = e;
		sumerr += e;
		if (e > 0.02 + 0.01 * fabs(ref[i]))
			bad++;
	}
	double macs = (double)H * W * C * C * K * K * layers;
	printf("%ux%u, %d channels, %d layers: NPU %.3f ms (%.1f GMAC/s), CPU reference %.1f ms (one core, scalar)\n",
	       H, W, C, layers, npu * 1e3, macs / npu / 1e9, cpu * 1e3);
	printf("max error %.5f, mean %.6f, %zu of %zu outside tolerance\n", maxerr, sumerr / nin, bad, nin);
	q.contextFree(ctx, NULL);
	if (dev && q.deviceFree)
		q.deviceFree(dev);
	q.backendFree(be);
	puts(bad ? "FAIL" : "PASS");
	return bad ? 1 : 0;
}
