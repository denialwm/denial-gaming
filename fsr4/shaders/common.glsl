// Shared by the FSR 4 prepass and final pass: bindings, constants and the
// exact rounding helpers. Our own shaders, written from fsr4/tools/prepass.py
// and final.py; every float expression keeps NumPy's order (precise: no
// fused multiply-add) so the GPU computes what the references compute, up to
// the GPU's exp2, log2 and division.

layout(set = 0, binding = 0) uniform sampler2D color_tex;     // B10G11R11, render size in the top left
layout(set = 0, binding = 1) uniform sampler2D depth_tex;     // R32F, larger = nearer
layout(set = 0, binding = 2) uniform sampler2D mv_tex;        // RGBA16F, motion in xy
layout(set = 0, binding = 3) uniform sampler2D history_tex;   // RGBA16F, linear, clamp to edge
layout(set = 0, binding = 4) uniform sampler2D recurrent_tex; // RGBA8, linear, clamp to edge
layout(set = 0, binding = 5, std430) readonly buffer PrepassWeights {
	uint pw[256]; // 512 f16: [dy][out][dx][feature]
	float pbias[16];
};
layout(set = 0, binding = 6, std430) buffer Tensor { uint tensor[]; };   // int8 960x540x16
layout(set = 0, binding = 7, rgba16f) uniform image2D hr_img;          // HistoryReprojected
layout(set = 0, binding = 8, std430) readonly buffer Head { uint head[]; }; // int16 960x540x32
layout(set = 0, binding = 9, rgba16f) uniform writeonly image2D history_img;
layout(set = 0, binding = 10, rgba8) uniform writeonly image2D recurrent_img;

// The pass constants as FSR fills them (7 x vec4), then the auto exposure.
layout(push_constant) uniform Constants {
	vec4 cb[7];
	vec2 expo;
};

const int OW = 1920, OH = 1080;

uint render_w() { return floatBitsToUint(cb[4].w); }
uint render_h() { return floatBitsToUint(cb[5].x); }

// Rounds to the nearest fp16 value, ties to even, as an fp16 store would.
float rh(float x) {
	uint u = floatBitsToUint(x), s = u & 0x80000000u, a = u & 0x7fffffffu;
	if (a < 0x38800000u) { // below the smallest normal fp16: steps of 2^-24
		precise float r = roundEven(abs(x) * 16777216.0) * (1.0 / 16777216.0);
		return uintBitsToFloat(s | floatBitsToUint(r));
	}
	uint low = a & 0x1fffu;
	a &= ~0x1fffu;
	if (low > 0x1000u || (low == 0x1000u && (a & 0x2000u) != 0u))
		a += 0x2000u;
	return uintBitsToFloat(s | a);
}
vec3 rh(vec3 v) { return vec3(rh(v.x), rh(v.y), rh(v.z)); }
vec4 rh(vec4 v) { return vec4(rh(v.x), rh(v.y), rh(v.z), rh(v.w)); }

// Log encoding of linear color at exposure scale k (k already times 150).
vec3 enc(vec3 c, float k) {
	precise vec3 v = log2(c * k + 1.0) * 0.08137547969818115;
	return max(v, vec3(0.0));
}

vec3 color_at(int x, int y) {
	return texelFetch(color_tex, ivec2(clamp(x, 0, int(render_w()) - 1), clamp(y, 0, int(render_h()) - 1)), 0).rgb;
}
