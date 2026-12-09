// Shared definitions for the live FSR 4 GPU compute shaders:
// exposure.comp, prepass.comp, final.comp, rcas.comp.
//
// All sizes (OW, OH, RW, RH, TW, TH) and behavior flags are passed via push
// constants so one compiled pipeline handles any resolution and game setup.

layout(set = 0, binding = 0) uniform sampler2D color_tex;       // game render color (RW x RH in top-left)
layout(set = 0, binding = 1) uniform sampler2D depth_tex;       // game depth
layout(set = 0, binding = 2) uniform sampler2D mv_tex;          // game motion vectors (xy)
layout(set = 0, binding = 3) uniform sampler2D history_tex;     // internal RGBA16F history, linear clamp
layout(set = 0, binding = 4) uniform sampler2D recurrent_tex;   // internal RGBA8 recurrent, linear clamp
layout(set = 0, binding = 5, std140) uniform PrepassWeights {
	uvec4 pw[64];     // 512 f16 packed in 256 uints: [dy][out][dx][feature]
	vec4 pbias[4];    // 16 floats
};
layout(set = 0, binding = 6, std430) buffer Tensor { uint tensor[]; };         // int8 TH x TW x 16 (dma-buf)
layout(set = 0, binding = 7, rgb10_a2) uniform image2D hr_img;                  // internal HistoryReprojected (x0.5)
layout(set = 0, binding = 8, std430) readonly buffer Head { uint head[]; };    // int16 TH x TW x 32 (dma-buf)
layout(set = 0, binding = 9, rgb10_a2) uniform writeonly image2D history_img;   // internal history (x0.5)
layout(set = 0, binding = 10, rgba8) uniform writeonly image2D recurrent_img;  // internal RGBA8 recurrent
layout(set = 0, binding = 11, std430) buffer ExposureBuf { vec2 expo; };       // x = curr, y = prev
layout(set = 0, binding = 12) uniform sampler2D game_expo_tex;                 // optional 1x1 game exposure
layout(set = 0, binding = 13) uniform writeonly image2D output_img;            // game upscaled output (any format)
layout(set = 0, binding = 14) uniform sampler2D history_nearest_tex;           // internal RGBA16F history, nearest

// 32 x 4 bytes = 128 bytes (Vulkan minimum guaranteed push constant size).
// cb[0] = (1/OW, 1/OH, OW/RW, OH/RH)
// cb[1] = (RW/OW, RH/OH, jitter.x, jitter.y)
// cb[2] = (mvScale.x, mvScale.y, float(OW), float(OH))
// cb[3] = (float(RW), float(RH), 0, 0)
// cb[4] = (uint(OW), uint(OH), uint(reset), uint(RW))
// cb[5] = (uint(RH), preExposure, prevPreExposure, uint(frameIndex))
// cb[6] = (sharpness, uint(strip_y0), uint(strip_h), uint(valid_y0))
layout(push_constant) uniform Constants {
	vec4 cb[7];
	uvec2 tensor_dims; // (TW, TH)
	uvec2 extra;       // extra.x = flags, extra.y = valid_y1
};

const uint FLAG_DEPTH_INVERTED    = 1u << 0;
const uint FLAG_RESET             = 1u << 1;
const uint FLAG_ENABLE_SHARPENING = 1u << 2;
const uint FLAG_MV_DISPLAY_RES    = 1u << 3;
const uint FLAG_USE_GAME_EXPOSURE = 1u << 6;
const uint FLAG_AUTO_EXPOSURE     = 1u << 7;
const uint FLAG_FIXED_EXPOSURE    = 1u << 8;

int out_w()    { return int(floatBitsToUint(cb[4].x)); }
int out_h()    { return int(floatBitsToUint(cb[4].y)); }
uint render_w() { return floatBitsToUint(cb[4].w); }
uint render_h() { return floatBitsToUint(cb[5].x); }
uint tensor_w() { return tensor_dims.x; }
uint tensor_h() { return tensor_dims.y; }
uint flags()    { return extra.x; }
uint strip_y0() { return floatBitsToUint(cb[6].y); }
uint strip_h()  { uint sh = floatBitsToUint(cb[6].z); return sh != 0u ? sh : tensor_dims.y; }
uint valid_y0() { return floatBitsToUint(cb[6].w); }
uint valid_y1() { return extra.y != 0u ? extra.y : tensor_dims.y; }
bool is_reset() { return floatBitsToUint(cb[4].z) != 0u || (flags() & FLAG_RESET) != 0u; }

// Rounds to the nearest fp16 value, ties to even, as an fp16 store would.
float rh(float x) {
	uint u = floatBitsToUint(x), s = u & 0x80000000u, a = u & 0x7fffffffu;
	if (a < 0x38800000u) {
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
	vec3 v = log2(max(c, vec3(0.0)) * k + 1.0) * 0.08137547969818115;
	return max(v, vec3(0.0));
}

// Inverse log decoding from encoded History back to linear color.
vec3 dec_color(vec3 h, float k) {
	vec3 v = max((exp2(max(h, vec3(0.0)) * 12.28870391845703125) - 1.0) * 0.006666666828095913, vec3(0.0));
	return v / max(k, 1e-6);
}

vec3 color_at(int x, int y) {
	vec3 c = texelFetch(color_tex, ivec2(clamp(x, 0, int(render_w()) - 1), clamp(y, 0, int(render_h()) - 1)), 0).rgb;
	bvec3 bad = bvec3(isnan(c.r) || isinf(c.r), isnan(c.g) || isinf(c.g), isnan(c.b) || isinf(c.b));
	return mix(max(c, vec3(0.0)), vec3(0.0), bad);
}
