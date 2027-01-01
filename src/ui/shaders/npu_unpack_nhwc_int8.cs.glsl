#version 450
// Clean-room NPU -> GPU temporal post-unpack compute shader: reads coalesced
// 4x8-bit NHWC neural SR output from the AHardwareBuffer-backed VkBuffer,
// applies optional 3x3 YCoCg variance-clamped motion-vector temporal history
// accumulation (FSR-style temporal stability), edge-preserving RCAS-like
// sharpening, and writes both the output image and persistent history buffer.

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer InTensor {
  uint packed_nhwc[];
} u_in;
layout(set = 0, binding = 1) uniform sampler2D u_history;
layout(set = 0, binding = 2) uniform sampler2D u_motion;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D u_out;
layout(set = 0, binding = 4, rgba16f) writeonly uniform image2D u_history_out;

layout(push_constant) uniform UnpackParams {
  uvec2 output_size;
  uvec2 npu_size;
  vec2 output_inv;
  vec2 mv_scale;
  float sharpness;
  uint flags;  // bit 0: srgb_decode, bit 1: temporal_history_valid, bit 2: has_motion
  uint pad0;
  uint pad1;
} pc;

vec3 RgbToYCoCg(vec3 c) {
  float y = 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
  float co = 0.5 * c.r - 0.5 * c.b;
  float cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
  return vec3(y, co, cg);
}

vec3 YCoCgToRgb(vec3 ycc) {
  float t = ycc.x - ycc.z;
  return vec3(t + ycc.y, ycc.x + ycc.z, t - ycc.y);
}

vec3 LoadNpuPixel(ivec2 p) {
  ivec2 cp = clamp(p, ivec2(0), ivec2(pc.npu_size) - ivec2(1));
  vec3 c = unpackUnorm4x8(u_in.packed_nhwc[uint(cp.y) * pc.npu_size.x + uint(cp.x)]).rgb;
  if ((pc.flags & 1u) != 0u) {
    c = pow(max(c, vec3(0.0)), vec3(2.2));
  }
  return c;
}

vec3 SampleNpuBilinear(vec2 uv) {
  vec2 f = uv * vec2(pc.npu_size) - vec2(0.5);
  ivec2 p0 = ivec2(floor(f));
  vec2 frac = clamp(f - vec2(p0), vec2(0.0), vec2(1.0));
  vec3 c00 = LoadNpuPixel(p0);
  vec3 c10 = LoadNpuPixel(p0 + ivec2(1, 0));
  vec3 c01 = LoadNpuPixel(p0 + ivec2(0, 1));
  vec3 c11 = LoadNpuPixel(p0 + ivec2(1, 1));
  return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
}

void main() {
  uvec2 pos = gl_GlobalInvocationID.xy;
  if (pos.x >= pc.output_size.x || pos.y >= pc.output_size.y) {
    return;
  }
  vec2 uv = (vec2(pos) + vec2(0.5)) * pc.output_inv;
  bool exact = (pc.output_size.x == pc.npu_size.x && pc.output_size.y == pc.npu_size.y);
  ivec2 ipos = ivec2(pos);
  vec3 center = exact ? LoadNpuPixel(ipos) : SampleNpuBilinear(uv);

  // 3x3 neighborhood statistics in YCoCg for variance-clamped temporal stability.
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 n_min = center;
  vec3 n_max = center;
  vec3 cross_avg = vec3(0.0);
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      vec3 s = exact ? LoadNpuPixel(ipos + ivec2(dx, dy))
                     : SampleNpuBilinear(uv + vec2(dx, dy) * pc.output_inv);
      vec3 ycc = RgbToYCoCg(s);
      m1 += ycc;
      m2 += ycc * ycc;
      if ((dx == 0) != (dy == 0)) {
        cross_avg += s;
        n_min = min(n_min, s);
        n_max = max(n_max, s);
      }
    }
  }
  cross_avg *= 0.25;

  // Temporal MV reprojection with YCoCg variance clamp (eliminates shimmer on
  // foliage, power lines, and fine car creases without ghosting).
  vec3 resolved = center;
  if ((pc.flags & 2u) != 0u) {
    vec2 mv_uv = ((pc.flags & 4u) != 0u) ? (textureLod(u_motion, uv, 0.0).xy * pc.mv_scale)
                                         : vec2(0.0);
    vec2 prev_uv = uv + mv_uv;
    if (prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0) {
      vec3 hist = clamp(textureLod(u_history, prev_uv, 0.0).rgb, vec3(0.0), vec3(1.0));
      vec3 mean = m1 / 9.0;
      vec3 sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3(0.0)));
      const float kGamma = 1.25;
      vec3 hist_ycc = clamp(RgbToYCoCg(hist), mean - kGamma * sigma, mean + kGamma * sigma);
      vec3 clamped_hist = clamp(YCoCgToRgb(hist_ycc), vec3(0.0), vec3(1.0));
      // Blend weight reacts to motion magnitude so fast pans stay crisp.
      float mv_px = length(mv_uv * vec2(pc.output_size));
      float hist_w = mix(0.35, 0.12, clamp(mv_px / 12.0, 0.0, 1.0));
      resolved = mix(center, clamped_hist, hist_w);
    }
  }

  // Optional edge-preserving detail sharpening clamped to local neighborhood.
  if (pc.sharpness > 0.001) {
    resolved = clamp(resolved + (center - cross_avg) * (pc.sharpness * 0.35), n_min, n_max);
  }

  imageStore(u_history_out, ipos, vec4(resolved, 1.0));
  imageStore(u_out, ipos, vec4(resolved, 1.0));
}
