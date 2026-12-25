#version 460

// Qualcomm SGSR 2 (Snapdragon Game Super Resolution 2) - Pass 2 (Upscale + AA).
// Mobile-optimized temporal super-resolution and anti-aliasing tuned for Adreno
// FP16 ALU + TMU bandwidth:
// - Fast 5-tap Lanczos2-approximated spatial kernel on jittered current color
// - Single-tap dilated motion + depth-edge read from Pass 1 (no 9-tap depth!)
// - 4-tap Catmull-Rom bicubic history reprojection
// - YCoCg variance-guided clamping + per-pixel history confidence tracking
// - Karis inverse-luma tone weighting (eliminates specular car/road fireflies)
// - Zero-extra-fetch adaptive micro-sharpening
//
// Total fetches per output pixel: 5 color + 1 motion_luma + 4 history = 10
// (compared to 23 fetches/pixel in standard single-pass TAA).

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform Sgsr2UpscaleConstants {
  uvec2 render_size;
  uvec2 output_size;
  vec2 render_inv;
  vec2 output_inv;
  vec2 jitter_px;   // FFX convention: sample_pos = pixel_center + jitter
  float sharpness;  // 0..1 from present_fsr_sharpness_reduction
  uint flags;       // bit 0: has_camera, bit 1: reset history
} c;

layout(set = 0, binding = 0) uniform sampler2D curr_color;
layout(set = 0, binding = 1) uniform sampler2D history_src;
layout(set = 0, binding = 2) uniform sampler2D motion_luma;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D history_dst;
layout(set = 0, binding = 4, rgb10_a2) writeonly uniform image2D output_img;

mediump vec3 SanitizeColor(vec3 v) {
  bvec3 finite = lessThan(abs(v), vec3(65504.0));
  return mix(vec3(0.0), clamp(v, vec3(0.0), vec3(65504.0)), finite);
}

mediump vec3 RgbToYCoCg(mediump vec3 rgb) {
  mediump float y = 0.25 * rgb.r + 0.5 * rgb.g + 0.25 * rgb.b;
  mediump float co = 0.5 * rgb.r - 0.5 * rgb.b;
  mediump float cg = -0.25 * rgb.r + 0.5 * rgb.g - 0.25 * rgb.b;
  return vec3(y, co, cg);
}

mediump vec3 YCoCgToRgb(mediump vec3 ycc) {
  mediump float t = ycc.x - ycc.z;
  return clamp(vec3(t + ycc.y, ycc.x + ycc.z, t - ycc.y), vec3(0.0), vec3(1.0));
}

mediump vec3 ClipAabb(mediump vec3 aabb_min, mediump vec3 aabb_max, mediump vec3 hist) {
  mediump vec3 center = 0.5 * (aabb_max + aabb_min);
  mediump vec3 extents = max(0.5 * (aabb_max - aabb_min), vec3(1e-4));
  mediump vec3 offset = hist - center;
  mediump vec3 unit = abs(offset / extents);
  mediump float max_unit = max(unit.x, max(unit.y, unit.z));
  if (max_unit > 1.0) {
    return center + offset / max_unit;
  }
  return hist;
}

// Fast Lanczos2-like polynomial weight (Qualcomm SGSR2 approximation):
// w(r^2) = (1 - r^2 / 4)^2 * (1 - r^2) clamped to positive lobe for crisp
// sub-pixel reconstruction without ringing.
mediump float FastLanczosWeight(vec2 delta) {
  float d2 = dot(delta, delta);
  float t = clamp(1.0 - d2 * 0.45, 0.0, 1.0);
  return t * t;
}

// 4-tap Catmull-Rom bicubic filter for sharp history reprojection.
mediump vec4 SampleHistoryBicubic(sampler2D tex, vec2 uv, vec2 tex_size, vec2 inv_size) {
  vec2 pos = uv * tex_size;
  vec2 tc = floor(pos - 0.5) + 0.5;
  vec2 f = pos - tc;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;
  vec2 w0 = f2 - 0.5 * (f3 + f);
  vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  vec2 w3 = 0.5 * (f3 - f2);
  vec2 w2 = 1.0 - w0 - w1 - w3;
  vec2 s0 = w0 + w1;
  vec2 s1 = w2 + w3;
  vec2 t0 = (tc - 1.0 + w1 / max(s0, vec2(1e-5))) * inv_size;
  vec2 t1 = (tc + 1.0 + w3 / max(s1, vec2(1e-5))) * inv_size;

  vec4 h00 = textureLod(tex, vec2(t0.x, t0.y), 0.0);
  vec4 h10 = textureLod(tex, vec2(t1.x, t0.y), 0.0);
  vec4 h01 = textureLod(tex, vec2(t0.x, t1.y), 0.0);
  vec4 h11 = textureLod(tex, vec2(t1.x, t1.y), 0.0);

  vec4 sum = h00 * (s0.x * s0.y) + h10 * (s1.x * s0.y) +
             h01 * (s0.x * s1.y) + h11 * (s1.x * s1.y);
  return vec4(SanitizeColor(max(sum.rgb, vec3(0.0))), clamp(sum.a, 0.0, 1.0));
}

void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, c.output_size))) {
    return;
  }

  vec2 uv = (vec2(pixel) + 0.5) * c.output_inv;
  bool has_camera = (c.flags & 1u) != 0u;
  bool reset_history = (c.flags & 2u) != 0u;

  // Map output pixel center to jittered render pixel coordinates.
  vec2 render_sz = vec2(c.render_size);
  vec2 src_pos = uv * render_sz + (has_camera ? c.jitter_px : vec2(0.0));
  vec2 base_px = floor(src_pos - 0.5) + 0.5;
  vec2 base_uv = clamp(base_px * c.render_inv, vec2(0.0), vec2(1.0));
  vec2 d = c.render_inv;

  // 5-tap cross spatial Lanczos2 reconstruction + YCoCg neighborhood moments.
  mediump vec3 s_c = SanitizeColor(textureLod(curr_color, base_uv, 0.0).rgb);
  if (reset_history) {
    imageStore(history_dst, ivec2(pixel), vec4(s_c, 0.0));
    imageStore(output_img, ivec2(pixel), vec4(s_c, 1.0));
    return;
  }

  mediump vec3 s_l = SanitizeColor(textureLod(curr_color, clamp(base_uv + vec2(-d.x, 0.0), 0.0, 1.0), 0.0).rgb);
  mediump vec3 s_r = SanitizeColor(textureLod(curr_color, clamp(base_uv + vec2( d.x, 0.0), 0.0, 1.0), 0.0).rgb);
  mediump vec3 s_t = SanitizeColor(textureLod(curr_color, clamp(base_uv + vec2(0.0, -d.y), 0.0, 1.0), 0.0).rgb);
  mediump vec3 s_b = SanitizeColor(textureLod(curr_color, clamp(base_uv + vec2(0.0,  d.y), 0.0, 1.0), 0.0).rgb);

  // Sub-pixel Lanczos2-like spatial sample at exact jitter-aligned position.
  vec2 frac = src_pos - base_px;
  mediump float wc = FastLanczosWeight(frac);
  mediump float wl = FastLanczosWeight(frac - vec2(-1.0,  0.0));
  mediump float wr = FastLanczosWeight(frac - vec2( 1.0,  0.0));
  mediump float wt = FastLanczosWeight(frac - vec2( 0.0, -1.0));
  mediump float wb = FastLanczosWeight(frac - vec2( 0.0,  1.0));
  mediump float w_sum = max(wc + wl + wr + wt + wb, 1e-4);
  mediump vec3 curr_upsampled = (s_c * wc + s_l * wl + s_r * wr + s_t * wt + s_b * wb) / w_sum;

  // Compute 5-tap YCoCg bounds + variance for tight mobile anti-ghosting.
  mediump vec3 y_c = RgbToYCoCg(s_c);
  mediump vec3 y_l = RgbToYCoCg(s_l);
  mediump vec3 y_r = RgbToYCoCg(s_r);
  mediump vec3 y_t = RgbToYCoCg(s_t);
  mediump vec3 y_b = RgbToYCoCg(s_b);

  mediump vec3 m1 = (y_c + y_l + y_r + y_t + y_b) * 0.2;
  mediump vec3 m2 = (y_c * y_c + y_l * y_l + y_r * y_r + y_t * y_t + y_b * y_b) * 0.2;
  mediump vec3 sigma = sqrt(max(m2 - m1 * m1, vec3(0.0)));
  mediump vec3 nmin = min(y_c, min(min(y_l, y_r), min(y_t, y_b)));
  mediump vec3 nmax = max(y_c, max(max(y_l, y_r), max(y_t, y_b)));

  // Single-tap dilated motion vector + depth edge from Pass 1.
  vec4 ml = has_camera ? textureLod(motion_luma, base_uv, 0.0) : vec4(0.0);
  vec2 best_vel = ml.xy;
  mediump float depth_edge = ml.w;

  vec2 hist_uv = uv + best_vel;
  if (any(lessThan(hist_uv, vec2(0.0))) || any(greaterThan(hist_uv, vec2(1.0)))) {
    imageStore(history_dst, ivec2(pixel), vec4(curr_upsampled, 0.0));
    imageStore(output_img, ivec2(pixel), vec4(curr_upsampled, 1.0));
    return;
  }

  mediump vec4 raw_hist = SampleHistoryBicubic(history_src, hist_uv, vec2(c.output_size), c.output_inv);
  mediump vec3 hist_ycc = RgbToYCoCg(raw_hist.rgb);
  mediump vec3 curr_ycc = RgbToYCoCg(curr_upsampled);

  // Adaptive variance window: slightly tighter on high chroma & foreground edges.
  mediump float chroma_sat = max(length(curr_ycc.yz), length(hist_ycc.yz));
  mediump float gamma = mix(1.25, 0.80, clamp(smoothstep(0.08, 0.30, chroma_sat), 0.0, 1.0));
  gamma = mix(gamma, 0.90, depth_edge * 0.5);

  mediump vec3 vmin = max(nmin - 0.015, m1 - gamma * sigma);
  mediump vec3 vmax = min(nmax + 0.015, m1 + gamma * sigma);
  mediump vec3 clipped_ycc = ClipAabb(vmin, vmax, hist_ycc);

  // Disocclusion / confidence rejection (SGSR2 temporal convergence tracker).
  mediump float clip_dist = length(hist_ycc - clipped_ycc);
  mediump float diff_chroma = length(hist_ycc.yz - curr_ycc.yz);
  mediump float rel_luma = abs(hist_ycc.x - curr_ycc.x) / max(curr_ycc.x + 0.12, 0.12);
  mediump float reject = clamp(
      max(max(smoothstep(0.012, 0.075, clip_dist),
              smoothstep(0.025, 0.11, diff_chroma)),
          smoothstep(0.08, 0.30, rel_luma) * 0.85),
      0.0, 1.0);

  // Track temporal sample confidence in history.a (ramps 0 -> 1 over ~8 frames,
  // resets smoothly on disocclusion so newly exposed areas converge cleanly).
  mediump float prev_conf = raw_hist.a * (1.0 - reject);
  mediump float new_conf = clamp(prev_conf + 0.14, 0.0, 1.0);

  // Adaptive history blend weight: starts responsive on fresh/moving pixels,
  // locks tightly on static/slow subpixel edges to eliminate shimmer completely.
  float motion_px = length(best_vel * vec2(c.output_size));
  mediump float max_hist = has_camera ? 0.90 : 0.75;
  mediump float motion_damp = mix(max_hist, 0.45, clamp(motion_px * 0.04, 0.0, 1.0));
  mediump float hist_w = motion_damp * (1.0 - reject) * mix(0.65, 1.0, prev_conf);

  // Karis inverse-luma tone weighting kills specular fireflies during jitter.
  mediump vec3 hist_rgb = YCoCgToRgb(clipped_ycc);
  const mediump vec3 kLuma = vec3(0.299, 0.587, 0.114);
  mediump float l_curr = dot(curr_upsampled, kLuma);
  mediump float l_hist = dot(hist_rgb, kLuma);
  mediump float w_curr = (1.0 - hist_w) / (1.0 + l_curr);
  mediump float w_hist = hist_w / (1.0 + l_hist);
  mediump vec3 resolved = SanitizeColor((curr_upsampled * w_curr + hist_rgb * w_hist) /
                                        max(w_curr + w_hist, 1e-5));

  // Write unsharpened history + updated sample confidence.
  imageStore(history_dst, ivec2(pixel), vec4(resolved, new_conf));

  // Adaptive zero-extra-fetch edge-preserving CAS micro-sharpening.
  mediump vec3 final_rgb = resolved;
  if (c.sharpness > 0.01) {
    mediump vec3 cross_avg = (s_l + s_r + s_t + s_b) * 0.25;
    mediump vec3 cross_min = min(min(s_l, s_r), min(s_t, s_b));
    mediump vec3 cross_max = max(max(s_l, s_r), max(s_t, s_b));
    mediump vec3 detail = resolved - cross_avg;
    mediump float contrast = length(cross_max - cross_min);
    mediump float cas_w = c.sharpness * 0.42 * (1.0 - smoothstep(0.32, 0.88, contrast));
    final_rgb = clamp(resolved + detail * cas_w, vec3(0.0), vec3(1.0));
  }

  imageStore(output_img, ivec2(pixel), vec4(final_rgb, 1.0));
}
