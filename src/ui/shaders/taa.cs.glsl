#version 460

// Lightweight native Karis-weighted TAA / TAA-U compute provider for every
// Vulkan device (including handhelds/mobile without FSR 2/3 or DLSS).
//
// Inputs match VulkanPresenter::DispatchTemporalUpscaler conventions:
// - curr_color: gamma-encoded guest output (HUD-less when available)
// - history_src: previous frame's resolved RGBA16F history at output resolution
// - depth_tex: R32F depth, 0 near and 1 far (bound to curr_color when absent)
// - motion_tex: RG16F motion vectors in UV units (previous_uv - current_uv)
// Outputs:
// - history_dst: current frame's resolved RGBA16F history (unsharpened)
// - output_img: final display-ready rgb10_a2 output (optional CAS sharpening)

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform TaaConstants {
  uvec2 render_size;
  uvec2 output_size;
  vec2 render_inv;
  vec2 output_inv;
  vec2 jitter_px;   // FFX convention: sample_pos = pixel_center + jitter
  float sharpness;  // 0..1 from present_fsr_sharpness_reduction
  uint flags;       // bit 0: has_camera (depth+motion), bit 1: reset history
} c;

layout(set = 0, binding = 0) uniform sampler2D curr_color;
layout(set = 0, binding = 1) uniform sampler2D history_src;
layout(set = 0, binding = 2) uniform sampler2D depth_tex;
layout(set = 0, binding = 3) uniform sampler2D motion_tex;
layout(set = 0, binding = 4, rgba16f) writeonly uniform image2D history_dst;
layout(set = 0, binding = 5, rgb10_a2) writeonly uniform image2D output_img;

// Branchless NaN/Inf sanitizer (guards FP16/driver FMin(NaN, hi) starbursts).
vec3 SanitizeColor(vec3 v) {
  bvec3 finite = lessThan(abs(v), vec3(65504.0));
  return mix(vec3(0.0), clamp(v, vec3(0.0), vec3(65504.0)), finite);
}

vec3 RgbToYCoCg(vec3 rgb) {
  float y = 0.25 * rgb.r + 0.5 * rgb.g + 0.25 * rgb.b;
  float co = 0.5 * rgb.r - 0.5 * rgb.b;
  float cg = -0.25 * rgb.r + 0.5 * rgb.g - 0.25 * rgb.b;
  return vec3(y, co, cg);
}

vec3 YCoCgToRgb(vec3 ycc) {
  float t = ycc.x - ycc.z;
  return clamp(vec3(t + ycc.y, ycc.x + ycc.z, t - ycc.y), vec3(0.0), vec3(1.0));
}

vec3 ClipAabb(vec3 aabb_min, vec3 aabb_max, vec3 hist) {
  vec3 center = 0.5 * (aabb_max + aabb_min);
  vec3 extents = max(0.5 * (aabb_max - aabb_min), vec3(1e-4));
  vec3 offset = hist - center;
  vec3 unit = abs(offset / extents);
  float max_unit = max(unit.x, max(unit.y, unit.z));
  if (max_unit > 1.0) {
    return center + offset / max_unit;
  }
  return hist;
}

// 4-tap Catmull-Rom bicubic filter (Filmic SMAA / Jimenez) for sharp history.
vec3 SampleCatmullRom(sampler2D tex, vec2 uv, vec2 tex_size, vec2 inv_size) {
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
  vec3 sum = SanitizeColor(textureLod(tex, vec2(t0.x, t0.y), 0.0).rgb) * (s0.x * s0.y) +
             SanitizeColor(textureLod(tex, vec2(t1.x, t0.y), 0.0).rgb) * (s1.x * s0.y) +
             SanitizeColor(textureLod(tex, vec2(t0.x, t1.y), 0.0).rgb) * (s0.x * s1.y) +
             SanitizeColor(textureLod(tex, vec2(t1.x, t1.y), 0.0).rgb) * (s1.x * s1.y);
  return max(sum, vec3(0.0));
}

void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, c.output_size))) {
    return;
  }

  vec2 uv = (vec2(pixel) + 0.5) * c.output_inv;
  bool has_camera = (c.flags & 1u) != 0u;
  bool reset_history = (c.flags & 2u) != 0u;

  // Un-jitter sample position when upscaling or aligning subpixel Halton jitter.
  vec2 jitter_uv = has_camera ? (c.jitter_px * c.render_inv) : vec2(0.0);
  vec2 src_uv = clamp(uv + jitter_uv, vec2(0.0), vec2(1.0));
  vec2 d = c.render_inv;

  vec3 c0 = SanitizeColor(textureLod(curr_color, src_uv, 0.0).rgb);
  if (reset_history) {
    imageStore(history_dst, ivec2(pixel), vec4(c0, 1.0));
    imageStore(output_img, ivec2(pixel), vec4(c0, 1.0));
    return;
  }

  // 3x3 YCoCg neighborhood moments + cross/box bounds (Salvi variance clipping).
  vec3 c0_ycc = RgbToYCoCg(c0);
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 cmin9 = c0_ycc;
  vec3 cmax9 = c0_ycc;
  vec3 cmin5 = c0_ycc;
  vec3 cmax5 = c0_ycc;
  vec3 cross_sum = vec3(0.0);
  vec3 cross_min = c0;
  vec3 cross_max = c0;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      vec3 s_rgb = (x == 0 && y == 0)
                       ? c0
                       : SanitizeColor(textureLod(
                             curr_color, clamp(src_uv + vec2(float(x), float(y)) * d, 0.0, 1.0),
                             0.0)
                                           .rgb);
      vec3 s_ycc = RgbToYCoCg(s_rgb);
      m1 += s_ycc;
      m2 += s_ycc * s_ycc;
      cmin9 = min(cmin9, s_ycc);
      cmax9 = max(cmax9, s_ycc);
      if (x == 0 || y == 0) {
        cmin5 = min(cmin5, s_ycc);
        cmax5 = max(cmax5, s_ycc);
        if (x != 0 || y != 0) {
          cross_sum += s_rgb;
          cross_min = min(cross_min, s_rgb);
          cross_max = max(cross_max, s_rgb);
        }
      }
    }
  }
  vec3 mu = m1 * (1.0 / 9.0);
  vec3 sigma = sqrt(max(m2 * (1.0 / 9.0) - mu * mu, vec3(0.0)));
  vec3 nmin = 0.5 * (cmin5 + cmin9);
  vec3 nmax = 0.5 * (cmax5 + cmax9);

  // Closest-depth 3x3 motion dilation (0 = near, 1 = far; motion = prev_uv - curr_uv).
  vec2 best_vel = vec2(0.0);
  if (has_camera) {
    float best_depth = 1e9;
    vec2 best_uv = src_uv;
    for (int y = -1; y <= 1; ++y) {
      for (int x = -1; x <= 1; ++x) {
        vec2 tap_uv = clamp(src_uv + vec2(float(x), float(y)) * d, vec2(0.0), vec2(1.0));
        float z = textureLod(depth_tex, tap_uv, 0.0).r;
        if (z < best_depth) {
          best_depth = z;
          best_uv = tap_uv;
        }
      }
    }
    best_vel = textureLod(motion_tex, best_uv, 0.0).rg;
    if (any(isnan(best_vel)) || any(isinf(best_vel))) {
      best_vel = vec2(0.0);
    }
  }

  vec2 hist_uv = uv + best_vel;
  if (any(lessThan(hist_uv, vec2(0.0))) || any(greaterThan(hist_uv, vec2(1.0)))) {
    imageStore(history_dst, ivec2(pixel), vec4(c0, 1.0));
    imageStore(output_img, ivec2(pixel), vec4(c0, 1.0));
    return;
  }

  vec3 raw_hist = SampleCatmullRom(history_src, hist_uv, vec2(c.output_size), c.output_inv);
  vec3 hist_ycc = RgbToYCoCg(raw_hist);

  float chroma_sat = max(length(c0_ycc.yz), length(hist_ycc.yz));
  float gamma = mix(1.10, 0.72, clamp(smoothstep(0.08, 0.30, chroma_sat), 0.0, 1.0));
  vec3 vmin = max(nmin, mu - gamma * sigma);
  vec3 vmax = min(nmax, mu + gamma * sigma);
  vec3 clipped_ycc = ClipAabb(vmin, vmax, hist_ycc);

  // Disocclusion & chroma/luma mismatch rejection (prevents ghosting on
  // high-contrast moving vehicles, UI overlays, and road markings).
  float clip_dist = length(hist_ycc - clipped_ycc);
  float diff_chroma = length(hist_ycc.yz - c0_ycc.yz);
  float rel_luma = abs(hist_ycc.x - c0_ycc.x) / max(c0_ycc.x + 0.12, 0.12);
  float box_reject = smoothstep(0.010, 0.070, clip_dist);
  float chroma_reject = smoothstep(0.025, 0.11, diff_chroma);
  float luma_reject = smoothstep(0.07, 0.28, rel_luma);
  float reject = clamp(max(max(box_reject, chroma_reject), luma_reject * 0.85), 0.0, 1.0);

  vec3 hist_rgb = YCoCgToRgb(clipped_ycc);
  float motion_px = length(best_vel * vec2(c.output_size));
  float max_blend = has_camera ? 0.88 : 0.75;
  float base_alpha = mix(max_blend, 0.35, clamp(motion_px * 0.05, 0.0, 1.0));
  float keep = 1.0 - reject;
  float alpha = base_alpha * keep * keep;

  // Karis inverse-luma tone weighting suppresses specular firefly shimmer
  // during subpixel Halton jitter without dulling midtones.
  const vec3 kLuma = vec3(0.299, 0.587, 0.114);
  float luma_curr = dot(c0, kLuma);
  float luma_hist = dot(hist_rgb, kLuma);
  float w_curr = (1.0 - alpha) / (1.0 + luma_curr);
  float w_hist = alpha / (1.0 + luma_hist);
  vec3 resolved = SanitizeColor((c0 * w_curr + hist_rgb * w_hist) / max(w_curr + w_hist, 1e-5));

  // Store unsharpened resolved color into history so sharpening never compounds.
  imageStore(history_dst, ivec2(pixel), vec4(resolved, 1.0));

  // Optional lightweight contrast-adaptive sharpening (0 extra texture fetches).
  vec3 final_rgb = resolved;
  if (c.sharpness > 0.01) {
    vec3 local_avg = cross_sum * 0.25;
    vec3 detail = resolved - local_avg;
    float local_contrast = length(cross_max - cross_min);
    // Attenuate sharpening on already high-contrast edges to avoid haloing.
    float cas_weight = c.sharpness * 0.35 * (1.0 - smoothstep(0.35, 0.90, local_contrast));
    final_rgb = clamp(resolved + detail * cas_weight, vec3(0.0), vec3(1.0));
  }
  imageStore(output_img, ivec2(pixel), vec4(final_rgb, 1.0));
}
