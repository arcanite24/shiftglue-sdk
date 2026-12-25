#version 460

// Lightweight Vulkan compute Motion-Vector Frame Generation (MV-FG 2x).
// Works on every Vulkan 1.1+ device (including Android Adreno/Mali, Steam Deck,
// handhelds, and desktop GPUs) with zero external SDK dependencies.
//
// Interpolates the midpoint frame (t = 0.5) between prev_color (t = 0) and
// curr_color (t = 1) using closest-depth dilated motion vectors (prev_uv - curr_uv)
// with bidirectional motion/depth disocclusion handling.
// HUD and host UI are excluded upstream and composited crisp over the result
// by VulkanPresenter's frame_generation_compose_cs.

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform MvfgConstants {
  uvec2 output_size;
  uvec2 render_size;
  vec2 output_inv;
  vec2 render_inv;
  vec2 gen_origin_uv;  // active game rect origin in [0..1] display UV
  vec2 gen_size_uv;    // active game rect size in [0..1] display UV
  vec2 gen_inv_uv;     // 1.0 / gen_size_uv
  uint flags;          // bit 0: has_camera (depth+motion), bit 1: reset
  uint pad0;
} c;

layout(set = 0, binding = 0) uniform sampler2D prev_color;
layout(set = 0, binding = 1) uniform sampler2D curr_color;
layout(set = 0, binding = 2) uniform sampler2D depth_tex;
layout(set = 0, binding = 3) uniform sampler2D motion_tex;
layout(set = 0, binding = 4, rgba8) writeonly uniform image2D output_img;

mediump vec3 SanitizeColor(vec3 v) {
  bvec3 finite = lessThan(abs(v), vec3(65504.0));
  return mix(vec3(0.0), clamp(v, vec3(0.0), vec3(1.0)), finite);
}

void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, c.output_size))) {
    return;
  }

  vec2 uv = (vec2(pixel) + 0.5) * c.output_inv;
  bool has_camera = (c.flags & 1u) != 0u;
  bool reset_fg = (c.flags & 2u) != 0u;

  // Outside active game rect (letterbox bars) or on scene cut: copy current frame.
  vec2 gen_uv = (uv - c.gen_origin_uv) * c.gen_inv_uv;
  if (reset_fg || !has_camera ||
      any(lessThan(gen_uv, vec2(0.0))) || any(greaterThan(gen_uv, vec2(1.0)))) {
    mediump vec3 c_now = SanitizeColor(textureLod(curr_color, uv, 0.0).rgb);
    imageStore(output_img, ivec2(pixel), vec4(c_now, 1.0));
    return;
  }

  // 5-tap closest-depth motion dilation (0 = near, 1 = far) preserves crisp
  // foreground car/sign silhouettes without pulling background pixels.
  vec2 d = c.render_inv;
  float best_z = textureLod(depth_tex, gen_uv, 0.0).r;
  vec2 best_uv = gen_uv;
  const vec2 kCross[4] = vec2[4](
      vec2(-1.0,  0.0), vec2( 1.0,  0.0), vec2( 0.0, -1.0), vec2( 0.0,  1.0));
  for (int i = 0; i < 4; ++i) {
    vec2 tap = clamp(gen_uv + kCross[i] * d, vec2(0.0), vec2(1.0));
    float z = textureLod(depth_tex, tap, 0.0).r;
    if (z < best_z) {
      best_z = z;
      best_uv = tap;
    }
  }

  // Motion vector convention: v = prev_uv - curr_uv in [0..1] game-rect UV.
  vec2 v = textureLod(motion_tex, best_uv, 0.0).rg;
  if (any(isnan(v)) || any(isinf(v))) {
    v = vec2(0.0);
  }
  // Guard extreme spikes (camera cuts / teleports) against wrap artifacts.
  float v_len = length(v);
  if (v_len > 0.30) {
    mediump vec3 c_now = SanitizeColor(textureLod(curr_color, uv, 0.0).rgb);
    imageStore(output_img, ivec2(pixel), vec4(c_now, 1.0));
    return;
  }

  // Symmetric midpoint (t = 0.5) warp:
  // Pixel at midpoint moves +0.5*v back to t=0 (prev) and -0.5*v forward to t=1 (curr).
  vec2 gen_uv_prev = gen_uv + 0.5 * v;
  vec2 gen_uv_curr = gen_uv - 0.5 * v;
  bool prev_in = all(greaterThanEqual(gen_uv_prev, vec2(0.0))) &&
                 all(lessThanEqual(gen_uv_prev, vec2(1.0)));
  bool curr_in = all(greaterThanEqual(gen_uv_curr, vec2(0.0))) &&
                 all(lessThanEqual(gen_uv_curr, vec2(1.0)));

  vec2 disp_uv_prev = c.gen_origin_uv + clamp(gen_uv_prev, vec2(0.0), vec2(1.0)) * c.gen_size_uv;
  vec2 disp_uv_curr = c.gen_origin_uv + clamp(gen_uv_curr, vec2(0.0), vec2(1.0)) * c.gen_size_uv;

  mediump vec3 c_prev = SanitizeColor(textureLod(prev_color, disp_uv_prev, 0.0).rgb);
  mediump vec3 c_curr = SanitizeColor(textureLod(curr_color, disp_uv_curr, 0.0).rgb);

  if (!prev_in && curr_in) {
    imageStore(output_img, ivec2(pixel), vec4(c_curr, 1.0));
    return;
  }
  if (!curr_in && prev_in) {
    imageStore(output_img, ivec2(pixel), vec4(c_prev, 1.0));
    return;
  }

  // Bidirectional motion & photometric consistency disocclusion check.
  vec2 v_at_curr = textureLod(motion_tex, clamp(gen_uv_curr, vec2(0.0), vec2(1.0)), 0.0).rg;
  if (any(isnan(v_at_curr)) || any(isinf(v_at_curr))) {
    v_at_curr = v;
  }
  float mv_diff_px = length((v_at_curr - v) * vec2(c.render_size));
  mediump float col_diff = length(c_curr - c_prev);

  // When motion vectors agree and colors match: crisp 50/50 motion-compensated blend.
  // On disocclusions (fast foreground edge uncovering background), bias smoothly
  // toward the current frame to prevent ghosted double silhouettes.
  mediump float mv_disocc = smoothstep(2.5, 10.0, mv_diff_px);
  mediump float col_disocc = smoothstep(0.18, 0.55, col_diff);
  mediump float disocc = max(mv_disocc, col_disocc * 0.85);

  // Prefer the sample that better matches the unwarped current center on disocclusion
  // (avoids stretching foreground paint onto uncovered asphalt).
  mediump vec3 c_center = SanitizeColor(textureLod(curr_color, uv, 0.0).rgb);
  mediump float d_curr = length(c_curr - c_center);
  mediump float d_prev = length(c_prev - c_center);
  mediump float disocc_target = (d_curr <= d_prev) ? 1.0 : 0.0;
  mediump float w_curr = mix(0.5, disocc_target, disocc);

  mediump vec3 interp = mix(c_prev, c_curr, w_curr);
  imageStore(output_img, ivec2(pixel), vec4(interp, 1.0));
}
