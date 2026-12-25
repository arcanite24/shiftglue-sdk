#version 460

// Qualcomm SGSR 2 (Snapdragon Game Super Resolution 2) - Pass 1 (Convert).
// Runs at render resolution to compute 5-tap closest-depth dilated motion
// vectors, perceptual luma, and depth-edge discontinuity weights once per
// render pixel, cutting texture fetches at output resolution by >2x on Adreno.
//
// Inputs:
// - depth_tex: R32F depth (0 near, 1 far)
// - motion_tex: RG16F motion vectors in UV units (previous_uv - current_uv)
// - curr_color: gamma-encoded guest output at render resolution
// Output:
// - motion_luma_out: RGBA16F at render resolution
//   .xy = closest-depth dilated motion vector (prev_uv - curr_uv)
//   .z  = perceptual luma of current pixel
//   .w  = depth discontinuity weight [0..1] (1 on thin foreground edges)

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform Sgsr2ConvertConstants {
  uvec2 render_size;
  vec2 render_inv;
  uint flags;  // bit 0: has_camera (depth + motion available)
  uint pad0;
  uint pad1;
  uint pad2;
} c;

layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(set = 0, binding = 1) uniform sampler2D motion_tex;
layout(set = 0, binding = 2) uniform sampler2D curr_color;
layout(set = 0, binding = 3, rgba16f) writeonly uniform image2D motion_luma_out;

void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, c.render_size))) {
    return;
  }

  vec2 uv = (vec2(pixel) + 0.5) * c.render_inv;
  vec3 rgb = clamp(textureLod(curr_color, uv, 0.0).rgb, vec3(0.0), vec3(1.0));
  mediump float luma = dot(rgb, vec3(0.299, 0.587, 0.114));

  vec2 best_vel = vec2(0.0);
  mediump float depth_edge = 0.0;

  if ((c.flags & 1u) != 0u) {
    vec2 d = c.render_inv;
    // 5-tap cross + 4-corner depth dilation (0 = near, 1 = far).
    // Sampling 5-tap cross plus the 4 corners catches thin 1-px diagonal wires,
    // car rooflines, and guardrails with minimal register pressure at render res.
    float z_c = textureLod(depth_tex, uv, 0.0).r;
    float best_z = z_c;
    float max_z = z_c;
    vec2 best_uv = uv;

    const vec2 kOffsets[8] = vec2[8](
        vec2(-1.0,  0.0), vec2( 1.0,  0.0), vec2( 0.0, -1.0), vec2( 0.0,  1.0),
        vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0), vec2( 1.0,  1.0));

    for (int i = 0; i < 8; ++i) {
      vec2 tap_uv = clamp(uv + kOffsets[i] * d, vec2(0.0), vec2(1.0));
      float z = textureLod(depth_tex, tap_uv, 0.0).r;
      if (z < best_z) {
        best_z = z;
        best_uv = tap_uv;
      }
      max_z = max(max_z, z);
    }

    best_vel = textureLod(motion_tex, best_uv, 0.0).rg;
    if (any(isnan(best_vel)) || any(isinf(best_vel))) {
      best_vel = vec2(0.0);
    }

    // Relative depth span flags foreground silhouettes (cars, poles, wires).
    float span = max(max_z - best_z, 0.0);
    depth_edge = clamp(smoothstep(0.0005, 0.015, span / max(best_z + 0.01, 0.01)), 0.0, 1.0);
  }

  imageStore(motion_luma_out, ivec2(pixel), vec4(best_vel, luma, depth_edge));
}
