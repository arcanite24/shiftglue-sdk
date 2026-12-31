#version 450
// Clean-room 2-frame GPU -> NPU pre-pack compute shader for Hexagon HTP FG:
// Warps prev_color forward (+0.5 * mv) and curr_color backward (-0.5 * mv),
// computes disocclusion confidence from screen bounds + color delta, and packs
// 8x8-bit NHWC channels ([prev_rgb, fwd_conf, curr_rgb, bwd_conf]) as two
// coalesced uint32 words per half-res pixel for zero-copy Hexagon HTP inference.

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_prev_color;
layout(set = 0, binding = 1) uniform sampler2D u_curr_color;
layout(set = 0, binding = 2) uniform sampler2D u_depth;
layout(set = 0, binding = 3) uniform sampler2D u_motion;
layout(std430, set = 0, binding = 4) writeonly buffer OutTensor {
  uint packed_nhwc[];
} u_out;

layout(push_constant) uniform FgPackParams {
  uvec2 input_size;
  vec2 input_inv;
  vec2 mv_scale;
  uint flags;  // bit 0: has_camera, bit 1: has_prev
  uint pad0;
} pc;

void main() {
  uvec2 pos = gl_GlobalInvocationID.xy;
  if (pos.x >= pc.input_size.x || pos.y >= pc.input_size.y) {
    return;
  }
  vec2 uv = (vec2(pos) + vec2(0.5)) * pc.input_inv;
  vec2 mv_uv = vec2(0.0);
  if ((pc.flags & 1u) != 0u) {
    vec2 raw_mv = textureLod(u_motion, uv, 0.0).xy;
    mv_uv = clamp(raw_mv * pc.mv_scale, vec2(-0.15), vec2(0.15));
  }

  vec2 uv_prev = uv + 0.5 * mv_uv;
  vec2 uv_curr = uv - 0.5 * mv_uv;
  bool prev_in = all(greaterThanEqual(uv_prev, vec2(0.0))) && all(lessThanEqual(uv_prev, vec2(1.0)));
  bool curr_in = all(greaterThanEqual(uv_curr, vec2(0.0))) && all(lessThanEqual(uv_curr, vec2(1.0)));

  vec3 curr_rgb = clamp(textureLod(u_curr_color, clamp(uv_curr, vec2(0.0), vec2(1.0)), 0.0).rgb, vec3(0.0), vec3(1.0));
  vec3 prev_rgb = ((pc.flags & 2u) != 0u)
      ? clamp(textureLod(u_prev_color, clamp(uv_prev, vec2(0.0), vec2(1.0)), 0.0).rgb, vec3(0.0), vec3(1.0))
      : curr_rgb;

  float diff = length(curr_rgb - prev_rgb);
  float consistency = clamp(1.0 - diff * 1.4, 0.15, 0.95);
  float fwd_conf = prev_in ? consistency : 0.05;
  float bwd_conf = curr_in ? consistency : 0.05;
  if ((pc.flags & 1u) != 0u) {
    float d0 = textureLod(u_depth, uv, 0.0).r;
    float d1 = textureLod(u_depth, clamp(uv_curr, vec2(0.0), vec2(1.0)), 0.0).r;
    float dz = abs(d0 - d1);
    if (dz > 0.02) {
      fwd_conf *= 0.4;
    }
  }

  uint idx = (pos.y * pc.input_size.x + pos.x) * 2u;
  u_out.packed_nhwc[idx + 0u] = packUnorm4x8(vec4(prev_rgb, fwd_conf));
  u_out.packed_nhwc[idx + 1u] = packUnorm4x8(vec4(curr_rgb, bwd_conf));
}
