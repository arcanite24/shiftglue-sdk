#version 450
// Clean-room GPU -> NPU pre-pack compute shader: packs input color (+ optional
// depth/MV luma/reprojection metadata) into coalesced packed 4x8-bit NHWC words
// inside an AHardwareBuffer-backed VkBuffer for zero-copy Hexagon HTP inference.

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_color;
layout(set = 0, binding = 1) uniform sampler2D u_depth;
layout(set = 0, binding = 2) uniform sampler2D u_motion;
layout(std430, set = 0, binding = 3) writeonly buffer OutTensor {
  uint packed_nhwc[];
} u_out;

layout(push_constant) uniform PackParams {
  uvec2 input_size;
  vec2 input_inv;
  uint flags;  // bit 0: has_camera, bit 1: srgb_encode
  uint pad0;
  uint pad1;
  uint pad2;
} pc;

void main() {
  uvec2 pos = gl_GlobalInvocationID.xy;
  if (pos.x >= pc.input_size.x || pos.y >= pc.input_size.y) {
    return;
  }
  vec2 uv = (vec2(pos) + vec2(0.5)) * pc.input_inv;
  vec3 rgb = clamp(textureLod(u_color, uv, 0.0).rgb, vec3(0.0), vec3(1.0));
  if ((pc.flags & 2u) != 0u) {
    rgb = pow(rgb, vec3(1.0 / 2.2));
  }
  float aux = 1.0;
  if ((pc.flags & 1u) != 0u) {
    vec2 mv = textureLod(u_motion, uv, 0.0).xy;
    float mv_mag = clamp(length(mv) * 0.0625, 0.0, 1.0);
    float depth = clamp(textureLod(u_depth, uv, 0.0).r, 0.0, 1.0);
    aux = clamp(0.5 * depth + 0.5 * mv_mag, 0.0, 1.0);
  }
  uint idx = pos.y * pc.input_size.x + pos.x;
  u_out.packed_nhwc[idx] = packUnorm4x8(vec4(rgb, aux));
}
