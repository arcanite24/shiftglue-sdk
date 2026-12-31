#version 450
// Clean-room NPU -> GPU post-unpack compute shader: reads coalesced 4x8-bit NHWC
// neural output from the AHardwareBuffer-backed VkBuffer and writes the target
// Vulkan storage image with optional linear decode and gentle edge-preserving
// sharpening.

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer InTensor {
  uint packed_nhwc[];
} u_in;
layout(set = 0, binding = 1, rgba16f) writeonly uniform image2D u_out;

layout(push_constant) uniform UnpackParams {
  uvec2 output_size;
  float sharpness;
  uint flags;  // bit 0: srgb_decode
} pc;

vec3 LoadPixel(uvec2 p) {
  uvec2 cp = min(p, pc.output_size - uvec2(1u));
  vec3 c = unpackUnorm4x8(u_in.packed_nhwc[cp.y * pc.output_size.x + cp.x]).rgb;
  if ((pc.flags & 1u) != 0u) {
    c = pow(max(c, vec3(0.0)), vec3(2.2));
  }
  return c;
}

void main() {
  uvec2 pos = gl_GlobalInvocationID.xy;
  if (pos.x >= pc.output_size.x || pos.y >= pc.output_size.y) {
    return;
  }
  vec3 center = LoadPixel(pos);
  if (pc.sharpness > 0.001) {
    vec3 n = LoadPixel(uvec2(pos.x, pos.y > 0u ? pos.y - 1u : 0u));
    vec3 s = LoadPixel(uvec2(pos.x, pos.y + 1u));
    vec3 w = LoadPixel(uvec2(pos.x > 0u ? pos.x - 1u : 0u, pos.y));
    vec3 e = LoadPixel(uvec2(pos.x + 1u, pos.y));
    vec3 avg = 0.25 * (n + s + w + e);
    vec3 mn = min(center, min(min(n, s), min(w, e)));
    vec3 mx = max(center, max(max(n, s), max(w, e)));
    center = clamp(center + (center - avg) * (pc.sharpness * 0.35), mn, mx);
  }
  imageStore(u_out, ivec2(pos), vec4(center, 1.0));
}
