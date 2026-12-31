#version 450
// Clean-room NPU -> GPU post-unpack compute shader for Hexagon HTP 2x FG:
// Combines full-resolution motion-compensated prev/curr samples with the
// Hexagon HTP neural disocclusion fusion output ([fused_rgb, alpha_curr]) to
// preserve native display sharpness while filling disocclusions cleanly.

layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer InTensor {
  uint packed_nhwc[];
} u_in;
layout(set = 0, binding = 1) uniform sampler2D u_prev_color;
layout(set = 0, binding = 2) uniform sampler2D u_curr_color;
layout(set = 0, binding = 3) uniform sampler2D u_motion;
layout(set = 0, binding = 4, rgba16f) writeonly uniform image2D u_out;

layout(push_constant) uniform FgUnpackParams {
  uvec2 output_size;
  uvec2 npu_size;
  vec2 output_inv;
  vec2 mv_scale;
  uint flags;  // bit 0: has_camera, bit 1: has_prev
  uint pad0;
  uint pad1;
  uint pad2;
} pc;

vec4 LoadNpu(uvec2 p) {
  uvec2 cp = min(p, pc.npu_size - uvec2(1u));
  return unpackUnorm4x8(u_in.packed_nhwc[cp.y * pc.npu_size.x + cp.x]);
}

vec4 SampleNpuBilinear(vec2 uv) {
  vec2 f = uv * vec2(pc.npu_size) - vec2(0.5);
  vec2 fl = floor(f);
  vec2 fr = clamp(f - fl, vec2(0.0), vec2(1.0));
  uvec2 p0 = uvec2(max(fl, vec2(0.0)));
  vec4 c00 = LoadNpu(p0);
  vec4 c10 = LoadNpu(p0 + uvec2(1u, 0u));
  vec4 c01 = LoadNpu(p0 + uvec2(0u, 1u));
  vec4 c11 = LoadNpu(p0 + uvec2(1u, 1u));
  return mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);
}

void main() {
  uvec2 pos = gl_GlobalInvocationID.xy;
  if (pos.x >= pc.output_size.x || pos.y >= pc.output_size.y) {
    return;
  }
  vec2 uv = (vec2(pos) + vec2(0.5)) * pc.output_inv;
  vec4 npu = SampleNpuBilinear(uv);
  float alpha_curr = clamp(npu.a, 0.0, 1.0);

  vec2 mv_uv = vec2(0.0);
  if ((pc.flags & 1u) != 0u) {
    vec2 raw_mv = textureLod(u_motion, uv, 0.0).xy;
    mv_uv = clamp(raw_mv * pc.mv_scale, vec2(-0.15), vec2(0.15));
  }
  vec3 curr_hi = clamp(textureLod(u_curr_color, clamp(uv - 0.5 * mv_uv, vec2(0.0), vec2(1.0)), 0.0).rgb, vec3(0.0), vec3(1.0));
  vec3 prev_hi = ((pc.flags & 2u) != 0u)
      ? clamp(textureLod(u_prev_color, clamp(uv + 0.5 * mv_uv, vec2(0.0), vec2(1.0)), 0.0).rgb, vec3(0.0), vec3(1.0))
      : curr_hi;

  vec3 hi_blend = mix(prev_hi, curr_hi, alpha_curr);
  // Use NPU neural fusion color more strongly in disocclusion zones (where alpha
  // deviates from 0.5) while keeping full-res detail in clean regions.
  float disocc = clamp(abs(alpha_curr - 0.5) * 2.0, 0.0, 1.0);
  vec3 final_rgb = mix(hi_blend, npu.rgb, 0.25 + 0.45 * disocc);
  imageStore(u_out, ivec2(pos), vec4(final_rgb, 1.0));
}
