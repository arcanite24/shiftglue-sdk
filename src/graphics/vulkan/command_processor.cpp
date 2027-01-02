/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <SPIRV/GlslangToSpv.h>
#include <glslang/Public/ShaderLang.h>
#include <rex/assert.h>
#include <rex/cvar.h>
#include <rex/dbg.h>
#include <bit>
#include <chrono>

#include <rex/logging.h>
#include <rex/perf/counter.h>
#include <rex/thread.h>
#include <rex/system/xthread.h>
#include <rex/graphics/fh1_frame_replay.h>
#if defined(REXGPU_FH1_ORDERED_CENSUS)
#include <rex/graphics/d3d12/fh1_frame_census.h>
#endif
#include <rex/math.h>
#include <rex/graphics/util/draw.h>
#include <rex/graphics/flags.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/pipeline/shader/spirv_translator.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/vulkan/fh1_frame_dump.h>
#include <rex/graphics/vulkan/command_processor.h>
#include <rex/graphics/vulkan/pipeline_cache.h>
#include <rex/graphics/vulkan/render_target_cache.h>
#include <rex/graphics/vulkan/shader.h>
#include <rex/graphics/vulkan/shader_override_files.h>
#include <rex/graphics/vulkan/shared_memory.h>
#include <rex/graphics/xenos.h>
#include <rex/kernel/xboxkrnl/video.h>
#include <rex/types.h>
#include <rex/memory/utils.h>
#include <rex/ui/flags.h>
#include <rex/ui/upscaler.h>
#include <rex/ui/vulkan/presenter.h>
#include <rex/ui/vulkan/util.h>
#if REX_PLATFORM_ANDROID
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

// Legacy backend compatibility aliases for shared readback controls.
REXCVAR_DEFINE_INT32(vulkan_async_pipeline_wait_ms, REX_PLATFORM_ANDROID ? 0 : 250, "GPU/Vulkan",
                     "With async_shader_compilation, how long a draw whose pipeline a worker is "
                     "still building waits for it before it is skipped (0: skipped at once). A "
                     "skipped draw can leave corruption in textures the title renders once, such "
                     "as menu backgrounds")
    .range(0, 5000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(vulkan_log_pipeline_waits_ms, 0, "GPU/Vulkan",
                     "Diagnostics: log each draw that waits at least this many milliseconds for "
                     "a pipeline a worker is still building (its shaders, whether it is an "
                     "object slot variant, and whether the wait ran out); 0 turns it off")
    .range(0, 5000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DECLARE(std::string, fh1_resolve_dump_dir);
REXCVAR_DECLARE(bool, fh1_occlusion_grid);
#if defined(REXGLUE_ENABLE_CS_PROBES)
REXCVAR_DECLARE(bool, gpu_async_fence_probe);
REXCVAR_DECLARE(bool, gpu_async_fence_completion);
#endif
REXCVAR_DECLARE(int32_t, gpu_trace_bins_vblank);
// On macOS an in-run A/B on an M4 Pro drive gives about 0.8 ms a frame.
REXCVAR_DEFINE_BOOL(present_upscaler_object_motion, true, "GPU",
                    "Give a temporal upscaler the motion of each moving object (UP-1.7), "
                    "not only the camera's");

REXCVAR_DEFINE_INT32(present_upscaler_object_debug, 0, "GPU",
                     "UP-1.7 debug: 1 shows the object slots in the motion view (red: slot, green: "
                     "its depth is the pixel's); 2 shows the reactive mask (SR-23) in red");

REXCVAR_DEFINE_STRING(present_upscaler_reactive_shaders, "", "GPU",
                      "Issue #5 SR-23: guest pixel shader hashes (hex, comma separated) whose "
                      "pixels a temporal upscaler gets as reactive (glass, effects drawn over "
                      "the scene), so it trusts the current frame there over its history. "
                      "Host render targets only; read at start")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_DOUBLE(present_upscaler_reactive_strength, 0.8, "GPU",
                      "SR-23: the reactive mask's value on marked pixels (0 to 1)")
    .range(0.0, 1.0);
REXCVAR_DEFINE_BOOL(present_upscaler_reactive_depth_test, true, "GPU",
                    "SR-23: a marked pixel is reactive only where the mark is in front of the "
                    "scene depth (or on it), so glass behind an opaque surface is not");

REXCVAR_DEFINE_BOOL(fh1_untile_predicated_tiling, REX_PLATFORM_LINUX || REX_PLATFORM_MAC, "GPU",
                    "Render FH1's predicated tiling passes once: the first tile draws every "
                    "tile's objects over the whole surface height and the later tiles only "
                    "resolve their bands (Vulkan FH1 native executor; 3 ms a frame on the "
                    "Odin 2 Portal, 2.5-3 ms of CPU on the Steam Deck). A change rebuilds the "
                    "renderer between frames")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_debug_untile, 0, "GPU",
                     "fh1_untile_predicated_tiling diagnostics: 1 keeps the first tile's "
                     "predication, 2 draws the later tiles too")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_untile_early_skip, true, "GPU",
                    "fh1_untile_predicated_tiling: drop a later tile's draw at the start of "
                    "IssueDraw instead of after its shaders, primitives, samplers and textures "
                    "were set up (NN-2.1)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_untile_msaa_mask, 7, "GPU",
                     "fh1_untile_predicated_tiling: the guest MSAA modes whose tilings are "
                     "untiled (bit 0 1X, bit 1 2X, bit 2 4X); a tiling on another surface keeps "
                     "its tiles (FM3's menus tile at 4X and are cut untiled)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(fh1_untile_height, 720, "GPU",
                     "The screen height in guest pixels the untiled first tile renders "
                     "(fh1_untile_predicated_tiling)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_stable_alpha_to_coverage, true, "GPU",
                    "Where FH1's MSAA surfaces have fewer host samples (MSAA OFF or 2X), "
                    "alpha to coverage uses one threshold instead of the console's per-pixel "
                    "dither, which shimmers on foliage and sign edges without the samples to "
                    "average it")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_barrier_census, false, "GPU",
                    "Diagnostics: count pipeline barriers by stages, accesses and kind, logged "
                    "every 600 frames (Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_debug_keep_constant_binds, false, "GPU",
                    "Diagnostics: do not rebind the constants set when only its offsets change "
                    "(wrong constants), to bound what the per-draw binds cost (Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_debug_tiny_draws, false, "GPU",
                    "Diagnostics: draw only the first triangle of every draw, keeping all "
                    "state changes (wrong image), to bound per-draw overhead (Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_debug_skip_draw_calls, false, "GPU",
                    "Diagnostics: record every draw's state but not its draw command (wrong "
                    "image), to bound what the GPU spends per draw (Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_frame_replay_present, true, "GPU",
                    "Diagnostics: present offline frame replays; disable for GPU benchmarks "
                    "so swapchain acquisition cannot cap them to the display refresh rate. "
                    "Live gameplay and the frame inspector always present")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(fh1_frame_replay_output_path, "", "GPU",
                      "Offline replay: write the post-swap-effect guest output as PPM at exit "
                      "(requires fh1_frame_replay_present; parent directory must exist). "
                      "This is before presenter upscaling and host UI")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(gpu_d3d_program_probe, 0, "GPU",
                     "Diagnostics: for the draws inside the lists gpu_d3d_program marks, 1 "
                     "draws only their first triangle and 2 skips their draw commands (wrong "
                     "image), to bound the GPU time those lists cost (NA-3.2, Vulkan)")
    .range(0, 2);
REXCVAR_DEFINE_BOOL(fh1_native_gpu_profile_draws, false, "GPU",
                    "Diagnostics: with fh1_native_gpu_profile, also time every draw by its "
                    "pixel shader (Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(fh1_debug_dump_range, "", "GPU",
                      "Diagnostics: <draw>:<hex address>:<hex length> - before that draw of "
                      "every frame, write those guest bytes as the GPU has them to "
                      "fh1_resolve_dump_dir (frame replays)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_coarse_shading_alpha_test, false, "GPU",
                    "fh1_coarse_shading also shades alpha-tested and killing draws (foliage) "
                    "per block; alpha to coverage stays per pixel")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_capture_output_frame, 0, "GPU",
                     "Write the guest output (before presenter scaling) as PPM to "
                     "fh1_capture_output_path after this many swaps; 0 is off. Works without "
                     "a visible window, as when benchmarking over SSH")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_capture_output_path, "", "GPU",
                      "File for fh1_capture_output_frame (the parent directory must exist)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_skip_pixel_shaders, "", "GPU",
                      "Quality for speed: skip the draws using these guest pixel shaders, as "
                      "comma-separated hex hashes (as in the GPU profile's P entries), unless "
                      "they export memory or count occlusion samples (FH1 native executor, "
                      "Vulkan). For low-end presets: drops a detail layer, not the scene")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_debug_alpha_to_mask_off, false, "GPU",
                    "Diagnostic: ignore guest alpha to coverage (draw such draws opaque)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_skip_pixel_shaders_keep_every, 0, "GPU",
                     "With fh1_skip_pixel_shaders: still draw every this many matching draws "
                     "(2 keeps half of a layered detail effect); 0 skips them all")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_skip_draws_without_effect, true, "GPU",
                    "Skip FH1 draws that write no surface, outside occlusion queries and "
                    "without memory export (FH1 native executor, Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(vulkan_device_local_uniform_memory, false, "GPU/Vulkan",
                    "Put the per-draw uniform (constant) upload pages in host-visible "
                    "device-local memory (Resizable BAR) when the GPU has it, so draws read "
                    "their constants from VRAM rather than over PCIe")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_cached_uniform_memory, true, "GPU/Vulkan",
                    "Put the per-draw uniform (constant) upload pages in host-cached memory "
                    "rather than write-combined memory")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(gpu_state_hash_memos, true, "GPU/Vulkan",
                    "Key the per-draw shader, pipeline and viewport memos by the register "
                    "state's content hash, so a draw reuses the derivations of any earlier "
                    "draw in the same state rather than only the previous draw's");
REXCVAR_DEFINE_BOOL(vulkan_push_texture_descriptors, true, "GPU/Vulkan",
                    "Push pixel shader texture descriptors (VK_KHR_push_descriptor) instead of "
                    "allocating and writing a descriptor set per change; descriptor sets are "
                    "always used on Qualcomm and Mesa ANV (Intel open-source) drivers");
REXCVAR_DEFINE_BOOL(vulkan_present_on_submission_worker, true, "GPU/Vulkan",
                    "With vulkan_async_submission, publish and paint each frame on the "
                    "submission worker after the frame's submission instead of waiting for the "
                    "worker at every swap");
REXCVAR_DEFINE_BOOL(vulkan_readback_resolve, false, "GPU/Vulkan",
                    "Read render-to-texture results on the CPU")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(vulkan_readback_memexport, false, "GPU/Vulkan",
                    "Read data written by memory export in shaders on the CPU")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(vulkan_async_skip_incomplete_frames, true, "GPU/Vulkan",
                    "When async shader compilation is enabled, skip presenting frames that "
                    "used placeholder pipelines to avoid visible flashing")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(vulkan_submit_on_primary_buffer_end, true, "GPU/Vulkan",
                    "Submit command buffer when PM4 primary buffer ends")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

// Defined by the backend-independent command processor.
REXCVAR_DECLARE(bool, gpu_template_stats);
REXCVAR_DECLARE(bool, fh1_msaa_single_sample);
REXCVAR_DECLARE(bool, fh1_msaa_2x);
REXCVAR_DECLARE(uint32_t, vulkan_texture_max_size);
REXCVAR_DECLARE(bool, spirv_specialize_texture_signs);
// morphological_aa.cpp.
REXCVAR_DECLARE(bool, swap_morphological_aa);
#if REX_HAS_D3D12
REXCVAR_DECLARE(double, fh1_hud_squeeze);
#else
REXCVAR_DEFINE_DOUBLE(fh1_hud_squeeze, 1.0, "GPU",
                      "Horizontal squeeze of FH1's HUD around the screen center (the Hor+ "
                      "aspect scale)")
    .range(1.0, 4.0)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#endif
REXCVAR_DEFINE_DOUBLE(fh1_hud_scale, 1.0, "GPU",
                      "Vulkan: scale of FH1's HUD around the screen centre, over a game world "
                      "(menus without one keep their size)")
    .range(0.5, 1.5)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_DOUBLE(fh1_hud_safe_zone, 0.0, "GPU",
                      "Vulkan: margin kept clear of FH1's HUD on each side, as a share of the "
                      "screen (for TVs that crop the picture)")
    .range(0.0, 0.2)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_hud_scale_suspended, false, "GPU",
                    "Vulkan: set by the host while the game shows no gameplay view (the pause "
                    "map, menus, loading), whose screens the HUD scale must not shrink")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(vulkan_async_submission, true, "GPU/Vulkan",
                    "Replay and submit each ended submission's command stream on a worker "
                    "thread, overlapping the driver's recording with the next submission")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_debug_labels, false, "GPU/Vulkan",
                    "Label GPU work for capture tools (VK_EXT_debug_utils): FH1 draw, transfer "
                    "and clear renderings, resolves, texture loads and uploads")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(vulkan_async_submission_split_draws, 1024, "GPU/Vulkan",
                     "With vulkan_async_submission, end a submission after this many draws "
                     "when no occlusion query is open, so frames overlap with the worker; 0 "
                     "splits only at swaps")
    .range(0, 1 << 20)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_fh1_native_executor, true, "GPU/Vulkan",
                    "Render FH1 with the native executor (EDRAM ownership, transfers "
                    "and resolves over native surfaces) instead of the generic render "
                    "target cache; needs dynamic rendering")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(gpu_system_constants_memo, true, "GPU/Vulkan",
                    "Derive the register-dependent system constants again only when the "
                    "register state or the draw's inputs changed since the previous draw "
                    "(RECORDER_REPLAY_BACKLOG RR-2.3)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_system_constants_memo_verify, false, "GPU/Vulkan",
                    "Derive the system constants in full on memo hits too and count the "
                    "draws whose constants the memo would have left different")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_sampler_fetch_key, true, "GPU/Vulkan",
                    "Key the per-slot sampler cache and the sampler parameters memo on the "
                    "fetch words without the texture addresses (only whether their pages are "
                    "zero), which sampler parameters do not read (RECORDER_PER_DRAW_BACKLOG "
                    "PD-3.4)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_sampler_fetch_key_verify, false, "GPU/Vulkan",
                    "On sampler cache hits, derive the sampler parameters again and count the "
                    "slots whose cached parameters differ")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_draw_unchanged_inputs, true, "GPU/Vulkan",
                    "Skip a draw's sampler, texture and target stages when their inputs are "
                    "unchanged since the last draw, by O(1) tests (NEXT_LEVEL_RESEARCH NL-3.2)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_draw_unchanged_inputs_verify, false, "GPU/Vulkan",
                    "With gpu_draw_unchanged_inputs, derive every stage in full anyway and "
                    "count the draws whose skipped stage would have differed")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(gpu_log_pixel_constants, "", "GPU/Vulkan",
                      "Diagnostics for shader replacements: comma-separated guest pixel shader "
                      "hashes (16 hex digits) whose draws log the float constants the shader "
                      "uses (by register) and fetch constant slots 0-15, up to "
                      "gpu_log_pixel_constants_count draws in all")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_log_pixel_constants_count, 8, "GPU/Vulkan",
                     "How many draws gpu_log_pixel_constants logs")
    .range(1, 1000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_constant_census, false, "GPU/Vulkan",
                    "Count constant buffer uploads by buffer, their bytes and repeats, logged "
                    "every 600 frames (RECORDER_REPLAY_BACKLOG RR-2.1); apart from the draw "
                    "cost model because its copies and compares inflate the uploads step")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
namespace rex::graphics::vulkan {
namespace {
// gpu_log_pixel_constants (defined below).
void LogPixelConstants(const RegisterFile& regs, const VulkanShader& shader);
}  // namespace
}  // namespace rex::graphics::vulkan

REXCVAR_DEFINE_BOOL(gpu_draw_cost_model, false, "GPU/Vulkan",
                    "Diagnostics (RR-0.1): time one draw in 16 step by step on the recorder, "
                    "and every draw and register run whole, and log the cost by draw band "
                    "every 600 frames")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(texture_cache_memory_budget_limits, true, "GPU/Vulkan",
                    "Lower the texture cache limits to what the device's memory budget "
                    "(VK_EXT_memory_budget) leaves, for small cards and shared memory")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(vulkan_memory_budget_log_seconds, 30, "GPU/Vulkan",
                     "Log each memory heap's usage against its budget, the texture cache and "
                     "the resident size, with their peaks, this often (0: never)")
    .range(0, 3600)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_DOUBLE(occlusion_query_sample_scale, 1.0, "GPU/Vulkan",
                      "Multiplies the sample counts host occlusion queries answer. FM3 sizes "
                      "its sun glare from the raw count, and the host's count drew it far "
                      "larger than the console (FM3-ReGPU matched 0.6 to console footage)")
    .range(0.0, 4.0)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(occlusion_query_log, false, "GPU/Vulkan",
                    "Log every host occlusion query's answer (diagnostics)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(texture_integer_fetch_rescale, true, "GPU/Vulkan",
                    "Return integer number format texture fetches (fetch constant num_format) "
                    "as the integer, not the normalized value, for 16-bit formats, by raising "
                    "the fetch's exp_adjust by 15 (signed) or 16 (unsigned) in the uploaded "
                    "fetch constants. FM3's ground shadow samples its variance map so; without "
                    "it the car shadow is a square block (FM3-ReGPU Q19)");

namespace {
// Xenos returns a texture fetch with num_format = integer as the raw integer
// (then exp_adjust), the normalized fetch's value times 2^w - 1 (unsigned) or
// 2^(w - 1) - 1 (signed). The SPIR-V translator always normalizes, so fold
// the scale into exp_adjust, which it reads from the uploaded fetch constant:
// 2^15 for 32767 and 2^16 for 65535 are off by 1/32767 and 1/65535. 8-bit
// formats (2^8 for 255 is 0.4% off) keep the normalized value.
void RescaleIntegerTextureFetches(uint32_t* fetch_constants) {
  for (uint32_t i = 0; i < 32; ++i) {
    uint32_t* fetch = fetch_constants + i * 6;
    if ((fetch[0] & 3) != uint32_t(rex::graphics::xenos::FetchConstantType::kTexture) ||
        !(fetch[3] & 1)) {
      continue;
    }
    uint32_t components;
    switch (fetch[1] & 63) {
      case 24:  // k_16
        components = 1;
        break;
      case 25:  // k_16_16
        components = 2;
        break;
      case 26:  // k_16_16_16_16
        components = 4;
        break;
      default:
        continue;
    }
    const uint32_t sign = (fetch[0] >> 2) & 3;
    if (sign > 1) continue;  // Biased or gamma.
    bool same_sign = true;
    for (uint32_t c = 1; c < components; ++c) {
      same_sign &= ((fetch[0] >> (2 + 2 * c)) & 3) == sign;
    }
    if (!same_sign) continue;
    int32_t exp_adjust = int32_t(fetch[3] << 13) >> 26;
    exp_adjust = std::min(exp_adjust + (sign ? 15 : 16), 31);
    fetch[3] = (fetch[3] & ~(UINT32_C(63) << 13)) | ((uint32_t(exp_adjust) & 63) << 13);
  }
}
}  // namespace

REXCVAR_DEFINE_BOOL(vulkan_dynamic_rendering, true, "GPU/Vulkan",
                    "Use VK_KHR_dynamic_rendering for Vulkan GPU emulation when supported by the "
                    "device (falls back to render passes otherwise)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace {
// gpu_trace_bins_vblank: one line of the registers that place a draw or a
// resolve in predicated tiling.
void TraceTiling(const char* what, const rex::graphics::RegisterFile& regs, uint64_t bin_select,
                 uint64_t bin_mask, uint32_t vblank) {
  using namespace rex::graphics;
  REXGPU_INFO(
      "TILETRACE vb {} {} woff {:08X} wsc {:08X}-{:08X} ssc {:08X}-{:08X} surf {:08X} c0 {:08X} "
      "d {:08X} mode {:08X} sel {:X} mask {:X} copy {:08X} dst {:08X} dpitch {:08X} dinfo {:08X}",
      vblank, what, regs.values[XE_GPU_REG_PA_SC_WINDOW_OFFSET],
      regs.values[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL], regs.values[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR],
      regs.values[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL], regs.values[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR],
      regs.values[XE_GPU_REG_RB_SURFACE_INFO], regs.values[XE_GPU_REG_RB_COLOR_INFO],
      regs.values[XE_GPU_REG_RB_DEPTH_INFO], regs.values[XE_GPU_REG_RB_MODECONTROL], bin_select,
      bin_mask, regs.values[XE_GPU_REG_RB_COPY_CONTROL], regs.values[XE_GPU_REG_RB_COPY_DEST_BASE],
      regs.values[XE_GPU_REG_RB_COPY_DEST_PITCH], regs.values[XE_GPU_REG_RB_COPY_DEST_INFO]);
}
}  // namespace

namespace rex::graphics::vulkan {

namespace {

// glslang default built-in resource limits.
constexpr TBuiltInResource kGlslangDefaultTBuiltInResource = {
    /* .maxLights = */ 32,
    /* .maxClipPlanes = */ 6,
    /* .maxTextureUnits = */ 32,
    /* .maxTextureCoords = */ 32,
    /* .maxVertexAttribs = */ 64,
    /* .maxVertexUniformComponents = */ 4096,
    /* .maxVaryingFloats = */ 64,
    /* .maxVertexTextureImageUnits = */ 32,
    /* .maxCombinedTextureImageUnits = */ 80,
    /* .maxTextureImageUnits = */ 32,
    /* .maxFragmentUniformComponents = */ 4096,
    /* .maxDrawBuffers = */ 32,
    /* .maxVertexUniformVectors = */ 128,
    /* .maxVaryingVectors = */ 8,
    /* .maxFragmentUniformVectors = */ 16,
    /* .maxVertexOutputVectors = */ 16,
    /* .maxFragmentInputVectors = */ 15,
    /* .minProgramTexelOffset = */ -8,
    /* .maxProgramTexelOffset = */ 7,
    /* .maxClipDistances = */ 8,
    /* .maxComputeWorkGroupCountX = */ 65535,
    /* .maxComputeWorkGroupCountY = */ 65535,
    /* .maxComputeWorkGroupCountZ = */ 65535,
    /* .maxComputeWorkGroupSizeX = */ 1024,
    /* .maxComputeWorkGroupSizeY = */ 1024,
    /* .maxComputeWorkGroupSizeZ = */ 64,
    /* .maxComputeUniformComponents = */ 1024,
    /* .maxComputeTextureImageUnits = */ 16,
    /* .maxComputeImageUniforms = */ 8,
    /* .maxComputeAtomicCounters = */ 8,
    /* .maxComputeAtomicCounterBuffers = */ 1,
    /* .maxVaryingComponents = */ 60,
    /* .maxVertexOutputComponents = */ 64,
    /* .maxGeometryInputComponents = */ 64,
    /* .maxGeometryOutputComponents = */ 128,
    /* .maxFragmentInputComponents = */ 128,
    /* .maxImageUnits = */ 8,
    /* .maxCombinedImageUnitsAndFragmentOutputs = */ 8,
    /* .maxCombinedShaderOutputResources = */ 8,
    /* .maxImageSamples = */ 0,
    /* .maxVertexImageUniforms = */ 0,
    /* .maxTessControlImageUniforms = */ 0,
    /* .maxTessEvaluationImageUniforms = */ 0,
    /* .maxGeometryImageUniforms = */ 0,
    /* .maxFragmentImageUniforms = */ 8,
    /* .maxCombinedImageUniforms = */ 8,
    /* .maxGeometryTextureImageUnits = */ 16,
    /* .maxGeometryOutputVertices = */ 256,
    /* .maxGeometryTotalOutputComponents = */ 1024,
    /* .maxGeometryUniformComponents = */ 1024,
    /* .maxGeometryVaryingComponents = */ 64,
    /* .maxTessControlInputComponents = */ 128,
    /* .maxTessControlOutputComponents = */ 128,
    /* .maxTessControlTextureImageUnits = */ 16,
    /* .maxTessControlUniformComponents = */ 1024,
    /* .maxTessControlTotalOutputComponents = */ 4096,
    /* .maxTessEvaluationInputComponents = */ 128,
    /* .maxTessEvaluationOutputComponents = */ 128,
    /* .maxTessEvaluationTextureImageUnits = */ 16,
    /* .maxTessEvaluationUniformComponents = */ 1024,
    /* .maxTessPatchComponents = */ 120,
    /* .maxPatchVertices = */ 32,
    /* .maxTessGenLevel = */ 64,
    /* .maxViewports = */ 16,
    /* .maxVertexAtomicCounters = */ 0,
    /* .maxTessControlAtomicCounters = */ 0,
    /* .maxTessEvaluationAtomicCounters = */ 0,
    /* .maxGeometryAtomicCounters = */ 0,
    /* .maxFragmentAtomicCounters = */ 8,
    /* .maxCombinedAtomicCounters = */ 8,
    /* .maxAtomicCounterBindings = */ 1,
    /* .maxVertexAtomicCounterBuffers = */ 0,
    /* .maxTessControlAtomicCounterBuffers = */ 0,
    /* .maxTessEvaluationAtomicCounterBuffers = */ 0,
    /* .maxGeometryAtomicCounterBuffers = */ 0,
    /* .maxFragmentAtomicCounterBuffers = */ 1,
    /* .maxCombinedAtomicCounterBuffers = */ 1,
    /* .maxAtomicCounterBufferSize = */ 16384,
    /* .maxTransformFeedbackBuffers = */ 4,
    /* .maxTransformFeedbackInterleavedComponents = */ 64,
    /* .maxCullDistances = */ 8,
    /* .maxCombinedClipAndCullDistances = */ 8,
    /* .maxSamples = */ 4,
    /* .maxMeshOutputVerticesNV = */ 256,
    /* .maxMeshOutputPrimitivesNV = */ 512,
    /* .maxMeshWorkGroupSizeX_NV = */ 32,
    /* .maxMeshWorkGroupSizeY_NV = */ 1,
    /* .maxMeshWorkGroupSizeZ_NV = */ 1,
    /* .maxTaskWorkGroupSizeX_NV = */ 32,
    /* .maxTaskWorkGroupSizeY_NV = */ 1,
    /* .maxTaskWorkGroupSizeZ_NV = */ 1,
    /* .maxMeshViewCountNV = */ 4,
    /* .maxDualSourceDrawBuffersEXT = */ 1,
    /* .limits = */
    {
        /* .nonInductiveForLoops = */ 1,
        /* .whileLoops = */ 1,
        /* .doWhileLoops = */ 1,
        /* .generalUniformIndexing = */ 1,
        /* .generalAttributeMatrixVectorIndexing = */ 1,
        /* .generalVaryingIndexing = */ 1,
        /* .generalSamplerIndexing = */ 1,
        /* .generalVariableIndexing = */ 1,
        /* .generalConstantMatrixVectorIndexing = */ 1,
    },
};

const char* GetSwapFxaaComputeSource(bool extreme_quality) {
  return extreme_quality ? R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform XeApplyGammaRampConstants {
  uvec2 xe_fxaa_size;
  vec2 xe_fxaa_size_inv;
};

layout(set = 0, binding = 0) uniform sampler2D xe_fxaa_source;
layout(set = 1, binding = 0, rgb10_a2) writeonly uniform image2D xe_fxaa_dest;

const vec3 kLumaWeights = vec3(0.299, 0.587, 0.114);
const float kEdgeThreshold = 0.063;
const float kEdgeThresholdMin = 0.0312;
const float kSpanMax = 12.0;
const float kDirReduceMul = 0.125;
const float kDirReduceMin = 1.0 / 128.0;

float SampleLuma(vec2 uv) {
  return textureLod(xe_fxaa_source, uv, 0.0).a;
}

void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, xe_fxaa_size))) {
    return;
  }

  vec2 uv = (vec2(pixel) + vec2(0.5)) * xe_fxaa_size_inv;
  vec2 texel = xe_fxaa_size_inv;
  vec4 rgbm = textureLod(xe_fxaa_source, uv, 0.0);

  float lumaM = rgbm.a;
  float lumaNW = SampleLuma(uv + vec2(-texel.x, -texel.y));
  float lumaNE = SampleLuma(uv + vec2( texel.x, -texel.y));
  float lumaSW = SampleLuma(uv + vec2(-texel.x,  texel.y));
  float lumaSE = SampleLuma(uv + vec2( texel.x,  texel.y));

  float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
  float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
  float lumaRange = lumaMax - lumaMin;

  vec3 result = rgbm.rgb;
  if (lumaRange >= max(kEdgeThresholdMin, lumaMax * kEdgeThreshold)) {
    vec2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max(
        (lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * kDirReduceMul),
        kDirReduceMin);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-kSpanMax), vec2(kSpanMax)) * texel;

    vec3 rgbA =
        0.5 *
        (textureLod(xe_fxaa_source, uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
         textureLod(xe_fxaa_source, uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
    vec3 rgbB =
        rgbA * 0.5 +
        0.25 *
            (textureLod(xe_fxaa_source, uv + dir * -0.5, 0.0).rgb +
             textureLod(xe_fxaa_source, uv + dir * 0.5, 0.0).rgb);
    float lumaB = dot(rgbB, kLumaWeights);
    result = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
  }

  imageStore(xe_fxaa_dest, ivec2(pixel), vec4(result, 1.0));
}
)"
                         : R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform XeApplyGammaRampConstants {
  uvec2 xe_fxaa_size;
  vec2 xe_fxaa_size_inv;
};

layout(set = 0, binding = 0) uniform sampler2D xe_fxaa_source;
layout(set = 1, binding = 0, rgb10_a2) writeonly uniform image2D xe_fxaa_dest;

const vec3 kLumaWeights = vec3(0.299, 0.587, 0.114);
const float kEdgeThreshold = 0.166;
const float kEdgeThresholdMin = 0.0833;
const float kSpanMax = 8.0;
const float kDirReduceMul = 0.125;
const float kDirReduceMin = 1.0 / 128.0;

float SampleLuma(vec2 uv) {
  return textureLod(xe_fxaa_source, uv, 0.0).a;
}

void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, xe_fxaa_size))) {
    return;
  }

  vec2 uv = (vec2(pixel) + vec2(0.5)) * xe_fxaa_size_inv;
  vec2 texel = xe_fxaa_size_inv;
  vec4 rgbm = textureLod(xe_fxaa_source, uv, 0.0);

  float lumaM = rgbm.a;
  float lumaNW = SampleLuma(uv + vec2(-texel.x, -texel.y));
  float lumaNE = SampleLuma(uv + vec2( texel.x, -texel.y));
  float lumaSW = SampleLuma(uv + vec2(-texel.x,  texel.y));
  float lumaSE = SampleLuma(uv + vec2( texel.x,  texel.y));

  float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
  float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
  float lumaRange = lumaMax - lumaMin;

  vec3 result = rgbm.rgb;
  if (lumaRange >= max(kEdgeThresholdMin, lumaMax * kEdgeThreshold)) {
    vec2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max(
        (lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * kDirReduceMul),
        kDirReduceMin);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-kSpanMax), vec2(kSpanMax)) * texel;

    vec3 rgbA =
        0.5 *
        (textureLod(xe_fxaa_source, uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
         textureLod(xe_fxaa_source, uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
    vec3 rgbB =
        rgbA * 0.5 +
        0.25 *
            (textureLod(xe_fxaa_source, uv + dir * -0.5, 0.0).rgb +
             textureLod(xe_fxaa_source, uv + dir * 0.5, 0.0).rgb);
    float lumaB = dot(rgbB, kLumaWeights);
    result = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
  }

  imageStore(xe_fxaa_dest, ivec2(pixel), vec4(result, 1.0));
}
)";
}

const char* GetNativeHudCompositeComputeSource() {
  return R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform sampler2D u_scene;
layout(set = 0, binding = 1) uniform sampler2D u_hud;
layout(set = 0, binding = 2, rgb10_a2) uniform writeonly image2D u_out;
layout(push_constant) uniform PushConstants {
  uvec2 extent;
  uint compare_mode;
  uint split_x;
} pc;
void main() {
  uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= pc.extent.x || p.y >= pc.extent.y) return;
  if (pc.compare_mode == 3u) {
    uint half_w = pc.split_x;
    if (p.x < half_w) {
      imageStore(u_out, ivec2(p), vec4(texelFetch(u_hud, ivec2(p.x, p.y), 0).rgb, 1.0));
    } else {
      imageStore(u_out, ivec2(p), vec4(texelFetch(u_scene, ivec2(p.x - half_w, p.y), 0).rgb, 1.0));
    }
    return;
  }
  vec3 scene_rgb = texelFetch(u_scene, ivec2(p), 0).rgb;
  if (pc.compare_mode == 6u) {
    vec4 hud_pm = texelFetch(u_hud, ivec2(p), 0);
    float a = clamp(hud_pm.a, 0.0, 1.0);
    vec3 comp = clamp(hud_pm.rgb + scene_rgb * (1.0 - a), 0.0, 1.0);
    imageStore(u_out, ivec2(p), vec4(comp, a));
    return;
  }
  vec4 hud;
  if (pc.compare_mode == 0u) {
    vec2 out_uv = (vec2(p) + 0.5) / vec2(max(pc.extent, uvec2(1u)));
    ivec2 hud_dim = max(textureSize(u_hud, 0), ivec2(1));
    float out_aspect = float(pc.extent.x) / max(float(pc.extent.y), 1.0);
    float hud_aspect = float(hud_dim.x) / max(float(hud_dim.y), 1.0);
    vec2 hud_uv = out_uv;
    if (out_aspect > hud_aspect + 0.02) {
      hud_uv.x = (out_uv.x - 0.5) * (out_aspect / hud_aspect) + 0.5;
    } else if (hud_aspect > out_aspect + 0.02) {
      hud_uv.y = (out_uv.y - 0.5) * (hud_aspect / out_aspect) + 0.5;
    }
    if (hud_uv.x < 0.0 || hud_uv.x > 1.0 || hud_uv.y < 0.0 || hud_uv.y > 1.0) {
      hud = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
      hud = textureLod(u_hud, hud_uv, 0.0);
    }
  } else {
    hud = texelFetch(u_hud, ivec2(p), 0);
  }
  if (pc.compare_mode == 4u) {
    if (pc.split_x <= 4u) {
      float diff = clamp(length(abs(scene_rgb - hud.rgb)) * 3.0, 0.0, 1.0);
      vec3 bg = mix(vec3(0.04, 0.05, 0.07), max(hud.rgb, scene_rgb), 0.35);
      imageStore(u_out, ivec2(p), vec4(mix(bg, vec3(1.0, 0.12, 0.55), diff), 1.0));
      return;
    }
    if (p.x == pc.split_x || p.x == pc.split_x + 1u) {
      imageStore(u_out, ivec2(p), vec4(0.95, 0.95, 0.95, 1.0));
      return;
    }
    imageStore(u_out, ivec2(p), vec4(p.x < pc.split_x ? hud.rgb : scene_rgb, 1.0));
    return;
  }
  if (pc.compare_mode != 0u) {
    if (p.x == pc.split_x || p.x == pc.split_x + 1u) {
      imageStore(u_out, ivec2(p), vec4(0.95, 0.95, 0.95, 1.0));
      return;
    }
    if (p.x < pc.split_x) {
      imageStore(u_out, ivec2(p), vec4(hud.rgb, 1.0));
      return;
    }
    if (pc.compare_mode == 2u) {
      float diff = clamp(length(abs(scene_rgb - hud.rgb)) * 2.5, 0.0, 1.0);
      vec3 heat = mix(vec3(0.05, 0.15, 0.45), vec3(1.0, 0.85, 0.1), clamp(diff * 2.0, 0.0, 1.0));
      heat = mix(heat, vec3(1.0, 0.08, 0.05), clamp((diff - 0.5) * 2.0, 0.0, 1.0));
      imageStore(u_out, ivec2(p), vec4(heat, 1.0));
      return;
    }
    imageStore(u_out, ivec2(p), vec4(scene_rgb, 1.0));
    return;
  }
  float transmittance = clamp(hud.a, 0.0, 1.0);
  vec3 comp = clamp(hud.rgb + scene_rgb * transmittance, 0.0, 1.0);
  imageStore(u_out, ivec2(p), vec4(comp, clamp(1.0 - transmittance, 0.0, 1.0)));
}
)";
}

namespace {
constexpr size_t kDiagSubmitRing = 64u;
std::atomic<uint64_t> g_diag_sub_id[kDiagSubmitRing]{};
std::atomic<int64_t> g_diag_sub_done_ns[kDiagSubmitRing]{};
std::atomic<uint32_t> g_diag_sub_wait_sems[kDiagSubmitRing]{};
std::atomic<uint32_t> g_diag_bind_sparse_count{0};
}  // namespace

void LockBorrowedVulkanQueue(void* user, uint32_t queue_index) {
  auto* vd = static_cast<const ui::vulkan::VulkanDevice*>(user);
  if (!vd) return;
  const auto& qs = vd->queue_families()[vd->queue_family_graphics_compute()].queues;
  if (qs.empty()) return;
  qs[queue_index < qs.size() ? queue_index : 0]->mutex.lock();
}

void UnlockBorrowedVulkanQueue(void* user, uint32_t queue_index) {
  auto* vd = static_cast<const ui::vulkan::VulkanDevice*>(user);
  if (!vd) return;
  const auto& qs = vd->queue_families()[vd->queue_family_graphics_compute()].queues;
  if (qs.empty()) return;
  qs[queue_index < qs.size() ? queue_index : 0]->mutex.unlock();
}

const char* GetSwapApplyGammaTablePixelRbSwapSource() {
  return R"(#version 450
layout(set = 0, binding = 0) uniform textureBuffer xe_apply_gamma_ramp;
layout(set = 1, binding = 0) uniform texture2D xe_apply_gamma_source;

layout(location = 0) out vec4 xe_apply_gamma_color;

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  uvec3 source = uvec3(texelFetch(xe_apply_gamma_source, pixel, 0).rgb * 255.0 + vec3(0.5)).bgr;
  xe_apply_gamma_color = vec4(
      texelFetch(xe_apply_gamma_ramp, int(source.r)).b,
      texelFetch(xe_apply_gamma_ramp, int(source.g)).g,
      texelFetch(xe_apply_gamma_ramp, int(source.b)).r,
      1.0);
}
)";
}

const char* GetSwapApplyGammaPwlPixelRbSwapSource() {
  return R"(#version 450
layout(set = 0, binding = 0) uniform utextureBuffer xe_apply_gamma_ramp;
layout(set = 1, binding = 0) uniform texture2D xe_apply_gamma_source;

layout(location = 0) out vec4 xe_apply_gamma_color;

float ApplyPwl(uint source_value_10b, uint channel) {
  uint source_value_base = source_value_10b >> 3u;
  uvec4 pwl = texelFetch(xe_apply_gamma_ramp, int(source_value_base * 3u + channel));
  float value = float(pwl.x) + float((source_value_10b & 7u) * pwl.y) * 0.125;
  return clamp(value * 1.52737048e-05, 0.0, 1.0);
}

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  uvec3 source = uvec3(texelFetch(xe_apply_gamma_source, pixel, 0).rgb * 1023.0 + vec3(0.5)).bgr;
  xe_apply_gamma_color = vec4(
      ApplyPwl(source.r, 0u),
      ApplyPwl(source.g, 1u),
      ApplyPwl(source.b, 2u),
      1.0);
}
)";
}

const char* GetSwapApplyGammaTableComputeRbSwapSource() {
  return R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform XeApplyGammaRampConstants {
  uvec2 xe_apply_gamma_size;
};

layout(set = 0, binding = 0) uniform textureBuffer xe_apply_gamma_ramp;
layout(set = 1, binding = 0) uniform texture2D xe_apply_gamma_source;
layout(set = 2, binding = 0, rgb10_a2) writeonly uniform image2D xe_apply_gamma_dest;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), xe_apply_gamma_size))) {
    return;
  }

  uvec3 source = uvec3(texelFetch(xe_apply_gamma_source, pixel, 0).rgb * 255.0 + vec3(0.5)).bgr;
  imageStore(
      xe_apply_gamma_dest, pixel,
      vec4(texelFetch(xe_apply_gamma_ramp, int(source.r)).b,
           texelFetch(xe_apply_gamma_ramp, int(source.g)).g,
           texelFetch(xe_apply_gamma_ramp, int(source.b)).r, 1.0));
}
)";
}

const char* GetSwapApplyGammaPwlComputeRbSwapSource() {
  return R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform XeApplyGammaRampConstants {
  uvec2 xe_apply_gamma_size;
};

layout(set = 0, binding = 0) uniform utextureBuffer xe_apply_gamma_ramp;
layout(set = 1, binding = 0) uniform texture2D xe_apply_gamma_source;
layout(set = 2, binding = 0, rgb10_a2) writeonly uniform image2D xe_apply_gamma_dest;

float ApplyPwl(uint source_value_10b, uint channel) {
  uint source_value_base = source_value_10b >> 3u;
  uvec4 pwl = texelFetch(xe_apply_gamma_ramp, int(source_value_base * 3u + channel));
  float value = float(pwl.x) + float((source_value_10b & 7u) * pwl.y) * 0.125;
  return clamp(value * 1.52737048e-05, 0.0, 1.0);
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), xe_apply_gamma_size))) {
    return;
  }

  uvec3 source = uvec3(texelFetch(xe_apply_gamma_source, pixel, 0).rgb * 1023.0 + vec3(0.5)).bgr;
  imageStore(xe_apply_gamma_dest, pixel,
             vec4(ApplyPwl(source.r, 0u), ApplyPwl(source.g, 1u),
                  ApplyPwl(source.b, 2u), 1.0));
}
)";
}

const char* GetSwapApplyGammaTableFxaaLumaComputeRbSwapSource() {
  return R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform XeApplyGammaRampConstants {
  uvec2 xe_apply_gamma_size;
};

layout(set = 0, binding = 0) uniform textureBuffer xe_apply_gamma_ramp;
layout(set = 1, binding = 0) uniform texture2D xe_apply_gamma_source;
layout(set = 2, binding = 0, rgba16f) writeonly uniform image2D xe_apply_gamma_dest;

const vec3 kLumaWeights = vec3(0.299, 0.587, 0.114);

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), xe_apply_gamma_size))) {
    return;
  }

  uvec3 source = uvec3(texelFetch(xe_apply_gamma_source, pixel, 0).rgb * 255.0 + vec3(0.5)).bgr;
  vec3 rgb = vec3(texelFetch(xe_apply_gamma_ramp, int(source.r)).b,
                  texelFetch(xe_apply_gamma_ramp, int(source.g)).g,
                  texelFetch(xe_apply_gamma_ramp, int(source.b)).r);
  imageStore(xe_apply_gamma_dest, pixel, vec4(rgb, dot(rgb, kLumaWeights)));
}
)";
}

const char* GetSwapApplyGammaPwlFxaaLumaComputeRbSwapSource() {
  return R"(#version 450
layout(local_size_x = 16, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform XeApplyGammaRampConstants {
  uvec2 xe_apply_gamma_size;
};

layout(set = 0, binding = 0) uniform utextureBuffer xe_apply_gamma_ramp;
layout(set = 1, binding = 0) uniform texture2D xe_apply_gamma_source;
layout(set = 2, binding = 0, rgba16f) writeonly uniform image2D xe_apply_gamma_dest;

const vec3 kLumaWeights = vec3(0.299, 0.587, 0.114);

float ApplyPwl(uint source_value_10b, uint channel) {
  uint source_value_base = source_value_10b >> 3u;
  uvec4 pwl = texelFetch(xe_apply_gamma_ramp, int(source_value_base * 3u + channel));
  float value = float(pwl.x) + float((source_value_10b & 7u) * pwl.y) * 0.125;
  return clamp(value * 1.52737048e-05, 0.0, 1.0);
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), xe_apply_gamma_size))) {
    return;
  }

  uvec3 source = uvec3(texelFetch(xe_apply_gamma_source, pixel, 0).rgb * 1023.0 + vec3(0.5)).bgr;
  vec3 rgb = vec3(ApplyPwl(source.r, 0u), ApplyPwl(source.g, 1u),
                  ApplyPwl(source.b, 2u));
  imageStore(xe_apply_gamma_dest, pixel, vec4(rgb, dot(rgb, kLumaWeights)));
}
)";
}

bool CompileGlslToSpirvInternal(EShLanguage stage, std::string_view source,
                                std::vector<uint32_t>& spirv_out, std::string& error_out) {
  static std::once_flag glslang_initialize_once;
  std::call_once(glslang_initialize_once, []() { glslang::InitializeProcess(); });

  const char* source_c_str = source.data();
  glslang::TShader shader(stage);
  shader.setStrings(&source_c_str, 1);
  shader.setEnvInput(glslang::EShSourceGlsl, stage, glslang::EShClientVulkan, 450);
  shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
  shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);

  EShMessages messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
  if (!shader.parse(&kGlslangDefaultTBuiltInResource, 450, false, messages)) {
    error_out = "glslang shader parse failed";
    if (const char* shader_log = shader.getInfoLog();
        shader_log != nullptr && shader_log[0] != '\0') {
      error_out += ": ";
      error_out += shader_log;
    }
    return false;
  }

  glslang::TProgram program;
  program.addShader(&shader);
  if (!program.link(messages)) {
    error_out = "glslang program link failed";
    if (const char* program_log = program.getInfoLog();
        program_log != nullptr && program_log[0] != '\0') {
      error_out += ": ";
      error_out += program_log;
    }
    return false;
  }

  const glslang::TIntermediate* intermediate = program.getIntermediate(stage);
  if (intermediate == nullptr) {
    error_out = "glslang produced no stage intermediate";
    return false;
  }

  glslang::SpvOptions spv_options = {};
  spv_options.disableOptimizer = true;
  spv_options.optimizeSize = false;
  glslang::GlslangToSpv(*intermediate, spirv_out, &spv_options);
  if (spirv_out.empty()) {
    error_out = "glslang produced empty SPIR-V";
    return false;
  }
  return true;
}

// texture_mip_lod_bias and, under a temporal upscaler that renders below its
// output size, log2(render width / output width): the mip a texture would get
// at the output size, the base of FSR's and DLSS's mip bias (their further -1
// is left to texture_mip_lod_bias). In eighths, so a resized window does not
// rebuild the samplers for a sliver.
double TextureMipLodBias() {
  double bias = REXCVAR_GET(texture_mip_lod_bias);
  if (REXCVAR_GET(texture_mip_lod_bias_upscaler) && ui::IsTemporalUpscalerActive()) {
    const float scale = ui::GetTemporalUpscalerRenderScale();
    if (scale > 0.0f && scale < 1.0f) {
      bias += std::round(std::log2(double(scale)) * 8.0) / 8.0;
    }
  }
  return std::clamp(bias, -3.0, 3.0);
}

}  // namespace

// Generated with `xb buildshaders`.
namespace shaders {
#include "../shaders/vulkan_spirv/apply_gamma_pwl_cs.h"
#include "../shaders/vulkan_spirv/apply_gamma_pwl_fxaa_luma_ps.h"
#include "../shaders/vulkan_spirv/apply_gamma_pwl_fxaa_luma_cs.h"
#include "../shaders/vulkan_spirv/apply_gamma_pwl_ps.h"
#include "../shaders/vulkan_spirv/apply_gamma_table_cs.h"
#include "../shaders/vulkan_spirv/apply_gamma_table_fxaa_luma_ps.h"
#include "../shaders/vulkan_spirv/apply_gamma_table_fxaa_luma_cs.h"
#include "../shaders/vulkan_spirv/apply_gamma_table_ps.h"
#include "../shaders/vulkan_spirv/fullscreen_cw_vs.h"
#include "../shaders/vulkan_spirv/resolve_downscale_cs.h"
// glslangValidator -V, from ../shaders/hdr_hud_mask.cs.glsl.
#include "../shaders/vulkan_spirv/hdr_hud_mask_cs.h"
}  // namespace shaders

const VkDescriptorPoolSize VulkanCommandProcessor::kDescriptorPoolSizeUniformBuffer = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    SpirvShaderTranslator::kConstantBufferCount* kLinkedTypeDescriptorPoolSetCount};

const VkDescriptorPoolSize VulkanCommandProcessor::kDescriptorPoolSizeUniformBufferDynamic = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
    SpirvShaderTranslator::kConstantBufferCount* kLinkedTypeDescriptorPoolSetCount};

const VkDescriptorPoolSize VulkanCommandProcessor::kDescriptorPoolSizeStorageBuffer = {
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * kLinkedTypeDescriptorPoolSetCount};
const VkDescriptorPoolSize VulkanCommandProcessor::kDescriptorPoolSizeStorageImage = {
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kLinkedTypeDescriptorPoolSetCount};

// 2x descriptors for texture images because of unsigned and signed bindings.
const VkDescriptorPoolSize VulkanCommandProcessor::kDescriptorPoolSizeTextures[2] = {
    {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * kLinkedTypeDescriptorPoolSetCount},
    {VK_DESCRIPTOR_TYPE_SAMPLER, kLinkedTypeDescriptorPoolSetCount},
};

VulkanCommandProcessor::VulkanCommandProcessor(VulkanGraphicsSystem* graphics_system,
                                               system::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state),
      deferred_command_buffer_(*this),
      transient_descriptor_allocator_uniform_buffer_(
          static_cast<const ui::vulkan::VulkanProvider*>(graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeUniformBuffer, 1, kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_uniform_buffer_dynamic_(
          static_cast<const ui::vulkan::VulkanProvider*>(graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeUniformBufferDynamic, 1, kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_storage_buffer_(
          static_cast<const ui::vulkan::VulkanProvider*>(graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeStorageBuffer, 1, kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_storage_image_(
          static_cast<const ui::vulkan::VulkanProvider*>(graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeStorageImage, 1, kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_textures_(
          static_cast<const ui::vulkan::VulkanProvider*>(graphics_system->provider())
              ->vulkan_device(),
          kDescriptorPoolSizeTextures, uint32_t(rex::countof(kDescriptorPoolSizeTextures)),
          kLinkedTypeDescriptorPoolSetCount) {
  legacy_readback_memexport_cvar_name_ = "vulkan_readback_memexport";
}

VulkanCommandProcessor::~VulkanCommandProcessor() = default;

void VulkanCommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  InvalidateAllVertexBufferResidency();
  cache_clear_requested_ = true;
}

void VulkanCommandProcessor::DrawCostFrame() {
  DrawCostModel& m = draw_cost_;
  const uint64_t batch_ns = record_batch_ns_ - m.batch_ns_at_frame;
  m.batch_ns_at_frame = record_batch_ns_;
  const uint64_t draw_records_ns = record_draws_ns_ - m.draws_ns_at_frame;
  const uint64_t ones_ns = record_ones_ns_ - m.ones_ns_at_frame;
  const uint64_t calls_ns = record_calls_ns_ - m.calls_ns_at_frame;
  m.draws_ns_at_frame = record_draws_ns_;
  m.ones_ns_at_frame = record_ones_ns_;
  m.calls_ns_at_frame = record_calls_ns_;
  const uint64_t batch_ticks = record_batch_ticks_ - m.batch_ticks_at_frame;
  const uint64_t entries = record_entries_ - m.entries_at_frame;
  m.batch_ticks_at_frame = record_batch_ticks_;
  m.entries_at_frame = record_entries_;
  record_cost_enabled_ = REXCVAR_GET(gpu_draw_cost_model);
  constant_census_enabled_ = REXCVAR_GET(gpu_constant_census);
  if (system_constants_memo_frames_ + 1 >= 600 && !barrier_census_.empty()) {
    std::vector<std::pair<uint64_t, std::string>> top;
    for (const auto& [key, count] : barrier_census_) top.emplace_back(count, key);
    std::sort(top.begin(), top.end(), std::greater<>());
    for (size_t i = 0; i < top.size() && i < 24; ++i) {
      REXGPU_INFO("Barrier census: {:.1f} a frame: {}", double(top[i].first) / 600.0,
                  top[i].second);
    }
    barrier_census_.clear();
  }
  if (++system_constants_memo_frames_ >= 600) {
    if (system_constants_memo_calls_ &&
        (REXCVAR_GET(gpu_system_constants_memo_verify) || REXCVAR_GET(gpu_draw_cost_model))) {
      REXGPU_INFO("System constants memo (RR-2.3) over 600 frames: {} of {} draws hit ({:.1f} %), "
                  "{} verified different",
                  system_constants_memo_hits_, system_constants_memo_calls_,
                  100.0 * double(system_constants_memo_hits_) /
                      double(system_constants_memo_calls_),
                  system_constants_memo_mismatches_);
    }
    if (REXCVAR_GET(gpu_system_constants_memo_verify)) {
      std::string words;
      for (uint32_t i = 0; i < 25; ++i) {
        words += fmt::format(" {}={}", i, system_constants_memo_miss_words_[i]);
        system_constants_memo_miss_words_[i] = 0;
      }
      REXGPU_INFO("System constants memo misses by key word (24 is the epoch):{}", words);
    }
    if (constant_census_.draws) {
      const ConstantCensus& c = constant_census_;
      static const char* const kNames[] = {"system", "float_vertex", "float_pixel", "bool_loop",
                                           "fetch"};
      std::string parts;
      for (uint32_t i = 0; i < 5; ++i) {
        parts += fmt::format(" {}: {:.2f} a draw, {:.0f} bytes, {:.1f} % repeats;", kNames[i],
                             double(c.uploads[i]) / double(c.draws),
                             c.uploads[i] ? double(c.bytes[i]) / double(c.uploads[i]) : 0.0,
                             c.uploads[i] ? 100.0 * double(c.repeats[i]) / double(c.uploads[i])
                                          : 0.0);
      }
      REXGPU_INFO("Constant census (RR-2.1) over 600 frames, {} draws:{}", c.draws, parts);
      constant_census_ = {};
    }
    if (record_census_ && record_census_->draws) {
      RecordCensus& e = *record_census_;
      const double d = double(std::max<uint64_t>(e.draws, 1));
      std::vector<std::pair<uint64_t, uint32_t>> top;
      uint64_t ones = e.ones_other;
      for (uint32_t r = 0; r < RegisterFile::kRegisterCount; ++r) {
        if (e.ones[r]) {
          ones += e.ones[r];
          top.emplace_back(e.ones[r], r);
        }
      }
      std::sort(top.begin(), top.end(), std::greater<>());
      std::string top_text;
      for (size_t t = 0; t < std::min<size_t>(top.size(), 8); ++t) {
        top_text += fmt::format(" {:04X}={:.2f}", top[t].second, double(top[t].first) / d);
      }
      static const char* const kRunNames[] = {"render_state", "float", "fetch", "bool_loop",
                                              "other"};
      std::string runs_text;
      for (uint32_t k = 0; k < 5; ++k) {
        runs_text += fmt::format(" {} {:.2f} ({:.1f} registers);", kRunNames[k],
                                 double(e.runs[k]) / d,
                                 e.runs[k] ? double(e.run_registers[k]) / double(e.runs[k])
                                           : 0.0);
      }
      const uint64_t loads = decode_shader_loads_.exchange(0, std::memory_order_relaxed);
      const uint64_t loads_skipped =
          decode_shader_loads_skipped_.exchange(0, std::memory_order_relaxed);
      const uint64_t scratch_writes = decode_scratch_writes_.exchange(0, std::memory_order_relaxed);
      const uint64_t scratch_recorded =
          decode_scratch_recorded_.exchange(0, std::memory_order_relaxed);
      REXGPU_INFO("Decoder (PD-1.2, PD-1.6) a draw: shader loads {:.2f}, {:.2f} skipped as "
                  "repeats; scratch writes {:.2f}, {:.2f} recorded",
                  double(loads) / d, double(loads_skipped) / d, double(scratch_writes) / d,
                  double(scratch_recorded) / d);
      const uint64_t source = decode_source_runs_.exchange(0, std::memory_order_relaxed);
      const uint64_t sub = decode_sub_runs_.exchange(0, std::memory_order_relaxed);
      REXGPU_INFO("Entry census (PD-0.2) a draw: single registers {:.2f} (top:{}); runs{} "
                  "calls {:.2f}; batches {:.1f} a frame; elision split {:.2f} sub-runs "
                  "a source run; scratch writes repeating {:.2f}, written back {:.2f}",
                  double(ones) / d, top_text, runs_text, double(e.calls) / d,
                  double(e.batches) / 600.0, source ? double(sub) / double(source) : 0.0,
                  double(e.scratch_same) / d, double(e.scratch_writeback) / d);
      record_census_ = std::make_unique<RecordCensus>();
    }
    if (fh1_native_executor_ && draw_cost_.enabled) {
      const uint64_t calls = fh1_native_executor_->prepare_calls() - prepare_calls_at_window_;
      const uint64_t hits = fh1_native_executor_->prepare_memo_hits() - prepare_hits_at_window_;
      prepare_calls_at_window_ = fh1_native_executor_->prepare_calls();
      prepare_hits_at_window_ = fh1_native_executor_->prepare_memo_hits();
      REXGPU_INFO("Target preparation (PD-3.5) over 600 frames: {} preparations, memo hits "
                  "{:.1f} %",
                  calls, calls ? 100.0 * double(hits) / double(calls) : 0.0);
    }
    if (draw_cost_.enabled && unchanged_census_.draws && texture_cache_) {
      UnchangedCensus& u = unchanged_census_;
      const uint64_t texture_hits = texture_cache_->unchanged_request_hits();
      const double draws = double(u.draws);
      const uint64_t texture_mismatches = texture_cache_->unchanged_request_mismatches();
      REXGPU_INFO("Unchanged inputs (NL-3.2) over 600 frames: {} draws, samplers kept {:.1f} %, "
                  "texture requests skipped {:.1f} %, texture descriptors kept {:.1f} %; "
                  "verified different: {} samplers or descriptors, {} texture requests",
                  u.draws, 100.0 * double(u.samplers) / draws,
                  100.0 * double(texture_hits - u.textures) / draws,
                  100.0 * double(u.texture_sections) / draws, u.mismatches,
                  texture_mismatches - u.texture_mismatches);
      u.draws = u.samplers = u.texture_sections = u.mismatches = 0;
      u.texture_mismatches = texture_mismatches;
      u.textures = texture_hits;
    }
    if (bindless_indices_draws_) {
      REXGPU_INFO("Bindless indices (PD-4) over 600 frames: computed for {:.1f} % of {} draws",
                  100.0 * double(bindless_indices_computed_) / double(bindless_indices_draws_),
                  bindless_indices_draws_);
      bindless_indices_computed_ = bindless_indices_draws_ = 0;
    }
    if (constants_set_last_ + constants_set_table_ + constants_set_new_) {
      REXGPU_INFO("Constants set (PD-3.3) over 600 frames: {} same as the last draw, {} from "
                  "the frame table, {} new",
                  constants_set_last_, constants_set_table_, constants_set_new_);
      constants_set_last_ = constants_set_table_ = constants_set_new_ = 0;
    }
    if (sampler_census_.slots || sampler_census_.verified_different) {
      const SamplerCensus& sc = sampler_census_;
      const double slots = double(std::max<uint64_t>(sc.slots, 1));
      REXGPU_INFO("Sampler census (PD-3.4) over 600 frames: {} slots, slot cache hits {:.1f} %, "
                  "memo hits {:.1f} %, UseSampler {:.1f} %; {} verified different",
                  sc.slots, 100.0 * double(sc.slot_hits) / slots,
                  100.0 * double(sc.memo_hits) / slots, 100.0 * double(sc.use_sampler) / slots,
                  sc.verified_different);
      sampler_census_ = {};
    }
    system_constants_memo_frames_ = 0;
    system_constants_memo_hits_ = system_constants_memo_calls_ = 0;
    system_constants_memo_mismatches_ = 0;
  }
  if (!m.enabled) {
    return;
  }
  if (m.frame_draws) {
    // The bands of summarize-low-spec.py: heavy, gameplay, light.
    DrawCostModel::Band& band =
        m.bands[m.frame_draws >= 5000 ? 0 : m.frame_draws >= 2000 ? 1 : 2];
    ++band.frames;
    band.draws += m.frame_draws;
    band.sampled += m.frame_sampled;
    band.issue_ns += m.frame_issue_ns;
    band.register_ns += m.frame_register_ns;
    band.batch_ns += batch_ns;
    band.draw_records_ns += draw_records_ns;
    band.ones_ns += ones_ns;
    band.calls_ns += calls_ns;
    band.batch_ticks += batch_ticks;
    band.entries += entries;
    for (uint32_t step = 0; step < kCostStepCount; ++step) band.steps[step] += m.frame_steps[step];
  }
  m.frame_draws = m.frame_sampled = m.frame_issue_ns = m.frame_register_ns = 0;
  std::fill(std::begin(m.frame_steps), std::end(m.frame_steps), 0);
  if (!m.window_ticks) {
    m.window_ticks = CostTicks();
    m.window_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count());
  }
  if (++m.frames < 600) {
    return;
  }
  m.frames = 0;
  // Nanoseconds a tick over the window (1 off x86, where ticks are ns).
  const uint64_t now_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count());
  const uint64_t now_ticks = CostTicks();
  const double ns_per_tick =
      now_ticks > m.window_ticks ? double(now_ns - m.window_ns) / double(now_ticks - m.window_ticks)
                                 : 1.0;
  m.window_ticks = now_ticks;
  m.window_ns = now_ns;
  static constexpr const char* kStepNames[kCostStepCount] = {
      "analysis", "primitives", "translation", "samplers", "textures", "targets",
      "pipeline", "dynamic", "system_constants", "constant_uploads", "image_infos", "texture_bindings",
      "constants_set", "texture_sets", "descriptor_update", "binds", "vertex", "memexport",
      "begin_rendering", "draw"};
  static constexpr const char* kBandNames[3] = {"heavy", "gameplay", "light"};
  for (uint32_t b = 0; b < 3; ++b) {
    DrawCostModel::Band& band = m.bands[b];
    if (!band.frames || !band.sampled || !band.draws) continue;
    uint64_t sampled_total = 0;
    std::string steps;
    for (uint32_t step = 0; step < kCostStepCount; ++step) {
      sampled_total += band.steps[step];
      steps += fmt::format(" {}={:.0f}", kStepNames[step],
                           ns_per_tick * double(band.steps[step]) / double(band.sampled));
    }
    const double issue_per_draw = ns_per_tick * double(band.issue_ns) / double(band.draws);
    const double t = ns_per_tick / double(band.frames) / 1e6;  // ticks a frame to ms
    REXGPU_INFO(
        "Draw cost (RR-0.1) {} band, {} frames, {:.0f} draws a frame: ns a draw{}; steps {:.0f} "
        "of IssueDraw {:.0f} ns a draw ({:.1f} %); a frame: IssueDraw {:.2f} ms, register runs "
        "{:.2f} ms, record batches {:.2f} ms (IssueDraw and registers {:.1f} % of it); by entry: "
        "draw records {:.2f} ms, single registers {:.2f} ms, calls {:.2f} ms (entries {:.1f} % "
        "of batches, {:.0f} entries a frame, timed batch loop {:.2f} ms)",
        kBandNames[b], band.frames, double(band.draws) / double(band.frames), steps,
        ns_per_tick * double(sampled_total) / double(band.sampled), issue_per_draw,
        100.0 * ns_per_tick * double(sampled_total) / double(band.sampled) / issue_per_draw,
        double(band.issue_ns) * t, double(band.register_ns) * t,
        double(band.batch_ns) / double(band.frames) / 1e6,
        band.batch_ns ? 100.0 * ns_per_tick * double(band.issue_ns + band.register_ns) /
                            double(band.batch_ns)
                      : 0.0,
        double(band.draw_records_ns) * t, double(band.ones_ns) * t, double(band.calls_ns) * t,
        band.batch_ticks ? 100.0 * double(band.draw_records_ns + band.register_ns + band.ones_ns +
                                          band.calls_ns) /
                               double(band.batch_ticks)
                         : 0.0,
        double(band.entries) / double(band.frames), double(band.batch_ticks) * t);
    band = DrawCostModel::Band();
  }
}

void VulkanCommandProcessor::LogMemoryBudget() {
  // Sampled once a second into the perf capture's memory columns (LS-0.4);
  // logged, with peaks, every vulkan_memory_budget_log_seconds.
  const auto now = std::chrono::steady_clock::now();
  if (now - memory_sampled_ < std::chrono::seconds(1)) {
    return;
  }
  memory_sampled_ = now;
  const int32_t interval = REXCVAR_GET(vulkan_memory_budget_log_seconds);
  const bool log = interval > 0 && now - memory_budget_logged_ >= std::chrono::seconds(interval);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanInstance* const vulkan_instance = vulkan_device->vulkan_instance();
  std::string heaps;
  uint64_t device_usage = 0;
  uint64_t device_budget = 0;
  if (vulkan_device->extensions().ext_EXT_memory_budget &&
      vulkan_instance->extensions().ext_1_1_KHR_get_physical_device_properties2) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 properties = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    properties.pNext = &budget;
    vulkan_instance->functions().vkGetPhysicalDeviceMemoryProperties2(
        vulkan_device->physical_device(), &properties);
    const uint32_t heap_count = properties.memoryProperties.memoryHeapCount;
    memory_heap_peak_.resize(heap_count);
    for (uint32_t i = 0; i < heap_count; ++i) {
      memory_heap_peak_[i] = std::max(memory_heap_peak_[i], uint64_t(budget.heapUsage[i]));
      const bool device_local =
          properties.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
      // The largest device-local heap (a discrete card's VRAM; on shared
      // memory the one heap).
      if (device_local && budget.heapBudget[i] > device_budget) {
        device_budget = budget.heapBudget[i];
        device_usage = budget.heapUsage[i];
      }
      heaps += fmt::format("{}heap {}{}: {} of {} MB (peak {})", heaps.empty() ? "" : "; ", i,
                           device_local ? " device" : "", budget.heapUsage[i] >> 20,
                           budget.heapBudget[i] >> 20, memory_heap_peak_[i] >> 20);
    }
    // Over budget, the OS demotes allocations to system memory, which shows
    // as stutter (LS-4.6): note each time usage crosses it.
    const bool over = device_budget && device_usage > device_budget;
    if (over && !memory_over_budget_) {
      REXGPU_WARN("Memory: device-local usage {} MB is over its {} MB budget",
                  device_usage >> 20, device_budget >> 20);
    }
    memory_over_budget_ = over;
  } else {
    heaps = "no VK_EXT_memory_budget";
  }
  const uint64_t resident = perf::ProcessResidentBytes();
  memory_resident_peak_ = std::max(memory_resident_peak_, resident);
  const uint64_t textures = texture_cache_ ? texture_cache_->total_host_memory_usage() : 0;
  const uint64_t surface_count = fh1_native_executor_ ? fh1_native_executor_->surface_count() : 0;
  const uint64_t surfaces = fh1_native_executor_ ? fh1_native_executor_->surface_bytes() : 0;
  if (texture_cache_) {
    // LS-4.2: textures may take what the budget leaves after everything else
    // (surfaces, buffers, other processes' share is already out of the
    // budget), with a tenth kept free, and never less than 256 MB.
    uint32_t limit_mb = 0;
    if (REXCVAR_GET(texture_cache_memory_budget_limits) && device_budget) {
      const uint64_t others = device_usage > textures ? device_usage - textures : 0;
      const uint64_t usable = device_budget - device_budget / 10;
      limit_mb = uint32_t(std::max<uint64_t>(usable > others ? (usable - others) >> 20 : 0, 256));
    }
    texture_cache_->SetMemoryBudgetLimitMb(limit_mb);
  }
  PERF_counter_set(kMemoryDeviceUsageMb, int64_t(device_usage >> 20));
  PERF_counter_set(kMemoryDeviceBudgetMb, int64_t(device_budget >> 20));
  PERF_counter_set(kFh1SurfaceCount, int64_t(surface_count));
  PERF_counter_set(kFh1SurfaceMb, int64_t(surfaces >> 20));
  PERF_counter_set(kTextureCacheMb, int64_t(textures >> 20));
  PERF_counter_set(kProcessResidentMb, int64_t(resident >> 20));
  if (!log) {
    return;
  }
  memory_budget_logged_ = now;
  REXGPU_INFO(
      "Memory: {}; native surfaces {} ({} MB); textures {} MB; resident {} MB (peak {})", heaps,
      surface_count, surfaces >> 20, textures >> 20, resident >> 20, memory_resident_peak_ >> 20);
}

void VulkanCommandProcessor::OnReduceMemory() {
  if (!texture_cache_) {
    return;
  }
  // Paused between guest commands: reclaim what the GPU has finished
  // (without waiting; textures still in flight stay), then trim down to the
  // reduction floor.
  CheckSubmissionFenceAndDeviceLoss(0);
  const uint64_t before = texture_cache_->total_host_memory_usage();
  texture_cache_->CompletedSubmissionUpdated(GetCompletedSubmission());
  REXGPU_INFO("Low memory while paused: texture cache {} MB, now {} MB", before >> 20,
              texture_cache_->total_host_memory_usage() >> 20);
}

void VulkanCommandProcessor::InvalidateGpuMemory() {
  if (shared_memory_) {
    shared_memory_->InvalidateAllPages();
  }
}

void VulkanCommandProcessor::InvalidateAllVertexBufferResidency() {
  vertex_buffers_in_sync_[0] = 0;
  vertex_buffers_in_sync_[1] = 0;
  for (VertexBufferState& state : vertex_buffer_states_) {
    state.address = UINT32_MAX;
    state.size = UINT32_MAX;
  }
}

void VulkanCommandProcessor::InvalidateVertexBufferResidency(uint32_t vfetch_index) {
  if (vfetch_index >= vertex_buffer_states_.size()) {
    return;
  }
  vertex_buffers_in_sync_[vfetch_index >> 6] &= ~(uint64_t(1) << (vfetch_index & 63));
}

void VulkanCommandProcessor::InvalidateVertexBufferResidencyRange(uint32_t first_vfetch,
                                                                  uint32_t last_vfetch) {
  if (first_vfetch > last_vfetch) {
    std::swap(first_vfetch, last_vfetch);
  }
  if (first_vfetch >= vertex_buffer_states_.size()) {
    return;
  }
  last_vfetch = std::min(last_vfetch, uint32_t(vertex_buffer_states_.size() - 1));
  for (uint32_t vfetch_index = first_vfetch; vfetch_index <= last_vfetch; ++vfetch_index) {
    InvalidateVertexBufferResidency(vfetch_index);
  }
}

void VulkanCommandProcessor::InitializeShaderStorage(const std::filesystem::path& cache_root,
                                                     uint32_t title_id, bool blocking) {
  CommandProcessor::InitializeShaderStorage(cache_root, title_id, blocking);
  shader_storage_cache_root_ = cache_root;
  shader_storage_title_id_ = title_id;
  pipeline_cache_->InitializeShaderStorage(cache_root, title_id, blocking);
}

uint64_t VulkanCommandProcessor::WaitForShaderStoragePrewarm() {
  return pipeline_cache_ ? pipeline_cache_->WaitForBackgroundPrewarm() : 0;
}

bool VulkanCommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader,
                                                                uint32_t packet, uint32_t count) {
  if (!REXCVAR_GET(occlusion_query_enable) || !occlusion_query_resources_available_) {
    return CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(reader, packet, count);
  }

  const uint32_t kQueryFinished = rex::byte_swap(0xFFFFFEED);
  assert_true(count == 1);
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);

  uint32_t sample_count_addr = register_file_->values[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR];
  auto* sample_counts =
      memory_->TranslatePhysical<xenos::xe_gpu_depth_sample_counts*>(sample_count_addr);
  if (!sample_counts) {
    DisableHostOcclusionQueries();
    return true;
  }

  auto write_fallback_result = [sample_counts]() -> bool {
    auto fake_sample_count = REXCVAR_GET(query_occlusion_fake_sample_count);
    if (fake_sample_count < 0) {
      return true;
    }
    bool is_end_via_z_pass =
        sample_counts->ZPass_A == kQueryFinished || sample_counts->ZPass_B == kQueryFinished;
    bool is_end_via_z_fail =
        sample_counts->ZFail_A == kQueryFinished || sample_counts->ZFail_B == kQueryFinished;
    std::memset(sample_counts, 0, sizeof(xenos::xe_gpu_depth_sample_counts));
    if (is_end_via_z_pass || is_end_via_z_fail) {
      sample_counts->ZPass_A = fake_sample_count;
      sample_counts->Total_A = fake_sample_count;
    }
    return true;
  };

  bool is_end_via_z_pass =
      sample_counts->ZPass_A == kQueryFinished || sample_counts->ZPass_B == kQueryFinished;
  bool is_end_via_z_fail =
      sample_counts->ZFail_A == kQueryFinished || sample_counts->ZFail_B == kQueryFinished;
  bool is_end = is_end_via_z_pass || is_end_via_z_fail;

  if (!is_end) {
    if (active_occlusion_query_.valid &&
        active_occlusion_query_.sample_count_address != sample_count_addr) {
      DisableHostOcclusionQueries();
      return write_fallback_result();
    }
    if (!BeginGuestOcclusionQuery(sample_count_addr)) {
      return write_fallback_result();
    }
    return true;
  }

  if (!active_occlusion_query_.valid ||
      active_occlusion_query_.sample_count_address != sample_count_addr) {
    DisableHostOcclusionQueries();
    return write_fallback_result();
  }

  if (fh1_native_executor_) fh1_native_executor_->CountEvent("occlusion_query_end");
  if (!EndGuestOcclusionQuery(sample_count_addr)) {
    return write_fallback_result();
  }
  return true;
}

std::string VulkanCommandProcessor::GetWindowTitleText() const {
  std::ostringstream title;
  title << "Vulkan";
  if (render_target_cache_) {
    switch (render_target_cache_->GetPath()) {
      case RenderTargetCache::Path::kHostRenderTargets:
        title << " - FBO";
        break;
      case RenderTargetCache::Path::kPixelShaderInterlock:
        title << " - FSI";
        break;
      default:
        break;
    }
    // Readable while the scale is being switched (along X; FH1's is square).
    const uint32_t scale = draw_resolution_scale();
    if (scale > 1) {
      title << ' ' << scale << 'x' << scale;
    }
  }
  title << " - HEAVILY INCOMPLETE, early development";
  return title.str();
}

bool VulkanCommandProcessor::CompileGlslToSpirv(VkShaderStageFlagBits stage,
                                                std::string_view source,
                                                std::vector<uint32_t>& spirv_out,
                                                std::string& error_out) const {
  EShLanguage glslang_stage;
  switch (stage) {
    case VK_SHADER_STAGE_VERTEX_BIT:
      glslang_stage = EShLangVertex;
      break;
    case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      glslang_stage = EShLangTessControl;
      break;
    case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
      glslang_stage = EShLangTessEvaluation;
      break;
    case VK_SHADER_STAGE_GEOMETRY_BIT:
      glslang_stage = EShLangGeometry;
      break;
    case VK_SHADER_STAGE_FRAGMENT_BIT:
      glslang_stage = EShLangFragment;
      break;
    case VK_SHADER_STAGE_COMPUTE_BIT:
      glslang_stage = EShLangCompute;
      break;
    default:
      error_out = fmt::format("Unsupported Vulkan shader stage mask {}", uint32_t(stage));
      return false;
  }
  return CompileGlslToSpirvInternal(glslang_stage, source, spirv_out, error_out);
}

bool VulkanCommandProcessor::SetupContext() {
  if (rex::cvar::GetFlagByName("fh1_frame_inspector_replay") == "true") {
    // Replays execute host packets synchronously, with no title producing work.
    rex::cvar::SetFlagByName("gpu_record_thread", "false");
    rex::cvar::SetFlagByName("async_shader_compilation", "false");
  }
  if (!CommandProcessor::SetupContext()) {
    REXGPU_ERROR("Failed to initialize base command processor context");
    return false;
  }
  InvalidateAllVertexBufferResidency();

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const ui::vulkan::VulkanDevice::Properties& device_properties = vulkan_device->properties();

  // The unconditional inclusion of the vertex shader stage also covers the case
  // of manual index / factor buffer fetch (the system constants and the shared
  // memory are needed for that) in the tessellation vertex shader when
  // fullDrawIndexUint32 is not supported.
  guest_shader_pipeline_stages_ =
      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  // The Adreno driver leaves pushed textures unreadable in some FH1 draws
  // (the shadow mask samples its shadow map as a null texture, so the sky
  // turns white and the paint and foliage lose their shading) while the
  // same descriptors written into a set work: sets there.
  // Mesa ANV (Intel Arc B580, Mesa 26.2.5, issue #813) copies the whole
  // pushed set in anv_push_descriptor_set_init on every
  // vkCmdPushDescriptorSet: 76 % of the submission thread's cycles were that
  // memmove. Disabling pushes took 30-50 fps to 55-60 fps at 3x.
  // Descriptor sets are used there.
  const bool push_disabled_by_driver =
      device_properties.vendorID == uint32_t(ui::GraphicsProvider::GpuVendorID::kQualcomm) ||
      device_properties.driverID == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
  push_pixel_texture_descriptors_ = REXCVAR_GET(vulkan_push_texture_descriptors) &&
                                    vulkan_device->extensions().ext_KHR_push_descriptor &&
                                    !push_disabled_by_driver;
  REXGPU_INFO("Pixel texture descriptors: {} (vulkan_push_texture_descriptors={}, "
              "VK_KHR_push_descriptor={}, driver ID {}, off by driver: {})",
              push_pixel_texture_descriptors_ ? "pushed" : "descriptor sets",
              REXCVAR_GET(vulkan_push_texture_descriptors),
              vulkan_device->extensions().ext_KHR_push_descriptor,
              uint32_t(device_properties.driverID), push_disabled_by_driver);
  guest_shader_vertex_stages_ = VK_SHADER_STAGE_VERTEX_BIT;
  if (device_properties.tessellationShader) {
    guest_shader_pipeline_stages_ |= VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                                     VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
    guest_shader_vertex_stages_ |=
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
  }
  if (!device_properties.vertexPipelineStoresAndAtomics) {
    // For memory export from vertex shaders converted to compute shaders.
    guest_shader_pipeline_stages_ |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    guest_shader_vertex_stages_ |= VK_SHADER_STAGE_COMPUTE_BIT;
  }

  // 16384 is bigger than any single uniform buffer that Xenia needs, but is the
  // minimum maxUniformBufferRange, thus the safe minimum amount.
  uniform_buffer_pool_ = std::make_unique<ui::vulkan::VulkanUploadBufferPool>(
      vulkan_device, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
      rex::align(std::max(ui::GraphicsUploadBufferPool::kDefaultPageSize, size_t(16384)),
                 size_t(device_properties.minUniformBufferOffsetAlignment)),
      REXCVAR_GET(vulkan_cached_uniform_memory));
  uniform_buffer_pool_->SetPreferDeviceLocal(REXCVAR_GET(vulkan_device_local_uniform_memory));

  // Descriptor set layouts that don't depend on the setup of other subsystems.
  VkShaderStageFlags guest_shader_stages =
      guest_shader_vertex_stages_ | VK_SHADER_STAGE_FRAGMENT_BIT;
  // Empty.
  VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info;
  descriptor_set_layout_create_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descriptor_set_layout_create_info.pNext = nullptr;
  descriptor_set_layout_create_info.flags = 0;
  descriptor_set_layout_create_info.bindingCount = 0;
  descriptor_set_layout_create_info.pBindings = nullptr;
  if (dfn.vkCreateDescriptorSetLayout(device, &descriptor_set_layout_create_info, nullptr,
                                      &descriptor_set_layout_empty_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create an empty Vulkan descriptor set layout");
    return false;
  }
  // Guest draw constants.
  VkDescriptorSetLayoutBinding
      descriptor_set_layout_bindings_constants[SpirvShaderTranslator::kConstantBufferCount] = {};
  for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
    VkDescriptorSetLayoutBinding& constants_binding = descriptor_set_layout_bindings_constants[i];
    constants_binding.binding = i;
    // Dynamic: a set per (buffers, ranges) serves every draw whose constants
    // live in the same upload pages; draws only change the offsets.
    constants_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    constants_binding.descriptorCount = 1;
    constants_binding.pImmutableSamplers = nullptr;
  }
  descriptor_set_layout_bindings_constants[SpirvShaderTranslator::kConstantBufferSystem]
      .stageFlags =
      guest_shader_stages |
      (device_properties.tessellationShader ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT : 0) |
      (device_properties.geometryShader ? VK_SHADER_STAGE_GEOMETRY_BIT : 0);
  descriptor_set_layout_bindings_constants[SpirvShaderTranslator::kConstantBufferFloatVertex]
      .stageFlags = guest_shader_vertex_stages_;
  descriptor_set_layout_bindings_constants[SpirvShaderTranslator::kConstantBufferFloatPixel]
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  descriptor_set_layout_bindings_constants[SpirvShaderTranslator::kConstantBufferBoolLoop]
      .stageFlags = guest_shader_stages;
  descriptor_set_layout_bindings_constants[SpirvShaderTranslator::kConstantBufferFetch].stageFlags =
      guest_shader_stages;
  descriptor_set_layout_create_info.bindingCount =
      uint32_t(rex::countof(descriptor_set_layout_bindings_constants));
  descriptor_set_layout_create_info.pBindings = descriptor_set_layout_bindings_constants;
  if (dfn.vkCreateDescriptorSetLayout(device, &descriptor_set_layout_create_info, nullptr,
                                      &descriptor_set_layout_constants_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create a Vulkan descriptor set layout for guest draw "
        "constant buffers");
    return false;
  }
  // Transient: storage buffer for compute shaders.
  VkDescriptorSetLayoutBinding descriptor_set_layout_binding_transient;
  descriptor_set_layout_binding_transient.binding = 0;
  descriptor_set_layout_binding_transient.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_set_layout_binding_transient.descriptorCount = 1;
  descriptor_set_layout_binding_transient.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  descriptor_set_layout_binding_transient.pImmutableSamplers = nullptr;
  descriptor_set_layout_create_info.bindingCount = 1;
  descriptor_set_layout_create_info.pBindings = &descriptor_set_layout_binding_transient;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layouts_single_transient_[size_t(
              SingleTransientDescriptorLayout::kStorageBufferCompute)]) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create a Vulkan descriptor set layout for a storage buffer "
        "bound to the compute shader");
    return false;
  }
  // Transient: two storage buffers for compute shaders.
  VkDescriptorSetLayoutBinding descriptor_set_layout_bindings_transient_pair[2];
  descriptor_set_layout_bindings_transient_pair[0] = descriptor_set_layout_binding_transient;
  descriptor_set_layout_bindings_transient_pair[1] = descriptor_set_layout_binding_transient;
  descriptor_set_layout_bindings_transient_pair[1].binding = 1;
  descriptor_set_layout_create_info.bindingCount = 2;
  descriptor_set_layout_create_info.pBindings = descriptor_set_layout_bindings_transient_pair;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layouts_single_transient_[size_t(
              SingleTransientDescriptorLayout::kStorageBufferPairCompute)]) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create a Vulkan descriptor set layout for two storage "
        "buffers bound to the compute shader");
    return false;
  }
  // Transient: storage image for compute shaders.
  descriptor_set_layout_binding_transient.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  descriptor_set_layout_create_info.bindingCount = 1;
  descriptor_set_layout_create_info.pBindings = &descriptor_set_layout_binding_transient;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layouts_single_transient_[size_t(
              SingleTransientDescriptorLayout::kStorageImageCompute)]) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create a Vulkan descriptor set layout for a storage image "
        "bound to the compute shader");
    return false;
  }

  shared_memory_ =
      std::make_unique<VulkanSharedMemory>(*this, *memory_, guest_shader_pipeline_stages_);
  if (!shared_memory_->Initialize()) {
    REXGPU_ERROR("Failed to initialize shared memory");
    return false;
  }

  primitive_processor_ =
      std::make_unique<VulkanPrimitiveProcessor>(*register_file_, *memory_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    REXGPU_ERROR("Failed to initialize the geometric primitive processor");
    return false;
  }

  uint32_t shared_memory_binding_count_log2 =
      SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
          device_properties.maxStorageBufferRange);
  uint32_t shared_memory_binding_count = UINT32_C(1) << shared_memory_binding_count_log2;

  uint32_t draw_resolution_scale_x, draw_resolution_scale_y;
  bool draw_resolution_scale_not_clamped =
      TextureCache::GetConfigDrawResolutionScale(draw_resolution_scale_x, draw_resolution_scale_y);
  if (!draw_resolution_scale_not_clamped) {
    REXGPU_WARN(
        "The requested draw resolution scale is not supported by the "
        "emulator, reducing to {}x{}",
        draw_resolution_scale_x, draw_resolution_scale_y);
  }
  if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
    REXGPU_WARN(
        "Vulkan draw resolution scaling is experimental and may not affect all "
        "titles correctly");
  }
  if (!device_properties.fragmentStoresAndAtomics) {
    REXGPU_ERROR(
        "Vulkan fragmentStoresAndAtomics is required for GPU emulation and "
        "D3D12 parity, but unsupported by the selected device");
    return false;
  }
  if (!device_properties.vertexPipelineStoresAndAtomics &&
      REXCVAR_GET(vulkan_require_vertex_pipeline_stores_and_atomics)) {
    REXGPU_ERROR(
        "Vulkan vertexPipelineStoresAndAtomics is required for GPU emulation "
        "(vulkan_require_vertex_pipeline_stores_and_atomics=true), but unsupported by "
        "the selected device");
    return false;
  }
  if (!device_properties.geometryShader) {
    if (REXCVAR_GET(vulkan_require_geometry_shader)) {
      REXGPU_ERROR(
          "Vulkan geometryShader is required for GPU emulation "
          "(vulkan_require_geometry_shader=true), but unsupported by the "
          "selected device");
      return false;
    }
    REXGPU_WARN(
        "Vulkan geometryShader is not supported by the device; primitive "
        "fallback conversion/expansion paths will be used");
  }
  if (!device_properties.fillModeNonSolid) {
    if (REXCVAR_GET(vulkan_require_fill_mode_non_solid)) {
      REXGPU_ERROR(
          "Vulkan fillModeNonSolid is required for GPU emulation "
          "(vulkan_require_fill_mode_non_solid=true), but unsupported by the "
          "selected device");
      return false;
    }
    REXGPU_WARN(
        "Vulkan fillModeNonSolid is not supported by the device; line/point "
        "polygon modes will fall back to solid fill");
  }

  if (!CreateScaledComponents(draw_resolution_scale_x, draw_resolution_scale_y)) {
    return false;
  }
  draw_resolution_scale_.store(draw_resolution_scale_x, std::memory_order_relaxed);

  // Shared memory and EDRAM descriptor set layout.
  bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock;
  const bool shared_memory_texel_buffer =
      SpirvShaderTranslator::Features(GetVulkanDevice()).shared_memory_texel_buffer;
  if (shared_memory_texel_buffer) {
    VkBufferViewCreateInfo buffer_view_create_info;
    buffer_view_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
    buffer_view_create_info.pNext = nullptr;
    buffer_view_create_info.flags = 0;
    buffer_view_create_info.buffer = shared_memory_->buffer();
    buffer_view_create_info.format = VK_FORMAT_R32_UINT;
    buffer_view_create_info.offset = 0;
    buffer_view_create_info.range = VK_WHOLE_SIZE;
    if (dfn.vkCreateBufferView(device, &buffer_view_create_info, nullptr,
                               &shared_memory_texel_buffer_view_) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to create the Vulkan texel buffer view of the shared memory");
      return false;
    }
    REXGPU_INFO("Shared memory reads use one texel buffer");
  }
  VkDescriptorSetLayoutBinding shared_memory_and_edram_descriptor_set_layout_bindings[12];
  shared_memory_and_edram_descriptor_set_layout_bindings[0].binding = 0;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].descriptorCount =
      shared_memory_binding_count;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].stageFlags = guest_shader_stages;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].pImmutableSamplers = nullptr;
  VkDescriptorSetLayoutCreateInfo shared_memory_and_edram_descriptor_set_layout_create_info;
  shared_memory_and_edram_descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  shared_memory_and_edram_descriptor_set_layout_create_info.pNext = nullptr;
  shared_memory_and_edram_descriptor_set_layout_create_info.flags = 0;
  shared_memory_and_edram_descriptor_set_layout_create_info.pBindings =
      shared_memory_and_edram_descriptor_set_layout_bindings;
  if (edram_fragment_shader_interlock) {
    // EDRAM.
    shared_memory_and_edram_descriptor_set_layout_bindings[1].binding = 1;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].descriptorCount = 1;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].stageFlags =
        VK_SHADER_STAGE_FRAGMENT_BIT;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].pImmutableSamplers = nullptr;
    shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount = 2;
  } else {
    shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount = 1;
  }
  if (shared_memory_texel_buffer) {
    VkDescriptorSetLayoutBinding& texel_buffer_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    texel_buffer_binding.binding = SpirvShaderTranslator::kSharedMemoryTexelBufferBinding;
    texel_buffer_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    texel_buffer_binding.descriptorCount = 1;
    texel_buffer_binding.stageFlags = guest_shader_stages;
    texel_buffer_binding.pImmutableSamplers = nullptr;
  }
  // UP-1.7: the object slot image, written by scene pixel shaders with host
  // render targets.
  object_slot_set_binding_ = !edram_fragment_shader_interlock;
  if (object_slot_set_binding_) {
    VkDescriptorSetLayoutBinding& object_slot_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    object_slot_binding.binding = SpirvShaderTranslator::kObjectSlotImageBinding;
    object_slot_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    object_slot_binding.descriptorCount = 1;
    object_slot_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    object_slot_binding.pImmutableSamplers = nullptr;
    // SR-23: the reactive marks beside it.
    VkDescriptorSetLayoutBinding& reactive_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    reactive_binding = object_slot_binding;
    reactive_binding.binding = SpirvShaderTranslator::kReactiveImageBinding;
  }
  // SR-10: replacement pixel shaders' host inputs. Without the cvar the
  // layout is the same as before.
  host_inputs_set_binding_ = ShaderHostInputsWanted();
  if (host_inputs_set_binding_) {
    VkDescriptorSetLayoutBinding& noise_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    noise_binding.binding = kHostInputBlueNoiseBinding;
    noise_binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    noise_binding.descriptorCount = 1;
    noise_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    noise_binding.pImmutableSamplers = nullptr;
    VkDescriptorSetLayoutBinding& constants_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    constants_binding.binding = kHostInputConstantsBinding;
    constants_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constants_binding.descriptorCount = 1;
    constants_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    constants_binding.pImmutableSamplers = nullptr;
    VkDescriptorSetLayoutBinding& scene_ao_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    scene_ao_binding.binding = kHostInputSceneAoBinding;
    scene_ao_binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    scene_ao_binding.descriptorCount = 1;
    scene_ao_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    scene_ao_binding.pImmutableSamplers = nullptr;
    VkDescriptorSetLayoutBinding& scene_copy_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    scene_copy_binding = scene_ao_binding;
    scene_copy_binding.binding = kHostInputSceneCopyBinding;
    VkDescriptorSetLayoutBinding& scene_band_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    scene_band_binding = scene_ao_binding;
    scene_band_binding.binding = kHostInputSceneBandBinding;
    VkDescriptorSetLayoutBinding& scene_bloom_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount++];
    scene_bloom_binding = scene_ao_binding;
    scene_bloom_binding.binding = kHostInputSceneBloomBinding;
  }
  if (dfn.vkCreateDescriptorSetLayout(
          device, &shared_memory_and_edram_descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layout_shared_memory_and_edram_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create a Vulkan descriptor set layout for the shared memory "
        "and the EDRAM");
    return false;
  }

  // Shared memory and EDRAM common bindings.
  VkDescriptorPoolSize descriptor_pool_sizes[5];
  uint32_t descriptor_pool_size_count = 1;
  descriptor_pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_pool_sizes[0].descriptorCount =
      shared_memory_binding_count + uint32_t(edram_fragment_shader_interlock);
  if (shared_memory_texel_buffer) {
    descriptor_pool_sizes[descriptor_pool_size_count].type =
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    descriptor_pool_sizes[descriptor_pool_size_count++].descriptorCount = 1;
  }
  if (object_slot_set_binding_) {
    descriptor_pool_sizes[descriptor_pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    descriptor_pool_sizes[descriptor_pool_size_count++].descriptorCount = 2;
  }
  if (host_inputs_set_binding_) {
    descriptor_pool_sizes[descriptor_pool_size_count].type =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    descriptor_pool_sizes[descriptor_pool_size_count++].descriptorCount = 5;
    descriptor_pool_sizes[descriptor_pool_size_count].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptor_pool_sizes[descriptor_pool_size_count++].descriptorCount = 1;
  }
  VkDescriptorPoolCreateInfo descriptor_pool_create_info;
  descriptor_pool_create_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  descriptor_pool_create_info.pNext = nullptr;
  descriptor_pool_create_info.flags = 0;
  descriptor_pool_create_info.maxSets = 1;
  descriptor_pool_create_info.poolSizeCount = descriptor_pool_size_count;
  descriptor_pool_create_info.pPoolSizes = descriptor_pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &descriptor_pool_create_info, nullptr,
                                 &shared_memory_and_edram_descriptor_pool_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create the Vulkan descriptor pool for shared memory and "
        "EDRAM");
    return false;
  }
  VkDescriptorSetAllocateInfo descriptor_set_allocate_info;
  descriptor_set_allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  descriptor_set_allocate_info.pNext = nullptr;
  descriptor_set_allocate_info.descriptorPool = shared_memory_and_edram_descriptor_pool_;
  descriptor_set_allocate_info.descriptorSetCount = 1;
  descriptor_set_allocate_info.pSetLayouts = &descriptor_set_layout_shared_memory_and_edram_;
  if (dfn.vkAllocateDescriptorSets(device, &descriptor_set_allocate_info,
                                   &shared_memory_and_edram_descriptor_set_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to allocate the Vulkan descriptor set for shared memory and "
        "EDRAM");
    return false;
  }
  // A placeholder until the swap knows the guest output size.
  if (!CreateObjectSlotImage(1, 1)) {
    return false;
  }
  if (host_inputs_set_binding_ &&
      (!CreateShaderHostInputs() || !CreateSceneAoInput() || !CreateSceneCopyInput() ||
       !CreateSceneBloomInput())) {
    return false;
  }
  if (host_inputs_set_binding_) {
    AddMidframeHook("scene ambient occlusion",
                    [this](const MidframeHookContext& context) { RunSceneAmbientOcclusion(context); });
    AddMidframeHook("scene host copy",
                    [this](const MidframeHookContext& context) { RunSceneCopyHook(context); });
    AddMidframeHook("scene bloom",
                    [this](const MidframeHookContext& context) { RunSceneBloom(context); });
  }
  WriteSharedMemoryAndEdramDescriptorSet();

  // Swap objects.

  // Gamma ramp, either device-local and host-visible at once, or separate
  // device-local texel buffer and host-visible upload buffer.
  gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
  gamma_ramp_pwl_current_frame_ = UINT32_MAX;
  // Try to create a device-local host-visible buffer first, to skip copying.
  constexpr uint32_t kGammaRampSize256EntryTable = sizeof(uint32_t) * 256;
  constexpr uint32_t kGammaRampSizePWL = sizeof(uint16_t) * 2 * 3 * 128;
  constexpr uint32_t kGammaRampSize = kGammaRampSize256EntryTable + kGammaRampSizePWL;
  VkBufferCreateInfo gamma_ramp_host_visible_buffer_create_info;
  gamma_ramp_host_visible_buffer_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  gamma_ramp_host_visible_buffer_create_info.pNext = nullptr;
  gamma_ramp_host_visible_buffer_create_info.flags = 0;
  gamma_ramp_host_visible_buffer_create_info.size = kGammaRampSize * kMaxFramesInFlight;
  gamma_ramp_host_visible_buffer_create_info.usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
  gamma_ramp_host_visible_buffer_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  gamma_ramp_host_visible_buffer_create_info.queueFamilyIndexCount = 0;
  gamma_ramp_host_visible_buffer_create_info.pQueueFamilyIndices = nullptr;
  if (dfn.vkCreateBuffer(device, &gamma_ramp_host_visible_buffer_create_info, nullptr,
                         &gamma_ramp_buffer_) == VK_SUCCESS) {
    bool use_gamma_ramp_host_visible_buffer = false;
    VkMemoryRequirements gamma_ramp_host_visible_buffer_memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, gamma_ramp_buffer_,
                                      &gamma_ramp_host_visible_buffer_memory_requirements);
    uint32_t gamma_ramp_host_visible_buffer_memory_types =
        gamma_ramp_host_visible_buffer_memory_requirements.memoryTypeBits &
        (vulkan_device->memory_types().device_local & vulkan_device->memory_types().host_visible);
    VkMemoryAllocateInfo gamma_ramp_host_visible_buffer_memory_allocate_info;
    // Prefer a host-uncached (because it's write-only) memory type, but try a
    // host-cached host-visible device-local one as well.
    if (rex::bit_scan_forward(
            gamma_ramp_host_visible_buffer_memory_types &
                ~vulkan_device->memory_types().host_cached,
            &(gamma_ramp_host_visible_buffer_memory_allocate_info.memoryTypeIndex)) ||
        rex::bit_scan_forward(
            gamma_ramp_host_visible_buffer_memory_types,
            &(gamma_ramp_host_visible_buffer_memory_allocate_info.memoryTypeIndex))) {
      VkMemoryAllocateInfo* gamma_ramp_host_visible_buffer_memory_allocate_info_last =
          &gamma_ramp_host_visible_buffer_memory_allocate_info;
      gamma_ramp_host_visible_buffer_memory_allocate_info.sType =
          VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      gamma_ramp_host_visible_buffer_memory_allocate_info.pNext = nullptr;
      gamma_ramp_host_visible_buffer_memory_allocate_info.allocationSize =
          gamma_ramp_host_visible_buffer_memory_requirements.size;
      VkMemoryDedicatedAllocateInfo gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info;
      if (vulkan_device->extensions().ext_1_1_KHR_dedicated_allocation) {
        gamma_ramp_host_visible_buffer_memory_allocate_info_last->pNext =
            &gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info;
        gamma_ramp_host_visible_buffer_memory_allocate_info_last =
            reinterpret_cast<VkMemoryAllocateInfo*>(
                &gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info);
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.sType =
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.pNext = nullptr;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.image = VK_NULL_HANDLE;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.buffer = gamma_ramp_buffer_;
      }
      if (dfn.vkAllocateMemory(device, &gamma_ramp_host_visible_buffer_memory_allocate_info,
                               nullptr, &gamma_ramp_buffer_memory_) == VK_SUCCESS) {
        if (dfn.vkBindBufferMemory(device, gamma_ramp_buffer_, gamma_ramp_buffer_memory_, 0) ==
            VK_SUCCESS) {
          if (dfn.vkMapMemory(device, gamma_ramp_buffer_memory_, 0, VK_WHOLE_SIZE, 0,
                              &gamma_ramp_upload_mapping_) == VK_SUCCESS) {
            use_gamma_ramp_host_visible_buffer = true;
            gamma_ramp_upload_memory_size_ =
                gamma_ramp_host_visible_buffer_memory_allocate_info.allocationSize;
            gamma_ramp_upload_memory_type_ =
                gamma_ramp_host_visible_buffer_memory_allocate_info.memoryTypeIndex;
          }
        }
        if (!use_gamma_ramp_host_visible_buffer) {
          dfn.vkFreeMemory(device, gamma_ramp_buffer_memory_, nullptr);
          gamma_ramp_buffer_memory_ = VK_NULL_HANDLE;
        }
      }
    }
    if (!use_gamma_ramp_host_visible_buffer) {
      dfn.vkDestroyBuffer(device, gamma_ramp_buffer_, nullptr);
      gamma_ramp_buffer_ = VK_NULL_HANDLE;
    }
  }
  if (gamma_ramp_buffer_ == VK_NULL_HANDLE) {
    // Create separate buffers for the shader and uploading.
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kGammaRampSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
            ui::vulkan::util::MemoryPurpose::kDeviceLocal, gamma_ramp_buffer_,
            gamma_ramp_buffer_memory_)) {
      REXGPU_ERROR("Failed to create the gamma ramp buffer");
      return false;
    }
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kGammaRampSize * kMaxFramesInFlight, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            ui::vulkan::util::MemoryPurpose::kUpload, gamma_ramp_upload_buffer_,
            gamma_ramp_upload_buffer_memory_, &gamma_ramp_upload_memory_type_,
            &gamma_ramp_upload_memory_size_)) {
      REXGPU_ERROR("Failed to create the gamma ramp upload buffer");
      return false;
    }
    if (dfn.vkMapMemory(device, gamma_ramp_upload_buffer_memory_, 0, VK_WHOLE_SIZE, 0,
                        &gamma_ramp_upload_mapping_) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to map the gamma ramp upload buffer");
      return false;
    }
  }

  // Gamma ramp buffer views.
  uint32_t gamma_ramp_frame_count =
      gamma_ramp_upload_buffer_ == VK_NULL_HANDLE ? kMaxFramesInFlight : 1;
  VkBufferViewCreateInfo gamma_ramp_buffer_view_create_info;
  gamma_ramp_buffer_view_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
  gamma_ramp_buffer_view_create_info.pNext = nullptr;
  gamma_ramp_buffer_view_create_info.flags = 0;
  gamma_ramp_buffer_view_create_info.buffer = gamma_ramp_buffer_;
  // 256-entry table.
  gamma_ramp_buffer_view_create_info.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  gamma_ramp_buffer_view_create_info.range = kGammaRampSize256EntryTable;
  for (uint32_t i = 0; i < gamma_ramp_frame_count; ++i) {
    gamma_ramp_buffer_view_create_info.offset = kGammaRampSize * i;
    if (dfn.vkCreateBufferView(device, &gamma_ramp_buffer_view_create_info, nullptr,
                               &gamma_ramp_buffer_views_[i * 2]) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to create a 256-entry table gamma ramp buffer view");
      return false;
    }
  }
  // Piecewise linear.
  gamma_ramp_buffer_view_create_info.format = VK_FORMAT_R16G16_UINT;
  gamma_ramp_buffer_view_create_info.range = kGammaRampSizePWL;
  for (uint32_t i = 0; i < gamma_ramp_frame_count; ++i) {
    gamma_ramp_buffer_view_create_info.offset = kGammaRampSize * i + kGammaRampSize256EntryTable;
    if (dfn.vkCreateBufferView(device, &gamma_ramp_buffer_view_create_info, nullptr,
                               &gamma_ramp_buffer_views_[i * 2 + 1]) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to create a PWL gamma ramp buffer view");
      return false;
    }
  }

  // Swap descriptor set layouts.
  VkDescriptorSetLayoutBinding swap_descriptor_set_layout_binding;
  swap_descriptor_set_layout_binding.binding = 0;
  swap_descriptor_set_layout_binding.descriptorCount = 1;
  swap_descriptor_set_layout_binding.stageFlags =
      VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  swap_descriptor_set_layout_binding.pImmutableSamplers = nullptr;
  VkDescriptorSetLayoutCreateInfo swap_descriptor_set_layout_create_info;
  swap_descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  swap_descriptor_set_layout_create_info.pNext = nullptr;
  swap_descriptor_set_layout_create_info.flags = 0;
  swap_descriptor_set_layout_create_info.bindingCount = 1;
  swap_descriptor_set_layout_create_info.pBindings = &swap_descriptor_set_layout_binding;
  swap_descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  if (dfn.vkCreateDescriptorSetLayout(device, &swap_descriptor_set_layout_create_info, nullptr,
                                      &swap_descriptor_set_layout_sampled_image_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create the presentation sampled image descriptor set "
        "layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  if (dfn.vkCreateDescriptorSetLayout(device, &swap_descriptor_set_layout_create_info, nullptr,
                                      &swap_descriptor_set_layout_uniform_texel_buffer_) !=
      VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create the presentation uniform texel buffer descriptor set "
        "layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  swap_descriptor_set_layout_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  if (dfn.vkCreateDescriptorSetLayout(device, &swap_descriptor_set_layout_create_info, nullptr,
                                      &swap_descriptor_set_layout_combined_image_sampler_) !=
      VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create the presentation combined image sampler descriptor "
        "set layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  if (dfn.vkCreateDescriptorSetLayout(device, &swap_descriptor_set_layout_create_info, nullptr,
                                      &swap_descriptor_set_layout_storage_image_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create the presentation storage image descriptor set "
        "layout");
    return false;
  }

  // Swap descriptor pool.
  std::array<VkDescriptorPoolSize, 4> swap_descriptor_pool_sizes;
  VkDescriptorPoolCreateInfo swap_descriptor_pool_create_info;
  swap_descriptor_pool_create_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  swap_descriptor_pool_create_info.pNext = nullptr;
  swap_descriptor_pool_create_info.flags = 0;
  swap_descriptor_pool_create_info.maxSets = 0;
  swap_descriptor_pool_create_info.poolSizeCount = 0;
  swap_descriptor_pool_create_info.pPoolSizes = swap_descriptor_pool_sizes.data();
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_sampled_image =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info.poolSizeCount++];
    swap_descriptor_pool_size_sampled_image.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    // Source images.
    swap_descriptor_pool_size_sampled_image.descriptorCount = kMaxFramesInFlight;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight;
  }
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_combined_image_sampler =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info.poolSizeCount++];
    swap_descriptor_pool_size_combined_image_sampler.type =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    swap_descriptor_pool_size_combined_image_sampler.descriptorCount = kMaxFramesInFlight;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight;
  }
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_storage_image =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info.poolSizeCount++];
    swap_descriptor_pool_size_storage_image.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    swap_descriptor_pool_size_storage_image.descriptorCount = kMaxFramesInFlight * 2;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight * 2;
  }
  // 256-entry table and PWL gamma ramps. If the gamma ramp buffer is
  // host-visible, for multiple frames.
  uint32_t gamma_ramp_buffer_view_count = 2 * gamma_ramp_frame_count;
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_uniform_texel_buffer =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info.poolSizeCount++];
    swap_descriptor_pool_size_uniform_texel_buffer.type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    swap_descriptor_pool_size_uniform_texel_buffer.descriptorCount = gamma_ramp_buffer_view_count;
    swap_descriptor_pool_create_info.maxSets += gamma_ramp_buffer_view_count;
  }
  if (dfn.vkCreateDescriptorPool(device, &swap_descriptor_pool_create_info, nullptr,
                                 &swap_descriptor_pool_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the presentation descriptor pool");
    return false;
  }

  // Swap descriptor set allocation.
  VkDescriptorSetAllocateInfo swap_descriptor_set_allocate_info;
  swap_descriptor_set_allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  swap_descriptor_set_allocate_info.pNext = nullptr;
  swap_descriptor_set_allocate_info.descriptorPool = swap_descriptor_pool_;
  swap_descriptor_set_allocate_info.descriptorSetCount = 1;
  swap_descriptor_set_allocate_info.pSetLayouts = &swap_descriptor_set_layout_uniform_texel_buffer_;
  for (uint32_t i = 0; i < gamma_ramp_buffer_view_count; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_gamma_ramp_[i]) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to allocate the gamma ramp descriptor sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts = &swap_descriptor_set_layout_sampled_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_source_[i]) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to allocate the presentation source image descriptor sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_combined_image_sampler_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_fxaa_source_[i]) != VK_SUCCESS) {
      REXGPU_ERROR(
          "Failed to allocate the presentation FXAA source image descriptor "
          "sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts = &swap_descriptor_set_layout_storage_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_destination_storage_[i]) != VK_SUCCESS) {
      REXGPU_ERROR(
          "Failed to allocate the presentation destination storage image "
          "descriptor sets");
      return false;
    }
  }
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_fxaa_destination_storage_[i]) !=
        VK_SUCCESS) {
      REXGPU_ERROR(
          "Failed to allocate the presentation FXAA destination storage image "
          "descriptor sets");
      return false;
    }
  }

  // Gamma ramp descriptor sets.
  VkWriteDescriptorSet gamma_ramp_write_descriptor_set;
  gamma_ramp_write_descriptor_set.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  gamma_ramp_write_descriptor_set.pNext = nullptr;
  gamma_ramp_write_descriptor_set.dstBinding = 0;
  gamma_ramp_write_descriptor_set.dstArrayElement = 0;
  gamma_ramp_write_descriptor_set.descriptorCount = 1;
  gamma_ramp_write_descriptor_set.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  gamma_ramp_write_descriptor_set.pImageInfo = nullptr;
  gamma_ramp_write_descriptor_set.pBufferInfo = nullptr;
  for (uint32_t i = 0; i < gamma_ramp_buffer_view_count; ++i) {
    gamma_ramp_write_descriptor_set.dstSet = swap_descriptors_gamma_ramp_[i];
    gamma_ramp_write_descriptor_set.pTexelBufferView = &gamma_ramp_buffer_views_[i];
    dfn.vkUpdateDescriptorSets(device, 1, &gamma_ramp_write_descriptor_set, 0, nullptr);
  }

  // Linear sampler for FXAA.
  VkSamplerCreateInfo swap_sampler_create_info;
  swap_sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  swap_sampler_create_info.pNext = nullptr;
  swap_sampler_create_info.flags = 0;
  swap_sampler_create_info.magFilter = VK_FILTER_LINEAR;
  swap_sampler_create_info.minFilter = VK_FILTER_LINEAR;
  swap_sampler_create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  swap_sampler_create_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  swap_sampler_create_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  swap_sampler_create_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  swap_sampler_create_info.mipLodBias = 0.0f;
  swap_sampler_create_info.anisotropyEnable = VK_FALSE;
  swap_sampler_create_info.maxAnisotropy = 1.0f;
  swap_sampler_create_info.compareEnable = VK_FALSE;
  swap_sampler_create_info.compareOp = VK_COMPARE_OP_NEVER;
  swap_sampler_create_info.minLod = 0.0f;
  swap_sampler_create_info.maxLod = 0.0f;
  swap_sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
  swap_sampler_create_info.unnormalizedCoordinates = VK_FALSE;
  if (dfn.vkCreateSampler(device, &swap_sampler_create_info, nullptr,
                          &swap_sampler_linear_clamp_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the presentation FXAA sampler");
    return false;
  }

  // Gamma ramp application pipeline layout.
  std::array<VkDescriptorSetLayout, kSwapApplyGammaDescriptorSetCount>
      swap_apply_gamma_descriptor_set_layouts{};
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetRamp] =
      swap_descriptor_set_layout_uniform_texel_buffer_;
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetSource] =
      swap_descriptor_set_layout_sampled_image_;
  VkPipelineLayoutCreateInfo swap_apply_gamma_pipeline_layout_create_info;
  swap_apply_gamma_pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  swap_apply_gamma_pipeline_layout_create_info.pNext = nullptr;
  swap_apply_gamma_pipeline_layout_create_info.flags = 0;
  swap_apply_gamma_pipeline_layout_create_info.setLayoutCount =
      uint32_t(swap_apply_gamma_descriptor_set_layouts.size());
  swap_apply_gamma_pipeline_layout_create_info.pSetLayouts =
      swap_apply_gamma_descriptor_set_layouts.data();
  swap_apply_gamma_pipeline_layout_create_info.pushConstantRangeCount = 0;
  swap_apply_gamma_pipeline_layout_create_info.pPushConstantRanges = nullptr;
  if (dfn.vkCreatePipelineLayout(device, &swap_apply_gamma_pipeline_layout_create_info, nullptr,
                                 &swap_apply_gamma_pipeline_layout_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the gamma ramp application pipeline layout");
    return false;
  }

  // Gamma ramp application compute pipeline layout.
  std::array<VkDescriptorSetLayout, kSwapApplyGammaComputeDescriptorSetCount>
      swap_apply_gamma_compute_descriptor_set_layouts{};
  swap_apply_gamma_compute_descriptor_set_layouts[kSwapApplyGammaComputeDescriptorSetRamp] =
      swap_descriptor_set_layout_uniform_texel_buffer_;
  swap_apply_gamma_compute_descriptor_set_layouts[kSwapApplyGammaComputeDescriptorSetSource] =
      swap_descriptor_set_layout_sampled_image_;
  swap_apply_gamma_compute_descriptor_set_layouts[kSwapApplyGammaComputeDescriptorSetDestination] =
      swap_descriptor_set_layout_storage_image_;
  VkPushConstantRange swap_apply_gamma_compute_push_constant_range;
  swap_apply_gamma_compute_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  swap_apply_gamma_compute_push_constant_range.offset = 0;
  swap_apply_gamma_compute_push_constant_range.size = sizeof(SwapApplyGammaConstants);
  swap_apply_gamma_pipeline_layout_create_info.setLayoutCount =
      uint32_t(swap_apply_gamma_compute_descriptor_set_layouts.size());
  swap_apply_gamma_pipeline_layout_create_info.pSetLayouts =
      swap_apply_gamma_compute_descriptor_set_layouts.data();
  swap_apply_gamma_pipeline_layout_create_info.pushConstantRangeCount = 1;
  swap_apply_gamma_pipeline_layout_create_info.pPushConstantRanges =
      &swap_apply_gamma_compute_push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &swap_apply_gamma_pipeline_layout_create_info, nullptr,
                                 &swap_apply_gamma_compute_pipeline_layout_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the gamma ramp application compute pipeline layout");
    return false;
  }

  // FXAA compute pipeline layout.
  std::array<VkDescriptorSetLayout, kSwapFxaaDescriptorSetCount> swap_fxaa_descriptor_set_layouts{};
  swap_fxaa_descriptor_set_layouts[kSwapFxaaDescriptorSetSource] =
      swap_descriptor_set_layout_combined_image_sampler_;
  swap_fxaa_descriptor_set_layouts[kSwapFxaaDescriptorSetDestination] =
      swap_descriptor_set_layout_storage_image_;
  VkPushConstantRange swap_fxaa_push_constant_range;
  swap_fxaa_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  swap_fxaa_push_constant_range.offset = 0;
  swap_fxaa_push_constant_range.size = sizeof(SwapFxaaConstants);
  swap_apply_gamma_pipeline_layout_create_info.setLayoutCount =
      uint32_t(swap_fxaa_descriptor_set_layouts.size());
  swap_apply_gamma_pipeline_layout_create_info.pSetLayouts =
      swap_fxaa_descriptor_set_layouts.data();
  swap_apply_gamma_pipeline_layout_create_info.pushConstantRangeCount = 1;
  swap_apply_gamma_pipeline_layout_create_info.pPushConstantRanges = &swap_fxaa_push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &swap_apply_gamma_pipeline_layout_create_info, nullptr,
                                 &swap_fxaa_pipeline_layout_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the FXAA compute pipeline layout");
    return false;
  }

  // Gamma application render pass. Doesn't make assumptions about outer usage
  // (explicit barriers must be used instead) for simplicity of use in different
  // scenarios with different pipelines.
  VkAttachmentDescription swap_apply_gamma_render_pass_attachment;
  swap_apply_gamma_render_pass_attachment.flags = 0;
  swap_apply_gamma_render_pass_attachment.format = ui::vulkan::VulkanPresenter::kGuestOutputFormat;
  swap_apply_gamma_render_pass_attachment.samples = VK_SAMPLE_COUNT_1_BIT;
  swap_apply_gamma_render_pass_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  swap_apply_gamma_render_pass_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  swap_apply_gamma_render_pass_attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  swap_apply_gamma_render_pass_attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  swap_apply_gamma_render_pass_attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  swap_apply_gamma_render_pass_attachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  VkAttachmentReference swap_apply_gamma_render_pass_color_attachment;
  swap_apply_gamma_render_pass_color_attachment.attachment = 0;
  swap_apply_gamma_render_pass_color_attachment.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  VkSubpassDescription swap_apply_gamma_render_pass_subpass = {};
  swap_apply_gamma_render_pass_subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  swap_apply_gamma_render_pass_subpass.colorAttachmentCount = 1;
  swap_apply_gamma_render_pass_subpass.pColorAttachments =
      &swap_apply_gamma_render_pass_color_attachment;
  VkSubpassDependency swap_apply_gamma_render_pass_dependencies[2];
  for (uint32_t i = 0; i < 2; ++i) {
    VkSubpassDependency& swap_apply_gamma_render_pass_dependency =
        swap_apply_gamma_render_pass_dependencies[i];
    swap_apply_gamma_render_pass_dependency.srcSubpass = i ? 0 : VK_SUBPASS_EXTERNAL;
    swap_apply_gamma_render_pass_dependency.dstSubpass = i ? VK_SUBPASS_EXTERNAL : 0;
    swap_apply_gamma_render_pass_dependency.srcStageMask =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    swap_apply_gamma_render_pass_dependency.dstStageMask =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    swap_apply_gamma_render_pass_dependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    swap_apply_gamma_render_pass_dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    swap_apply_gamma_render_pass_dependency.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
  }
  VkRenderPassCreateInfo swap_apply_gamma_render_pass_create_info;
  swap_apply_gamma_render_pass_create_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  swap_apply_gamma_render_pass_create_info.pNext = nullptr;
  swap_apply_gamma_render_pass_create_info.flags = 0;
  swap_apply_gamma_render_pass_create_info.attachmentCount = 1;
  swap_apply_gamma_render_pass_create_info.pAttachments = &swap_apply_gamma_render_pass_attachment;
  swap_apply_gamma_render_pass_create_info.subpassCount = 1;
  swap_apply_gamma_render_pass_create_info.pSubpasses = &swap_apply_gamma_render_pass_subpass;
  swap_apply_gamma_render_pass_create_info.dependencyCount =
      uint32_t(rex::countof(swap_apply_gamma_render_pass_dependencies));
  swap_apply_gamma_render_pass_create_info.pDependencies =
      swap_apply_gamma_render_pass_dependencies;
  if (dfn.vkCreateRenderPass(device, &swap_apply_gamma_render_pass_create_info, nullptr,
                             &swap_apply_gamma_render_pass_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the gamma ramp application render pass");
    return false;
  }

  // Gamma ramp application pipeline.
  // Using a graphics pipeline, not a compute one, because storage image support
  // is optional for VK_FORMAT_A2B10G10R10_UNORM_PACK32.

  enum SwapApplyGammaPixelShader {
    kSwapApplyGammaPixelShader256EntryTable,
    kSwapApplyGammaPixelShaderPWL,
    kSwapApplyGammaPixelShader256EntryTableFxaaLuma,
    kSwapApplyGammaPixelShaderPWLFxaaLuma,

    kSwapApplyGammaPixelShaderCount,
  };
  std::array<VkShaderModule, kSwapApplyGammaPixelShaderCount> swap_apply_gamma_pixel_shaders{};
  bool swap_apply_gamma_pixel_shaders_created =
      (swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShader256EntryTable] =
           ui::vulkan::util::CreateShaderModule(vulkan_device, shaders::apply_gamma_table_ps,
                                                sizeof(shaders::apply_gamma_table_ps))) !=
          VK_NULL_HANDLE &&
      (swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShaderPWL] =
           ui::vulkan::util::CreateShaderModule(vulkan_device, shaders::apply_gamma_pwl_ps,
                                                sizeof(shaders::apply_gamma_pwl_ps))) !=
          VK_NULL_HANDLE &&
      (swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShader256EntryTableFxaaLuma] =
           ui::vulkan::util::CreateShaderModule(
               vulkan_device, shaders::apply_gamma_table_fxaa_luma_ps,
               sizeof(shaders::apply_gamma_table_fxaa_luma_ps))) != VK_NULL_HANDLE &&
      (swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShaderPWLFxaaLuma] =
           ui::vulkan::util::CreateShaderModule(
               vulkan_device, shaders::apply_gamma_pwl_fxaa_luma_ps,
               sizeof(shaders::apply_gamma_pwl_fxaa_luma_ps))) != VK_NULL_HANDLE;
  if (!swap_apply_gamma_pixel_shaders_created) {
    REXGPU_ERROR("Failed to create the gamma ramp application pixel shader modules");
    for (VkShaderModule swap_apply_gamma_pixel_shader : swap_apply_gamma_pixel_shaders) {
      if (swap_apply_gamma_pixel_shader != VK_NULL_HANDLE) {
        dfn.vkDestroyShaderModule(device, swap_apply_gamma_pixel_shader, nullptr);
      }
    }
    return false;
  }

  VkPipelineShaderStageCreateInfo swap_apply_gamma_pipeline_stages[2];
  swap_apply_gamma_pipeline_stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  swap_apply_gamma_pipeline_stages[0].pNext = nullptr;
  swap_apply_gamma_pipeline_stages[0].flags = 0;
  swap_apply_gamma_pipeline_stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  swap_apply_gamma_pipeline_stages[0].module = ui::vulkan::util::CreateShaderModule(
      vulkan_device, shaders::fullscreen_cw_vs, sizeof(shaders::fullscreen_cw_vs));
  if (swap_apply_gamma_pipeline_stages[0].module == VK_NULL_HANDLE) {
    REXGPU_ERROR("Failed to create the gamma ramp application vertex shader module");
    for (VkShaderModule swap_apply_gamma_pixel_shader : swap_apply_gamma_pixel_shaders) {
      assert_true(swap_apply_gamma_pixel_shader != VK_NULL_HANDLE);
      dfn.vkDestroyShaderModule(device, swap_apply_gamma_pixel_shader, nullptr);
    }
    return false;
  }
  swap_apply_gamma_pipeline_stages[0].pName = "main";
  swap_apply_gamma_pipeline_stages[0].pSpecializationInfo = nullptr;
  swap_apply_gamma_pipeline_stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  swap_apply_gamma_pipeline_stages[1].pNext = nullptr;
  swap_apply_gamma_pipeline_stages[1].flags = 0;
  swap_apply_gamma_pipeline_stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  // The fragment shader module will be specified later.
  swap_apply_gamma_pipeline_stages[1].pName = "main";
  swap_apply_gamma_pipeline_stages[1].pSpecializationInfo = nullptr;

  VkPipelineVertexInputStateCreateInfo swap_apply_gamma_pipeline_vertex_input_state = {};
  swap_apply_gamma_pipeline_vertex_input_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

  VkPipelineInputAssemblyStateCreateInfo swap_apply_gamma_pipeline_input_assembly_state;
  swap_apply_gamma_pipeline_input_assembly_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  swap_apply_gamma_pipeline_input_assembly_state.pNext = nullptr;
  swap_apply_gamma_pipeline_input_assembly_state.flags = 0;
  swap_apply_gamma_pipeline_input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  swap_apply_gamma_pipeline_input_assembly_state.primitiveRestartEnable = VK_FALSE;

  VkPipelineViewportStateCreateInfo swap_apply_gamma_pipeline_viewport_state;
  swap_apply_gamma_pipeline_viewport_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  swap_apply_gamma_pipeline_viewport_state.pNext = nullptr;
  swap_apply_gamma_pipeline_viewport_state.flags = 0;
  swap_apply_gamma_pipeline_viewport_state.viewportCount = 1;
  swap_apply_gamma_pipeline_viewport_state.pViewports = nullptr;
  swap_apply_gamma_pipeline_viewport_state.scissorCount = 1;
  swap_apply_gamma_pipeline_viewport_state.pScissors = nullptr;

  VkPipelineRasterizationStateCreateInfo swap_apply_gamma_pipeline_rasterization_state = {};
  swap_apply_gamma_pipeline_rasterization_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  swap_apply_gamma_pipeline_rasterization_state.polygonMode = VK_POLYGON_MODE_FILL;
  swap_apply_gamma_pipeline_rasterization_state.cullMode = VK_CULL_MODE_NONE;
  swap_apply_gamma_pipeline_rasterization_state.frontFace = VK_FRONT_FACE_CLOCKWISE;
  swap_apply_gamma_pipeline_rasterization_state.lineWidth = 1.0f;

  VkPipelineMultisampleStateCreateInfo swap_apply_gamma_pipeline_multisample_state = {};
  swap_apply_gamma_pipeline_multisample_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  swap_apply_gamma_pipeline_multisample_state.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

  VkPipelineColorBlendAttachmentState swap_apply_gamma_pipeline_color_blend_attachment_state = {};
  swap_apply_gamma_pipeline_color_blend_attachment_state.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
      VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo swap_apply_gamma_pipeline_color_blend_state = {};
  swap_apply_gamma_pipeline_color_blend_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  swap_apply_gamma_pipeline_color_blend_state.attachmentCount = 1;
  swap_apply_gamma_pipeline_color_blend_state.pAttachments =
      &swap_apply_gamma_pipeline_color_blend_attachment_state;

  static const VkDynamicState kSwapApplyGammaPipelineDynamicStates[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
  };
  VkPipelineDynamicStateCreateInfo swap_apply_gamma_pipeline_dynamic_state;
  swap_apply_gamma_pipeline_dynamic_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  swap_apply_gamma_pipeline_dynamic_state.pNext = nullptr;
  swap_apply_gamma_pipeline_dynamic_state.flags = 0;
  swap_apply_gamma_pipeline_dynamic_state.dynamicStateCount =
      uint32_t(rex::countof(kSwapApplyGammaPipelineDynamicStates));
  swap_apply_gamma_pipeline_dynamic_state.pDynamicStates = kSwapApplyGammaPipelineDynamicStates;

  VkGraphicsPipelineCreateInfo swap_apply_gamma_pipeline_create_info;
  swap_apply_gamma_pipeline_create_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  swap_apply_gamma_pipeline_create_info.pNext = nullptr;
  swap_apply_gamma_pipeline_create_info.flags = 0;
  swap_apply_gamma_pipeline_create_info.stageCount =
      uint32_t(rex::countof(swap_apply_gamma_pipeline_stages));
  swap_apply_gamma_pipeline_create_info.pStages = swap_apply_gamma_pipeline_stages;
  swap_apply_gamma_pipeline_create_info.pVertexInputState =
      &swap_apply_gamma_pipeline_vertex_input_state;
  swap_apply_gamma_pipeline_create_info.pInputAssemblyState =
      &swap_apply_gamma_pipeline_input_assembly_state;
  swap_apply_gamma_pipeline_create_info.pTessellationState = nullptr;
  swap_apply_gamma_pipeline_create_info.pViewportState = &swap_apply_gamma_pipeline_viewport_state;
  swap_apply_gamma_pipeline_create_info.pRasterizationState =
      &swap_apply_gamma_pipeline_rasterization_state;
  swap_apply_gamma_pipeline_create_info.pMultisampleState =
      &swap_apply_gamma_pipeline_multisample_state;
  swap_apply_gamma_pipeline_create_info.pDepthStencilState = nullptr;
  swap_apply_gamma_pipeline_create_info.pColorBlendState =
      &swap_apply_gamma_pipeline_color_blend_state;
  swap_apply_gamma_pipeline_create_info.pDynamicState = &swap_apply_gamma_pipeline_dynamic_state;
  swap_apply_gamma_pipeline_create_info.layout = swap_apply_gamma_pipeline_layout_;
  swap_apply_gamma_pipeline_create_info.renderPass = swap_apply_gamma_render_pass_;
  swap_apply_gamma_pipeline_create_info.subpass = 0;
  swap_apply_gamma_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
  swap_apply_gamma_pipeline_create_info.basePipelineIndex = -1;
  std::array<VkShaderModule, 4> swap_apply_gamma_pipeline_pixel_shaders = {
      swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShader256EntryTable],
      swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShaderPWL],
      swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShader256EntryTableFxaaLuma],
      swap_apply_gamma_pixel_shaders[kSwapApplyGammaPixelShaderPWLFxaaLuma],
  };
  std::array<VkPipeline*, 4> swap_apply_gamma_pipelines = {
      &swap_apply_gamma_256_entry_table_pipeline_,
      &swap_apply_gamma_pwl_pipeline_,
      &swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_,
      &swap_apply_gamma_pwl_fxaa_luma_pipeline_,
  };
  std::array<VkResult, 4> swap_apply_gamma_pipeline_create_results;
  for (size_t i = 0; i < swap_apply_gamma_pipelines.size(); ++i) {
    swap_apply_gamma_pipeline_stages[1].module = swap_apply_gamma_pipeline_pixel_shaders[i];
    swap_apply_gamma_pipeline_create_results[i] = dfn.vkCreateGraphicsPipelines(
        device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info, nullptr,
        swap_apply_gamma_pipelines[i]);
  }
  if (!vulkan_device->properties().imageViewFormatSwizzle) {
    auto create_rb_swap_pipeline = [&](const char* source, VkPipeline& pipeline_out,
                                       const char* pipeline_name) {
      std::vector<uint32_t> pixel_spirv;
      std::string compile_error;
      if (!CompileGlslToSpirv(VK_SHADER_STAGE_FRAGMENT_BIT, source, pixel_spirv, compile_error)) {
        REXGPU_WARN("Failed to compile {} shader to SPIR-V: {}", pipeline_name, compile_error);
        return;
      }
      VkShaderModule pixel_shader_module = ui::vulkan::util::CreateShaderModule(
          vulkan_device, pixel_spirv.data(), sizeof(uint32_t) * pixel_spirv.size());
      if (pixel_shader_module == VK_NULL_HANDLE) {
        REXGPU_WARN("Failed to create {} shader module", pipeline_name);
        return;
      }
      swap_apply_gamma_pipeline_stages[1].module = pixel_shader_module;
      if (dfn.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
                                        &swap_apply_gamma_pipeline_create_info, nullptr,
                                        &pipeline_out) != VK_SUCCESS) {
        REXGPU_WARN("Failed to create {} pipeline", pipeline_name);
        pipeline_out = VK_NULL_HANDLE;
      }
      dfn.vkDestroyShaderModule(device, pixel_shader_module, nullptr);
    };
    create_rb_swap_pipeline(GetSwapApplyGammaTablePixelRbSwapSource(),
                            swap_apply_gamma_256_entry_table_rb_swap_pipeline_,
                            "swap gamma table red/blue fallback");
    create_rb_swap_pipeline(GetSwapApplyGammaPwlPixelRbSwapSource(),
                            swap_apply_gamma_pwl_rb_swap_pipeline_,
                            "swap gamma PWL red/blue fallback");
  }
  dfn.vkDestroyShaderModule(device, swap_apply_gamma_pipeline_stages[0].module, nullptr);
  for (VkShaderModule swap_apply_gamma_pixel_shader : swap_apply_gamma_pixel_shaders) {
    assert_true(swap_apply_gamma_pixel_shader != VK_NULL_HANDLE);
    dfn.vkDestroyShaderModule(device, swap_apply_gamma_pixel_shader, nullptr);
  }
  if (std::any_of(swap_apply_gamma_pipeline_create_results.begin(),
                  swap_apply_gamma_pipeline_create_results.end(),
                  [](VkResult result) { return result != VK_SUCCESS; })) {
    REXGPU_ERROR("Failed to create the gamma ramp application pipelines");
    return false;
  }

  // Gamma ramp application compute pipelines.
  swap_apply_gamma_compute_256_entry_table_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      vulkan_device, swap_apply_gamma_compute_pipeline_layout_, shaders::apply_gamma_table_cs,
      sizeof(shaders::apply_gamma_table_cs));
  if (swap_apply_gamma_compute_256_entry_table_pipeline_ == VK_NULL_HANDLE) {
    REXGPU_WARN(
        "Failed to create the 256-entry table gamma ramp application compute "
        "pipeline, keeping graphics fallback");
  }
  swap_apply_gamma_compute_256_entry_table_fxaa_luma_pipeline_ =
      ui::vulkan::util::CreateComputePipeline(
          vulkan_device, swap_apply_gamma_compute_pipeline_layout_,
          shaders::apply_gamma_table_fxaa_luma_cs, sizeof(shaders::apply_gamma_table_fxaa_luma_cs));
  if (swap_apply_gamma_compute_256_entry_table_fxaa_luma_pipeline_ == VK_NULL_HANDLE) {
    REXGPU_WARN(
        "Failed to create the 256-entry table gamma ramp application compute "
        "pipeline with luma output");
  }
  swap_apply_gamma_compute_pwl_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      vulkan_device, swap_apply_gamma_compute_pipeline_layout_, shaders::apply_gamma_pwl_cs,
      sizeof(shaders::apply_gamma_pwl_cs));
  if (swap_apply_gamma_compute_pwl_pipeline_ == VK_NULL_HANDLE) {
    REXGPU_WARN("Failed to create the PWL gamma ramp application compute pipeline");
  }
  swap_apply_gamma_compute_pwl_fxaa_luma_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      vulkan_device, swap_apply_gamma_compute_pipeline_layout_,
      shaders::apply_gamma_pwl_fxaa_luma_cs, sizeof(shaders::apply_gamma_pwl_fxaa_luma_cs));
  if (swap_apply_gamma_compute_pwl_fxaa_luma_pipeline_ == VK_NULL_HANDLE) {
    REXGPU_WARN(
        "Failed to create the PWL gamma ramp application compute pipeline with "
        "luma output");
  }
  if (!vulkan_device->properties().imageViewFormatSwizzle) {
    auto create_rb_swap_compute_pipeline = [&](const char* source, VkPipeline& pipeline_out,
                                               const char* pipeline_name) {
      std::vector<uint32_t> compute_spirv;
      std::string compile_error;
      if (!CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, source, compute_spirv, compile_error)) {
        REXGPU_WARN("Failed to compile {} shader to SPIR-V: {}", pipeline_name, compile_error);
        return;
      }
      pipeline_out = ui::vulkan::util::CreateComputePipeline(
          vulkan_device, swap_apply_gamma_compute_pipeline_layout_, compute_spirv.data(),
          sizeof(uint32_t) * compute_spirv.size());
      if (pipeline_out == VK_NULL_HANDLE) {
        REXGPU_WARN("Failed to create {} pipeline", pipeline_name);
      }
    };
    create_rb_swap_compute_pipeline(GetSwapApplyGammaTableComputeRbSwapSource(),
                                    swap_apply_gamma_compute_256_entry_table_rb_swap_pipeline_,
                                    "swap gamma table compute red/blue fallback");
    create_rb_swap_compute_pipeline(GetSwapApplyGammaPwlComputeRbSwapSource(),
                                    swap_apply_gamma_compute_pwl_rb_swap_pipeline_,
                                    "swap gamma PWL compute red/blue fallback");
    create_rb_swap_compute_pipeline(
        GetSwapApplyGammaTableFxaaLumaComputeRbSwapSource(),
        swap_apply_gamma_compute_256_entry_table_fxaa_luma_rb_swap_pipeline_,
        "swap gamma table FXAA-luma compute red/blue fallback");
    create_rb_swap_compute_pipeline(GetSwapApplyGammaPwlFxaaLumaComputeRbSwapSource(),
                                    swap_apply_gamma_compute_pwl_fxaa_luma_rb_swap_pipeline_,
                                    "swap gamma PWL FXAA-luma compute red/blue fallback");
  }

  // FXAA compute pipelines, compiled to SPIR-V at runtime.
  std::vector<uint32_t> swap_fxaa_spirv;
  std::string swap_fxaa_compile_error;
  if (!CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, GetSwapFxaaComputeSource(false),
                          swap_fxaa_spirv, swap_fxaa_compile_error)) {
    REXGPU_WARN("Failed to compile FXAA compute shader to SPIR-V: {}", swap_fxaa_compile_error);
  } else {
    swap_fxaa_pipeline_ = ui::vulkan::util::CreateComputePipeline(
        vulkan_device, swap_fxaa_pipeline_layout_, swap_fxaa_spirv.data(),
        sizeof(uint32_t) * swap_fxaa_spirv.size());
    if (swap_fxaa_pipeline_ == VK_NULL_HANDLE) {
      REXGPU_WARN("Failed to create the FXAA compute pipeline");
    }
  }

  std::vector<uint32_t> swap_fxaa_extreme_spirv;
  std::string swap_fxaa_extreme_compile_error;
  if (!CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, GetSwapFxaaComputeSource(true),
                          swap_fxaa_extreme_spirv, swap_fxaa_extreme_compile_error)) {
    REXGPU_WARN("Failed to compile extreme FXAA compute shader to SPIR-V: {}",
                swap_fxaa_extreme_compile_error);
  } else {
    swap_fxaa_extreme_pipeline_ = ui::vulkan::util::CreateComputePipeline(
        vulkan_device, swap_fxaa_pipeline_layout_, swap_fxaa_extreme_spirv.data(),
        sizeof(uint32_t) * swap_fxaa_extreme_spirv.size());
    if (swap_fxaa_extreme_pipeline_ == VK_NULL_HANDLE) {
      REXGPU_WARN("Failed to create the extreme-quality FXAA compute pipeline");
    }
  }

  VkPipelineLayoutCreateInfo resolve_downscale_layout_create_info = {};
  resolve_downscale_layout_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  VkDescriptorSetLayout resolve_downscale_set_layout =
      descriptor_set_layouts_single_transient_[size_t(
          SingleTransientDescriptorLayout::kStorageBufferPairCompute)];
  resolve_downscale_layout_create_info.setLayoutCount = 1;
  resolve_downscale_layout_create_info.pSetLayouts = &resolve_downscale_set_layout;
  VkPushConstantRange resolve_downscale_push_constant_range = {};
  resolve_downscale_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  resolve_downscale_push_constant_range.offset = 0;
  resolve_downscale_push_constant_range.size = sizeof(ResolveDownscaleConstants);
  resolve_downscale_layout_create_info.pushConstantRangeCount = 1;
  resolve_downscale_layout_create_info.pPushConstantRanges = &resolve_downscale_push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &resolve_downscale_layout_create_info, nullptr,
                                 &resolve_downscale_pipeline_layout_) == VK_SUCCESS) {
    resolve_downscale_pipeline_ = ui::vulkan::util::CreateComputePipeline(
        vulkan_device, resolve_downscale_pipeline_layout_, shaders::resolve_downscale_cs,
        sizeof(shaders::resolve_downscale_cs));
    if (resolve_downscale_pipeline_ == VK_NULL_HANDLE) {
      REXGPU_WARN("Failed to create Vulkan resolve-downscale readback pipeline");
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                             resolve_downscale_pipeline_layout_);
    }
  } else {
    REXGPU_WARN("Failed to create Vulkan resolve-downscale pipeline layout");
  }

  occlusion_query_resources_available_ = InitializeOcclusionQueryResources();

  // Frame timestamps for the performance CSV; without them
  // guest_frame_gpu_time_ns stays zero as before.
  if (GetVulkanDevice()->properties().timestampPeriod > 0.0f) {
    VkQueryPoolCreateInfo frame_timing_pool_info = {};
    frame_timing_pool_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    frame_timing_pool_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    frame_timing_pool_info.queryCount = kMaxFramesInFlight * kFrameTimingQueriesPerFrame;
    if (dfn.vkCreateQueryPool(device, &frame_timing_pool_info, nullptr,
                              &frame_timing_query_pool_) != VK_SUCCESS) {
      frame_timing_query_pool_ = VK_NULL_HANDLE;
      REXGPU_WARN("VulkanCommandProcessor: no timestamp query pool, frame GPU time stays zero");
    }
  }

  // Just not to expose uninitialized memory.
  std::memset(&system_constants_, 0, sizeof(system_constants_));
  system_constants_memo_valid_ = false;

  StartSubmissionWorker();
#if defined(REXGLUE_ENABLE_CS_PROBES)
  if (REXCVAR_GET(gpu_async_fence_probe) && !StartCompletionWorker()) return false;
#endif

  return true;
}

bool VulkanCommandProcessor::CreateScaledComponents(uint32_t draw_resolution_scale_x,
                                                    uint32_t draw_resolution_scale_y) {
  const uint32_t shared_memory_binding_count =
      UINT32_C(1) << SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
          GetVulkanDevice()->properties().maxStorageBufferRange);

  // Requires the transient descriptor set layouts.
  render_target_cache_ = std::make_unique<VulkanRenderTargetCache>(
      *register_file_, *memory_, draw_resolution_scale_x, draw_resolution_scale_y, *this);
  if (!render_target_cache_->Initialize(shared_memory_binding_count)) {
    REXGPU_ERROR("Failed to initialize the render target cache");
    return false;
  }

  pipeline_cache_ = std::make_unique<VulkanPipelineCache>(
      *this, *register_file_, *render_target_cache_, guest_shader_vertex_stages_);
  if (!pipeline_cache_->Initialize()) {
    REXGPU_ERROR("Failed to initialize the graphics pipeline cache");
    return false;
  }

  // Requires the transient descriptor set layouts.
  texture_cache_ =
      VulkanTextureCache::Create(*register_file_, *shared_memory_, draw_resolution_scale_x,
                                 draw_resolution_scale_y, *this, guest_shader_pipeline_stages_);
  if (!texture_cache_) {
    REXGPU_ERROR("Failed to initialize the texture cache");
    return false;
  }
  // A new texture cache has no samplers yet.
  sampler_mip_lod_bias_ = TextureMipLodBias();
  built_texture_max_size_ = REXCVAR_GET(vulkan_texture_max_size);

  CreateNativeExecutor();

  // Dumps use the 1x guest layout; abort if the resolution scale changes.
  if (draw_resolution_scale_x != 1 || draw_resolution_scale_y != 1) {
    frame_dump_.reset();
  }
  return true;
}

// The FH1 native executor over the current render target and texture caches.
// Its sample counts (fh1_msaa_*) and surface heights (untile) are fixed here,
// so a change to them recreates only the executor.
void VulkanCommandProcessor::CreateNativeExecutor() {
  if (!REXCVAR_GET(vulkan_fh1_native_executor) || !REXCVAR_GET(vulkan_dynamic_rendering) ||
      render_target_cache_->GetPath() != RenderTargetCache::Path::kHostRenderTargets) {
    return;
  }
  {
    debug_labels_ = REXCVAR_GET(vulkan_debug_labels) &&
                    GetVulkanDevice()->vulkan_instance()->functions().vkCmdBeginDebugUtilsLabelEXT;
    fh1_native_executor_ = std::make_unique<Fh1NativeExecutor>(*this, *register_file_, *memory_);
    Fh1VulkanExecutorConfig native_config;
    native_config.msaa_2x_supported = render_target_cache_->msaa_2x_attachments_supported();
    native_config.gamma_as_unorm16 = render_target_cache_->gamma_render_target_as_unorm16();
    native_config.depth_float24_round = render_target_cache_->depth_float24_round();
    native_config.fixed16_truncated = render_target_cache_->IsFixedRG16TruncatedToMinus1To1();
    native_config.memory = shared_memory_.get();
    native_config.textures = texture_cache_.get();
    native_config.render_targets = render_target_cache_.get();
    native_config.untile_height =
        REXCVAR_GET(fh1_untile_predicated_tiling) ? uint32_t(REXCVAR_GET(fh1_untile_height)) : 0;
    native_config.untile_msaa_mask = uint32_t(REXCVAR_GET(fh1_untile_msaa_mask)) & 7;
    untile_msaa_mask_ = native_config.untile_msaa_mask;
    if (!fh1_native_executor_->Initialize(native_config)) {
      REXGPU_WARN("FH1 native executor unavailable; using the render target cache");
      fh1_native_executor_.reset();
    }
    untile_tiling_ = fh1_native_executor_ && native_config.untile_height;
    built_msaa_single_sample_ = REXCVAR_GET(fh1_msaa_single_sample);
    built_msaa_2x_ = REXCVAR_GET(fh1_msaa_2x);
    untile_select_all_ = untile_tiling_ && !(REXCVAR_GET(fh1_debug_untile) & 1);
  }
  NotifyNativeSceneDeviceReady();
}

void VulkanCommandProcessor::SetNativeSceneBridge(const system::NativeSceneBridge* bridge) {
  bool should_notify_ready = false;
  system::NativeSceneBridge old_bridge{};
  bool had_old = false;
  {
    std::lock_guard<std::mutex> lock(native_scene_bridge_mutex_);
    if (native_scene_device_notified_ && native_scene_bridge_set_) {
      old_bridge = native_scene_bridge_;
      had_old = true;
      native_scene_device_notified_ = false;
    }
    if (bridge) {
      native_scene_bridge_ = *bridge;
      native_scene_bridge_set_ = true;
      should_notify_ready = GetVulkanDevice() != nullptr && fh1_native_executor_ != nullptr;
    } else {
      native_scene_bridge_ = {};
      native_scene_bridge_set_ = false;
    }
  }
  if (had_old && old_bridge.on_device_shutdown) {
    old_bridge.on_device_shutdown(old_bridge.user);
  }
  if (should_notify_ready) {
    NotifyNativeSceneDeviceReady();
  }
}

void VulkanCommandProcessor::SetNative3dBypassActive(bool active) {
  native_3d_bypass_active_.store(active, std::memory_order_release);
  if (fh1_native_executor_) fh1_native_executor_->SetNative3dBypassActive(active);
}

bool VulkanCommandProcessor::IsNative3dBypassActive() const {
  return fh1_native_executor_ ? fh1_native_executor_->IsNative3dBypassActive()
                              : native_3d_bypass_active_.load(std::memory_order_acquire);
}

void VulkanCommandProcessor::SetNativeFullBypassActive(bool active) {
  native_full_bypass_active_.store(active, std::memory_order_release);
  if (fh1_native_executor_) fh1_native_executor_->SetNativeFullBypassActive(active);
}

bool VulkanCommandProcessor::IsNativeFullBypassActive() const {
  return fh1_native_executor_ ? fh1_native_executor_->IsNativeFullBypassActive()
                              : native_full_bypass_active_.load(std::memory_order_acquire);
}

bool VulkanCommandProcessor::HasNativeReadbackTargets() const {
  return fh1_native_executor_ && fh1_native_executor_->HasReadbackTargetsConfigured();
}

void VulkanCommandProcessor::WriteFh1WarmLuminance(float adapted_luminance) {
  if (fh1_native_executor_) fh1_native_executor_->WriteWarmLuminance(adapted_luminance);
}

void VulkanCommandProcessor::NotifyNativeSceneDeviceReady() {
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  if (!vd) return;
  system::NativeSceneBridge bridge{};
  {
    std::lock_guard<std::mutex> lock(native_scene_bridge_mutex_);
    if (!native_scene_bridge_set_ || native_scene_device_notified_) return;
    bridge = native_scene_bridge_;
    native_scene_device_notified_ = true;
  }
  if (!bridge.on_device_ready) return;
  const uint32_t qf = vd->queue_family_graphics_compute();
  const auto& qs = vd->queue_families()[qf].queues;
  system::NativeVulkanDeviceInfo info{};
  info.instance = vd->vulkan_instance()->instance();
  info.physical_device = vd->physical_device();
  info.device = vd->device();
  info.get_instance_proc_addr =
      reinterpret_cast<void*>(vd->vulkan_instance()->functions().vkGetInstanceProcAddr);
  info.graphics_queue_family = qf;
  info.graphics_queue = qs.empty() ? nullptr : qs[0]->queue;
  // Do not expose a second queue from the same graphics/compute family as
  // transfer_queue by default: on Windows/NVIDIA WDDM, concurrent submits across
  // q=0 and q=1 in family=0 can trigger 50-250 ms cross-queue fence-signaling
  // stalls in CheckSubmissionFenceAndDeviceLoss (WaitForFences). Off-thread
  // uploads serialize onto q=0 under qs[0]->mutex unless explicitly opted in.
  const char* sec_q_env = std::getenv("SHIFT_ENABLE_SECONDARY_QUEUE");
  const bool enable_sec_q = (sec_q_env && sec_q_env[0] == '1');
  info.transfer_queue = (enable_sec_q && qs.size() > 1) ? qs[1]->queue : nullptr;
  REXGPU_INFO("Native Vulkan queues: family={} count={} graphics={} transfer={} same={}", qf,
              qs.size(), info.graphics_queue, info.transfer_queue,
              info.graphics_queue == info.transfer_queue);
  info.queue_lock_user = const_cast<ui::vulkan::VulkanDevice*>(vd);
  info.lock_queue = &LockBorrowedVulkanQueue;
  info.unlock_queue = &UnlockBorrowedVulkanQueue;
  const auto& p = vd->properties();
  uint32_t feat = 0;
  if (p.samplerAnisotropy) feat |= 1u << 0;
  if (p.textureCompressionBC) feat |= 1u << 1;
  if (p.depthClamp) feat |= 1u << 2;
  if (p.multiDrawIndirect && p.drawIndirectFirstInstance && p.runtimeDescriptorArray &&
      p.shaderSampledImageArrayNonUniformIndexing) {
    feat |= 1u << 3;
    if (p.drawIndirectCount) feat |= 1u << 4;
  }
  if (p.pipelineFragmentShadingRate) feat |= 1u << 5;
  info.enabled_feature_bits = feat;
  // Pre-compile native HUD composite compute pipeline during device setup so Frame 1 never
  // stalls the Command Processor thread in glslang/CreateComputePipeline.
  (void)EnsureNativeHudComposite(0u, 0u);
  bridge.on_device_ready(bridge.user, info);
}

void VulkanCommandProcessor::NotifyNativeSceneDeviceShutdown() {
  system::NativeSceneBridge bridge{};
  {
    std::lock_guard<std::mutex> lock(native_scene_bridge_mutex_);
    if (!native_scene_device_notified_ || !native_scene_bridge_set_) return;
    bridge = native_scene_bridge_;
    native_scene_device_notified_ = false;
  }
  if (bridge.on_device_shutdown) {
    bridge.on_device_shutdown(bridge.user);
  }
}

bool VulkanCommandProcessor::EnsureNativeHudComposite(uint32_t width, uint32_t height) {
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  const auto& dfn = vd->functions();
  const VkDevice device = vd->device();
  if (native_hud_comp_pipeline_ == VK_NULL_HANDLE) {
    VkDescriptorSetLayoutBinding bindings[3] = {};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                   nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                   nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl.bindingCount = 3;
    dsl.pBindings = bindings;
    if (dfn.vkCreateDescriptorSetLayout(device, &dsl, nullptr, &native_hud_comp_set_layout_) !=
        VK_SUCCESS) {
      return false;
    }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) * 4};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &native_hud_comp_set_layout_;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pcr;
    if (dfn.vkCreatePipelineLayout(device, &pl, nullptr, &native_hud_comp_pipeline_layout_) !=
        VK_SUCCESS) {
      return false;
    }
    std::vector<uint32_t> spirv;
    std::string err;
    if (!CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, GetNativeHudCompositeComputeSource(),
                            spirv, err)) {
      REXGPU_WARN("Failed to compile native HUD composite shader: {}", err);
      return false;
    }
    native_hud_comp_pipeline_ = ui::vulkan::util::CreateComputePipeline(
        vd, native_hud_comp_pipeline_layout_, spirv.data(), spirv.size() * sizeof(uint32_t));
    if (native_hud_comp_pipeline_ == VK_NULL_HANDLE) return false;
    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kMaxFramesInFlight},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxFramesInFlight},
    };
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = kMaxFramesInFlight;
    dp.poolSizeCount = 2;
    dp.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(device, &dp, nullptr, &native_hud_comp_descriptor_pool_) !=
        VK_SUCCESS) {
      return false;
    }
    VkDescriptorSetLayout layouts[kMaxFramesInFlight];
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) layouts[i] = native_hud_comp_set_layout_;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = native_hud_comp_descriptor_pool_;
    dsai.descriptorSetCount = kMaxFramesInFlight;
    dsai.pSetLayouts = layouts;
    if (dfn.vkAllocateDescriptorSets(device, &dsai, native_hud_comp_descriptor_sets_) !=
        VK_SUCCESS) {
      return false;
    }
  }
  if (width == 0u || height == 0u) return true;
  if (native_composited_image_ != VK_NULL_HANDLE &&
      (native_composited_width_ != width || native_composited_height_ != height)) {
    AwaitAllQueueOperationsCompletion();
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, native_composited_view_);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, native_composited_image_);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, native_composited_memory_);
    native_composited_width_ = native_composited_height_ = 0;
    native_composited_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
  }
  if (native_composited_image_ == VK_NULL_HANDLE) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!ui::vulkan::util::CreateDedicatedAllocationImage(
            vd, ici, ui::vulkan::util::MemoryPurpose::kDeviceLocal, native_composited_image_,
            native_composited_memory_)) {
      return false;
    }
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = native_composited_image_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (dfn.vkCreateImageView(device, &ivci, nullptr, &native_composited_view_) != VK_SUCCESS) {
      return false;
    }
    native_composited_width_ = width;
    native_composited_height_ = height;
    native_composited_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
  }
  return true;
}

void VulkanCommandProcessor::DestroyNativeHudComposite() {
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  if (!vd) return;
  const auto& dfn = vd->functions();
  const VkDevice device = vd->device();
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, native_composited_view_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, native_composited_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, native_composited_memory_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, native_hud_comp_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         native_hud_comp_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         native_hud_comp_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         native_hud_comp_set_layout_);
  native_composited_width_ = native_composited_height_ = 0;
  native_composited_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
}

void VulkanCommandProcessor::DispatchNativeHudComposite(VkImageView scene_view,
                                                        VkImageView hud_view, uint32_t width,
                                                        uint32_t height, uint32_t frame_index,
                                                        uint32_t compare_mode, uint32_t split_x) {
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  const auto& dfn = vd->functions();
  const VkDevice device = vd->device();
  const VkImageSubresourceRange sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  PushImageMemoryBarrier(native_composited_image_, sub, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_ACCESS_SHADER_WRITE_BIT,
                         native_composited_layout_, VK_IMAGE_LAYOUT_GENERAL);
  SubmitBarriers(true);
  VkDescriptorSet set = native_hud_comp_descriptor_sets_[frame_index];
  VkDescriptorImageInfo infos[3] = {
      {swap_sampler_linear_clamp_, scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {swap_sampler_linear_clamp_, hud_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, native_composited_view_, VK_IMAGE_LAYOUT_GENERAL},
  };
  VkWriteDescriptorSet writes[3] = {};
  const VkDescriptorType types[3] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
  for (uint32_t i = 0; i < 3; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = types[i];
    writes[i].pImageInfo = &infos[i];
  }
  dfn.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
  BindExternalComputePipeline(native_hud_comp_pipeline_);
  deferred_command_buffer_.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                                   native_hud_comp_pipeline_layout_, 0, 1, &set, 0,
                                                   nullptr);
  uint32_t pc[4] = {width, height, compare_mode, split_x};
  deferred_command_buffer_.CmdVkPushConstants(native_hud_comp_pipeline_layout_,
                                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
  deferred_command_buffer_.CmdVkDispatch((width + 15) / 16, (height + 7) / 8, 1);
  PushImageMemoryBarrier(native_composited_image_, sub, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  SubmitBarriers(true);
  native_composited_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

bool VulkanCommandProcessor::EnsureNativeCameraConvert() {
  if (native_cam_conv_pipeline_ != VK_NULL_HANDLE) return true;
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  const auto& dfn = vd->functions();
  const VkDevice device = vd->device();
  VkDescriptorSetLayoutBinding bindings[4] = {};
  bindings[0] = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[1] = {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 4;
  dsl.pBindings = bindings;
  if (dfn.vkCreateDescriptorSetLayout(device, &dsl, nullptr, &native_cam_conv_set_layout_) !=
      VK_SUCCESS) {
    return false;
  }
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) * 2};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &native_cam_conv_set_layout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &pcr;
  if (dfn.vkCreatePipelineLayout(device, &pl, nullptr, &native_cam_conv_pipeline_layout_) !=
      VK_SUCCESS) {
    return false;
  }
  static constexpr const char* kNativeCamConvSource = R"(#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(push_constant) uniform NativeCamPc { uvec2 size; } c;
layout(set = 0, binding = 0) uniform texture2D src_depth;
layout(set = 0, binding = 1) uniform texture2D src_motion;
layout(set = 0, binding = 2, r32f) writeonly uniform image2D dst_depth;
layout(set = 0, binding = 3, rg16f) writeonly uniform image2D dst_motion;
void main() {
  ivec2 px = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(px), c.size))) return;
  float rev_z = texelFetch(src_depth, px, 0).r;
  vec2 mv = texelFetch(src_motion, px, 0).rg;
  imageStore(dst_depth, px, vec4(1.0 - rev_z, 0.0, 0.0, 0.0));
  imageStore(dst_motion, px, vec4(-mv, 0.0, 0.0));
}
)";
  std::vector<uint32_t> spirv;
  std::string err;
  if (!CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, kNativeCamConvSource, spirv, err)) {
    REXGPU_WARN("Failed to compile native camera convert shader: {}", err);
    return false;
  }
  native_cam_conv_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      vd, native_cam_conv_pipeline_layout_, spirv.data(), spirv.size() * sizeof(uint32_t));
  if (native_cam_conv_pipeline_ == VK_NULL_HANDLE) return false;
  VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * kMaxFramesInFlight},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kMaxFramesInFlight},
  };
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kMaxFramesInFlight;
  dp.poolSizeCount = 2;
  dp.pPoolSizes = pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &dp, nullptr, &native_cam_conv_descriptor_pool_) !=
      VK_SUCCESS) {
    return false;
  }
  VkDescriptorSetLayout layouts[kMaxFramesInFlight];
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) layouts[i] = native_cam_conv_set_layout_;
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = native_cam_conv_descriptor_pool_;
  dsai.descriptorSetCount = kMaxFramesInFlight;
  dsai.pSetLayouts = layouts;
  return dfn.vkAllocateDescriptorSets(device, &dsai, native_cam_conv_descriptor_sets_) ==
         VK_SUCCESS;
}

void VulkanCommandProcessor::DestroyNativeCameraConvert() {
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  if (!vd) return;
  const auto& dfn = vd->functions();
  const VkDevice device = vd->device();
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, native_cam_conv_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         native_cam_conv_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         native_cam_conv_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         native_cam_conv_set_layout_);
}

void VulkanCommandProcessor::DispatchNativeCameraConvert(VkImageView src_depth_view,
                                                         VkImageView src_motion_view,
                                                         VkImageView dst_depth_view,
                                                         VkImageView dst_motion_view,
                                                         uint32_t width, uint32_t height,
                                                         uint32_t frame_index) {
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  const auto& dfn = vd->functions();
  const VkDevice device = vd->device();
  VkDescriptorSet set = native_cam_conv_descriptor_sets_[frame_index];
  VkDescriptorImageInfo infos[4] = {
      {VK_NULL_HANDLE, src_depth_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, src_motion_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, dst_depth_view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, dst_motion_view, VK_IMAGE_LAYOUT_GENERAL},
  };
  VkWriteDescriptorSet writes[4] = {};
  for (uint32_t i = 0; i < 4; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType =
        (i < 2) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[i].pImageInfo = &infos[i];
  }
  dfn.vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
  BindExternalComputePipeline(native_cam_conv_pipeline_);
  deferred_command_buffer_.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                                   native_cam_conv_pipeline_layout_, 0, 1, &set, 0,
                                                   nullptr);
  uint32_t pc[2] = {width, height};
  deferred_command_buffer_.CmdVkPushConstants(native_cam_conv_pipeline_layout_,
                                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
  deferred_command_buffer_.CmdVkDispatch((width + 7) / 8, (height + 7) / 8, 1);
}

void VulkanCommandProcessor::WriteSharedMemoryAndEdramDescriptorSet() {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const uint32_t shared_memory_binding_count_log2 =
      SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
          vulkan_device->properties().maxStorageBufferRange);
  const uint32_t shared_memory_binding_count = UINT32_C(1) << shared_memory_binding_count_log2;
  const bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock;
  VkDescriptorBufferInfo
      shared_memory_descriptor_buffers_info[SharedMemory::kBufferSize / (128 << 20)];
  uint32_t shared_memory_binding_range =
      SharedMemory::kBufferSize >> shared_memory_binding_count_log2;
  for (uint32_t i = 0; i < shared_memory_binding_count; ++i) {
    VkDescriptorBufferInfo& shared_memory_descriptor_buffer_info =
        shared_memory_descriptor_buffers_info[i];
    shared_memory_descriptor_buffer_info.buffer = shared_memory_->buffer();
    shared_memory_descriptor_buffer_info.offset = shared_memory_binding_range * i;
    shared_memory_descriptor_buffer_info.range = shared_memory_binding_range;
  }
  VkWriteDescriptorSet write_descriptor_sets[12];
  uint32_t write_descriptor_set_count = 1;
  VkWriteDescriptorSet& write_descriptor_set_shared_memory = write_descriptor_sets[0];
  write_descriptor_set_shared_memory.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write_descriptor_set_shared_memory.pNext = nullptr;
  write_descriptor_set_shared_memory.dstSet = shared_memory_and_edram_descriptor_set_;
  write_descriptor_set_shared_memory.dstBinding = 0;
  write_descriptor_set_shared_memory.dstArrayElement = 0;
  write_descriptor_set_shared_memory.descriptorCount = shared_memory_binding_count;
  write_descriptor_set_shared_memory.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write_descriptor_set_shared_memory.pImageInfo = nullptr;
  write_descriptor_set_shared_memory.pBufferInfo = shared_memory_descriptor_buffers_info;
  write_descriptor_set_shared_memory.pTexelBufferView = nullptr;
  VkDescriptorBufferInfo edram_descriptor_buffer_info;
  if (edram_fragment_shader_interlock) {
    edram_descriptor_buffer_info.buffer = render_target_cache_->edram_buffer();
    edram_descriptor_buffer_info.offset = 0;
    edram_descriptor_buffer_info.range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet& write_descriptor_set_edram =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_edram.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_edram.pNext = nullptr;
    write_descriptor_set_edram.dstSet = shared_memory_and_edram_descriptor_set_;
    write_descriptor_set_edram.dstBinding = 1;
    write_descriptor_set_edram.dstArrayElement = 0;
    write_descriptor_set_edram.descriptorCount = 1;
    write_descriptor_set_edram.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_descriptor_set_edram.pImageInfo = nullptr;
    write_descriptor_set_edram.pBufferInfo = &edram_descriptor_buffer_info;
    write_descriptor_set_edram.pTexelBufferView = nullptr;
  }
  if (shared_memory_texel_buffer_view_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_descriptor_set_texel_buffer =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_texel_buffer.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_texel_buffer.pNext = nullptr;
    write_descriptor_set_texel_buffer.dstSet = shared_memory_and_edram_descriptor_set_;
    write_descriptor_set_texel_buffer.dstBinding =
        SpirvShaderTranslator::kSharedMemoryTexelBufferBinding;
    write_descriptor_set_texel_buffer.dstArrayElement = 0;
    write_descriptor_set_texel_buffer.descriptorCount = 1;
    write_descriptor_set_texel_buffer.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    write_descriptor_set_texel_buffer.pImageInfo = nullptr;
    write_descriptor_set_texel_buffer.pBufferInfo = nullptr;
    write_descriptor_set_texel_buffer.pTexelBufferView = &shared_memory_texel_buffer_view_;
  }
  VkDescriptorImageInfo object_slot_image_info = {VK_NULL_HANDLE, object_slot_image_view_,
                                                  VK_IMAGE_LAYOUT_GENERAL};
  if (object_slot_set_binding_ && object_slot_image_view_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_descriptor_set_object_slots =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_object_slots = {};
    write_descriptor_set_object_slots.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_object_slots.dstSet = shared_memory_and_edram_descriptor_set_;
    write_descriptor_set_object_slots.dstBinding = SpirvShaderTranslator::kObjectSlotImageBinding;
    write_descriptor_set_object_slots.descriptorCount = 1;
    write_descriptor_set_object_slots.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write_descriptor_set_object_slots.pImageInfo = &object_slot_image_info;
  }
  VkDescriptorImageInfo reactive_image_info = {VK_NULL_HANDLE, reactive_image_view_,
                                               VK_IMAGE_LAYOUT_GENERAL};
  if (object_slot_set_binding_ && reactive_image_view_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_descriptor_set_reactive =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_reactive = {};
    write_descriptor_set_reactive.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_reactive.dstSet = shared_memory_and_edram_descriptor_set_;
    write_descriptor_set_reactive.dstBinding = SpirvShaderTranslator::kReactiveImageBinding;
    write_descriptor_set_reactive.descriptorCount = 1;
    write_descriptor_set_reactive.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write_descriptor_set_reactive.pImageInfo = &reactive_image_info;
  }
  // SR-10 host inputs; every caller has nothing using set 0, so the
  // constants (the draw resolution scale) are rewritten here too.
  VkDescriptorImageInfo host_input_noise_info = {
      host_input_noise_sampler_, host_input_noise_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkDescriptorBufferInfo host_input_constants_info = {host_input_constants_buffer_, 0,
                                                      sizeof(HostInputConstants)};
  if (host_inputs_set_binding_ && host_input_noise_view_ != VK_NULL_HANDLE &&
      host_input_constants_buffer_ != VK_NULL_HANDLE) {
    WriteShaderHostInputConstants();
    VkWriteDescriptorSet& write_noise = write_descriptor_sets[write_descriptor_set_count++];
    write_noise = {};
    write_noise.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_noise.dstSet = shared_memory_and_edram_descriptor_set_;
    write_noise.dstBinding = kHostInputBlueNoiseBinding;
    write_noise.descriptorCount = 1;
    write_noise.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write_noise.pImageInfo = &host_input_noise_info;
    VkWriteDescriptorSet& write_constants = write_descriptor_sets[write_descriptor_set_count++];
    write_constants = {};
    write_constants.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_constants.dstSet = shared_memory_and_edram_descriptor_set_;
    write_constants.dstBinding = kHostInputConstantsBinding;
    write_constants.descriptorCount = 1;
    write_constants.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write_constants.pBufferInfo = &host_input_constants_info;
  }
  VkDescriptorImageInfo scene_ao_info = {scene_ao_sampler_, scene_ao_view_,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  if (host_inputs_set_binding_ && scene_ao_view_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_scene_ao = write_descriptor_sets[write_descriptor_set_count++];
    write_scene_ao = {};
    write_scene_ao.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_scene_ao.dstSet = shared_memory_and_edram_descriptor_set_;
    write_scene_ao.dstBinding = kHostInputSceneAoBinding;
    write_scene_ao.descriptorCount = 1;
    write_scene_ao.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write_scene_ao.pImageInfo = &scene_ao_info;
  }
  VkDescriptorImageInfo scene_copy_info = {scene_ao_sampler_, scene_copy_view_,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  if (host_inputs_set_binding_ && scene_copy_view_ != VK_NULL_HANDLE &&
      scene_ao_sampler_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_scene_copy = write_descriptor_sets[write_descriptor_set_count++];
    write_scene_copy = {};
    write_scene_copy.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_scene_copy.dstSet = shared_memory_and_edram_descriptor_set_;
    write_scene_copy.dstBinding = kHostInputSceneCopyBinding;
    write_scene_copy.descriptorCount = 1;
    write_scene_copy.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write_scene_copy.pImageInfo = &scene_copy_info;
  }
  VkDescriptorImageInfo scene_band_info = {scene_ao_sampler_, scene_band_view_,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  if (host_inputs_set_binding_ && scene_band_view_ != VK_NULL_HANDLE &&
      scene_ao_sampler_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_scene_band = write_descriptor_sets[write_descriptor_set_count++];
    write_scene_band = {};
    write_scene_band.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_scene_band.dstSet = shared_memory_and_edram_descriptor_set_;
    write_scene_band.dstBinding = kHostInputSceneBandBinding;
    write_scene_band.descriptorCount = 1;
    write_scene_band.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write_scene_band.pImageInfo = &scene_band_info;
  }
  const VkImageView scene_bloom_view = scene_bloom_images_[kSceneBloomLevels].view;
  VkDescriptorImageInfo scene_bloom_info = {scene_ao_sampler_, scene_bloom_view,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  if (host_inputs_set_binding_ && scene_bloom_view != VK_NULL_HANDLE &&
      scene_ao_sampler_ != VK_NULL_HANDLE) {
    VkWriteDescriptorSet& write_scene_bloom = write_descriptor_sets[write_descriptor_set_count++];
    write_scene_bloom = {};
    write_scene_bloom.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_scene_bloom.dstSet = shared_memory_and_edram_descriptor_set_;
    write_scene_bloom.dstBinding = kHostInputSceneBloomBinding;
    write_scene_bloom.descriptorCount = 1;
    write_scene_bloom.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write_scene_bloom.pImageInfo = &scene_bloom_info;
  }
  vulkan_device->functions().vkUpdateDescriptorSets(
      vulkan_device->device(), write_descriptor_set_count, write_descriptor_sets, 0, nullptr);
}

void VulkanCommandProcessor::SwitchDrawResolutionScaleIfRequested() {
  if (device_lost_) {
    return;
  }
  uint32_t scale_x, scale_y;
  TextureCache::GetConfigDrawResolutionScale(scale_x, scale_y);
  const uint32_t previous_scale_x = texture_cache_->draw_resolution_scale_x();
  const uint32_t previous_scale_y = texture_cache_->draw_resolution_scale_y();
  // fh1_untile_predicated_tiling sizes the FH1 executor's surfaces, so a
  // change rebuilds the same components as a scale switch, at the same scale.
  const bool untile_changed =
      fh1_native_executor_ && REXCVAR_GET(fh1_untile_predicated_tiling) != untile_tiling_;
  // The executor's sample counts (fh1_msaa_*) and the texture cache's
  // largest top level (vulkan_texture_max_size) are fixed when they are
  // created, so a change rebuilds them the same way, at the same scale.
  const bool msaa_changed =
      fh1_native_executor_ && (REXCVAR_GET(fh1_msaa_single_sample) != built_msaa_single_sample_ ||
                               REXCVAR_GET(fh1_msaa_2x) != built_msaa_2x_);
  const bool texture_size_changed =
      REXCVAR_GET(vulkan_texture_max_size) != built_texture_max_size_;
  if (scale_x == previous_scale_x && scale_y == previous_scale_y && !untile_changed &&
      !msaa_changed && !texture_size_changed) {
    declined_draw_resolution_scale_ = 0;
    return;
  }
  // Square, as on D3D12; unequal axes are also seen between the two cvar
  // writes of one change. A frame left open (a swap without a source) is
  // closed by the next swap first.
  if (scale_x != scale_y || scale_x == declined_draw_resolution_scale_ || frame_open_) {
    return;
  }
  if (scale_x > 4) {
    declined_draw_resolution_scale_ = scale_x;
    REXGPU_WARN(
        "Draw resolution scale {}x{} is above the 4x the scale switches to while running; it "
        "applies after a restart",
        scale_x, scale_y);
    return;
  }

  // Only the executor's sample counts or surface heights changed: its
  // surfaces and pass pipelines are rebuilt, and the render target, texture
  // and pipeline caches stay. Guest pipelines carry their sample count in
  // their key, so those of the other count are already in the pipeline cache
  // (created from storage) or are created like any new pipeline.
  if (scale_x == previous_scale_x && scale_y == previous_scale_y && !texture_size_changed) {
    const auto executor_start = std::chrono::steady_clock::now();
    if (!AwaitAllQueueOperationsCompletion()) {
      return;
    }
    AwaitSubmissionWorker();
    fh1_native_executor_->FlushResolveReadbacks();
    fh1_native_executor_.reset();
    CreateNativeExecutor();
    if (!fh1_native_executor_) {
      REXGPU_ERROR("Could not recreate the FH1 native executor; rebuilding the renderer");
      declined_draw_resolution_scale_ = 0;
    } else {
      ResetCachedDrawState();
      REXGPU_INFO("Rebuilt the FH1 native executor between frames (MSAA {}, untile {}) in {:.0f} ms",
                  built_msaa_single_sample_ ? "off" : built_msaa_2x_ ? "2x" : "4x",
                  untile_tiling_ ? "on" : "off",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                            executor_start)
                      .count());
      return;
    }
  }

  // Between frames, with the GPU idle: the render targets, surfaces,
  // textures, samplers, shaders and pipelines of the old scale go, and the
  // guest's next frame renders into new ones. Guest memory (and the resolves
  // read back into it), the register file, the shared memory, the primitive
  // processor and the descriptor and pipeline layouts stay. There is no
  // shader pack to check: shaders are translated at run time.
  const auto start = std::chrono::steady_clock::now();
  if (!AwaitAllQueueOperationsCompletion()) {
    return;
  }
  // The presenter's step for the frame just swapped may still be queued.
  AwaitSubmissionWorker();
  if (fh1_native_executor_) {
    fh1_native_executor_->FlushResolveReadbacks();
  }
  // The guest loads a shader once and draws with it until it loads another,
  // so the active ones are reloaded into the new pipeline cache (as the
  // big-endian microcode LoadShader takes).
  const auto keep_ucode = [](const Shader* shader) {
    std::vector<uint32_t> ucode;
    if (shader) {
      ucode = shader->ucode_data();
      for (uint32_t& word : ucode) {
        word = rex::byte_swap(word);
      }
    }
    return ucode;
  };
  const std::vector<uint32_t> vertex_ucode = keep_ucode(active_vertex_shader_);
  const std::vector<uint32_t> pixel_ucode = keep_ucode(active_pixel_shader_);
  active_vertex_shader_ = nullptr;
  active_pixel_shader_ = nullptr;
  // The shared memory and EDRAM descriptor set layout, and with it every
  // pipeline layout, is for this render target path; the executor draws
  // FH1 differently from the render target cache.
  const RenderTargetCache::Path path = render_target_cache_->GetPath();
  const bool native_executor = fh1_native_executor_ != nullptr;
  const auto destroy = [this]() {
    fh1_native_executor_.reset();
    texture_cache_.reset();
    D3dShaderCacheReset();  // its shaders go with the pipeline cache
    pipeline_cache_.reset();
    render_target_cache_.reset();
  };
  const auto create = [&](uint32_t x, uint32_t y) {
    return CreateScaledComponents(x, y) && render_target_cache_->GetPath() == path &&
           (fh1_native_executor_ != nullptr) == native_executor;
  };
  const auto ms_since = [](std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from)
        .count();
  };
  const double idle_ms = ms_since(start);
  const auto destroy_start = std::chrono::steady_clock::now();
  // The driver's pipeline cache goes to the new pipeline cache as it is,
  // instead of being saved here and read back from the file below.
  // Its translations are kept for a later switch back to this scale.
  if (pipeline_cache_) {
    pipeline_cache_->RetainTranslations(retained_translations_);
  }
  bool vk_pipeline_cache_unsaved = false;
  VkPipelineCache vk_pipeline_cache =
      pipeline_cache_ ? pipeline_cache_->ReleasePersistentVkPipelineCache(vk_pipeline_cache_unsaved)
                      : VK_NULL_HANDLE;
  destroy();
  const double destroy_ms = ms_since(destroy_start);
  const auto create_start = std::chrono::steady_clock::now();
  if (!create(scale_x, scale_y)) {
    REXGPU_ERROR("Could not switch to draw resolution scale {}x; staying at {}x", scale_x,
                 previous_scale_x);
    declined_draw_resolution_scale_ = scale_x;
    destroy();
    if (!create(previous_scale_x, previous_scale_y)) {
      REXGPU_ERROR("Could not restore draw resolution scale {}x{}", previous_scale_x,
                   previous_scale_y);
      if (vk_pipeline_cache != VK_NULL_HANDLE) {
        const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
        vulkan_device->functions().vkDestroyPipelineCache(vulkan_device->device(),
                                                           vk_pipeline_cache, nullptr);
      }
      device_lost_ = true;
      if (graphics_system_) {
        graphics_system_->OnHostGpuLossFromAnyThread(true);
      }
      return;
    }
  }
  pipeline_cache_->AdoptPersistentVkPipelineCache(vk_pipeline_cache, vk_pipeline_cache_unsaved);
  pipeline_cache_->UseRetainedTranslations(&retained_translations_);
  // The EDRAM buffer (fragment shader interlock) is the new render target
  // cache's.
  const double create_ms = ms_since(create_start);
  WriteSharedMemoryAndEdramDescriptorSet();
  ResetCachedDrawState();
  const auto storage_start = std::chrono::steady_clock::now();
  if (!shader_storage_cache_root_.empty()) {
    // Blocking: the stored pipelines are created before the next frame instead
    // of while it draws.
    pipeline_cache_->InitializeShaderStorage(shader_storage_cache_root_,
                                             shader_storage_title_id_, true);
  }
  if (!vertex_ucode.empty()) {
    active_vertex_shader_ = LoadShader(xenos::ShaderType::kVertex, 0, vertex_ucode.data(),
                                       uint32_t(vertex_ucode.size()));
  }
  if (!pixel_ucode.empty()) {
    active_pixel_shader_ = LoadShader(xenos::ShaderType::kPixel, 0, pixel_ucode.data(),
                                      uint32_t(pixel_ucode.size()));
  }
  const double storage_ms = ms_since(storage_start);
  draw_resolution_scale_.store(texture_cache_->draw_resolution_scale_x(),
                               std::memory_order_relaxed);
  REXGPU_INFO("Rebuilt the renderer between frames (scale {}x to {}x, MSAA {}, texture size {}) "
              "in {} ms: GPU idle {:.0f}, destroy {:.0f}, create {:.0f}, shader storage {:.0f}; "
              "{} translations kept ({} MB)",
              previous_scale_x, texture_cache_->draw_resolution_scale_x(),
              built_msaa_single_sample_ ? "off" : built_msaa_2x_ ? "2x" : "4x",
              built_texture_max_size_,
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count(),
              idle_ms, destroy_ms, create_ms, storage_ms, retained_translations_.entries.size(),
              retained_translations_.bytes >> 20);
}

void VulkanCommandProcessor::RecreateSamplersIfMipLodBiasChanged() {
  const double mip_lod_bias = TextureMipLodBias();
  if (mip_lod_bias == sampler_mip_lod_bias_ || device_lost_ || frame_open_) {
    return;
  }
  // The bias is baked into the samplers the texture cache keeps by their
  // parameters; they go once the frames in flight are done with them.
  const auto start = std::chrono::steady_clock::now();
  if (!AwaitAllQueueOperationsCompletion()) {
    return;
  }
  AwaitSubmissionWorker();
  texture_cache_->ClearSamplers();
  ResetSamplerBindings();
  REXGPU_INFO("Applied the texture LOD bias {} (was {}) in {} ms", mip_lod_bias,
              sampler_mip_lod_bias_,
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count());
  sampler_mip_lod_bias_ = mip_lod_bias;
}

void VulkanCommandProcessor::ResetSamplerBindings() {
  assert_false(submission_open_);
  sampler_cache_vertex_.clear();
  sampler_cache_pixel_.clear();
  current_samplers_vertex_.clear();
  current_samplers_pixel_.clear();
  // Descriptors compare equal by handle, and a new sampler or view may reuse
  // a destroyed one's.
  for (LastTextureDescriptorSet& last : last_texture_descriptor_sets_) {
    last = {};
  }
  last_pushed_pixel_textures_ = {};
  // As when a frame opens.
  std::memset(current_graphics_descriptor_sets_, 0, sizeof(current_graphics_descriptor_sets_));
  current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
      shared_memory_and_edram_descriptor_set_;
  current_graphics_descriptor_set_values_up_to_date_ =
      UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram;
  current_graphics_descriptor_sets_bound_up_to_date_ = 0;
}

void VulkanCommandProcessor::ResetCachedDrawState() {
  ResetSamplerBindings();
  // Keyed by shader, translation and pipeline cache entry addresses, which the
  // new caches may reuse.
  std::fill_n(pipeline_memos_.get(), kStateMemoCount, PipelineMemo());
  std::fill_n(translation_memos_.get(), kStateMemoCount, TranslationMemo());
  std::fill_n(viewport_memos_.get(), kStateMemoCount, ViewportMemo());
  std::fill_n(sampler_parameters_memos_.get(), kSamplerParametersMemoCount,
              SamplerParametersMemo());
  current_render_pass_ = VK_NULL_HANDLE;
  current_framebuffer_ = nullptr;
  current_fh1_rendering_id_ = 0;
  current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
  current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  current_external_compute_pipeline_ = VK_NULL_HANDLE;
  current_guest_graphics_pipeline_layout_ = nullptr;
  // The system constants hold the scale and the texture cache's swizzles and
  // signs; every constant buffer is uploaded again.
  std::memset(&system_constants_, 0, sizeof(system_constants_));
  system_constants_memo_valid_ = false;
  current_constant_buffers_up_to_date_ = 0;
  std::memset(current_float_constant_map_vertex_, 0, sizeof(current_float_constant_map_vertex_));
  std::memset(current_float_constant_map_pixel_, 0, sizeof(current_float_constant_map_pixel_));
}

void VulkanCommandProcessor::ShutdownContext() {
  AwaitAllQueueOperationsCompletion();
  NotifyNativeSceneDeviceShutdown();
  DestroyNativeHudComposite();
  DestroyNativeCameraConvert();
  StopSubmissionWorker();
#if defined(REXGLUE_ENABLE_CS_PROBES)
  StopCompletionWorker();
#endif
  if (present_deferred_presenter_) {
    present_deferred_presenter_->SetGuestOutputPublishDeferrer(nullptr);
    present_deferred_presenter_ = nullptr;
  }
  InvalidateAllVertexBufferResidency();
  ShutdownOcclusionQueryResources();

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyQueryPool, device,
                                         frame_timing_query_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, index_arena_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, index_arena_memory_);
  draw_programs_.clear();
  draw_program_cache_ = {};
  draw_program_pending_ = false;
  draw_program_ = nullptr;
  // Versions stay (watches may still point at them), dead.
  for (IndexVersion& version : index_versions_) version.alive = false;
  index_version_by_range_.clear();
  retired_index_versions_.clear();
  index_arena_free_.clear();
  sampler_cache_vertex_.clear();
  sampler_cache_pixel_.clear();
  for (FrameTimingSlot& slot : frame_timing_slots_) {
    slot = {};
  }

  DestroyScratchBuffer();

  for (auto& readback_pair : readback_buffers_) {
    ReadbackBuffer& readback = readback_pair.second;
    for (uint32_t i = 0; i < 2; ++i) {
      if (readback.mapped_data[i] && readback.memories[i] != VK_NULL_HANDLE) {
        dfn.vkUnmapMemory(device, readback.memories[i]);
      }
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, readback.buffers[i]);
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, readback.memories[i]);
      readback.mapped_data[i] = nullptr;
      readback.sizes[i] = 0;
      readback.submission_written[i] = 0;
      readback.written_size[i] = 0;
    }
  }
  readback_buffers_.clear();
  for (auto& readback_pair : memexport_readback_buffers_) {
    ReadbackBuffer& readback = readback_pair.second;
    for (uint32_t i = 0; i < 2; ++i) {
      if (readback.mapped_data[i] && readback.memories[i] != VK_NULL_HANDLE) {
        dfn.vkUnmapMemory(device, readback.memories[i]);
      }
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, readback.buffers[i]);
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, readback.memories[i]);
      readback.mapped_data[i] = nullptr;
      readback.sizes[i] = 0;
      readback.submission_written[i] = 0;
      readback.written_size[i] = 0;
    }
  }
  memexport_readback_buffers_.clear();

  resolve_downscale_buffer_size_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, resolve_downscale_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         resolve_downscale_buffer_memory_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         resolve_downscale_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         resolve_downscale_pipeline_layout_);

  for (SwapFramebuffer& swap_framebuffer : swap_framebuffers_) {
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyFramebuffer, device,
                                           swap_framebuffer.framebuffer);
  }
  DestroySwapFxaaSourceImage();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_fxaa_extreme_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, swap_fxaa_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, swap_hud_mask_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_hud_mask_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_hud_mask_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_hudless_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, swap_camera_pipeline_);
  DestroyObjectSlotImage();
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           swap_object_table_buffers_[i]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           swap_object_table_memories_[i]);
    swap_object_table_mappings_[i] = nullptr;
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_camera_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_camera_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_camera_set_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_hud_mask_set_layout_);
  // Into the destroy queues, emptied below.
  DestroySceneLut();
  DestroySwapAmbientOcclusion();
  DestroySwapMorphologicalAa();
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, swap_scene_post_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_scene_post_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_scene_post_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_scene_post_set_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_compute_pwl_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_compute_pwl_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_compute_pwl_fxaa_luma_rb_swap_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_compute_pwl_rb_swap_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device, swap_apply_gamma_compute_256_entry_table_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device,
      swap_apply_gamma_compute_256_entry_table_fxaa_luma_rb_swap_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_compute_256_entry_table_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device, swap_apply_gamma_compute_256_entry_table_rb_swap_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_pwl_rb_swap_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_256_entry_table_rb_swap_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_pwl_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_pwl_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_256_entry_table_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyRenderPass, device,
                                         swap_apply_gamma_render_pass_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_fxaa_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_apply_gamma_compute_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_apply_gamma_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroySampler, device, swap_sampler_linear_clamp_);

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_descriptor_pool_);

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_descriptor_set_layout_uniform_texel_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_descriptor_set_layout_storage_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_descriptor_set_layout_combined_image_sampler_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         swap_descriptor_set_layout_sampled_image_);
  for (VkBufferView& gamma_ramp_buffer_view : gamma_ramp_buffer_views_) {
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBufferView, device, gamma_ramp_buffer_view);
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, gamma_ramp_upload_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         gamma_ramp_upload_buffer_memory_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, gamma_ramp_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, gamma_ramp_buffer_memory_);

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         shared_memory_and_edram_descriptor_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBufferView, device,
                                         shared_memory_texel_buffer_view_);
  DestroySceneBloomInput();
  DestroySceneCopyInput();
  DestroySceneAoInput();
  DestroyShaderHostInputs();

  frame_dump_.reset();
  fh1_native_executor_.reset();

  texture_cache_.reset();

  pipeline_cache_.reset();

  render_target_cache_.reset();

  primitive_processor_.reset();

  shared_memory_.reset();

  ClearTransientDescriptorPools();

  for (const auto& pipeline_layout_pair : pipeline_layouts_) {
    dfn.vkDestroyPipelineLayout(device, pipeline_layout_pair.second.GetPipelineLayout(), nullptr);
  }
  pipeline_layouts_.clear();
  for (const auto& descriptor_set_layout_pair : descriptor_set_layouts_textures_) {
    dfn.vkDestroyDescriptorSetLayout(device, descriptor_set_layout_pair.second, nullptr);
  }
  descriptor_set_layouts_textures_.clear();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         descriptor_set_layout_shared_memory_and_edram_);
  for (VkDescriptorSetLayout& descriptor_set_layout_single_transient :
       descriptor_set_layouts_single_transient_) {
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                           descriptor_set_layout_single_transient);
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         descriptor_set_layout_constants_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device,
                                         descriptor_set_layout_empty_);

  uniform_buffer_pool_.reset();

  sparse_bind_wait_stage_mask_ = 0;
  sparse_buffer_binds_.clear();
  sparse_memory_binds_.clear();

  deferred_command_buffer_.Reset();
  for (const auto& command_buffer_pair : command_buffers_submitted_) {
    dfn.vkDestroyCommandPool(device, command_buffer_pair.second.pool, nullptr);
  }
  command_buffers_submitted_.clear();
  for (const CommandBuffer& command_buffer : command_buffers_writable_) {
    dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
  }
  command_buffers_writable_.clear();

  for (const auto& destroy_pair : destroy_framebuffers_) {
    dfn.vkDestroyFramebuffer(device, destroy_pair.second, nullptr);
  }
  destroy_framebuffers_.clear();
  for (const auto& destroy_pair : destroy_image_views_) {
    dfn.vkDestroyImageView(device, destroy_pair.second, nullptr);
  }
  destroy_image_views_.clear();
  for (const auto& destroy_pair : destroy_buffers_) {
    dfn.vkDestroyBuffer(device, destroy_pair.second, nullptr);
  }
  destroy_buffers_.clear();
  for (const auto& destroy_pair : destroy_images_) {
    dfn.vkDestroyImage(device, destroy_pair.second, nullptr);
  }
  destroy_images_.clear();
  for (const auto& destroy_pair : destroy_memory_) {
    dfn.vkFreeMemory(device, destroy_pair.second, nullptr);
  }
  destroy_memory_.clear();

  std::memset(closed_frame_submissions_, 0, sizeof(closed_frame_submissions_));
  frame_completed_ = 0;
  frame_current_ = 1;
  frame_open_ = false;

  for (const auto& semaphore : submissions_in_flight_semaphores_) {
    dfn.vkDestroySemaphore(device, semaphore.second, nullptr);
  }
  submissions_in_flight_semaphores_.clear();
  for (VkFence& fence : submissions_in_flight_fences_) {
    dfn.vkDestroyFence(device, fence, nullptr);
  }
  submissions_in_flight_fences_.clear();
  current_submission_wait_stage_masks_.clear();
  for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
    dfn.vkDestroySemaphore(device, semaphore, nullptr);
  }
  current_submission_wait_semaphores_.clear();
  submission_completed_ = 0;
  submission_worker_submitted_.store(0, std::memory_order_release);
  submission_open_ = false;

  for (VkSemaphore semaphore : semaphores_free_) {
    dfn.vkDestroySemaphore(device, semaphore, nullptr);
  }
  semaphores_free_.clear();
  for (VkFence fence : fences_free_) {
    dfn.vkDestroyFence(device, fence, nullptr);
  }
  fences_free_.clear();

  device_lost_ = false;

  CommandProcessor::ShutdownContext();
}

void VulkanCommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  CommandProcessor::WriteRegister(index, value);

  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X && index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    if (frame_open_) {
      uint32_t float_constant_index = (index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      if (float_constant_index >= 256) {
        float_constant_index -= 256;
        if (current_float_constant_map_pixel_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      } else {
        if (current_float_constant_map_vertex_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
        }
      }
    }
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop);
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    if (texture_cache_) {
      texture_cache_->TextureFetchConstantWritten((index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) /
                                                  6);
    }
    InvalidateVertexBufferResidency((index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 2);
  }
}

void VulkanCommandProcessor::WriteRegistersFromMem(uint32_t start_index, uint32_t* base,
                                                   uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  uint32_t end_index = start_index + num_registers - 1;

  // A run crossing constant class boundaries is written class by class, so
  // every part takes a bulk path below instead of one register at a time.
  static constexpr uint32_t kClassBoundaries[] = {
      XE_GPU_REG_SHADER_CONSTANT_000_X, XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0,
      XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1, XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031,
      XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1};
  for (uint32_t boundary : kClassBoundaries) {
    if (start_index < boundary && end_index >= boundary) {
      const uint32_t head = boundary - start_index;
      WriteRegistersFromMem(start_index, base, head);
      WriteRegistersFromMem(boundary, base + head, num_registers - head);
      return;
    }
  }

  auto range_has_any_constant_usage = [](const uint64_t* usage_map, uint32_t first_constant,
                                         uint32_t last_constant) -> bool {
    if (first_constant > last_constant) {
      return false;
    }
    uint32_t first_word = first_constant >> 6;
    uint32_t last_word = last_constant >> 6;
    uint32_t first_bit = first_constant & 63;
    uint32_t last_bit = last_constant & 63;
    if (first_word == last_word) {
      uint32_t bit_count = last_bit - first_bit + 1;
      uint64_t mask = bit_count == 64 ? UINT64_MAX : ((UINT64_C(1) << bit_count) - 1) << first_bit;
      return (usage_map[first_word] & mask) != 0;
    }
    if (usage_map[first_word] & (UINT64_MAX << first_bit)) {
      return true;
    }
    for (uint32_t word = first_word + 1; word < last_word; ++word) {
      if (usage_map[word]) {
        return true;
      }
    }
    uint64_t last_mask = last_bit == 63 ? UINT64_MAX : ((UINT64_C(1) << (last_bit + 1)) - 1);
    return (usage_map[last_word] & last_mask) != 0;
  };

  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    memory::copy_and_swap(register_file_->values + start_index, base, num_registers);
    if (frame_open_) {
      uint32_t first_float_constant = (start_index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      uint32_t last_float_constant = (end_index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      if (first_float_constant < 256) {
        uint32_t last_vertex_constant = std::min(last_float_constant, 255u);
        if (range_has_any_constant_usage(current_float_constant_map_vertex_, first_float_constant,
                                         last_vertex_constant)) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
        }
      }
      if (last_float_constant >= 256) {
        uint32_t first_pixel_constant =
            first_float_constant >= 256 ? first_float_constant - 256 : 0;
        uint32_t last_pixel_constant = last_float_constant - 256;
        if (range_has_any_constant_usage(current_float_constant_map_pixel_, first_pixel_constant,
                                         last_pixel_constant)) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      }
    }
    return;
  }

  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    memory::copy_and_swap(register_file_->values + start_index, base, num_registers);
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop);
    return;
  }

  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    memory::copy_and_swap(register_file_->values + start_index, base, num_registers);
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    uint32_t first_fetch_dword = start_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
    uint32_t last_fetch_dword = end_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
    if (texture_cache_) {
      texture_cache_->TextureFetchConstantsWritten(first_fetch_dword / 6, last_fetch_dword / 6);
    }
    InvalidateVertexBufferResidencyRange(first_fetch_dword / 2, last_fetch_dword / 2);
    return;
  }

  CommandProcessor::WriteRegistersFromMem(start_index, base, num_registers);
}

// WriteRegistersFromMem for host byte order values (the recorder's runs).
void VulkanCommandProcessor::WriteRegistersHost(uint32_t start_index, const uint32_t* base,
                                                uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  struct RegisterCost {
    DrawCostModel& model;
    const uint64_t start;
    explicit RegisterCost(DrawCostModel& m) : model(m), start(m.enabled ? DrawCostNow() : 0) {}
    ~RegisterCost() {
      if (model.enabled) model.frame_register_ns += DrawCostNow() - start;
    }
  };
  uint32_t end_index = start_index + num_registers - 1;

  static constexpr uint32_t kHostClassBoundaries[] = {
      XE_GPU_REG_SHADER_CONSTANT_000_X, XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0,
      XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1, XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031,
      XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1};
  for (uint32_t boundary : kHostClassBoundaries) {
    if (start_index < boundary && end_index >= boundary) {
      const uint32_t head = boundary - start_index;
      WriteRegistersHost(start_index, base, head);
      WriteRegistersHost(boundary, base + head, num_registers - head);
      return;
    }
  }
  // After the split, so a run crossing a class is timed once (PD-0.2).
  RegisterCost register_cost(draw_cost_);

  auto range_has_any_constant_usage = [](const uint64_t* usage_map, uint32_t first_constant,
                                         uint32_t last_constant) -> bool {
    if (first_constant > last_constant) {
      return false;
    }
    uint32_t first_word = first_constant >> 6;
    uint32_t last_word = last_constant >> 6;
    uint32_t first_bit = first_constant & 63;
    uint32_t last_bit = last_constant & 63;
    if (first_word == last_word) {
      uint32_t bit_count = last_bit - first_bit + 1;
      uint64_t mask = bit_count == 64 ? UINT64_MAX : ((UINT64_C(1) << bit_count) - 1) << first_bit;
      return (usage_map[first_word] & mask) != 0;
    }
    if (usage_map[first_word] & (UINT64_MAX << first_bit)) {
      return true;
    }
    for (uint32_t word = first_word + 1; word < last_word; ++word) {
      if (usage_map[word]) {
        return true;
      }
    }
    uint64_t last_mask = last_bit == 63 ? UINT64_MAX : ((UINT64_C(1) << (last_bit + 1)) - 1);
    return (usage_map[last_word] & last_mask) != 0;
  };

  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    std::memcpy(register_file_->values + start_index, base, sizeof(uint32_t) * num_registers);
    if (frame_open_) {
      uint32_t first_float_constant = (start_index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      uint32_t last_float_constant = (end_index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      if (first_float_constant < 256) {
        uint32_t last_vertex_constant = std::min(last_float_constant, 255u);
        if (range_has_any_constant_usage(current_float_constant_map_vertex_, first_float_constant,
                                         last_vertex_constant)) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
        }
      }
      if (last_float_constant >= 256) {
        uint32_t first_pixel_constant =
            first_float_constant >= 256 ? first_float_constant - 256 : 0;
        uint32_t last_pixel_constant = last_float_constant - 256;
        if (range_has_any_constant_usage(current_float_constant_map_pixel_, first_pixel_constant,
                                         last_pixel_constant)) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      }
    }
    return;
  }

  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    std::memcpy(register_file_->values + start_index, base, sizeof(uint32_t) * num_registers);
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop);
    return;
  }

  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    std::memcpy(register_file_->values + start_index, base, sizeof(uint32_t) * num_registers);
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    uint32_t first_fetch_dword = start_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
    uint32_t last_fetch_dword = end_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
    if (texture_cache_) {
      texture_cache_->TextureFetchConstantsWritten(first_fetch_dword / 6, last_fetch_dword / 6);
    }
    InvalidateVertexBufferResidencyRange(first_fetch_dword / 2, last_fetch_dword / 2);
    return;
  }

  WriteRegistersHostBase(start_index, base, num_registers);
}

void VulkanCommandProcessor::SparseBindBuffer(VkBuffer buffer, uint32_t bind_count,
                                              const VkSparseMemoryBind* binds,
                                              VkPipelineStageFlags wait_stage_mask) {
  if (!bind_count) {
    return;
  }
  SparseBufferBind& buffer_bind = sparse_buffer_binds_.emplace_back();
  buffer_bind.buffer = buffer;
  buffer_bind.bind_offset = sparse_memory_binds_.size();
  buffer_bind.bind_count = bind_count;
  sparse_memory_binds_.reserve(sparse_memory_binds_.size() + bind_count);
  sparse_memory_binds_.insert(sparse_memory_binds_.end(), binds, binds + bind_count);
  sparse_bind_wait_stage_mask_ |= wait_stage_mask;
}

void VulkanCommandProcessor::OnGammaRamp256EntryTableValueWritten() {
  gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
}

void VulkanCommandProcessor::OnGammaRampPWLValueWritten() {
  gamma_ramp_pwl_current_frame_ = UINT32_MAX;
}

bool VulkanCommandProcessor::EnsureSwapHudMask() {
  if (swap_hud_mask_pipeline_ != VK_NULL_HANDLE) return true;
  if (swap_hud_mask_failed_) return false;
  swap_hud_mask_failed_ = true;
  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkDescriptorSetLayoutBinding bindings[3] = {};
  for (uint32_t i = 0; i < 3; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType =
        i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo set_layout_info = {};
  set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout_info.bindingCount = 3;
  set_layout_info.pBindings = bindings;
  if (dfn.vkCreateDescriptorSetLayout(device, &set_layout_info, nullptr,
                                      &swap_hud_mask_set_layout_) != VK_SUCCESS) {
    REXGPU_WARN("Failed to create the HDR HUD mask descriptor set layout");
    return false;
  }
  VkPushConstantRange push_constant_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                             sizeof(uint32_t) * 2};
  VkPipelineLayoutCreateInfo pipeline_layout_info = {};
  pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &swap_hud_mask_set_layout_;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr,
                                 &swap_hud_mask_pipeline_layout_) != VK_SUCCESS) {
    REXGPU_WARN("Failed to create the HDR HUD mask pipeline layout");
    return false;
  }
  VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * kMaxFramesInFlight},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxFramesInFlight},
  };
  VkDescriptorPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = kMaxFramesInFlight;
  pool_info.poolSizeCount = 2;
  pool_info.pPoolSizes = pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &swap_hud_mask_descriptor_pool_) !=
      VK_SUCCESS) {
    REXGPU_WARN("Failed to create the HDR HUD mask descriptor pool");
    return false;
  }
  std::array<VkDescriptorSetLayout, kMaxFramesInFlight> set_layouts;
  set_layouts.fill(swap_hud_mask_set_layout_);
  VkDescriptorSetAllocateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  set_info.descriptorPool = swap_hud_mask_descriptor_pool_;
  set_info.descriptorSetCount = kMaxFramesInFlight;
  set_info.pSetLayouts = set_layouts.data();
  if (dfn.vkAllocateDescriptorSets(device, &set_info, swap_hud_mask_descriptor_sets_.data()) !=
      VK_SUCCESS) {
    REXGPU_WARN("Failed to allocate the HDR HUD mask descriptor sets");
    return false;
  }
  swap_hud_mask_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      vulkan_device, swap_hud_mask_pipeline_layout_, shaders::hdr_hud_mask_cs,
      sizeof(shaders::hdr_hud_mask_cs));
  if (swap_hud_mask_pipeline_ == VK_NULL_HANDLE) {
    REXGPU_WARN("Failed to create the HDR HUD mask pipeline");
    return false;
  }
  swap_hud_mask_failed_ = false;
  return true;
}

bool VulkanCommandProcessor::EnsureSwapHudless() {
  if (swap_hudless_descriptor_pool_ != VK_NULL_HANDLE) return true;
  if (swap_hudless_failed_ || !EnsureSwapHudMask()) return false;
  swap_hudless_failed_ = true;
  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  // The gamma pass's source and destination, and the mask pass (two sampled
  // images and a storage image).
  VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3 * kMaxFramesInFlight},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kMaxFramesInFlight},
  };
  VkDescriptorPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = 3 * kMaxFramesInFlight;
  pool_info.poolSizeCount = 2;
  pool_info.pPoolSizes = pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &swap_hudless_descriptor_pool_) !=
      VK_SUCCESS) {
    REXGPU_WARN("Failed to create the HUD-less guest output descriptor pool");
    return false;
  }
  const auto allocate = [&](VkDescriptorSetLayout layout,
                            std::array<VkDescriptorSet, kMaxFramesInFlight>& sets) {
    std::array<VkDescriptorSetLayout, kMaxFramesInFlight> layouts;
    layouts.fill(layout);
    VkDescriptorSetAllocateInfo set_info = {};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_info.descriptorPool = swap_hudless_descriptor_pool_;
    set_info.descriptorSetCount = kMaxFramesInFlight;
    set_info.pSetLayouts = layouts.data();
    return dfn.vkAllocateDescriptorSets(device, &set_info, sets.data()) == VK_SUCCESS;
  };
  if (!allocate(swap_descriptor_set_layout_sampled_image_, swap_hudless_source_sets_) ||
      !allocate(swap_descriptor_set_layout_storage_image_, swap_hudless_destination_sets_) ||
      !allocate(swap_hud_mask_set_layout_, swap_hudless_mask_sets_)) {
    REXGPU_WARN("Failed to allocate the HUD-less guest output descriptor sets");
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                           swap_hudless_descriptor_pool_);
    return false;
  }
  swap_hudless_failed_ = false;
  return true;
}

namespace {

// UP-1.4: each pixel's place in the previous frame, from its depth and the
// reprojection of the current clip space into the previous one. Motion is in
// UV units (previous minus current), what the upscalers take with a motion
// vector scale of the render size.
const char* const kSwapCameraSource = R"(#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(push_constant) uniform SwapCameraConstants {
  layout(row_major) mat4 reprojection;
  uvec2 size;
  vec2 size_inv;
  // UP-1.7: the slots in the table (0: camera motion only), and the object
  // slot depth (host) to the source depth's scale.
  uint object_count;
  float object_depth_scale;
  // SR-23: the reactive mask's value on marked pixels.
  float reactive_strength;
} c;
layout(set = 0, binding = 0) uniform texture2D source_depth;
layout(set = 0, binding = 1, r32f) writeonly uniform image2D depth;
layout(set = 0, binding = 2, rg16f) writeonly uniform image2D motion;
layout(set = 0, binding = 3, r32ui) readonly uniform uimage2D object_slots;
layout(set = 0, binding = 4, std430) readonly buffer ObjectReprojections {
  layout(row_major) mat4 object_reprojections[];
};
// SR-23: the reactive marks the listed shaders wrote, and the mask.
layout(set = 0, binding = 5, r32ui) readonly uniform uimage2D reactive_marks;
layout(set = 0, binding = 6, r32f) writeonly uniform image2D reactive;
// Whether an object slot's depth (the fragment's, at the pixel centre) is
// the surface the scene depth holds (sample 0 of a multisampled surface). On
// a slope the two differ by the depth's change over a fraction of a pixel,
// which near the camera is far above a fixed 1/65536: FH2's road and its
// player's car failed it and lost their own motion. Within 1 % of the
// reversed depth (1 % of the distance) or 1/65536.
bool SameSurface(float slot_z, float stored_z) {
  return abs(slot_z - stored_z) < max(1.0 / 65536.0, 0.01 * max(slot_z, stored_z));
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), c.size))) {
    return;
  }
  // FH1 draws the scene turned 180 degrees in clip space (the post pass
  // turns it back), so the scene depth of a screen pixel is at the opposite
  // one, and its clip x and y are the screen's negated.
  // Both titles store the depth reversed (1 near), and the providers take
  // 1 minus it (0 near). FH1 reverses it in the viewport, so its matrix's
  // clip z is that 1 minus the stored one; FH2's matrix is reversed itself
  // (bit 17), so its clip z is the stored depth, as in ambient occlusion.
  ivec2 scene_pixel = ivec2(c.size) - 1 - pixel;
  float stored_z = texelFetch(source_depth, scene_pixel, 0).r;
  float z = 1.0 - stored_z;
  float matrix_z = ((c.object_count >> 17u) & 1u) != 0u ? stored_z : z;
  // SR-23: reactive where a mark is the nearest surface (in front of the
  // scene depth or on it), or anywhere marked without the depth test (bit
  // 18).
  uint mark = all(lessThan(scene_pixel, imageSize(reactive_marks)))
                  ? imageLoad(reactive_marks, scene_pixel).r : 0u;
  float mark_z = float(mark >> 8u) * (c.object_depth_scale / 16777215.0);
  bool marked = mark != 0u && (((c.object_count >> 18u) & 1u) != 0u || mark_z >= stored_z ||
                               SameSurface(mark_z, stored_z));
  float reactive_value = marked ? c.reactive_strength : 0.0;
  imageStore(reactive, pixel, vec4(reactive_value, 0.0, 0.0, 0.0));
  if (((c.object_count >> 19u) & 1u) != 0u) {
    imageStore(depth, pixel, vec4(z, 0.0, 0.0, 0.0));
    imageStore(motion, pixel, vec4(marked ? 0.2 : 0.0, mark != 0u ? 0.05 : 0.0, 0.0, 0.0));
    return;
  }
  // UP-1.7: the nearest scene object drawn at the pixel, if it is what the
  // depth holds (not something drawn over it without a slot), moves with
  // its own reprojection.
  mat4 reprojection = c.reprojection;
  uint object_count = c.object_count & 0xFFFFu;
  if (((c.object_count >> 16u) & 1u) != 0u) {
    uint key = all(lessThan(scene_pixel, imageSize(object_slots)))
                   ? imageLoad(object_slots, scene_pixel).r : 0u;
    bool match = SameSurface(float(key >> 8u) * (c.object_depth_scale / 16777215.0), stored_z);
    imageStore(depth, pixel, vec4(z, 0.0, 0.0, 0.0));
    imageStore(motion, pixel,
               vec4(key != 0u ? vec2(float(key & 0xFFu) / 255.0 * 0.2, match ? 0.1 : -0.1)
                              : vec2(0.0), 0.0, 0.0));
    return;
  }
  if (object_count != 0u &&
      all(lessThan(scene_pixel, imageSize(object_slots)))) {
    uint key = imageLoad(object_slots, scene_pixel).r;
    uint slot = key & 0xFFu;
    if (slot != 0u && slot < object_count &&
        SameSurface(float(key >> 8u) * (c.object_depth_scale / 16777215.0), stored_z)) {
      reprojection = object_reprojections[slot];
    }
  }
  vec2 uv = (vec2(pixel) + 0.5) * c.size_inv;
  vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  vec4 previous = reprojection * vec4(-ndc, matrix_z, 1.0);
  vec2 motion_uv = vec2(0.0);
  if (previous.w > 1.0e-6) {
    vec2 previous_ndc = -previous.xy / previous.w;
    motion_uv = vec2(previous_ndc.x * 0.5 + 0.5, 0.5 - previous_ndc.y * 0.5) - uv;
  }
  imageStore(depth, pixel, vec4(z, 0.0, 0.0, 0.0));
  imageStore(motion, pixel, vec4(motion_uv, 0.0, 0.0));
}
)";

}  // namespace

namespace {

// SR-23: present_upscaler_reactive_shaders, parsed once (it needs a restart).
bool IsReactivePixelShader(uint64_t ucode_hash) {
  static const std::vector<uint64_t> hashes = [] {
    std::vector<uint64_t> parsed;
    const std::string list = REXCVAR_GET(present_upscaler_reactive_shaders);
    for (size_t start = 0; start < list.size();) {
      const size_t end = std::min(list.find(',', start), list.size());
      const std::string item = list.substr(start, end - start);
      if (item.find_first_not_of(" ") != std::string::npos) {
        parsed.push_back(std::strtoull(item.c_str(), nullptr, 16));
      }
      start = end + 1;
    }
    return parsed;
  }();
  return std::find(hashes.begin(), hashes.end(), ucode_hash) != hashes.end();
}

bool ReactiveShadersListed() {
  static const bool listed = !REXCVAR_GET(present_upscaler_reactive_shaders).empty();
  return listed;
}

}  // namespace

bool VulkanCommandProcessor::EnsureSwapCamera() {
  if (swap_camera_pipeline_ != VK_NULL_HANDLE) return true;
  if (swap_camera_failed_) return false;
  swap_camera_failed_ = true;
  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkDescriptorSetLayoutBinding bindings[7] = {};
  for (uint32_t i = 0; i < 7; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = i == 4 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                 : i    ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                        : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo set_layout_info = {};
  set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout_info.bindingCount = 7;
  set_layout_info.pBindings = bindings;
  if (dfn.vkCreateDescriptorSetLayout(device, &set_layout_info, nullptr,
                                      &swap_camera_set_layout_) != VK_SUCCESS) {
    REXGPU_WARN("Failed to create the swap camera descriptor set layout");
    return false;
  }
  VkPushConstantRange push_constant_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                             sizeof(float) * 16 + sizeof(uint32_t) * 7};
  VkPipelineLayoutCreateInfo pipeline_layout_info = {};
  pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &swap_camera_set_layout_;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr,
                                 &swap_camera_pipeline_layout_) != VK_SUCCESS) {
    REXGPU_WARN("Failed to create the swap camera pipeline layout");
    return false;
  }
  VkDescriptorPoolSize pool_sizes[3] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxFramesInFlight},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5 * kMaxFramesInFlight},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight},
  };
  VkDescriptorPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = kMaxFramesInFlight;
  pool_info.poolSizeCount = 3;
  pool_info.pPoolSizes = pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &swap_camera_descriptor_pool_) !=
      VK_SUCCESS) {
    REXGPU_WARN("Failed to create the swap camera descriptor pool");
    return false;
  }
  std::array<VkDescriptorSetLayout, kMaxFramesInFlight> set_layouts;
  set_layouts.fill(swap_camera_set_layout_);
  VkDescriptorSetAllocateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  set_info.descriptorPool = swap_camera_descriptor_pool_;
  set_info.descriptorSetCount = kMaxFramesInFlight;
  set_info.pSetLayouts = set_layouts.data();
  if (dfn.vkAllocateDescriptorSets(device, &set_info, swap_camera_sets_.data()) != VK_SUCCESS) {
    REXGPU_WARN("Failed to allocate the swap camera descriptor sets");
    return false;
  }
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device,
            VkDeviceSize(sizeof(float) * 16 * Fh1NativeExecutor::kMaxObjectSlots),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ui::vulkan::util::MemoryPurpose::kUpload,
            swap_object_table_buffers_[i], swap_object_table_memories_[i],
            &swap_object_table_memory_types_[i]) ||
        dfn.vkMapMemory(device, swap_object_table_memories_[i], 0, VK_WHOLE_SIZE, 0,
                        &swap_object_table_mappings_[i]) != VK_SUCCESS) {
      REXGPU_WARN("Failed to create the swap camera object reprojection buffers");
      return false;
    }
  }
  std::vector<uint32_t> spirv;
  std::string compile_error;
  if (!CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, kSwapCameraSource, spirv, compile_error)) {
    REXGPU_WARN("Failed to compile the swap camera shader: {}", compile_error);
    return false;
  }
  swap_camera_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      vulkan_device, swap_camera_pipeline_layout_, spirv.data(), spirv.size() * sizeof(uint32_t));
  if (swap_camera_pipeline_ == VK_NULL_HANDLE) {
    REXGPU_WARN("Failed to create the swap camera pipeline");
    return false;
  }
  swap_camera_failed_ = false;
  return true;
}

void VulkanCommandProcessor::IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                                       uint32_t frontbuffer_height) {
  DrawCostFrame();
  DrawProgramFrame();
  IssueSwapImpl(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
  // fh1_capture_output_frame: the guest output as PPM, once.
  {
    static uint64_t swaps = 0;
    const int32_t capture_frame = REXCVAR_GET(fh1_capture_output_frame);
    if (capture_frame > 0 && ++swaps == uint64_t(capture_frame)) {
      const auto& path = REXCVAR_GET(fh1_capture_output_path);
      Fh1AwaitAllQueueOperations();
      ui::RawImage image;
      ui::Presenter* presenter = graphics_system_ ? graphics_system_->presenter() : nullptr;
      bool captured = !path.empty() && presenter && presenter->CaptureGuestOutput(image) &&
                      image.width && image.height && image.stride >= size_t(image.width) * 4;
      if (captured) {
        std::ofstream output(rex::to_path(path), std::ios::binary | std::ios::trunc);
        output << "P6\n" << image.width << " " << image.height << "\n255\n";
        for (uint32_t y = 0; output && y < image.height; ++y) {
          const uint8_t* row = image.data.data() + size_t(y) * image.stride;
          for (uint32_t x = 0; x < image.width; ++x) {
            output.write(reinterpret_cast<const char*>(row + size_t(x) * 4), 3);
          }
        }
        captured = bool(output);
      }
      if (captured) {
        REXGPU_INFO("Guest output after swap {} written to {}", capture_frame, path);
      } else {
        REXGPU_ERROR("Cannot capture the guest output to {}", path);
      }
    }
  }
  // Settings that rebuild host objects apply between frames.
  if (object_slot_wanted_width_ &&
      (object_slot_wanted_width_ != object_slot_image_width_ ||
       object_slot_wanted_height_ != object_slot_image_height_) &&
      !device_lost_) {
    // The shared memory set refers to the image, so nothing may be using it.
    if (AwaitAllQueueOperationsCompletion()) {
      AwaitSubmissionWorker();
      DestroyObjectSlotImage();
      if (CreateObjectSlotImage(object_slot_wanted_width_, object_slot_wanted_height_)) {
        WriteSharedMemoryAndEdramDescriptorSet();
        ResetCachedDrawState();
        REXGPU_INFO("Object slot image: {}x{}", object_slot_image_width_,
                    object_slot_image_height_);
      }
    }
  }
  SwitchDrawResolutionScaleIfRequested();
  RecreateSamplersIfMipLodBiasChanged();
}

void VulkanCommandProcessor::IssueSwapImpl(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                                           uint32_t frontbuffer_height) {
  SCOPE_profile_cpu_f("gpu");
  PERF_counter_add(kDrawCalls, pending_draw_calls_);
  pending_draw_calls_ = 0;
  vertex_buffers_in_sync_[0] = 0;
  vertex_buffers_in_sync_[1] = 0;
#if defined(REXGPU_FH1_ORDERED_CENSUS)
  if (d3d12::Fh1FrameCensus::OrderedEnabled())
    d3d12::Fh1FrameCensus::ObserveOrderedSwap(observation_frame_sequence_, presented_output_frames_);
#endif
  if (frame_dump_ && frame_dump_->done()) frame_dump_.reset();
  if (!frame_dump_ && texture_cache_->draw_resolution_scale_x() == 1 &&
      texture_cache_->draw_resolution_scale_y() == 1) {
    if (const uint64_t requested = Fh1FrameDump::RequestedFrame()) {
      if (record_split()) {
        REXGPU_WARN("FH1 frame dumps require gpu_record_thread=false; request ignored");
      } else {
        frame_dump_ = std::make_unique<Fh1FrameDump>(
            *this, *register_file_, *memory_,
            std::make_unique<VulkanFh1FrameDumpMirror>(*this, *shared_memory_), requested,
            Fh1FrameDump::RequestedPath());
      }
    }
  }
  if (frame_dump_) {
    frame_dump_->OnSwap(observation_frame_sequence_, frontbuffer_ptr);
  }
  if (fh1_native_executor_) {
    fh1_native_executor_->OnSwap(frame_current_);
    // The frame's GPU profile ends before the swap's own work: commands
    // recorded after the presenter has ended the submission are never
    // submitted, so the frame's last timestamps never became available.
    fh1_native_executor_->GpuFrameSwapped();
  }

  const bool replay_without_present = !REXCVAR_GET(fh1_frame_replay_present) &&
      !rex::cvar::GetFlagByName("fh1_frame_replay").empty() &&
      rex::cvar::GetFlagByName("fh1_frame_inspector_replay") != "true";
  if (!graphics_system_ || replay_without_present) {
    // Frame replays: still a frame, for the frames in flight.
    EndSubmission(true);
    return;
  }
  ui::Presenter* presenter = graphics_system_->presenter();
  if (!presenter) {
    REXGPU_ERROR("XELOG_GPU PRESENT: NO PRESENTER");
    return;
  }

  // In case the swap command is the only one in the frame.
  if (!BeginSubmission(true)) {
    REXGPU_ERROR("XELOG_GPU PRESENT: BeginSubmission FAILED");
    return;
  }
  struct SwapGpuTiming {
    Fh1NativeExecutor* executor;
    uint64_t token;
    void End() {
      if (executor) executor->EndLabelGpuTiming(token);
      executor = nullptr;
    }
    ~SwapGpuTiming() { End(); }
  } swap_gpu_timing{fh1_native_executor_.get(),
                    fh1_native_executor_ ? fh1_native_executor_->BeginLabelGpuTiming("swap")
                                         : UINT64_MAX};

  if (async_submission_ && REXCVAR_GET(vulkan_present_on_submission_worker) &&
      present_deferred_presenter_ != presenter) {
    if (present_deferred_presenter_) {
      AwaitSubmissionWorker();
      present_deferred_presenter_->SetGuestOutputPublishDeferrer(nullptr);
    }
    presenter->SetGuestOutputPublishDeferrer(
        [this](std::function<void()> step) { DeferPresentStep(std::move(step)); });
    present_deferred_presenter_ = presenter;
  }
  // Allow up to 2 frames of CPU/submission overlap matching kMaxFramesInFlight=3
  // and kGuestOutputMailboxSize=3; only wait until depth drops below 2 and a
  // writable mailbox slot is free (never drain the whole queue to zero, which
  // causes a 2-frame ping-pong sawtooth whenever one submission exceeds 16ms).
  if (present_steps_queued_ - present_steps_done_.load(std::memory_order_acquire) >= 2 ||
      (presenter->IsGuestOutputPublishDeferred() && !presenter->HasWritableGuestOutputSlot())) {
    AwaitSubmissionWorkerPresentSlot(presenter, 2);
  }

  if (pending_pipeline_binds_) {
    if (REXCVAR_GET(vulkan_log_pipeline_waits_ms) > 0) {
      REXGPU_INFO("Frame recorded {} draws with pipelines still being built",
                  pending_pipeline_binds_);
    }
    pending_pipeline_binds_ = 0;
  }

  bool skip_present_due_async_placeholder = REXCVAR_GET(async_shader_compilation) &&
                                            REXCVAR_GET(vulkan_async_skip_incomplete_frames) &&
                                            frame_used_async_placeholder_pipeline_;
  if (skip_present_due_async_placeholder) {
    static bool skipped_incomplete_frame_logged = false;
    if (!skipped_incomplete_frame_logged) {
      skipped_incomplete_frame_logged = true;
      REXGPU_WARN(
          "Skipping Vulkan frame presentation due to async placeholder draw "
          "usage in this frame");
    }
    swap_gpu_timing.End();
    EndSubmission(true);
    return;
  }

  SwapPostEffect swap_post_effect = GetActualSwapPostEffect();

  // Obtain the actual swap source texture size (resolution-scaled if it's a
  // resolve destination, or not otherwise). Under Stage 4 full bypass, defer
  // RequestSwapTexture so we skip guest frontbuffer lookup/upload/barrier
  // completely unless on_prepare_swap falls back or requests a compare mode.
  uint32_t frontbuffer_width_scaled = frontbuffer_width;
  uint32_t frontbuffer_height_scaled = frontbuffer_height;
  uint32_t frontbuffer_width_unscaled = frontbuffer_width;
  uint32_t frontbuffer_height_unscaled = frontbuffer_height;
  xenos::TextureFormat frontbuffer_format = xenos::TextureFormat::k_2_10_10_10;
  bool swap_source_needs_rb_swap = false;
  static thread_local bool had_native_full_bypass = false;
  const bool native_bridge_may_produce = native_3d_bypass_active_.load(std::memory_order_acquire);
  const bool skip_eager_swap_texture = native_bridge_may_produce && IsNativeFullBypassActive();
  VkImageView swap_texture_view = VK_NULL_HANDLE;
  if (skip_eager_swap_texture) {
    had_native_full_bypass = true;
  } else {
    swap_texture_view = texture_cache_->RequestSwapTexture(
        frontbuffer_width_scaled, frontbuffer_height_scaled, frontbuffer_format,
        &frontbuffer_width_unscaled, &frontbuffer_height_unscaled, &swap_source_needs_rb_swap);
    if (swap_texture_view != VK_NULL_HANDLE) {
      had_native_full_bypass = false;
    }
  }
  if (swap_texture_view == VK_NULL_HANDLE && !native_bridge_may_produce) {
    if (had_native_full_bypass) {
      REXGPU_WARN("XELOG_GPU PRESENT: skipping swap after Stage 4 bypass exit (no Xenos frontbuffer)");
    } else {
      REXGPU_ERROR("XELOG_GPU PRESENT: swap_texture_view=NULL");
    }
    return;
  }
  // The swap gamma / FXAA pass samples source texels by pixel index, but swap
  // textures may be allocation-padded. Prefer the active frontbuffer region
  // from the swap packet, scaled proportionally to the actual source texture.
  auto get_active_swap_dimension = [](uint32_t packet_unscaled, uint32_t source_unscaled,
                                      uint32_t source_scaled) -> uint32_t {
    if (!source_scaled) {
      return 0;
    }
    uint32_t active_unscaled = packet_unscaled ? packet_unscaled : source_unscaled;
    if (!active_unscaled) {
      return source_scaled;
    }
    if (source_unscaled) {
      active_unscaled = std::min(active_unscaled, source_unscaled);
      uint64_t active_scaled =
          (uint64_t(active_unscaled) * source_scaled + (source_unscaled >> 1)) / source_unscaled;
      return uint32_t(std::clamp<uint64_t>(active_scaled, 1, source_scaled));
    }
    return std::min(active_unscaled, source_scaled);
  };
  uint32_t guest_output_width = get_active_swap_dimension(
      frontbuffer_width, frontbuffer_width_unscaled, frontbuffer_width_scaled);
  uint32_t guest_output_height = get_active_swap_dimension(
      frontbuffer_height, frontbuffer_height_unscaled, frontbuffer_height_scaled);
  if (!guest_output_width) {
    guest_output_width = frontbuffer_width_scaled
                             ? frontbuffer_width_scaled
                             : (frontbuffer_width ? frontbuffer_width : frontbuffer_width_unscaled);
  }
  if (!guest_output_height) {
    guest_output_height =
        frontbuffer_height_scaled
            ? frontbuffer_height_scaled
            : (frontbuffer_height ? frontbuffer_height : frontbuffer_height_unscaled);
  }
  bool swap_source_scaled = frontbuffer_width_unscaled && frontbuffer_height_unscaled &&
                            (frontbuffer_width_scaled != frontbuffer_width_unscaled ||
                             frontbuffer_height_scaled != frontbuffer_height_unscaled);
  if (texture_cache_->IsDrawResolutionScaled()) {
    static bool draw_scale_cache_mismatch_logged = false;
    uint32_t texture_scale_x = texture_cache_->draw_resolution_scale_x();
    uint32_t texture_scale_y = texture_cache_->draw_resolution_scale_y();
    uint32_t rt_scale_x =
        render_target_cache_ ? render_target_cache_->draw_resolution_scale_x() : texture_scale_x;
    uint32_t rt_scale_y =
        render_target_cache_ ? render_target_cache_->draw_resolution_scale_y() : texture_scale_y;
    if (!draw_scale_cache_mismatch_logged &&
        (texture_scale_x != rt_scale_x || texture_scale_y != rt_scale_y)) {
      draw_scale_cache_mismatch_logged = true;
      REXGPU_WARN(
          "Vulkan draw-scale mismatch: texture cache is {}x{}, render target "
          "cache is {}x{}",
          texture_scale_x, texture_scale_y, rt_scale_x, rt_scale_y);
    }
    static bool draw_scale_swap_sizes_logged = false;
    if (!draw_scale_swap_sizes_logged) {
      draw_scale_swap_sizes_logged = true;
      REXGPU_WARN(
          "Vulkan draw-scale swap sizing: packet={}x{}, src_scaled={}x{}, "
          "src_unscaled={}x{}, active={}x{}",
          frontbuffer_width, frontbuffer_height, frontbuffer_width_scaled,
          frontbuffer_height_scaled, frontbuffer_width_unscaled, frontbuffer_height_unscaled,
          guest_output_width, guest_output_height);
    }
  }
  if (texture_cache_->IsDrawResolutionScaled() && !swap_source_scaled) {
    static bool draw_scale_swap_unscaled_logged = false;
    if (!draw_scale_swap_unscaled_logged) {
      draw_scale_swap_unscaled_logged = true;
      REXGPU_WARN(
          "Vulkan draw resolution scaling is enabled, but the swap source is "
          "unscaled ({}x{}). This title may be presenting from an unscaled "
          "resolve path.",
          frontbuffer_width_scaled, frontbuffer_height_scaled);
    }
  }
  REXGPU_DEBUG(
      "XELOG_GPU PRESENT: swap_texture_view={:p} packet_size={}x{} src_size={}x{} "
      "src_unscaled={}x{} guest_output_size={}x{} format={}",
      static_cast<void*>(swap_texture_view), frontbuffer_width, frontbuffer_height,
      frontbuffer_width_scaled, frontbuffer_height_scaled, frontbuffer_width_unscaled,
      frontbuffer_height_unscaled, guest_output_width, guest_output_height,
      static_cast<uint32_t>(frontbuffer_format));

  system::X_VIDEO_MODE video_mode;
  kernel::xboxkrnl::VdQueryVideoMode(&video_mode);
  uint32_t display_width = std::max(uint32_t(1), uint32_t(video_mode.display_width));
  uint32_t display_height = std::max(uint32_t(1), uint32_t(video_mode.display_height));

  // present_hdr and the scene-only post: the scene before the HUD, for the
  // HUD's coverage. Without one (menus), the guest output stays opaque, all
  // of it HUD, and the scene-only post does not run.
  VkImageView hud_snapshot_view = VK_NULL_HANDLE;
  bool hdr_active = false;
  // UP-1.2: a temporal upscaler reads the guest output without the HUD.
  const bool hudless_wanted = presenter->WantsHudlessGuestOutput();
  // UP-1.3: and the depth and camera motion.
  const bool camera_wanted = presenter->WantsGuestOutputCamera();
  // UP-4: frame generation reads the HUD's coverage from the guest output's
  // alpha, as present_hdr does.
  const bool hud_mask_wanted = presenter->WantsGuestOutputHudMask();
  VkImageView camera_depth_view = VK_NULL_HANDLE;
  Fh1NativeExecutor::Camera camera = {};
  const bool scene_fxaa =
      swap_post_effect != SwapPostEffect::kNone && REXCVAR_GET(swap_post_effect_scene_only);
  const bool scene_lut =
      !REXCVAR_GET(scene_lut_path).empty() && REXCVAR_GET(scene_lut_strength) > 0;
  // Ambient occlusion (ambient_occlusion.cpp) needs the camera depth and the
  // pre-HUD snapshot, as an upscaler does.
  const bool ambient_occlusion =
      REXCVAR_GET(swap_ambient_occlusion) && REXCVAR_GET(swap_ambient_occlusion_strength) > 0;
  VkImageView ao_depth_view = VK_NULL_HANDLE;
  if (fh1_native_executor_) {
    hdr_active = ui::vulkan::GetHdrOutputState().active;
    const bool native_bypass = fh1_native_executor_->IsNative3dBypassActive();
    fh1_native_executor_->SetHudSnapshotEnabled(
        !native_bypass && (hdr_active || hud_mask_wanted || scene_fxaa || scene_lut ||
                           hudless_wanted || ambient_occlusion || native_compare_hudless_wanted_ ||
                           native_compare_hud_wanted_));
    hud_snapshot_view =
        native_bypass ? VK_NULL_HANDLE
                      : fh1_native_executor_->TakeHudSnapshot(guest_output_width, guest_output_height);
    fh1_native_executor_->SetCameraTrackingEnabled(
        !native_bypass &&
        (camera_wanted || ambient_occlusion || REXCVAR_GET(fh1_occlusion_grid) ||
         native_compare_hudless_wanted_ || native_compare_hud_wanted_));
    // UP-1.7: once the object slot image is the guest output's size (made
    // between frames, IssueSwap) and initialised by a camera pass.
    const bool object_motion_wanted =
        !native_bypass && camera_wanted && object_slot_set_binding_ &&
        REXCVAR_GET(present_upscaler_object_motion);
    // SR-23: the reactive marks are made at the same size.
    const bool reactive_wanted =
        !native_bypass && camera_wanted && object_slot_set_binding_ && ReactiveShadersListed();
    object_slot_wanted_width_ = object_motion_wanted || reactive_wanted ? guest_output_width : 0;
    object_slot_wanted_height_ = object_motion_wanted || reactive_wanted ? guest_output_height : 0;
    const bool object_slot_image_ready = object_slot_image_initialized_ &&
                                         object_slot_image_width_ == guest_output_width &&
                                         object_slot_image_height_ == guest_output_height;
    fh1_native_executor_->SetObjectMotionEnabled(object_motion_wanted && object_slot_image_ready);
    reactive_marks_enabled_ = reactive_wanted && object_slot_image_ready;
    fh1_native_executor_->SetJitterPhases(
        (!native_bypass && camera_wanted) ? presenter->GuestOutputJitterPhases() : 0u);
    scene_ao_output_width_ = guest_output_width;
    scene_ao_output_height_ = guest_output_height;
    if (!native_bypass && (camera_wanted || ambient_occlusion)) {
      VkImageView depth_view =
          fh1_native_executor_->TakeCameraFrame(guest_output_width, guest_output_height, camera);
      if (camera_wanted) camera_depth_view = depth_view;
      // With swap_ambient_occlusion_in_scene the hook computed it for this
      // frame already (scene_ambient_occlusion.cpp).
      if (ambient_occlusion && camera.depth_b != 0.0f && scene_ao_frame_ != frame_current_) {
        ao_depth_view = depth_view;
      }
    }
  }

  // Phase 4: Native ForzaTech 3D scene recording + Transmittance-Alpha HUD
  // pre-gamma composite before ShiftGlue's PWL gamma ramp & VulkanPresenter.
  system::NativeSceneBridge active_bridge{};
  bool has_active_bridge = false;
  {
    std::lock_guard<std::mutex> lock(native_scene_bridge_mutex_);
    if (native_scene_bridge_set_ && native_scene_device_notified_ &&
        native_scene_bridge_.on_prepare_swap) {
      active_bridge = native_scene_bridge_;
      has_active_bridge = true;
    }
  }
  system::NativePreSwapResult native_res{};
  if (has_active_bridge) {
    const VkImageView hud_trans_view =
        fh1_native_executor_
            ? fh1_native_executor_->TakeHudTransmittance(guest_output_width, guest_output_height)
            : VK_NULL_HANDLE;
    system::NativePreSwapRequest req{};
    req.frame_sequence = observation_frame_sequence_;
    req.width = guest_output_width;
    req.height = guest_output_height;
    presenter->GetSurfaceExtent(req.display_surface_width, req.display_surface_height);
    req.color_format = uint32_t(VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    req.want_motion_vectors = camera_wanted;
    req.want_depth = camera_wanted;
    req.has_hud = hud_trans_view != VK_NULL_HANDLE;
    const uint32_t jitter_phases = camera_wanted ? presenter->GuestOutputJitterPhases() : 0u;
    if (jitter_phases > 0u) {
      native_jitter_index_ = (native_jitter_index_ + 1u) % jitter_phases;
      auto halton = [](uint32_t idx, uint32_t base) -> float {
        float f = 1.0f, r = 0.0f;
        while (idx > 0u) {
          f /= float(base);
          r += f * float(idx % base);
          idx /= base;
        }
        return r;
      };
      req.jitter_x = halton(native_jitter_index_ + 1u, 2u) - 0.5f;
      req.jitter_y = halton(native_jitter_index_ + 1u, 3u) - 0.5f;
    }
    if (active_bridge.on_prepare_swap(active_bridge.user, req, native_res) && native_res.active &&
        native_res.record_callback && native_res.color_view != 0) {
      if (skip_eager_swap_texture && native_res.compare_mode != 0u) {
        swap_texture_view = texture_cache_->RequestSwapTexture(
            frontbuffer_width_scaled, frontbuffer_height_scaled, frontbuffer_format,
            &frontbuffer_width_unscaled, &frontbuffer_height_unscaled, &swap_source_needs_rb_swap);
      }
      SubmitBarriers(true);
      bool bracket_native_gpu = false;
      uint32_t native_query_base = 0u;
      if (frame_timing_query_pool_ != VK_NULL_HANDLE) {
        FrameTimingSlot& ts_slot = frame_timing_slots_[frame_current_ % kMaxFramesInFlight];
        if (ts_slot.started && !ts_slot.submission) {
          native_query_base =
              uint32_t(frame_current_ % kMaxFramesInFlight) * kFrameTimingQueriesPerFrame;
          deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                       frame_timing_query_pool_,
                                                       native_query_base + 2u);
          ts_slot.native_scene_timed = true;
          bracket_native_gpu = true;
        }
      }
      deferred_command_buffer_.CmdExternalCallback(
          reinterpret_cast<void (*)(VkCommandBuffer, void*)>(native_res.record_callback),
          native_res.record_user);
      if (bracket_native_gpu) {
        deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                                     frame_timing_query_pool_,
                                                     native_query_base + 3u);
        deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                     frame_timing_query_pool_,
                                                     native_query_base + 4u);
        frame_timing_slots_[frame_current_ % kMaxFramesInFlight].present_timed = true;
      }
      if (native_res.adapted_luminance > 0.0f && fh1_native_executor_) {
        fh1_native_executor_->WriteWarmLuminance(native_res.adapted_luminance);
      }
      const uint32_t swap_idx = uint32_t(frame_current_ % kMaxFramesInFlight);
      const VkImageView native_scene_view = reinterpret_cast<VkImageView>(native_res.color_view);
      native_compare_hudless_wanted_ = (native_res.compare_mode == 2u || native_res.compare_mode == 3u);
      native_compare_hud_wanted_ = (native_res.compare_mode == 4u || native_res.compare_mode == 5u);
      const VkImageView compare_xenos_view =
          (native_res.compare_mode == 4u || native_res.compare_mode == 5u)
              ? (hud_trans_view != VK_NULL_HANDLE ? hud_trans_view : swap_texture_view)
              : ((native_res.compare_mode >= 2u && hud_snapshot_view != VK_NULL_HANDLE)
                     ? hud_snapshot_view
                     : swap_texture_view);
      if (native_res.compare_mode == 0u && native_res.render_width > 0u &&
          native_res.render_height > 0u) {
        guest_output_width = native_res.render_width;
        guest_output_height = native_res.render_height;
        display_width =
            native_res.display_width > 0u ? native_res.display_width : native_res.render_width;
        display_height =
            native_res.display_height > 0u ? native_res.display_height : native_res.render_height;
      }
      if (native_res.suppress_swap_post_aa) {
        swap_post_effect = SwapPostEffect::kNone;
      }
      if ((native_res.compare_mode == 3u || native_res.compare_mode == 5u) &&
          compare_xenos_view != VK_NULL_HANDLE &&
          EnsureNativeHudComposite(guest_output_width * 2u, guest_output_height) &&
          BeginSubmission(true)) {
        const uint32_t sbs_w = guest_output_width * 2u;
        DispatchNativeHudComposite(native_scene_view, compare_xenos_view, sbs_w,
                                   guest_output_height, swap_idx, 3u, guest_output_width);
        swap_texture_view = native_composited_view_;
        guest_output_width = sbs_w;
        display_width = display_width * 2u;
      } else if (native_res.compare_mode != 0u && compare_xenos_view != VK_NULL_HANDLE &&
                 EnsureNativeHudComposite(guest_output_width, guest_output_height) &&
                 BeginSubmission(true)) {
        const uint32_t split_px =
            (native_res.compare_mode == 4u && native_res.compare_split <= 0.06f)
                ? 0u
                : std::clamp(
                      uint32_t(float(guest_output_width) * native_res.compare_split), 2u,
                      guest_output_width > 4u ? guest_output_width - 2u : 2u);
        DispatchNativeHudComposite(native_scene_view, compare_xenos_view, guest_output_width,
                                   guest_output_height, swap_idx, native_res.compare_mode,
                                   split_px);
        swap_texture_view = native_composited_view_;
      } else if (!native_res.skip_hud_composite && native_res.native_hud_view != 0 &&
                 EnsureNativeHudComposite(guest_output_width, guest_output_height) &&
                 BeginSubmission(true)) {
        DispatchNativeHudComposite(native_scene_view,
                                   reinterpret_cast<VkImageView>(native_res.native_hud_view),
                                   guest_output_width, guest_output_height, swap_idx, 6u, 0u);
        swap_texture_view = native_composited_view_;
      } else if (!native_res.skip_hud_composite && hud_trans_view != VK_NULL_HANDLE &&
                 EnsureNativeHudComposite(guest_output_width, guest_output_height) &&
                 BeginSubmission(true)) {
        DispatchNativeHudComposite(native_scene_view, hud_trans_view, guest_output_width,
                                   guest_output_height, swap_idx);
        swap_texture_view = native_composited_view_;
      } else {
        swap_texture_view = native_scene_view;
      }
      // Only pass hud_snapshot_view when a separate HUD pass was actually
      // composited onto native_scene_view (swap_texture_view != native_scene_view).
      // When UI4 already rendered directly into native_scene_view (zero separate
      // HUD composite), setting hud_snapshot_view = native_scene_view caused 4
      // redundant full-res compute passes (hud_mask x2, hudless_gamma,
      // upscale_hud_composite) diffing native_scene_view against itself (~1.5 ms
      // GPU + >100 MB/frame DRAM waste on Adreno 830).
      hud_snapshot_view =
          (native_res.compare_mode != 0u || swap_texture_view == native_scene_view)
              ? VK_NULL_HANDLE
              : native_scene_view;
      swap_source_needs_rb_swap = false;
      frontbuffer_format = xenos::TextureFormat::k_2_10_10_10;
    } else if (swap_texture_view == VK_NULL_HANDLE) {
      if (skip_eager_swap_texture) {
        swap_texture_view = texture_cache_->RequestSwapTexture(
            frontbuffer_width_scaled, frontbuffer_height_scaled, frontbuffer_format,
            &frontbuffer_width_unscaled, &frontbuffer_height_unscaled, &swap_source_needs_rb_swap);
        if (swap_texture_view != VK_NULL_HANDLE) {
          guest_output_width = get_active_swap_dimension(
              frontbuffer_width, frontbuffer_width_unscaled, frontbuffer_width_scaled);
          guest_output_height = get_active_swap_dimension(
              frontbuffer_height, frontbuffer_height_unscaled, frontbuffer_height_scaled);
        }
      }
      if (swap_texture_view != VK_NULL_HANDLE) {
        had_native_full_bypass = false;
      } else {
        if (had_native_full_bypass) {
          REXGPU_WARN(
              "XELOG_GPU PRESENT: skipping swap after Stage 4 bypass exit (no Xenos frontbuffer)");
        } else {
          REXGPU_ERROR("XELOG_GPU PRESENT: swap_texture_view=NULL");
        }
        return;
      }
    }
  }

  const bool is_native_3d = native_res.active && native_res.render_width > 0u &&
                            native_res.render_height > 0u && native_res.compare_mode == 0u;
  const bool is_native_fmv = native_res.active && native_res.render_width == 0u &&
                             native_res.render_height == 0u && native_res.compare_mode == 0u;
  const bool force_letterbox =
      is_native_fmv || (!is_native_3d && presenter->GetGuestOutputForceLetterbox());

  presenter->RefreshGuestOutput(
      guest_output_width, guest_output_height, display_width, display_height,
      [this, guest_output_width, guest_output_height, display_width, display_height,
       frontbuffer_format, swap_texture_view, swap_post_effect, swap_source_needs_rb_swap,
       hud_snapshot_view, hdr_active, hud_mask_wanted, scene_fxaa, scene_lut, hudless_wanted,
       camera_depth_view, ao_depth_view, camera, camera_wanted,
       native_res](ui::Presenter::GuestOutputRefreshContext& context) -> bool {
        // In case the swap command is the only one in the frame.
        if (!BeginSubmission(true)) {
          return false;
        }

        auto& vulkan_context =
            static_cast<ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(context);
        uint64_t guest_output_image_version = vulkan_context.image_version();

        const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
        const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
        const VkDevice device = vulkan_device->device();

        uint32_t swap_frame_index = uint32_t(frame_current_ % kMaxFramesInFlight);
        const bool smaa_requested = swap_post_effect == SwapPostEffect::kSmaa;
        bool use_fxaa = swap_post_effect == SwapPostEffect::kFxaa ||
                        swap_post_effect == SwapPostEffect::kFxaaExtreme || smaa_requested;
        const bool fxaa_requested = use_fxaa;
        // The scene-only post (scene_post.cpp) takes the FXAA route through
        // the FXAA source image and replaces the FXAA pass. Single-pass SMAA 1x
        // also runs in scene_post.cpp (including menus when scene_fxaa is off).
        bool scene_post = false;
        bool scene_lut_ready = false;
        bool scene_ao = false;
        const bool smaa_fullscreen = smaa_requested && !scene_fxaa;
        if (((hud_snapshot_view != VK_NULL_HANDLE &&
              (scene_fxaa || scene_lut || ao_depth_view != VK_NULL_HANDLE || smaa_requested)) ||
             smaa_fullscreen) &&
            EnsureSwapScenePost()) {
          scene_lut_ready = UpdateSceneLut() && scene_lut && hud_snapshot_view != VK_NULL_HANDLE;
          scene_ao = ao_depth_view != VK_NULL_HANDLE && hud_snapshot_view != VK_NULL_HANDLE &&
                     EnsureSwapAmbientOcclusion(guest_output_width, guest_output_height);
          scene_post = scene_lut_view_ != VK_NULL_HANDLE &&
                       (scene_fxaa || smaa_requested || scene_lut_ready || scene_ao);
        }
        if (scene_fxaa && !scene_post) {
          // No scene in this frame: nothing to antialias but the HUD.
          use_fxaa = false;
        }
        if (smaa_requested && !scene_post) {
          // SMAA 1x requires the scene_post pipeline.
          use_fxaa = false;
        }
        if (scene_post) use_fxaa = true;

        // This is according to D3D::InitializePresentationParameters from a
        // game executable, which initializes the 256-entry table gamma ramp for
        // 8_8_8_8 output and the PWL gamma ramp for 2_10_10_10.
        // TODO(Triang3l): Choose between the table and PWL based on
        // DC_LUTA_CONTROL, support both for all formats (and also different
        // increments for PWL).
        bool use_pwl_gamma_ramp =
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10 ||
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16;
        bool swap_source_requires_compute_rb_swap =
            !vulkan_device->properties().imageViewFormatSwizzle && swap_source_needs_rb_swap;
        auto select_swap_apply_gamma_compute_pipeline = [&](bool use_pwl,
                                                            bool use_fxaa_luma) -> VkPipeline {
          if (use_pwl) {
            if (use_fxaa_luma) {
              return swap_source_requires_compute_rb_swap
                         ? swap_apply_gamma_compute_pwl_fxaa_luma_rb_swap_pipeline_
                         : swap_apply_gamma_compute_pwl_fxaa_luma_pipeline_;
            }
            return swap_source_requires_compute_rb_swap
                       ? swap_apply_gamma_compute_pwl_rb_swap_pipeline_
                       : swap_apply_gamma_compute_pwl_pipeline_;
          }
          if (use_fxaa_luma) {
            return swap_source_requires_compute_rb_swap
                       ? swap_apply_gamma_compute_256_entry_table_fxaa_luma_rb_swap_pipeline_
                       : swap_apply_gamma_compute_256_entry_table_fxaa_luma_pipeline_;
          }
          return swap_source_requires_compute_rb_swap
                     ? swap_apply_gamma_compute_256_entry_table_rb_swap_pipeline_
                     : swap_apply_gamma_compute_256_entry_table_pipeline_;
        };
        VkPipeline swap_apply_gamma_compute_pipeline =
            select_swap_apply_gamma_compute_pipeline(use_pwl_gamma_ramp, use_fxaa);

        if (use_fxaa) {
          if (swap_apply_gamma_compute_pipeline == VK_NULL_HANDLE ||
              swap_fxaa_pipeline_ == VK_NULL_HANDLE ||
              swap_fxaa_extreme_pipeline_ == VK_NULL_HANDLE) {
            static bool fxaa_pipelines_unavailable_logged = false;
            if (!fxaa_pipelines_unavailable_logged) {
              if (swap_source_requires_compute_rb_swap) {
                REXGPU_WARN(
                    "Vulkan FXAA swap effect requested but FXAA compute "
                    "pipelines (including RB-swap fallback) are unavailable, "
                    "falling back to gamma only");
              } else {
                REXGPU_WARN(
                    "Vulkan FXAA swap effect requested but FXAA compute "
                    "pipelines are unavailable, falling back to gamma only");
              }
              fxaa_pipelines_unavailable_logged = true;
            }
            use_fxaa = false;
          } else if (!EnsureSwapFxaaSourceImage(guest_output_width, guest_output_height)) {
            static bool fxaa_source_image_failed_logged = false;
            if (!fxaa_source_image_failed_logged) {
              REXGPU_WARN(
                  "Failed to create the Vulkan FXAA source image, falling "
                  "back to gamma-only presentation");
              fxaa_source_image_failed_logged = true;
            }
            use_fxaa = false;
          }
        }
        if (!use_fxaa) {
          swap_apply_gamma_compute_pipeline =
              select_swap_apply_gamma_compute_pipeline(use_pwl_gamma_ramp, false);
        }
        if (swap_source_requires_compute_rb_swap &&
            swap_apply_gamma_compute_pipeline == VK_NULL_HANDLE) {
          static bool compute_rb_swap_fallback_missing_logged = false;
          if (!compute_rb_swap_fallback_missing_logged) {
            compute_rb_swap_fallback_missing_logged = true;
            REXGPU_WARN(
                "Vulkan imageViewFormatSwizzle is unavailable and the swap "
                "source needs red/blue swizzle, but the compute fallback "
                "pipeline is unavailable; falling back to graphics "
                "presentation path");
          }
        }
        bool use_compute_gamma = swap_apply_gamma_compute_pipeline != VK_NULL_HANDLE;

        // TODO(Triang3l): FXAA can result in more than 8 bits of precision.
        context.SetIs8bpc(!use_pwl_gamma_ramp && !use_fxaa);

        // Update the gamma ramp if it's out of date.
        uint32_t& gamma_ramp_frame_index_ref = use_pwl_gamma_ramp
                                                   ? gamma_ramp_pwl_current_frame_
                                                   : gamma_ramp_256_entry_table_current_frame_;
        if (gamma_ramp_frame_index_ref == UINT32_MAX) {
          constexpr uint32_t kGammaRampSize256EntryTable = sizeof(uint32_t) * 256;
          constexpr uint32_t kGammaRampSizePWL = sizeof(uint16_t) * 2 * 3 * 128;
          constexpr uint32_t kGammaRampSize = kGammaRampSize256EntryTable + kGammaRampSizePWL;
          uint32_t gamma_ramp_offset_in_frame =
              use_pwl_gamma_ramp ? kGammaRampSize256EntryTable : 0;
          uint32_t gamma_ramp_upload_offset =
              kGammaRampSize * swap_frame_index + gamma_ramp_offset_in_frame;
          uint32_t gamma_ramp_size =
              use_pwl_gamma_ramp ? kGammaRampSizePWL : kGammaRampSize256EntryTable;
          void* gamma_ramp_frame_upload =
              reinterpret_cast<uint8_t*>(gamma_ramp_upload_mapping_) + gamma_ramp_upload_offset;
          if (std::endian::native != std::endian::little && use_pwl_gamma_ramp) {
            // R16G16 is first R16, where the shader expects the base, and
            // second G16, where the delta should be, but gamma_ramp_pwl_rgb()
            // is an array of 32-bit DC_LUT_PWL_DATA registers - swap 16 bits in
            // each 32.
            auto gamma_ramp_pwl_upload =
                reinterpret_cast<reg::DC_LUT_PWL_DATA*>(gamma_ramp_frame_upload);
            const reg::DC_LUT_PWL_DATA* gamma_ramp_pwl = gamma_ramp_pwl_rgb();
            for (size_t i = 0; i < 128 * 3; ++i) {
              reg::DC_LUT_PWL_DATA& gamma_ramp_pwl_upload_entry = gamma_ramp_pwl_upload[i];
              reg::DC_LUT_PWL_DATA gamma_ramp_pwl_entry = gamma_ramp_pwl[i];
              gamma_ramp_pwl_upload_entry.base = gamma_ramp_pwl_entry.delta;
              gamma_ramp_pwl_upload_entry.delta = gamma_ramp_pwl_entry.base;
            }
          } else {
            std::memcpy(gamma_ramp_frame_upload,
                        use_pwl_gamma_ramp ? static_cast<const void*>(gamma_ramp_pwl_rgb())
                                           : static_cast<const void*>(gamma_ramp_256_entry_table()),
                        gamma_ramp_size);
          }
          bool gamma_ramp_has_upload_buffer = gamma_ramp_upload_buffer_memory_ != VK_NULL_HANDLE;
          VkPipelineStageFlags gamma_ramp_read_stage_mask =
              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
          ui::vulkan::util::FlushMappedMemoryRange(
              vulkan_device,
              gamma_ramp_has_upload_buffer ? gamma_ramp_upload_buffer_memory_
                                           : gamma_ramp_buffer_memory_,
              gamma_ramp_upload_memory_type_, gamma_ramp_upload_offset,
              gamma_ramp_upload_memory_size_, gamma_ramp_size);
          if (gamma_ramp_has_upload_buffer) {
            // Copy from the host-visible buffer to the device-local one.
            PushBufferMemoryBarrier(gamma_ramp_buffer_, gamma_ramp_offset_in_frame, gamma_ramp_size,
                                    gamma_ramp_read_stage_mask, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
            SubmitBarriers(true);
            VkBufferCopy gamma_ramp_buffer_copy;
            gamma_ramp_buffer_copy.srcOffset = gamma_ramp_upload_offset;
            gamma_ramp_buffer_copy.dstOffset = gamma_ramp_offset_in_frame;
            gamma_ramp_buffer_copy.size = gamma_ramp_size;
            deferred_command_buffer_.CmdVkCopyBuffer(gamma_ramp_upload_buffer_, gamma_ramp_buffer_,
                                                     1, &gamma_ramp_buffer_copy);
            PushBufferMemoryBarrier(gamma_ramp_buffer_, gamma_ramp_offset_in_frame, gamma_ramp_size,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, gamma_ramp_read_stage_mask,
                                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
          }
          // The device-local, but not host-visible, gamma ramp buffer doesn't
          // have per-frame sets of gamma ramps.
          gamma_ramp_frame_index_ref = gamma_ramp_has_upload_buffer ? 0 : swap_frame_index;
        }

        VkDescriptorSet swap_descriptor_source = swap_descriptors_source_[swap_frame_index];
        VkDescriptorImageInfo swap_descriptor_source_image_info;
        swap_descriptor_source_image_info.sampler = VK_NULL_HANDLE;
        swap_descriptor_source_image_info.imageView = swap_texture_view;
        swap_descriptor_source_image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet swap_descriptor_source_write;
        swap_descriptor_source_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        swap_descriptor_source_write.pNext = nullptr;
        swap_descriptor_source_write.dstSet = swap_descriptor_source;
        swap_descriptor_source_write.dstBinding = 0;
        swap_descriptor_source_write.dstArrayElement = 0;
        swap_descriptor_source_write.descriptorCount = 1;
        swap_descriptor_source_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        swap_descriptor_source_write.pImageInfo = &swap_descriptor_source_image_info;
        swap_descriptor_source_write.pBufferInfo = nullptr;
        swap_descriptor_source_write.pTexelBufferView = nullptr;
        dfn.vkUpdateDescriptorSets(device, 1, &swap_descriptor_source_write, 0, nullptr);

        VkImageSubresourceRange guest_output_subresource_range =
            ui::vulkan::util::InitializeSubresourceRange();
        if (use_compute_gamma) {
          // Transition the destination image for compute writes. Contents are
          // fully overwritten, so old layout can always be UNDEFINED.
          PushImageMemoryBarrier(vulkan_context.image(), guest_output_subresource_range,
                                 vulkan_context.image_ever_written_previously()
                                     ? ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask
                                     : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 vulkan_context.image_ever_written_previously()
                                     ? ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask
                                     : 0,
                                 VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
          if (use_fxaa) {
            PushImageMemoryBarrier(swap_fxaa_source_image_, guest_output_subresource_range,
                                   swap_fxaa_source_stage_mask_ ? swap_fxaa_source_stage_mask_
                                                                : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   swap_fxaa_source_access_mask_, VK_ACCESS_SHADER_WRITE_BIT,
                                   swap_fxaa_source_layout_, VK_IMAGE_LAYOUT_GENERAL);
          }
          SubmitBarriers(true);

          if (use_fxaa) {
            swap_fxaa_source_stage_mask_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            swap_fxaa_source_access_mask_ = VK_ACCESS_SHADER_WRITE_BIT;
            swap_fxaa_source_layout_ = VK_IMAGE_LAYOUT_GENERAL;
            swap_fxaa_source_image_submission_ = GetCurrentSubmission();
          }

          VkDescriptorSet swap_descriptor_destination_storage =
              swap_descriptors_destination_storage_[swap_frame_index];
          VkDescriptorImageInfo swap_descriptor_destination_storage_image_info;
          swap_descriptor_destination_storage_image_info.sampler = VK_NULL_HANDLE;
          swap_descriptor_destination_storage_image_info.imageView =
              use_fxaa ? swap_fxaa_source_image_view_ : vulkan_context.image_view();
          swap_descriptor_destination_storage_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
          VkWriteDescriptorSet swap_descriptor_destination_storage_write;
          swap_descriptor_destination_storage_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          swap_descriptor_destination_storage_write.pNext = nullptr;
          swap_descriptor_destination_storage_write.dstSet = swap_descriptor_destination_storage;
          swap_descriptor_destination_storage_write.dstBinding = 0;
          swap_descriptor_destination_storage_write.dstArrayElement = 0;
          swap_descriptor_destination_storage_write.descriptorCount = 1;
          swap_descriptor_destination_storage_write.descriptorType =
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          swap_descriptor_destination_storage_write.pImageInfo =
              &swap_descriptor_destination_storage_image_info;
          swap_descriptor_destination_storage_write.pBufferInfo = nullptr;
          swap_descriptor_destination_storage_write.pTexelBufferView = nullptr;
          dfn.vkUpdateDescriptorSets(device, 1, &swap_descriptor_destination_storage_write, 0,
                                     nullptr);

          std::array<VkDescriptorSet, kSwapApplyGammaComputeDescriptorSetCount>
              swap_apply_gamma_compute_descriptor_sets{};
          swap_apply_gamma_compute_descriptor_sets[kSwapApplyGammaComputeDescriptorSetRamp] =
              swap_descriptors_gamma_ramp_[2 * gamma_ramp_frame_index_ref +
                                           uint32_t(use_pwl_gamma_ramp)];
          swap_apply_gamma_compute_descriptor_sets[kSwapApplyGammaComputeDescriptorSetSource] =
              swap_descriptor_source;
          swap_apply_gamma_compute_descriptor_sets[kSwapApplyGammaComputeDescriptorSetDestination] =
              swap_descriptor_destination_storage;
          deferred_command_buffer_.CmdVkBindDescriptorSets(
              VK_PIPELINE_BIND_POINT_COMPUTE, swap_apply_gamma_compute_pipeline_layout_, 0,
              uint32_t(swap_apply_gamma_compute_descriptor_sets.size()),
              swap_apply_gamma_compute_descriptor_sets.data(), 0, nullptr);
          SwapApplyGammaConstants swap_apply_gamma_constants = {
              {guest_output_width, guest_output_height}};
          deferred_command_buffer_.CmdVkPushConstants(
              swap_apply_gamma_compute_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
              sizeof(swap_apply_gamma_constants), &swap_apply_gamma_constants);
          BindExternalComputePipeline(swap_apply_gamma_compute_pipeline);
          uint32_t group_count_x = (guest_output_width + 15) / 16;
          uint32_t group_count_y = (guest_output_height + 7) / 8;
          deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);

          if (use_fxaa) {
            // Make the FXAA source image readable and bind a separate
            // destination storage descriptor targeting the guest output image.
            PushImageMemoryBarrier(swap_fxaa_source_image_, guest_output_subresource_range,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            SubmitBarriers(true);
            swap_fxaa_source_stage_mask_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            swap_fxaa_source_access_mask_ = VK_ACCESS_SHADER_READ_BIT;
            swap_fxaa_source_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            swap_fxaa_source_image_submission_ = GetCurrentSubmission();

            if (scene_post) {
              if (scene_ao) {
                DispatchSwapAmbientOcclusion(ao_depth_view, camera, guest_output_width,
                                             guest_output_height, swap_frame_index);
              }
              VkDescriptorSet set = swap_scene_post_descriptor_sets_[swap_frame_index];
              // Without a HUD snapshot (fullscreen SMAA on menus), bind the swap
              // texture as the dummy snapshot so Changed() stays false.
              const VkImageView scene_view =
                  hud_snapshot_view != VK_NULL_HANDLE ? hud_snapshot_view : swap_texture_view;
              // Without occlusion, its bindings take the snapshot (never read).
              const VkImageView ao_view = scene_ao ? swap_ao_views_[swap_ao_current_] : scene_view;
              const VkImageView depth_view = scene_ao ? ao_depth_view : scene_view;
              VkDescriptorImageInfo infos[7] = {
                  {swap_sampler_linear_clamp_, swap_fxaa_source_image_view_,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                  {VK_NULL_HANDLE, swap_texture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                  {VK_NULL_HANDLE, scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                  {swap_sampler_linear_clamp_, scene_lut_view_,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                  {VK_NULL_HANDLE, vulkan_context.image_view(), VK_IMAGE_LAYOUT_GENERAL},
                  {VK_NULL_HANDLE, ao_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                  {VK_NULL_HANDLE, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
              };
              const VkDescriptorType types[7] = {
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
              VkWriteDescriptorSet writes[7] = {};
              for (uint32_t i = 0; i < 7; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = types[i];
                writes[i].pImageInfo = &infos[i];
              }
              dfn.vkUpdateDescriptorSets(device, 7, writes, 0, nullptr);
              deferred_command_buffer_.CmdVkBindDescriptorSets(
                  VK_PIPELINE_BIND_POINT_COMPUTE, swap_scene_post_pipeline_layout_, 0, 1, &set, 0,
                  nullptr);
              struct {
                uint32_t size[2];
                float size_inv[2];
                uint32_t flags;
                float lut_strength;
                float lut_scale;
                float lut_offset;
                uint32_t ao_size[2];
                float ao_strength;
                float depth_a;
                float depth_b;
              } constants = {
                  {guest_output_width, guest_output_height},
                  {1.0f / float(guest_output_width), 1.0f / float(guest_output_height)},
                  0,
                  float(REXCVAR_GET(scene_lut_strength)) / 100.0f,
                  float(scene_lut_size_ - 1) / float(scene_lut_size_),
                  0.5f / float(scene_lut_size_),
                  {swap_ao_width_, swap_ao_height_},
                  float(REXCVAR_GET(swap_ambient_occlusion_strength)) / 100.0f,
                  camera.depth_a,
                  camera.depth_b};
              if (scene_ao) constants.flags |= 16u;
              if (scene_ao && REXCVAR_GET(swap_ambient_occlusion_debug)) constants.flags |= 32u;
              if (fxaa_requested) {
                if (smaa_requested) {
                  constants.flags |= 64u;
                } else {
                  constants.flags |= 1u;
                  if (swap_post_effect == SwapPostEffect::kFxaaExtreme) constants.flags |= 2u;
                }
                if (!scene_fxaa) constants.flags |= 8u;
              }
              if (scene_lut_ready) constants.flags |= 4u;
              deferred_command_buffer_.CmdVkPushConstants(swap_scene_post_pipeline_layout_,
                                                          VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                                          sizeof(constants), &constants);
              BindExternalComputePipeline(swap_scene_post_pipeline_);
              deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);
            } else {
              VkDescriptorSet swap_descriptor_fxaa_source =
                  swap_descriptors_fxaa_source_[swap_frame_index];
              VkDescriptorImageInfo swap_descriptor_fxaa_source_image_info;
              swap_descriptor_fxaa_source_image_info.sampler = swap_sampler_linear_clamp_;
              swap_descriptor_fxaa_source_image_info.imageView = swap_fxaa_source_image_view_;
              swap_descriptor_fxaa_source_image_info.imageLayout =
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
              VkWriteDescriptorSet swap_descriptor_fxaa_source_write;
              swap_descriptor_fxaa_source_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
              swap_descriptor_fxaa_source_write.pNext = nullptr;
              swap_descriptor_fxaa_source_write.dstSet = swap_descriptor_fxaa_source;
              swap_descriptor_fxaa_source_write.dstBinding = 0;
              swap_descriptor_fxaa_source_write.dstArrayElement = 0;
              swap_descriptor_fxaa_source_write.descriptorCount = 1;
              swap_descriptor_fxaa_source_write.descriptorType =
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
              swap_descriptor_fxaa_source_write.pImageInfo = &swap_descriptor_fxaa_source_image_info;
              swap_descriptor_fxaa_source_write.pBufferInfo = nullptr;
              swap_descriptor_fxaa_source_write.pTexelBufferView = nullptr;
              dfn.vkUpdateDescriptorSets(device, 1, &swap_descriptor_fxaa_source_write, 0, nullptr);

              VkDescriptorSet swap_descriptor_fxaa_destination_storage =
                  swap_descriptors_fxaa_destination_storage_[swap_frame_index];
              VkDescriptorImageInfo swap_descriptor_fxaa_destination_storage_image_info;
              swap_descriptor_fxaa_destination_storage_image_info.sampler = VK_NULL_HANDLE;
              swap_descriptor_fxaa_destination_storage_image_info.imageView =
                  vulkan_context.image_view();
              swap_descriptor_fxaa_destination_storage_image_info.imageLayout =
                  VK_IMAGE_LAYOUT_GENERAL;
              VkWriteDescriptorSet swap_descriptor_fxaa_destination_storage_write =
                  swap_descriptor_destination_storage_write;
              swap_descriptor_fxaa_destination_storage_write.dstSet =
                  swap_descriptor_fxaa_destination_storage;
              swap_descriptor_fxaa_destination_storage_write.pImageInfo =
                  &swap_descriptor_fxaa_destination_storage_image_info;
              dfn.vkUpdateDescriptorSets(device, 1, &swap_descriptor_fxaa_destination_storage_write,
                                         0, nullptr);

              std::array<VkDescriptorSet, kSwapFxaaDescriptorSetCount> swap_fxaa_descriptor_sets{};
              swap_fxaa_descriptor_sets[kSwapFxaaDescriptorSetSource] = swap_descriptor_fxaa_source;
              swap_fxaa_descriptor_sets[kSwapFxaaDescriptorSetDestination] =
                  swap_descriptor_fxaa_destination_storage;
              deferred_command_buffer_.CmdVkBindDescriptorSets(
                  VK_PIPELINE_BIND_POINT_COMPUTE, swap_fxaa_pipeline_layout_, 0,
                  uint32_t(swap_fxaa_descriptor_sets.size()), swap_fxaa_descriptor_sets.data(), 0,
                  nullptr);
              SwapFxaaConstants swap_fxaa_constants = {
                  {guest_output_width, guest_output_height},
                  {1.0f / float(guest_output_width), 1.0f / float(guest_output_height)}};
              deferred_command_buffer_.CmdVkPushConstants(
                  swap_fxaa_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                  sizeof(swap_fxaa_constants), &swap_fxaa_constants);
              BindExternalComputePipeline(swap_post_effect == SwapPostEffect::kFxaaExtreme
                                              ? swap_fxaa_extreme_pipeline_
                                              : swap_fxaa_pipeline_);
              deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);
            }
          }

          // Off by default; after FXAA or the scene-only post, before the
          // HUD mask reads the image.
          if (REXCVAR_GET(swap_morphological_aa) &&
              EnsureSwapMorphologicalAa(guest_output_width, guest_output_height)) {
            DispatchSwapMorphologicalAa(
                vulkan_context.image(), vulkan_context.image_view(), swap_texture_view,
                REXCVAR_GET(swap_post_effect_scene_only) ? hud_snapshot_view : VK_NULL_HANDLE,
                guest_output_width, guest_output_height, swap_frame_index);
          }

          if ((hdr_active || hud_mask_wanted) && hud_snapshot_view != VK_NULL_HANDLE &&
              hud_snapshot_view != swap_texture_view && EnsureSwapHudMask()) {
            PushImageMemoryBarrier(vulkan_context.image(), guest_output_subresource_range,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            SubmitBarriers(true);
            VkDescriptorSet hud_mask_set = swap_hud_mask_descriptor_sets_[swap_frame_index];
            VkDescriptorImageInfo hud_mask_image_infos[3] = {
                {VK_NULL_HANDLE, swap_texture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, hud_snapshot_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, vulkan_context.image_view(), VK_IMAGE_LAYOUT_GENERAL},
            };
            VkWriteDescriptorSet hud_mask_writes[3] = {};
            for (uint32_t i = 0; i < 3; ++i) {
              hud_mask_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
              hud_mask_writes[i].dstSet = hud_mask_set;
              hud_mask_writes[i].dstBinding = i;
              hud_mask_writes[i].descriptorCount = 1;
              hud_mask_writes[i].descriptorType =
                  i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
              hud_mask_writes[i].pImageInfo = &hud_mask_image_infos[i];
            }
            dfn.vkUpdateDescriptorSets(device, 3, hud_mask_writes, 0, nullptr);
            deferred_command_buffer_.CmdVkBindDescriptorSets(
                VK_PIPELINE_BIND_POINT_COMPUTE, swap_hud_mask_pipeline_layout_, 0, 1,
                &hud_mask_set, 0, nullptr);
            const uint32_t hud_mask_size[2] = {guest_output_width, guest_output_height};
            deferred_command_buffer_.CmdVkPushConstants(swap_hud_mask_pipeline_layout_,
                                                        VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                                        sizeof(hud_mask_size), hud_mask_size);
            BindExternalComputePipeline(swap_hud_mask_pipeline_);
            deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);
          }

          // UP-1.2: the guest output without the HUD, for a temporal
          // upscaler: the scene before the HUD through the same gamma ramp,
          // then the HUD's coverage into its alpha. Not where a frame has no
          // snapshot (menus), whose guest output is all HUD.
          VkPipeline hudless_gamma_pipeline = use_pwl_gamma_ramp
                                                  ? swap_apply_gamma_compute_pwl_pipeline_
                                                  : swap_apply_gamma_compute_256_entry_table_pipeline_;
          if (hudless_wanted && hud_snapshot_view != VK_NULL_HANDLE &&
              hud_snapshot_view != swap_texture_view &&
              hudless_gamma_pipeline != VK_NULL_HANDLE && EnsureSwapHudless() &&
              vulkan_context.EnsureHudlessImage()) {
            const VkImage hudless_image = vulkan_context.hudless_image();
            const VkImageView hudless_view = vulkan_context.hudless_image_view();
            const bool hudless_written_before = vulkan_context.hudless_ever_written_previously();
            PushImageMemoryBarrier(
                hudless_image, guest_output_subresource_range,
                hudless_written_before ? ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask
                                       : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                hudless_written_before ? ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask
                                       : 0,
                VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            SubmitBarriers(true);
            VkDescriptorSet hudless_source_set = swap_hudless_source_sets_[swap_frame_index];
            VkDescriptorSet hudless_destination_set =
                swap_hudless_destination_sets_[swap_frame_index];
            VkDescriptorSet hudless_mask_set = swap_hudless_mask_sets_[swap_frame_index];
            VkDescriptorImageInfo hudless_infos[5] = {
                {VK_NULL_HANDLE, hud_snapshot_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, hudless_view, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, swap_texture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, hud_snapshot_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, hudless_view, VK_IMAGE_LAYOUT_GENERAL},
            };
            const VkDescriptorSet hudless_write_sets[5] = {
                hudless_source_set, hudless_destination_set, hudless_mask_set, hudless_mask_set,
                hudless_mask_set};
            const uint32_t hudless_write_bindings[5] = {0, 0, 0, 1, 2};
            VkWriteDescriptorSet hudless_writes[5] = {};
            for (uint32_t i = 0; i < 5; ++i) {
              hudless_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
              hudless_writes[i].dstSet = hudless_write_sets[i];
              hudless_writes[i].dstBinding = hudless_write_bindings[i];
              hudless_writes[i].descriptorCount = 1;
              hudless_writes[i].descriptorType = (i == 1 || i == 4)
                                                     ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                     : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
              hudless_writes[i].pImageInfo = &hudless_infos[i];
            }
            dfn.vkUpdateDescriptorSets(device, 5, hudless_writes, 0, nullptr);

            std::array<VkDescriptorSet, kSwapApplyGammaComputeDescriptorSetCount>
                hudless_gamma_sets{};
            hudless_gamma_sets[kSwapApplyGammaComputeDescriptorSetRamp] =
                swap_descriptors_gamma_ramp_[2 * gamma_ramp_frame_index_ref +
                                             uint32_t(use_pwl_gamma_ramp)];
            hudless_gamma_sets[kSwapApplyGammaComputeDescriptorSetSource] = hudless_source_set;
            hudless_gamma_sets[kSwapApplyGammaComputeDescriptorSetDestination] =
                hudless_destination_set;
            deferred_command_buffer_.CmdVkBindDescriptorSets(
                VK_PIPELINE_BIND_POINT_COMPUTE, swap_apply_gamma_compute_pipeline_layout_, 0,
                uint32_t(hudless_gamma_sets.size()), hudless_gamma_sets.data(), 0, nullptr);
            SwapApplyGammaConstants hudless_gamma_constants = {
                {guest_output_width, guest_output_height}};
            deferred_command_buffer_.CmdVkPushConstants(
                swap_apply_gamma_compute_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                sizeof(hudless_gamma_constants), &hudless_gamma_constants);
            BindExternalComputePipeline(hudless_gamma_pipeline);
            deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);

            PushImageMemoryBarrier(hudless_image, guest_output_subresource_range,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            SubmitBarriers(true);
            deferred_command_buffer_.CmdVkBindDescriptorSets(
                VK_PIPELINE_BIND_POINT_COMPUTE, swap_hud_mask_pipeline_layout_, 0, 1,
                &hudless_mask_set, 0, nullptr);
            const uint32_t hudless_mask_size[2] = {guest_output_width, guest_output_height};
            deferred_command_buffer_.CmdVkPushConstants(swap_hud_mask_pipeline_layout_,
                                                        VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                                        sizeof(hudless_mask_size),
                                                        hudless_mask_size);
            BindExternalComputePipeline(swap_hud_mask_pipeline_);
            deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);

            PushImageMemoryBarrier(hudless_image, guest_output_subresource_range,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                                   VK_ACCESS_SHADER_WRITE_BIT,
                                   ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                                   VK_IMAGE_LAYOUT_GENERAL,
                                   ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);
            vulkan_context.SetHudlessWritten();
          }

          // present_hdr_scene (SR-21): the scene's exposed luminance from
          // this frame's composite hook (scene_bloom.cpp), for the HDR
          // output's highlights, where it is the guest output's size.
          const SceneBloomImage& scene_hdr = scene_bloom_images_[kSceneHdrImage];
          if (hdr_active && scene_hdr_pending_) {
            // Once, so a game log says whether the HDR output has the scene.
            static bool logged = false;
            if (!logged) {
              logged = true;
              if (scene_hdr.width == guest_output_width && scene_hdr.height == guest_output_height)
                REXGPU_INFO("present_hdr_scene: engaged at {}x{}", scene_hdr.width,
                            scene_hdr.height);
              else
                REXGPU_INFO("present_hdr_scene: skipped, scene {}x{} vs guest output {}x{}",
                            scene_hdr.width, scene_hdr.height, guest_output_width,
                            guest_output_height);
            }
          }
          if (hdr_active && scene_hdr_pending_ && scene_hdr.image != VK_NULL_HANDLE &&
              scene_hdr.width == guest_output_width && scene_hdr.height == guest_output_height &&
              vulkan_context.EnsureHdrSceneImage()) {
            const VkImage dest = vulkan_context.hdr_scene_image();
            const VkImageSubresourceRange range = ui::vulkan::util::InitializeSubresourceRange();
            PushImageMemoryBarrier(scene_hdr.image, range, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            // Earlier paints may still read the previous contents.
            PushImageMemoryBarrier(dest, range, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            SubmitBarriers(true);
            VkImageCopy region = {};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstSubresource = region.srcSubresource;
            region.extent = {scene_hdr.width, scene_hdr.height, 1};
            deferred_command_buffer_.CmdVkCopyImage(scene_hdr.image,
                                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dest,
                                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
            PushImageMemoryBarrier(scene_hdr.image, range, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            PushImageMemoryBarrier(
                dest, range, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            SubmitBarriers(true);
            vulkan_context.SetHdrSceneWritten();
          }
          scene_hdr_pending_ = false;

          // Phase 4: Native ForzaTech depth + per-pixel motion vector export
          // for ShiftGlue's temporal upscalers (DLSS, FSR 2, FSR 3.1.4, Native TAA).
          if (native_res.active && camera_wanted && native_res.depth_view != 0 &&
              native_res.motion_view != 0 && EnsureNativeCameraConvert() &&
              vulkan_context.EnsureCameraImages()) {
            const bool camera_written_before = vulkan_context.camera_ever_written_previously();
            for (VkImage image : {vulkan_context.depth_image(), vulkan_context.motion_image()}) {
              PushImageMemoryBarrier(
                  image, guest_output_subresource_range,
                  camera_written_before ? ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask
                                        : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  camera_written_before ? ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask
                                        : 0,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            }
            SubmitBarriers(true);
            DispatchNativeCameraConvert(reinterpret_cast<VkImageView>(native_res.depth_view),
                                        reinterpret_cast<VkImageView>(native_res.motion_view),
                                        vulkan_context.depth_image_view(),
                                        vulkan_context.motion_image_view(), guest_output_width,
                                        guest_output_height, swap_frame_index);
            for (VkImage image : {vulkan_context.depth_image(), vulkan_context.motion_image()}) {
              PushImageMemoryBarrier(image, guest_output_subresource_range,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                                     VK_ACCESS_SHADER_WRITE_BIT,
                                     ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);
            }
            ui::UpscalerCamera upscaler_camera;
            upscaler_camera.near_plane = native_res.near_plane;
            upscaler_camera.far_plane = native_res.far_plane;
            upscaler_camera.fov_y = native_res.fov_y;
            upscaler_camera.cut = native_res.cut;
            upscaler_camera.jitter_x = native_res.jitter_x;
            upscaler_camera.jitter_y = native_res.jitter_y;
            vulkan_context.SetCameraWritten(upscaler_camera);
          } else if (camera_depth_view != VK_NULL_HANDLE && EnsureSwapCamera() &&
              vulkan_context.EnsureCameraImages()) {
            const bool camera_written_before = vulkan_context.camera_ever_written_previously();
            for (VkImage image : {vulkan_context.depth_image(), vulkan_context.motion_image(),
                                  vulkan_context.reactive_image()}) {
              PushImageMemoryBarrier(
                  image, guest_output_subresource_range,
                  camera_written_before ? ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask
                                        : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  camera_written_before ? ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask
                                        : 0,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            }
            SubmitBarriers(true);
            VkDescriptorSet camera_set = swap_camera_sets_[swap_frame_index];
            // UP-1.7: the object slots the scene's draws wrote, made
            // readable (or, the first time, initialised: no objects).
            const VkImageSubresourceRange object_slot_range =
                ui::vulkan::util::InitializeSubresourceRange();
            const bool object_slots_readable = object_slot_image_initialized_;
            for (VkImage slot_image : {object_slot_image_, reactive_image_}) {
              if (object_slots_readable) {
                PushImageMemoryBarrier(
                    slot_image, object_slot_range, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
              } else {
                PushImageMemoryBarrier(
                    slot_image, object_slot_range, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
              }
            }
            SubmitBarriers(true);
            const std::vector<std::array<float, 16>>& object_table =
                fh1_native_executor_->object_reprojections_ready();
            const uint32_t object_count =
                object_slots_readable
                    ? uint32_t(std::min<size_t>(object_table.size(),
                                                Fh1NativeExecutor::kMaxObjectSlots))
                    : 0;
            if (object_count) {
              std::memcpy(swap_object_table_mappings_[swap_frame_index], object_table.data(),
                          sizeof(float) * 16 * object_count);
              ui::vulkan::util::FlushMappedMemoryRange(
                  GetVulkanDevice(), swap_object_table_memories_[swap_frame_index],
                  swap_object_table_memory_types_[swap_frame_index]);
            }
            VkDescriptorImageInfo camera_infos[7] = {
                {VK_NULL_HANDLE, camera_depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, vulkan_context.depth_image_view(), VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, vulkan_context.motion_image_view(), VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, object_slot_image_view_, VK_IMAGE_LAYOUT_GENERAL},
                {},
                {VK_NULL_HANDLE, reactive_image_view_, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, vulkan_context.reactive_image_view(), VK_IMAGE_LAYOUT_GENERAL},
            };
            const VkDescriptorBufferInfo object_table_info = {
                swap_object_table_buffers_[swap_frame_index], 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet camera_writes[7] = {};
            for (uint32_t i = 0; i < 7; ++i) {
              camera_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
              camera_writes[i].dstSet = camera_set;
              camera_writes[i].dstBinding = i;
              camera_writes[i].descriptorCount = 1;
              camera_writes[i].descriptorType = i == 4 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                                : i    ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                       : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
              if (i == 4) {
                camera_writes[i].pBufferInfo = &object_table_info;
              } else {
                camera_writes[i].pImageInfo = &camera_infos[i];
              }
            }
            dfn.vkUpdateDescriptorSets(device, 7, camera_writes, 0, nullptr);
            deferred_command_buffer_.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                                             swap_camera_pipeline_layout_, 0, 1,
                                                             &camera_set, 0, nullptr);
            struct {
              float reprojection[16];
              uint32_t size[2];
              float size_inv[2];
              uint32_t object_count;
              float object_depth_scale;
              float reactive_strength;
            } camera_constants;
            std::memcpy(camera_constants.reprojection, camera.reprojection,
                        sizeof(camera_constants.reprojection));
            camera_constants.size[0] = guest_output_width;
            camera_constants.size[1] = guest_output_height;
            camera_constants.size_inv[0] = 1.0f / float(guest_output_width);
            camera_constants.size_inv[1] = 1.0f / float(guest_output_height);
            camera_constants.object_count =
                object_count | uint32_t(REXCVAR_GET(present_upscaler_object_debug) == 1) << 16 |
                uint32_t(!camera.depth_matrix_flipped && camera.depth_b > 0.0f) << 17 |
                uint32_t(!REXCVAR_GET(present_upscaler_reactive_depth_test)) << 18 |
                uint32_t(REXCVAR_GET(present_upscaler_object_debug) == 2) << 19;
            // SR-23: the mask is given to the upscaler only with listed
            // shaders, so without them it sees what it did before.
            const bool reactive_listed = ReactiveShadersListed();
            camera_constants.reactive_strength =
                reactive_listed && object_slots_readable
                    ? float(REXCVAR_GET(present_upscaler_reactive_strength))
                    : 0.0f;
            if ((frame_current_ % 600) == 0) {
              REXGPU_INFO("Object motion: {} slots, {} slot draws, {} without the variant",
                          object_count, object_slot_draws_, object_slot_fallback_draws_);
              if (reactive_listed) {
                REXGPU_INFO("Reactive mask: {} marked draws", reactive_draws_);
              }
            }
            reactive_draws_ = 0;
            camera_constants.object_depth_scale = fh1_native_executor_->camera_depth_scale();
            object_slot_draws_ = 0;
            object_slot_fallback_draws_ = 0;
            deferred_command_buffer_.CmdVkPushConstants(swap_camera_pipeline_layout_,
                                                        VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                                        sizeof(camera_constants),
                                                        &camera_constants);
            BindExternalComputePipeline(swap_camera_pipeline_);
            deferred_command_buffer_.CmdVkDispatch((guest_output_width + 7) / 8,
                                                   (guest_output_height + 7) / 8, 1);
            // Cleared for the next frame's scene (and its reactive marks).
            for (VkImage slot_image : {object_slot_image_, reactive_image_}) {
              PushImageMemoryBarrier(
                  slot_image, object_slot_range, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
            }
            SubmitBarriers(true);
            const VkClearColorValue object_slot_clear = {};
            for (VkImage slot_image : {object_slot_image_, reactive_image_}) {
              deferred_command_buffer_.CmdVkClearColorImage(
                  slot_image, VK_IMAGE_LAYOUT_GENERAL, &object_slot_clear, 1, &object_slot_range);
              PushImageMemoryBarrier(
                  slot_image, object_slot_range, VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
            }
            object_slot_image_initialized_ = true;
            for (VkImage image : {vulkan_context.depth_image(), vulkan_context.motion_image(),
                                  vulkan_context.reactive_image()}) {
              PushImageMemoryBarrier(image, guest_output_subresource_range,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                                     VK_ACCESS_SHADER_WRITE_BIT,
                                     ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);
            }
            ui::UpscalerCamera upscaler_camera;
            upscaler_camera.near_plane = camera.near_plane;
            upscaler_camera.far_plane = camera.far_plane;
            upscaler_camera.fov_y = camera.fov_y;
            upscaler_camera.cut = camera.cut;
            upscaler_camera.jitter_x = camera.jitter_x;
            upscaler_camera.jitter_y = camera.jitter_y;
            upscaler_camera.reactive = reactive_listed && object_slots_readable;
            vulkan_context.SetCameraWritten(upscaler_camera);
          }

          // Insert the release barrier.
          PushImageMemoryBarrier(vulkan_context.image(), guest_output_subresource_range,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                                 VK_IMAGE_LAYOUT_GENERAL,
                                 ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);
        } else {
          // Make sure a framebuffer is available for the current guest output
          // image version.
          size_t swap_framebuffer_index = SIZE_MAX;
          size_t swap_framebuffer_new_index = SIZE_MAX;
          // Try to find the existing framebuffer for the current guest output
          // image version, or an unused (without an existing framebuffer, or
          // with one, but that has never actually been used dynamically) slot.
          for (size_t i = 0; i < swap_framebuffers_.size(); ++i) {
            const SwapFramebuffer& existing_swap_framebuffer = swap_framebuffers_[i];
            if (existing_swap_framebuffer.framebuffer != VK_NULL_HANDLE &&
                existing_swap_framebuffer.version == guest_output_image_version) {
              swap_framebuffer_index = i;
              break;
            }
            if (existing_swap_framebuffer.framebuffer == VK_NULL_HANDLE ||
                !existing_swap_framebuffer.last_submission) {
              swap_framebuffer_new_index = i;
            }
          }
          if (swap_framebuffer_index == SIZE_MAX) {
            if (swap_framebuffer_new_index == SIZE_MAX) {
              // Replace the earliest used framebuffer.
              swap_framebuffer_new_index = 0;
              for (size_t i = 1; i < swap_framebuffers_.size(); ++i) {
                if (swap_framebuffers_[i].last_submission <
                    swap_framebuffers_[swap_framebuffer_new_index].last_submission) {
                  swap_framebuffer_new_index = i;
                }
              }
            }
            swap_framebuffer_index = swap_framebuffer_new_index;
            SwapFramebuffer& new_swap_framebuffer = swap_framebuffers_[swap_framebuffer_new_index];
            if (new_swap_framebuffer.framebuffer != VK_NULL_HANDLE) {
              if (submission_completed_ >= new_swap_framebuffer.last_submission) {
                dfn.vkDestroyFramebuffer(device, new_swap_framebuffer.framebuffer, nullptr);
              } else {
                destroy_framebuffers_.emplace_back(new_swap_framebuffer.last_submission,
                                                   new_swap_framebuffer.framebuffer);
              }
              new_swap_framebuffer.framebuffer = VK_NULL_HANDLE;
            }
            VkImageView guest_output_image_view = vulkan_context.image_view();
            VkFramebufferCreateInfo swap_framebuffer_create_info;
            swap_framebuffer_create_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            swap_framebuffer_create_info.pNext = nullptr;
            swap_framebuffer_create_info.flags = 0;
            swap_framebuffer_create_info.renderPass = swap_apply_gamma_render_pass_;
            swap_framebuffer_create_info.attachmentCount = 1;
            swap_framebuffer_create_info.pAttachments = &guest_output_image_view;
            swap_framebuffer_create_info.width = guest_output_width;
            swap_framebuffer_create_info.height = guest_output_height;
            swap_framebuffer_create_info.layers = 1;
            if (dfn.vkCreateFramebuffer(device, &swap_framebuffer_create_info, nullptr,
                                        &new_swap_framebuffer.framebuffer) != VK_SUCCESS) {
              REXGPU_ERROR("Failed to create the Vulkan framebuffer for presentation");
              return false;
            }
            new_swap_framebuffer.version = guest_output_image_version;
            // The actual submission index will be set if the framebuffer is
            // actually used, not dropped due to some error.
            new_swap_framebuffer.last_submission = 0;
          }

          if (vulkan_context.image_ever_written_previously()) {
            // Insert a barrier after the last presenter's usage of the guest
            // output image. Will be overwriting all the contents, so oldLayout
            // layout is UNDEFINED. The render pass will do the layout
            // transition, but newLayout must not be UNDEFINED.
            PushImageMemoryBarrier(vulkan_context.image(), guest_output_subresource_range,
                                   ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
          }

          // End the current render pass before inserting barriers and starting
          // a new one, and insert the barrier.
          SubmitBarriers(true);

          SwapFramebuffer& swap_framebuffer = swap_framebuffers_[swap_framebuffer_index];
          swap_framebuffer.last_submission = GetCurrentSubmission();

          VkRenderPassBeginInfo render_pass_begin_info;
          render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
          render_pass_begin_info.pNext = nullptr;
          render_pass_begin_info.renderPass = swap_apply_gamma_render_pass_;
          render_pass_begin_info.framebuffer = swap_framebuffer.framebuffer;
          render_pass_begin_info.renderArea.offset.x = 0;
          render_pass_begin_info.renderArea.offset.y = 0;
          render_pass_begin_info.renderArea.extent.width = guest_output_width;
          render_pass_begin_info.renderArea.extent.height = guest_output_height;
          render_pass_begin_info.clearValueCount = 0;
          render_pass_begin_info.pClearValues = nullptr;
          deferred_command_buffer_.CmdVkBeginRenderPass(&render_pass_begin_info,
                                                        VK_SUBPASS_CONTENTS_INLINE);

          VkViewport viewport;
          viewport.x = 0.0f;
          viewport.y = 0.0f;
          viewport.width = float(guest_output_width);
          viewport.height = float(guest_output_height);
          viewport.minDepth = 0.0f;
          viewport.maxDepth = 1.0f;
          SetViewport(viewport);
          VkRect2D scissor;
          scissor.offset.x = 0;
          scissor.offset.y = 0;
          scissor.extent.width = guest_output_width;
          scissor.extent.height = guest_output_height;
          SetScissor(scissor);

          VkPipeline swap_apply_gamma_pipeline = use_pwl_gamma_ramp
                                                     ? swap_apply_gamma_pwl_pipeline_
                                                     : swap_apply_gamma_256_entry_table_pipeline_;
          if (!vulkan_device->properties().imageViewFormatSwizzle && swap_source_needs_rb_swap) {
            VkPipeline swap_apply_gamma_rb_swap_pipeline =
                use_pwl_gamma_ramp ? swap_apply_gamma_pwl_rb_swap_pipeline_
                                   : swap_apply_gamma_256_entry_table_rb_swap_pipeline_;
            if (swap_apply_gamma_rb_swap_pipeline != VK_NULL_HANDLE) {
              swap_apply_gamma_pipeline = swap_apply_gamma_rb_swap_pipeline;
            } else {
              static bool swap_rb_swap_fallback_missing_logged = false;
              if (!swap_rb_swap_fallback_missing_logged) {
                swap_rb_swap_fallback_missing_logged = true;
                REXGPU_WARN(
                    "Vulkan imageViewFormatSwizzle is unavailable and the "
                    "swap source needs red/blue swizzle, but the graphics "
                    "fallback RB-swap shader pipeline is unavailable");
              }
            }
          }
          BindExternalGraphicsPipeline(swap_apply_gamma_pipeline);

          std::array<VkDescriptorSet, kSwapApplyGammaDescriptorSetCount> swap_descriptor_sets{};
          swap_descriptor_sets[kSwapApplyGammaDescriptorSetRamp] =
              swap_descriptors_gamma_ramp_[2 * gamma_ramp_frame_index_ref +
                                           uint32_t(use_pwl_gamma_ramp)];
          swap_descriptor_sets[kSwapApplyGammaDescriptorSetSource] = swap_descriptor_source;
          deferred_command_buffer_.CmdVkBindDescriptorSets(
              VK_PIPELINE_BIND_POINT_GRAPHICS, swap_apply_gamma_pipeline_layout_, 0,
              uint32_t(swap_descriptor_sets.size()), swap_descriptor_sets.data(), 0, nullptr);

          deferred_command_buffer_.CmdVkDraw(3, 1, 0, 0);
          deferred_command_buffer_.CmdVkEndRenderPass();

          // Insert the release barrier.
          PushImageMemoryBarrier(vulkan_context.image(), guest_output_subresource_range,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                 ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);
        }

        // Close Present/Composite GPU timing bracket before submission.
        if (frame_timing_query_pool_ != VK_NULL_HANDLE) {
          FrameTimingSlot& pslot = frame_timing_slots_[frame_current_ % kMaxFramesInFlight];
          if (pslot.started && pslot.present_timed && !pslot.submission) {
            const uint32_t pbase =
                uint32_t(frame_current_ % kMaxFramesInFlight) * kFrameTimingQueriesPerFrame;
            deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                                         frame_timing_query_pool_, pbase + 5u);
          }
        }
        // Need to submit all the commands before giving the image back to the
        // presenter so it can submit its own commands for displaying it to the
        // queue, and also need to submit the release barrier.
        EndSubmission(true);

        // Notify the host of the presented guest output, as the D3D12 backend
        // does (render tests count frames and capture here).
        if (auto renderer = graphics_system_->native_guest_output_renderer().Get()) {
          system::NativeGuestOutputRenderContext native_context;
          native_context.backend = system::NativeGuestOutputBackend::kVulkan;
          native_context.phase = system::NativeGuestOutputPhase::kPresented;
          native_context.guest_output_width = guest_output_width;
          native_context.guest_output_height = guest_output_height;
          native_context.display_width = display_width;
          native_context.display_height = display_height;
          native_context.output_format = uint32_t(ui::vulkan::VulkanPresenter::kGuestOutputFormat);
          native_context.device = device;
          native_context.command_context = this;
          native_context.guest_output = vulkan_context.image();
          native_context.guest_output_state =
              uint32_t(ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);
          native_context.submission = GetCurrentSubmission();
          native_context.completed_submission = GetCompletedSubmission();
          native_context.frame_sequence = presented_output_frames_;
          native_context.use_pwl_gamma_ramp = use_pwl_gamma_ramp;
          if (present_deferred_presenter_) {
            // After the image is published, as when the swap waited.
            pending_present_notify_ = [renderer, native_context]() { renderer(native_context); };
          } else {
            renderer(native_context);
          }
        }
        ++presented_output_frames_;
        return true;
      },
      native_res.pre_scaled_render, force_letterbox);

  // End the frame even if did not present for any reason (the image refresher
  // was not called), to prevent leaking per-frame resources.
  swap_gpu_timing.End();
  EndSubmission(true);
  if (has_active_bridge && active_bridge.on_finish_swap) {
    // Ensure lockstep dual-capture (compare_mode == 3 or 5) has finished async present publication
    // before waking WaitForDualCaptureReady.
    if (native_res.active && (native_res.compare_mode == 3u || native_res.compare_mode == 5u)) {
      AwaitSubmissionWorker();
    }
    active_bridge.on_finish_swap(active_bridge.user, observation_frame_sequence_);
  }
}

bool VulkanCommandProcessor::PushBufferMemoryBarrier(
    VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkPipelineStageFlags src_stage_mask,
    VkPipelineStageFlags dst_stage_mask, VkAccessFlags src_access_mask,
    VkAccessFlags dst_access_mask, uint32_t src_queue_family_index, uint32_t dst_queue_family_index,
    bool skip_if_equal) {
  if (skip_if_equal && src_stage_mask == dst_stage_mask && src_access_mask == dst_access_mask &&
      src_queue_family_index == dst_queue_family_index) {
    return false;
  }

  // Separate different barriers for overlapping buffer ranges into different
  // pipeline barrier commands.
  for (const VkBufferMemoryBarrier& other_buffer_memory_barrier :
       pending_barriers_buffer_memory_barriers_) {
    if (other_buffer_memory_barrier.buffer != buffer ||
        (size != VK_WHOLE_SIZE && offset + size <= other_buffer_memory_barrier.offset) ||
        (other_buffer_memory_barrier.size != VK_WHOLE_SIZE &&
         other_buffer_memory_barrier.offset + other_buffer_memory_barrier.size <= offset)) {
      continue;
    }
    if (other_buffer_memory_barrier.offset == offset && other_buffer_memory_barrier.size == size &&
        other_buffer_memory_barrier.srcAccessMask == src_access_mask &&
        other_buffer_memory_barrier.dstAccessMask == dst_access_mask &&
        other_buffer_memory_barrier.srcQueueFamilyIndex == src_queue_family_index &&
        other_buffer_memory_barrier.dstQueueFamilyIndex == dst_queue_family_index) {
      // The barrier is already pending.
      current_pending_barrier_.src_stage_mask |= src_stage_mask;
      current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
      return true;
    }
    SplitPendingBarrier();
    break;
  }

  current_pending_barrier_.src_stage_mask |= src_stage_mask;
  current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
  VkBufferMemoryBarrier& buffer_memory_barrier =
      pending_barriers_buffer_memory_barriers_.emplace_back();
  buffer_memory_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  buffer_memory_barrier.pNext = nullptr;
  buffer_memory_barrier.srcAccessMask = src_access_mask;
  buffer_memory_barrier.dstAccessMask = dst_access_mask;
  buffer_memory_barrier.srcQueueFamilyIndex = src_queue_family_index;
  buffer_memory_barrier.dstQueueFamilyIndex = dst_queue_family_index;
  buffer_memory_barrier.buffer = buffer;
  buffer_memory_barrier.offset = offset;
  buffer_memory_barrier.size = size;
  return true;
}

bool VulkanCommandProcessor::PushImageMemoryBarrier(
    VkImage image, const VkImageSubresourceRange& subresource_range,
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask, VkImageLayout old_layout,
    VkImageLayout new_layout, uint32_t src_queue_family_index, uint32_t dst_queue_family_index,
    bool skip_if_equal) {
  if (skip_if_equal && src_stage_mask == dst_stage_mask && src_access_mask == dst_access_mask &&
      old_layout == new_layout && src_queue_family_index == dst_queue_family_index) {
    return false;
  }

  // Separate different barriers for overlapping image subresource ranges into
  // different pipeline barrier commands.
  for (const VkImageMemoryBarrier& other_image_memory_barrier :
       pending_barriers_image_memory_barriers_) {
    if (other_image_memory_barrier.image != image ||
        !(other_image_memory_barrier.subresourceRange.aspectMask & subresource_range.aspectMask) ||
        (subresource_range.levelCount != VK_REMAINING_MIP_LEVELS &&
         subresource_range.baseMipLevel + subresource_range.levelCount <=
             other_image_memory_barrier.subresourceRange.baseMipLevel) ||
        (other_image_memory_barrier.subresourceRange.levelCount != VK_REMAINING_MIP_LEVELS &&
         other_image_memory_barrier.subresourceRange.baseMipLevel +
                 other_image_memory_barrier.subresourceRange.levelCount <=
             subresource_range.baseMipLevel) ||
        (subresource_range.layerCount != VK_REMAINING_ARRAY_LAYERS &&
         subresource_range.baseArrayLayer + subresource_range.layerCount <=
             other_image_memory_barrier.subresourceRange.baseArrayLayer) ||
        (other_image_memory_barrier.subresourceRange.layerCount != VK_REMAINING_ARRAY_LAYERS &&
         other_image_memory_barrier.subresourceRange.baseArrayLayer +
                 other_image_memory_barrier.subresourceRange.layerCount <=
             subresource_range.baseArrayLayer)) {
      continue;
    }
    if (other_image_memory_barrier.subresourceRange.aspectMask == subresource_range.aspectMask &&
        other_image_memory_barrier.subresourceRange.baseMipLevel ==
            subresource_range.baseMipLevel &&
        other_image_memory_barrier.subresourceRange.levelCount == subresource_range.levelCount &&
        other_image_memory_barrier.subresourceRange.baseArrayLayer ==
            subresource_range.baseArrayLayer &&
        other_image_memory_barrier.subresourceRange.layerCount == subresource_range.layerCount &&
        other_image_memory_barrier.srcAccessMask == src_access_mask &&
        other_image_memory_barrier.dstAccessMask == dst_access_mask &&
        other_image_memory_barrier.oldLayout == old_layout &&
        other_image_memory_barrier.newLayout == new_layout &&
        other_image_memory_barrier.srcQueueFamilyIndex == src_queue_family_index &&
        other_image_memory_barrier.dstQueueFamilyIndex == dst_queue_family_index) {
      // The barrier is already pending.
      current_pending_barrier_.src_stage_mask |= src_stage_mask;
      current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
      return true;
    }
    SplitPendingBarrier();
    break;
  }

  current_pending_barrier_.src_stage_mask |= src_stage_mask;
  current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
  VkImageMemoryBarrier& image_memory_barrier =
      pending_barriers_image_memory_barriers_.emplace_back();
  image_memory_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  image_memory_barrier.pNext = nullptr;
  image_memory_barrier.srcAccessMask = src_access_mask;
  image_memory_barrier.dstAccessMask = dst_access_mask;
  image_memory_barrier.oldLayout = old_layout;
  image_memory_barrier.newLayout = new_layout;
  image_memory_barrier.srcQueueFamilyIndex = src_queue_family_index;
  image_memory_barrier.dstQueueFamilyIndex = dst_queue_family_index;
  image_memory_barrier.image = image;
  image_memory_barrier.subresourceRange = subresource_range;
  return true;
}

bool VulkanCommandProcessor::SubmitBarriers(bool force_end_render_pass,
                                            std::source_location caller) {
  assert_true(submission_open_);
  SplitPendingBarrier();
  if (pending_barriers_.empty()) {
    if (force_end_render_pass) {
      EndRenderPass(caller);
    }
    return false;
  }
  EndRenderPass(caller);
  barrier_batch_count_ += pending_barriers_.size();
  if (REXCVAR_GET(gpu_barrier_census)) {
    for (auto it = pending_barriers_.cbegin(); it != pending_barriers_.cend(); ++it) {
      auto it_next = std::next(it);
      const bool last = it_next == pending_barriers_.cend();
      const size_t buffer_end =
          last ? pending_barriers_buffer_memory_barriers_.size() : it_next->buffer_memory_barriers_offset;
      const size_t image_end =
          last ? pending_barriers_image_memory_barriers_.size() : it_next->image_memory_barriers_offset;
      uint32_t src_access = 0, dst_access = 0;
      for (size_t i = it->buffer_memory_barriers_offset; i < buffer_end; ++i) {
        src_access |= pending_barriers_buffer_memory_barriers_[i].srcAccessMask;
        dst_access |= pending_barriers_buffer_memory_barriers_[i].dstAccessMask;
      }
      for (size_t i = it->image_memory_barriers_offset; i < image_end; ++i) {
        src_access |= pending_barriers_image_memory_barriers_[i].srcAccessMask;
        dst_access |= pending_barriers_image_memory_barriers_[i].dstAccessMask;
      }
      std::string caller_name = caller.function_name();
      const size_t paren = caller_name.find('(');
      if (paren != std::string::npos) caller_name.resize(paren);
      const size_t space = caller_name.rfind(' ');
      if (space != std::string::npos) caller_name.erase(0, space + 1);
      ++barrier_census_[fmt::format("{} stages {:X}>{:X} access {:X}>{:X} buffers {} images {}",
                                    caller_name, uint32_t(it->src_stage_mask),
                                    uint32_t(it->dst_stage_mask), src_access, dst_access,
                                    buffer_end - it->buffer_memory_barriers_offset,
                                    image_end - it->image_memory_barriers_offset)];
    }
  }
  for (auto it = pending_barriers_.cbegin(); it != pending_barriers_.cend(); ++it) {
    auto it_next = std::next(it);
    bool is_last = it_next == pending_barriers_.cend();
    // .data() + offset, not &[offset], for buffer and image barriers, because
    // if there are no buffer or image memory barriers in the last pipeline
    // barriers, the offsets may be equal to the sizes of the vectors.
    deferred_command_buffer_.CmdVkPipelineBarrier(
        it->src_stage_mask ? it->src_stage_mask : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        it->dst_stage_mask ? it->dst_stage_mask : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
        nullptr,
        uint32_t((is_last ? pending_barriers_buffer_memory_barriers_.size()
                          : it_next->buffer_memory_barriers_offset) -
                 it->buffer_memory_barriers_offset),
        pending_barriers_buffer_memory_barriers_.data() + it->buffer_memory_barriers_offset,
        uint32_t((is_last ? pending_barriers_image_memory_barriers_.size()
                          : it_next->image_memory_barriers_offset) -
                 it->image_memory_barriers_offset),
        pending_barriers_image_memory_barriers_.data() + it->image_memory_barriers_offset);
  }
  pending_barriers_.clear();
  pending_barriers_buffer_memory_barriers_.clear();
  pending_barriers_image_memory_barriers_.clear();
  current_pending_barrier_.buffer_memory_barriers_offset = 0;
  current_pending_barrier_.image_memory_barriers_offset = 0;
  return true;
}

void VulkanCommandProcessor::SubmitBarriersAndEnterRenderTargetCacheRenderPass(
    VkRenderPass render_pass, const VulkanRenderTargetCache::Framebuffer* framebuffer) {
  SubmitBarriers(false);
  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  bool use_dynamic_rendering =
      REXCVAR_GET(vulkan_dynamic_rendering) && vulkan_device->properties().dynamicRendering;

  if (use_dynamic_rendering) {
    if (in_render_pass_ && current_framebuffer_ == framebuffer &&
        current_render_pass_ == VK_NULL_HANDLE) {
      return;
    }
  } else {
    if (current_render_pass_ == render_pass && current_framebuffer_ == framebuffer) {
      return;
    }
  }

  if (in_render_pass_) {
    if (use_dynamic_rendering) {
      deferred_command_buffer_.CmdVkEndRendering();
    } else {
      deferred_command_buffer_.CmdVkEndRenderPass();
    }
    in_render_pass_ = false;
  }
  PERF_counter_inc(kGpuRenderings);

  current_render_pass_ = use_dynamic_rendering ? VK_NULL_HANDLE : render_pass;
  current_framebuffer_ = framebuffer;

  if (use_dynamic_rendering) {
    VkRenderingAttachmentInfo color_attachments[xenos::kMaxColorRenderTargets];
    VkRenderingAttachmentInfo depth_attachment;
    VkRenderingAttachmentInfo stencil_attachment;
    uint32_t color_attachment_count = 0;
    render_target_cache_->GetLastUpdateRenderingAttachments(
        color_attachments, &color_attachment_count, &depth_attachment, &stencil_attachment);
    bool has_depth = depth_attachment.sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    bool has_stencil = stencil_attachment.sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.pNext = nullptr;
    rendering_info.flags = 0;
    rendering_info.renderArea.offset.x = 0;
    rendering_info.renderArea.offset.y = 0;
    rendering_info.renderArea.extent = framebuffer->host_extent;
    rendering_info.layerCount = 1;
    rendering_info.viewMask = 0;
    rendering_info.colorAttachmentCount = color_attachment_count;
    rendering_info.pColorAttachments = color_attachment_count ? color_attachments : nullptr;
    rendering_info.pDepthAttachment = has_depth ? &depth_attachment : nullptr;
    rendering_info.pStencilAttachment = has_stencil ? &stencil_attachment : nullptr;
    deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  } else {
    VkRenderPassBeginInfo render_pass_begin_info;
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.pNext = nullptr;
    render_pass_begin_info.renderPass = render_pass;
    render_pass_begin_info.framebuffer = framebuffer->framebuffer;
    render_pass_begin_info.renderArea.offset.x = 0;
    render_pass_begin_info.renderArea.offset.y = 0;
    // TODO(Triang3l): Actual dirty width / height in the deferred command
    // buffer.
    render_pass_begin_info.renderArea.extent = framebuffer->host_extent;
    render_pass_begin_info.clearValueCount = 0;
    render_pass_begin_info.pClearValues = nullptr;
    deferred_command_buffer_.CmdVkBeginRenderPass(&render_pass_begin_info,
                                                  VK_SUBPASS_CONTENTS_INLINE);
  }
  in_render_pass_ = true;
#if defined(REXGPU_FH1_ORDERED_CENSUS)
  ++ordered_census_pass_;
#endif
}

void VulkanCommandProcessor::SubmitBarriersAndEnterRenderTargetCacheRenderPass(
    VkRenderPass render_pass, const VulkanRenderTargetCache::Framebuffer* framebuffer,
    VkImageView transfer_dest_view, bool transfer_dest_is_depth) {
  SubmitBarriers(false);
  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  bool use_dynamic_rendering =
      REXCVAR_GET(vulkan_dynamic_rendering) && vulkan_device->properties().dynamicRendering;

  if (use_dynamic_rendering) {
    if (in_render_pass_ && current_framebuffer_ == framebuffer &&
        current_render_pass_ == VK_NULL_HANDLE) {
      return;
    }
  } else {
    if (current_render_pass_ == render_pass && current_framebuffer_ == framebuffer) {
      return;
    }
  }

  if (in_render_pass_) {
    if (use_dynamic_rendering) {
      deferred_command_buffer_.CmdVkEndRendering();
    } else {
      deferred_command_buffer_.CmdVkEndRenderPass();
    }
    in_render_pass_ = false;
  }
  PERF_counter_inc(kGpuRenderings);

  current_render_pass_ = use_dynamic_rendering ? VK_NULL_HANDLE : render_pass;
  current_framebuffer_ = framebuffer;

  if (use_dynamic_rendering) {
    VkRenderingAttachmentInfo color_attachment = {};
    VkRenderingAttachmentInfo depth_attachment = {};
    VkRenderingAttachmentInfo stencil_attachment = {};

    if (transfer_dest_is_depth) {
      depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      depth_attachment.pNext = nullptr;
      depth_attachment.imageView = transfer_dest_view;
      depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      depth_attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      depth_attachment.resolveImageView = VK_NULL_HANDLE;
      depth_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      depth_attachment.clearValue = {};
      stencil_attachment = depth_attachment;
    } else {
      color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      color_attachment.pNext = nullptr;
      color_attachment.imageView = transfer_dest_view;
      color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      color_attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      color_attachment.resolveImageView = VK_NULL_HANDLE;
      color_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      color_attachment.clearValue = {};
    }

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.pNext = nullptr;
    rendering_info.flags = 0;
    rendering_info.renderArea.offset.x = 0;
    rendering_info.renderArea.offset.y = 0;
    rendering_info.renderArea.extent = framebuffer->host_extent;
    rendering_info.layerCount = 1;
    rendering_info.viewMask = 0;
    rendering_info.colorAttachmentCount = transfer_dest_is_depth ? 0 : 1;
    rendering_info.pColorAttachments = transfer_dest_is_depth ? nullptr : &color_attachment;
    rendering_info.pDepthAttachment = transfer_dest_is_depth ? &depth_attachment : nullptr;
    rendering_info.pStencilAttachment = transfer_dest_is_depth ? &stencil_attachment : nullptr;
    deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  } else {
    VkRenderPassBeginInfo render_pass_begin_info;
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.pNext = nullptr;
    render_pass_begin_info.renderPass = render_pass;
    render_pass_begin_info.framebuffer = framebuffer->framebuffer;
    render_pass_begin_info.renderArea.offset.x = 0;
    render_pass_begin_info.renderArea.offset.y = 0;
    render_pass_begin_info.renderArea.extent = framebuffer->host_extent;
    render_pass_begin_info.clearValueCount = 0;
    render_pass_begin_info.pClearValues = nullptr;
    deferred_command_buffer_.CmdVkBeginRenderPass(&render_pass_begin_info,
                                                  VK_SUBPASS_CONTENTS_INLINE);
  }
  in_render_pass_ = true;
#if defined(REXGPU_FH1_ORDERED_CENSUS)
  ++ordered_census_pass_;
#endif
}

void VulkanCommandProcessor::SubmitBarriersAndBeginFh1Rendering(
    const VkRenderingInfo& rendering_info, uint64_t id) {
  const bool was_rendering = in_render_pass_;
  const bool same_surfaces = was_rendering && current_fh1_rendering_id_ == id;
  SplitPendingBarrier();
  const bool barriers = !pending_barriers_.empty();
  SubmitBarriers(false);
  if (in_render_pass_ && current_fh1_rendering_id_ == id) {
    next_rendering_label_ = nullptr;
    return;
  }
  EndRenderPass();
  deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  PERF_counter_inc(kGpuRenderings);
  const char* const next_rendering_label = next_rendering_label_;
  next_rendering_label_ = nullptr;
  if (debug_labels_) {
    deferred_command_buffer_.CmdVkBeginDebugLabel(next_rendering_label ? next_rendering_label
                                                  : (id >> 62) == 3        ? "fh1 resolve fill"
                                                  : (id >> 63) != 0 ? "fh1 transfer or clear"
                                                                    : "fh1 draws");
    rendering_label_open_ = true;
  }
  ++rendering_begin_count_;
  if (!was_rendering) {
    ++fh1_rendering_enders_[last_rendering_ender_];
  }
  ++fh1_rendering_causes_[!was_rendering ? kFh1RenderingEndedElsewhere
                          : barriers     ? (same_surfaces ? kFh1RenderingBarriersSameSurfaces
                                                          : kFh1RenderingBarriersNewSurfaces)
                                         : kFh1RenderingNewSurfaces];
  current_render_pass_ = VK_NULL_HANDLE;
  current_framebuffer_ = nullptr;
  current_fh1_rendering_id_ = id;
  in_render_pass_ = true;
#if defined(REXGPU_FH1_ORDERED_CENSUS)
  ++ordered_census_pass_;
#endif
}

system::GraphicsShaderTranslationObserver
VulkanCommandProcessor::GetShaderTranslationObserver() const {
  return graphics_system_->shader_translation_observer();
}

void VulkanCommandProcessor::RunRequestedFrameReplay() {
  const auto path = rex::to_path(rex::cvar::GetFlagByName("fh1_frame_replay"));
  if (path.empty()) return;
  const auto view = rex::cvar::GetFlagByName("fh1_frame_inspector_view");
  RunFrameReplay(path, rex::cvar::GetFlagByName("fh1_frame_inspector_replay") == "true",
                  view == "2" ? Fh1InspectionView::kOverdraw :
                  view == "1" ? Fh1InspectionView::kWireframe : Fh1InspectionView::kColor);
}

void VulkanCommandProcessor::RestoreFrameDumpRegisters(std::span<const uint32_t> registers) {
  CommandProcessor::RestoreFrameDumpRegisters(registers);
  ResetCachedDrawState();
  InvalidateAllVertexBufferResidency();
  texture_cache_->TextureFetchConstantsWritten(0, 31);
}

bool VulkanCommandProcessor::OpenInspectionDump(const std::filesystem::path& path,
                                                 Fh1InspectionView view) {
#if !defined(__ANDROID__)
  if (path.empty() || rex::cvar::GetFlagByName("fh1_frame_inspector_replay") != "true" ||
      inspection_replay_pending_.exchange(true)) return false;
  CallInThread([this, path, view] {
    RunFrameReplay(path, true, view);
    inspection_replay_pending_.store(false);
  });
  return true;
#else
  return false;
#endif
}

bool VulkanCommandProcessor::ResetInspectionReplay() {
  if (!fh1_native_executor_) return false;
  const auto config = fh1_native_executor_->config();
  // A dump starts with fresh EDRAM ownership and all executor draw/tiling state.
  fh1_native_executor_.reset();
  auto executor = std::make_unique<Fh1NativeExecutor>(*this, *register_file_, *memory_);
  if (!executor->Initialize(config)) return false;
  fh1_native_executor_ = std::move(executor);
  ResetCachedDrawState();
  return true;
}

void VulkanCommandProcessor::RunFrameReplay(const std::filesystem::path& path, bool inspect,
                                            Fh1InspectionView view) {
  if (inspect) {
    // Raw dump writes do not fire guest CPU watches. Retire every cached
    // texture before another dump can reuse its address with different bytes.
    Fh1AwaitAllQueueOperations();
    texture_cache_->ClearCache();
    primitive_processor_->ClearCache();
    shared_memory_->ClearCache();
    if (!ResetInspectionReplay() ||
        !inspector_->Request(view)) {
      inspector_->SetStatus("Cannot inspect this replay with the current renderer or view");
      return;
    }
    inspector_->SetStatus("Replaying " + rex::path_to_utf8(path));
    fh1_native_executor_->BeginInspection();
  }
  int exit_code = RunFh1FrameReplay(
      *this, *register_file_, *memory_, *shared_memory_,
      [this](uint32_t address, uint32_t length, std::vector<uint8_t>& out) {
        // The swap closed the frame's submission; the readback needs its own.
        if ((!submission_open_ && !BeginSubmission(false)) ||
            !shared_memory_->RequestRange(address, length)) {
          return false;
        }
        const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
        const auto& dfn = vulkan_device->functions();
        const VkDevice device = vulkan_device->device();
        VkBuffer buffer;
        VkDeviceMemory memory;
        if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
                vulkan_device, length, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                ui::vulkan::util::MemoryPurpose::kReadback, buffer, memory)) {
          return false;
        }
        shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
        SubmitBarriers(true);
        const VkBufferCopy region = {address, 0, length};
        deferred_command_buffer_.CmdVkCopyBuffer(shared_memory_->buffer(), buffer, 1, &region);
        Fh1AwaitAllQueueOperations();
        bool read = false;
        void* mapped = nullptr;
        if (dfn.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
          VkMappedMemoryRange range = {};
          range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
          range.memory = memory;
          range.size = VK_WHOLE_SIZE;
          dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
          std::memcpy(out.data(), mapped, length);
          dfn.vkUnmapMemory(device, memory);
          read = true;
        }
        dfn.vkDestroyBuffer(device, buffer, nullptr);
        dfn.vkFreeMemory(device, memory, nullptr);
        return read;
      }, path);
  if (exit_code < 0) return;
  if (fh1_native_executor_) fh1_native_executor_->LogStats(0);
  if (inspect) {
    if (inspector_->busy()) {
      ResetInspectionReplay();
      inspector_->SetStatus("Replay failed: invalid, truncated or unsupported frame dump");
    } else if (exit_code != 0) {
      inspector_->SetStatus("Replay failed; see the GPU log for details");
    }
    return;
  }
  const auto& output_path = REXCVAR_GET(fh1_frame_replay_output_path);
  if (exit_code == 0 && !output_path.empty()) {
    Fh1AwaitAllQueueOperations();
    ui::RawImage image;
    ui::Presenter* presenter = graphics_system_ ? graphics_system_->presenter() : nullptr;
    bool captured = REXCVAR_GET(fh1_frame_replay_present) && presenter &&
        presenter->CaptureGuestOutput(image) && image.width && image.height &&
        image.stride >= size_t(image.width) * 4 &&
        image.data.size() >= (size_t(image.height) - 1) * image.stride + size_t(image.width) * 4;
    if (captured) {
      std::ofstream output(rex::to_path(output_path), std::ios::binary | std::ios::trunc);
      output << "P6\n" << image.width << " " << image.height << "\n255\n";
      for (uint32_t y = 0; output && y < image.height; ++y) {
        const uint8_t* row = image.data.data() + size_t(y) * image.stride;
        for (uint32_t x = 0; x < image.width; ++x) {
          output.write(reinterpret_cast<const char*>(row + size_t(x) * 4), 3);
        }
      }
      output.close();
      captured = bool(output);
    }
    if (!captured) {
      REXGPU_ERROR("Cannot capture replay output to {} (requires replay presentation)", output_path);
      exit_code = 1;
    }
  }
  // A replay is a tool run with the title suspended: end the process here.
  rex::FlushLogging();
  std::_Exit(exit_code);
}

void VulkanCommandProcessor::Fh1AwaitAllQueueOperations() {
  const bool was_open = submission_open_;
  if (was_open) {
    EndSubmission(false);
  }
  AwaitAllQueueOperationsCompletion();
  if (was_open) {
    BeginSubmission(true);
  }
}

void VulkanCommandProcessor::FlushCpuVisibleResults() {
  if (fh1_native_executor_) {
    fh1_native_executor_->FlushResolveReadbacks();
  }
}

void VulkanCommandProcessor::EndRenderPass(std::source_location caller) {
  assert_true(submission_open_);
  current_fh1_rendering_id_ = 0;
  if (!in_render_pass_) {
    return;
  }
  last_rendering_ender_ = caller.function_name();
  if (rendering_label_open_) {
    deferred_command_buffer_.CmdVkEndDebugLabel();
    rendering_label_open_ = false;
  }
  if (current_render_pass_ == VK_NULL_HANDLE) {
    deferred_command_buffer_.CmdVkEndRendering();
  } else {
    deferred_command_buffer_.CmdVkEndRenderPass();
  }
  current_render_pass_ = VK_NULL_HANDLE;
  current_framebuffer_ = nullptr;
  in_render_pass_ = false;
  if (fh1_native_executor_) fh1_native_executor_->GpuRenderingEnded(last_rendering_ender_);
}

VkDescriptorSet VulkanCommandProcessor::AllocateSingleTransientDescriptor(
    SingleTransientDescriptorLayout transient_descriptor_layout) {
  assert_true(frame_open_);
  VkDescriptorSet descriptor_set;
  std::vector<VkDescriptorSet>& transient_descriptors_free =
      single_transient_descriptors_free_[size_t(transient_descriptor_layout)];
  if (!transient_descriptors_free.empty()) {
    descriptor_set = transient_descriptors_free.back();
    transient_descriptors_free.pop_back();
  } else {
    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    [[maybe_unused]] const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    [[maybe_unused]] const VkDevice device = vulkan_device->device();
    bool is_storage_buffer =
        transient_descriptor_layout == SingleTransientDescriptorLayout::kStorageBufferCompute ||
        transient_descriptor_layout == SingleTransientDescriptorLayout::kStorageBufferPairCompute;
    const bool is_storage_image =
        transient_descriptor_layout == SingleTransientDescriptorLayout::kStorageImageCompute;
    ui::vulkan::LinkedTypeDescriptorSetAllocator& transient_descriptor_allocator =
        is_storage_image    ? transient_descriptor_allocator_storage_image_
        : is_storage_buffer ? transient_descriptor_allocator_storage_buffer_
                            : transient_descriptor_allocator_uniform_buffer_;
    VkDescriptorPoolSize descriptor_count;
    descriptor_count.type = is_storage_image    ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                            : is_storage_buffer ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                                : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptor_count.descriptorCount =
        transient_descriptor_layout == SingleTransientDescriptorLayout::kStorageBufferPairCompute
            ? 2
            : 1;
    descriptor_set = transient_descriptor_allocator.Allocate(
        GetSingleTransientDescriptorLayout(transient_descriptor_layout), &descriptor_count, 1);
    if (descriptor_set == VK_NULL_HANDLE) {
      return VK_NULL_HANDLE;
    }
  }
  UsedSingleTransientDescriptor used_descriptor;
  used_descriptor.frame = frame_current_;
  used_descriptor.layout = transient_descriptor_layout;
  used_descriptor.set = descriptor_set;
  single_transient_descriptors_used_.emplace_back(used_descriptor);
  return descriptor_set;
}

VkDescriptorSetLayout VulkanCommandProcessor::GetTextureDescriptorSetLayout(bool is_vertex,
                                                                            size_t texture_count,
                                                                            size_t sampler_count) {
  size_t binding_count = texture_count + sampler_count;
  if (!binding_count) {
    return descriptor_set_layout_empty_;
  }

  TextureDescriptorSetLayoutKey texture_descriptor_set_layout_key;
  texture_descriptor_set_layout_key.texture_count = uint32_t(texture_count);
  texture_descriptor_set_layout_key.sampler_count = uint32_t(sampler_count);
  texture_descriptor_set_layout_key.is_vertex = uint32_t(is_vertex);
  auto it_existing = descriptor_set_layouts_textures_.find(texture_descriptor_set_layout_key);
  if (it_existing != descriptor_set_layouts_textures_.end()) {
    return it_existing->second;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  descriptor_set_layout_bindings_.clear();
  descriptor_set_layout_bindings_.reserve(binding_count);
  VkShaderStageFlags stage_flags =
      is_vertex ? guest_shader_vertex_stages_ : VK_SHADER_STAGE_FRAGMENT_BIT;
  for (size_t i = 0; i < texture_count; ++i) {
    VkDescriptorSetLayoutBinding& descriptor_set_layout_binding =
        descriptor_set_layout_bindings_.emplace_back();
    descriptor_set_layout_binding.binding = uint32_t(i);
    descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptor_set_layout_binding.descriptorCount = 1;
    descriptor_set_layout_binding.stageFlags = stage_flags;
  }
  for (size_t i = 0; i < sampler_count; ++i) {
    VkDescriptorSetLayoutBinding& descriptor_set_layout_binding =
        descriptor_set_layout_bindings_.emplace_back();
    descriptor_set_layout_binding.binding = uint32_t(texture_count + i);
    descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descriptor_set_layout_binding.descriptorCount = 1;
    descriptor_set_layout_binding.stageFlags = stage_flags;
  }
  VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info;
  descriptor_set_layout_create_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descriptor_set_layout_create_info.pNext = nullptr;
  descriptor_set_layout_create_info.flags =
      !is_vertex && PixelTexturesPushed(binding_count)
          ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
          : 0;
  descriptor_set_layout_create_info.bindingCount = uint32_t(binding_count);
  descriptor_set_layout_create_info.pBindings = descriptor_set_layout_bindings_.data();
  VkDescriptorSetLayout texture_descriptor_set_layout;
  if (dfn.vkCreateDescriptorSetLayout(device, &descriptor_set_layout_create_info, nullptr,
                                      &texture_descriptor_set_layout) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  descriptor_set_layouts_textures_.emplace(texture_descriptor_set_layout_key,
                                           texture_descriptor_set_layout);
  return texture_descriptor_set_layout;
}

const VulkanPipelineCache::PipelineLayoutProvider* VulkanCommandProcessor::GetPipelineLayout(
    size_t texture_count_pixel, size_t sampler_count_pixel, size_t texture_count_vertex,
    size_t sampler_count_vertex) {
  // PD-4: with bindless textures one layout serves every shader, the bindless
  // set in place of the vertex texture set and an empty pixel texture set.
  const bool bindless = texture_cache_ && texture_cache_->bindless();
  if (bindless) {
    texture_count_pixel = sampler_count_pixel = texture_count_vertex = sampler_count_vertex = 0;
  }
  PipelineLayoutKey pipeline_layout_key;
  pipeline_layout_key.texture_count_pixel = uint16_t(texture_count_pixel);
  pipeline_layout_key.sampler_count_pixel = uint16_t(sampler_count_pixel);
  pipeline_layout_key.texture_count_vertex = uint16_t(texture_count_vertex);
  pipeline_layout_key.sampler_count_vertex = uint16_t(sampler_count_vertex);
  {
    auto it = pipeline_layouts_.find(pipeline_layout_key);
    if (it != pipeline_layouts_.end()) {
      return &it->second;
    }
  }

  VkDescriptorSetLayout descriptor_set_layout_textures_vertex =
      bindless ? texture_cache_->bindless_descriptor_set_layout()
               : GetTextureDescriptorSetLayout(true, texture_count_vertex, sampler_count_vertex);
  if (descriptor_set_layout_textures_vertex == VK_NULL_HANDLE) {
    REXGPU_ERROR(
        "Failed to obtain a Vulkan descriptor set layout for {} sampled images "
        "and {} samplers for guest vertex shaders",
        texture_count_vertex, sampler_count_vertex);
    return nullptr;
  }
  VkDescriptorSetLayout descriptor_set_layout_textures_pixel =
      GetTextureDescriptorSetLayout(false, texture_count_pixel, sampler_count_pixel);
  if (descriptor_set_layout_textures_pixel == VK_NULL_HANDLE) {
    REXGPU_ERROR(
        "Failed to obtain a Vulkan descriptor set layout for {} sampled images "
        "and {} samplers for guest pixel shaders",
        texture_count_pixel, sampler_count_pixel);
    return nullptr;
  }

  VkDescriptorSetLayout descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetCount];
  // Immutable layouts.
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
      descriptor_set_layout_shared_memory_and_edram_;
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetConstants] =
      descriptor_set_layout_constants_;
  // Mutable layouts.
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
      descriptor_set_layout_textures_vertex;
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
      descriptor_set_layout_textures_pixel;

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  VkPipelineLayoutCreateInfo pipeline_layout_create_info;
  pipeline_layout_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_create_info.pNext = nullptr;
  pipeline_layout_create_info.flags = 0;
  pipeline_layout_create_info.setLayoutCount = uint32_t(rex::countof(descriptor_set_layouts));
  pipeline_layout_create_info.pSetLayouts = descriptor_set_layouts;
  pipeline_layout_create_info.pushConstantRangeCount = 0;
  pipeline_layout_create_info.pPushConstantRanges = nullptr;
  VkPipelineLayout pipeline_layout;
  if (dfn.vkCreatePipelineLayout(device, &pipeline_layout_create_info, nullptr, &pipeline_layout) !=
      VK_SUCCESS) {
    REXGPU_ERROR(
        "Failed to create a Vulkan pipeline layout for guest drawing with {} "
        "pixel shader and {} vertex shader textures",
        texture_count_pixel, texture_count_vertex);
    return nullptr;
  }
  auto emplaced_pair = pipeline_layouts_.emplace(
      std::piecewise_construct, std::forward_as_tuple(pipeline_layout_key),
      std::forward_as_tuple(pipeline_layout, descriptor_set_layout_textures_vertex,
                            descriptor_set_layout_textures_pixel,
                            PixelTexturesPushed(texture_count_pixel + sampler_count_pixel)));
  // unordered_map insertion doesn't invalidate element references.
  return &emplaced_pair.first->second;
}

VulkanCommandProcessor::ScratchBufferAcquisition VulkanCommandProcessor::AcquireScratchGpuBuffer(
    VkDeviceSize size, VkPipelineStageFlags initial_stage_mask, VkAccessFlags initial_access_mask) {
  assert_true(submission_open_);
  assert_false(scratch_buffer_used_);
  if (!submission_open_ || scratch_buffer_used_ || !size) {
    return ScratchBufferAcquisition();
  }

  uint64_t submission_current = GetCurrentSubmission();

  if (scratch_buffer_ != VK_NULL_HANDLE && size <= scratch_buffer_size_) {
    // Already used previously - transition.
    PushBufferMemoryBarrier(scratch_buffer_, 0, VK_WHOLE_SIZE, scratch_buffer_last_stage_mask_,
                            initial_stage_mask, scratch_buffer_last_access_mask_,
                            initial_access_mask);
    scratch_buffer_last_stage_mask_ = initial_stage_mask;
    scratch_buffer_last_access_mask_ = initial_access_mask;
    scratch_buffer_last_usage_submission_ = submission_current;
    scratch_buffer_used_ = true;
    return ScratchBufferAcquisition(*this, scratch_buffer_, initial_stage_mask,
                                    initial_access_mask);
  }

  size = rex::align(size, kScratchBufferSizeIncrement);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();

  VkDeviceMemory new_scratch_buffer_memory;
  VkBuffer new_scratch_buffer;
  // VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT for
  // texture loading.
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, size,
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal, new_scratch_buffer,
          new_scratch_buffer_memory)) {
    REXGPU_ERROR("VulkanCommandProcessor: Failed to create a {} MB scratch GPU buffer", size >> 20);
    return ScratchBufferAcquisition();
  }

  if (submission_completed_ >= scratch_buffer_last_usage_submission_) {
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();
    if (scratch_buffer_ != VK_NULL_HANDLE) {
      dfn.vkDestroyBuffer(device, scratch_buffer_, nullptr);
    }
    if (scratch_buffer_memory_ != VK_NULL_HANDLE) {
      dfn.vkFreeMemory(device, scratch_buffer_memory_, nullptr);
    }
  } else {
    if (scratch_buffer_ != VK_NULL_HANDLE) {
      destroy_buffers_.emplace_back(scratch_buffer_last_usage_submission_, scratch_buffer_);
    }
    if (scratch_buffer_memory_ != VK_NULL_HANDLE) {
      destroy_memory_.emplace_back(scratch_buffer_last_usage_submission_, scratch_buffer_memory_);
    }
  }

  scratch_buffer_memory_ = new_scratch_buffer_memory;
  scratch_buffer_ = new_scratch_buffer;
  scratch_buffer_size_ = size;
  // Not used yet, no need for a barrier.
  scratch_buffer_last_stage_mask_ = initial_access_mask;
  scratch_buffer_last_access_mask_ = initial_stage_mask;
  scratch_buffer_last_usage_submission_ = submission_current;
  scratch_buffer_used_ = true;
  return ScratchBufferAcquisition(*this, new_scratch_buffer, initial_stage_mask,
                                  initial_access_mask);
}

void VulkanCommandProcessor::BindExternalGraphicsPipeline(VkPipeline pipeline,
                                                          bool keep_dynamic_depth_bias,
                                                          bool keep_dynamic_blend_constants,
                                                          bool keep_dynamic_stencil_mask_ref) {
  if (!keep_dynamic_depth_bias) {
    dynamic_depth_bias_update_needed_ = true;
  }
  if (!keep_dynamic_blend_constants) {
    dynamic_blend_constants_update_needed_ = true;
  }
  if (!keep_dynamic_stencil_mask_ref) {
    dynamic_stencil_compare_mask_front_update_needed_ = true;
    dynamic_stencil_compare_mask_back_update_needed_ = true;
    dynamic_stencil_write_mask_front_update_needed_ = true;
    dynamic_stencil_write_mask_back_update_needed_ = true;
    dynamic_stencil_reference_front_update_needed_ = true;
    dynamic_stencil_reference_back_update_needed_ = true;
  }
  // External pipelines have a static shading rate.
  dynamic_fragment_shading_rate_update_needed_ = true;
  if (current_external_graphics_pipeline_ == pipeline) {
    return;
  }
  deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  current_external_graphics_pipeline_ = pipeline;
  current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
  current_guest_graphics_pipeline_layout_ = VK_NULL_HANDLE;
}

void VulkanCommandProcessor::BindExternalComputePipeline(VkPipeline pipeline) {
  if (current_external_compute_pipeline_ == pipeline) {
    return;
  }
  deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  current_external_compute_pipeline_ = pipeline;
}

void VulkanCommandProcessor::SetViewport(const VkViewport& viewport) {
  if (!dynamic_viewport_update_needed_) {
    dynamic_viewport_update_needed_ |= dynamic_viewport_.x != viewport.x;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.y != viewport.y;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.width != viewport.width;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.height != viewport.height;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.minDepth != viewport.minDepth;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.maxDepth != viewport.maxDepth;
  }
  if (dynamic_viewport_update_needed_) {
    dynamic_viewport_ = viewport;
    deferred_command_buffer_.CmdVkSetViewport(0, 1, &dynamic_viewport_);
    dynamic_viewport_update_needed_ = false;
  }
}

void VulkanCommandProcessor::SetScissor(const VkRect2D& scissor) {
  if (!dynamic_scissor_update_needed_) {
    dynamic_scissor_update_needed_ |= dynamic_scissor_.offset.x != scissor.offset.x;
    dynamic_scissor_update_needed_ |= dynamic_scissor_.offset.y != scissor.offset.y;
    dynamic_scissor_update_needed_ |= dynamic_scissor_.extent.width != scissor.extent.width;
    dynamic_scissor_update_needed_ |= dynamic_scissor_.extent.height != scissor.extent.height;
  }
  if (dynamic_scissor_update_needed_) {
    dynamic_scissor_ = scissor;
    deferred_command_buffer_.CmdVkSetScissor(0, 1, &dynamic_scissor_);
    dynamic_scissor_update_needed_ = false;
  }
}

void VulkanCommandProcessor::OnPrimaryBufferEnd() {
  if (IsNativeFullBypassActive() && !HasNativeReadbackTargets() && sparse_memory_binds_.empty() &&
      !active_occlusion_query_.valid) {
    return;
  }
  if (REXCVAR_GET(vulkan_submit_on_primary_buffer_end) && submission_open_ &&
      CanEndSubmissionImmediately()) {
    EndSubmission(false);
  }
}

Shader* VulkanCommandProcessor::LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                                           const uint32_t* host_address, uint32_t dword_count) {
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
}

uint64_t VulkanCommandProcessor::HashShaderMicrocode(const uint32_t* host_address,
                                                     uint32_t dword_count) const {
  // As VulkanPipelineCache::LoadShader; never 0 in practice, which the caller
  // reads as "not hashed".
  return XXH3_64bits(host_address, dword_count * sizeof(uint32_t));
}

Shader* VulkanCommandProcessor::LoadShaderHashed(xenos::ShaderType shader_type,
                                                 uint32_t guest_address,
                                                 const uint32_t* host_address,
                                                 uint32_t dword_count, uint64_t hash) {
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count, hash);
}

bool VulkanCommandProcessor::IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                                       IndexBufferInfo* index_buffer_info,
                                       bool major_mode_explicit) {
  static const auto dump_range = [] {
    uint32_t draw = UINT32_MAX, address = 0, length = 0;
    const std::string value = REXCVAR_GET(fh1_debug_dump_range);
    if (value.empty() || std::sscanf(value.c_str(), "%u:%x:%x", &draw, &address, &length) != 3) {
      draw = UINT32_MAX;
    }
    return std::make_tuple(draw, address, length);
  }();
  if (std::get<0>(dump_range) != UINT32_MAX && fh1_native_executor_ &&
      debug_frame_draw_index_ == std::get<0>(dump_range) + 1) {
    fh1_native_executor_->DumpResolveOutput(std::get<1>(dump_range), std::get<2>(dump_range));
    texture_cache_->DebugDumpTextures(
        std::get<1>(dump_range),
        fmt::format("{}/texture-{:08X}", REXCVAR_GET(fh1_resolve_dump_dir), std::get<1>(dump_range)));
  }
  draw_cost_.enabled = REXCVAR_GET(gpu_draw_cost_model);
  const uint64_t issue_start = draw_cost_.enabled ? DrawCostNow() : 0;
  // NA-2.4: what a pilot list's draws cost, in nanoseconds on every host.
  const bool program_timed = draw_cost_.enabled && draw_program_;
  const auto program_start =
      program_timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  const bool issued =
      IssueDrawImpl(prim_type, index_count, index_buffer_info, major_mode_explicit);
  if (draw_cost_.enabled) {
    draw_cost_.frame_issue_ns += DrawCostNow() - issue_start;
    ++draw_cost_.frame_draws;
    draw_cost_.sampling = false;
  }
  if (program_timed) {
    const uint32_t mode = std::min<uint32_t>(draw_program_mode_, 4);
    draw_program_stats_.issue_ns[mode] +=
        uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - program_start)
                     .count());
    ++draw_program_stats_.issue_draws[mode];
  }
  // Hand the worker a part of the frame now and then, when ending the
  // submission neither ends a guest occlusion query nor waits for pipelines.
  if (async_submission_ && submission_split_draws_ && submission_open_ &&
      ++submission_draws_ >= submission_split_draws_ && !active_occlusion_query_.valid &&
      !pipeline_cache_->IsCreatingPipelines()) {
    if (EndSubmission(false)) {
      BeginSubmission(true);
    }
  }
  return issued;
}

uint64_t VulkanCommandProcessor::StateMemoKey() const {
  // Never 0, the memos' empty value, short of a hash collision.
  return REXCVAR_GET(gpu_state_hash_memos) ? state_hash_ ^ UINT64_C(0x8000000000000001)
                                           : state_epoch_;
}

bool VulkanCommandProcessor::IssueDrawImpl(xenos::PrimitiveType prim_type, uint32_t index_count,
                                       IndexBufferInfo* index_buffer_info,
                                       bool major_mode_explicit) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;
  // fh1_debug_alpha_to_mask_off: draw alpha-to-coverage draws opaque, to
  // measure what the coverage emulation (a kill in the shader) costs.
  if (REXCVAR_GET(fh1_debug_alpha_to_mask_off)) {
    register_file_->values[XE_GPU_REG_RB_COLORCONTROL] &= ~(UINT32_C(1) << 4);
  }
  const uint64_t memo_state = StateMemoKey();
  (void)index_buffer_info;
  const bool unchanged_inputs = REXCVAR_GET(gpu_draw_unchanged_inputs);
  const bool unchanged_verify = unchanged_inputs && REXCVAR_GET(gpu_draw_unchanged_inputs_verify);
  ++unchanged_census_.draws;
  if (draw_cost_.enabled && (++draw_cost_.counter & 15) == 0) {
    draw_cost_.sampling = true;
    std::fill(std::begin(draw_cost_.pending), std::end(draw_cost_.pending), 0);
    draw_cost_.last = DrawCostNow();
  }
  auto draw_fail = [&](const char* stage) {
    auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
    REXGPU_ERROR(
        "Vulkan IssueDraw failed at {} "
        "(prim_type={}, index_count={}, source_select={}, major_mode={}, explicit_major={}, "
        "path_select={}, tess_mode={}, edram_mode={})",
        stage, uint32_t(prim_type), index_count, uint32_t(vgt_draw_initiator.source_select),
        uint32_t(vgt_draw_initiator.major_mode), uint32_t(major_mode_explicit),
        uint32_t(regs.Get<reg::VGT_OUTPUT_PATH_CNTL>().path_select),
        uint32_t(regs.Get<reg::VGT_HOS_CNTL>().tess_mode),
        uint32_t(regs.Get<reg::RB_MODECONTROL>().edram_mode));
    return false;
  };
  // The HUD scale and safe zone shrink or grow the HUD around the centre,
  // only for HUD draws over this frame's scene (fh1_native_executor).
  auto hud_scale_now = [&]() {
    return fh1_native_executor_ && fh1_native_executor_->IsHudDraw() &&
                   !REXCVAR_GET(fh1_hud_scale_suspended)
               ? REXCVAR_GET(fh1_hud_scale) * (1.0 - 2.0 * REXCVAR_GET(fh1_hud_safe_zone))
               : 1.0;
  };

  xenos::EdramMode edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode == xenos::EdramMode::kCopy) {
    // Special copy handling.
    return IssueCopy();
  }

  // Fast pre-analysis native 3D bypass skip: FH1 uses zero memexport draws, so
  // non-HUD / non-UI-RTT draws can return before VS/PS ucode analysis and draw
  // program lookup.
  if (fh1_native_executor_ &&
      fh1_native_executor_->ShouldSkipDrawForNative3dBypass(false, true,
                                                            active_occlusion_query_.valid)) {
    fh1_native_executor_->CountEvent("native_3d_bypass_skip_draw");
    return true;
  }

  // A later tile's draw under fh1_untile_predicated_tiling is dropped further
  // down anyway (the first tile drew its objects over the whole height); the
  // setup between here and there only fed the skipped draw.
  if (untile_tiling_ && TilingPassOfSelect() > 0 &&
      uint32_t(TilingPassOfSelect()) < kUntileMaxTiles && UntileSurface(regs)) {
    // Where this later tile's rows start on screen, for its own draws the
    // first tile runs (UntileTileOfMask).
    const int32_t rows = -regs.Get<reg::PA_SC_WINDOW_OFFSET>().window_y_offset;
    if (rows > 0) untile_tile_rows_[TilingPassOfSelect()].store(rows, std::memory_order_relaxed);
  }
  if (untile_tiling_ && REXCVAR_GET(fh1_untile_early_skip) && UntileSurface(regs) &&
      UntileLaterTileDraw(regs) && !(REXCVAR_GET(fh1_debug_untile) & 2)) {
    fh1_native_executor_->CountEvent("untile_skipped_draw");
    PERF_counter_inc(kFh1UntileSkippedDraws);
    ++untile_skipped_draws_;
    return true;
  }

  // Item-2 ceiling (fh1_visibility_oracle_skip): the draw by its shaders,
  // index range, count and targets.
  if (fh1_native_executor_ && fh1_native_executor_->VisActive()) {
    uint64_t key = uint64_t(uintptr_t(active_vertex_shader()));
    const auto mix = [&key](uint64_t value) {
      key = (key ^ value) * 0x100000001B3ull;
      key ^= key >> 29;
    };
    mix(uint64_t(uintptr_t(active_pixel_shader())));
    mix(uint64_t(regs.values[XE_GPU_REG_VGT_DMA_BASE]) << 32 |
        regs.values[XE_GPU_REG_VGT_DMA_SIZE]);
    mix(uint64_t(index_count) << 8 | uint32_t(prim_type));
    mix(uint64_t(regs.values[XE_GPU_REG_RB_COLOR_INFO]) << 32 |
        regs.values[XE_GPU_REG_RB_DEPTH_INFO]);
    if (fh1_native_executor_->VisOracleSkip(key)) return true;
  }

  // NA-2.4: a draw inside a pilot list's program (after the copies and the
  // skipped later tiles, which never reach it). It is the recorded draw
  // while its state hash, shaders, draw words and the settings the
  // derivation reads are the recorded ones (and its index version holds).
  ProgramDraw* program_draw = nullptr;
  bool program_matched = false;  // the recorded draw (any mode)
  bool program_hit = false;      // performance mode: drawn from the program
  bool program_compare = false;  // shadow mode: derived, then compared
  if (draw_program_ && draw_program_mode_ != 4 && draw_program_draw_ < kMaxProgramDraws) {
    if (draw_program_pending_) DrawProgramResolve();
    DrawProgram& program = *draw_program_;
    const uint32_t index = draw_program_draw_++;
    if (index >= program.draws.size()) program.draws.resize(index + 1);
    program_draw = &program.draws[index];
    const ProgramDraw& pd = *program_draw;
    DrawProgramStats& s = draw_program_stats_;
    ++s.draws;
    uint32_t miss = kMissNew;
    if (pd.valid) {
      const bool indexed = index_buffer_info != nullptr;
      if (pd.memo_state != memo_state || pd.active_vertex_shader != active_vertex_shader() ||
          pd.active_pixel_shader != active_pixel_shader()) {
        miss = kMissState;
      } else if (pd.prim_type != uint32_t(prim_type) || pd.index_count != index_count ||
                 pd.major_mode_explicit != major_mode_explicit ||
                 pd.initiator != regs.values[XE_GPU_REG_VGT_DRAW_INITIATOR] ||
                 (indexed && (pd.dma_base != regs.values[XE_GPU_REG_VGT_DMA_BASE] ||
                              pd.dma_size != regs.values[XE_GPU_REG_VGT_DMA_SIZE]))) {
        miss = kMissDraw;
      } else if (pd.hud_draw != (fh1_native_executor_ && fh1_native_executor_->IsHudDraw()) ||
                 (draw_program_object_motion_ &&
                  pd.object_slot != (pd.pixel_shader &&
                                     fh1_native_executor_->IsSceneObjectDraw(*pd.vertex_shader)))) {
        // The other settings are checked once a run (DrawProgramResolve).
        miss = kMissSettings;
      } else if (pd.index_version != UINT32_MAX &&
                 (!index_versions_[pd.index_version].alive ||
                  index_versions_[pd.index_version].written.load(std::memory_order_acquire))) {
        RetireIndexVersion(pd.index_version);
        ++s.index_stale;
        miss = kMissIndex;
      } else {
        miss = UINT32_MAX;
      }
    }
    if (miss == UINT32_MAX) {
      ++s.hits;
      program_matched = true;
      program_hit = draw_program_mode_ == 2;
      program_compare = draw_program_mode_ == 1;
    } else {
      ++s.miss[miss];
    }
  }
  // Cleared where the derivation took a path a program cannot replay.
  bool program_recordable = program_draw != nullptr;

  bool surface_pitch_is_zero = regs.Get<reg::RB_SURFACE_INFO>().surface_pitch == 0;

  const ui::vulkan::VulkanDevice::Properties& device_properties = GetVulkanDevice()->properties();

  memexport_ranges_.clear();

  VulkanShader* vertex_shader;
  VulkanShader* pixel_shader = nullptr;
  bool memexport_used_vertex = false, memexport_used_pixel = false;
  bool primitive_polygonal, is_rasterization_done;
  reg::RB_DEPTHCONTROL normalized_depth_control;
  uint32_t ps_param_gen_pos = UINT32_MAX;
  uint32_t interpolator_mask = 0;
  uint32_t normalized_color_mask;
  // LS-3.3: what the draw's host work did, for TemplateStatsDrawHost below.
  const bool template_stats = !program_hit && REXCVAR_GET(gpu_template_stats);
  uint64_t template_transfers_before = 0, template_uploads_before = 0;
  auto prefetch = [](const void* entry, size_t size) {
    const char* bytes = static_cast<const char*>(entry);
    for (size_t offset = 0; offset < size; offset += 64) {
      __builtin_prefetch(bytes + offset);
    }
  };
  if (program_hit) {
    // NA-2.4: the recorded analysis.
    const ProgramDraw& pd = *program_draw;
    vertex_shader = pd.vertex_shader;
    pixel_shader = pd.pixel_shader;
    primitive_polygonal = pd.primitive_polygonal;
    is_rasterization_done = pd.is_rasterization_done;
    normalized_depth_control = pd.depth_control;
    normalized_color_mask = pd.color_mask;
  } else {
    if (program_draw) ++draw_program_stats_.derived_analysis;
    // Vertex shader analysis.
    vertex_shader = static_cast<VulkanShader*>(active_vertex_shader());
    if (!vertex_shader) {
      // Always need a vertex shader.
      return draw_fail("missing_vertex_shader");
    }
    pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);
    memexport_used_vertex = vertex_shader->memexport_eM_written() != 0;
    if (memexport_used_vertex && !device_properties.vertexPipelineStoresAndAtomics) {
      // Only reached with vulkan_require_vertex_pipeline_stores_and_atomics
      // off. The translator drops the exports (IsMemoryExportSupported), so
      // draw as a plain vertex shader, logged once per shader to show whether
      // the title depends on vertex memory export.
      static std::mutex skipped_memexport_mutex;
      static std::unordered_set<uint64_t> skipped_memexport_shaders;
      bool first_skip;
      {
        std::lock_guard<std::mutex> lock(skipped_memexport_mutex);
        first_skip = skipped_memexport_shaders.insert(vertex_shader->ucode_data_hash()).second;
      }
      if (first_skip) {
        REXGPU_WARN(
            "Vertex shader {:016X} uses memory export, skipped without "
            "vertexPipelineStoresAndAtomics support (experimental; guest memory writes dropped)",
            vertex_shader->ucode_data_hash());
      }
      memexport_used_vertex = false;
    }
    if (memexport_used_vertex) {
      draw_util::AddMemExportRanges(regs, *vertex_shader, memexport_ranges_);
    }

    // Pixel shader analysis.
    primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
    is_rasterization_done = draw_util::IsRasterizationPotentiallyDone(regs, primitive_polygonal);
    if (surface_pitch_is_zero && is_rasterization_done) {
      // Doesn't actually draw.
      // Unlikely that zero would even really be legal though.
      return true;
    }
    if (is_rasterization_done) {
      // See xenos::EdramMode for explanation why the pixel shader is only used
      // when it's kColorDepth here.
      if (edram_mode == xenos::EdramMode::kColorDepth) {
        pixel_shader = static_cast<VulkanShader*>(active_pixel_shader());
        if (pixel_shader) {
          pipeline_cache_->AnalyzeShaderUcode(*pixel_shader);
          if (!draw_util::IsPixelShaderNeededWithRasterization(*pixel_shader, regs)) {
            pixel_shader = nullptr;
          }
        }
      }
    } else {
      // Disabling pixel shader for this case is also required by the pipeline
      // cache.
      if (!memexport_used_vertex) {
        // This draw has no effect.
        return true;
      }
    }
    memexport_used_pixel = pixel_shader && (pixel_shader->memexport_eM_written() != 0);
    if (fh1_native_executor_ &&
        fh1_native_executor_->ShouldSkipDrawForNative3dBypass(
            memexport_used_vertex || memexport_used_pixel, is_rasterization_done,
            active_occlusion_query_.valid)) {
      fh1_native_executor_->CountEvent("native_3d_bypass_skip_draw");
      return true;
    }
    template_transfers_before =
        template_stats && fh1_native_executor_ ? fh1_native_executor_->transfer_count() : 0;
    template_uploads_before =
        template_stats ? shared_memory_->upload_request_count() : 0;
    if (template_stats) {
      // What a compiled replay would key on: everything the draw's derivation
      // reads except the float, bool and loop constants it uploads. Five parts,
      // so the statistics can tell which one varies.
      auto mix = [](uint64_t& hash, uint64_t value) {
        hash = (hash ^ value) * UINT64_C(0xBF58476D1CE4E5B9);
        hash ^= hash >> 31;
      };
      uint64_t parts[6] = {state_hash_, 0, 0, 0, 0, 0};
      mix(parts[1], uint64_t(uintptr_t(vertex_shader)));
      mix(parts[1], uint64_t(uintptr_t(pixel_shader)));
      mix(parts[1], uint64_t(prim_type) << 32 | index_count);
      mix(parts[1], uint64_t(edram_mode) << 1 | uint64_t(major_mode_explicit));
      if (index_buffer_info) {
        mix(parts[2], uint64_t(index_buffer_info->guest_base) << 32 | index_buffer_info->count);
        mix(parts[2], uint64_t(index_buffer_info->format) << 8 |
                          uint64_t(index_buffer_info->endianness));
      }
      for (const VulkanShader* shader : {vertex_shader, pixel_shader}) {
        if (!shader) continue;
        for (const Shader::TextureBinding& binding : shader->texture_bindings()) {
          const uint32_t* words =
              &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + binding.fetch_constant * 6];
          for (uint32_t i = 0; i < 6; i += 2) {
            mix(parts[3], uint64_t(words[i]) << 32 | words[i + 1]);
          }
        }
      }
      const Shader::ConstantRegisterMap& vertex_map = vertex_shader->constant_register_map();
      for (uint32_t i = 0; i < 3; ++i) {
        uint32_t bits = vertex_map.vertex_fetch_bitmap[i];
        uint32_t bit;
        while (rex::bit_scan_forward(bits, &bit)) {
          bits &= ~(UINT32_C(1) << bit);
          const uint32_t* words =
              &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + (i * 32 + bit) * 2];
          mix(parts[4], uint64_t(words[0]) << 32 | words[1]);
        }
      }
      // Part 5: the float, bool and loop constants the shaders read.
      for (const VulkanShader* shader : {vertex_shader, pixel_shader}) {
        if (!shader) continue;
        const Shader::ConstantRegisterMap& map = shader->constant_register_map();
        const uint32_t* base = &regs.values[shader == vertex_shader
                                                ? XE_GPU_REG_SHADER_CONSTANT_000_X
                                                : XE_GPU_REG_SHADER_CONSTANT_256_X];
        for (uint32_t word = 0; word < 4; ++word) {
          uint64_t bits = map.float_bitmap[word];
          while (bits) {
            const uint32_t bit = uint32_t(std::countr_zero(bits));
            bits &= bits - 1;
            const uint32_t* c = base + (word * 64 + bit) * 4;
            mix(parts[5], uint64_t(c[0]) << 32 | c[1]);
            mix(parts[5], uint64_t(c[2]) << 32 | c[3]);
          }
        }
      }
      for (uint32_t i = 0; i < 8 + 32; ++i) {
        mix(parts[5], regs.values[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 + i]);
      }
      TemplateStatsDraw(parts);
    }
    if (memexport_used_pixel) {
      if (!device_properties.fragmentStoresAndAtomics) {
        REXGPU_ERROR(
            "Pixel shader memexport draw encountered without "
            "fragmentStoresAndAtomics support");
        return false;
      }
      draw_util::AddMemExportRanges(regs, *pixel_shader, memexport_ranges_);
    }
    normalized_depth_control = draw_util::GetNormalizedDepthControl(regs);

    interpolator_mask =
        pixel_shader ? (vertex_shader->writes_interpolators() &
                        pixel_shader->GetInterpolatorInputMask(regs.Get<reg::SQ_PROGRAM_CNTL>(),
                                                               regs.Get<reg::SQ_CONTEXT_MISC>(),
                                                               ps_param_gen_pos))
                     : 0;

    // The memo tables (about 1 MB together) miss the cache on most draws:
    // fetch the entries this draw will read while primitives and samplers are
    // processed. A wrong guess (the pipeline's render pass key is the last
    // draw's) only costs the prefetch.
    normalized_color_mask =
        pixel_shader ? draw_util::GetNormalizedColorMask(regs, pixel_shader->writes_color_targets())
                     : 0;
    draw_util::ApplyFh1GlowDepthTest(regs, normalized_color_mask, normalized_depth_control);
    prefetch(&translation_memos_[StateMemoSlot(
                 memo_state, uint64_t(uintptr_t(vertex_shader)),
                 uint64_t(uintptr_t(pixel_shader)) ^ uint64_t(interpolator_mask) << 1)],
             sizeof(TranslationMemo));
    prefetch(&viewport_memos_[StateMemoSlot(
                 memo_state, uint64_t(uintptr_t(pixel_shader)),
                 uint64_t(normalized_depth_control.value) << 32 | normalized_color_mask)],
             sizeof(ViewportMemo));
  }

  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  SpirvShaderTranslator::Modification vertex_shader_modification;
  SpirvShaderTranslator::Modification pixel_shader_modification;
  VulkanShader::VulkanTranslation* vertex_shader_translation;
  VulkanShader::VulkanTranslation* pixel_shader_translation;
  bool memexport_writes_possible = memexport_used_vertex || memexport_used_pixel;

  // Under Stage 4 full bypass, skip FM3's 1280x720 scene-composite draw
  // before primitive processing and texture requests so bypassed 3D HDR/post
  // scene textures never touch shared memory or trigger sparse binds.
  if (fh1_native_executor_ && !memexport_writes_possible &&
      fh1_native_executor_->IsNativeFullBypassActive() &&
      fh1_native_executor_->IsFm3SceneCompositePixelShader(pixel_shader)) {
    fh1_native_executor_->CountEvent("native_3d_bypass_skip_draw");
    return true;
  }

  DrawCostMark(kCostAnalysis);
  // Two iterations because a submission (even the current one - in which case
  // it needs to be ended, and a new one must be started) may need to be awaited
  // in case of a sampler count overflow, and if that happens, all subsystem
  // updates done previously must be performed again because the updates done
  // before the awaiting may be referencing objects destroyed by
  // CompletedSubmissionUpdated.
  bool sampler_verify_pending = false;
  for (uint32_t i = 0; i < 2; ++i) {
    if (!BeginSubmission(true)) {
      return draw_fail("begin_submission");
    }
    if (checkpoints_enabled_) {
      Checkpoint(CheckpointKind::kDraw, UINT32_MAX,
                 fmt::format("vs {:016X} ps {:016X} primitive {} indices {}",
                             vertex_shader->ucode_data_hash(),
                             pixel_shader ? pixel_shader->ucode_data_hash() : 0,
                             uint32_t(prim_type), index_count));
    }

    // Process primitives.
    if (program_hit) {
      // NA-2.4: the recorded result; its index range is in a live version.
      primitive_processing_result = program_draw->primitive;
    } else {
      draw_program_stats_.derived_primitives += program_draw && !i;
      if (!primitive_processor_->Process(primitive_processing_result)) {
        return draw_fail("primitive_processing");
      }
    }
    DrawCostMark(kCostPrimitives);
    if (!primitive_processing_result.host_draw_vertex_count) {
      // Nothing to draw.
      return true;
    }
    if (primitive_processing_result.host_primitive_type == xenos::PrimitiveType::kTriangleFan) {
      // Vulkan uses the same fan-to-list conversion policy as D3D12.
      REXGPU_ERROR(
          "PrimitiveProcessor returned triangle fan for Vulkan draw; expected "
          "triangle list conversion for D3D12 parity");
      assert_always();
      return false;
    }
    // Tessellation and rectangle expansion variants for rasterization are
    // produced by the primitive processor and are handled by the Vulkan
    // pipeline cache.
    Shader::HostVertexShaderType host_vertex_shader_type =
        primitive_processing_result.host_vertex_shader_type;
    if (host_vertex_shader_type != Shader::HostVertexShaderType::kVertex &&
        host_vertex_shader_type != Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
        host_vertex_shader_type != Shader::HostVertexShaderType::kRectangleListAsTriangleStrip &&
        !Shader::IsHostVertexShaderTypeDomain(host_vertex_shader_type)) {
      REXGPU_ERROR("Unsupported Vulkan host vertex shader type {}",
                   uint32_t(host_vertex_shader_type));
      return false;
    }

    // Shader modifications, and the translations, which with the same
    // register state and shaders are the last draw's.
    const uint32_t guest_prim_type = uint32_t(regs.Get<reg::VGT_DRAW_INITIATOR>().prim_type);
    // UP-1.7: scene draws write their object slot.
    const bool object_slot = program_hit ? program_draw->object_slot
                                         : pixel_shader && fh1_native_executor_ &&
                                               fh1_native_executor_->IsSceneObjectDraw(*vertex_shader);
    object_slot_draws_ += uint32_t(object_slot && !i);
    // SR-23: listed shaders mark their pixels reactive.
    const bool reactive = reactive_marks_enabled_ && pixel_shader &&
                          IsReactivePixelShader(pixel_shader->ucode_data_hash());
    reactive_draws_ += uint32_t(reactive && !i);
    if (program_hit) {
      // NA-2.4: the recorded modifications and translations (ready when
      // recorded, and translations are never dropped).
      vertex_shader_modification = program_draw->vertex_modification;
      pixel_shader_modification = program_draw->pixel_modification;
      vertex_shader_translation = program_draw->vertex_translation;
      pixel_shader_translation = program_draw->pixel_translation;
    } else {
      draw_program_stats_.derived_translation += program_draw && !i;
      TranslationMemo& translation_memo = translation_memos_[StateMemoSlot(
          memo_state, uint64_t(uintptr_t(vertex_shader)),
          uint64_t(uintptr_t(pixel_shader)) ^ uint64_t(interpolator_mask) << 1)];
      if (translation_memo.state_epoch == memo_state &&
          translation_memo.guest_prim_type == guest_prim_type &&
          translation_memo.vertex_shader == vertex_shader &&
          translation_memo.pixel_shader == pixel_shader &&
          translation_memo.host_vertex_shader_type ==
              uint32_t(primitive_processing_result.host_vertex_shader_type) &&
          translation_memo.interpolator_mask == interpolator_mask &&
          translation_memo.ps_param_gen_pos == ps_param_gen_pos &&
          translation_memo.depth_control == normalized_depth_control.value &&
          translation_memo.object_slot == object_slot && translation_memo.reactive == reactive) {
        vertex_shader_modification = translation_memo.vertex_modification;
        pixel_shader_modification = translation_memo.pixel_modification;
        vertex_shader_translation = translation_memo.vertex_translation;
        pixel_shader_translation = translation_memo.pixel_translation;
      } else {
        vertex_shader_modification = pipeline_cache_->GetCurrentVertexShaderModification(
            *vertex_shader, primitive_processing_result.host_vertex_shader_type, interpolator_mask,
            ps_param_gen_pos != UINT32_MAX);
        pixel_shader_modification =
            pixel_shader ? pipeline_cache_->GetCurrentPixelShaderModification(
                               *pixel_shader, interpolator_mask, ps_param_gen_pos,
                               normalized_depth_control)
                         : SpirvShaderTranslator::Modification(0);
        if (object_slot) {
          pixel_shader_modification.pixel.object_slot_output = 1;
        }
        if (reactive) {
          pixel_shader_modification.pixel.reactive_output = 1;
        }

        // Translate the shaders now to obtain the sampler bindings.
        vertex_shader_translation = static_cast<VulkanShader::VulkanTranslation*>(
            vertex_shader->GetOrCreateTranslation(vertex_shader_modification.value));
        pixel_shader_translation =
            pixel_shader ? static_cast<VulkanShader::VulkanTranslation*>(
                               pixel_shader->GetOrCreateTranslation(pixel_shader_modification.value))
                         : nullptr;
        VulkanPipelineCache::TranslationRequest translation_request =
            pipeline_cache_->RequestShadersTranslated(vertex_shader_translation,
                                                      pixel_shader_translation);
        bool memo_translation = true;
        if (object_slot &&
            translation_request == VulkanPipelineCache::TranslationRequest::kPending) {
          // The slot-writing variant is translated for the first time: drawn
          // without the slot (camera motion) until it is ready.
          pixel_shader_modification.pixel.object_slot_output = 0;
          pixel_shader_translation = static_cast<VulkanShader::VulkanTranslation*>(
              pixel_shader->GetOrCreateTranslation(pixel_shader_modification.value));
          translation_request = pipeline_cache_->RequestShadersTranslated(
              vertex_shader_translation, pixel_shader_translation);
          memo_translation = false;
          program_recordable = false;
          ++object_slot_fallback_draws_;
        }
        if (translation_request != VulkanPipelineCache::TranslationRequest::kReady) {
          translation_memo.state_epoch = 0;
          if (translation_request == VulkanPipelineCache::TranslationRequest::kPending) {
            // A worker is translating a shader seen for the first time: skipped
            // like a draw whose pipeline is still being built.
            frame_used_async_placeholder_pipeline_ = true;
            return true;
          }
          return draw_fail("shader_translation");
        }
        translation_memo.state_epoch = memo_translation ? memo_state : 0;
        translation_memo.object_slot = object_slot;
        translation_memo.reactive = reactive;
        translation_memo.vertex_shader = vertex_shader;
        translation_memo.pixel_shader = pixel_shader;
        translation_memo.host_vertex_shader_type =
            uint32_t(primitive_processing_result.host_vertex_shader_type);
        translation_memo.guest_prim_type = guest_prim_type;
        translation_memo.interpolator_mask = interpolator_mask;
        translation_memo.ps_param_gen_pos = ps_param_gen_pos;
        translation_memo.depth_control = normalized_depth_control.value;
        translation_memo.vertex_modification = vertex_shader_modification;
        translation_memo.pixel_modification = pixel_shader_modification;
        translation_memo.vertex_translation = vertex_shader_translation;
        translation_memo.pixel_translation = pixel_shader_translation;
      }
    }
    if (!i && !program_hit) {
      prefetch(&pipeline_memos_[StateMemoSlot(
                   memo_state, uint64_t(uintptr_t(vertex_shader_translation)),
                   uint64_t(uintptr_t(pixel_shader_translation)) ^
                       uint64_t(last_pipeline_render_pass_key_) << 3 ^
                       uint64_t(normalized_color_mask) << 35)],
               sizeof(PipelineMemo));
    }

    // Obtain the samplers. Note that the bindings don't depend on the shader
    // modification, so if on the second iteration of this loop it becomes
    // different for some reason (like a race condition with the guest in index
    // buffer processing in the primitive processor resulting in different host
    // vertex shader types), the bindings will stay the same.
    // TODO(Triang3l): Sampler caching and reuse for adjacent draws within one
    // submission.
    DrawCostMark(kCostTranslation);
    // #528: the player's anisotropy and LOD bias are for the scene's
    // textures. Depth-only passes (the sun's shadow maps, the depth
    // pre-pass) and the HUD keep the title's filtering; post passes
    // read render targets without mips, which never get either.
    const bool scene_filtering =
        !fh1_native_executor_ || (normalized_color_mask && !fh1_native_executor_->IsHudTarget());
    const int32_t anisotropic_override = scene_filtering ? REXCVAR_GET(anisotropic_override)
                                                         : VulkanTextureCache::kNoSceneFiltering;
    const bool force_trilinear = REXCVAR_GET(force_trilinear_filtering);
    const bool fetch_key = REXCVAR_GET(gpu_sampler_fetch_key);
    const bool fetch_key_verify = fetch_key && REXCVAR_GET(gpu_sampler_fetch_key_verify);
    if (!i) {
      SamplerStageInputs& inputs = sampler_stage_inputs_;
      if (unchanged_inputs && inputs.valid && inputs.vertex_shader == vertex_shader &&
          inputs.pixel_shader == pixel_shader && inputs.submission == GetCurrentSubmission() &&
          inputs.anisotropic_override == anisotropic_override &&
          inputs.force_trilinear == force_trilinear && inputs.fetch_key == fetch_key &&
          inputs.scene_filtering == scene_filtering && !fetch_key_verify &&
          !(inputs.fetch_mask & ~texture_cache_->texture_bindings_in_sync())) {
        // current_samplers_* still hold this draw's samplers.
        ++unchanged_census_.samplers;
        if (!unchanged_verify) {
          if (!scene_filtering && pixel_shader &&
              !pixel_shader->GetSamplerBindingsAfterTranslation().empty()) {
            fh1_native_executor_->CountEvent(normalized_color_mask ? "title_filtering_hud_draws"
                                                                   : "title_filtering_depth_draws");
          }
          break;
        }
        verify_samplers_[0] = current_samplers_vertex_;
        verify_samplers_[1] = current_samplers_pixel_;
        sampler_verify_pending = true;
      }
      inputs.valid = false;
    }
    // A verified stage found its inputs unchanged too.
    texture_inputs_generation_ += !sampler_verify_pending;
    uint32_t samplers_overflowed_count = 0;
    uint32_t sampler_fetch_mask = 0;
    for (uint32_t j = 0; j < 2; ++j) {
      std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>& shader_samplers =
          j ? current_samplers_pixel_ : current_samplers_vertex_;
      if (!i) {
        shader_samplers.clear();
      }
      const VulkanShader* shader = j ? pixel_shader : vertex_shader;
      if (!shader) {
        continue;
      }
      const std::vector<VulkanShader::SamplerBinding>& shader_sampler_bindings =
          shader->GetSamplerBindingsAfterTranslation();
      std::vector<SamplerCacheEntry>& sampler_cache =
          j ? sampler_cache_pixel_ : sampler_cache_vertex_;
      if (sampler_cache.size() < shader_sampler_bindings.size()) {
        sampler_cache.resize(shader_sampler_bindings.size());
      }
      if (!i) {
        shader_samplers.reserve(shader_sampler_bindings.size());
        if (!scene_filtering && j && !shader_sampler_bindings.empty()) {
          fh1_native_executor_->CountEvent(normalized_color_mask ? "title_filtering_hud_draws"
                                                                 : "title_filtering_depth_draws");
        }
        for (size_t k = 0; k < shader_sampler_bindings.size(); ++k) {
          const VulkanShader::SamplerBinding& shader_sampler_binding = shader_sampler_bindings[k];
          SamplerCacheEntry& cached = sampler_cache[k];
          const uint32_t* fetch_words =
              &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 +
                           shader_sampler_binding.fetch_constant * uint32_t(cached.fetch.size())];
          uint32_t fetch_key_words[6];
          const uint32_t* fetch = fetch_words;
          if (fetch_key) {
            SamplerFetchKey(fetch_words, fetch_key_words);
            fetch = fetch_key_words;
          }
          if (draw_cost_.enabled) ++sampler_census_.slots;
          sampler_fetch_mask |= UINT32_C(1) << (shader_sampler_binding.fetch_constant & 31);
          const uint32_t binding = shader_sampler_binding.fetch_constant |
                                   (uint32_t(shader_sampler_binding.mag_filter) << 8) |
                                   (uint32_t(shader_sampler_binding.min_filter) << 12) |
                                   (uint32_t(shader_sampler_binding.mip_filter) << 16) |
                                   (uint32_t(shader_sampler_binding.aniso_filter) << 20);
          if (cached.binding != binding ||
              std::memcmp(cached.fetch.data(), fetch, sizeof(cached.fetch)) ||
              cached.anisotropic_override != anisotropic_override ||
              cached.force_trilinear != force_trilinear) {
            const uint32_t previous_parameters = cached.parameters.value;
            std::memcpy(cached.fetch.data(), fetch, sizeof(cached.fetch));
            cached.binding = binding;
            cached.anisotropic_override = anisotropic_override;
            cached.force_trilinear = force_trilinear;
            uint64_t memo_hash = uint64_t(binding) * UINT64_C(0x9E3779B97F4A7C15);
            for (uint32_t word = 0; word < 6; ++word) {
              memo_hash = (memo_hash ^ fetch[word]) * UINT64_C(0xBF58476D1CE4E5B9);
            }
            SamplerParametersMemo& memo =
                sampler_parameters_memos_[size_t(memo_hash >> 54) &
                                          (kSamplerParametersMemoCount - 1)];
            if (memo.binding == binding && !std::memcmp(memo.fetch.data(), fetch, sizeof(memo.fetch)) &&
                memo.anisotropic_override == anisotropic_override &&
                memo.force_trilinear == force_trilinear) {
              cached.parameters = memo.parameters;
              if (draw_cost_.enabled) ++sampler_census_.memo_hits;
              if (fetch_key_verify &&
                  texture_cache_->GetSamplerParameters(shader_sampler_binding, anisotropic_override).value !=
                      cached.parameters.value) {
                ++sampler_census_.verified_different;
              }
            } else {
              cached.parameters = texture_cache_->GetSamplerParameters(shader_sampler_binding, anisotropic_override);
              memo.fetch = cached.fetch;
              memo.binding = binding;
              memo.anisotropic_override = anisotropic_override;
              memo.force_trilinear = force_trilinear;
              memo.parameters = cached.parameters;
            }
            // The VkSampler depends only on the parameters: a slot whose new
            // fetch gives the same parameters keeps it (PD-3.4).
            if (cached.parameters.value != previous_parameters) {
              cached.sampler = VK_NULL_HANDLE;
            }
          } else {
            if (draw_cost_.enabled) ++sampler_census_.slot_hits;
            if (fetch_key_verify &&
                texture_cache_->GetSamplerParameters(shader_sampler_binding, anisotropic_override).value !=
                    cached.parameters.value) {
              ++sampler_census_.verified_different;
            }
          }
          shader_samplers.emplace_back(cached.parameters, VK_NULL_HANDLE);
        }
      }
      for (size_t k = 0; k < shader_samplers.size(); ++k) {
        std::pair<VulkanTextureCache::SamplerParameters, VkSampler>& shader_sampler_pair =
            shader_samplers[k];
        SamplerCacheEntry& cached = sampler_cache[k];
        // UseSampler calls are needed even on the second iteration in case the
        // submission was broken (and thus the last usage submission indices for
        // the used samplers need to be updated) due to an overflow within one
        // submission. Though sampler overflow is a very rare situation overall.
        bool sampler_overflowed = false;
        VkSampler shader_sampler;
        if (!i && cached.sampler != VK_NULL_HANDLE &&
            cached.submission == GetCurrentSubmission()) {
          shader_sampler = cached.sampler;
        } else {
          shader_sampler = texture_cache_->UseSampler(shader_sampler_pair.first, sampler_overflowed);
          if (draw_cost_.enabled) ++sampler_census_.use_sampler;
          cached.sampler = shader_sampler;
          const uint32_t bindless_slot =
              texture_cache_->bindless() ? texture_cache_->GetSamplerBindlessIndex(shader_sampler)
                                         : 0;
          bindless_sampler_generation_ += cached.bindless_slot != bindless_slot;
          cached.bindless_slot = bindless_slot;
          cached.submission = GetCurrentSubmission();
        }
        shader_sampler_pair.second = shader_sampler;
        if (shader_sampler == VK_NULL_HANDLE) {
          if (!sampler_overflowed || i) {
            // If !sampler_overflowed, just failed to create a sampler for some
            // reason.
            // If i == 1, an overflow has happened twice, can't recover from it
            // anymore (would enter an infinite loop otherwise if the number of
            // attempts was not limited to 2). Possibly too many unique samplers
            // in one draw, or failed to await submission completion.
            return draw_fail("sampler_acquisition");
          }
          ++samplers_overflowed_count;
        }
      }
    }
    if (!samplers_overflowed_count) {
      if (sampler_verify_pending) {
        auto same = [](const auto& a, const auto& b) {
          if (a.size() != b.size()) return false;
          for (size_t k = 0; k < a.size(); ++k) {
            if (a[k].first.value != b[k].first.value || a[k].second != b[k].second) return false;
          }
          return true;
        };
        unchanged_census_.mismatches += !same(verify_samplers_[0], current_samplers_vertex_) ||
                                        !same(verify_samplers_[1], current_samplers_pixel_);
      }
      if (!i) {
        SamplerStageInputs& inputs = sampler_stage_inputs_;
        inputs.vertex_shader = vertex_shader;
        inputs.pixel_shader = pixel_shader;
        inputs.submission = GetCurrentSubmission();
        inputs.fetch_mask = sampler_fetch_mask;
        inputs.anisotropic_override = anisotropic_override;
        inputs.force_trilinear = force_trilinear;
        inputs.fetch_key = fetch_key;
        inputs.scene_filtering = scene_filtering;
        inputs.valid = true;
      }
      break;
    }
    assert_zero(i);
    // Free space for as many samplers as how many haven't been allocated
    // successfully - obtain the submission index that needs to be awaited to
    // reuse `samplers_overflowed_count` slots. This must be done after all the
    // UseSampler calls, not inside the loop calling UseSampler, because earlier
    // UseSampler calls may "mark for deletion" some samplers that later
    // UseSampler calls in the loop may actually demand.
    uint64_t sampler_overflow_await_submission =
        texture_cache_->GetSubmissionToAwaitOnSamplerOverflow(samplers_overflowed_count);
    assert_true(sampler_overflow_await_submission <= GetCurrentSubmission());
    CheckSubmissionFenceAndDeviceLoss(sampler_overflow_await_submission);
  }

  DrawCostMark(kCostSamplers);
  // Update the textures before most other work in the submission because
  // samplers depend on this (and in case of sampler overflow in a submission,
  // submissions must be split) - may perform dispatches and copying.
  uint32_t used_texture_mask =
      vertex_shader->GetUsedTextureMaskAfterTranslation() |
      (pixel_shader != nullptr ? pixel_shader->GetUsedTextureMaskAfterTranslation() : 0);
  texture_cache_->set_skip_unchanged_requests(unchanged_inputs, unchanged_verify);
  const uint64_t texture_hits_before = texture_cache_->unchanged_request_hits();
  texture_cache_->RequestTextures(used_texture_mask);
  if (fh1_native_executor_ && fh1_native_executor_->inspection_active())
    fh1_native_executor_->InspectTextures(used_texture_mask);
  texture_inputs_generation_ += texture_cache_->unchanged_request_hits() == texture_hits_before;
  texture_section_skip_allowed_ = unchanged_inputs;
  texture_section_verify_ = unchanged_verify;
  if (frame_dump_ && frame_dump_->recording()) {
    // Frame dumps: the guest ranges the draw reads. Guest index buffers are
    // recorded whatever the host does with them: strips with primitive reset
    // and other converted index buffers read the same guest bytes.
    const auto dump_initiator = register_file_->Get<reg::VGT_DRAW_INITIATOR>();
    const bool guest_dma_indices =
        dump_initiator.source_select == xenos::SourceSelect::kDMA;
    const uint32_t index_base = guest_dma_indices ? primitive_processing_result.guest_index_base : 0;
    const uint32_t index_size =
        guest_dma_indices
            ? primitive_processing_result.guest_draw_vertex_count *
                  (dump_initiator.index_size == xenos::IndexFormat::kInt16
                       ? uint32_t(sizeof(uint16_t))
                       : uint32_t(sizeof(uint32_t)))
            : 0;
    frame_dump_->RecordDrawInputs(used_texture_mask, *vertex_shader, index_base, index_size);
  }

  DrawCostMark(kCostTextures);
  const VulkanPipelineCache::PipelineLayoutProvider* pipeline_layout_provider = nullptr;
  // Set up the render targets - this may perform dispatches and draws.
  Fh1DrawInfo fh1_draw;
  reg::RB_DEPTHCONTROL census_depth_control;
  VulkanRenderTargetCache::RenderPassKey fh1_render_pass_key;
  if (fh1_native_executor_) {
    {
      const int32_t trace_vblank = REXCVAR_GET(gpu_trace_bins_vblank);
      if (trace_vblank >= 0 && trace_swaps_ == uint32_t(trace_vblank)) {
        TraceTiling("draw", regs, bin_select(), bin_mask(), trace_swaps_);
      }
      const auto window_offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
      if (UntileSurface(regs)) {
        if (UntileLaterTileDraw(regs) && !(REXCVAR_GET(fh1_debug_untile) & 2)) {
          // The first tile drew these objects over the whole height.
          fh1_native_executor_->CountEvent("untile_skipped_draw");
          PERF_counter_inc(kFh1UntileSkippedDraws);
          ++untile_skipped_draws_;
          return true;
        }
        if (!window_offset.window_x_offset && !window_offset.window_y_offset) {
          fh1_native_executor_->EndUntiledTiling();
        }
      }
    }
    census_depth_control = normalized_depth_control;
    if (fh1_native_executor_->VisNoDepth()) normalized_depth_control.z_enable = 0;
    fh1_draw.memexport = memexport_writes_possible;
    fh1_draw.occlusion_query_active = active_occlusion_query_.valid;
    fh1_draw.rasterization_done = is_rasterization_done;
    fh1_draw.normalized_depth_control = normalized_depth_control;
    fh1_draw.normalized_color_mask = normalized_color_mask;
    fh1_draw.vertex_shader = vertex_shader;
    fh1_draw.pixel_shader = pixel_shader;
    fh1_draw.state_epoch = unchanged_inputs ? memo_state : state_epoch_;
    fh1_draw.state_is_hash = unchanged_inputs;
    MaybeRunMidframeHooks(pixel_shader);
    if (pixel_shader) LogPixelConstants(*register_file_, *pixel_shader);
    fh1_native_executor_->MaybeSnapshotBeforeHud(fh1_draw);
    if (fh1_native_executor_->ConsumeFm3SceneCompositeSkip()) {
      fh1_native_executor_->CountEvent("native_3d_bypass_skip_draw");
      return true;
    }
    fh1_native_executor_->PrepareTargets(fh1_draw);
    if (fh1_native_executor_->ShouldSkipDrawForNative3dBypass(
            fh1_draw.memexport, fh1_draw.rasterization_done, fh1_draw.occlusion_query_active)) {
      return true;
    }
    if (!fh1_native_executor_->BindTargets(fh1_render_pass_key)) {
      return draw_fail("fh1_bind_targets");
    }
    // No surface written, no samples counted, no memory exported: the draw
    // has no effect (FH1 issues about 140 such a frame).
    if (!fh1_draw.memexport && !fh1_draw.occlusion_query_active &&
        fh1_native_executor_->BoundNothing() &&
        REXCVAR_GET(fh1_skip_draws_without_effect)) {
      fh1_native_executor_->CountDrawSkippedWithoutEffect();
      fh1_native_executor_->NativeDrawIssued(fh1_draw);
      return true;
    }
    // fh1_skip_pixel_shaders: parsed again only when the string changes.
    {
      static std::string skip_pixel_shaders_text;
      static std::unordered_set<uint64_t> skip_pixel_shaders;
      const std::string& text = REXCVAR_GET(fh1_skip_pixel_shaders);
      if (text != skip_pixel_shaders_text) {
        skip_pixel_shaders_text = text;
        skip_pixel_shaders.clear();
        size_t start = 0;
        while (start < text.size()) {
          size_t end = text.find(',', start);
          if (end == std::string::npos) end = text.size();
          const std::string item = text.substr(start, end - start);
          char* parsed_end = nullptr;
          const uint64_t hash = std::strtoull(item.c_str(), &parsed_end, 16);
          if (parsed_end != item.c_str()) skip_pixel_shaders.insert(hash);
          start = end + 1;
        }
      }
      if (!skip_pixel_shaders.empty() && pixel_shader && !fh1_draw.memexport &&
          !fh1_draw.occlusion_query_active &&
          skip_pixel_shaders.count(pixel_shader->ucode_data_hash()) &&
          [] {
            static uint32_t matching_draws = 0;
            const int32_t keep_every = REXCVAR_GET(fh1_skip_pixel_shaders_keep_every);
            return keep_every <= 1 || (matching_draws++ % uint32_t(keep_every)) != 0;
          }()) {
        // The skipped draw's render state, once per shader, to judge what
        // it was (alpha test, depth write, blending).
        static std::unordered_set<uint64_t> skip_pixel_shaders_logged;
        if (skip_pixel_shaders_logged.insert(pixel_shader->ucode_data_hash()).second) {
          const auto color_control = regs.Get<reg::RB_COLORCONTROL>();
          const auto depth_control = regs.Get<reg::RB_DEPTHCONTROL>();
          REXGPU_INFO(
              "fh1_skip_pixel_shaders: {:016X} first skipped draw: alpha test {} func {} "
              "alpha to mask {}, depth test {} write {} func {}, blend0 {:08X}",
              pixel_shader->ucode_data_hash(), uint32_t(color_control.alpha_test_enable),
              uint32_t(color_control.alpha_func), uint32_t(color_control.alpha_to_mask_enable),
              uint32_t(depth_control.z_enable), uint32_t(depth_control.z_write_enable),
              uint32_t(depth_control.zfunc), regs.values[XE_GPU_REG_RB_BLENDCONTROL0]);
        }
        fh1_native_executor_->CountEvent("draw_skipped_pixel_shader");
        fh1_native_executor_->NativeDrawIssued(fh1_draw);
        return true;
      }
    }
  } else if (!render_target_cache_->Update(is_rasterization_done, normalized_depth_control,
                                           normalized_color_mask, *vertex_shader)) {
    return draw_fail("render_target_update");
  }

  DrawCostMark(kCostTargets);
  // Create the pipeline (for this, need the render pass from the render target
  // cache), translating the shaders - doing this now to obtain the used
  // textures.
  VkPipeline pipeline = VK_NULL_HANDLE;
  void* pipeline_handle = nullptr;
  const VulkanRenderTargetCache::RenderPassKey pipeline_render_pass_key =
      fh1_native_executor_ ? fh1_render_pass_key
                           : render_target_cache_->last_update_render_pass_key();
  last_pipeline_render_pass_key_ = pipeline_render_pass_key.key;
  // NA-2.4: the recorded pipeline while the render pass is the recorded one
  // (the handle follows asynchronous hot swaps below).
  const bool program_pipeline =
      program_hit && program_draw->render_pass_key == pipeline_render_pass_key.key;
  if (program_hit && !program_pipeline) ++draw_program_stats_.miss[kMissTargets];
  if (program_pipeline) {
    pipeline_handle = program_draw->pipeline_handle;
  } else {
    draw_program_stats_.derived_pipeline += program_draw != nullptr;
    // With spirv_specialize_texture_signs the pipeline also depends on the
    // signs of the bound textures, which live in the fetch constants that the
    // memo state leaves out: two draws in the same state may bind textures of
    // different signedness (FH1's terrain layers), and reusing the other one's
    // variant samples a gamma texture as linear or the reverse.
    const bool specialized_signs = REXCVAR_GET(spirv_specialize_texture_signs);
    uint32_t memo_texture_signs[8] = {};
    if (specialized_signs) {
      for (uint32_t mask = used_texture_mask; mask; mask &= mask - 1) {
        const uint32_t index = uint32_t(std::countr_zero(mask));
        memo_texture_signs[index >> 2] |=
            uint32_t(texture_cache_->GetActiveTextureSwizzledSigns(index)) << ((index & 3) * 8);
      }
    }
    PipelineMemo& memo = pipeline_memos_[StateMemoSlot(
        memo_state, uint64_t(uintptr_t(vertex_shader_translation)),
        uint64_t(uintptr_t(pixel_shader_translation)) ^
            uint64_t(pipeline_render_pass_key.key) << 3 ^ uint64_t(normalized_color_mask) << 35)];
    if (memo.handle && memo.state_epoch == memo_state &&
        memo.vertex_translation == vertex_shader_translation &&
        memo.pixel_translation == pixel_shader_translation &&
        memo.host_primitive_type == uint32_t(primitive_processing_result.host_primitive_type) &&
        memo.tessellation_mode == uint32_t(primitive_processing_result.tessellation_mode) &&
        memo.host_primitive_reset_enabled ==
            primitive_processing_result.host_primitive_reset_enabled &&
        memo.normalized_depth_control == normalized_depth_control.value &&
        memo.normalized_color_mask == normalized_color_mask &&
        memo.render_pass_key == pipeline_render_pass_key.key &&
        (!specialized_signs ||
         !std::memcmp(memo.texture_signs, memo_texture_signs, sizeof(memo_texture_signs)))) {
      // The description would be the same: the register state it reads has not
      // changed, nor have the shaders, primitive or render pass.
      pipeline = memo.pipeline;
      pipeline_layout_provider = memo.layout;
      pipeline_handle = memo.handle;
    } else {
      if (!pipeline_cache_->ConfigurePipeline(vertex_shader_translation, pixel_shader_translation,
                                              primitive_processing_result, normalized_depth_control,
                                              normalized_color_mask, pipeline_render_pass_key,
                                              pipeline, pipeline_layout_provider,
                                              &pipeline_handle)) {
        memo.handle = nullptr;
        return draw_fail("configure_pipeline");
      }
      memo.state_epoch = memo_state;
      memo.vertex_translation = vertex_shader_translation;
      memo.pixel_translation = pixel_shader_translation;
      memo.host_primitive_type = uint32_t(primitive_processing_result.host_primitive_type);
      memo.tessellation_mode = uint32_t(primitive_processing_result.tessellation_mode);
      memo.host_primitive_reset_enabled = primitive_processing_result.host_primitive_reset_enabled;
      memo.normalized_depth_control = normalized_depth_control.value;
      memo.normalized_color_mask = normalized_color_mask;
      memo.render_pass_key = pipeline_render_pass_key.key;
      std::memcpy(memo.texture_signs, memo_texture_signs, sizeof(memo_texture_signs));
      memo.pipeline = pipeline;
      memo.layout = pipeline_layout_provider;
      memo.handle = pipeline_handle;
    }
  }
  bool pipeline_is_placeholder = false;
  // Reload the current handle state to observe async hot-swap completions that
  // may happen between pipeline configuration and binding.
  pipeline_cache_->GetPipelineAndLayoutByHandle(pipeline_handle, pipeline, pipeline_layout_provider,
                                                &pipeline_is_placeholder);
  // A program keeps only built pipelines.
  if (pipeline_is_placeholder) program_recordable = false;
  if (REXCVAR_GET(async_shader_compilation) && pipeline_is_placeholder &&
      pixel_shader_modification.pixel.object_slot_output) {
    // UP-1.7: the slot-writing variant's pipeline is new even when the base
    // one is cached, so waiting for it stalled the frame (up to the wait per
    // draw, over a second a frame driving into new areas). Draw with the base
    // pipeline (camera motion) until the variant is built.
    SpirvShaderTranslator::Modification base_modification = pixel_shader_modification;
    base_modification.pixel.object_slot_output = 0;
    auto* base_translation = static_cast<VulkanShader::VulkanTranslation*>(
        pixel_shader->GetOrCreateTranslation(base_modification.value));
    VkPipeline base_pipeline;
    const VulkanPipelineCache::PipelineLayoutProvider* base_layout_provider = nullptr;
    void* base_handle = nullptr;
    bool base_is_placeholder = true;
    if (pipeline_cache_->RequestShadersTranslated(vertex_shader_translation, base_translation) ==
            VulkanPipelineCache::TranslationRequest::kReady &&
        pipeline_cache_->ConfigurePipeline(vertex_shader_translation, base_translation,
                                           primitive_processing_result, normalized_depth_control,
                                           normalized_color_mask, pipeline_render_pass_key,
                                           base_pipeline, base_layout_provider, &base_handle)) {
      pipeline_cache_->GetPipelineAndLayoutByHandle(base_handle, base_pipeline,
                                                    base_layout_provider, &base_is_placeholder);
    }
    if (!base_is_placeholder) {
      pipeline = base_pipeline;
      pipeline_layout_provider = base_layout_provider;
      pipeline_is_placeholder = false;
      ++object_slot_fallback_draws_;
    }
  }
  // vulkan_async_pipeline_bind_on_replay: recorded with the pipeline bound
  // when the submission replays, so the recorder moves on and asks for the
  // next draw's pipeline while the workers build this one.
  const bool bind_pending_pipeline = REXCVAR_GET(async_shader_compilation) &&
                                     pipeline_is_placeholder &&
                                     pipeline_cache_->binds_on_replay() &&
                                     pipeline_layout_provider != nullptr;
  if (bind_pending_pipeline) {
    ++pending_pipeline_binds_;
  } else if (REXCVAR_GET(async_shader_compilation) && pipeline_is_placeholder) {
    // A skipped draw is missing from its render targets, and a resolve of
    // them keeps the gap in a texture until the title draws that texture
    // again: menu and event backgrounds stayed corrupted (issue #328). Give
    // the worker building the pipeline a moment first; the submission waits
    // for the workers at its end anyway.
    const int32_t wait_ms = REXCVAR_GET(vulkan_async_pipeline_wait_ms);
    if (wait_ms > 0) {
      const auto wait_start = std::chrono::steady_clock::now();
      const auto deadline = wait_start + std::chrono::milliseconds(wait_ms);
      while (pipeline_is_placeholder && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        pipeline_cache_->GetPipelineAndLayoutByHandle(pipeline_handle, pipeline,
                                                      pipeline_layout_provider,
                                                      &pipeline_is_placeholder);
      }
      const auto waited = std::chrono::steady_clock::now() - wait_start;
      if (const int32_t log_ms = REXCVAR_GET(vulkan_log_pipeline_waits_ms);
          log_ms > 0 && waited >= std::chrono::milliseconds(log_ms)) {
        REXGPU_WARN("Draw waited {:.1f} ms for pipeline VS {:016X} PS {:016X} (slot variant {}, "
                    "{})",
                    std::chrono::duration<double, std::milli>(waited).count(),
                    vertex_shader->ucode_data_hash(),
                    pixel_shader ? pixel_shader->ucode_data_hash() : 0,
                    uint32_t(pixel_shader_modification.pixel.object_slot_output),
                    pipeline_is_placeholder ? "skipped" : "built");
      }
    }
    if (pipeline_is_placeholder) {
      frame_used_async_placeholder_pipeline_ = true;
      return true;
    }
  }
  if (pipeline_layout_provider == nullptr ||
      (pipeline == VK_NULL_HANDLE && !bind_pending_pipeline)) {
    return draw_fail("pipeline_lookup");
  }
  if (bind_pending_pipeline) {
    deferred_command_buffer_.CmdBindPendingGraphicsPipeline(pipeline_handle);
    // Unknown until the replay: the next draw binds again.
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  } else if (current_guest_graphics_pipeline_ != pipeline) {
    deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    current_guest_graphics_pipeline_ = pipeline;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  }

  // Update the graphics pipeline, and if the new graphics pipeline has a
  // different layout, invalidate incompatible descriptor sets before updating
  // current_guest_graphics_pipeline_layout_.
  auto pipeline_layout = static_cast<const PipelineLayout*>(pipeline_layout_provider);
  if (current_guest_graphics_pipeline_layout_ != pipeline_layout) {
    if (current_guest_graphics_pipeline_layout_) {
      // Keep descriptor set layouts for which the new pipeline layout is
      // compatible with the previous one (pipeline layouts are compatible for
      // set N if set layouts 0 through N are compatible).
      uint32_t descriptor_sets_kept = uint32_t(SpirvShaderTranslator::kDescriptorSetCount);
      if (current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_vertex_ref() !=
          pipeline_layout->descriptor_set_layout_textures_vertex_ref()) {
        descriptor_sets_kept = std::min(
            descriptor_sets_kept, uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex));
      }
      if (current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_pixel_ref() !=
          pipeline_layout->descriptor_set_layout_textures_pixel_ref()) {
        descriptor_sets_kept = std::min(
            descriptor_sets_kept, uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel));
      }
      current_graphics_descriptor_sets_bound_up_to_date_ &=
          (UINT32_C(1) << descriptor_sets_kept) - 1;
    } else {
      // No or unknown pipeline layout previously bound - all bindings are in an
      // indeterminate state.
      current_graphics_descriptor_sets_bound_up_to_date_ = 0;
    }
    current_guest_graphics_pipeline_layout_ = pipeline_layout;
  }

  DrawCostMark(kCostPipeline);
  bool host_render_targets_used =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets;
  uint32_t draw_resolution_scale_x = texture_cache_->draw_resolution_scale_x();
  uint32_t draw_resolution_scale_y = texture_cache_->draw_resolution_scale_y();
  if (fh1_native_executor_) {
    const uint32_t factor = fh1_native_executor_->draw_coordinate_scale();
    draw_resolution_scale_x *= factor;
    draw_resolution_scale_y *= factor;
  }

  // Get dynamic rasterizer state.
  draw_util::ViewportInfo viewport_info;
  // Just handling maxViewportDimensions is enough - viewportBoundsRange[1] must
  // be at least 2 * max(maxViewportDimensions[0...1]) - 1, and
  // maxViewportDimensions must be greater than or equal to the size of the
  // largest possible framebuffer attachment (if the viewport has positive
  // offset and is between maxViewportDimensions and viewportBoundsRange[1],
  // GetHostViewportInfo will adjust ndc_scale/ndc_offset to clamp it, and the
  // clamped range will be outside the largest possible framebuffer anyway.
  // FIXME(Triang3l): Possibly handle maxViewportDimensions and
  // viewportBoundsRange separately because when using fragment shader
  // interlocks, framebuffers are not used, while the range may be wider than
  // dimensions? Though viewport bigger than 4096 - the smallest possible
  // maximum dimension (which is below the 8192 texture size limit on the Xbox
  // 360) - and with offset, is probably a situation that never happens in real
  // life. Or even disregard the viewport bounds range in the fragment shader
  // interlocks case completely - apply the viewport and the scissor offset
  // directly to pixel address and to things like ps_param_gen.
  const double hud_squeeze = REXCVAR_GET(fh1_hud_squeeze);
  // The HUD scale and safe zone shrink or grow the HUD around the centre,
  // only for HUD draws over this frame's scene (fh1_native_executor).
  const double hud_scale = hud_scale_now();
  const uint32_t viewport_resolution_scale = draw_resolution_scale_x | draw_resolution_scale_y << 16;
  if (program_hit && program_draw->resolution_scale == viewport_resolution_scale) {
    viewport_info = program_draw->viewport;
  } else {
    draw_program_stats_.derived_viewport += program_draw != nullptr;
    ViewportMemo& viewport_memo = viewport_memos_[StateMemoSlot(
        memo_state, uint64_t(uintptr_t(pixel_shader)),
        uint64_t(normalized_depth_control.value) << 32 | normalized_color_mask)];
    if (viewport_memo.state_epoch == memo_state && viewport_memo.pixel_shader == pixel_shader &&
        viewport_memo.depth_control == normalized_depth_control.value &&
        viewport_memo.color_mask == normalized_color_mask &&
        viewport_memo.resolution_scale == viewport_resolution_scale &&
        viewport_memo.hud_squeeze == hud_squeeze && viewport_memo.hud_scale == hud_scale) {
      viewport_info = viewport_memo.info;
    } else {
      draw_util::GetHostViewportInfo(
          regs, draw_resolution_scale_x, draw_resolution_scale_y, false,
          device_properties.maxViewportDimensions[0], device_properties.maxViewportDimensions[1],
          true, normalized_depth_control,
          host_render_targets_used && render_target_cache_->depth_float24_convert_in_pixel_shader(),
          host_render_targets_used, pixel_shader && pixel_shader->writes_depth(), viewport_info);
      // FH1's HUD under Hor+, as on D3D12 (fh1_hud_squeeze): its draws into the
      // front buffer's 2_10_10_10_AS_10_10_10_10 view keep 16:9 proportions.
      if (hud_squeeze > 1.0 && normalized_color_mask &&
          regs.Get<reg::RB_COLOR_INFO>(XE_GPU_REG_RB_COLOR_INFO).color_format ==
              xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10) {
        viewport_info.ndc_scale[0] = float(viewport_info.ndc_scale[0] / hud_squeeze);
        viewport_info.ndc_offset[0] = float(viewport_info.ndc_offset[0] / hud_squeeze);
      }
      if (hud_scale != 1.0) {
        for (uint32_t i = 0; i < 2; ++i) {
          viewport_info.ndc_scale[i] = float(viewport_info.ndc_scale[i] * hud_scale);
          viewport_info.ndc_offset[i] = float(viewport_info.ndc_offset[i] * hud_scale);
        }
      }
      viewport_memo.state_epoch = memo_state;
      viewport_memo.pixel_shader = pixel_shader;
      viewport_memo.depth_control = normalized_depth_control.value;
      viewport_memo.color_mask = normalized_color_mask;
      viewport_memo.resolution_scale = viewport_resolution_scale;
      viewport_memo.hud_squeeze = hud_squeeze;
      viewport_memo.hud_scale = hud_scale;
      viewport_memo.info = viewport_info;
    }
  }
  // Recorded before the jitter, which is the frame's.
  const draw_util::ViewportInfo program_viewport = viewport_info;
  // UP-1.5: a temporal upscaler's sub-pixel jitter, on the scene's draws
  // only (a host pixel is 2 / extent in NDC).
  float jitter_x, jitter_y;
  if (fh1_native_executor_ && fh1_native_executor_->GetSceneJitter(jitter_x, jitter_y) &&
      viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    viewport_info.ndc_offset[0] += 2.0f * jitter_x / float(viewport_info.xy_extent[0]);
    viewport_info.ndc_offset[1] += 2.0f * jitter_y / float(viewport_info.xy_extent[1]);
  }

  // fh1_coarse_shading leaves draws whose coverage the shader decides at full
  // rate: shaded per block, Turnip turns alpha-tested foliage into dithered
  // ghosts.
  // With fh1_coarse_shading_alpha_test, only alpha to coverage stays at full
  // rate: alpha-tested and killing draws are shaded per block too, their
  // edges in steps of the block.
  draw_coverage_from_shader_ =
      program_hit ? program_draw->coverage_from_shader : pixel_shader &&
      (REXCVAR_GET(fh1_coarse_shading_alpha_test)
           ? bool(regs.Get<reg::RB_COLORCONTROL>().alpha_to_mask_enable)
           : (pixel_shader->kills_pixels() ||
              draw_util::DoesCoverageDependOnAlpha(regs.Get<reg::RB_COLORCONTROL>())));

  // Update dynamic graphics pipeline state.
  UpdateDynamicState(viewport_info, primitive_polygonal, normalized_depth_control);

  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();

  // Whether to load the guest 32-bit (usually big-endian) vertex index
  // indirectly in the vertex shader if full 32-bit indices are not supported by
  // the host.
  bool shader_32bit_index_dma =
      !device_properties.fullDrawIndexUint32 &&
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
      vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32 &&
      primitive_processing_result.host_vertex_shader_type == Shader::HostVertexShaderType::kVertex;
  if (!device_properties.fullDrawIndexUint32 &&
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
      vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32 &&
      primitive_processing_result.host_vertex_shader_type !=
          Shader::HostVertexShaderType::kVertex) {
    // PrimitiveProcessor is expected to pre-convert this case to
    // ProcessedIndexBufferType::kHostConverted with host-endian 24-bit
    // indices. Keep drawing, but report if that pre-conversion didn't happen.
    static bool non_vertex_32bit_guest_dma_no_full_uint32_logged = false;
    if (!non_vertex_32bit_guest_dma_no_full_uint32_logged) {
      REXGPU_WARN(
          "Vulkan draw has host vertex shader type {} with guest DMA 32-bit "
          "indices on a device without fullDrawIndexUint32; expected "
          "PrimitiveProcessor to return host-converted indices",
          uint32_t(primitive_processing_result.host_vertex_shader_type));
      non_vertex_32bit_guest_dma_no_full_uint32_logged = true;
    }
  }

  DrawCostMark(kCostDynamicState);
  // Update system constants before uploading them.
  UpdateSystemConstantValues(primitive_polygonal, primitive_processing_result,
                             shader_32bit_index_dma, 0, viewport_info, used_texture_mask,
                             normalized_depth_control, normalized_color_mask);
  DrawCostMark(kCostSystemConstants);

  // Update uniform buffers and descriptor sets after binding the pipeline with
  // the new layout.
  if (!UpdateBindings(vertex_shader, pixel_shader)) {
    return draw_fail("update_bindings");
  }

  // Ensure vertex buffers are resident.
  const Shader::ConstantRegisterMap& constant_map_vertex = vertex_shader->constant_register_map();
  for (uint32_t i = 0; i < rex::countof(constant_map_vertex.vertex_fetch_bitmap); ++i) {
    uint32_t vfetch_bits_remaining = constant_map_vertex.vertex_fetch_bitmap[i];
    uint32_t j;
    while (rex::bit_scan_forward(vfetch_bits_remaining, &j)) {
      vfetch_bits_remaining &= ~(uint32_t(1) << j);
      uint32_t vfetch_index = i * 32 + j;
      uint64_t vfetch_bit = uint64_t(1) << (vfetch_index & 63);
      if (vertex_buffers_in_sync_[vfetch_index >> 6] & vfetch_bit) {
        continue;
      }
      xenos::xe_gpu_vertex_fetch_t vfetch_constant = regs.GetVertexFetch(vfetch_index);
      switch (vfetch_constant.type) {
        case xenos::FetchConstantType::kVertex:
          break;
        case xenos::FetchConstantType::kInvalidVertex:
          if (REXCVAR_GET(gpu_allow_invalid_fetch_constants)) {
            break;
          }
          REXGPU_WARN(
              "Vertex fetch constant {} ({:08X} {:08X}) has \"invalid\" type! "
              "This "
              "is incorrect behavior, but you can try bypassing this by "
              "launching Xenia with --gpu_allow_invalid_fetch_constants=true.",
              vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
          return false;
        default:
          REXGPU_WARN("Vertex fetch constant {} ({:08X} {:08X}) is completely invalid!",
                      vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
          return false;
      }
      VertexBufferState& state = vertex_buffer_states_[vfetch_index];
      if (state.address == vfetch_constant.address && state.size == vfetch_constant.size) {
        vertex_buffers_in_sync_[vfetch_index >> 6] |= vfetch_bit;
        continue;
      }
      SharedMemory::UploadKindScope upload_kind(*shared_memory_, SharedMemory::UploadKind::kVertex);
      if (!shared_memory_->RequestRange(vfetch_constant.address << 2, vfetch_constant.size << 2)) {
        REXGPU_ERROR(
            "Failed to request vertex buffer at 0x{:08X} (size {}) in the shared "
            "memory",
            vfetch_constant.address << 2, vfetch_constant.size << 2);
        return false;
      }
      state.address = vfetch_constant.address;
      state.size = vfetch_constant.size;
      vertex_buffers_in_sync_[vfetch_index >> 6] |= vfetch_bit;
    }
  }
  if (template_stats) {
    // The image views and samplers bound (both stages, in binding order).
    uint64_t views = 0;
    for (const VkDescriptorImageInfo& info : descriptor_write_image_info_) {
      views = (views ^ uint64_t(uintptr_t(info.imageView))) * UINT64_C(0xBF58476D1CE4E5B9);
      views = (views ^ uint64_t(uintptr_t(info.sampler))) * UINT64_C(0xBF58476D1CE4E5B9);
      views ^= views >> 31;
    }
    TemplateStatsDrawHost(
        views,
        fh1_native_executor_ && fh1_native_executor_->transfer_count() != template_transfers_before,
        shared_memory_->upload_request_count() != template_uploads_before);
  }

  DrawCostMark(kCostVertexBuffers);
  // Synchronize the memory pages backing memory scatter export streams, and
  // calculate the range that includes the streams for the buffer barrier.
  uint32_t memexport_extent_start = UINT32_MAX, memexport_extent_end = 0;
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    uint32_t memexport_range_base_bytes = memexport_range.base_address_dwords << 2;
    if (!shared_memory_->RequestRange(memexport_range_base_bytes, memexport_range.size_bytes)) {
      REXGPU_ERROR(
          "Failed to request memexport stream at 0x{:08X} (size {}) in the "
          "shared memory",
          memexport_range_base_bytes, memexport_range.size_bytes);
      return false;
    }
    memexport_extent_start = std::min(memexport_extent_start, memexport_range_base_bytes);
    memexport_extent_end =
        std::max(memexport_extent_end, memexport_range_base_bytes + memexport_range.size_bytes);
  }
  if (memexport_writes_possible && memexport_ranges_.empty()) {
    if (!shared_memory_->RequestRange(0, SharedMemory::kBufferSize)) {
      REXGPU_ERROR(
          "Failed to request full shared memory residency for unresolved "
          "memexport destinations");
      return false;
    }
  }

  // NA-2.3: the recorded draw's index version, or one made for the draw
  // being recorded (the copy is ordered before the draw like the scratch
  // copy below).
  uint32_t program_index_version = UINT32_MAX;
  const bool program_indices_owned =
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
      !shader_32bit_index_dma && !memexport_writes_possible;
  if (program_hit) {
    program_index_version = program_draw->index_version;
  } else if (program_recordable && program_indices_owned &&
             (!program_matched || program_compare)) {
    const uint32_t index_bytes =
        primitive_processing_result.host_draw_vertex_count *
        (primitive_processing_result.host_index_format == xenos::IndexFormat::kInt16 ? 2 : 4);
    program_index_version =
        AcquireIndexVersion(primitive_processing_result.guest_index_base, index_bytes);
    if (program_index_version == UINT32_MAX) program_recordable = false;
  }

  ScratchBufferAcquisition guest_dma_index_scratch_buffer;
  if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
      !shader_32bit_index_dma && memexport_writes_possible) {
    // Align with D3D12 behavior where memexporting draws using guest DMA indices
    // read a snapshot of indices to avoid read/write aliasing through shared
    // memory.
    VkDeviceSize guest_dma_index_size =
        VkDeviceSize(primitive_processing_result.host_draw_vertex_count) *
        (primitive_processing_result.host_index_format == xenos::IndexFormat::kInt16
             ? sizeof(uint16_t)
             : sizeof(uint32_t));
    if (guest_dma_index_size) {
      guest_dma_index_scratch_buffer = AcquireScratchGpuBuffer(
          guest_dma_index_size, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
      if (guest_dma_index_scratch_buffer.buffer() == VK_NULL_HANDLE) {
        return draw_fail("guest_dma_index_scratch_buffer");
      }

      shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
      SubmitBarriers(true);

      VkBufferCopy guest_dma_index_copy_region = {};
      guest_dma_index_copy_region.srcOffset = primitive_processing_result.guest_index_base;
      guest_dma_index_copy_region.dstOffset = 0;
      guest_dma_index_copy_region.size = guest_dma_index_size;
      deferred_command_buffer_.CmdVkCopyBuffer(shared_memory_->buffer(),
                                               guest_dma_index_scratch_buffer.buffer(), 1,
                                               &guest_dma_index_copy_region);
      PushBufferMemoryBarrier(
          guest_dma_index_scratch_buffer.buffer(), 0, guest_dma_index_size,
          guest_dma_index_scratch_buffer.GetStageMask(), VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
          guest_dma_index_scratch_buffer.GetAccessMask(), VK_ACCESS_INDEX_READ_BIT);
      guest_dma_index_scratch_buffer.SetStageMask(VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
      guest_dma_index_scratch_buffer.SetAccessMask(VK_ACCESS_INDEX_READ_BIT);
    }
  }

  // Insert the shared memory barrier if needed.
  // TODO(Triang3l): Find some PM4 command that can be used for indication of
  // when memexports should be awaited instead of inserting the barrier in Use
  // every time if memory export was done in the previous draw?
  if (memexport_extent_start < memexport_extent_end) {
    shared_memory_->Use(
        VulkanSharedMemory::Usage::kGuestDrawReadWrite,
        std::make_pair(memexport_extent_start, memexport_extent_end - memexport_extent_start));
  } else if (memexport_writes_possible) {
    // Stream constants can be invalid or dynamic, making the exact destination
    // unknown. Keep synchronization conservative similarly to D3D12 UAV
    // handling for memexport-capable draws.
    shared_memory_->Use(VulkanSharedMemory::Usage::kGuestDrawReadWrite,
                        std::make_pair(0u, SharedMemory::kBufferSize));
  } else {
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  }

  DrawCostMark(kCostMemexport);
  // After all commands that may dispatch, copy or insert barriers, submit
  // the barriers (may end the render pass), and (re)enter the render pass
  // before drawing.
  if (fh1_native_executor_) {
    fh1_native_executor_->BeginDrawRendering();
  } else {
    SubmitBarriersAndEnterRenderTargetCacheRenderPass(
        render_target_cache_->last_update_render_pass(),
        render_target_cache_->last_update_framebuffer());
  }

  DrawCostMark(kCostBeginRendering);
  // Draws inside the lists gpu_d3d_program marks, for the NA-3.2 ceiling.
  const int32_t program_probe = draw_program_ ? REXCVAR_GET(gpu_d3d_program_probe) : 0;
  const bool skip_draw_command = REXCVAR_GET(fh1_debug_skip_draw_calls) || program_probe == 2 ||
      (fh1_native_executor_ && fh1_native_executor_->DebugSkipRenderingDraw(fh1_draw));
  if (fh1_native_executor_) {
    fh1_native_executor_->DiscoverShaderDraw(vertex_shader_translation, pixel_shader_translation,
                                             used_texture_mask, fh1_draw, skip_draw_command);
  }
  uint64_t draw_gpu_timing = UINT64_MAX;
  if (fh1_native_executor_ && REXCVAR_GET(fh1_native_gpu_profile_draws)) {
    draw_gpu_timing = fh1_native_executor_->BeginLabelGpuTiming(
        fmt::format("P {:016X}", pixel_shader ? pixel_shader->ucode_data_hash() : 0).c_str());
  }
  const uint32_t vis_query =
      fh1_native_executor_
          ? fh1_native_executor_->VisBegin(fh1_draw, census_depth_control,
                                           primitive_processing_result.host_draw_vertex_count)
          : UINT32_MAX;
  // Draw.
  if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kNone ||
      shader_32bit_index_dma) {
    ++pending_draw_calls_;
    if (!skip_draw_command) deferred_command_buffer_.CmdVkDraw(
        (REXCVAR_GET(fh1_debug_tiny_draws) || program_probe == 1)
            ? std::min(primitive_processing_result.host_draw_vertex_count, uint32_t(3))
            : primitive_processing_result.host_draw_vertex_count,
        1, 0, 0);
  } else {
    std::pair<VkBuffer, VkDeviceSize> index_buffer;
    switch (primitive_processing_result.index_buffer_type) {
      case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA:
        if (program_hit && program_index_version != UINT32_MAX) {
          IndexVersion& version = index_versions_[program_index_version];
          index_buffer.first = index_arena_buffer_;
          index_buffer.second = version.offset;
          version.last_submission = GetCurrentSubmission();
          ++draw_program_stats_.index_hits;
        } else if (guest_dma_index_scratch_buffer.buffer() != VK_NULL_HANDLE) {
          index_buffer.first = guest_dma_index_scratch_buffer.buffer();
          index_buffer.second = 0;
        } else {
          index_buffer.first = shared_memory_->buffer();
          index_buffer.second = primitive_processing_result.guest_index_base;
        }
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted:
        index_buffer = primitive_processor_->GetConvertedIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
        index_buffer = primitive_processor_->GetBuiltinIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      default:
        assert_unhandled_case(primitive_processing_result.index_buffer_type);
        return draw_fail("unexpected_index_buffer_type");
    }
    deferred_command_buffer_.CmdVkBindIndexBuffer(
        index_buffer.first, index_buffer.second,
        primitive_processing_result.host_index_format == xenos::IndexFormat::kInt16
            ? VK_INDEX_TYPE_UINT16
            : VK_INDEX_TYPE_UINT32);
    ++pending_draw_calls_;
    if (!skip_draw_command) deferred_command_buffer_.CmdVkDrawIndexed(
        (REXCVAR_GET(fh1_debug_tiny_draws) || program_probe == 1)
            ? std::min(primitive_processing_result.host_draw_vertex_count, uint32_t(3))
            : primitive_processing_result.host_draw_vertex_count,
        1,
                                              0, 0, 0);
  }
#if defined(REXGPU_FH1_ORDERED_CENSUS)
  if (!skip_draw_command && d3d12::Fh1FrameCensus::OrderedEnabled()) {
    d3d12::Fh1FrameCensus::OrderedDrawInputs inputs;
    const auto mix = [](uint64_t& hash, const uint32_t* words, size_t count) {
      for (size_t i = 0; i < count; ++i) {
        hash = (hash ^ words[i]) * 0x100000001B3ull;
      }
    };
    inputs.textures = 0xCBF29CE484222325ull;
    for (uint32_t mask = used_texture_mask, index; rex::bit_scan_forward(mask, &index);
         mask &= ~(uint32_t(1) << index)) {
      mix(inputs.textures, &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 6 * index], 6);
    }
    inputs.vertices = 0xCBF29CE484222325ull;
    for (const Shader::VertexBinding& binding : vertex_shader->vertex_bindings()) {
      mix(inputs.vertices,
          &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 2 * binding.fetch_constant], 2);
    }
    inputs.index_base = index_buffer_info ? index_buffer_info->guest_base : 0;
    inputs.blend = regs.values[XE_GPU_REG_RB_BLENDCONTROL0];
    inputs.list = draw_list_ptr_;
    inputs.dynamic_state = 0xCBF29CE484222325ull;
    mix(inputs.dynamic_state, &regs.values[XE_GPU_REG_PA_CL_VPORT_XSCALE], 6);
    mix(inputs.dynamic_state, &regs.values[XE_GPU_REG_PA_SC_WINDOW_OFFSET], 3);
    mix(inputs.dynamic_state, &regs.values[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL], 2);
    mix(inputs.dynamic_state, &regs.values[XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE], 4);
    mix(inputs.dynamic_state, &regs.values[XE_GPU_REG_RB_STENCILREFMASK], 1);
    mix(inputs.dynamic_state, &regs.values[XE_GPU_REG_PA_SU_SC_MODE_CNTL], 1);
    d3d12::Fh1FrameCensus::ObserveOrderedDraw(observation_frame_sequence_,
                                              ordered_census_pass_, pipeline_handle, inputs);
  }
#endif
  Checkpoint(CheckpointKind::kDrawEnd);
  if (fh1_native_executor_) {
    fh1_native_executor_->VisEnd(vis_query);
    fh1_native_executor_->EndLabelGpuTiming(draw_gpu_timing);
    fh1_native_executor_->NativeDrawIssued(fh1_draw);
  }

  // Invalidate textures in memexported memory and watch for changes.
  if (!memexport_ranges_.empty()) {
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      shared_memory_->RangeWrittenByGpu(memexport_range.base_address_dwords << 2,
                                        memexport_range.size_bytes);
    }
  } else if (memexport_writes_possible) {
    // Stream constants can be invalid or dynamic, so exact destinations may be
    // unknown. Keep invalidation conservative in this case.
    shared_memory_->RangeWrittenByGpu(0, SharedMemory::kBufferSize);
  }

  // The readback setting is resolved through the cvar registry (a lock and a
  // string allocation), so only for draws that export memory.
  if (!memexport_ranges_.empty() &&
      IsReadbackMemexportEnabled(REXCVAR_GET(vulkan_readback_memexport))) {
    uint32_t memexport_total_size = 0;
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      memexport_total_size += memexport_range.size_bytes;
    }
    if (memexport_total_size) {
      if (REXCVAR_GET(readback_memexport_fast)) {
        IssueDraw_MemexportReadbackFastPath(memexport_total_size);
      } else {
        IssueDraw_MemexportReadbackFullPath(memexport_total_size);
      }
    }
  }

  if (program_draw && !program_hit && (!program_matched || program_compare)) {
    DrawProgramRecord(*program_draw, program_recordable, program_compare,
                      ProgramDrawOutputs{memo_state, prim_type, index_count, major_mode_explicit,
                                         index_buffer_info != nullptr, vertex_shader,
                                         pixel_shader, primitive_polygonal, is_rasterization_done,
                                         normalized_depth_control, normalized_color_mask,
                                         &primitive_processing_result,
                                         vertex_shader_modification, pixel_shader_modification,
                                         vertex_shader_translation, pixel_shader_translation,
                                         pipeline_render_pass_key.key, pipeline_handle,
                                         &program_viewport, viewport_resolution_scale,
                                         hud_squeeze, hud_scale,
                                         pixel_shader_modification.pixel.object_slot_output != 0,
                                         program_indices_owned, program_index_version});
  }

  DrawCostMark(kCostDraw);
  if (draw_cost_.sampling) {
    // Only draws that completed count; one that returned early is dropped.
    for (uint32_t step = 0; step < kCostStepCount; ++step) {
      draw_cost_.frame_steps[step] += draw_cost_.pending[step];
    }
    ++draw_cost_.frame_sampled;
    draw_cost_.sampling = false;
  }
  return true;
}

bool VulkanCommandProcessor::IssueDraw_MemexportReadbackFullPath(uint32_t total_size) {
  if (!total_size || memexport_ranges_.empty()) {
    return true;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  VkBuffer readback_buffer = VK_NULL_HANDLE;
  VkDeviceMemory readback_memory = VK_NULL_HANDLE;
  uint32_t readback_memory_type = UINT32_MAX;
  VkDeviceSize readback_memory_size = 0;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, total_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, readback_buffer, readback_memory,
          &readback_memory_type, &readback_memory_size)) {
    REXGPU_ERROR("Failed to create a Vulkan memexport readback buffer");
    return true;
  }

  shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  SubmitBarriers(true);

  uint32_t readback_offset = 0;
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    VkBufferCopy readback_region = {};
    readback_region.srcOffset = memexport_range.base_address_dwords << 2;
    readback_region.dstOffset = readback_offset;
    readback_region.size = memexport_range.size_bytes;
    deferred_command_buffer_.CmdVkCopyBuffer(shared_memory_->buffer(), readback_buffer, 1,
                                             &readback_region);
    readback_offset += memexport_range.size_bytes;
  }
  PushBufferMemoryBarrier(readback_buffer, 0, total_size, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_HOST_READ_BIT);

  if (!AwaitAllQueueOperationsCompletion()) {
    REXGPU_ERROR("Failed to await completion of Vulkan memexport readback");
    dfn.vkDestroyBuffer(device, readback_buffer, nullptr);
    dfn.vkFreeMemory(device, readback_memory, nullptr);
    return true;
  }

  void* readback_mapping = nullptr;
  if (dfn.vkMapMemory(device, readback_memory, 0, VK_WHOLE_SIZE, 0, &readback_mapping) !=
      VK_SUCCESS) {
    REXGPU_ERROR("Failed to map a Vulkan memexport readback buffer");
    dfn.vkDestroyBuffer(device, readback_buffer, nullptr);
    dfn.vkFreeMemory(device, readback_memory, nullptr);
    return true;
  }

  if (!(vulkan_device->memory_types().host_coherent & (uint32_t(1) << readback_memory_type))) {
    VkMappedMemoryRange readback_memory_range = {};
    readback_memory_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    readback_memory_range.memory = readback_memory;
    readback_memory_range.offset = 0;
    readback_memory_range.size = std::min(
        rex::round_up(VkDeviceSize(total_size), vulkan_device->properties().nonCoherentAtomSize),
        readback_memory_size);
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &readback_memory_range);
  }

  const uint8_t* readback_bytes = reinterpret_cast<const uint8_t*>(readback_mapping);
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    std::memcpy(memory_->TranslatePhysical(memexport_range.base_address_dwords << 2),
                readback_bytes, memexport_range.size_bytes);
    readback_bytes += memexport_range.size_bytes;
  }
  dfn.vkUnmapMemory(device, readback_memory);
  dfn.vkDestroyBuffer(device, readback_buffer, nullptr);
  dfn.vkFreeMemory(device, readback_memory, nullptr);
  return true;
}

bool VulkanCommandProcessor::IssueDraw_MemexportReadbackFastPath(uint32_t total_size) {
  if (!total_size || memexport_ranges_.empty()) {
    return true;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  const uint64_t readback_key =
      MakeMemexportReadbackKey(memexport_ranges_.front().base_address_dwords, total_size);
  ReadbackBuffer& readback = memexport_readback_buffers_[readback_key];
  readback.last_used_frame = frame_current_;

  auto ensure_readback_slot = [&](uint32_t index, uint32_t size) -> bool {
    if (readback.buffers[index] != VK_NULL_HANDLE && readback.memories[index] != VK_NULL_HANDLE &&
        readback.mapped_data[index] != nullptr && size <= readback.sizes[index]) {
      return true;
    }

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VkDeviceMemory new_memory = VK_NULL_HANDLE;
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            ui::vulkan::util::MemoryPurpose::kReadback, new_buffer, new_memory)) {
      return false;
    }

    void* new_mapping = nullptr;
    if (dfn.vkMapMemory(device, new_memory, 0, VK_WHOLE_SIZE, 0, &new_mapping) != VK_SUCCESS) {
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      dfn.vkFreeMemory(device, new_memory, nullptr);
      return false;
    }

    if (readback.buffers[index] != VK_NULL_HANDLE || readback.memories[index] != VK_NULL_HANDLE) {
      if (!AwaitAllQueueOperationsCompletion()) {
        dfn.vkUnmapMemory(device, new_memory);
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        dfn.vkFreeMemory(device, new_memory, nullptr);
        return false;
      }
      if (readback.mapped_data[index] != nullptr && readback.memories[index] != VK_NULL_HANDLE) {
        dfn.vkUnmapMemory(device, readback.memories[index]);
      }
      if (readback.buffers[index] != VK_NULL_HANDLE) {
        dfn.vkDestroyBuffer(device, readback.buffers[index], nullptr);
      }
      if (readback.memories[index] != VK_NULL_HANDLE) {
        dfn.vkFreeMemory(device, readback.memories[index], nullptr);
      }
    }

    readback.buffers[index] = new_buffer;
    readback.memories[index] = new_memory;
    readback.mapped_data[index] = new_mapping;
    readback.sizes[index] = size;
    readback.submission_written[index] = 0;
    readback.written_size[index] = 0;
    return true;
  };

  const uint32_t write_index = readback.current_index;
  const uint32_t read_index = 1 - write_index;
  const uint32_t readback_size = AlignReadbackBufferSize(total_size);
  if (!ensure_readback_slot(write_index, readback_size)) {
    return IssueDraw_MemexportReadbackFullPath(total_size);
  }

  shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  SubmitBarriers(true);

  uint32_t readback_offset = 0;
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    VkBufferCopy readback_region = {};
    readback_region.srcOffset = memexport_range.base_address_dwords << 2;
    readback_region.dstOffset = readback_offset;
    readback_region.size = memexport_range.size_bytes;
    deferred_command_buffer_.CmdVkCopyBuffer(shared_memory_->buffer(),
                                             readback.buffers[write_index], 1, &readback_region);
    readback_offset += memexport_range.size_bytes;
  }
  PushBufferMemoryBarrier(readback.buffers[write_index], 0, total_size,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
  readback.submission_written[write_index] = GetCurrentSubmission();
  readback.written_size[write_index] = total_size;

  CheckSubmissionFenceAndDeviceLoss(0);
  bool previous_slot_ready =
      readback.buffers[read_index] != VK_NULL_HANDLE &&
      readback.memories[read_index] != VK_NULL_HANDLE &&
      readback.mapped_data[read_index] != nullptr && total_size <= readback.sizes[read_index] &&
      total_size <= readback.written_size[read_index] && readback.submission_written[read_index] &&
      readback.submission_written[read_index] <= submission_completed_;
  if (!previous_slot_ready) {
    IssueDraw_MemexportReadbackFullPath(total_size);
    readback.current_index = read_index;
    return true;
  }

  VkMappedMemoryRange readback_memory_range = {};
  readback_memory_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  readback_memory_range.memory = readback.memories[read_index];
  readback_memory_range.offset = 0;
  readback_memory_range.size = VK_WHOLE_SIZE;
  dfn.vkInvalidateMappedMemoryRanges(device, 1, &readback_memory_range);

  const uint8_t* readback_bytes =
      reinterpret_cast<const uint8_t*>(readback.mapped_data[read_index]);
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    std::memcpy(memory_->TranslatePhysical(memexport_range.base_address_dwords << 2),
                readback_bytes, memexport_range.size_bytes);
    readback_bytes += memexport_range.size_bytes;
  }

  readback.current_index = read_index;
  return true;
}

bool VulkanCommandProcessor::IssueCopy() {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (!BeginSubmission(true)) {
    return false;
  }

  Checkpoint(CheckpointKind::kCopy);
  if (frame_dump_) {
    frame_dump_->RecordCopyInputs();
  }
  if (fh1_native_executor_) {
    const int32_t trace_vblank = REXCVAR_GET(gpu_trace_bins_vblank);
    if (trace_vblank >= 0 && trace_swaps_ == uint32_t(trace_vblank)) {
      TraceTiling("resolve", *register_file_, bin_select(), bin_mask(), trace_swaps_);
    }
    uint32_t written_address, written_length;
    return fh1_native_executor_->NativeResolve(written_address, written_length);
  }

  ReadbackResolveMode readback_mode = GetReadbackResolveMode(REXCVAR_GET(vulkan_readback_resolve));
  if (readback_mode == ReadbackResolveMode::kDisabled) {
    uint32_t written_address, written_length;
    return render_target_cache_->Resolve(*memory_, *shared_memory_, *texture_cache_,
                                         written_address, written_length);
  }

  return IssueCopy_ReadbackResolvePath();
}

bool VulkanCommandProcessor::IssueCopy_ReadbackResolvePath() {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  uint32_t written_address, written_length;
  if (!render_target_cache_->Resolve(*memory_, *shared_memory_, *texture_cache_, written_address,
                                     written_length)) {
    return false;
  }

  if (!written_length) {
    return true;
  }

  if (!memory_->TranslatePhysical(written_address)) {
    return true;
  }

  ReadbackResolveMode readback_mode = GetReadbackResolveMode(REXCVAR_GET(vulkan_readback_resolve));
  if (readback_mode == ReadbackResolveMode::kDisabled) {
    return true;
  }

  auto ensure_readback_slot = [&](ReadbackBuffer& readback, uint32_t index, uint32_t size) -> bool {
    if (readback.buffers[index] != VK_NULL_HANDLE && size <= readback.sizes[index] &&
        readback.mapped_data[index] != nullptr) {
      return true;
    }

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VkDeviceMemory new_memory = VK_NULL_HANDLE;
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            ui::vulkan::util::MemoryPurpose::kReadback, new_buffer, new_memory)) {
      REXGPU_ERROR("Failed to create a {} MB Vulkan resolve readback buffer", size >> 20);
      return false;
    }

    void* new_mapping = nullptr;
    if (dfn.vkMapMemory(device, new_memory, 0, VK_WHOLE_SIZE, 0, &new_mapping) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to map a Vulkan resolve readback buffer");
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      dfn.vkFreeMemory(device, new_memory, nullptr);
      return false;
    }

    if (readback.buffers[index] != VK_NULL_HANDLE || readback.memories[index] != VK_NULL_HANDLE) {
      if (!AwaitAllQueueOperationsCompletion()) {
        dfn.vkUnmapMemory(device, new_memory);
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        dfn.vkFreeMemory(device, new_memory, nullptr);
        return false;
      }
      if (readback.mapped_data[index] != nullptr && readback.memories[index] != VK_NULL_HANDLE) {
        dfn.vkUnmapMemory(device, readback.memories[index]);
      }
      if (readback.buffers[index] != VK_NULL_HANDLE) {
        dfn.vkDestroyBuffer(device, readback.buffers[index], nullptr);
      }
      if (readback.memories[index] != VK_NULL_HANDLE) {
        dfn.vkFreeMemory(device, readback.memories[index], nullptr);
      }
    }

    readback.buffers[index] = new_buffer;
    readback.memories[index] = new_memory;
    readback.mapped_data[index] = new_mapping;
    readback.sizes[index] = size;
    return true;
  };

  bool is_scaled = texture_cache_->IsDrawResolutionScaled();
  uint64_t resolve_key = MakeReadbackResolveKey(written_address, written_length);
  ReadbackBuffer& readback = readback_buffers_[resolve_key];
  readback.last_used_frame = frame_current_;
  uint32_t write_index = readback.current_index;
  uint32_t readback_size = AlignReadbackBufferSize(written_length);
  if (!ensure_readback_slot(readback, write_index, readback_size)) {
    return true;
  }

  if (is_scaled) {
    if (!resolve_downscale_pipeline_ || !resolve_downscale_pipeline_layout_) {
      return true;
    }

    reg::RB_COPY_DEST_INFO copy_dest_info = register_file_->Get<reg::RB_COPY_DEST_INFO>();
    const FormatInfo* format_info = FormatInfo::Get(uint32_t(copy_dest_info.copy_dest_format));
    uint32_t bits_per_pixel = format_info->bits_per_pixel;
    if (bits_per_pixel != 8 && bits_per_pixel != 16 && bits_per_pixel != 32 &&
        bits_per_pixel != 64) {
      return true;
    }

    uint32_t pixel_size_log2;
    if (!rex::bit_scan_forward(bits_per_pixel >> 3, &pixel_size_log2)) {
      return true;
    }
    uint32_t tile_size_1x = 32 * 32 * (uint32_t(1) << pixel_size_log2);
    uint32_t tile_count = written_length / tile_size_1x;
    if (!tile_count) {
      return true;
    }

    uint64_t scaled_start = 0, scaled_length = 0;
    if (!texture_cache_->GetScaledResolveRange(written_address, written_length, 0, scaled_start,
                                               scaled_length)) {
      return true;
    }
    if (!scaled_length) {
      return true;
    }

    VkBuffer scaled_resolve_buffer = texture_cache_->scaled_resolve_buffer();
    if (scaled_resolve_buffer == VK_NULL_HANDLE || scaled_start > uint64_t(UINT32_MAX)) {
      return true;
    }

    uint32_t downscale_buffer_size = AlignReadbackBufferSize(written_length);
    if (downscale_buffer_size > resolve_downscale_buffer_size_) {
      VkBuffer new_buffer = VK_NULL_HANDLE;
      VkDeviceMemory new_memory = VK_NULL_HANDLE;
      if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
              vulkan_device, downscale_buffer_size,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
              ui::vulkan::util::MemoryPurpose::kDeviceLocal, new_buffer, new_memory)) {
        REXGPU_ERROR("Failed to create a {} MB Vulkan resolve downscale buffer",
                     downscale_buffer_size >> 20);
        return true;
      }
      if (resolve_downscale_buffer_ != VK_NULL_HANDLE ||
          resolve_downscale_buffer_memory_ != VK_NULL_HANDLE) {
        if (!AwaitAllQueueOperationsCompletion()) {
          dfn.vkDestroyBuffer(device, new_buffer, nullptr);
          dfn.vkFreeMemory(device, new_memory, nullptr);
          return true;
        }
        if (resolve_downscale_buffer_ != VK_NULL_HANDLE) {
          dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
        }
        if (resolve_downscale_buffer_memory_ != VK_NULL_HANDLE) {
          dfn.vkFreeMemory(device, resolve_downscale_buffer_memory_, nullptr);
        }
      }
      resolve_downscale_buffer_ = new_buffer;
      resolve_downscale_buffer_memory_ = new_memory;
      resolve_downscale_buffer_size_ = downscale_buffer_size;
    }
    if (resolve_downscale_buffer_ == VK_NULL_HANDLE) {
      return true;
    }

    VkDescriptorSet descriptor_set = AllocateSingleTransientDescriptor(
        SingleTransientDescriptorLayout::kStorageBufferPairCompute);
    if (descriptor_set == VK_NULL_HANDLE) {
      return true;
    }

    VkDescriptorBufferInfo buffer_infos[2] = {};
    buffer_infos[0].buffer = scaled_resolve_buffer;
    buffer_infos[0].offset = 0;
    buffer_infos[0].range = VK_WHOLE_SIZE;
    buffer_infos[1].buffer = resolve_downscale_buffer_;
    buffer_infos[1].offset = 0;
    buffer_infos[1].range = written_length;

    VkWriteDescriptorSet descriptor_writes[2] = {};
    for (uint32_t i = 0; i < 2; ++i) {
      descriptor_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      descriptor_writes[i].dstSet = descriptor_set;
      descriptor_writes[i].dstBinding = i;
      descriptor_writes[i].descriptorCount = 1;
      descriptor_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      descriptor_writes[i].pBufferInfo = &buffer_infos[i];
    }
    dfn.vkUpdateDescriptorSets(device, 2, descriptor_writes, 0, nullptr);

    texture_cache_->UseScaledResolveBufferForRead();
    SubmitBarriers(true);

    VkBufferMemoryBarrier pre_barrier = {};
    pre_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    pre_barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    pre_barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    pre_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre_barrier.buffer = resolve_downscale_buffer_;
    pre_barrier.offset = 0;
    pre_barrier.size = written_length;
    deferred_command_buffer_.CmdVkPipelineBarrier(
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &pre_barrier, 0, nullptr);

    BindExternalComputePipeline(resolve_downscale_pipeline_);

    ResolveDownscaleConstants constants;
    constants.scale_x = texture_cache_->draw_resolution_scale_x();
    constants.scale_y = texture_cache_->draw_resolution_scale_y();
    constants.pixel_size_log2 = pixel_size_log2;
    constants.tile_count = tile_count;
    constants.source_offset_bytes = uint32_t(scaled_start);
    constants.half_pixel_offset = (REXCVAR_GET(readback_resolve_half_pixel_offset) &&
                                   (constants.scale_x > 1 || constants.scale_y > 1))
                                      ? 1u
                                      : 0u;
    deferred_command_buffer_.CmdVkPushConstants(resolve_downscale_pipeline_layout_,
                                                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants),
                                                &constants);
    deferred_command_buffer_.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                                     resolve_downscale_pipeline_layout_, 0, 1,
                                                     &descriptor_set, 0, nullptr);
    deferred_command_buffer_.CmdVkDispatch(tile_count, 1, 1);

    VkBufferMemoryBarrier downscale_barrier = {};
    downscale_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    downscale_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    downscale_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    downscale_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    downscale_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    downscale_barrier.buffer = resolve_downscale_buffer_;
    downscale_barrier.offset = 0;
    downscale_barrier.size = written_length;
    deferred_command_buffer_.CmdVkPipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                  VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                                                  &downscale_barrier, 0, nullptr);

    VkBufferCopy readback_region = {};
    readback_region.srcOffset = 0;
    readback_region.dstOffset = 0;
    readback_region.size = written_length;
    deferred_command_buffer_.CmdVkCopyBuffer(resolve_downscale_buffer_,
                                             readback.buffers[write_index], 1, &readback_region);
  } else {
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
    SubmitBarriers(true);

    VkBufferCopy readback_region = {};
    readback_region.srcOffset = written_address;
    readback_region.dstOffset = 0;
    readback_region.size = written_length;
    deferred_command_buffer_.CmdVkCopyBuffer(shared_memory_->buffer(),
                                             readback.buffers[write_index], 1, &readback_region);
  }

  PushBufferMemoryBarrier(readback.buffers[write_index], 0, written_length,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);

  bool use_delayed_sync =
      readback_mode == ReadbackResolveMode::kFast || readback_mode == ReadbackResolveMode::kSome;
  uint32_t read_index = write_index;
  if (use_delayed_sync) {
    read_index = 1 - write_index;
  } else if (!AwaitAllQueueOperationsCompletion()) {
    return true;
  }

  bool is_cache_miss = false;
  if (use_delayed_sync && (readback.buffers[read_index] == VK_NULL_HANDLE ||
                           written_length > readback.sizes[read_index] ||
                           readback.mapped_data[read_index] == nullptr)) {
    is_cache_miss = true;
    read_index = write_index;
    if (!AwaitAllQueueOperationsCompletion()) {
      return true;
    }
  }

  bool should_copy = (readback_mode == ReadbackResolveMode::kSome) ? is_cache_miss : true;
  if (should_copy && readback.buffers[read_index] != VK_NULL_HANDLE &&
      written_length <= readback.sizes[read_index] && readback.mapped_data[read_index] != nullptr) {
    VkMappedMemoryRange readback_memory_range = {};
    readback_memory_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    readback_memory_range.memory = readback.memories[read_index];
    readback_memory_range.offset = 0;
    readback_memory_range.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &readback_memory_range);

    uint8_t* destination = memory_->TranslatePhysical(written_address);
    if (destination) {
      std::memcpy(destination, readback.mapped_data[read_index], written_length);
    }
  }

  readback.current_index = 1 - readback.current_index;
  return true;
}

void VulkanCommandProcessor::EvictOldReadbackBuffers(
    std::unordered_map<uint64_t, ReadbackBuffer>& buffer_map) {
  if (buffer_map.empty()) {
    return;
  }

  const uint64_t eviction_frame_floor = (frame_current_ > kReadbackBufferEvictionAgeFrames)
                                            ? (frame_current_ - kReadbackBufferEvictionAgeFrames)
                                            : 0;
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  for (auto it = buffer_map.begin(); it != buffer_map.end();) {
    ReadbackBuffer& readback = it->second;
    bool evict =
        buffer_map.size() > kMaxReadbackBuffers || readback.last_used_frame < eviction_frame_floor;
    if (!evict) {
      ++it;
      continue;
    }
    for (uint32_t i = 0; i < 2; ++i) {
      if (readback.mapped_data[i] && readback.memories[i] != VK_NULL_HANDLE) {
        dfn.vkUnmapMemory(device, readback.memories[i]);
      }
      if (readback.buffers[i] != VK_NULL_HANDLE) {
        dfn.vkDestroyBuffer(device, readback.buffers[i], nullptr);
      }
      if (readback.memories[i] != VK_NULL_HANDLE) {
        dfn.vkFreeMemory(device, readback.memories[i], nullptr);
      }
      readback.buffers[i] = VK_NULL_HANDLE;
      readback.memories[i] = VK_NULL_HANDLE;
      readback.mapped_data[i] = nullptr;
      readback.sizes[i] = 0;
      readback.submission_written[i] = 0;
      readback.written_size[i] = 0;
    }
    it = buffer_map.erase(it);
  }
}

bool VulkanCommandProcessor::InitializeOcclusionQueryResources() {
  active_occlusion_query_ = {};
  occlusion_query_cursor_ = 0;
  occlusion_query_resources_available_ = false;
  occlusion_query_pool_ = VK_NULL_HANDLE;
  occlusion_query_readback_buffer_ = VK_NULL_HANDLE;
  occlusion_query_readback_memory_ = VK_NULL_HANDLE;
  occlusion_query_readback_memory_type_ = UINT32_MAX;
  occlusion_query_readback_memory_size_ = 0;
  occlusion_query_readback_mapping_ = nullptr;

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  VkDevice device = vulkan_device->device();

  VkQueryPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  pool_info.queryType = VK_QUERY_TYPE_OCCLUSION;
  pool_info.queryCount = kMaxOcclusionQueries;
  if (dfn.vkCreateQueryPool(device, &pool_info, nullptr, &occlusion_query_pool_) != VK_SUCCESS) {
    REXGPU_WARN(
        "VulkanCommandProcessor: Failed to create occlusion query pool, using fake sample counts");
    return false;
  }

  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, sizeof(uint64_t) * kMaxOcclusionQueries, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, occlusion_query_readback_buffer_,
          occlusion_query_readback_memory_, &occlusion_query_readback_memory_type_,
          &occlusion_query_readback_memory_size_)) {
    REXGPU_WARN(
        "VulkanCommandProcessor: Failed to create occlusion query readback buffer, using fake "
        "sample counts");
    ShutdownOcclusionQueryResources();
    return false;
  }

  if (dfn.vkMapMemory(device, occlusion_query_readback_memory_, 0, VK_WHOLE_SIZE, 0,
                      reinterpret_cast<void**>(&occlusion_query_readback_mapping_)) != VK_SUCCESS) {
    REXGPU_WARN(
        "VulkanCommandProcessor: Failed to map occlusion query readback buffer, using fake sample "
        "counts");
    ShutdownOcclusionQueryResources();
    return false;
  }

  occlusion_query_resources_available_ = true;
  return true;
}

void VulkanCommandProcessor::ShutdownOcclusionQueryResources() {
  DisableHostOcclusionQueries();

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  VkDevice device = vulkan_device->device();

  if (occlusion_query_readback_mapping_ && occlusion_query_readback_memory_ != VK_NULL_HANDLE) {
    dfn.vkUnmapMemory(device, occlusion_query_readback_memory_);
  }
  occlusion_query_readback_mapping_ = nullptr;
  if (occlusion_query_readback_buffer_ != VK_NULL_HANDLE) {
    dfn.vkDestroyBuffer(device, occlusion_query_readback_buffer_, nullptr);
  }
  if (occlusion_query_readback_memory_ != VK_NULL_HANDLE) {
    dfn.vkFreeMemory(device, occlusion_query_readback_memory_, nullptr);
  }
  if (occlusion_query_pool_ != VK_NULL_HANDLE) {
    dfn.vkDestroyQueryPool(device, occlusion_query_pool_, nullptr);
  }

  occlusion_query_pool_ = VK_NULL_HANDLE;
  occlusion_query_readback_buffer_ = VK_NULL_HANDLE;
  occlusion_query_readback_memory_ = VK_NULL_HANDLE;
  occlusion_query_readback_memory_type_ = UINT32_MAX;
  occlusion_query_readback_memory_size_ = 0;
}

bool VulkanCommandProcessor::AcquireOcclusionQueryIndex(uint32_t& host_index_out) {
  if (occlusion_query_cursor_ >= kMaxOcclusionQueries) {
    occlusion_query_cursor_ = 0;
  }
  host_index_out = occlusion_query_cursor_++;
  return true;
}

void VulkanCommandProcessor::DisableHostOcclusionQueries() {
  if (active_occlusion_query_.valid && occlusion_query_pool_ != VK_NULL_HANDLE) {
    // Cleared before EndSubmission, which otherwise ends the query a second
    // time: ending a query that is not active crashed Arm's Mali r44p1 driver
    // in vkCmdEndQuery (VUID-vkCmdEndQuery-None-01923).
    const uint32_t host_index = active_occlusion_query_.host_index;
    active_occlusion_query_ = {};
    if (BeginSubmission(true)) {
      EndRenderPass();
      deferred_command_buffer_.CmdVkEndQuery(occlusion_query_pool_, host_index);
      EndSubmission(false);
    }
  }
  active_occlusion_query_ = {};
  occlusion_query_cursor_ = 0;
  occlusion_query_resources_available_ = false;
}

bool VulkanCommandProcessor::BeginGuestOcclusionQuery(uint32_t sample_count_address) {
  if (IsNativeFullBypassActive()) {
    active_occlusion_query_ = {};
    return true;
  }
  if (!REXCVAR_GET(occlusion_query_enable) || !occlusion_query_resources_available_ ||
      occlusion_query_pool_ == VK_NULL_HANDLE || occlusion_query_readback_mapping_ == nullptr) {
    return false;
  }
  if (active_occlusion_query_.valid) {
    REXGPU_WARN(
        "VulkanCommandProcessor: Occlusion query begin issued while another query is active");
    DisableHostOcclusionQueries();
    return false;
  }

  uint32_t host_index = 0;
  if (!AcquireOcclusionQueryIndex(host_index)) {
    return false;
  }
  if (!BeginSubmission(true)) {
    return false;
  }

  EndRenderPass();

  DeferredCommandBuffer& command_buffer = deferred_command_buffer();
  command_buffer.CmdVkResetQueryPool(occlusion_query_pool_, host_index, 1);
  command_buffer.CmdVkBeginQuery(occlusion_query_pool_, host_index, 0);
  active_occlusion_query_.sample_count_address = sample_count_address;
  active_occlusion_query_.host_index = host_index;
  active_occlusion_query_.valid = true;
  return true;
}

bool VulkanCommandProcessor::EndGuestOcclusionQuery(uint32_t sample_count_address) {
  if (IsNativeFullBypassActive()) {
    active_occlusion_query_ = {};
    WriteGuestOcclusionResult(sample_count_address, 0);
    return true;
  }
  if (!REXCVAR_GET(occlusion_query_enable) || !occlusion_query_resources_available_ ||
      !active_occlusion_query_.valid || occlusion_query_pool_ == VK_NULL_HANDLE ||
      occlusion_query_readback_mapping_ == nullptr) {
    return false;
  }

  uint32_t host_index = active_occlusion_query_.host_index;
  active_occlusion_query_ = {};

  if (!BeginSubmission(true)) {
    return false;
  }

  EndRenderPass();

  DeferredCommandBuffer& command_buffer = deferred_command_buffer();
  command_buffer.CmdVkEndQuery(occlusion_query_pool_, host_index);
  command_buffer.CmdVkCopyQueryPoolResults(occlusion_query_pool_, host_index, 1,
                                           occlusion_query_readback_buffer_,
                                           sizeof(uint64_t) * host_index, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

  PERF_counter_inc(kOcclusionQueryEnds);
  {
    rex::perf::ScopedCounterNs census(rex::perf::CounterId::kOcclusionQueryAwaitNs);
    if (!EndSubmission(false)) {
      return false;
    }
    if (!AwaitAllQueueOperationsCompletion()) {
      return false;
    }
  }

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (!(vulkan_device->memory_types().host_coherent &
        (uint32_t(1) << occlusion_query_readback_memory_type_))) {
    VkMappedMemoryRange memory_range = {};
    memory_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    memory_range.memory = occlusion_query_readback_memory_;
    memory_range.offset = 0;
    memory_range.size =
        std::min(rex::round_up(VkDeviceSize(sizeof(uint64_t) * kMaxOcclusionQueries),
                               vulkan_device->properties().nonCoherentAtomSize),
                 occlusion_query_readback_memory_size_);
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &memory_range);
  }

  const uint64_t* results = reinterpret_cast<const uint64_t*>(occlusion_query_readback_mapping_);
  uint64_t samples = NormalizeOcclusionSamples(results[host_index]);
  WriteGuestOcclusionResult(sample_count_address, samples);
  return true;
}

uint64_t VulkanCommandProcessor::NormalizeOcclusionSamples(uint64_t samples) const {
  if (samples == 0 || !texture_cache_) {
    return samples;
  }
  uint64_t scale_x = texture_cache_->draw_resolution_scale_x();
  uint64_t scale_y = texture_cache_->draw_resolution_scale_y();
  uint64_t scale = scale_x * scale_y;
  if (scale > 1) {
    samples = (samples + (scale >> 1)) / scale;
  }
  const double multiplier = REXCVAR_GET(occlusion_query_sample_scale);
  if (multiplier != 1.0) {
    samples = uint64_t(std::max(0.0, double(samples) * multiplier + 0.5));
  }
  if (REXCVAR_GET(occlusion_query_log)) {
    REXGPU_INFO("Occlusion query: {} samples (guest resolution, x{:.2f})", samples, multiplier);
  }
  return samples;
}

void VulkanCommandProcessor::WriteGuestOcclusionResult(uint32_t sample_count_address,
                                                       uint64_t samples) {
  auto* sample_counts =
      memory_->TranslatePhysical<xenos::xe_gpu_depth_sample_counts*>(sample_count_address);
  if (!sample_counts) {
    return;
  }
  uint32_t clamped = samples > uint64_t(UINT32_MAX) ? UINT32_MAX : uint32_t(samples);
  sample_counts->Total_A = clamped;
  sample_counts->Total_B = 0;
  sample_counts->ZPass_A = clamped;
  sample_counts->ZPass_B = 0;
  sample_counts->ZFail_A = 0;
  sample_counts->ZFail_B = 0;
  sample_counts->StencilFail_A = 0;
  sample_counts->StencilFail_B = 0;
}

void VulkanCommandProcessor::CheckSubmissionFenceAndDeviceLoss(uint64_t await_submission) {
  // Only report once, no need to retry a wait that won't succeed anyway.
  if (device_lost_) {
    return;
  }

  if (await_submission >= GetCurrentSubmission()) {
    if (submission_open_) {
      EndSubmission(false);
    }
    // A submission won't be ended if it hasn't been started, or if ending
    // has failed - clamp the index.
    await_submission = GetCurrentSubmission() - 1;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  size_t fences_total = submissions_in_flight_fences_.size();
  if (async_submission_) {
    // Fences the worker has not submitted yet are not checked.
    const uint64_t submitted = submission_worker_submitted_.load(std::memory_order_acquire);
    fences_total = std::min(
        fences_total, size_t(submitted > submission_completed_ ? submitted - submission_completed_
                                                               : 0));
  }
  size_t fences_awaited = 0;
  if (await_submission > submission_completed_) {
    if (async_submission_) {
      AwaitSubmissionWorkerSubmitted(await_submission);
      fences_total = size_t(submission_worker_submitted_.load(std::memory_order_acquire) -
                            submission_completed_);
    }
    // Await in a blocking way if requested.
    // TODO(Triang3l): Await only one fence. "Fence signal operations that are
    // defined by vkQueueSubmit additionally include in the first
    // synchronization scope all commands that occur earlier in submission
    // order."
    const auto wait_start = std::chrono::steady_clock::now();
    const uint32_t fence_count = uint32_t(await_submission - submission_completed_);
    // All submissions are ordered on the single graphics queue, so waiting on
    // the latest fence covers all earlier submissions in queue order.
    VkResult wait_result =
        vulkan_device->WaitForFences(1, &submissions_in_flight_fences_[fence_count - 1], VK_TRUE);
    const int64_t wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - wait_start)
                                .count();
    PERF_counter_add(kGpuThreadFenceWaitNs, wait_ns);
    if (wait_ns >= 20'000'000) {
      const size_t slot = size_t(await_submission % kDiagSubmitRing);
      const uint64_t rec_id = g_diag_sub_id[slot].load(std::memory_order_acquire);
      const int64_t done_ns = g_diag_sub_done_ns[slot].load(std::memory_order_relaxed);
      const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count();
      const double since_sub_ms =
          (rec_id == await_submission && done_ns > 0) ? double(now_ns - done_ns) / 1e6 : -1.0;
      const uint32_t wait_sems =
          (rec_id == await_submission) ? g_diag_sub_wait_sems[slot].load(std::memory_order_relaxed)
                                       : 0u;
      REXGPU_WARN(
          "FENCE_WAIT[9127:WaitForFences] {:.2f} ms since_submit={:.2f} ms "
          "wait_sems={} sparse_total={} await={} completed={} count={} frame={} "
          "worker_sub={} res={}",
          double(wait_ns) / 1e6, since_sub_ms, wait_sems,
          g_diag_bind_sparse_count.load(std::memory_order_relaxed), await_submission,
          submission_completed_, fence_count, frame_current_,
          submission_worker_submitted_.load(std::memory_order_acquire), int32_t(wait_result));
    }
    if (wait_result == VK_SUCCESS) {
      fences_awaited += await_submission - submission_completed_;
    } else {
      REXGPU_ERROR("Failed to await submission completion Vulkan fences: VkResult {}",
                   int32_t(wait_result));
      if (wait_result == VK_ERROR_DEVICE_LOST) {
        device_lost_ = true;
        LogCheckpoints();
      }
    }
  }
  // Check how far into the submissions the GPU currently is, in order because
  // submission themselves can be executed out of order, but Xenia serializes
  // that for simplicity.
  while (fences_awaited < fences_total) {
    VkResult fence_status =
        dfn.vkWaitForFences(device, 1, &submissions_in_flight_fences_[fences_awaited], VK_TRUE, 0);
    if (fence_status != VK_SUCCESS) {
      if (fence_status == VK_ERROR_DEVICE_LOST) {
        device_lost_ = true;
      }
      break;
    }
    ++fences_awaited;
  }
  if (device_lost_) {
    LogCheckpoints();
    if (graphics_system_) {
      graphics_system_->OnHostGpuLossFromAnyThread(true);
    }
    return;
  }
  if (!fences_awaited) {
    // Not updated - no need to reclaim or download things.
    return;
  }
  // Reclaim fences.
  fences_free_.reserve(fences_free_.size() + fences_awaited);
  auto submissions_in_flight_fences_awaited_end = submissions_in_flight_fences_.cbegin();
  std::advance(submissions_in_flight_fences_awaited_end, fences_awaited);
  fences_free_.insert(fences_free_.cend(), submissions_in_flight_fences_.cbegin(),
                      submissions_in_flight_fences_awaited_end);
  submissions_in_flight_fences_.erase(submissions_in_flight_fences_.cbegin(),
                                      submissions_in_flight_fences_awaited_end);
  submission_completed_ += fences_awaited;

  // Reclaim semaphores.
  while (!submissions_in_flight_semaphores_.empty()) {
    const auto& semaphore_submission = submissions_in_flight_semaphores_.front();
    if (semaphore_submission.first > submission_completed_) {
      break;
    }
    semaphores_free_.push_back(semaphore_submission.second);
    submissions_in_flight_semaphores_.pop_front();
  }

  // Reclaim command pools.
  while (!command_buffers_submitted_.empty()) {
    const auto& command_buffer_pair = command_buffers_submitted_.front();
    if (command_buffer_pair.first > submission_completed_) {
      break;
    }
    command_buffers_writable_.push_back(command_buffer_pair.second);
    command_buffers_submitted_.pop_front();
  }

  shared_memory_->CompletedSubmissionUpdated();

  primitive_processor_->CompletedSubmissionUpdated();

  render_target_cache_->CompletedSubmissionUpdated();

  texture_cache_->CompletedSubmissionUpdated(submission_completed_);

  // Destroy objects scheduled for destruction.
  while (!destroy_framebuffers_.empty()) {
    const auto& destroy_pair = destroy_framebuffers_.front();
    if (destroy_pair.first > submission_completed_) {
      break;
    }
    dfn.vkDestroyFramebuffer(device, destroy_pair.second, nullptr);
    destroy_framebuffers_.pop_front();
  }
  while (!destroy_image_views_.empty()) {
    const auto& destroy_pair = destroy_image_views_.front();
    if (destroy_pair.first > submission_completed_) {
      break;
    }
    dfn.vkDestroyImageView(device, destroy_pair.second, nullptr);
    destroy_image_views_.pop_front();
  }
  while (!destroy_buffers_.empty()) {
    const auto& destroy_pair = destroy_buffers_.front();
    if (destroy_pair.first > submission_completed_) {
      break;
    }
    dfn.vkDestroyBuffer(device, destroy_pair.second, nullptr);
    destroy_buffers_.pop_front();
  }
  while (!destroy_images_.empty()) {
    const auto& destroy_pair = destroy_images_.front();
    if (destroy_pair.first > submission_completed_) {
      break;
    }
    dfn.vkDestroyImage(device, destroy_pair.second, nullptr);
    destroy_images_.pop_front();
  }
  while (!destroy_memory_.empty()) {
    const auto& destroy_pair = destroy_memory_.front();
    if (destroy_pair.first > submission_completed_) {
      break;
    }
    dfn.vkFreeMemory(device, destroy_pair.second, nullptr);
    destroy_memory_.pop_front();
  }
}

bool VulkanCommandProcessor::CanEndSubmissionImmediately() const {
  return !submission_open_ || (!scratch_buffer_used_ && !pipeline_cache_->IsCreatingPipelines());
}

bool VulkanCommandProcessor::BeginSubmission(bool is_guest_command) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (device_lost_) {
    return false;
  }

  bool is_opening_frame = is_guest_command && !frame_open_;
  if (submission_open_ && !is_opening_frame) {
    return true;
  }

  // Check the fence - needed for all kinds of submissions (to reclaim transient
  // resources early) and specifically for frames (not to queue too many), and
  // await the availability of the current frame. Also check whether the device
  // is still available, and whether the await was successful.
  uint64_t await_submission =
      is_opening_frame ? closed_frame_submissions_[frame_current_ % kMaxFramesInFlight] : 0;
  CheckSubmissionFenceAndDeviceLoss(await_submission);
  if (device_lost_ || submission_completed_ < await_submission) {
    return false;
  }

  if (is_opening_frame) {
    if (shared_memory_) {
      shared_memory_->BeginUploadFrame();
    }
    // Update the completed frame index, also obtaining the actual completed
    // frame number (since the CPU may be actually less than 3 frames behind)
    // before reclaiming resources tracked with the frame number.
    frame_completed_ = std::max(frame_current_, uint64_t(kMaxFramesInFlight)) - kMaxFramesInFlight;
    for (uint64_t frame = frame_completed_ + 1; frame < frame_current_; ++frame) {
      if (closed_frame_submissions_[frame % kMaxFramesInFlight] > submission_completed_) {
        break;
      }
      frame_completed_ = frame;
    }
  }

  if (!submission_open_) {
    submission_open_ = true;

    // Start a new deferred command buffer - will submit it to the real one in
    // the end of the submission (when async pipeline object creation requests
    // are fulfilled).
    deferred_command_buffer_.Reset();

    // Reset cached state of the command buffer.
    dynamic_viewport_update_needed_ = true;
    dynamic_scissor_update_needed_ = true;
    dynamic_depth_bias_update_needed_ = true;
    dynamic_blend_constants_update_needed_ = true;
    dynamic_stencil_compare_mask_front_update_needed_ = true;
    dynamic_stencil_compare_mask_back_update_needed_ = true;
    dynamic_stencil_write_mask_front_update_needed_ = true;
    dynamic_stencil_write_mask_back_update_needed_ = true;
    dynamic_stencil_reference_front_update_needed_ = true;
    dynamic_stencil_reference_back_update_needed_ = true;
    dynamic_fragment_shading_rate_update_needed_ = true;
    current_render_pass_ = VK_NULL_HANDLE;
    current_framebuffer_ = nullptr;
    in_render_pass_ = false;
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_compute_pipeline_ = VK_NULL_HANDLE;
    current_guest_graphics_pipeline_layout_ = nullptr;
    current_graphics_descriptor_sets_bound_up_to_date_ = 0;

    primitive_processor_->BeginSubmission();

    texture_cache_->BeginSubmission(GetCurrentSubmission());
    if (host_inputs_set_binding_) {
      UploadShaderHostInputNoise();
      if (!scene_ao_clear_ && scene_ao_frame_ + 1 < frame_current_) RecordSceneAoClear();
      RecordSceneCopyClear();
      RecordSceneBloomClear();
    }
    if (!is_opening_frame && frame_open_ && frame_timing_query_pool_ != VK_NULL_HANDLE) {
      FrameTimingSlot& slot = frame_timing_slots_[frame_current_ % kMaxFramesInFlight];
      if (slot.started && !slot.submission && !slot.sub_open &&
          slot.submission_count < kMaxTimedSubmissionsPerFrame) {
        const uint32_t query_base =
            uint32_t(frame_current_ % kMaxFramesInFlight) * kFrameTimingQueriesPerFrame;
        const uint32_t q_start =
            (slot.submission_count == 0u) ? 0u : (6u + (slot.submission_count - 1u) * 2u);
        deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                     frame_timing_query_pool_,
                                                     query_base + q_start);
        slot.sub_open = true;
      }
    }
  }

  if (is_opening_frame) {
    // Completed frames' timestamps first, so their slots are free for reuse.
    ReadFrameGpuTiming();
    BeginFrameGpuTiming();
    if (fh1_native_executor_) fh1_native_executor_->GpuFrameOpened();

    frame_open_ = true;
    frame_used_async_placeholder_pipeline_ = false;

    // Reset bindings that depend on transient data.
    std::memset(current_float_constant_map_vertex_, 0, sizeof(current_float_constant_map_vertex_));
    std::memset(current_float_constant_map_pixel_, 0, sizeof(current_float_constant_map_pixel_));
    std::memset(current_graphics_descriptor_sets_, 0, sizeof(current_graphics_descriptor_sets_));
    current_constant_buffers_up_to_date_ = 0;
    current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
        shared_memory_and_edram_descriptor_set_;
    current_graphics_descriptor_set_values_up_to_date_ =
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram;

    // Reclaim pool pages - no need to do this every small submission since some
    // may be reused.
    // FIXME(Triang3l): This will result in a memory leak if the guest is not
    // presenting.
    uniform_buffer_pool_->Reclaim(frame_completed_);
    while (!single_transient_descriptors_used_.empty()) {
      const UsedSingleTransientDescriptor& used_transient_descriptor =
          single_transient_descriptors_used_.front();
      if (used_transient_descriptor.frame > frame_completed_) {
        break;
      }
      single_transient_descriptors_free_[size_t(used_transient_descriptor.layout)].push_back(
          used_transient_descriptor.set);
      single_transient_descriptors_used_.pop_front();
    }
    while (!constants_transient_descriptors_used_.empty()) {
      const std::pair<uint64_t, VkDescriptorSet>& used_transient_descriptor =
          constants_transient_descriptors_used_.front();
      if (used_transient_descriptor.first > frame_completed_) {
        break;
      }
      constants_transient_descriptors_free_.push_back(used_transient_descriptor.second);
      constants_transient_descriptors_used_.pop_front();
    }
    while (!texture_transient_descriptor_sets_used_.empty()) {
      const UsedTextureTransientDescriptorSet& used_transient_descriptor_set =
          texture_transient_descriptor_sets_used_.front();
      if (used_transient_descriptor_set.frame > frame_completed_) {
        break;
      }
      auto it = texture_transient_descriptor_sets_free_.find(used_transient_descriptor_set.layout);
      if (it == texture_transient_descriptor_sets_free_.end()) {
        it = texture_transient_descriptor_sets_free_
                 .emplace(std::piecewise_construct,
                          std::forward_as_tuple(used_transient_descriptor_set.layout),
                          std::forward_as_tuple())
                 .first;
      }
      it->second.push_back(used_transient_descriptor_set.set);
      texture_transient_descriptor_sets_used_.pop_front();
    }

    EvictOldReadbackBuffers(readback_buffers_);
    EvictOldReadbackBuffers(memexport_readback_buffers_);

    primitive_processor_->BeginFrame();

    texture_cache_->BeginFrame();
  }

  return true;
}

bool VulkanCommandProcessor::EndSubmission(bool is_swap) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Make sure everything needed for submitting exist.
  if (submission_open_) {
    if (fences_free_.empty()) {
      VkFenceCreateInfo fence_create_info;
      fence_create_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      fence_create_info.pNext = nullptr;
      fence_create_info.flags = 0;
      VkFence fence;
      if (dfn.vkCreateFence(device, &fence_create_info, nullptr, &fence) != VK_SUCCESS) {
        REXGPU_ERROR("Failed to create a Vulkan fence");
        // Try to submit later. Completely dropping the submission is not
        // permitted because resources would be left in an undefined state.
        return false;
      }
      fences_free_.push_back(fence);
    }
    if (!sparse_memory_binds_.empty() && semaphores_free_.empty()) {
      VkSemaphoreCreateInfo semaphore_create_info;
      semaphore_create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      semaphore_create_info.pNext = nullptr;
      semaphore_create_info.flags = 0;
      VkSemaphore semaphore;
      if (dfn.vkCreateSemaphore(device, &semaphore_create_info, nullptr, &semaphore) !=
          VK_SUCCESS) {
        REXGPU_ERROR("Failed to create a Vulkan semaphore");
        return false;
      }
      semaphores_free_.push_back(semaphore);
    }
    if (command_buffers_writable_.empty()) {
      CommandBuffer command_buffer;
      VkCommandPoolCreateInfo command_pool_create_info;
      command_pool_create_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      command_pool_create_info.pNext = nullptr;
      command_pool_create_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      command_pool_create_info.queueFamilyIndex = vulkan_device->queue_family_graphics_compute();
      if (dfn.vkCreateCommandPool(device, &command_pool_create_info, nullptr,
                                  &command_buffer.pool) != VK_SUCCESS) {
        REXGPU_ERROR("Failed to create a Vulkan command pool");
        return false;
      }
      VkCommandBufferAllocateInfo command_buffer_allocate_info;
      command_buffer_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      command_buffer_allocate_info.pNext = nullptr;
      command_buffer_allocate_info.commandPool = command_buffer.pool;
      command_buffer_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      command_buffer_allocate_info.commandBufferCount = 1;
      if (dfn.vkAllocateCommandBuffers(device, &command_buffer_allocate_info,
                                       &command_buffer.buffer) != VK_SUCCESS) {
        REXGPU_ERROR("Failed to allocate a Vulkan command buffer");
        dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
        return false;
      }
      command_buffers_writable_.push_back(command_buffer);
    }
  }

  bool is_closing_frame = is_swap && frame_open_;

  if (is_closing_frame) {
    texture_cache_->EndFrame();

    primitive_processor_->EndFrame();
  }

  if (submission_open_) {
    assert_false(scratch_buffer_used_);

    EndRenderPass();

    // The query began outside a rendering instance, so it ends outside one
    // too (VUID-vkCmdEndQuery-None-07007).
    if (active_occlusion_query_.valid && occlusion_query_pool_ != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkEndQuery(occlusion_query_pool_,
                                             active_occlusion_query_.host_index);
      active_occlusion_query_ = {};
    }

    if (frame_open_ && frame_timing_query_pool_ != VK_NULL_HANDLE) {
      FrameTimingSlot& slot = frame_timing_slots_[frame_current_ % kMaxFramesInFlight];
      if (slot.started && !slot.submission) {
        const uint32_t query_base =
            uint32_t(frame_current_ % kMaxFramesInFlight) * kFrameTimingQueriesPerFrame;
        if (slot.sub_open && slot.submission_count < kMaxTimedSubmissionsPerFrame) {
          const uint32_t q_end =
              (slot.submission_count == 0u) ? 1u : (6u + (slot.submission_count - 1u) * 2u + 1u);
          deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                                       frame_timing_query_pool_,
                                                       query_base + q_end);
          slot.sub_open = false;
          ++slot.submission_count;
        } else if (is_closing_frame && slot.submission_count > 0u) {
          // Exceeded per-frame submission timing cap: extend the final slot's end timestamp.
          const uint32_t last_idx = slot.submission_count - 1u;
          const uint32_t q_end = (last_idx == 0u) ? 1u : (6u + (last_idx - 1u) * 2u + 1u);
          deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                                       frame_timing_query_pool_,
                                                       query_base + q_end);
        }
        if (is_closing_frame) {
          slot.submission = GetCurrentSubmission();
        }
      }
    }

    pipeline_cache_->EndSubmission();

    render_target_cache_->EndSubmission();

    primitive_processor_->EndSubmission();

    shared_memory_->EndSubmission();

    uniform_buffer_pool_->FlushWrites();

    // Submit sparse binds earlier, before executing the deferred command
    // buffer, to reduce latency. Coalesce binds targeting the same VkBuffer
    // into one VkSparseBufferMemoryBindInfo sorted by resourceOffset.
    if (!sparse_memory_binds_.empty()) {
      sparse_buffer_bind_infos_temp_.clear();
      sparse_memory_binds_coalesced_temp_.clear();
      sparse_memory_binds_coalesced_temp_.reserve(sparse_memory_binds_.size());
      for (size_t i = 0; i < sparse_buffer_binds_.size(); ++i) {
        const VkBuffer target_buffer = sparse_buffer_binds_[i].buffer;
        bool already_emitted = false;
        for (const VkSparseBufferMemoryBindInfo& existing : sparse_buffer_bind_infos_temp_) {
          if (existing.buffer == target_buffer) {
            already_emitted = true;
            break;
          }
        }
        if (already_emitted) {
          continue;
        }
        const size_t coalesced_offset = sparse_memory_binds_coalesced_temp_.size();
        for (size_t j = i; j < sparse_buffer_binds_.size(); ++j) {
          if (sparse_buffer_binds_[j].buffer != target_buffer) {
            continue;
          }
          const VkSparseMemoryBind* src =
              sparse_memory_binds_.data() + sparse_buffer_binds_[j].bind_offset;
          sparse_memory_binds_coalesced_temp_.insert(
              sparse_memory_binds_coalesced_temp_.end(), src,
              src + sparse_buffer_binds_[j].bind_count);
        }
        const size_t coalesced_count =
            sparse_memory_binds_coalesced_temp_.size() - coalesced_offset;
        std::sort(sparse_memory_binds_coalesced_temp_.begin() + coalesced_offset,
                  sparse_memory_binds_coalesced_temp_.end(),
                  [](const VkSparseMemoryBind& a, const VkSparseMemoryBind& b) {
                    return a.resourceOffset < b.resourceOffset;
                  });
        VkSparseBufferMemoryBindInfo& sparse_buffer_bind_info =
            sparse_buffer_bind_infos_temp_.emplace_back();
        sparse_buffer_bind_info.buffer = target_buffer;
        sparse_buffer_bind_info.bindCount = uint32_t(coalesced_count);
        sparse_buffer_bind_info.pBinds = nullptr;
      }
      size_t running_offset = 0;
      for (VkSparseBufferMemoryBindInfo& sparse_buffer_bind_info :
           sparse_buffer_bind_infos_temp_) {
        sparse_buffer_bind_info.pBinds =
            sparse_memory_binds_coalesced_temp_.data() + running_offset;
        running_offset += sparse_buffer_bind_info.bindCount;
      }
      assert_false(semaphores_free_.empty());
      VkSemaphore bind_sparse_semaphore = semaphores_free_.back();
      VkBindSparseInfo bind_sparse_info;
      bind_sparse_info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
      bind_sparse_info.pNext = nullptr;
      bind_sparse_info.waitSemaphoreCount = 0;
      bind_sparse_info.pWaitSemaphores = nullptr;
      bind_sparse_info.bufferBindCount = uint32_t(sparse_buffer_bind_infos_temp_.size());
      bind_sparse_info.pBufferBinds =
          !sparse_buffer_bind_infos_temp_.empty() ? sparse_buffer_bind_infos_temp_.data() : nullptr;
      bind_sparse_info.imageOpaqueBindCount = 0;
      bind_sparse_info.pImageOpaqueBinds = nullptr;
      bind_sparse_info.imageBindCount = 0;
      bind_sparse_info.pImageBinds = 0;
      bind_sparse_info.signalSemaphoreCount = 1;
      bind_sparse_info.pSignalSemaphores = &bind_sparse_semaphore;
      VkResult bind_sparse_result;
      {
        ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
            vulkan_device->AcquireQueue(vulkan_device->queue_family_sparse_binding(), 0);
        bind_sparse_result =
            dfn.vkQueueBindSparse(queue_acquisition.queue(), 1, &bind_sparse_info, VK_NULL_HANDLE);
      }
      if (bind_sparse_result != VK_SUCCESS) {
        REXGPU_ERROR("Failed to submit Vulkan sparse binds");
        return false;
      }
      g_diag_bind_sparse_count.fetch_add(1u, std::memory_order_relaxed);
      if (IsNative3dBypassActive()) {
        REXGPU_WARN("BIND_SPARSE during native bypass! buffers={} ranges={} frame={} sub={}",
                    bind_sparse_info.bufferBindCount, sparse_memory_binds_coalesced_temp_.size(),
                    frame_current_, GetCurrentSubmission());
      }
      current_submission_wait_semaphores_.push_back(bind_sparse_semaphore);
      semaphores_free_.pop_back();
      current_submission_wait_stage_masks_.push_back(sparse_bind_wait_stage_mask_);
      sparse_bind_wait_stage_mask_ = 0;
      sparse_buffer_binds_.clear();
      sparse_memory_binds_.clear();
    }

    SubmitBarriers(true);

    assert_false(command_buffers_writable_.empty());
    CommandBuffer command_buffer = command_buffers_writable_.back();
    assert_false(fences_free_.empty());
    VkFence fence = fences_free_.back();
    if (dfn.vkResetFences(device, 1, &fence) != VK_SUCCESS) {
      REXGPU_ERROR("Failed to reset a Vulkan submission fence");
      return false;
    }
    if (async_submission_) {
      // The worker replays and submits; recording continues into a fresh
      // stream. The fence is waited for like a submitted one.
      std::unique_ptr<DeferredCommandBuffer> tape;
      {
        std::lock_guard<std::mutex> lock(submission_worker_mutex_);
        if (!submission_free_tapes_.empty()) {
          tape = std::move(submission_free_tapes_.back());
          submission_free_tapes_.pop_back();
        }
      }
      if (!tape) {
        tape = std::make_unique<DeferredCommandBuffer>(*this);
      }
      tape->Swap(deferred_command_buffer_);
      {
        std::lock_guard<std::mutex> lock(submission_worker_mutex_);
        SubmissionJob job{std::move(tape), command_buffer, current_submission_wait_semaphores_,
                          current_submission_wait_stage_masks_, fence};
        job.submission = GetCurrentSubmission();
        submission_jobs_.push_back(std::move(job));
      }
      submission_worker_wake_.notify_one();
    } else if (!ExecuteSubmission(deferred_command_buffer_, command_buffer,
                                  current_submission_wait_semaphores_,
                                  current_submission_wait_stage_masks_, fence)) {
      return false;
    }
    submission_draws_ = 0;
    uint64_t submission_current = GetCurrentSubmission();
    current_submission_wait_stage_masks_.clear();
    for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
      submissions_in_flight_semaphores_.emplace_back(submission_current, semaphore);
    }
    current_submission_wait_semaphores_.clear();
    command_buffers_submitted_.emplace_back(submission_current, command_buffer);
    command_buffers_writable_.pop_back();
    // Increments the current submission number, going to the next submission.
    submissions_in_flight_fences_.push_back(fence);
    fences_free_.pop_back();

    submission_open_ = false;
    // The presenter queues work reading the guest output right after the
    // swap, so the frame must be on the queue first, unless the presenter's
    // step runs on the worker after it.
    if (is_swap && !present_deferred_presenter_) {
      AwaitSubmissionWorker();
    }
  }

  if (is_closing_frame) {
    if (REXCVAR_GET(clear_memory_page_state) && shared_memory_) {
      shared_memory_->SetSystemPageBlocksValidWithGpuDataWritten();
    }
    frame_open_ = false;
    // Submission already closed now, so minus 1.
    closed_frame_submissions_[(frame_current_++) % kMaxFramesInFlight] = GetCurrentSubmission() - 1;
    LogMemoryBudget();

    if (cache_clear_requested_ && AwaitAllQueueOperationsCompletion()) {
      cache_clear_requested_ = false;

      DestroyScratchBuffer();

      for (SwapFramebuffer& swap_framebuffer : swap_framebuffers_) {
        ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyFramebuffer, device,
                                               swap_framebuffer.framebuffer);
      }

      assert_true(command_buffers_submitted_.empty());
      for (const CommandBuffer& command_buffer : command_buffers_writable_) {
        dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
      }
      command_buffers_writable_.clear();

      ClearTransientDescriptorPools();

      uniform_buffer_pool_->ClearCache();

      texture_cache_->ClearCache();

      render_target_cache_->ClearCache();

      // Not clearing the pipeline layouts and the descriptor set layouts as
      // they're referenced by pipelines, which are not destroyed.

      primitive_processor_->ClearCache();

      shared_memory_->ClearCache();
    }
  }

  return true;
}

bool VulkanCommandProcessor::ExecuteSubmission(
    DeferredCommandBuffer& tape, const CommandBuffer& command_buffer,
    const std::vector<VkSemaphore>& wait_semaphores,
    const std::vector<VkPipelineStageFlags>& wait_stage_masks, VkFence fence,
    int64_t* queue_lock_ns_out) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  bool recorded = false;
  if (dfn.vkResetCommandPool(device, command_buffer.pool, 0) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to reset a Vulkan command pool");
  } else {
    VkCommandBufferBeginInfo command_buffer_begin_info;
    command_buffer_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_buffer_begin_info.pNext = nullptr;
    command_buffer_begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    command_buffer_begin_info.pInheritanceInfo = nullptr;
    if (dfn.vkBeginCommandBuffer(command_buffer.buffer, &command_buffer_begin_info) !=
        VK_SUCCESS) {
      REXGPU_ERROR("Failed to begin a Vulkan command buffer");
    } else {
      tape.Execute(command_buffer.buffer);
      if (dfn.vkEndCommandBuffer(command_buffer.buffer) != VK_SUCCESS) {
        REXGPU_ERROR("Failed to end a Vulkan command buffer");
      } else {
        recorded = true;
      }
    }
  }

  // Inline, a failed submission stays open to be retried; the worker cannot
  // retry, so it still signals the fence (an empty submission).
  if (!recorded && !async_submission_) {
    return false;
  }
  VkSubmitInfo submit_info;
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit_info.pNext = nullptr;
  submit_info.waitSemaphoreCount = uint32_t(wait_semaphores.size());
  submit_info.pWaitSemaphores = wait_semaphores.empty() ? nullptr : wait_semaphores.data();
  submit_info.pWaitDstStageMask = wait_stage_masks.empty() ? nullptr : wait_stage_masks.data();
  submit_info.commandBufferCount = recorded ? 1 : 0;
  submit_info.pCommandBuffers = recorded ? &command_buffer.buffer : nullptr;
  submit_info.signalSemaphoreCount = 0;
  submit_info.pSignalSemaphores = nullptr;
  VkResult submit_result;
  {
    const auto lock_start = std::chrono::steady_clock::now();
    ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
        vulkan_device->AcquireQueue(vulkan_device->queue_family_graphics_compute(), 0);
    const auto submit_start = std::chrono::steady_clock::now();
    submit_result = dfn.vkQueueSubmit(queue_acquisition.queue(), 1, &submit_info, fence);
    const auto submit_end = std::chrono::steady_clock::now();
    const int64_t lock_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(submit_start - lock_start).count();
    if (queue_lock_ns_out) {
      *queue_lock_ns_out = lock_ns;
    }
    const double lock_ms = double(lock_ns) / 1e6;
    const double submit_ms =
        std::chrono::duration<double, std::milli>(submit_end - submit_start).count();
    if (lock_ms >= 10.0 || submit_ms >= 10.0) {
      REXGPU_WARN("EXECUTE_SUBMISSION queue_lock={:.2f} ms vkQueueSubmit={:.2f} ms frame={} res={}",
                  lock_ms, submit_ms, frame_current_, int32_t(submit_result));
    }
  }
  if (submit_result != VK_SUCCESS) {
    REXGPU_ERROR("Failed to submit a Vulkan command buffer: {}", int32_t(submit_result));
    if (submit_result == VK_ERROR_DEVICE_LOST) {
      LogCheckpoints();
      if (!async_submission_) {
        device_lost_ = true;
      }
      if (graphics_system_) {
        graphics_system_->OnHostGpuLossFromAnyThread(true);
      }
    }
    return false;
  }
  return recorded;
}

void VulkanCommandProcessor::Checkpoint(CheckpointKind kind, uint32_t value,
                                        std::string detail) {
  if (!checkpoints_enabled_) {
    return;
  }
  if (value == UINT32_MAX) {
    value = debug_frame_draw_index_ - 1;
  }
  const uint64_t serial = ++checkpoint_serial_;
  CheckpointRecord& record = checkpoint_records_[serial & (kCheckpointRecords - 1)];
  record.serial = serial;
  record.kind = kind;
  record.frame = uint32_t(observation_frame_sequence_);
  record.value = value;
  record.detail = std::move(detail);
  deferred_command_buffer_.CmdVkSetCheckpointNV(serial);
}

void VulkanCommandProcessor::NoteCheckpoint(std::string detail) {
  if (!checkpoints_enabled_) {
    return;
  }
  const uint64_t serial = ++checkpoint_serial_;
  CheckpointRecord& record = checkpoint_records_[serial & (kCheckpointRecords - 1)];
  record.serial = serial;
  record.kind = CheckpointKind::kNote;
  record.frame = uint32_t(observation_frame_sequence_);
  record.value = debug_frame_draw_index_ - 1;
  record.detail = std::move(detail);
}

void VulkanCommandProcessor::LogCheckpoints() {
  // Once: every later wait or submission reports the same loss.
  static std::atomic<bool> logged{false};
  if (!checkpoints_enabled_ || logged.exchange(true)) {
    return;
  }
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
      vulkan_device->AcquireQueue(vulkan_device->queue_family_graphics_compute(), 0);
  uint32_t count = 0;
  dfn.vkGetQueueCheckpointDataNV(queue_acquisition.queue(), &count, nullptr);
  std::vector<VkCheckpointDataNV> checkpoints(count);
  for (VkCheckpointDataNV& checkpoint : checkpoints) {
    checkpoint.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV;
    checkpoint.pNext = nullptr;
  }
  dfn.vkGetQueueCheckpointDataNV(queue_acquisition.queue(), &count, checkpoints.data());
  static const char* const kKinds[] = {"?",        "draw",     "copy",     "texture load",
                                       "resolve",  "transfer", "clear",    "draw end",
                                       "texture load end", "note"};
  auto describe = [&](uint64_t serial) {
    const CheckpointRecord& record = checkpoint_records_[serial & (kCheckpointRecords - 1)];
    if (record.serial != serial) {
      return fmt::format("#{} (no longer recorded)", serial);
    }
    const uint32_t kind = uint32_t(record.kind);
    return fmt::format("#{} {} {} (frame {}) {}", serial,
                       kind < std::size(kKinds) ? kKinds[kind] : "?", record.value,
                       record.frame, record.detail);
  };
  uint64_t finished = 0, begun = 0;
  REXGPU_ERROR("Vulkan device lost; {} last checkpoints reached (last recorded #{}):", count,
               checkpoint_serial_);
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t serial = uint64_t(uintptr_t(checkpoints[i].pCheckpointMarker));
    REXGPU_ERROR("  stage {:08X}: {}", uint32_t(checkpoints[i].stage), describe(serial));
    if (checkpoints[i].stage & VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) finished = serial;
    if (checkpoints[i].stage & VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) begun = serial;
  }
  // The work after the last finished marker, up to the last begun one: the
  // command that did not finish is among the first of these.
  if (finished) {
    for (uint64_t serial = finished > 40 ? finished - 40 : 1; serial <= finished; ++serial) {
      REXGPU_ERROR("  before: {}", describe(serial));
    }
    const uint64_t last = std::min(std::max(begun, finished + 24), finished + 64);
    for (uint64_t serial = finished + 1; serial <= last && serial <= checkpoint_serial_;
         ++serial) {
      REXGPU_ERROR("  after: {}", describe(serial));
    }
    // Every texture destruction still recorded: a view that the unfinished
    // work uses may be among them.
    const uint64_t first_recorded =
        checkpoint_serial_ >= kCheckpointRecords ? checkpoint_serial_ - kCheckpointRecords + 1 : 1;
    for (uint64_t serial = first_recorded; serial <= checkpoint_serial_; ++serial) {
      const CheckpointRecord& record = checkpoint_records_[serial & (kCheckpointRecords - 1)];
      if (record.serial == serial && record.kind == CheckpointKind::kNote &&
          record.detail.rfind("destroy", 0) == 0) {
        REXGPU_ERROR("  destroyed: {}", describe(serial));
      }
    }
  }
}

#if defined(REXGLUE_ENABLE_CS_PROBES)
bool VulkanCommandProcessor::StartCompletionWorker() {
  const auto* vd = GetVulkanDevice();
  if (!vd->properties().timelineSemaphore) {
    REXGPU_ERROR("CS_ASYNC timeline semaphore feature unavailable");
    return false;
  }
  const auto& fn = vd->functions();
  completion_wait_ = reinterpret_cast<PFN_vkWaitSemaphores>(
      vd->vulkan_instance()->functions().vkGetDeviceProcAddr(vd->device(), "vkWaitSemaphores"));
  if (!completion_wait_) return false;
  VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  create.pNext = &type;
  if (fn.vkCreateSemaphore(vd->device(), &create, nullptr, &completion_timeline_) != VK_SUCCESS)
    return false;
  completion_worker_ = system::object_ref<system::XHostThread>(
      new system::XHostThread(kernel_state_, 128 * 1024, 0, [this]() {
        CompletionWorkerMain(); return 0;
      }));
  completion_worker_->set_name("CS GPU Completion");
  if (XFAILED(completion_worker_->Create())) return false;
  REXGPU_INFO("CS_ASYNC timeline completion worker armed; producer never waits on its semaphore");
  return true;
}

void VulkanCommandProcessor::StopCompletionWorker() {
  if (completion_worker_) {
    { std::lock_guard lock(completion_mutex_); completion_stop_ = true; }
    completion_wake_.notify_all();
    completion_worker_->Wait(0, 0, 0, nullptr);
    completion_worker_.reset();
  }
  if (completion_timeline_ != VK_NULL_HANDLE) {
    REXGPU_INFO("CS_ASYNC issued={} retired={} pending={}", completion_issued_,
                completion_retired_.load(), completion_pending_.load());
    GetVulkanDevice()->functions().vkDestroySemaphore(
        GetVulkanDevice()->device(), completion_timeline_, nullptr);
    completion_timeline_ = VK_NULL_HANDLE;
  }
}

void VulkanCommandProcessor::CompletionWorkerMain() {
  while (true) {
    CompletionJob job;
    {
      std::unique_lock lock(completion_mutex_);
      completion_wake_.wait(lock, [this]() { return completion_stop_ || !completion_jobs_.empty(); });
      if (completion_jobs_.empty()) return;
      job = std::move(completion_jobs_.front()); completion_jobs_.pop_front();
    }
    if (job.value) {
      VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
      wait.semaphoreCount = 1; wait.pSemaphores = &completion_timeline_; wait.pValues = &job.value;
      const auto result = completion_wait_(GetVulkanDevice()->device(), &wait, UINT64_MAX);
      if (result != VK_SUCCESS) {
        rex::FatalError("CS-0.4 timeline wait failed; refusing an early guest completion");
      }
      completion_retired_.store(job.value);
    }
    job.callback();
    completion_pending_.fetch_sub(1);
  }
}

void VulkanCommandProcessor::PublishGuestCompletion(std::function<void()> completion) {
  const bool enabled = REXCVAR_GET(gpu_async_fence_completion);
  if (!completion_worker_) {
    if (enabled) rex::FatalError("CS-0.4 async completion requires gpu_async_fence_probe and Vulkan");
    completion(); return;
  }
  if (enabled != completion_last_mode_) {
    REXGPU_INFO("CS_ASYNC mode={} issued={} retired={} pending={}", enabled,
                completion_issued_, completion_retired_.load(), completion_pending_.load());
    completion_last_mode_ = enabled;
  }
  if (!enabled && !completion_pending_.load()) { completion(); return; }
  uint64_t value = 0;
  if (enabled) {
    // The submission worker's FIFO puts this signal after the just-ended work.
    // No producer waits for submission or for GPU retirement.
    if (!EndSubmission(false)) rex::FatalError("CS-0.4 could not end the guest fence submission");
    value = ++completion_issued_;
    auto signal = [this, value]() {
      const auto* vd = GetVulkanDevice();
      VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
      timeline.signalSemaphoreValueCount = 1; timeline.pSignalSemaphoreValues = &value;
      VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.pNext = &timeline;
      submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &completion_timeline_;
      auto queue = vd->AcquireQueue(vd->queue_family_graphics_compute(), 0);
      if (vd->functions().vkQueueSubmit(queue.queue(), 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS)
        rex::FatalError("CS-0.4 timeline submission failed");
    };
    if (async_submission_) {
      SubmissionJob submit; submit.callback = std::move(signal);
      { std::lock_guard lock(submission_worker_mutex_); submission_jobs_.push_back(std::move(submit)); }
      submission_worker_wake_.notify_one();
    } else signal();
  }
  // Off transitions keep the FIFO until older delayed guest writes retire.
  completion_pending_.fetch_add(1);
  { std::lock_guard lock(completion_mutex_); completion_jobs_.push_back({value, std::move(completion)}); }
  completion_wake_.notify_one();
}

#endif
void VulkanCommandProcessor::StartSubmissionWorker() {
  checkpoints_enabled_ = GetVulkanDevice()->extensions().ext_NV_device_diagnostic_checkpoints;
  if (checkpoints_enabled_) {
    checkpoint_records_.resize(kCheckpointRecords);
    REXGPU_INFO("Vulkan diagnostic checkpoints enabled");
  }
  async_submission_ = REXCVAR_GET(vulkan_async_submission);
  submission_split_draws_ = uint32_t(std::max(0, REXCVAR_GET(vulkan_async_submission_split_draws)));
  if (!async_submission_) {
    return;
  }
  submission_worker_stop_ = false;
  submission_worker_ = std::thread([this]() { SubmissionWorkerMain(); });
  REXGPU_INFO("Vulkan submissions replay on a worker thread (split every {} draws)",
              submission_split_draws_);
}

void VulkanCommandProcessor::StopSubmissionWorker() {
  if (!submission_worker_.joinable()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(submission_worker_mutex_);
    submission_worker_stop_ = true;
  }
  submission_worker_wake_.notify_all();
  submission_worker_.join();
  submission_free_tapes_.clear();
  async_submission_ = false;
}

void VulkanCommandProcessor::SubmissionWorkerMain() {
  rex::thread::set_current_thread_name("GPU Submission");
#if REX_PLATFORM_ANDROID
  // Keep GPU command recording/submission off LITTLE cores and match the
  // presenter thread's priority (-8) so guest threads (-4) and Android WALT
  // never preempt ForzaTech frame recording for 20-40 ms.
  const long cpu_count = sysconf(_SC_NPROCESSORS_CONF);
  if (cpu_count >= 8) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu = 3; cpu < int(cpu_count); ++cpu) {
      CPU_SET(cpu, &cpuset);
    }
    sched_setaffinity(0, sizeof(cpuset), &cpuset);
  }
  setpriority(PRIO_PROCESS, 0, -8);
#endif
  std::unique_lock<std::mutex> lock(submission_worker_mutex_);
  while (true) {
    submission_worker_wake_.wait(
        lock, [this]() { return submission_worker_stop_ || !submission_jobs_.empty(); });
    if (submission_jobs_.empty()) {
      // Stopping, and every queued submission has been made.
      break;
    }
    SubmissionJob job = std::move(submission_jobs_.front());
    submission_jobs_.pop_front();
    submission_worker_busy_ = true;
    lock.unlock();
    const auto busy_start = std::chrono::steady_clock::now();
    int64_t external_callback_ns = 0;
    int64_t queue_lock_ns = 0;
    if (job.tape) {
      const uint32_t wait_sems_count = uint32_t(job.wait_semaphores.size());
      ExecuteSubmission(*job.tape, job.command_buffer, job.wait_semaphores, job.wait_stage_masks,
                        job.fence, &queue_lock_ns);
      external_callback_ns = job.tape->last_external_callback_ns();
      job.tape->Reset();
      const size_t slot = size_t(job.submission % kDiagSubmitRing);
      const int64_t done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
      g_diag_sub_wait_sems[slot].store(wait_sems_count, std::memory_order_relaxed);
      g_diag_sub_done_ns[slot].store(done_ns, std::memory_order_relaxed);
      g_diag_sub_id[slot].store(job.submission, std::memory_order_release);
    } else if (job.callback) {
      job.callback();
    }
    const int64_t busy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - busy_start)
                                .count();
    if (busy_ns >= 20'000'000) {
      REXGPU_WARN(
          "SUBMISSION_WORKER busy={:.2f} ms ext={:.2f} ms lock={:.2f} ms net={:.2f} ms "
          "has_tape={} sub={} frame={}",
          double(busy_ns) / 1e6, double(external_callback_ns) / 1e6, double(queue_lock_ns) / 1e6,
          double(std::max<int64_t>(0, busy_ns - external_callback_ns - queue_lock_ns)) / 1e6,
          job.tape ? 1 : 0, job.submission, frame_current_);
    }
    if (job.tape) {
      PERF_counter_add(
          kGpuSubmissionBusyNs,
          std::max<int64_t>(0, busy_ns - external_callback_ns - queue_lock_ns));
    }
    lock.lock();
    if (job.tape) {
      submission_free_tapes_.push_back(std::move(job.tape));
      submission_worker_submitted_.store(job.submission, std::memory_order_release);
    }
    submission_worker_busy_ = false;
    submission_worker_progress_.notify_all();
    if (submission_jobs_.empty()) {
      submission_worker_idle_.notify_all();
    }
  }
}

void VulkanCommandProcessor::DeferPresentStep(std::function<void()> step) {
  std::function<void()> notify = std::move(pending_present_notify_);
  pending_present_notify_ = nullptr;
  ++present_steps_queued_;
  SubmissionJob job;
  job.callback = [this, step = std::move(step), notify = std::move(notify)]() {
    step();
    if (notify) {
      notify();
    }
    present_steps_done_.fetch_add(1, std::memory_order_release);
  };
  {
    std::lock_guard<std::mutex> lock(submission_worker_mutex_);
    submission_jobs_.push_back(std::move(job));
  }
  submission_worker_wake_.notify_one();
}

void VulkanCommandProcessor::AwaitSubmissionWorkerSubmitted(uint64_t submission) {
  if (submission_worker_submitted_.load(std::memory_order_acquire) >= submission) {
    return;
  }
  const auto wait_start = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(submission_worker_mutex_);
  submission_worker_progress_.wait(lock, [this, submission]() {
    return submission_worker_submitted_.load(std::memory_order_relaxed) >= submission;
  });
  const int64_t wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - wait_start)
                              .count();
  PERF_counter_add(kGpuThreadFenceWaitNs, wait_ns);
  if (wait_ns >= 20'000'000) {
    REXGPU_WARN(
        "FENCE_WAIT[10052:AwaitWorkerSubmitted] {:.2f} ms target_sub={} worker_sub={} frame={}",
        double(wait_ns) / 1e6, submission,
        submission_worker_submitted_.load(std::memory_order_relaxed), frame_current_);
  }
}

VkPipeline VulkanCommandProcessor::AwaitPendingGraphicsPipeline(void* handle) const {
  double waited_ms = 0.0;
  VkPipeline pipeline = pipeline_cache_->AwaitPipeline(
      handle, REXCVAR_GET(vulkan_async_pipeline_wait_ms), &waited_ms);
  if (const int32_t log_ms = REXCVAR_GET(vulkan_log_pipeline_waits_ms);
      log_ms > 0 && waited_ms >= double(log_ms)) {
    REXGPU_WARN("Replay waited {:.1f} ms for a pipeline ({})", waited_ms,
                pipeline != VK_NULL_HANDLE ? "built" : "skipped");
  }
  return pipeline;
}

void VulkanCommandProcessor::AwaitSubmissionWorker() {
  if (!async_submission_) {
    return;
  }
  const auto wait_start = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(submission_worker_mutex_);
  submission_worker_idle_.wait(
      lock, [this]() { return submission_jobs_.empty() && !submission_worker_busy_; });
  const int64_t wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - wait_start)
                              .count();
  PERF_counter_add(kGpuThreadFenceWaitNs, wait_ns);
  if (wait_ns >= 20'000'000) {
    REXGPU_WARN("FENCE_WAIT[10078:AwaitWorkerIdle] {:.2f} ms frame={} pres_done={} pres_queued={}",
                double(wait_ns) / 1e6, frame_current_,
                present_steps_done_.load(std::memory_order_relaxed), present_steps_queued_);
  }
}

void VulkanCommandProcessor::AwaitSubmissionWorkerPresentSlot(ui::Presenter* presenter,
                                                              uint64_t max_in_flight) {
  if (!async_submission_) {
    return;
  }
  const auto wait_start = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(submission_worker_mutex_);
  submission_worker_progress_.wait(lock, [this, presenter, max_in_flight]() {
    const uint64_t in_flight =
        present_steps_queued_ - present_steps_done_.load(std::memory_order_acquire);
    const bool slot_ready =
        in_flight < max_in_flight &&
        (!presenter || !presenter->IsGuestOutputPublishDeferred() ||
         presenter->HasWritableGuestOutputSlot());
    return slot_ready || (submission_jobs_.empty() && !submission_worker_busy_);
  });
  const int64_t wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - wait_start)
                              .count();
  PERF_counter_add(kGpuThreadFenceWaitNs, wait_ns);
  if (wait_ns >= 20'000'000) {
    REXGPU_WARN(
        "FENCE_WAIT[10079:AwaitPresentSlot] {:.2f} ms frame={} pres_done={} pres_queued={}",
        double(wait_ns) / 1e6, frame_current_,
        present_steps_done_.load(std::memory_order_relaxed), present_steps_queued_);
  }
}

void VulkanCommandProcessor::BeginFrameGpuTiming() {
  if (frame_timing_query_pool_ == VK_NULL_HANDLE) {
    return;
  }
  FrameTimingSlot& slot = frame_timing_slots_[frame_current_ % kMaxFramesInFlight];
  if (slot.submission) {
    // The frame that last used this slot has not been read yet.
    PROFILE_NATIVE_GPU_TIMING_DROP();
    return;
  }
  const uint32_t query_base =
      uint32_t(frame_current_ % kMaxFramesInFlight) * kFrameTimingQueriesPerFrame;
  // Queries are reset outside a render pass.
  EndRenderPass();
  deferred_command_buffer_.CmdVkResetQueryPool(frame_timing_query_pool_, query_base,
                                               kFrameTimingQueriesPerFrame);
  deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                               frame_timing_query_pool_, query_base);
  slot.started = true;
  slot.sub_open = true;
  slot.submission_count = 0;
}

void VulkanCommandProcessor::EndFrameGpuTiming() {
  if (frame_timing_query_pool_ == VK_NULL_HANDLE) {
    return;
  }
  FrameTimingSlot& slot = frame_timing_slots_[frame_current_ % kMaxFramesInFlight];
  if (!slot.started || slot.submission) {
    return;
  }
  const uint32_t query_base =
      uint32_t(frame_current_ % kMaxFramesInFlight) * kFrameTimingQueriesPerFrame;
  deferred_command_buffer_.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                               frame_timing_query_pool_, query_base + 1);
  slot.sub_open = false;
  if (slot.submission_count == 0u) slot.submission_count = 1u;
  slot.submission = GetCurrentSubmission();
}

void VulkanCommandProcessor::ReadFrameGpuTiming() {
  if (frame_timing_query_pool_ == VK_NULL_HANDLE) {
    return;
  }
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const double tick_ns = vulkan_device->properties().timestampPeriod;
  for (uint32_t slot_index = 0; slot_index < kMaxFramesInFlight; ++slot_index) {
    FrameTimingSlot& slot = frame_timing_slots_[slot_index];
    if (!slot.submission || slot.submission > submission_completed_) {
      continue;
    }
    uint64_t ticks[kFrameTimingQueriesPerFrame]{};
    uint32_t query_count = slot.present_timed ? 6u : (slot.native_scene_timed ? 4u : 2u);
    if (slot.submission_count > 1u) {
      query_count = std::max(query_count, 6u + (slot.submission_count - 1u) * 2u);
    }
    if (vulkan_device->functions().vkGetQueryPoolResults(
            vulkan_device->device(), frame_timing_query_pool_,
            slot_index * kFrameTimingQueriesPerFrame, query_count, sizeof(ticks),
            ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
      uint64_t active_ticks = 0u;
      bool valid_frame = false;
      const uint32_t sub_cnt = std::min(slot.submission_count, kMaxTimedSubmissionsPerFrame);
      for (uint32_t s = 0u; s < sub_cnt; ++s) {
        const uint32_t qs = (s == 0u) ? 0u : (6u + (s - 1u) * 2u);
        const uint32_t qe = qs + 1u;
        if (qe < query_count && ticks[qe] >= ticks[qs]) {
          active_ticks += (ticks[qe] - ticks[qs]);
          valid_frame = true;
        }
      }
      if (valid_frame) {
        PROFILE_GUEST_FRAME_GPU_TIME_NS(int64_t(double(active_ticks) * tick_ns));
        PROFILE_GUEST_FRAME_GPU_TIMING_SAMPLE();
        if (slot.native_scene_timed && ticks[3] >= ticks[2]) {
          PROFILE_NATIVE_SCENE_GPU_TIME_NS(int64_t(double(ticks[3] - ticks[2]) * tick_ns));
        }
        if (slot.present_timed && ticks[5] >= ticks[4]) {
          PROFILE_NATIVE_PRESENT_GPU_TIME_NS(int64_t(double(ticks[5] - ticks[4]) * tick_ns));
        }
      } else {
        PROFILE_NATIVE_GPU_TIMING_DROP();
      }
    } else {
      PROFILE_NATIVE_GPU_TIMING_DROP();
    }
    slot = {};
  }
}

void VulkanCommandProcessor::ClearTransientDescriptorPools() {
  texture_transient_descriptor_sets_free_.clear();
  texture_transient_descriptor_sets_used_.clear();
  transient_descriptor_allocator_textures_.Reset();

  constants_transient_descriptors_free_.clear();
  constants_transient_descriptors_used_.clear();
  for (std::vector<VkDescriptorSet>& transient_descriptors_free :
       single_transient_descriptors_free_) {
    transient_descriptors_free.clear();
  }
  single_transient_descriptors_used_.clear();
  transient_descriptor_allocator_storage_buffer_.Reset();
  transient_descriptor_allocator_storage_image_.Reset();
  transient_descriptor_allocator_uniform_buffer_.Reset();
  transient_descriptor_allocator_uniform_buffer_dynamic_.Reset();
  constants_descriptor_sets_frame_.Clear();
  last_constants_descriptor_set_ = VK_NULL_HANDLE;
}

void VulkanCommandProcessor::SplitPendingBarrier() {
  size_t pending_buffer_memory_barrier_count = pending_barriers_buffer_memory_barriers_.size();
  size_t pending_image_memory_barrier_count = pending_barriers_image_memory_barriers_.size();
  if (!current_pending_barrier_.src_stage_mask && !current_pending_barrier_.dst_stage_mask &&
      current_pending_barrier_.buffer_memory_barriers_offset >=
          pending_buffer_memory_barrier_count &&
      current_pending_barrier_.image_memory_barriers_offset >= pending_image_memory_barrier_count) {
    return;
  }
  pending_barriers_.emplace_back(current_pending_barrier_);
  current_pending_barrier_.src_stage_mask = 0;
  current_pending_barrier_.dst_stage_mask = 0;
  current_pending_barrier_.buffer_memory_barriers_offset = pending_buffer_memory_barrier_count;
  current_pending_barrier_.image_memory_barriers_offset = pending_image_memory_barrier_count;
}

void VulkanCommandProcessor::DestroyScratchBuffer() {
  assert_false(scratch_buffer_used_);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  scratch_buffer_last_usage_submission_ = 0;
  scratch_buffer_last_access_mask_ = 0;
  scratch_buffer_last_stage_mask_ = 0;
  scratch_buffer_size_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, scratch_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, scratch_buffer_memory_);
}

bool VulkanCommandProcessor::EnsureSwapFxaaSourceImage(uint32_t width, uint32_t height) {
  assert_true(submission_open_);
  if (!width || !height) {
    return false;
  }
  if (swap_fxaa_source_image_ != VK_NULL_HANDLE && swap_fxaa_source_image_width_ == width &&
      swap_fxaa_source_image_height_ == height) {
    return true;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  if (swap_fxaa_source_image_ != VK_NULL_HANDLE) {
    const uint64_t destroy_submission = swap_fxaa_source_image_submission_;
    const uint64_t deferred_destroy_submission = GetCurrentSubmission();
    if (submission_completed_ >= destroy_submission) {
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device,
                                             swap_fxaa_source_image_view_);
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, swap_fxaa_source_image_);
      ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                             swap_fxaa_source_image_memory_);
    } else {
      if (swap_fxaa_source_image_view_ != VK_NULL_HANDLE) {
        destroy_image_views_.emplace_back(deferred_destroy_submission,
                                          swap_fxaa_source_image_view_);
        swap_fxaa_source_image_view_ = VK_NULL_HANDLE;
      }
      if (swap_fxaa_source_image_ != VK_NULL_HANDLE) {
        destroy_images_.emplace_back(deferred_destroy_submission, swap_fxaa_source_image_);
        swap_fxaa_source_image_ = VK_NULL_HANDLE;
      }
      if (swap_fxaa_source_image_memory_ != VK_NULL_HANDLE) {
        destroy_memory_.emplace_back(deferred_destroy_submission, swap_fxaa_source_image_memory_);
        swap_fxaa_source_image_memory_ = VK_NULL_HANDLE;
      }
    }
  }
  swap_fxaa_source_image_width_ = 0;
  swap_fxaa_source_image_height_ = 0;
  swap_fxaa_source_image_submission_ = 0;
  swap_fxaa_source_stage_mask_ = 0;
  swap_fxaa_source_access_mask_ = 0;
  swap_fxaa_source_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;

  VkImageCreateInfo image_create_info;
  image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_create_info.pNext = nullptr;
  image_create_info.flags = 0;
  image_create_info.imageType = VK_IMAGE_TYPE_2D;
  image_create_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  image_create_info.extent.width = width;
  image_create_info.extent.height = height;
  image_create_info.extent.depth = 1;
  image_create_info.mipLevels = 1;
  image_create_info.arrayLayers = 1;
  image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_create_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
  image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_create_info.queueFamilyIndexCount = 0;
  image_create_info.pQueueFamilyIndices = nullptr;
  image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          vulkan_device, image_create_info, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          swap_fxaa_source_image_, swap_fxaa_source_image_memory_)) {
    REXGPU_ERROR("Failed to create the FXAA source image");
    return false;
  }

  VkImageViewCreateInfo image_view_create_info;
  image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  image_view_create_info.pNext = nullptr;
  image_view_create_info.flags = 0;
  image_view_create_info.image = swap_fxaa_source_image_;
  image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  image_view_create_info.format = image_create_info.format;
  image_view_create_info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
  image_view_create_info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
  image_view_create_info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
  image_view_create_info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
  image_view_create_info.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
  if (dfn.vkCreateImageView(device, &image_view_create_info, nullptr,
                            &swap_fxaa_source_image_view_) != VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the FXAA source image view");
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, swap_fxaa_source_image_);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           swap_fxaa_source_image_memory_);
    return false;
  }

  swap_fxaa_source_image_width_ = width;
  swap_fxaa_source_image_height_ = height;
  swap_fxaa_source_image_submission_ = 0;
  swap_fxaa_source_stage_mask_ = 0;
  swap_fxaa_source_access_mask_ = 0;
  swap_fxaa_source_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
  return true;
}

bool VulkanCommandProcessor::CreateObjectSlotImage(uint32_t width, uint32_t height) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkImageCreateInfo image_create_info = {};
  image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_create_info.imageType = VK_IMAGE_TYPE_2D;
  image_create_info.format = VK_FORMAT_R32_UINT;
  image_create_info.extent = {width, height, 1};
  image_create_info.mipLevels = 1;
  image_create_info.arrayLayers = 1;
  image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_create_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          vulkan_device, image_create_info, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          object_slot_image_, object_slot_image_memory_)) {
    REXGPU_ERROR("Failed to create the object slot image");
    return false;
  }
  VkImageViewCreateInfo image_view_create_info = {};
  image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  image_view_create_info.image = object_slot_image_;
  image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  image_view_create_info.format = image_create_info.format;
  image_view_create_info.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
  if (dfn.vkCreateImageView(device, &image_view_create_info, nullptr, &object_slot_image_view_) !=
      VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the object slot image view");
    DestroyObjectSlotImage();
    return false;
  }
  // SR-23: the reactive marks, the same format and size.
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          vulkan_device, image_create_info, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          reactive_image_, reactive_image_memory_)) {
    REXGPU_ERROR("Failed to create the reactive image");
    DestroyObjectSlotImage();
    return false;
  }
  image_view_create_info.image = reactive_image_;
  if (dfn.vkCreateImageView(device, &image_view_create_info, nullptr, &reactive_image_view_) !=
      VK_SUCCESS) {
    REXGPU_ERROR("Failed to create the reactive image view");
    DestroyObjectSlotImage();
    return false;
  }
  object_slot_image_width_ = width;
  object_slot_image_height_ = height;
  object_slot_image_initialized_ = false;
  return true;
}

void VulkanCommandProcessor::DestroyObjectSlotImage() {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, object_slot_image_view_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, object_slot_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, object_slot_image_memory_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, reactive_image_view_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, reactive_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, reactive_image_memory_);
  object_slot_image_width_ = 0;
  object_slot_image_height_ = 0;
  object_slot_image_initialized_ = false;
}

void VulkanCommandProcessor::DestroySwapFxaaSourceImage() {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device,
                                         swap_fxaa_source_image_view_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device, swap_fxaa_source_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device, swap_fxaa_source_image_memory_);
  swap_fxaa_source_image_width_ = 0;
  swap_fxaa_source_image_height_ = 0;
  swap_fxaa_source_image_submission_ = 0;
  swap_fxaa_source_stage_mask_ = 0;
  swap_fxaa_source_access_mask_ = 0;
  swap_fxaa_source_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
}

void VulkanCommandProcessor::UpdateDynamicState(const draw_util::ViewportInfo& viewport_info,
                                                bool primitive_polygonal,
                                                reg::RB_DEPTHCONTROL normalized_depth_control) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;
  uint32_t draw_resolution_scale_x = texture_cache_ ? texture_cache_->draw_resolution_scale_x() : 1;
  uint32_t draw_resolution_scale_y = texture_cache_ ? texture_cache_->draw_resolution_scale_y() : 1;
  if (fh1_native_executor_) {
    const uint32_t factor = fh1_native_executor_->draw_coordinate_scale();
    draw_resolution_scale_x *= factor;
    draw_resolution_scale_y *= factor;
  }

  // Window parameters.
  // http://ftp.tku.edu.tw/NetBSD/NetBSD-current/xsrc/external/mit/xf86-video-ati/dist/src/r600_reg_auto_r6xx.h
  // See r200UpdateWindow:
  // https://github.com/freedreno/mesa/blob/master/src/mesa/drivers/dri/r200/r200_state.c
  auto pa_sc_window_offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();

  // Viewport.
  VkViewport viewport;
  if (viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    viewport.x = float(viewport_info.xy_offset[0]);
    viewport.y = float(viewport_info.xy_offset[1]);
    viewport.width = float(viewport_info.xy_extent[0]);
    viewport.height = float(viewport_info.xy_extent[1]);
  } else {
    // Vulkan viewport width must be greater than 0.0f, but the Xenia  viewport
    // may be empty for various reasons - set the viewport to outside the
    // framebuffer.
    viewport.x = -1.0f;
    viewport.y = -1.0f;
    viewport.width = 1.0f;
    viewport.height = 1.0f;
  }
  viewport.minDepth = viewport_info.z_min;
  viewport.maxDepth = viewport_info.z_max;
  // Untiled tiling: a draw still made in a later tile's pass renders where
  // its window offset puts it on screen, the untiled surface's rows; the
  // first tile's draws cover the whole screen height.
  int32_t untile_rows = 0;
  bool untile_first_tile = false;
  const bool untile_surface = UntileSurface(regs);
  if (untile_surface) {
    untile_rows = -pa_sc_window_offset.window_y_offset;
    untile_first_tile = untile_select_all_ && TilingPassOfSelect() == 0;
    // A later tile's own draw, run by the first tile in that tile's rows.
    if (untile_first_tile && UntileTileOfMask()) {
      untile_rows += UntileTileRows(UntileTileOfMask());
      untile_first_tile = false;
    }
    viewport.x -= float(pa_sc_window_offset.window_x_offset * int32_t(draw_resolution_scale_x));
    viewport.y += float(untile_rows * int32_t(draw_resolution_scale_y));
  }
  // fh1_debug_raster_percent: the draw rasterizes a top-left share of its
  // target (RS-0.3 probe; the image is wrong).
  const float raster_fraction =
      fh1_native_executor_ ? fh1_native_executor_->draw_raster_fraction() : 1.0f;
  if (raster_fraction < 1.0f) {
    viewport.x *= raster_fraction;
    viewport.y *= raster_fraction;
    viewport.width *= raster_fraction;
    viewport.height *= raster_fraction;
  }
  SetViewport(viewport);

  // Scissor.
  draw_util::Scissor scissor;
  draw_util::GetScissor(regs, scissor);
  scissor.offset[0] *= draw_resolution_scale_x;
  scissor.offset[1] *= draw_resolution_scale_y;
  scissor.extent[0] *= draw_resolution_scale_x;
  scissor.extent[1] *= draw_resolution_scale_y;
  if (untile_surface) {
    scissor.offset[0] = uint32_t(int32_t(scissor.offset[0]) -
                                 pa_sc_window_offset.window_x_offset *
                                     int32_t(draw_resolution_scale_x));
    scissor.offset[1] =
        uint32_t(int32_t(scissor.offset[1]) + untile_rows * int32_t(draw_resolution_scale_y));
    if (untile_first_tile) {
      const uint32_t bottom = uint32_t(REXCVAR_GET(fh1_untile_height)) * draw_resolution_scale_y;
      if (bottom > scissor.offset[1] + scissor.extent[1]) {
        scissor.extent[1] = bottom - scissor.offset[1];
      }
    }
  }
  VkRect2D scissor_rect;
  scissor_rect.offset.x = int32_t(scissor.offset[0]);
  scissor_rect.offset.y = int32_t(scissor.offset[1]);
  scissor_rect.extent.width = scissor.extent[0];
  scissor_rect.extent.height = scissor.extent[1];
  if (raster_fraction < 1.0f) {
    const int32_t left = int32_t(std::floor(float(scissor_rect.offset.x) * raster_fraction));
    const int32_t top = int32_t(std::floor(float(scissor_rect.offset.y) * raster_fraction));
    const int32_t right = int32_t(std::ceil(
        float(scissor_rect.offset.x + int32_t(scissor_rect.extent.width)) * raster_fraction));
    const int32_t bottom = int32_t(std::ceil(
        float(scissor_rect.offset.y + int32_t(scissor_rect.extent.height)) * raster_fraction));
    scissor_rect.offset.x = left;
    scissor_rect.offset.y = top;
    scissor_rect.extent.width = uint32_t(std::max(right - left, 0));
    scissor_rect.extent.height = uint32_t(std::max(bottom - top, 0));
  }
  SetScissor(scissor_rect);

  if (render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets) {
    // Depth bias.
    float depth_bias_constant_factor, depth_bias_slope_factor;
    draw_util::GetPreferredFacePolygonOffset(regs, primitive_polygonal, depth_bias_slope_factor,
                                             depth_bias_constant_factor);
    depth_bias_constant_factor *=
        regs.Get<reg::RB_DEPTH_INFO>().depth_format == xenos::DepthRenderTargetFormat::kD24S8
            ? draw_util::kD3D10PolygonOffsetFactorUnorm24
            : draw_util::kD3D10PolygonOffsetFactorFloat24;
    // With non-square resolution scaling, make sure the worst-case impact is
    // reverted (slope only along the scaled axis), thus max. More bias is
    // better than less bias, because less bias means Z fighting with the
    // background is more likely.
    depth_bias_slope_factor *= xenos::kPolygonOffsetScaleSubpixelUnit *
                               float(std::max(draw_resolution_scale_x, draw_resolution_scale_y));
    // std::memcmp instead of != so in case of NaN, every draw won't be
    // invalidating it.
    dynamic_depth_bias_update_needed_ |=
        std::memcmp(&dynamic_depth_bias_constant_factor_, &depth_bias_constant_factor,
                    sizeof(float)) != 0;
    dynamic_depth_bias_update_needed_ |= std::memcmp(&dynamic_depth_bias_slope_factor_,
                                                     &depth_bias_slope_factor, sizeof(float)) != 0;
    if (dynamic_depth_bias_update_needed_) {
      dynamic_depth_bias_constant_factor_ = depth_bias_constant_factor;
      dynamic_depth_bias_slope_factor_ = depth_bias_slope_factor;
      deferred_command_buffer_.CmdVkSetDepthBias(dynamic_depth_bias_constant_factor_, 0.0f,
                                                 dynamic_depth_bias_slope_factor_);
      dynamic_depth_bias_update_needed_ = false;
    }

    // Blend constants.
    float blend_constants[] = {
        regs.Get<float>(XE_GPU_REG_RB_BLEND_RED),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA),
    };
    dynamic_blend_constants_update_needed_ |=
        std::memcmp(dynamic_blend_constants_, blend_constants, sizeof(float) * 4) != 0;
    if (dynamic_blend_constants_update_needed_) {
      std::memcpy(dynamic_blend_constants_, blend_constants, sizeof(float) * 4);
      deferred_command_buffer_.CmdVkSetBlendConstants(dynamic_blend_constants_);
      dynamic_blend_constants_update_needed_ = false;
    }

    // Stencil masks and references.
    // Due to pretty complex conditions involving registers not directly related
    // to stencil (primitive type, culling), changing the values only when
    // stencil is actually needed. However, due to the way dynamic state needs
    // to be set in Vulkan, which doesn't take into account whether the state
    // actually has effect on drawing, and because the masks and the references
    // are always dynamic in Xenia guest pipelines, they must be set in the
    // command buffer before any draw.
    if (normalized_depth_control.stencil_enable) {
      Register stencil_ref_mask_front_reg, stencil_ref_mask_back_reg;
      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        if (GetVulkanDevice()->properties().separateStencilMaskRef) {
          stencil_ref_mask_front_reg = XE_GPU_REG_RB_STENCILREFMASK;
          stencil_ref_mask_back_reg = XE_GPU_REG_RB_STENCILREFMASK_BF;
        } else {
          // Choose the back face values only if drawing only back faces.
          stencil_ref_mask_front_reg = regs.Get<reg::PA_SU_SC_MODE_CNTL>().cull_front
                                           ? XE_GPU_REG_RB_STENCILREFMASK_BF
                                           : XE_GPU_REG_RB_STENCILREFMASK;
          stencil_ref_mask_back_reg = stencil_ref_mask_front_reg;
        }
      } else {
        stencil_ref_mask_front_reg = XE_GPU_REG_RB_STENCILREFMASK;
        stencil_ref_mask_back_reg = XE_GPU_REG_RB_STENCILREFMASK;
      }
      auto stencil_ref_mask_front = regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_front_reg);
      auto stencil_ref_mask_back = regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_back_reg);
      // Compare mask.
      dynamic_stencil_compare_mask_front_update_needed_ |=
          dynamic_stencil_compare_mask_front_ != stencil_ref_mask_front.stencilmask;
      dynamic_stencil_compare_mask_front_ = stencil_ref_mask_front.stencilmask;
      dynamic_stencil_compare_mask_back_update_needed_ |=
          dynamic_stencil_compare_mask_back_ != stencil_ref_mask_back.stencilmask;
      dynamic_stencil_compare_mask_back_ = stencil_ref_mask_back.stencilmask;
      // Write mask.
      dynamic_stencil_write_mask_front_update_needed_ |=
          dynamic_stencil_write_mask_front_ != stencil_ref_mask_front.stencilwritemask;
      dynamic_stencil_write_mask_front_ = stencil_ref_mask_front.stencilwritemask;
      dynamic_stencil_write_mask_back_update_needed_ |=
          dynamic_stencil_write_mask_back_ != stencil_ref_mask_back.stencilwritemask;
      dynamic_stencil_write_mask_back_ = stencil_ref_mask_back.stencilwritemask;
      // Reference.
      dynamic_stencil_reference_front_update_needed_ |=
          dynamic_stencil_reference_front_ != stencil_ref_mask_front.stencilref;
      dynamic_stencil_reference_front_ = stencil_ref_mask_front.stencilref;
      dynamic_stencil_reference_back_update_needed_ |=
          dynamic_stencil_reference_back_ != stencil_ref_mask_back.stencilref;
      dynamic_stencil_reference_back_ = stencil_ref_mask_back.stencilref;
    }
    // Using VK_STENCIL_FACE_FRONT_AND_BACK for higher safety when running on
    // the Vulkan portability subset without separateStencilMaskRef.
    if (dynamic_stencil_compare_mask_front_update_needed_ ||
        dynamic_stencil_compare_mask_back_update_needed_) {
      if (dynamic_stencil_compare_mask_front_ == dynamic_stencil_compare_mask_back_) {
        deferred_command_buffer_.CmdVkSetStencilCompareMask(VK_STENCIL_FACE_FRONT_AND_BACK,
                                                            dynamic_stencil_compare_mask_front_);
      } else {
        if (dynamic_stencil_compare_mask_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilCompareMask(VK_STENCIL_FACE_FRONT_BIT,
                                                              dynamic_stencil_compare_mask_front_);
        }
        if (dynamic_stencil_compare_mask_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilCompareMask(VK_STENCIL_FACE_BACK_BIT,
                                                              dynamic_stencil_compare_mask_back_);
        }
      }
      dynamic_stencil_compare_mask_front_update_needed_ = false;
      dynamic_stencil_compare_mask_back_update_needed_ = false;
    }
    if (dynamic_stencil_write_mask_front_update_needed_ ||
        dynamic_stencil_write_mask_back_update_needed_) {
      if (dynamic_stencil_write_mask_front_ == dynamic_stencil_write_mask_back_) {
        deferred_command_buffer_.CmdVkSetStencilWriteMask(VK_STENCIL_FACE_FRONT_AND_BACK,
                                                          dynamic_stencil_write_mask_front_);
      } else {
        if (dynamic_stencil_write_mask_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilWriteMask(VK_STENCIL_FACE_FRONT_BIT,
                                                            dynamic_stencil_write_mask_front_);
        }
        if (dynamic_stencil_write_mask_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilWriteMask(VK_STENCIL_FACE_BACK_BIT,
                                                            dynamic_stencil_write_mask_back_);
        }
      }
      dynamic_stencil_write_mask_front_update_needed_ = false;
      dynamic_stencil_write_mask_back_update_needed_ = false;
    }
    if (dynamic_stencil_reference_front_update_needed_ ||
        dynamic_stencil_reference_back_update_needed_) {
      if (dynamic_stencil_reference_front_ == dynamic_stencil_reference_back_) {
        deferred_command_buffer_.CmdVkSetStencilReference(VK_STENCIL_FACE_FRONT_AND_BACK,
                                                          dynamic_stencil_reference_front_);
      } else {
        if (dynamic_stencil_reference_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilReference(VK_STENCIL_FACE_FRONT_BIT,
                                                            dynamic_stencil_reference_front_);
        }
        if (dynamic_stencil_reference_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilReference(VK_STENCIL_FACE_BACK_BIT,
                                                            dynamic_stencil_reference_back_);
        }
      }
      dynamic_stencil_reference_front_update_needed_ = false;
      dynamic_stencil_reference_back_update_needed_ = false;
    }
  }

  // Fragment shading rate (fh1_coarse_shading).
  if (GetVulkanDevice()->properties().pipelineFragmentShadingRate) {
    const VkExtent2D rate = fh1_native_executor_ && !draw_coverage_from_shader_
                                ? fh1_native_executor_->draw_shading_rate()
                                : VkExtent2D{1, 1};
    dynamic_fragment_shading_rate_update_needed_ |=
        dynamic_fragment_shading_rate_.width != rate.width ||
        dynamic_fragment_shading_rate_.height != rate.height;
    if (dynamic_fragment_shading_rate_update_needed_) {
      dynamic_fragment_shading_rate_ = rate;
      deferred_command_buffer_.CmdVkSetFragmentShadingRateKHR(rate);
      dynamic_fragment_shading_rate_update_needed_ = false;
    }
  }

  // TODO(Triang3l): VK_EXT_extended_dynamic_state and
  // VK_EXT_extended_dynamic_state2.
}

void VulkanCommandProcessor::UpdateSystemConstantValues(
    bool primitive_polygonal,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    bool shader_32bit_index_dma, uint32_t compute_memexport_vertex_count,
    const draw_util::ViewportInfo& viewport_info, uint32_t used_texture_mask,
    reg::RB_DEPTHCONTROL normalized_depth_control, uint32_t normalized_color_mask) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  bool dirty = false;
  // Texture signedness / gamma.
  uint32_t textures_resolution_scaled = 0;
  {
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (rex::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      uint32_t& texture_signs_uint = system_constants_.texture_swizzled_signs[texture_index >> 2];
      uint32_t texture_signs_shift = 8 * (texture_index & 3);
      uint8_t texture_signs = texture_cache_->GetActiveTextureSwizzledSigns(texture_index);
      uint32_t texture_signs_shifted = uint32_t(texture_signs) << texture_signs_shift;
      uint32_t texture_signs_mask = ((UINT32_C(1) << 8) - 1) << texture_signs_shift;
      dirty |= (texture_signs_uint & texture_signs_mask) != texture_signs_shifted;
      texture_signs_uint = (texture_signs_uint & ~texture_signs_mask) | texture_signs_shifted;
      textures_resolution_scaled |=
          uint32_t(texture_cache_->IsActiveTextureResolutionScaled(texture_index)) << texture_index;
    }
  }
  dirty |= system_constants_.textures_resolution_scaled != textures_resolution_scaled;
  system_constants_.textures_resolution_scaled = textures_resolution_scaled;

  // UP-1.7: the draw's object slot, per draw like the textures above.
  if (fh1_native_executor_) {
    const uint32_t object_slot = fh1_native_executor_->current_object_slot();
    const int32_t object_row_offset = fh1_native_executor_->ObjectRowOffset();
    dirty |= system_constants_.object_slot != object_slot ||
             system_constants_.object_row_offset != object_row_offset;
    system_constants_.object_slot = object_slot;
    system_constants_.object_row_offset = object_row_offset;
  }

  // Texture host swizzle in the shader.
  if (!GetVulkanDevice()->properties().imageViewFormatSwizzle) {
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (rex::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      uint32_t& texture_swizzles_uint = system_constants_.texture_swizzles[texture_index >> 1];
      uint32_t texture_swizzle_shift = 12 * (texture_index & 1);
      uint32_t texture_swizzle = texture_cache_->GetActiveTextureHostSwizzle(texture_index);
      uint32_t texture_swizzle_shifted = uint32_t(texture_swizzle) << texture_swizzle_shift;
      uint32_t texture_swizzle_mask = ((UINT32_C(1) << 12) - 1) << texture_swizzle_shift;
      dirty |= (texture_swizzles_uint & texture_swizzle_mask) != texture_swizzle_shifted;
      texture_swizzles_uint =
          (texture_swizzles_uint & ~texture_swizzle_mask) | texture_swizzle_shifted;
    }
  }

  const RegisterFile& regs = *register_file_;
  uint32_t draw_resolution_scale_x = texture_cache_->draw_resolution_scale_x();
  uint32_t draw_resolution_scale_y = texture_cache_->draw_resolution_scale_y();
  if (fh1_native_executor_) {
    const uint32_t factor = fh1_native_executor_->draw_coordinate_scale();
    draw_resolution_scale_x *= factor;
    draw_resolution_scale_y *= factor;
  }

  // Everything below derives from render state block registers (covered by
  // the render state epoch), the two per-draw registers read here and the
  // draw's own inputs.
  SystemConstantsMemoKey memo_key;
  memo_key.state_epoch = render_state_epoch_;
  {
    uint32_t* w = memo_key.words;
    // Only the fields read below: the index counts change every draw.
    const auto memo_dma_size = regs.Get<reg::VGT_DMA_SIZE>();
    const auto memo_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
    w[0] = uint32_t(memo_dma_size.swap_mode);
    w[1] = uint32_t(memo_draw_initiator.prim_type) | uint32_t(memo_draw_initiator.index_size) << 8;
    w[2] = uint32_t(primitive_polygonal) | uint32_t(shader_32bit_index_dma) << 1 |
           uint32_t(primitive_processing_result.host_primitive_reset_enabled) << 2 |
           uint32_t(primitive_processing_result.index_buffer_type) << 8 |
           uint32_t(primitive_processing_result.host_vertex_shader_type) << 16 |
           uint32_t(primitive_processing_result.tessellation_mode) << 24;
    // The index address (per draw) is refreshed apart, below.
    w[3] = 0;
    w[4] = uint32_t(primitive_processing_result.host_shader_index_endian);
    w[5] = primitive_processing_result.line_loop_closing_index;
    w[6] = compute_memexport_vertex_count;
    w[7] = normalized_depth_control.value;
    w[8] = normalized_color_mask;
    w[9] = viewport_info.xy_extent[0];
    w[10] = viewport_info.xy_extent[1];
    std::memcpy(&w[11], viewport_info.ndc_scale, 3 * sizeof(float));
    std::memcpy(&w[14], viewport_info.ndc_offset, 3 * sizeof(float));
    w[17] = draw_resolution_scale_x;
    w[18] = draw_resolution_scale_y;
    w[19] = uint32_t(render_target_cache_->GetPath());
    w[20] = w[21] = w[22] = w[23] = 0;
  }
  ++system_constants_memo_calls_;
  const bool memo_hit = REXCVAR_GET(gpu_system_constants_memo) && system_constants_memo_valid_ &&
                        memo_key == system_constants_memo_key_;
  SpirvShaderTranslator::SystemConstants memo_expected;
  const bool memo_verify = memo_hit && REXCVAR_GET(gpu_system_constants_memo_verify);
  if (memo_hit) {
    ++system_constants_memo_hits_;
    // The flags are the memo's; only the index address they may load
    // changes between draws.
    if (system_constants_.flags & (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
                                   SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad)) {
      dirty |= system_constants_.vertex_index_load_address !=
               primitive_processing_result.guest_index_base;
      system_constants_.vertex_index_load_address = primitive_processing_result.guest_index_base;
    }
    if (!memo_verify) {
      if (dirty) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
      }
      return;
    }
    std::memcpy(&memo_expected, &system_constants_, sizeof(memo_expected));
  }
  if (!memo_hit && system_constants_memo_valid_ &&
      REXCVAR_GET(gpu_system_constants_memo_verify)) {
    for (uint32_t i = 0; i < 24; ++i) {
      system_constants_memo_miss_words_[i] +=
          memo_key.words[i] != system_constants_memo_key_.words[i];
    }
    system_constants_memo_miss_words_[24] +=
        memo_key.state_epoch != system_constants_memo_key_.state_epoch;
  }
  system_constants_memo_key_ = memo_key;
  system_constants_memo_valid_ = true;

  auto pa_cl_clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
  auto pa_cl_vte_cntl = regs.Get<reg::PA_CL_VTE_CNTL>();
  auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  auto rb_alpha_ref = regs.Get<float>(XE_GPU_REG_RB_ALPHA_REF);
  auto rb_colorcontrol = regs.Get<reg::RB_COLORCONTROL>();
  auto rb_depth_info = regs.Get<reg::RB_DEPTH_INFO>();
  auto rb_stencilrefmask = regs.Get<reg::RB_STENCILREFMASK>();
  auto rb_stencilrefmask_bf = regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF);
  auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  auto vgt_dma_size = regs.Get<reg::VGT_DMA_SIZE>();
  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
  auto vgt_indx_offset = regs.Get<int32_t>(XE_GPU_REG_VGT_INDX_OFFSET);
  auto vgt_max_vtx_indx = regs.Get<uint32_t>(XE_GPU_REG_VGT_MAX_VTX_INDX);
  auto vgt_min_vtx_indx = regs.Get<uint32_t>(XE_GPU_REG_VGT_MIN_VTX_INDX);

  bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock;

  // Get the color info register values for each render target. Also, for FSI,
  // exclude components that don't exist in the format from the write mask.
  // Don't exclude fully overlapping render targets, however - two render
  // targets with the same base address are used in the lighting pass of
  // 4D5307E6, for example, with the needed one picked with dynamic control
  // flow.
  reg::RB_COLOR_INFO color_infos[xenos::kMaxColorRenderTargets];
  float rt_clamp[4][4];
  // Two UINT32_MAX if no components actually existing in the RT are written.
  uint32_t rt_keep_masks[4][2];
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    auto color_info = regs.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[i]);
    color_infos[i] = color_info;
    if (edram_fragment_shader_interlock) {
      RenderTargetCache::GetPSIColorFormatInfo(
          color_info.color_format, (normalized_color_mask >> (i * 4)) & 0b1111, rt_clamp[i][0],
          rt_clamp[i][1], rt_clamp[i][2], rt_clamp[i][3], rt_keep_masks[i][0], rt_keep_masks[i][1]);
    }
  }

  // Disable depth and stencil if it aliases a color render target (for
  // instance, during the XBLA logo in 58410954, though depth writing is already
  // disabled there).
  bool depth_stencil_enabled =
      normalized_depth_control.stencil_enable || normalized_depth_control.z_enable;
  if (edram_fragment_shader_interlock && depth_stencil_enabled) {
    for (uint32_t i = 0; i < 4; ++i) {
      if (rb_depth_info.depth_base == color_infos[i].color_base &&
          (rt_keep_masks[i][0] != UINT32_MAX || rt_keep_masks[i][1] != UINT32_MAX)) {
        depth_stencil_enabled = false;
        break;
      }
    }
  }

  // Flags.
  uint32_t flags = 0;
  // Vertex index shader loading.
  if (shader_32bit_index_dma) {
    flags |= SpirvShaderTranslator::kSysFlag_VertexIndexLoad;
  }
  if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA ||
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA ||
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad;
    if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32) {
      flags |= SpirvShaderTranslator ::kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit;
    }
    // Point and rectangle expansion uses primitive restart only in the host
    // built-in strip index buffer; guest indices are not reset-based there.
    bool compute_or_primitive_vertex_index_reset =
        primitive_processing_result.host_primitive_reset_enabled &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip;
    if (compute_or_primitive_vertex_index_reset) {
      flags |= SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexReset;
    }
  }
  if (primitive_processing_result.host_vertex_shader_type ==
      Shader::HostVertexShaderType::kTriangleDomainPatchIndexed) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeMemExportPatchIndexInRegister1;
  }
  if (primitive_processing_result.host_vertex_shader_type ==
      Shader::HostVertexShaderType::kTriangleDomainCPIndexed) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeMemExportTriangleCPIndexed;
  } else if (primitive_processing_result.host_vertex_shader_type ==
             Shader::HostVertexShaderType::kQuadDomainCPIndexed) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeMemExportQuadCPIndexed;
  }
  if (primitive_processing_result.tessellation_mode == xenos::TessellationMode::kAdaptive &&
      (primitive_processing_result.host_vertex_shader_type ==
           Shader::HostVertexShaderType::kTriangleDomainPatchIndexed ||
       primitive_processing_result.host_vertex_shader_type ==
           Shader::HostVertexShaderType::kQuadDomainPatchIndexed)) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeMemExportPatchIndexFromInvocation;
  }
  // W0 division control.
  // http://www.x.org/docs/AMD/old/evergreen_3D_registers_v2.pdf
  // 8: VTX_XY_FMT = true: the incoming XY have already been multiplied by 1/W0.
  //               = false: multiply the X, Y coordinates by 1/W0.
  // 9: VTX_Z_FMT = true: the incoming Z has already been multiplied by 1/W0.
  //              = false: multiply the Z coordinate by 1/W0.
  // 10: VTX_W0_FMT = true: the incoming W0 is not 1/W0. Perform the reciprocal
  //                        to get 1/W0.
  if (pa_cl_vte_cntl.vtx_xy_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_XYDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_z_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_ZDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_w0_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_WNotReciprocal;
  }
  // Whether the primitive is polygonal, and gl_FrontFacing matters.
  if (primitive_polygonal) {
    flags |= SpirvShaderTranslator::kSysFlag_PrimitivePolygonal;
  }
  // Primitive type.
  if (draw_util::IsPrimitiveLine(regs)) {
    flags |= SpirvShaderTranslator::kSysFlag_PrimitiveLine;
  }
  // MSAA sample count: the host's, where the FH1 executor stores the guest's
  // surfaces with fewer samples (alpha to coverage and per-sample shading
  // address host samples).
  const xenos::MsaaSamples host_msaa_samples =
      fh1_native_executor_ ? fh1_native_executor_->HostMsaaSamples(rb_surface_info.msaa_samples)
                           : rb_surface_info.msaa_samples;
  flags |= uint32_t(host_msaa_samples) << SpirvShaderTranslator::kSysFlag_MsaaSamples_Shift;
  // Depth format.
  if (rb_depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8) {
    flags |= SpirvShaderTranslator::kSysFlag_DepthFloat24;
  }
  // Alpha test.
  xenos::CompareFunction alpha_test_function = rb_colorcontrol.alpha_test_enable
                                                   ? rb_colorcontrol.alpha_func
                                                   : xenos::CompareFunction::kAlways;
  flags |= uint32_t(alpha_test_function) << SpirvShaderTranslator::kSysFlag_AlphaPassIfLess_Shift;
  // Gamma writing.
  if (!render_target_cache_->gamma_render_target_as_unorm16()) {
    // Keep parity with D3D12: gamma targets in this path are converted via
    // explicit Xenos PWL gamma logic in shaders rather than via host sRGB
    // attachment conversion semantics.
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (color_infos[i].color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        flags |= SpirvShaderTranslator::kSysFlag_ConvertColor0ToGamma << i;
      }
    }
  }
  if (edram_fragment_shader_interlock && depth_stencil_enabled) {
    flags |= SpirvShaderTranslator::kSysFlag_FSIDepthStencil;
    if (normalized_depth_control.z_enable) {
      flags |= uint32_t(normalized_depth_control.zfunc)
               << SpirvShaderTranslator::kSysFlag_FSIDepthPassIfLess_Shift;
      if (normalized_depth_control.z_write_enable) {
        flags |= SpirvShaderTranslator::kSysFlag_FSIDepthWrite;
      }
    } else {
      // In case stencil is used without depth testing - always pass, and
      // don't modify the stored depth.
      flags |= SpirvShaderTranslator::kSysFlag_FSIDepthPassIfLess |
               SpirvShaderTranslator::kSysFlag_FSIDepthPassIfEqual |
               SpirvShaderTranslator::kSysFlag_FSIDepthPassIfGreater;
    }
    if (normalized_depth_control.stencil_enable) {
      flags |= SpirvShaderTranslator::kSysFlag_FSIStencilTest;
    }
    // Hint - if not applicable to the shader, will not have effect.
    if (alpha_test_function == xenos::CompareFunction::kAlways &&
        !rb_colorcontrol.alpha_to_mask_enable) {
      flags |= SpirvShaderTranslator::kSysFlag_FSIDepthStencilEarlyWrite;
    }
  }
  dirty |= system_constants_.flags != flags;
  system_constants_.flags = flags;

  // Index buffer address for loading in the shaders.
  if (flags & (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
               SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad)) {
    dirty |=
        system_constants_.vertex_index_load_address != primitive_processing_result.guest_index_base;
    system_constants_.vertex_index_load_address = primitive_processing_result.guest_index_base;
  }

  // Primitive reset index for shader-side index loading.
  uint32_t vertex_index_reset =
      (flags & SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexReset)
          ? regs.Get<reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx
          : 0;
  dirty |= system_constants_.vertex_index_reset != vertex_index_reset;
  system_constants_.vertex_index_reset = vertex_index_reset;
  dirty |= system_constants_.compute_memexport_vertex_count != compute_memexport_vertex_count;
  system_constants_.compute_memexport_vertex_count = compute_memexport_vertex_count;

  // Index or tessellation edge factor buffer endianness.
  xenos::Endian guest_index_endian = vgt_dma_size.swap_mode;
  if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16 &&
      guest_index_endian != xenos::Endian::kNone && guest_index_endian != xenos::Endian::k8in16) {
    guest_index_endian =
        guest_index_endian == xenos::Endian::k8in32 ? xenos::Endian::k8in16 : xenos::Endian::kNone;
  }
  xenos::Endian index_endian =
      (flags & SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad)
          ? guest_index_endian
          : primitive_processing_result.host_shader_index_endian;
  dirty |= system_constants_.vertex_index_endian != index_endian;
  system_constants_.vertex_index_endian = index_endian;

  dirty |= system_constants_.line_loop_closing_index !=
           primitive_processing_result.line_loop_closing_index;
  system_constants_.line_loop_closing_index = primitive_processing_result.line_loop_closing_index;

  // Vertex index offset.
  dirty |= system_constants_.vertex_base_index != vgt_indx_offset;
  system_constants_.vertex_base_index = vgt_indx_offset;

  // Vertex index range.
  dirty |= system_constants_.vertex_index_min != vgt_min_vtx_indx;
  dirty |= system_constants_.vertex_index_max != vgt_max_vtx_indx;
  system_constants_.vertex_index_min = vgt_min_vtx_indx;
  system_constants_.vertex_index_max = vgt_max_vtx_indx;

  // User clip planes (UCP_ENA_#), when not CLIP_DISABLE.
  // The shader knows only the total count - tightly packing the user clip
  // planes that are actually used.
  if (!pa_cl_clip_cntl.clip_disable) {
    float* user_clip_plane_write_ptr = system_constants_.user_clip_planes[0];
    uint32_t user_clip_planes_remaining = pa_cl_clip_cntl.ucp_ena;
    uint32_t user_clip_plane_index;
    while (rex::bit_scan_forward(user_clip_planes_remaining, &user_clip_plane_index)) {
      user_clip_planes_remaining &= ~(UINT32_C(1) << user_clip_plane_index);
      const void* user_clip_plane_regs =
          &regs[XE_GPU_REG_PA_CL_UCP_0_X + user_clip_plane_index * 4];
      if (std::memcmp(user_clip_plane_write_ptr, user_clip_plane_regs, 4 * sizeof(float))) {
        dirty = true;
        std::memcpy(user_clip_plane_write_ptr, user_clip_plane_regs, 4 * sizeof(float));
      }
      user_clip_plane_write_ptr += 4;
    }
  }

  // Tessellation factor range, plus 1.0 according to
  // https://www.slideshare.net/blackdevilvikas/next-generation-graphics-programming-on-xbox-360.
  float tessellation_factor_min = regs.Get<float>(XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL) + 1.0f;
  float tessellation_factor_max = regs.Get<float>(XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL) + 1.0f;
  dirty |= system_constants_.tessellation_factor_range_min != tessellation_factor_min;
  dirty |= system_constants_.tessellation_factor_range_max != tessellation_factor_max;
  system_constants_.tessellation_factor_range_min = tessellation_factor_min;
  system_constants_.tessellation_factor_range_max = tessellation_factor_max;

  // Conversion to host normalized device coordinates.
  for (uint32_t i = 0; i < 3; ++i) {
    dirty |= system_constants_.ndc_scale[i] != viewport_info.ndc_scale[i];
    dirty |= system_constants_.ndc_offset[i] != viewport_info.ndc_offset[i];
    system_constants_.ndc_scale[i] = viewport_info.ndc_scale[i];
    system_constants_.ndc_offset[i] = viewport_info.ndc_offset[i];
  }

  // Point size.
  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<reg::PA_SU_POINT_MINMAX>();
    auto pa_su_point_size = regs.Get<reg::PA_SU_POINT_SIZE>();
    float point_vertex_diameter_min = float(pa_su_point_minmax.min_size) * (2.0f / 16.0f);
    float point_vertex_diameter_max = float(pa_su_point_minmax.max_size) * (2.0f / 16.0f);
    float point_constant_diameter_x = float(pa_su_point_size.width) * (2.0f / 16.0f);
    float point_constant_diameter_y = float(pa_su_point_size.height) * (2.0f / 16.0f);
    dirty |= system_constants_.point_vertex_diameter_min != point_vertex_diameter_min;
    dirty |= system_constants_.point_vertex_diameter_max != point_vertex_diameter_max;
    dirty |= system_constants_.point_constant_diameter[0] != point_constant_diameter_x;
    dirty |= system_constants_.point_constant_diameter[1] != point_constant_diameter_y;
    system_constants_.point_vertex_diameter_min = point_vertex_diameter_min;
    system_constants_.point_vertex_diameter_max = point_vertex_diameter_max;
    system_constants_.point_constant_diameter[0] = point_constant_diameter_x;
    system_constants_.point_constant_diameter[1] = point_constant_diameter_y;
    // 2 because 1 in the NDC is half of the viewport's axis, 0.5 for diameter
    // to radius conversion to avoid multiplying the per-vertex diameter by an
    // additional constant in the shader.
    float point_screen_diameter_to_ndc_radius_x =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_x)) /
        std::max(viewport_info.xy_extent[0], uint32_t(1));
    float point_screen_diameter_to_ndc_radius_y =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_y)) /
        std::max(viewport_info.xy_extent[1], uint32_t(1));
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[0] !=
             point_screen_diameter_to_ndc_radius_x;
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[1] !=
             point_screen_diameter_to_ndc_radius_y;
    system_constants_.point_screen_diameter_to_ndc_radius[0] =
        point_screen_diameter_to_ndc_radius_x;
    system_constants_.point_screen_diameter_to_ndc_radius[1] =
        point_screen_diameter_to_ndc_radius_y;
  }

  // Alpha test.
  dirty |= system_constants_.alpha_test_reference != rb_alpha_ref;
  system_constants_.alpha_test_reference = rb_alpha_ref;
  uint32_t alpha_to_mask =
      rb_colorcontrol.alpha_to_mask_enable ? (rb_colorcontrol.value >> 24) | (UINT32_C(1) << 8) : 0;
  // With fewer host samples than the guest's, the guest's per-pixel dither
  // offsets have no samples to average over and become a pattern that
  // crawls on foliage and cut-out sign edges as the camera moves: every
  // pixel gets the middle offset, a steady threshold (0.5 at 1x).
  if (alpha_to_mask && host_msaa_samples < rb_surface_info.msaa_samples &&
      REXCVAR_GET(fh1_stable_alpha_to_coverage)) {
    alpha_to_mask = 0xAA | (UINT32_C(1) << 8);
  }
  dirty |= system_constants_.alpha_to_mask != alpha_to_mask;
  system_constants_.alpha_to_mask = alpha_to_mask;

  uint32_t edram_tile_dwords_scaled = xenos::kEdramTileWidthSamples *
                                      xenos::kEdramTileHeightSamples *
                                      (draw_resolution_scale_x * draw_resolution_scale_y);

  // EDRAM pitch for FSI render target writing.
  if (edram_fragment_shader_interlock) {
    // Align, then multiply by 32bpp tile size in dwords.
    uint32_t edram_32bpp_tile_pitch_dwords_scaled =
        ((rb_surface_info.surface_pitch *
          (rb_surface_info.msaa_samples >= xenos::MsaaSamples::k4X ? 2 : 1)) +
         (xenos::kEdramTileWidthSamples - 1)) /
        xenos::kEdramTileWidthSamples * edram_tile_dwords_scaled;
    dirty |= system_constants_.edram_32bpp_tile_pitch_dwords_scaled !=
             edram_32bpp_tile_pitch_dwords_scaled;
    system_constants_.edram_32bpp_tile_pitch_dwords_scaled = edram_32bpp_tile_pitch_dwords_scaled;
  }

  // Color exponent bias and FSI render target writing.
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    reg::RB_COLOR_INFO color_info = color_infos[i];
    // Exponent bias is in bits 20:25 of RB_COLOR_INFO.
    int32_t color_exp_bias = color_info.color_exp_bias;
    if (render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets &&
        (color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16 &&
             !render_target_cache_->IsFixedRG16TruncatedToMinus1To1() ||
         color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16_16_16 &&
             !render_target_cache_->IsFixedRGBA16TruncatedToMinus1To1())) {
      // Remap from -32...32 to -1...1 by dividing the output values by 32,
      // losing blending correctness, but getting the full range.
      color_exp_bias -= 5;
    }
    float color_exp_bias_scale;
    *reinterpret_cast<int32_t*>(&color_exp_bias_scale) =
        UINT32_C(0x3F800000) + (color_exp_bias << 23);
    dirty |= system_constants_.color_exp_bias[i] != color_exp_bias_scale;
    system_constants_.color_exp_bias[i] = color_exp_bias_scale;
    if (edram_fragment_shader_interlock) {
      dirty |= system_constants_.edram_rt_keep_mask[i][0] != rt_keep_masks[i][0];
      system_constants_.edram_rt_keep_mask[i][0] = rt_keep_masks[i][0];
      dirty |= system_constants_.edram_rt_keep_mask[i][1] != rt_keep_masks[i][1];
      system_constants_.edram_rt_keep_mask[i][1] = rt_keep_masks[i][1];
      if (rt_keep_masks[i][0] != UINT32_MAX || rt_keep_masks[i][1] != UINT32_MAX) {
        uint32_t rt_base_dwords_scaled = color_info.color_base * edram_tile_dwords_scaled;
        dirty |= system_constants_.edram_rt_base_dwords_scaled[i] != rt_base_dwords_scaled;
        system_constants_.edram_rt_base_dwords_scaled[i] = rt_base_dwords_scaled;
        uint32_t format_flags = RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
        dirty |= system_constants_.edram_rt_format_flags[i] != format_flags;
        system_constants_.edram_rt_format_flags[i] = format_flags;
        uint32_t blend_factors_ops =
            regs[reg::RB_BLENDCONTROL::rt_register_indices[i]] & 0x1FFF1FFF;
        dirty |= system_constants_.edram_rt_blend_factors_ops[i] != blend_factors_ops;
        system_constants_.edram_rt_blend_factors_ops[i] = blend_factors_ops;
        // Can't do float comparisons here because NaNs would result in always
        // setting the dirty flag.
        dirty |=
            std::memcmp(system_constants_.edram_rt_clamp[i], rt_clamp[i], 4 * sizeof(float)) != 0;
        std::memcpy(system_constants_.edram_rt_clamp[i], rt_clamp[i], 4 * sizeof(float));
      }
    }
  }

  if (edram_fragment_shader_interlock) {
    uint32_t depth_base_dwords_scaled = rb_depth_info.depth_base * edram_tile_dwords_scaled;
    dirty |= system_constants_.edram_depth_base_dwords_scaled != depth_base_dwords_scaled;
    system_constants_.edram_depth_base_dwords_scaled = depth_base_dwords_scaled;

    // For non-polygons, front polygon offset is used, and it's enabled if
    // POLY_OFFSET_PARA_ENABLED is set, for polygons, separate front and back
    // are used.
    float poly_offset_front_scale = 0.0f, poly_offset_front_offset = 0.0f;
    float poly_offset_back_scale = 0.0f, poly_offset_back_offset = 0.0f;
    if (primitive_polygonal) {
      if (pa_su_sc_mode_cntl.poly_offset_front_enable) {
        poly_offset_front_scale = regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset = regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET);
      }
      if (pa_su_sc_mode_cntl.poly_offset_back_enable) {
        poly_offset_back_scale = regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_SCALE);
        poly_offset_back_offset = regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_OFFSET);
      }
    } else {
      if (pa_su_sc_mode_cntl.poly_offset_para_enable) {
        poly_offset_front_scale = regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset = regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET);
        poly_offset_back_scale = poly_offset_front_scale;
        poly_offset_back_offset = poly_offset_front_offset;
      }
    }
    // With non-square resolution scaling, make sure the worst-case impact is
    // reverted (slope only along the scaled axis), thus max. More bias is
    // better than less bias, because less bias means Z fighting with the
    // background is more likely.
    float poly_offset_scale_factor = xenos::kPolygonOffsetScaleSubpixelUnit *
                                     std::max(draw_resolution_scale_x, draw_resolution_scale_y);
    poly_offset_front_scale *= poly_offset_scale_factor;
    poly_offset_back_scale *= poly_offset_scale_factor;
    dirty |= system_constants_.edram_poly_offset_front_scale != poly_offset_front_scale;
    system_constants_.edram_poly_offset_front_scale = poly_offset_front_scale;
    dirty |= system_constants_.edram_poly_offset_front_offset != poly_offset_front_offset;
    system_constants_.edram_poly_offset_front_offset = poly_offset_front_offset;
    dirty |= system_constants_.edram_poly_offset_back_scale != poly_offset_back_scale;
    system_constants_.edram_poly_offset_back_scale = poly_offset_back_scale;
    dirty |= system_constants_.edram_poly_offset_back_offset != poly_offset_back_offset;
    system_constants_.edram_poly_offset_back_offset = poly_offset_back_offset;

    if (depth_stencil_enabled && normalized_depth_control.stencil_enable) {
      uint32_t stencil_front_reference_masks = rb_stencilrefmask.value & 0xFFFFFF;
      dirty |=
          system_constants_.edram_stencil_front_reference_masks != stencil_front_reference_masks;
      system_constants_.edram_stencil_front_reference_masks = stencil_front_reference_masks;
      uint32_t stencil_func_ops = (normalized_depth_control.value >> 8) & ((1 << 12) - 1);
      dirty |= system_constants_.edram_stencil_front_func_ops != stencil_func_ops;
      system_constants_.edram_stencil_front_func_ops = stencil_func_ops;

      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        uint32_t stencil_back_reference_masks = rb_stencilrefmask_bf.value & 0xFFFFFF;
        dirty |=
            system_constants_.edram_stencil_back_reference_masks != stencil_back_reference_masks;
        system_constants_.edram_stencil_back_reference_masks = stencil_back_reference_masks;
        uint32_t stencil_func_ops_bf = (normalized_depth_control.value >> 20) & ((1 << 12) - 1);
        dirty |= system_constants_.edram_stencil_back_func_ops != stencil_func_ops_bf;
        system_constants_.edram_stencil_back_func_ops = stencil_func_ops_bf;
      } else {
        dirty |= std::memcmp(system_constants_.edram_stencil_back,
                             system_constants_.edram_stencil_front, 2 * sizeof(uint32_t)) != 0;
        std::memcpy(system_constants_.edram_stencil_back, system_constants_.edram_stencil_front,
                    2 * sizeof(uint32_t));
      }
    }

    dirty |= system_constants_.edram_blend_constant[0] != regs.Get<float>(XE_GPU_REG_RB_BLEND_RED);
    system_constants_.edram_blend_constant[0] = regs.Get<float>(XE_GPU_REG_RB_BLEND_RED);
    dirty |=
        system_constants_.edram_blend_constant[1] != regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN);
    system_constants_.edram_blend_constant[1] = regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN);
    dirty |= system_constants_.edram_blend_constant[2] != regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE);
    system_constants_.edram_blend_constant[2] = regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE);
    dirty |=
        system_constants_.edram_blend_constant[3] != regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA);
    system_constants_.edram_blend_constant[3] = regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA);
  }

  if (memo_verify &&
      std::memcmp(&memo_expected, &system_constants_, sizeof(memo_expected)) != 0) {
    ++system_constants_memo_mismatches_;
  }

  if (dirty) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
  }
}

namespace {

// Copies the float constants a shader uses, in register order, to `out`: each
// contiguous run of used registers is one copy (as on D3D12, a third of the
// copies of a register-by-register gather).
void GatherFloatConstants(uint8_t* out, const uint64_t (&bitmap)[4], const uint32_t* first) {
  for (uint32_t word = 0; word < 4; ++word) {
    uint64_t remaining = bitmap[word];
    while (remaining) {
      const uint32_t start = uint32_t(std::countr_zero(remaining));
      const uint32_t length = uint32_t(std::countr_one(remaining >> start));
      const size_t bytes = size_t(length) * 4 * sizeof(float);
      std::memcpy(out, first + (word << 8) + (start << 2), bytes);
      out += bytes;
      remaining &= length == 64 ? 0 : ~(((uint64_t(1) << length) - 1) << start);
    }
  }
}

}  // namespace

namespace {
// gpu_log_pixel_constants: one draw's constants, for writing a replacement
// against the values the game sets.
void LogPixelConstants(const RegisterFile& regs, const VulkanShader& shader) {
  const std::string list = REXCVAR_GET(gpu_log_pixel_constants);
  if (list.empty())
    return;
  static uint32_t logged = 0;
  if (logged >= uint32_t(REXCVAR_GET(gpu_log_pixel_constants_count)))
    return;
  const std::string hash = fmt::format("{:016X}", shader.ucode_data_hash());
  std::string upper = list;
  for (char& c : upper)
    c = char(std::toupper(static_cast<unsigned char>(c)));
  if (upper.find(hash) == std::string::npos)
    return;
  ++logged;
  const Shader::ConstantRegisterMap& map = shader.constant_register_map();
  std::string text;
  for (uint32_t r = 0; r < 256; ++r) {
    if (!(map.float_bitmap[r >> 6] & (uint64_t(1) << (r & 63))))
      continue;
    float c[4];
    std::memcpy(c, &regs.values[XE_GPU_REG_SHADER_CONSTANT_256_X + r * 4], sizeof(c));
    text += fmt::format(" c{}=({:g},{:g},{:g},{:g})", r, c[0], c[1], c[2], c[3]);
  }
  REXGPU_INFO("Pixel constants {} (draw {}):{}", hash, logged, text);
  std::string bools;
  for (uint32_t r = 0; r < 256; ++r) {
    if (!(map.bool_bitmap[r >> 5] & (uint32_t(1) << (r & 31))))
      continue;
    const uint32_t word = regs.values[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 + (r >> 5)];
    bools += fmt::format(" b{}={}", r, (word >> (r & 31)) & 1);
  }
  if (!bools.empty())
    REXGPU_INFO("  bools:{}", bools);
  for (uint32_t slot = 0; slot < 16; ++slot) {
    const uint32_t* w = &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + slot * 6];
    if (!(w[0] | w[1] | w[2] | w[3] | w[4] | w[5]))
      continue;
    REXGPU_INFO("  fetch {}: {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}", slot, w[0], w[1], w[2],
                w[3], w[4], w[5]);
  }
}
}  // namespace

void VulkanCommandProcessor::CountConstantUpload(uint32_t buffer, const void* data, size_t size) {
  ConstantCensus& c = constant_census_;
  ++c.uploads[buffer];
  c.bytes[buffer] += size;
  std::vector<uint8_t>& last = c.last[buffer];
  if (last.size() == size && std::memcmp(last.data(), data, size) == 0) {
    ++c.repeats[buffer];
  }
  last.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
}

bool VulkanCommandProcessor::UpdateBindings(const VulkanShader* vertex_shader,
                                            const VulkanShader* pixel_shader) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Invalidate constant buffers and descriptors for changed data.

  // Float constants.
  // These are the constant base addresses/ranges for shaders.
  // We have these hardcoded right now cause nothing seems to differ on the Xbox
  // 360 (however, OpenGL ES on Adreno 200 on Android has different ranges).
  assert_true(regs[XE_GPU_REG_SQ_VS_CONST] == 0x000FF000 ||
              regs[XE_GPU_REG_SQ_VS_CONST] == 0x00000000);
  assert_true(regs[XE_GPU_REG_SQ_PS_CONST] == 0x000FF100 ||
              regs[XE_GPU_REG_SQ_PS_CONST] == 0x00000000);
  // Check if the float constant layout is still the same and get the counts.
  const Shader::ConstantRegisterMap& float_constant_map_vertex =
      vertex_shader->constant_register_map();
  uint32_t float_constant_count_vertex = float_constant_map_vertex.float_count;
  for (uint32_t i = 0; i < 4; ++i) {
    if (current_float_constant_map_vertex_[i] != float_constant_map_vertex.float_bitmap[i]) {
      current_float_constant_map_vertex_[i] = float_constant_map_vertex.float_bitmap[i];
      // If no float constants at all, any buffer can be reused for them, so not
      // invalidating.
      if (float_constant_count_vertex) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
      }
    }
  }
  uint32_t float_constant_count_pixel = 0;
  if (pixel_shader != nullptr) {
    const Shader::ConstantRegisterMap& float_constant_map_pixel =
        pixel_shader->constant_register_map();
    float_constant_count_pixel = float_constant_map_pixel.float_count;
    for (uint32_t i = 0; i < 4; ++i) {
      if (current_float_constant_map_pixel_[i] != float_constant_map_pixel.float_bitmap[i]) {
        current_float_constant_map_pixel_[i] = float_constant_map_pixel.float_bitmap[i];
        if (float_constant_count_pixel) {
          current_constant_buffers_up_to_date_ &=
              ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      }
    }
  } else {
    std::memset(current_float_constant_map_pixel_, 0, sizeof(current_float_constant_map_pixel_));
  }

  // Write the new constant buffers.
  constexpr uint32_t kAllConstantBuffersMask =
      (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferCount) - 1;
  const bool bindless = texture_cache_->bindless();
  bindless_indices_draws_ += bindless && draw_cost_.enabled;
  if (bindless && (bindless_indices_vertex_shader_ != vertex_shader ||
                   bindless_indices_pixel_shader_ != pixel_shader ||
                   bindless_indices_bindings_generation_ != texture_cache_->bindings_generation() ||
                   bindless_indices_sampler_generation_ != bindless_sampler_generation_)) {
    bindless_indices_vertex_shader_ = vertex_shader;
    bindless_indices_pixel_shader_ = pixel_shader;
    bindless_indices_bindings_generation_ = texture_cache_->bindings_generation();
    bindless_indices_sampler_generation_ = bindless_sampler_generation_;
    bindless_indices_computed_ += draw_cost_.enabled;
    // PD-4: the draw's texture and sampler slots, uploaded after the fetch
    // constants when one changed.
    bool indices_changed = false;
    auto set_index = [&](uint32_t position, uint32_t slot) {
      indices_changed |= bindless_indices_[position] != slot;
      bindless_indices_[position] = slot;
    };
    for (uint32_t stage = 0; stage < 2; ++stage) {
      const VulkanShader* shader = stage ? pixel_shader : vertex_shader;
      if (!shader) {
        continue;
      }
      const uint32_t base = stage * SpirvShaderTranslator::kBindlessIndicesPerStage;
      const std::vector<VulkanShader::TextureBinding>& textures =
          shader->GetTextureBindingsAfterTranslation();
      const size_t texture_count =
          std::min(textures.size(), size_t(SpirvShaderTranslator::kBindlessSamplerIndexBase));
      for (size_t k = 0; k < texture_count; ++k) {
        const VulkanShader::TextureBinding& texture = textures[k];
        set_index(base + uint32_t(k),
                  texture_cache_->GetActiveBindingBindlessIndex(
                      texture.fetch_constant, texture.dimension, bool(texture.is_signed)));
      }
      const std::vector<SamplerCacheEntry>& samplers =
          stage ? sampler_cache_pixel_ : sampler_cache_vertex_;
      const size_t sampler_count = std::min(
          shader->GetSamplerBindingsAfterTranslation().size(),
          size_t(SpirvShaderTranslator::kBindlessIndicesPerStage -
                 SpirvShaderTranslator::kBindlessSamplerIndexBase));
      for (size_t k = 0; k < sampler_count && k < samplers.size(); ++k) {
        set_index(base + SpirvShaderTranslator::kBindlessSamplerIndexBase + uint32_t(k),
                  samplers[k].bindless_slot);
      }
    }
    if (indices_changed) {
      current_constant_buffers_up_to_date_ &=
          ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    }
  }
  assert_zero(current_constant_buffers_up_to_date_ & ~kAllConstantBuffersMask);
  if ((current_constant_buffers_up_to_date_ & kAllConstantBuffersMask) != kAllConstantBuffersMask) {
    current_graphics_descriptor_set_values_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
    size_t uniform_buffer_alignment =
        size_t(vulkan_device->properties().minUniformBufferOffsetAlignment);
    // System constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem))) {
      VkDescriptorBufferInfo& buffer_info =
          current_constant_buffer_infos_[SpirvShaderTranslator::kConstantBufferSystem];
      uint8_t* mapping = uniform_buffer_pool_->Request(
          frame_current_, sizeof(SpirvShaderTranslator::SystemConstants), uniform_buffer_alignment,
          buffer_info.buffer, buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = sizeof(SpirvShaderTranslator::SystemConstants);
      std::memcpy(mapping, &system_constants_, sizeof(SpirvShaderTranslator::SystemConstants));
      if (constant_census_enabled_) {
        CountConstantUpload(0, mapping, sizeof(SpirvShaderTranslator::SystemConstants));
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1)
                                              << SpirvShaderTranslator::kConstantBufferSystem;
    }
    // Vertex shader float constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex))) {
      VkDescriptorBufferInfo& buffer_info =
          current_constant_buffer_infos_[SpirvShaderTranslator::kConstantBufferFloatVertex];
      // Even if the shader doesn't need any float constants, a valid binding
      // must still be provided (the pipeline layout always has float constants,
      // for both the vertex shader and the pixel shader), so if the first draw
      // in the frame doesn't have float constants at all, still allocate a
      // dummy buffer.
      size_t float_constants_size =
          sizeof(float) * 4 * std::max(float_constant_count_vertex, UINT32_C(1));
      uint8_t* mapping = uniform_buffer_pool_->Request(frame_current_, float_constants_size,
                                                       uniform_buffer_alignment, buffer_info.buffer,
                                                       buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(float_constants_size);
      GatherFloatConstants(mapping, current_float_constant_map_vertex_,
                           &regs.values[XE_GPU_REG_SHADER_CONSTANT_000_X]);
      if (constant_census_enabled_) {
        CountConstantUpload(1, mapping, float_constants_size);
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1)
                                              << SpirvShaderTranslator::kConstantBufferFloatVertex;
    }
    // Pixel shader float constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel))) {
      VkDescriptorBufferInfo& buffer_info =
          current_constant_buffer_infos_[SpirvShaderTranslator::kConstantBufferFloatPixel];
      size_t float_constants_size =
          sizeof(float) * 4 * std::max(float_constant_count_pixel, UINT32_C(1));
      uint8_t* mapping = uniform_buffer_pool_->Request(frame_current_, float_constants_size,
                                                       uniform_buffer_alignment, buffer_info.buffer,
                                                       buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(float_constants_size);
      GatherFloatConstants(mapping, current_float_constant_map_pixel_,
                           &regs.values[XE_GPU_REG_SHADER_CONSTANT_256_X]);
      if (constant_census_enabled_) {
        CountConstantUpload(2, mapping, float_constants_size);
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1)
                                              << SpirvShaderTranslator::kConstantBufferFloatPixel;
    }
    // Bool and loop constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop))) {
      VkDescriptorBufferInfo& buffer_info =
          current_constant_buffer_infos_[SpirvShaderTranslator::kConstantBufferBoolLoop];
      constexpr size_t kBoolLoopConstantsSize = sizeof(uint32_t) * (8 + 32);
      uint8_t* mapping = uniform_buffer_pool_->Request(frame_current_, kBoolLoopConstantsSize,
                                                       uniform_buffer_alignment, buffer_info.buffer,
                                                       buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(kBoolLoopConstantsSize);
      std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031], kBoolLoopConstantsSize);
      if (constant_census_enabled_) {
        CountConstantUpload(3, mapping, kBoolLoopConstantsSize);
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1)
                                              << SpirvShaderTranslator::kConstantBufferBoolLoop;
    }
    // Fetch constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch))) {
      VkDescriptorBufferInfo& buffer_info =
          current_constant_buffer_infos_[SpirvShaderTranslator::kConstantBufferFetch];
      constexpr size_t kFetchConstantsSize = sizeof(uint32_t) * 6 * 32;
      const size_t fetch_buffer_size =
          kFetchConstantsSize + (bindless ? SpirvShaderTranslator::kBindlessIndicesBytes : 0);
      uint8_t* mapping = uniform_buffer_pool_->Request(frame_current_, fetch_buffer_size,
                                                       uniform_buffer_alignment, buffer_info.buffer,
                                                       buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(fetch_buffer_size);
      std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0], kFetchConstantsSize);
      if (REXCVAR_GET(texture_integer_fetch_rescale)) {
        RescaleIntegerTextureFetches(reinterpret_cast<uint32_t*>(mapping));
      }
      if (bindless) {
        std::memcpy(mapping + kFetchConstantsSize, bindless_indices_,
                    SpirvShaderTranslator::kBindlessIndicesBytes);
      }
      if (constant_census_enabled_) {
        CountConstantUpload(4, mapping, kFetchConstantsSize);
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1)
                                              << SpirvShaderTranslator::kConstantBufferFetch;
    }
  }

  DrawCostMark(kCostConstantUploads);
  constant_census_.draws += constant_census_enabled_;
  // Textures and samplers.
  const std::vector<VulkanShader::SamplerBinding>& samplers_vertex =
      vertex_shader->GetSamplerBindingsAfterTranslation();
  const std::vector<VulkanShader::TextureBinding>& textures_vertex =
      vertex_shader->GetTextureBindingsAfterTranslation();
  uint32_t sampler_count_vertex = uint32_t(samplers_vertex.size());
  uint32_t texture_count_vertex = uint32_t(textures_vertex.size());
  const std::vector<VulkanShader::SamplerBinding>* samplers_pixel;
  const std::vector<VulkanShader::TextureBinding>* textures_pixel;
  uint32_t sampler_count_pixel, texture_count_pixel;
  if (pixel_shader) {
    samplers_pixel = &pixel_shader->GetSamplerBindingsAfterTranslation();
    textures_pixel = &pixel_shader->GetTextureBindingsAfterTranslation();
    sampler_count_pixel = uint32_t(samplers_pixel->size());
    texture_count_pixel = uint32_t(textures_pixel->size());
  } else {
    samplers_pixel = nullptr;
    textures_pixel = nullptr;
    sampler_count_pixel = 0;
    texture_count_pixel = 0;
  }
  if (bindless) {
    // PD-4: no per-draw texture sets, writes or pushes; the bindless set is
    // bound like the shared memory set.
    texture_count_vertex = sampler_count_vertex = 0;
    texture_count_pixel = sampler_count_pixel = 0;
    current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetBindless] =
        texture_cache_->bindless_descriptor_set();
    current_graphics_descriptor_set_values_up_to_date_ |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetBindless;
  }
  // Texture and sampler descriptor sets are rebuilt only when their contents
  // change: within a frame, the last set written for a stage with the same
  // layout, image views and samplers is still alive and is reused.
  bool write_vertex_textures = texture_count_vertex || sampler_count_vertex;
  bool write_pixel_textures = texture_count_pixel || sampler_count_pixel;
  // Pushed pixel textures: no set to allocate or write, only a push recorded
  // after the binds when the contents or the layout changed.
  const bool push_pixel_textures =
      write_pixel_textures && current_guest_graphics_pipeline_layout_->textures_pixel_pushed();
  bool pixel_textures_push_needed = false;
  const VkDescriptorImageInfo* push_pixel_texture_infos = nullptr;
  const VkDescriptorImageInfo* push_pixel_sampler_infos = nullptr;
  size_t vertex_texture_image_info_offset = 0, vertex_sampler_image_info_offset = 0;
  size_t pixel_texture_image_info_offset = 0, pixel_sampler_image_info_offset = 0;
  // NL-3.2: with the same shaders, layout, frame, samplers and texture
  // bindings as the last UpdateBindings, its image infos, and so its sets or
  // its push, are this draw's.
  const uint32_t pixel_set_bit = UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
  TextureSectionInputs& section = texture_section_inputs_;
  auto last_set_matches = [&](const LastTextureDescriptorSet& last, VkDescriptorSetLayout layout,
                              uint32_t texture_count, uint32_t sampler_count, bool needs_set) {
    return (!needs_set || (last.set != VK_NULL_HANDLE && last.frame == frame_current_)) &&
           last.layout == layout && last.texture_count == texture_count &&
           last.sampler_count == sampler_count &&
           last.infos.size() == size_t(texture_count) + sampler_count;
  };
  const bool texture_section_unchanged =
      texture_section_skip_allowed_ && !bindless && section.valid &&
      section.vertex_shader == vertex_shader && section.pixel_shader == pixel_shader &&
      section.layout == current_guest_graphics_pipeline_layout_ &&
      section.frame == frame_current_ &&
      section.texture_inputs_generation == texture_inputs_generation_ &&
      (!write_vertex_textures ||
       last_set_matches(
           last_texture_descriptor_sets_[0],
           current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_vertex_ref(),
           texture_count_vertex, sampler_count_vertex, true)) &&
      (!write_pixel_textures ||
       last_set_matches(
           push_pixel_textures ? last_pushed_pixel_textures_ : last_texture_descriptor_sets_[1],
           current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_pixel_ref(),
           texture_count_pixel, sampler_count_pixel, !push_pixel_textures));
  section.valid = false;
  if (texture_section_unchanged && !texture_section_verify_) {
    ++unchanged_census_.texture_sections;
    // As ReuseTextureDescriptorSet and the push comparison find them.
    auto reuse_set = [&](uint32_t set_index, VkDescriptorSet set) {
      if (current_graphics_descriptor_sets_[set_index] != set) {
        current_graphics_descriptor_sets_[set_index] = set;
        current_graphics_descriptor_sets_bound_up_to_date_ &= ~(UINT32_C(1) << set_index);
      }
      current_graphics_descriptor_set_values_up_to_date_ |= UINT32_C(1) << set_index;
    };
    if (write_vertex_textures) {
      reuse_set(SpirvShaderTranslator::kDescriptorSetTexturesVertex,
                last_texture_descriptor_sets_[0].set);
      write_vertex_textures = false;
    }
    if (push_pixel_textures) {
      const LastTextureDescriptorSet& last = last_pushed_pixel_textures_;
      pixel_textures_push_needed =
          !(current_graphics_descriptor_sets_bound_up_to_date_ & pixel_set_bit);
      push_pixel_texture_infos = last.infos.data();
      push_pixel_sampler_infos = last.infos.data() + texture_count_pixel;
      current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
          VK_NULL_HANDLE;
      current_graphics_descriptor_set_values_up_to_date_ |= pixel_set_bit;
      write_pixel_textures = false;
    } else if (write_pixel_textures) {
      reuse_set(SpirvShaderTranslator::kDescriptorSetTexturesPixel,
                last_texture_descriptor_sets_[1].set);
      write_pixel_textures = false;
    }
    DrawCostMark(kCostImageInfos);
  } else {
    descriptor_write_image_info_.clear();
    descriptor_write_image_info_.reserve(
        (write_vertex_textures ? texture_count_vertex + sampler_count_vertex : 0) +
        (write_pixel_textures ? texture_count_pixel + sampler_count_pixel : 0));
    vertex_texture_image_info_offset = descriptor_write_image_info_.size();
    if (write_vertex_textures && texture_count_vertex) {
      for (const VulkanShader::TextureBinding& texture_binding : textures_vertex) {
        VkDescriptorImageInfo& descriptor_image_info = descriptor_write_image_info_.emplace_back();
        descriptor_image_info.imageView = texture_cache_->GetActiveBindingOrNullImageView(
            texture_binding.fetch_constant, texture_binding.dimension,
            bool(texture_binding.is_signed));
        descriptor_image_info.imageLayout = descriptor_image_info.imageView != VK_NULL_HANDLE
                                                ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_UNDEFINED;
      }
    }
    vertex_sampler_image_info_offset = descriptor_write_image_info_.size();
    if (write_vertex_textures && sampler_count_vertex) {
      for (const std::pair<VulkanTextureCache::SamplerParameters, VkSampler>& sampler_pair :
           current_samplers_vertex_) {
        VkDescriptorImageInfo& descriptor_image_info = descriptor_write_image_info_.emplace_back();
        descriptor_image_info.sampler = sampler_pair.second;
      }
    }
    pixel_texture_image_info_offset = descriptor_write_image_info_.size();
    if (write_pixel_textures && texture_count_pixel) {
      for (const VulkanShader::TextureBinding& texture_binding : *textures_pixel) {
        VkDescriptorImageInfo& descriptor_image_info = descriptor_write_image_info_.emplace_back();
        descriptor_image_info.imageView = texture_cache_->GetActiveBindingOrNullImageView(
            texture_binding.fetch_constant, texture_binding.dimension,
            bool(texture_binding.is_signed));
        descriptor_image_info.imageLayout = descriptor_image_info.imageView != VK_NULL_HANDLE
                                                ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_UNDEFINED;
      }
    }
    pixel_sampler_image_info_offset = descriptor_write_image_info_.size();
    if (write_pixel_textures && sampler_count_pixel) {
      for (const std::pair<VulkanTextureCache::SamplerParameters, VkSampler>& sampler_pair :
           current_samplers_pixel_) {
        VkDescriptorImageInfo& descriptor_image_info = descriptor_write_image_info_.emplace_back();
        descriptor_image_info.sampler = sampler_pair.second;
      }
    }
    if (texture_section_unchanged) {
      // Verify: the skip would have taken the last infos for these.
      ++unchanged_census_.texture_sections;
      auto same_infos = [&](const LastTextureDescriptorSet& last, size_t texture_offset,
                            uint32_t texture_count, size_t sampler_offset,
                            uint32_t sampler_count) {
        const VkDescriptorImageInfo* infos = descriptor_write_image_info_.data();
        for (uint32_t k = 0; k < texture_count + sampler_count; ++k) {
          const VkDescriptorImageInfo& a = last.infos[k];
          const VkDescriptorImageInfo& b = k < texture_count
                                               ? infos[texture_offset + k]
                                               : infos[sampler_offset + k - texture_count];
          if (a.sampler != b.sampler || a.imageView != b.imageView ||
              a.imageLayout != b.imageLayout) {
            return false;
          }
        }
        return true;
      };
      unchanged_census_.mismatches +=
          (write_vertex_textures &&
           !same_infos(last_texture_descriptor_sets_[0], vertex_texture_image_info_offset,
                       texture_count_vertex, vertex_sampler_image_info_offset,
                       sampler_count_vertex)) ||
          (write_pixel_textures &&
           !same_infos(push_pixel_textures ? last_pushed_pixel_textures_
                                           : last_texture_descriptor_sets_[1],
                       pixel_texture_image_info_offset, texture_count_pixel,
                       pixel_sampler_image_info_offset, sampler_count_pixel));
    }

    DrawCostMark(kCostImageInfos);
    if (write_vertex_textures &&
        ReuseTextureDescriptorSet(
            false, texture_count_vertex, sampler_count_vertex,
            current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_vertex_ref(),
            descriptor_write_image_info_.data() + vertex_texture_image_info_offset,
            descriptor_write_image_info_.data() + vertex_sampler_image_info_offset)) {
      write_vertex_textures = false;
    }
    // Pushed pixel textures: no set to allocate or write, only a push recorded
    // after the binds when the contents or the layout changed.
    if (push_pixel_textures) {
      write_pixel_textures = false;
      const uint32_t pixel_bit = UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
      const VkDescriptorSetLayout pixel_layout =
          current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_pixel_ref();
      const VkDescriptorImageInfo* pixel_textures =
          descriptor_write_image_info_.data() + pixel_texture_image_info_offset;
      const VkDescriptorImageInfo* pixel_samplers =
          descriptor_write_image_info_.data() + pixel_sampler_image_info_offset;
      push_pixel_texture_infos = pixel_textures;
      push_pixel_sampler_infos = pixel_samplers;
      LastTextureDescriptorSet& last = last_pushed_pixel_textures_;
      bool same = (current_graphics_descriptor_sets_bound_up_to_date_ & pixel_bit) &&
                  last.layout == pixel_layout && last.texture_count == texture_count_pixel &&
                  last.sampler_count == sampler_count_pixel;
      for (uint32_t i = 0; same && i < texture_count_pixel + sampler_count_pixel; ++i) {
        const VkDescriptorImageInfo& a = last.infos[i];
        const VkDescriptorImageInfo& b =
            i < texture_count_pixel ? pixel_textures[i] : pixel_samplers[i - texture_count_pixel];
        same = a.sampler == b.sampler && a.imageView == b.imageView &&
               a.imageLayout == b.imageLayout;
      }
      if (!same) {
        pixel_textures_push_needed = true;
        last.layout = pixel_layout;
        last.texture_count = texture_count_pixel;
        last.sampler_count = sampler_count_pixel;
        last.infos.assign(pixel_textures, pixel_textures + texture_count_pixel);
        last.infos.insert(last.infos.end(), pixel_samplers, pixel_samplers + sampler_count_pixel);
      }
      // A later non-pushed layout must not take this slot as a bound set.
      current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
          VK_NULL_HANDLE;
      current_graphics_descriptor_set_values_up_to_date_ |= pixel_bit;
    }
    if (write_pixel_textures &&
        ReuseTextureDescriptorSet(
            true, texture_count_pixel, sampler_count_pixel,
            current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_pixel_ref(),
            descriptor_write_image_info_.data() + pixel_texture_image_info_offset,
            descriptor_write_image_info_.data() + pixel_sampler_image_info_offset)) {
      write_pixel_textures = false;
    }
  }
  // Make sure new descriptor sets are bound to the command buffer.
  current_graphics_descriptor_sets_bound_up_to_date_ &=
      current_graphics_descriptor_set_values_up_to_date_;

  // Write the new descriptor sets.

  // Consecutive bindings updated via a single VkWriteDescriptorSet must have
  // identical stage flags, but for the constants they vary. Plus vertex and
  // pixel texture images and samplers.
  DrawCostMark(kCostTextureBindings);
  std::array<VkWriteDescriptorSet, SpirvShaderTranslator::kConstantBufferCount + 2 * 2>
      write_descriptor_sets;
  uint32_t write_descriptor_set_count = 0;
  uint32_t write_descriptor_set_bits = 0;
  assert_not_zero(current_graphics_descriptor_set_values_up_to_date_ &
                  (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram));
  // Constant buffers.
  if (!(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants))) {
    // The set holds each buffer from offset 0 with the range the draw reads;
    // the offsets are dynamic, so draws whose constants share upload pages and
    // sizes share one set per frame.
    if (constants_descriptor_sets_frame_index_ != frame_current_) {
      constants_descriptor_sets_frame_.Clear();
      constants_descriptor_sets_frame_index_ = frame_current_;
      last_constants_descriptor_set_ = VK_NULL_HANDLE;
    }
    ConstantsDescriptorSetKey constants_key;
    for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
      constants_key.buffers[i] = current_constant_buffer_infos_[i].buffer;
      constants_key.ranges[i] = uint32_t(current_constant_buffer_infos_[i].range);
      current_constant_dynamic_offsets_[i] = uint32_t(current_constant_buffer_infos_[i].offset);
    }
    VkDescriptorSet constants_descriptor_set;
    VkDescriptorSet* frame_constants_set = nullptr;
    if (last_constants_descriptor_set_ != VK_NULL_HANDLE &&
        last_constants_descriptor_set_key_ == constants_key) {
      // Consecutive draws nearly always share buffers and sizes.
      constants_descriptor_set = last_constants_descriptor_set_;
      constants_set_last_ += draw_cost_.enabled;
    } else if ((frame_constants_set = constants_descriptor_sets_frame_.Find(constants_key))) {
      constants_descriptor_set = *frame_constants_set;
      constants_set_table_ += draw_cost_.enabled;
    } else {
      if (!constants_transient_descriptors_free_.empty()) {
        constants_descriptor_set = constants_transient_descriptors_free_.back();
        constants_transient_descriptors_free_.pop_back();
      } else {
        VkDescriptorPoolSize constants_descriptor_count;
        constants_descriptor_count.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        constants_descriptor_count.descriptorCount = SpirvShaderTranslator::kConstantBufferCount;
        constants_descriptor_set = transient_descriptor_allocator_uniform_buffer_dynamic_.Allocate(
            descriptor_set_layout_constants_, &constants_descriptor_count, 1);
        if (constants_descriptor_set == VK_NULL_HANDLE) {
          return false;
        }
      }
      constants_set_new_ += draw_cost_.enabled;
      constants_transient_descriptors_used_.emplace_back(frame_current_, constants_descriptor_set);
      constants_descriptor_sets_frame_.Insert(constants_key, constants_descriptor_set);
      // Consecutive bindings updated via a single VkWriteDescriptorSet must
      // have identical stage flags, but for the constants they vary.
      for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
        VkDescriptorBufferInfo& buffer_info = constants_descriptor_write_infos_[i];
        buffer_info.buffer = constants_key.buffers[i];
        buffer_info.offset = 0;
        buffer_info.range = constants_key.ranges[i];
        VkWriteDescriptorSet& write_constants = write_descriptor_sets[write_descriptor_set_count++];
        write_constants.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write_constants.pNext = nullptr;
        write_constants.dstSet = constants_descriptor_set;
        write_constants.dstBinding = i;
        write_constants.dstArrayElement = 0;
        write_constants.descriptorCount = 1;
        write_constants.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        write_constants.pImageInfo = nullptr;
        write_constants.pBufferInfo = &buffer_info;
        write_constants.pTexelBufferView = nullptr;
      }
    }
    last_constants_descriptor_set_key_ = constants_key;
    last_constants_descriptor_set_ = constants_descriptor_set;
    write_descriptor_set_bits |= UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants;
    current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetConstants] =
        constants_descriptor_set;
    // New offsets need a new bind even for the same set.
    if (!REXCVAR_GET(fh1_debug_keep_constant_binds) ||
        last_constants_bound_debug_ != constants_descriptor_set) {
      current_graphics_descriptor_sets_bound_up_to_date_ &=
          ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
      last_constants_bound_debug_ = constants_descriptor_set;
    }
  }
  DrawCostMark(kCostConstantsSet);
  // Vertex shader textures and samplers.
  if (write_vertex_textures) {
    VkWriteDescriptorSet* write_textures =
        write_descriptor_sets.data() + write_descriptor_set_count;
    uint32_t texture_descriptor_set_write_count = WriteTransientTextureBindings(
        true, texture_count_vertex, sampler_count_vertex,
        current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_vertex_ref(),
        descriptor_write_image_info_.data() + vertex_texture_image_info_offset,
        descriptor_write_image_info_.data() + vertex_sampler_image_info_offset, write_textures);
    if (!texture_descriptor_set_write_count) {
      return false;
    }
    write_descriptor_set_count += texture_descriptor_set_write_count;
    write_descriptor_set_bits |= UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex;
    current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
        write_textures[0].dstSet;
    last_texture_descriptor_sets_[0].set = write_textures[0].dstSet;
    last_texture_descriptor_sets_[0].frame = frame_current_;
  }
  // Pixel shader textures and samplers.
  if (write_pixel_textures) {
    VkWriteDescriptorSet* write_textures =
        write_descriptor_sets.data() + write_descriptor_set_count;
    uint32_t texture_descriptor_set_write_count = WriteTransientTextureBindings(
        false, texture_count_pixel, sampler_count_pixel,
        current_guest_graphics_pipeline_layout_->descriptor_set_layout_textures_pixel_ref(),
        descriptor_write_image_info_.data() + pixel_texture_image_info_offset,
        descriptor_write_image_info_.data() + pixel_sampler_image_info_offset, write_textures);
    if (!texture_descriptor_set_write_count) {
      return false;
    }
    write_descriptor_set_count += texture_descriptor_set_write_count;
    write_descriptor_set_bits |= UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
    current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
        write_textures[0].dstSet;
    last_texture_descriptor_sets_[1].set = write_textures[0].dstSet;
    last_texture_descriptor_sets_[1].frame = frame_current_;
  }
  DrawCostMark(kCostTextureSets);
  if (checkpoints_enabled_ && write_pixel_textures && texture_count_pixel) {
    std::string views;
    for (uint32_t i = 0; i < texture_count_pixel; ++i) {
      views += fmt::format(" t{}={:X}", (*textures_pixel)[i].fetch_constant,
                           uint64_t(descriptor_write_image_info_[pixel_texture_image_info_offset + i]
                                        .imageView));
    }
    NoteCheckpoint("pixel textures" + views);
  }
  // Write.
  if (write_descriptor_set_count) {
    dfn.vkUpdateDescriptorSets(device, write_descriptor_set_count, write_descriptor_sets.data(), 0,
                               nullptr);
  }
  // Only make valid if all descriptor sets have been allocated and written
  // successfully.
  current_graphics_descriptor_set_values_up_to_date_ |= write_descriptor_set_bits;

  DrawCostMark(kCostDescriptorUpdate);
  // Bind the new descriptor sets.
  uint32_t descriptor_sets_needed = (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetCount) - 1;
  if (!texture_count_vertex && !sampler_count_vertex && !bindless) {
    descriptor_sets_needed &= ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex);
  }
  if ((!texture_count_pixel && !sampler_count_pixel) || push_pixel_textures) {
    descriptor_sets_needed &= ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
  }
  uint32_t descriptor_sets_remaining =
      descriptor_sets_needed & ~current_graphics_descriptor_sets_bound_up_to_date_;
  uint32_t descriptor_set_index;
  while (rex::bit_scan_forward(descriptor_sets_remaining, &descriptor_set_index)) {
    uint32_t descriptor_set_mask_tzcnt =
        rex::tzcnt(~(descriptor_sets_remaining | ((UINT32_C(1) << descriptor_set_index) - 1)));
    // The constants set is the only one with dynamic offsets.
    const bool binds_constants =
        descriptor_set_index <= SpirvShaderTranslator::kDescriptorSetConstants &&
        descriptor_set_mask_tzcnt > SpirvShaderTranslator::kDescriptorSetConstants;
    deferred_command_buffer_.CmdVkBindDescriptorSets(
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        current_guest_graphics_pipeline_layout_->GetPipelineLayout(), descriptor_set_index,
        descriptor_set_mask_tzcnt - descriptor_set_index,
        current_graphics_descriptor_sets_ + descriptor_set_index,
        binds_constants ? SpirvShaderTranslator::kConstantBufferCount : 0,
        binds_constants ? current_constant_dynamic_offsets_ : nullptr);
    if (descriptor_set_mask_tzcnt >= 32) {
      break;
    }
    descriptor_sets_remaining &= ~((UINT32_C(1) << descriptor_set_mask_tzcnt) - 1);
  }
  current_graphics_descriptor_sets_bound_up_to_date_ |= descriptor_sets_needed;
  if (push_pixel_textures) {
    if (pixel_textures_push_needed) {
      deferred_command_buffer_.CmdVkPushTextureDescriptorSet(
          current_guest_graphics_pipeline_layout_->GetPipelineLayout(),
          SpirvShaderTranslator::kDescriptorSetTexturesPixel, texture_count_pixel,
          sampler_count_pixel, push_pixel_texture_infos, push_pixel_sampler_infos);
    }
    current_graphics_descriptor_sets_bound_up_to_date_ |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
  }
  if (!bindless) {
    section.vertex_shader = vertex_shader;
    section.pixel_shader = pixel_shader;
    section.layout = current_guest_graphics_pipeline_layout_;
    section.frame = frame_current_;
    section.texture_inputs_generation = texture_inputs_generation_;
    section.valid = true;
  }
  DrawCostMark(kCostDescriptorBinds);
  return true;
}

bool VulkanCommandProcessor::ReuseTextureDescriptorSet(bool is_pixel, uint32_t texture_count,
                                                       uint32_t sampler_count,
                                                       VkDescriptorSetLayout layout,
                                                       const VkDescriptorImageInfo* textures,
                                                       const VkDescriptorImageInfo* samplers) {
  const uint32_t set_index = is_pixel ? SpirvShaderTranslator::kDescriptorSetTexturesPixel
                                      : SpirvShaderTranslator::kDescriptorSetTexturesVertex;
  const uint32_t set_bit = UINT32_C(1) << set_index;
  LastTextureDescriptorSet& last = last_texture_descriptor_sets_[is_pixel ? 1 : 0];
  auto same = [](const VkDescriptorImageInfo& a, const VkDescriptorImageInfo& b) {
    return a.sampler == b.sampler && a.imageView == b.imageView && a.imageLayout == b.imageLayout;
  };
  bool reusable = last.set != VK_NULL_HANDLE && last.frame == frame_current_ &&
                  last.layout == layout && last.texture_count == texture_count &&
                  last.sampler_count == sampler_count;
  for (uint32_t i = 0; reusable && i < texture_count; ++i) {
    reusable = same(last.infos[i], textures[i]);
  }
  for (uint32_t i = 0; reusable && i < sampler_count; ++i) {
    reusable = same(last.infos[texture_count + i], samplers[i]);
  }
  if (reusable) {
    if (current_graphics_descriptor_sets_[set_index] != last.set) {
      current_graphics_descriptor_sets_[set_index] = last.set;
      current_graphics_descriptor_sets_bound_up_to_date_ &= ~set_bit;
    }
    current_graphics_descriptor_set_values_up_to_date_ |= set_bit;
    return true;
  }
  // The caller writes a new set and records it here.
  current_graphics_descriptor_set_values_up_to_date_ &= ~set_bit;
  last.set = VK_NULL_HANDLE;
  last.layout = layout;
  last.texture_count = texture_count;
  last.sampler_count = sampler_count;
  last.infos.assign(textures, textures + texture_count);
  last.infos.insert(last.infos.end(), samplers, samplers + sampler_count);
  return false;
}

uint32_t VulkanCommandProcessor::WriteTransientTextureBindings(
    bool is_vertex, uint32_t texture_count, uint32_t sampler_count,
    VkDescriptorSetLayout descriptor_set_layout, const VkDescriptorImageInfo* texture_image_info,
    const VkDescriptorImageInfo* sampler_image_info,
    VkWriteDescriptorSet* descriptor_set_writes_out) {
  assert_true(frame_open_);
  if (!texture_count && !sampler_count) {
    return 0;
  }
  TextureDescriptorSetLayoutKey texture_descriptor_set_layout_key;
  texture_descriptor_set_layout_key.texture_count = texture_count;
  texture_descriptor_set_layout_key.sampler_count = sampler_count;
  texture_descriptor_set_layout_key.is_vertex = uint32_t(is_vertex);
  VkDescriptorSet texture_descriptor_set;
  auto textures_free_it =
      texture_transient_descriptor_sets_free_.find(texture_descriptor_set_layout_key);
  if (textures_free_it != texture_transient_descriptor_sets_free_.end() &&
      !textures_free_it->second.empty()) {
    texture_descriptor_set = textures_free_it->second.back();
    textures_free_it->second.pop_back();
  } else {
    std::array<VkDescriptorPoolSize, 2> texture_descriptor_counts;
    uint32_t texture_descriptor_counts_count = 0;
    if (texture_count) {
      VkDescriptorPoolSize& texture_descriptor_count =
          texture_descriptor_counts[texture_descriptor_counts_count++];
      texture_descriptor_count.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      texture_descriptor_count.descriptorCount = texture_count;
    }
    if (sampler_count) {
      VkDescriptorPoolSize& texture_descriptor_count =
          texture_descriptor_counts[texture_descriptor_counts_count++];
      texture_descriptor_count.type = VK_DESCRIPTOR_TYPE_SAMPLER;
      texture_descriptor_count.descriptorCount = sampler_count;
    }
    assert_not_zero(texture_descriptor_counts_count);
    texture_descriptor_set = transient_descriptor_allocator_textures_.Allocate(
        descriptor_set_layout, texture_descriptor_counts.data(), texture_descriptor_counts_count);
    if (texture_descriptor_set == VK_NULL_HANDLE) {
      return 0;
    }
  }
  UsedTextureTransientDescriptorSet& used_texture_descriptor_set =
      texture_transient_descriptor_sets_used_.emplace_back();
  used_texture_descriptor_set.frame = frame_current_;
  used_texture_descriptor_set.layout = texture_descriptor_set_layout_key;
  used_texture_descriptor_set.set = texture_descriptor_set;
  uint32_t descriptor_set_write_count = 0;
  if (texture_count) {
    VkWriteDescriptorSet& descriptor_set_write =
        descriptor_set_writes_out[descriptor_set_write_count++];
    descriptor_set_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_set_write.pNext = nullptr;
    descriptor_set_write.dstSet = texture_descriptor_set;
    descriptor_set_write.dstBinding = 0;
    descriptor_set_write.dstArrayElement = 0;
    descriptor_set_write.descriptorCount = texture_count;
    descriptor_set_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptor_set_write.pImageInfo = texture_image_info;
    descriptor_set_write.pBufferInfo = nullptr;
    descriptor_set_write.pTexelBufferView = nullptr;
  }
  if (sampler_count) {
    VkWriteDescriptorSet& descriptor_set_write =
        descriptor_set_writes_out[descriptor_set_write_count++];
    descriptor_set_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_set_write.pNext = nullptr;
    descriptor_set_write.dstSet = texture_descriptor_set;
    descriptor_set_write.dstBinding = texture_count;
    descriptor_set_write.dstArrayElement = 0;
    descriptor_set_write.descriptorCount = sampler_count;
    descriptor_set_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descriptor_set_write.pImageInfo = sampler_image_info;
    descriptor_set_write.pBufferInfo = nullptr;
    descriptor_set_write.pTexelBufferView = nullptr;
  }
  assert_not_zero(descriptor_set_write_count);
  return descriptor_set_write_count;
}

}  // namespace rex::graphics::vulkan
