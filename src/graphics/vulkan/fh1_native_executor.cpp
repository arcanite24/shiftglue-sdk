#include <rex/graphics/vulkan/fh1_native_executor.h>

#include <algorithm>
#include <unordered_set>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/graphics/flags.h>
#include <rex/graphics/register_file.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/util/draw.h>
#include <rex/graphics/vulkan/command_processor.h>
#include <rex/graphics/vulkan/shared_memory.h>
#include <rex/graphics/vulkan/shader_override_files.h>
#include <rex/graphics/vulkan/texture_cache.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/memory.h>
#include <rex/perf/counter.h>
#include <rex/thread.h>
#include <rex/system/fh1_occlusion_grid.h>
#include <rex/system/thread_state.h>
#include <rex/ui/vulkan/util.h>


REXCVAR_DEFINE_STRING(vulkan_shader_discovery_dir, "", "GPU/Vulkan",
                      "Local output directory for one frame's translated shaders, draws.jsonl "
                      "(including sampled texture bindings) and ordered resolves.jsonl")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(vulkan_shader_discovery_frame, 0, "GPU/Vulkan",
                     "Swap count to discover shaders on (0 disables discovery)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_BOOL(fh1_scaled_msaa_single_sample, false, "GPU",
                    "Above 1x resolution scale, keep the guest's 2x and 4x MSAA surfaces as "
                    "single-sampled images (Vulkan): every guest sample of a pixel is its one "
                    "host sample. Much less GPU work at 3x and 4x; edges lose their MSAA")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_BOOL(fh1_surface_rows_on_demand, true, "GPU",
                    "Size each FH1 surface image to the rows its uses claim and grow it when a "
                    "claim reaches further, instead of the whole EDRAM addressing period "
                    "(NEXT_LEVEL_RESEARCH.md NL-3.5)");
REXCVAR_DEFINE_BOOL(fh1_msaa_2x, false, "GPU",
                    "Store FH1's 4x MSAA surfaces with 2 host samples (its top and bottom "
                    "sample pairs each in one): smoother edges than fh1_msaa_single_sample "
                    "for about half the cost of 4x (Vulkan FH1 native executor)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_specialize_edram_passes, true, "GPU",
                    "Vulkan FH1 resolves and EDRAM transfers use pipelines specialized for "
                    "each kind (formats, MSAA, pitches); GPUs otherwise run every kind's code "
                    "per pixel");
REXCVAR_DEFINE_BOOL(fh1_async_specialized_passes, true, "GPU",
                    "With fh1_specialize_edram_passes, build each specialized pipeline on a "
                    "worker and use the generic one until it is ready, instead of stopping the "
                    "GPU commands thread for it (tens of milliseconds a pipeline on a cold "
                    "driver cache)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_msaa_single_sample, true, "GPU",
                    "Keep the guest's 2x and 4x MSAA surfaces as single-sampled images at any "
                    "resolution scale (Vulkan): at 1x the game renders without MSAA - harder "
                    "edges - for much less GPU work, the cheaper choice for phones")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_native_stencil_export, true, "GPU",
                    "Transfer depth and stencil into a depth surface in one pass where the "
                    "device exports stencil from shaders (FH1 native executor, Vulkan), "
                    "instead of a pass per stencil bit")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_trace_resolve_cpu_accesses, false, "GPU",
                    "Diagnostics: after each resolve, watch the resolved range and log guest CPU "
                    "reads and writes of it (thread and link register), to find the resolves "
                    "the CPU reads (FH1 native executor, Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(fh1_native_stats_frames, 600, "GPU",
                     "Frames between the FH1 native executor's periodic stats and GPU profile "
                     "logs (Vulkan); shorter windows separate heavy stretches of play")
    .range(1, 100000);
REXCVAR_DEFINE_BOOL(fh1_shared_depth_alias, true, "GPU",
                    "Share the base-0 half-pitch 4x depth image when draw inputs allow it")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_hud_pass, "fh1", "GPU",
                      "How the HUD pass is recognised, for the pre-HUD scene copy (temporal "
                      "upscalers, frame generation, scene-only post): fh1 (a "
                      "2_10_10_10_AS_10_10_10_10 target over the scene's 2_10_10_10 front "
                      "buffer) or fm3 (an 8_8_8_8 target at the base of the float "
                      "2_10_10_10 scene, after it)")
    .allowed({"fh1", "fm3"})
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_DOUBLE(fh1_hud_unblend_opaque, 0.9, "GPU",
                      "fh1_hud_pass fm3: the HUD coverage from which the scene under the HUD is "
                      "not recovered from the 8-bit layer but filled from nearby pixels")
    .range(0.05, 1.0)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_hud_scene_pixel_shader, "", "GPU",
                      "fh1_hud_pass fm3: the guest pixel shader (16 hex digits) of the draw that "
                      "puts the scene under the already drawn HUD; the HUD layer is copied just "
                      "before it, and the swap takes the HUD off the frame with it")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_surface_format_list, true, "GPU",
                    "Chain VkImageFormatListCreateInfo onto mutable color render targets so "
                    "RADV DCC and Adreno UBWC stay active when a uint alias view is needed")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_uniform_stencil_fast_clear, true, "GPU",
                    "On GPUs without shader stencil export, replace 8 per-bit stencil transfer "
                    "passes with one vkCmdClearAttachments when the source surface holds a "
                    "known uniform stencil value")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_visibility_census, 0, "GPU",
                     "Diagnostics: every N frames, an occlusion query around each draw, logging "
                     "by rendering how many draws pass no samples (FH1 native executor, Vulkan); "
                     "0 off")
    .range(0, 100000)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_visibility_census_no_depth, false, "GPU",
                    "Diagnostics: census frames of fh1_visibility_census draw without the depth "
                    "test, so the draws that pass no samples are the ones off screen")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_visibility_oracle_skip, false, "GPU",
                    "Diagnostics (renders wrong): with fh1_visibility_census, drop each draw "
                    "outside census frames that passed no samples at its last census, before "
                    "its derivation, for the ceiling of culling hidden draws");
REXCVAR_DEFINE_BOOL(fh1_visibility_oracle_late_only, false, "GPU",
                    "Diagnostics: fh1_visibility_oracle_skip drops only draws with late depth "
                    "(the pixel shader kills or writes depth, or alpha decides coverage)");
REXCVAR_DEFINE_BOOL(fh1_fold_clears, true, "GPU",
                    "Record EDRAM clears inside the next draw rendering on the surface (or as "
                    "its load op) instead of in a rendering of their own: on tiled GPUs each "
                    "rendering costs a pass over the tiles (FH1 native executor, Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_debug_rendering_split_draws, 0, "GPU",
                     "Diagnostics: end the draw rendering every N draws (0: never), to measure "
                     "the cost of a rendering on the GPU. Same image, more renderings")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_resolve_to_textures, true, "GPU",
                    "Write a 32bpp color resolve also straight into each current texture of "
                    "its format and layout over the destination, through the texture's "
                    "raw-bits view, so the texture stays current instead of reloading the "
                    "whole range (FH1 native executor, Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_debug_skip_stencil_transfers, false, "GPU",
                    "Diagnostics: transfer depth without its stencil bit passes on devices "
                    "without stencil export (wrong stencil), to bound what they cost")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_debug_skip_transfers, "", "GPU",
                      "Diagnostics: skip transfers between these surfaces, as "
                      "<source>=<destination> descriptions (wrong image if they are needed)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DECLARE(bool, fh1_texture_reload_probe);
REXCVAR_DEFINE_BOOL(fh1_readback_small_float_resolves, true, "GPU",
                    "Read completed 32_FLOAT resolves of 4 KB or less back to guest RAM for "
                    "the title's CPU auto exposure")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_readback_resolve_sizes, "", "GPU",
                      "Color resolves of these sizes, as <width>x<height>[,...], are read back "
                      "to guest RAM before the next CPU-visible fence: images the title's CPU "
                      "code reads right after rendering them (FM3's road strips, 32x512)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_readback_enclosing_sizes, "", "GPU",
                      "Color resolves of these sizes (<width>x<height>[,...]) are read back, "
                      "and so are later resolves into their range: images the title builds "
                      "from strips and regions resolved into tile positions inside them, then "
                      "reads on the CPU (FM3's car liveries, 2048x2048 and 1024x1024)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_readback_enclosing_frames, 600, "GPU",
                     "fh1_readback_enclosing_sizes: drop a declared range after this many "
                     "frames without a resolve into it")
    .range(1, 1000000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_readback_resolve_quiet_frames, 0, "GPU",
                     "fh1_readback_resolve_sizes: read a resolve back only if nothing was "
                     "resolved to its address in this many frames before (0: always). Each "
                     "readback waits for the GPU at the next fence; FM3's CPU reads its road "
                     "strips at a track load, not when the race renders them again")
    .range(0, 1000000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_debug_resolve_textures_only, false, "GPU",
                    "Diagnostics (renders wrong where guest memory is read): a resolve with a "
                    "current texture over its destination writes that texture only, not the "
                    "guest memory copy, for the cost of the memory writes (MR-6). Resolves "
                    "of 4 KB or less, which the CPU reads, keep writing memory")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_resolve_two_textures, true, "GPU",
                    "Resolves write up to two textures over their destination directly (such as "
                    "a depth texture and an 8_8_8_8 one reading the same words), not one")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_coarse_shading, "", "GPU",
                      "Draw renderings shaded once per block of pixels where the device has "
                      "VK_KHR_fragment_shading_rate (vulkan_fragment_shading_rate), as "
                      "comma-separated rendering=WxH entries, the rendering named as in the GPU "
                      "profile (such as 0/16/1x/d1+720/16/1x/c0=2x2)");
REXCVAR_DEFINE_INT32(fh1_debug_attachment_ops, 0, "GPU",
                     "Diagnostics: draw renderings drop attachment loads (1), stores of "
                     "MSAA attachments (2) or depth stores (4); wrong image, bounds what "
                     "load and store ops could save on a tiled GPU")
    .range(0, 7)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(fh1_debug_raster_percent, 100, "GPU",
                     "Diagnostics (RS-0.3): draws into surfaces whose pitch is listed in "
                     "fh1_debug_raster_pitches rasterize only this percentage of their "
                     "viewport and scissor, in the top-left corner (wrong image), to measure "
                     "what rendering below 1x would save")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_debug_raster_pitches, "16", "GPU",
                      "Diagnostics: comma-separated surface pitches in 32bpp tiles, as in the GPU "
                      "profile's rendering names, that fh1_debug_raster_percent shrinks")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(fh1_debug_skip_clears, false, "GPU",
                    "Diagnostics: skip every EDRAM clear (wrong image), to bound what clears "
                    "cost")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(fh1_debug_skip_renderings, "", "GPU",
                      "Diagnostics (MR-0): comma-separated exact draw-rendering labels from "
                      "fh1_native_gpu_profile for fh1_debug_skip_rendering_draws; empty selects "
                      "nothing. State, clears, resolves, queries and fences still run")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_debug_skip_rendering_draws, false, "GPU",
                    "Diagnostics (renders wrong): suppress draw commands for the renderings "
                    "selected by fh1_debug_skip_renderings, to measure their marginal GPU cost")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_UINT64(fh1_debug_skip_pixel_shader, 0, "GPU",
                     "Diagnostics: restrict fh1_debug_skip_rendering_draws to this decimal "
                     "guest pixel-shader hash (0: any shader), to separate post work from HUD "
                     "draws sharing the same attachments")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_debug_skip_resolve_dispatches, false, "GPU",
                    "Diagnostics: keep every resolve's barriers but not its compute dispatch "
                    "(wrong image), to bound what the resolve shaders cost (Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(fh1_debug_skip_resolve_classes, 0, "GPU",
                     "Diagnostics (FR-1): skip the compute dispatch of resolves whose class "
                     "bit is set (class = 1 multisampled source | 2 depth | 4 writes a current "
                     "texture | 8 spans the surface's width; bit n is class n), and count "
                     "resolved pixels per class")
    .range(0, 0xffff)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#if REX_HAS_D3D12
REXCVAR_DECLARE(std::string, fh1_resolve_dump_dir);
REXCVAR_DECLARE(int32_t, fh1_resolve_dump_frame);
#else
REXCVAR_DEFINE_INT32(fh1_resolve_dump_frame, 0, "GPU",
                     "Diagnostics: with fh1_resolve_dump_dir, dump only the resolves of this "
                     "frame (swap count; 0 dumps every frame)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(fh1_resolve_dump_dir, "", "GPU",
                      "Diagnostics: write every resolve's output bytes to this directory, "
                      "waiting for the GPU after each")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
#endif

namespace rex::graphics::vulkan {

namespace shaders {
#include "../shaders/vulkan_spirv/fh1_native_resolve_memory_color_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_memory_color_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_memory_depth_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_memory_depth_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_memory_uint_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_memory_uint_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_image_color_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_image_color_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_image_depth_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_image_depth_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_image_uint_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_resolve_image_uint_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_dms_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_dms_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_dms_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_dms_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_dms_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_color_dms_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_dms_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_dms_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_dms_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_dms_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_dms_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_uint_dms_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_words_color_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_words_color_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_words_depth_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_words_depth_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_words_uint_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_words_uint_ms_cs.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_from_words_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_dms_from_words_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_from_words_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_stencil_dms_from_words_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_dms_from_color_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_dms_from_color_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_dms_from_depth_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_dms_from_depth_ms_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_dms_from_uint_ps.h"
#include "../shaders/vulkan_spirv/fh1_native_transfer_depth_stencil_dms_from_uint_ms_ps.h"
#include "../shaders/vulkan_spirv/fullscreen_cw_vs.h"
}  // namespace shaders

namespace {

// Binding indices of the SPIR-V (compile-fh1-native.sh: t<n> is 16 + n, u<n>
// is 32 + n).
constexpr uint32_t kBindingSource = 16;
constexpr uint32_t kBindingStencil = 17;
constexpr uint32_t kBindingMemory = 32;
constexpr uint32_t kBindingImage = 33;
constexpr uint32_t kBindingImage2 = 34;
constexpr uint32_t kComputeConstantCount = 8;
constexpr uint32_t kTransferConstantCount = 3;

struct SpirvShader {
  const uint32_t* code;
  size_t size;
};
#define FH1_SPIRV(name) SpirvShader{shaders::name, sizeof(shaders::name)}

// [dest kind: color, depth, stencil bit, uint][dest msaa]
// [source kind: color, depth, uint][source msaa]
const SpirvShader kTransferShaders[4][2][3][2] = {
    {{{FH1_SPIRV(fh1_native_transfer_color_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_color_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_color_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_color_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_color_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_color_from_uint_ms_ps)}},
     {{FH1_SPIRV(fh1_native_transfer_color_dms_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_color_dms_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_color_dms_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_color_dms_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_color_dms_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_color_dms_from_uint_ms_ps)}}},
    {{{FH1_SPIRV(fh1_native_transfer_depth_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_depth_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_depth_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_depth_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_depth_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_depth_from_uint_ms_ps)}},
     {{FH1_SPIRV(fh1_native_transfer_depth_dms_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_depth_dms_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_depth_dms_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_depth_dms_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_depth_dms_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_depth_dms_from_uint_ms_ps)}}},
    {{{FH1_SPIRV(fh1_native_transfer_stencil_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_stencil_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_stencil_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_stencil_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_stencil_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_stencil_from_uint_ms_ps)}},
     {{FH1_SPIRV(fh1_native_transfer_stencil_dms_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_stencil_dms_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_stencil_dms_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_stencil_dms_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_stencil_dms_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_stencil_dms_from_uint_ms_ps)}}},
    {{{FH1_SPIRV(fh1_native_transfer_uint_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_uint_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_uint_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_uint_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_uint_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_uint_from_uint_ms_ps)}},
     {{FH1_SPIRV(fh1_native_transfer_uint_dms_from_color_ps),
       FH1_SPIRV(fh1_native_transfer_uint_dms_from_color_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_uint_dms_from_depth_ps),
       FH1_SPIRV(fh1_native_transfer_uint_dms_from_depth_ms_ps)},
      {FH1_SPIRV(fh1_native_transfer_uint_dms_from_uint_ps),
       FH1_SPIRV(fh1_native_transfer_uint_dms_from_uint_ms_ps)}}},
};
// [depth, stencil bit][dest msaa]
const SpirvShader kFromWordsShaders[2][2] = {
    {FH1_SPIRV(fh1_native_transfer_depth_from_words_ps),
     FH1_SPIRV(fh1_native_transfer_depth_dms_from_words_ps)},
    {FH1_SPIRV(fh1_native_transfer_stencil_from_words_ps),
     FH1_SPIRV(fh1_native_transfer_stencil_dms_from_words_ps)},
};
// Depth and stencil at once with stencil export, straight from the source:
// [dest msaa][source kind][source msaa].
const SpirvShader kTransferDepthStencilShaders[2][3][2] = {
    {
     {FH1_SPIRV(fh1_native_transfer_depth_stencil_from_color_ps),
      FH1_SPIRV(fh1_native_transfer_depth_stencil_from_color_ms_ps)},
     {FH1_SPIRV(fh1_native_transfer_depth_stencil_from_depth_ps),
      FH1_SPIRV(fh1_native_transfer_depth_stencil_from_depth_ms_ps)},
     {FH1_SPIRV(fh1_native_transfer_depth_stencil_from_uint_ps),
      FH1_SPIRV(fh1_native_transfer_depth_stencil_from_uint_ms_ps)}},
    {
     {FH1_SPIRV(fh1_native_transfer_depth_stencil_dms_from_color_ps),
      FH1_SPIRV(fh1_native_transfer_depth_stencil_dms_from_color_ms_ps)},
     {FH1_SPIRV(fh1_native_transfer_depth_stencil_dms_from_depth_ps),
      FH1_SPIRV(fh1_native_transfer_depth_stencil_dms_from_depth_ms_ps)},
     {FH1_SPIRV(fh1_native_transfer_depth_stencil_dms_from_uint_ps),
      FH1_SPIRV(fh1_native_transfer_depth_stencil_dms_from_uint_ms_ps)}},
};
// [resolve, words][source kind][msaa]
const SpirvShader kComputeShaders[2][3][2] = {
    {{FH1_SPIRV(fh1_native_resolve_memory_color_cs),
      FH1_SPIRV(fh1_native_resolve_memory_color_ms_cs)},
     {FH1_SPIRV(fh1_native_resolve_memory_depth_cs),
      FH1_SPIRV(fh1_native_resolve_memory_depth_ms_cs)},
     {FH1_SPIRV(fh1_native_resolve_memory_uint_cs),
      FH1_SPIRV(fh1_native_resolve_memory_uint_ms_cs)}},
    {{FH1_SPIRV(fh1_native_transfer_words_color_cs),
      FH1_SPIRV(fh1_native_transfer_words_color_ms_cs)},
     {FH1_SPIRV(fh1_native_transfer_words_depth_cs),
      FH1_SPIRV(fh1_native_transfer_words_depth_ms_cs)},
     {FH1_SPIRV(fh1_native_transfer_words_uint_cs),
      FH1_SPIRV(fh1_native_transfer_words_uint_ms_cs)}},
};
// [source kind][msaa]: resolves also written into a texture.
const SpirvShader kImageShaders[3][2] = {
    {FH1_SPIRV(fh1_native_resolve_image_color_cs),
     FH1_SPIRV(fh1_native_resolve_image_color_ms_cs)},
    {FH1_SPIRV(fh1_native_resolve_image_depth_cs),
     FH1_SPIRV(fh1_native_resolve_image_depth_ms_cs)},
    {FH1_SPIRV(fh1_native_resolve_image_uint_cs),
     FH1_SPIRV(fh1_native_resolve_image_uint_ms_cs)},
};
#undef FH1_SPIRV

// Formats whose guest EDRAM words are the host channel bits (16-bit or 32-bit
// float channels besides 32_FLOAT): read and transferred through UINT views.
VkFormat ColorUintFormat(xenos::ColorRenderTargetFormat format) {
  switch (format) {
    case xenos::ColorRenderTargetFormat::k_16_16:
    case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      return VK_FORMAT_R16G16_UINT;
    case xenos::ColorRenderTargetFormat::k_16_16_16_16:
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      return VK_FORMAT_R16G16B16A16_UINT;
    case xenos::ColorRenderTargetFormat::k_32_32_FLOAT:
      return VK_FORMAT_R32G32_UINT;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

// Source variant of a surface: 0 color, 1 depth and stencil, 2 raw color bits.
uint32_t SourceKind(bool is_depth, uint32_t format) {
  if (is_depth) return 1;
  return ColorUintFormat(xenos::ColorRenderTargetFormat(format)) != VK_FORMAT_UNDEFINED ? 2 : 0;
}

uint32_t PackLayout(uint32_t base, uint32_t pitch, uint32_t msaa, bool is_64bpp, bool is_depth,
                    uint32_t format) {
  return (base & 0x7FF) | ((pitch & 0xFF) << 11) | ((msaa & 3) << 19) |
         (uint32_t(is_64bpp) << 21) | (uint32_t(is_depth) << 22) | ((format & 0xF) << 23);
}

// IEEE half to float, for 16-bit float clear values.
float HalfToFloat(uint16_t half) {
  const uint32_t sign = uint32_t(half & 0x8000) << 16;
  uint32_t exponent = (half >> 10) & 0x1F;
  uint32_t mantissa = half & 0x3FF;
  uint32_t bits;
  if (!exponent) {
    if (!mantissa) {
      bits = sign;
    } else {
      exponent = 113;
      while (!(mantissa & 0x400)) {
        mantissa <<= 1;
        --exponent;
      }
      bits = sign | (exponent << 23) | ((mantissa & 0x3FF) << 13);
    }
  } else if (exponent == 0x1F) {
    bits = sign | 0x7F800000 | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

constexpr VkPipelineStageFlags kColorAttachmentStage =
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkAccessFlags kColorAttachmentAccess =
    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
constexpr VkPipelineStageFlags kDepthAttachmentStage =
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
constexpr VkAccessFlags kDepthAttachmentAccess =
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

}  // namespace

Fh1NativeExecutor::Fh1NativeExecutor(VulkanCommandProcessor& command_processor,
                                     const RegisterFile& register_file, memory::Memory& memory)
    : command_processor_(command_processor),
      register_file_(register_file),
      memory_(memory),
      draw_extent_estimator_(register_file, memory),
      depth_overwrite_(register_file, memory) {}

Fh1NativeExecutor::~Fh1NativeExecutor() { Shutdown(); }

bool Fh1NativeExecutor::Initialize(const Fh1VulkanExecutorConfig& config) {
  config_ = config;
  if (!config_.memory || !config_.textures || !config_.render_targets) return false;
  async_specialize_ = REXCVAR_GET(fh1_async_specialized_passes);
  scale_ = config_.textures->draw_resolution_scale_x();
  untile_height_ = config_.untile_height;
  UpdateCoarseShading();
  single_sample_msaa_ = (scale_ >= 2 && REXCVAR_GET(fh1_scaled_msaa_single_sample)) ||
                        REXCVAR_GET(fh1_msaa_single_sample);
  stencil_export_ = REXCVAR_GET(fh1_native_stencil_export) &&
                    command_processor_.GetVulkanDevice()->extensions().ext_EXT_shader_stencil_export;
  two_sample_msaa_ =
      !single_sample_msaa_ && REXCVAR_GET(fh1_msaa_2x) && config_.msaa_2x_supported;
  if (single_sample_msaa_) {
    REXGPU_INFO("FH1 native executor (Vulkan): MSAA surfaces single-sampled at {}x", scale_);
  } else if (two_sample_msaa_) {
    REXGPU_INFO("FH1 native executor (Vulkan): 4x MSAA surfaces with 2 host samples");
  }
  if (config_.textures->draw_resolution_scale_y() != scale_ || scale_ > 4) {
    REXGPU_WARN("FH1 native executor (Vulkan): resolution scale {}x{} is not supported",
                config_.textures->draw_resolution_scale_x(),
                config_.textures->draw_resolution_scale_y());
    return false;
  }
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  if (!vulkan_device->properties().dynamicRendering) {
    REXGPU_WARN("FH1 native executor (Vulkan): dynamic rendering is required");
    return false;
  }
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  if (REXCVAR_GET(fh1_native_gpu_profile)) {
    VkQueryPoolCreateInfo query_pool_info = {};
    query_pool_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_pool_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_pool_info.queryCount = kGpuProfileSlots * kGpuProfileQueries;
    if (dfn.vkCreateQueryPool(device, &query_pool_info, nullptr, &gpu_query_pool_) !=
        VK_SUCCESS) {
      gpu_query_pool_ = VK_NULL_HANDLE;
      REXGPU_WARN("FH1 native executor (Vulkan): no timestamp query pool for the GPU profile");
    }
  }
  if (REXCVAR_GET(fh1_visibility_census) > 0) {
    VkQueryPoolCreateInfo query_pool_info = {};
    query_pool_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_pool_info.queryType = VK_QUERY_TYPE_OCCLUSION;
    query_pool_info.queryCount = kVisQueries;
    if (dfn.vkCreateQueryPool(device, &query_pool_info, nullptr, &vis_query_pool_) !=
        VK_SUCCESS) {
      vis_query_pool_ = VK_NULL_HANDLE;
      REXGPU_WARN("FH1 native executor (Vulkan): no occlusion query pool for the census");
    }
  }

  auto create_set_layout = [&](const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
                               VkDescriptorSetLayout& layout_out) {
    VkDescriptorSetLayoutCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = count;
    info.pBindings = bindings;
    return dfn.vkCreateDescriptorSetLayout(device, &info, nullptr, &layout_out) == VK_SUCCESS;
  };
  VkDescriptorSetLayoutBinding bindings[3] = {};
  bindings[0] = {kBindingSource, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[1] = {kBindingStencil, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[2] = {kBindingMemory, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  if (!create_set_layout(bindings, 3, compute_set_layout_)) return false;
  bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  if (!create_set_layout(bindings, 2, transfer_set_layout_)) return false;
  bindings[0] = {kBindingSource, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  if (!create_set_layout(bindings, 1, words_set_layout_)) return false;
  bindings[0] = {kBindingSource, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[1] = {kBindingStencil, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  const VkDescriptorSetLayoutBinding image_bindings[5] = {
      {kBindingSource, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {kBindingStencil, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {kBindingMemory, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {kBindingImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {kBindingImage2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr}};
  if (!create_set_layout(image_bindings, 5, image_set_layout_)) return false;

  auto create_pipeline_layout = [&](VkDescriptorSetLayout set_layout, VkShaderStageFlags stage,
                                    uint32_t constant_count, VkPipelineLayout& layout_out) {
    VkPushConstantRange range = {stage, 0, uint32_t(constant_count * sizeof(uint32_t))};
    VkPipelineLayoutCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &set_layout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    return dfn.vkCreatePipelineLayout(device, &info, nullptr, &layout_out) == VK_SUCCESS;
  };
  if (!create_pipeline_layout(compute_set_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                              kComputeConstantCount, compute_pipeline_layout_) ||
      !create_pipeline_layout(transfer_set_layout_, VK_SHADER_STAGE_FRAGMENT_BIT,
                              kTransferConstantCount, transfer_pipeline_layout_) ||
      !create_pipeline_layout(words_set_layout_, VK_SHADER_STAGE_FRAGMENT_BIT,
                              kTransferConstantCount, words_pipeline_layout_) ||
      !create_pipeline_layout(image_set_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                              kComputeConstantCount + 3, image_pipeline_layout_)) {
    return false;
  }
  tiles_.Reset();
  RefreshReadbackTargetsConfigured();
  initialized_ = true;
#if !defined(__ANDROID__)
  const auto& properties = command_processor_.GetVulkanDevice()->properties();
  command_processor_.frame_inspector()->SetCapabilities(
      {bool(properties.fillModeNonSolid), bool(properties.independentBlend), true});
#endif
  REXGPU_INFO("FH1 native executor enabled: native (Vulkan)");
  return true;
}

void Fh1NativeExecutor::Shutdown() {
  if (gpu_query_pool_ != VK_NULL_HANDLE) {
    const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
    vulkan_device->functions().vkDestroyQueryPool(vulkan_device->device(), gpu_query_pool_,
                                                  nullptr);
    gpu_query_pool_ = VK_NULL_HANDLE;
  }
  if (vis_query_pool_ != VK_NULL_HANDLE) {
    const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
    vulkan_device->functions().vkDestroyQueryPool(vulkan_device->device(), vis_query_pool_,
                                                  nullptr);
    vis_query_pool_ = VK_NULL_HANDLE;
  }
  if (initialized_) LogStats(frame_);
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  if (!vulkan_device) return;
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (initialized_ || !surfaces_.empty()) {
    command_processor_.Fh1AwaitAllQueueOperations();
  }
  initialized_ = false;
  DestroyInspector();
  StopSpecializeThread();
  ReleaseRetiredImages(true);
  for (auto& [packed, surface] : surfaces_) DestroySurface(surface);
  surfaces_.clear();
  DestroyHudSnapshot();
  DestroyHudUnblendPipeline();
  DestroyHudTransmittance();
  DestroyCamera();
  DestroyOcclusion();
  for (auto& [key, pipeline] : transfer_pipelines_) dfn.vkDestroyPipeline(device, pipeline, nullptr);
  transfer_pipelines_.clear();
  specialized_transfer_pipelines_ = 0;
  for (auto& by_words : compute_pipelines_) {
    for (auto& by_kind : by_words) {
      for (VkPipeline& pipeline : by_kind) {
        if (pipeline) dfn.vkDestroyPipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
  }
  for (auto& [code, module] : shader_modules_) dfn.vkDestroyShaderModule(device, module, nullptr);
  shader_modules_.clear();
  for (auto& pools : descriptor_pools_) {
    for (VkDescriptorPool pool : pools) dfn.vkDestroyDescriptorPool(device, pool, nullptr);
    pools.clear();
  }
  auto destroy_buffer = [&](VkBuffer& buffer, VkDeviceMemory& memory) {
    if (buffer) dfn.vkDestroyBuffer(device, buffer, nullptr);
    if (memory) dfn.vkFreeMemory(device, memory, nullptr);
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
  };
  destroy_buffer(transfer_words_, transfer_words_memory_);
  transfer_words_size_ = 0;
  for (auto& [buffer, memory] : retired_buffers_) destroy_buffer(buffer, memory);
  retired_buffers_.clear();
  pending_readbacks_.clear();
  destroy_buffer(readback_buffer_, readback_memory_);
  deferred_readbacks_.clear();
  destroy_buffer(deferred_readback_buffer_, deferred_readback_memory_);
  deferred_readback_mapped_ = nullptr;
  deferred_readback_next_ = 0;
  readback_mapped_ = nullptr;
  readback_size_ = 0;
  readback_used_ = 0;
  for (auto& by_kind : image_pipelines_) {
    for (VkPipeline& pipeline : by_kind) {
      if (pipeline) dfn.vkDestroyPipeline(device, pipeline, nullptr);
      pipeline = VK_NULL_HANDLE;
    }
  }
  for (auto& [key, pipeline] : specialized_resolve_pipelines_) {
    if (pipeline) dfn.vkDestroyPipeline(device, pipeline, nullptr);
  }
  specialized_resolve_pipelines_.clear();
  for (VkPipelineLayout* layout : {&compute_pipeline_layout_, &transfer_pipeline_layout_,
                                   &words_pipeline_layout_, &image_pipeline_layout_}) {
    if (*layout) dfn.vkDestroyPipelineLayout(device, *layout, nullptr);
    *layout = VK_NULL_HANDLE;
  }
  for (VkDescriptorSetLayout* layout :
       {&compute_set_layout_, &transfer_set_layout_, &words_set_layout_, &image_set_layout_}) {
    if (*layout) dfn.vkDestroyDescriptorSetLayout(device, *layout, nullptr);
    *layout = VK_NULL_HANDLE;
  }
}

void Fh1NativeExecutor::DestroySurface(Surface& surface) {
  for (SurfaceFront& front : surface_front_) {
    front = SurfaceFront();
  }
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  for (VkImageView view : {surface.view, surface.uint_view, surface.sampled_view,
                           surface.stencil_view}) {
    if (view && view != surface.view && view != surface.uint_view) {
      dfn.vkDestroyImageView(device, view, nullptr);
    }
  }
  if (surface.view) dfn.vkDestroyImageView(device, surface.view, nullptr);
  if (surface.uint_view) dfn.vkDestroyImageView(device, surface.uint_view, nullptr);
  if (surface.image) dfn.vkDestroyImage(device, surface.image, nullptr);
  if (surface.memory) dfn.vkFreeMemory(device, surface.memory, nullptr);
  if (!surface.pending_clears.empty()) --pending_clear_surfaces_;
  surface_bytes_ -= surface.bytes;
  surface = Surface();
}

Fh1NativeExecutor::SurfaceKey Fh1NativeExecutor::MakeColorKey(
    uint32_t base, uint32_t pitch_tiles, uint32_t msaa,
    xenos::ColorRenderTargetFormat format) const {
  return SurfaceKey::Color(base, pitch_tiles, msaa, format, config_.gamma_as_unorm16);
}

Fh1NativeExecutor::SurfaceKey Fh1NativeExecutor::MakeDepthKey(
    uint32_t base, uint32_t pitch_tiles, uint32_t msaa, xenos::DepthRenderTargetFormat format) {
  return SurfaceKey::Depth(base, pitch_tiles, msaa, format);
}

uint32_t Fh1NativeExecutor::SurfaceHeight(uint32_t pitch_tiles, uint32_t msaa) const {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  return Fh1SurfaceHeight(pitch_tiles, msaa,
                          vulkan_device->properties().maxImageDimension2D, scale_);
}

Fh1NativeExecutor::Rect Fh1NativeExecutor::HostRect(const Rect& rect) const {
  return {rect.left * int32_t(scale_), rect.top * int32_t(scale_), rect.right * int32_t(scale_),
          rect.bottom * int32_t(scale_)};
}

uint32_t Fh1NativeExecutor::TransferFlags() const {
  return (config_.depth_float24_round ? 1u : 0u) | (config_.gamma_as_unorm16 ? 2u : 0u) |
         (config_.fixed16_truncated ? 0u : 4u) | ((scale_ - 1) << 12);
}

Fh1NativeExecutor::Surface* Fh1NativeExecutor::FindSurface(uint32_t packed_key) {
  SurfaceFront& front = surface_front_[(packed_key ^ (packed_key >> 7) ^ (packed_key >> 15)) &
                                       (std::size(surface_front_) - 1)];
  if (front.packed_key == packed_key) {
    return front.surface;
  }
  auto it = surfaces_.find(packed_key);
  if (it == surfaces_.end()) {
    return nullptr;
  }
  front.packed_key = packed_key;
  front.surface = &it->second;
  return front.surface;
}

VkImageAspectFlags Fh1NativeExecutor::AspectMask(const Surface& surface) const {
  return surface.key.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
                              : VK_IMAGE_ASPECT_COLOR_BIT;
}

void Fh1NativeExecutor::Transition(Surface& surface, VkImageLayout layout,
                                   VkPipelineStageFlags stage, VkAccessFlags access) {
  if (!surface.pending_clears.empty() &&
      layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
      layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
    // Anything but drawing sees the cleared contents.
    FlushPendingClears(surface);
  }
  constexpr VkAccessFlags kReadOnly = VK_ACCESS_SHADER_READ_BIT;
  if (surface.layout == layout && !(surface.access & ~kReadOnly) && !(access & ~kReadOnly)) {
    // Reads after reads in the same layout need no barrier.
    surface.stage |= stage;
    surface.access |= access;
    return;
  }
  VkImageSubresourceRange range = {AspectMask(surface), 0, 1, 0, 1};
  command_processor_.PushImageMemoryBarrier(surface.image, range, surface.stage, stage,
                                            surface.access, access, surface.layout, layout,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                            false);
  surface.layout = layout;
  surface.stage = stage;
  surface.access = access;
}

void Fh1NativeExecutor::TransitionForSampling(Surface& surface, VkPipelineStageFlags stage) {
  Transition(surface, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, stage, VK_ACCESS_SHADER_READ_BIT);
}

void Fh1NativeExecutor::TransitionForAttachment(Surface& surface, uint64_t open_rendering_id) {
  const VkImageLayout layout = surface.key.is_depth
                                   ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                   : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  if (surface.layout == layout && command_processor_.IsFh1RenderingOpen(open_rendering_id)) {
    attachment_barriers_skipped_ = true;
    return;
  }
  if (surface.key.is_depth) {
    Transition(surface, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, kDepthAttachmentStage,
               kDepthAttachmentAccess);
  } else {
    Transition(surface, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAttachmentStage,
               kColorAttachmentAccess);
  }
}

void Fh1NativeExecutor::BeginSurfaceRendering(Surface& surface, bool uint_view) {
  // Transfers and clears into the surface come after its pending clears.
  FlushPendingClears(surface);
  VkRenderingAttachmentInfo attachment = {};
  attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  attachment.imageView = uint_view && surface.uint_view ? surface.uint_view : surface.view;
  attachment.imageLayout = surface.layout;
  attachment.resolveMode = VK_RESOLVE_MODE_NONE;
  attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  VkRenderingInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  info.renderArea.extent = {surface.width * scale_, surface.image_height * scale_};
  info.layerCount = 1;
  if (surface.key.is_depth) {
    info.pDepthAttachment = &attachment;
    info.pStencilAttachment = &attachment;
  } else {
    info.colorAttachmentCount = 1;
    info.pColorAttachments = &attachment;
  }
  command_processor_.SetNextRenderingLabel(
      surface.key.is_depth ? "fh1 depth transfer or clear" : "fh1 color transfer or clear");
  // Transfer and clear scopes are keyed apart from draw scopes.
  const uint64_t id =
      (uint64_t(1) << 63) | (uint64_t(surface.key.Pack()) << 1) | uint64_t(uint_view);
  rendering_id_ = 0;
  command_processor_.SubmitBarriersAndBeginFh1Rendering(info, id);
}

void Fh1NativeExecutor::EndUntiledTiling() {
  if (untile_bands_.empty()) return;
  for (const auto& [packed, band] : untile_bands_) {
    Surface* surface = FindSurface(packed);
    if (!surface || band >= untile_height_) continue;
    // The last tile's band, from its screen rows to the EDRAM rows 0 on.
    Transition(*surface, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    command_processor_.SubmitBarriers(true);
    VkImageCopy region = {};
    region.srcSubresource = {AspectMask(*surface), 0, 0, 1};
    region.dstSubresource = region.srcSubresource;
    region.srcOffset = {0, int32_t(band * scale_), 0};
    // Rows past the band would overlap their own destination.
    region.extent = {surface->width * scale_, std::min(untile_height_ - band, band) * scale_, 1};
    command_processor_.deferred_command_buffer().CmdVkCopyImage(
        surface->image, VK_IMAGE_LAYOUT_GENERAL, surface->image, VK_IMAGE_LAYOUT_GENERAL, region);
    Count("untile_copy_down");
  }
  untile_bands_.clear();
}

Fh1NativeExecutor::Surface* Fh1NativeExecutor::GetOrCreateSurface(const SurfaceKey& key,
                                                                 uint32_t rows) {
  const uint32_t packed = key.Pack();
  if (Surface* existing = FindSurface(packed)) {
    if (rows) EnsureSurfaceRows(*existing, rows);
    return existing;
  }
  const uint32_t msaa_x_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k4X));
  Surface surface;
  surface.key = key;
  surface.width = key.pitch_tiles * (xenos::kEdramTileWidthSamples >> msaa_x_log2);
  surface.height = SurfaceHeight(key.pitch_tiles, key.msaa);
  const uint32_t full_rows = std::max(surface.height, untile_height_);
  surface.image_height =
      REXCVAR_GET(fh1_surface_rows_on_demand) && rows
          ? std::min(full_rows, std::max(untile_height_, AlignSurfaceRows(rows)))
          : full_rows;
  surface.samples = single_sample_msaa_ ? 1u
                    : two_sample_msaa_ && key.msaa == uint32_t(xenos::MsaaSamples::k4X)
                        ? 2u
                    : key.msaa == uint32_t(xenos::MsaaSamples::k2X) && !config_.msaa_2x_supported
                        ? 4u
                        : 1u << key.msaa;
  if (key.is_depth) {
    surface.format =
        config_.render_targets->GetDepthVulkanFormat(xenos::DepthRenderTargetFormat(key.format));
  } else {
    const auto format = xenos::ColorRenderTargetFormat(key.format);
    surface.format = config_.render_targets->GetColorVulkanFormat(format);
    surface.uint_format = ColorUintFormat(format);
  }
  if (surface.format == VK_FORMAT_UNDEFINED || !surface.width || !surface.height) {
    Skip("surface_format");
    return nullptr;
  }
  if (!CreateSurfaceImage(surface)) return nullptr;
  surface_bytes_ += surface.bytes;
  Surface& stored = surfaces_.emplace(packed, surface).first->second;
  // Render targets must be initialized before use; zero is also what the
  // stencil tracking assumes for a new surface.
  TransitionForAttachment(stored);
  BeginSurfaceRendering(stored, false);
  VkClearAttachment clear = {};
  clear.aspectMask = AspectMask(stored);
  VkClearRect clear_rect = {};
  clear_rect.rect.extent = {stored.width * scale_, stored.image_height * scale_};
  clear_rect.layerCount = 1;
  command_processor_.deferred_command_buffer().CmdVkClearAttachments(1, &clear, 1, &clear_rect);
  Count("surface_created");
  return &stored;
}

bool Fh1NativeExecutor::CreateSurfaceImage(Surface& surface) {
  const SurfaceKey& key = surface.key;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkImageCreateInfo image_info = {};
  image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_info.flags = surface.uint_format != VK_FORMAT_UNDEFINED
                         ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
                         : 0;
  VkFormat format_list[2] = {surface.format, surface.uint_format};
  VkImageFormatListCreateInfo format_list_info = {};
  if (surface.uint_format != VK_FORMAT_UNDEFINED && REXCVAR_GET(fh1_surface_format_list) &&
      vulkan_device->extensions().ext_1_2_KHR_image_format_list) {
    format_list_info.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    format_list_info.pNext = nullptr;
    format_list_info.viewFormatCount = surface.uint_format != surface.format ? 2u : 1u;
    format_list_info.pViewFormats = format_list;
    image_info.pNext = &format_list_info;
  }
  image_info.imageType = VK_IMAGE_TYPE_2D;
  image_info.format = surface.format;
  image_info.extent = {surface.width * scale_, surface.image_height * scale_, 1};
  image_info.mipLevels = 1;
  image_info.arrayLayers = 1;
  image_info.samples = VkSampleCountFlagBits(surface.samples);
  image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  // Transfers: the untile copies, the HUD snapshot, and the copy into a
  // grown image.
  image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     (key.is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  surface.image = VK_NULL_HANDLE;
  surface.memory = VK_NULL_HANDLE;
  surface.view = VK_NULL_HANDLE;
  surface.uint_view = VK_NULL_HANDLE;
  surface.sampled_view = VK_NULL_HANDLE;
  surface.stencil_view = VK_NULL_HANDLE;
  surface.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  surface.stage = 0;
  surface.access = 0;
  surface.bytes = 0;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(vulkan_device, image_info,
                                                        ui::vulkan::util::MemoryPurpose::kDeviceLocal,
                                                        surface.image, surface.memory)) {
    Skip("surface_create");
    // A failed surface is retried by every draw that needs it, so log the
    // first few and then one in 1024. Without this the only trace was the
    // skips counter in the periodic stats line.
    static uint32_t create_failures = 0;
    if (create_failures < 8 || (create_failures & 1023) == 0) {
      REXGPU_ERROR(
          "FH1 native executor: could not allocate a {}x{} surface image (format {}, {} samples, "
          "{}) with {} surfaces ({} MB) alive; draws using it lose that target "
          "(failure {})",
          surface.width * scale_, surface.image_height * scale_, uint32_t(surface.format),
          surface.samples, key.is_depth ? "depth" : "color", surfaces_.size(), surface_bytes_ >> 20,
          create_failures + 1);
    }
    ++create_failures;
    return false;
  }
  auto create_view = [&](VkFormat format, VkImageAspectFlags aspect, VkImageView& view_out) {
    VkImageViewCreateInfo view_info = {};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = surface.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = {aspect, 0, 1, 0, 1};
    return dfn.vkCreateImageView(device, &view_info, nullptr, &view_out) == VK_SUCCESS;
  };
  vulkan_device->ReportImageCompression(surface.image, image_info,
                                        key.is_depth ? "depth surface" : "color surface");
  bool views_created;
  if (key.is_depth) {
    views_created =
        create_view(surface.format, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                    surface.view) &&
        create_view(surface.format, VK_IMAGE_ASPECT_DEPTH_BIT, surface.sampled_view) &&
        create_view(surface.format, VK_IMAGE_ASPECT_STENCIL_BIT, surface.stencil_view);
  } else {
    views_created = create_view(surface.format, VK_IMAGE_ASPECT_COLOR_BIT, surface.view);
    if (views_created && surface.uint_format != VK_FORMAT_UNDEFINED) {
      views_created =
          create_view(surface.uint_format, VK_IMAGE_ASPECT_COLOR_BIT, surface.uint_view);
    }
    surface.sampled_view = surface.uint_view ? surface.uint_view : surface.view;
  }
  if (!views_created) {
    // DestroySurface subtracts the surface's bytes, which this one never added.
    DestroySurface(surface);
    Skip("surface_view_create");
    return false;
  }
  VkMemoryRequirements requirements = {};
  dfn.vkGetImageMemoryRequirements(device, surface.image, &requirements);
  surface.bytes = requirements.size;
  return true;
}

uint32_t Fh1NativeExecutor::AlignSurfaceRows(uint32_t rows) {
  // Whole 128-row steps: few regrowths, little slack.
  return (rows + 127) & ~uint32_t(127);
}

uint32_t Fh1NativeExecutor::ClaimRows(const SurfaceKey& key, uint32_t base,
                                      uint32_t length) const {
  if (!key.pitch_tiles || !length) return 0;
  const uint32_t pitch = key.pitch_tiles << uint32_t(key.Is64bpp());
  const uint32_t offset =
      (base + xenos::kEdramTileCount - key.base_tiles) % xenos::kEdramTileCount;
  const uint32_t tile_rows = (offset + length + pitch - 1) / pitch;
  const uint32_t msaa_y_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
  return tile_rows * (xenos::kEdramTileHeightSamples >> msaa_y_log2);
}

void Fh1NativeExecutor::EnsureSurfaceRows(Surface& surface, uint32_t rows) {
  const uint32_t full_rows = std::max(surface.height, untile_height_);
  rows = std::min(rows, full_rows);
  if (rows <= surface.image_height) return;
  // Grow by half again at least, so a surface that keeps reaching further
  // is copied a few times, not once per tile row.
  const uint32_t old_rows = surface.image_height;
  const uint32_t new_rows =
      std::min(full_rows, AlignSurfaceRows(std::max(rows, old_rows + old_rows / 2)));
  // Nothing may render into the old image after this point.
  FlushPendingClears(surface);
  command_processor_.EndRenderPass();
  rendering_id_ = 0;
  Surface grown = surface;
  grown.image_height = new_rows;
  grown.pending_clears.clear();
  if (!CreateSurfaceImage(grown)) {
    Skip("surface_grow");
    static uint32_t grow_failures = 0;
    if (grow_failures < 8 || (grow_failures & 1023) == 0) {
      REXGPU_ERROR(
          "FH1 native executor: could not grow a surface from {} to {} rows with {} surfaces "
          "({} MB) alive; the surface keeps its old height (failure {})",
          old_rows, new_rows, surfaces_.size(), surface_bytes_ >> 20, grow_failures + 1);
    }
    ++grow_failures;
    return;
  }
  // Copy the old rows in; the rows past them are cleared to zero below, as a
  // created surface is.
  const VkImageAspectFlags aspect = AspectMask(surface);
  Transition(grown, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT);
  Transition(surface, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_TRANSFER_READ_BIT);
  command_processor_.SubmitBarriers(true);
  auto& commands = command_processor_.deferred_command_buffer();
  VkImageCopy region = {};
  region.srcSubresource = {aspect, 0, 0, 1};
  region.dstSubresource = region.srcSubresource;
  region.extent = {surface.width * scale_, old_rows * scale_, 1};
  commands.CmdVkCopyImage(surface.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, grown.image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
  // The old image lives until the GPU has finished this submission.
  RetiredImage retired;
  retired.submission = command_processor_.GetCurrentSubmission();
  retired.image = surface.image;
  retired.memory = surface.memory;
  retired.views[0] = surface.view;
  retired.views[1] = surface.uint_view;
  retired.views[2] =
      surface.sampled_view != surface.view && surface.sampled_view != surface.uint_view
          ? surface.sampled_view
          : VK_NULL_HANDLE;
  retired.views[3] = surface.stencil_view;
  retired_images_.push_back(retired);
  surface_bytes_ += grown.bytes;
  surface_bytes_ -= surface.bytes;
  surface.image = grown.image;
  surface.memory = grown.memory;
  surface.view = grown.view;
  surface.uint_view = grown.uint_view;
  surface.sampled_view = grown.sampled_view;
  surface.stencil_view = grown.stencil_view;
  surface.image_height = new_rows;
  surface.bytes = grown.bytes;
  surface.layout = grown.layout;
  surface.stage = grown.stage;
  surface.access = grown.access;
  TransitionForAttachment(surface);
  BeginSurfaceRendering(surface, false);
  VkClearAttachment clear = {};
  clear.aspectMask = aspect;
  VkClearRect clear_rect = {};
  clear_rect.rect.offset = {0, int32_t(old_rows * scale_)};
  clear_rect.rect.extent = {surface.width * scale_, (new_rows - old_rows) * scale_};
  clear_rect.layerCount = 1;
  commands.CmdVkClearAttachments(1, &clear, 1, &clear_rect);
  Count("surface_grown");
}

void Fh1NativeExecutor::ReleaseRetiredImages(bool all) {
  if (retired_images_.empty()) return;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const uint64_t completed = command_processor_.GetCompletedSubmission();
  size_t kept = 0;
  for (size_t i = 0; i < retired_images_.size(); ++i) {
    RetiredImage& retired = retired_images_[i];
    if (!all && retired.submission > completed) {
      retired_images_[kept++] = retired;
      continue;
    }
    for (VkImageView view : retired.views) {
      if (view) dfn.vkDestroyImageView(device, view, nullptr);
    }
    if (retired.image) dfn.vkDestroyImage(device, retired.image, nullptr);
    if (retired.memory) dfn.vkFreeMemory(device, retired.memory, nullptr);
  }
  retired_images_.resize(kept);
}

void Fh1NativeExecutor::ClaimTiles(uint32_t base, uint32_t length, uint32_t packed_key,
                                   bool transfer) {
  // The image must hold every row a claim reaches before anything is
  // transferred or drawn there.
  if (Surface* surface = FindSurface(packed_key)) {
    EnsureSurfaceRows(*surface, ClaimRows(surface->key, base, length));
  }
  const auto runs = tiles_.Claim(base, length, packed_key, transfer);
  if (runs.empty()) return;
  Surface* dest = FindSurface(packed_key);
  if (!dest) return;
  for (const TileRun& run : runs) TransferTiles(*dest, run);
}

void Fh1NativeExecutor::MarkTileStencil(uint32_t base, uint32_t length, bool nonzero) {
  tiles_.MarkStencil(base, length, nonzero);
}

uint32_t Fh1NativeExecutor::HostSampleMode(const Surface& surface) {
  const SurfaceKey& key = surface.key;
  if (key.msaa != uint32_t(xenos::MsaaSamples::k1X) && surface.samples == 1) {
    return 3u;  // Every guest sample in the one host sample.
  }
  if (key.msaa == uint32_t(xenos::MsaaSamples::k4X) && surface.samples == 2) {
    return 4u;  // Each pair of guest samples in one host sample.
  }
  return key.msaa == uint32_t(xenos::MsaaSamples::k2X) ? (surface.samples == 4 ? 2u : 1u) : 0u;
}

uint32_t Fh1NativeExecutor::LayoutConstant(const Surface& surface) const {
  const SurfaceKey& key = surface.key;
  const uint32_t host_sample_mode = HostSampleMode(surface);
  return PackLayout(key.base_tiles, key.pitch_tiles, key.msaa, key.Is64bpp(), key.is_depth,
                    key.format) |
         (host_sample_mode << 27);
}

VkShaderModule Fh1NativeExecutor::GetShaderModule(const uint32_t* code, size_t size_bytes) {
  auto it = shader_modules_.find(code);
  if (it != shader_modules_.end()) return it->second;
  VkShaderModule module = ui::vulkan::util::CreateShaderModule(
      command_processor_.GetVulkanDevice(), code, size_bytes);
  if (module) shader_modules_.emplace(code, module);
  return module;
}

VkPipeline Fh1NativeExecutor::GetTransferPipeline(const TransferPipelineKey& key) {
  auto it = transfer_pipelines_.find(key);
  if (it != transfer_pipelines_.end()) return it->second;
  VkShaderModule vertex_module, fragment_module;
  if (!GetTransferModules(key, vertex_module, fragment_module)) return VK_NULL_HANDLE;
  if (key.specialized) ++specialized_transfer_pipelines_;
  VkPipeline pipeline = CreateTransferPipeline(key, vertex_module, fragment_module);
  if (!pipeline) return VK_NULL_HANDLE;
  return transfer_pipelines_.emplace(key, pipeline).first->second;
}

uint32_t Fh1NativeExecutor::TransferKind(const TransferPipelineKey& key) {
  // Depth with stencil exported by the shader has the depth pass's state; the
  // exported value takes the place of the stencil reference.
  return key.dest_kind == kTransferDestDepthStencil ? 1
         : key.dest_kind == kTransferDestUint        ? 3
                                                     : std::min(key.dest_kind, 2u);
}

bool Fh1NativeExecutor::GetTransferModules(const TransferPipelineKey& key,
                                           VkShaderModule& vertex_module,
                                           VkShaderModule& fragment_module) {
  const uint32_t kind = TransferKind(key);
  const SpirvShader& fragment =
      key.dest_kind == kTransferDestDepthStencil
          ? kTransferDepthStencilShaders[key.dest_samples > 1][key.source_kind][key.source_msaa]
      : key.source_kind == kTransferSourceWords
          ? kFromWordsShaders[kind == 1 ? 0 : 1][key.dest_samples > 1]
          : kTransferShaders[kind][key.dest_samples > 1][key.source_kind][key.source_msaa];
  vertex_module = GetShaderModule(shaders::fullscreen_cw_vs, sizeof(shaders::fullscreen_cw_vs));
  fragment_module = GetShaderModule(fragment.code, fragment.size);
  return vertex_module && fragment_module;
}

VkPipeline Fh1NativeExecutor::CreateTransferPipeline(const TransferPipelineKey& key,
                                                     VkShaderModule vertex_module,
                                                     VkShaderModule fragment_module) const {
  const uint32_t kind = TransferKind(key);
  VkPipelineShaderStageCreateInfo stages[2] = {};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vertex_module;
  stages[0].pName = "main";
  stages[1] = stages[0];
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = fragment_module;
  // fh1_spec, then the constants fh1_native_transfer.ps.hlsl takes from it.
  const uint32_t spec_values[4] = {1u, key.spec[0], key.spec[1], key.spec[2]};
  VkSpecializationMapEntry spec_entries[4];
  for (uint32_t i = 0; i < 4; ++i) {
    spec_entries[i] = {i, uint32_t(sizeof(uint32_t)) * i, sizeof(uint32_t)};
  }
  const VkSpecializationInfo spec_info = {4, spec_entries, sizeof(spec_values), spec_values};
  if (key.specialized) {
    stages[1].pSpecializationInfo = &spec_info;
  }
  VkPipelineVertexInputStateCreateInfo vertex_input = {};
  vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  VkPipelineInputAssemblyStateCreateInfo input_assembly = {};
  input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport = {};
  viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rasterization = {};
  rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rasterization.polygonMode = VK_POLYGON_MODE_FILL;
  rasterization.cullMode = VK_CULL_MODE_NONE;
  rasterization.frontFace = VK_FRONT_FACE_CLOCKWISE;
  rasterization.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo multisample = {};
  multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  multisample.rasterizationSamples = VkSampleCountFlagBits(key.dest_samples);
  const VkSampleMask sample_mask = key.sample_mask;
  multisample.pSampleMask = &sample_mask;
  VkPipelineDepthStencilStateCreateInfo depth_stencil = {};
  depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  VkPipelineColorBlendAttachmentState blend_attachment = {};
  blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend = {};
  blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  VkPipelineRenderingCreateInfo rendering = {};
  rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
  if (kind == 0 || kind == 3) {
    blend.attachmentCount = 1;
    blend.pAttachments = &blend_attachment;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &key.dest_format;
  } else {
    rendering.depthAttachmentFormat = key.dest_format;
    rendering.stencilAttachmentFormat = key.dest_format;
    depth_stencil.stencilTestEnable = VK_TRUE;
    depth_stencil.front.failOp = VK_STENCIL_OP_KEEP;
    depth_stencil.front.depthFailOp = VK_STENCIL_OP_KEEP;
    depth_stencil.front.passOp = VK_STENCIL_OP_REPLACE;
    depth_stencil.front.compareOp = VK_COMPARE_OP_ALWAYS;
    depth_stencil.front.compareMask = 0xFF;
    if (kind == 1) {
      // Depth, and stencil reset to 0 (reference 0).
      depth_stencil.depthTestEnable = VK_TRUE;
      depth_stencil.depthWriteEnable = VK_TRUE;
      depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
      depth_stencil.front.writeMask = 0xFF;
    } else {
      // One stencil bit where the source has it (reference 0xFF).
      depth_stencil.front.writeMask = 1u << (key.dest_kind - 2);
    }
    depth_stencil.back = depth_stencil.front;
  }
  const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                           VK_DYNAMIC_STATE_STENCIL_REFERENCE};
  VkPipelineDynamicStateCreateInfo dynamic = {};
  dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic.dynamicStateCount = uint32_t(std::size(dynamic_states));
  dynamic.pDynamicStates = dynamic_states;
  VkGraphicsPipelineCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  info.pNext = &rendering;
  info.stageCount = 2;
  info.pStages = stages;
  info.pVertexInputState = &vertex_input;
  info.pInputAssemblyState = &input_assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &rasterization;
  info.pMultisampleState = &multisample;
  info.pDepthStencilState = &depth_stencil;
  info.pColorBlendState = &blend;
  info.pDynamicState = &dynamic;
  info.layout = key.source_kind == kTransferSourceWords ? words_pipeline_layout_
                                                        : transfer_pipeline_layout_;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  VkPipeline pipeline;
  if (vulkan_device->functions().vkCreateGraphicsPipelines(
          vulkan_device->device(), command_processor_.UsePersistentVkPipelineCache(), 1, &info,
          nullptr, &pipeline) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return pipeline;
}

VkPipeline Fh1NativeExecutor::GetComputePipeline(bool words, uint32_t source_kind, bool msaa) {
  VkPipeline& pipeline = compute_pipelines_[words][source_kind][msaa];
  if (pipeline) return pipeline;
  const SpirvShader& shader = kComputeShaders[words][source_kind][msaa];
  pipeline = ui::vulkan::util::CreateComputePipeline(
      command_processor_.GetVulkanDevice(), compute_pipeline_layout_, shader.code, shader.size,
      nullptr, "main", command_processor_.UsePersistentVkPipelineCache());
  return pipeline;
}

void Fh1NativeExecutor::SpecializeTransfer(TransferPipelineKey& key,
                                           const uint32_t* constants) {
  if (!REXCVAR_GET(fh1_specialize_edram_passes)) return;
  TransferPipelineKey specialized = key;
  specialized.specialized = true;
  specialized.spec = {constants[0] & ~0x7FFu, constants[1] & ~0x7FFu, constants[2]};
  if (!async_specialize_) {
    // Like resolves, a few dozen kinds; past the cap, generic.
    if (specialized_transfer_pipelines_ < 256 || transfer_pipelines_.count(specialized)) {
      key = specialized;
      return;
    }
  } else {
    CollectSpecialized();
    auto it = transfer_pipelines_.find(specialized);
    if (it != transfer_pipelines_.end()) {
      // Null while the worker builds it, or if it failed: generic.
      if (it->second) key = specialized;
      return;
    }
  }
  if (specialized_transfer_pipelines_ >= 256) {
    PERF_counter_inc(kFh1TransferSpecializationFallbacks);
    if (!transfer_capacity_logged_) {
      transfer_capacity_logged_ = true;
      REXGPU_WARN("FH1 transfer specialization cache full (256 entries); "
                  "using generic pipelines");
    }
    return;
  }
  VkShaderModule vertex_module, fragment_module;
  if (!GetTransferModules(specialized, vertex_module, fragment_module)) return;
  ++specialized_transfer_pipelines_;
  transfer_pipelines_.emplace(specialized, VK_NULL_HANDLE);
  SpecializeJob job;
  job.transfer = true;
  job.transfer_key = specialized;
  job.create = [this, specialized, vertex_module, fragment_module]() {
    return CreateTransferPipeline(specialized, vertex_module, fragment_module);
  };
  QueueSpecialize(std::move(job));
}

VkPipeline Fh1NativeExecutor::GetSpecializedResolvePipeline(bool image, uint32_t source_kind,
                                                           bool msaa,
                                                           const uint32_t* constants) {
  if (!REXCVAR_GET(fh1_specialize_edram_passes)) return VK_NULL_HANDLE;
  // fh1_spec, then the bits fh1_native_resolve_memory.cs.hlsl takes from them.
  const std::array<uint32_t, 7> values = {
      1u,
      constants[2] & ~0x7FFu,
      constants[3] & ~0x7FFu,
      constants[4] & 0xFFFFu,
      (constants[5] & ~0xFF00u) | ((constants[5] & 0xFF00u) ? 0u : 1u << 31),
      image ? constants[9] : 0u,
      image ? constants[10] : 0u};
  const std::array<uint32_t, 9> key = {uint32_t(image), source_kind, uint32_t(msaa),
                                        values[1], values[2], values[3], values[4],
                                        values[5], values[6]};
  if (async_specialize_) CollectSpecialized();
  auto it = specialized_resolve_pipelines_.find(key);
  if (it != specialized_resolve_pipelines_.end()) return it->second;
  // Every kind the title resolves takes a few dozen; past the cap, generic.
  if (specialized_resolve_pipelines_.size() >= 256) {
    PERF_counter_inc(kFh1ResolveSpecializationFallbacks);
    if (!resolve_capacity_logged_) {
      resolve_capacity_logged_ = true;
      REXGPU_WARN("FH1 resolve specialization cache full (256 entries); "
                  "using generic pipelines");
    }
    return VK_NULL_HANDLE;
  }
  const SpirvShader& shader =
      image ? kImageShaders[source_kind][msaa] : kComputeShaders[false][source_kind][msaa];
  const VkShaderModule module =
      shader.code ? GetShaderModule(shader.code, shader.size) : VK_NULL_HANDLE;
  const VkPipelineLayout layout = image ? image_pipeline_layout_ : compute_pipeline_layout_;
  auto create = [this, values, module, layout]() -> VkPipeline {
    if (!module) return VK_NULL_HANDLE;
    VkSpecializationMapEntry entries[7];
    for (uint32_t i = 0; i < values.size(); ++i) {
      entries[i] = {i, uint32_t(sizeof(uint32_t)) * i, sizeof(uint32_t)};
    }
    const VkSpecializationInfo info = {uint32_t(values.size()), entries,
                                       sizeof(uint32_t) * values.size(), values.data()};
    return ui::vulkan::util::CreateComputePipeline(
        command_processor_.GetVulkanDevice(), layout, module, &info, "main",
        command_processor_.UsePersistentVkPipelineCache());
  };
  if (async_specialize_ && module) {
    // Generic until the worker has built it.
    specialized_resolve_pipelines_.emplace(key, VK_NULL_HANDLE);
    SpecializeJob job;
    job.resolve_key = key;
    job.create = std::move(create);
    QueueSpecialize(std::move(job));
    return VK_NULL_HANDLE;
  }
  const VkPipeline pipeline = create();
  specialized_resolve_pipelines_.emplace(key, pipeline);
  return pipeline;
}

void Fh1NativeExecutor::QueueSpecialize(SpecializeJob job) {
  if (!specialize_thread_) {
    specialize_thread_ = rex::thread::Thread::Create({}, [this]() { SpecializeThread(); });
    specialize_thread_->set_name("FH1 Pipelines");
  }
  {
    std::lock_guard<std::mutex> lock(specialize_mutex_);
    specialize_queue_.push_back(std::move(job));
  }
  specialize_cond_.notify_one();
}

void Fh1NativeExecutor::CollectSpecialized() {
  if (!specialize_has_done_.load(std::memory_order_acquire)) return;
  std::vector<SpecializeJob> done;
  {
    std::lock_guard<std::mutex> lock(specialize_mutex_);
    done.swap(specialize_done_);
    specialize_has_done_.store(false, std::memory_order_relaxed);
  }
  for (const SpecializeJob& job : done) {
    if (job.transfer) {
      transfer_pipelines_[job.transfer_key] = job.pipeline;
    } else {
      specialized_resolve_pipelines_[job.resolve_key] = job.pipeline;
    }
  }
}

void Fh1NativeExecutor::SpecializeThread() {
  std::unique_lock<std::mutex> lock(specialize_mutex_);
  while (true) {
    specialize_cond_.wait(lock,
                          [this] { return specialize_stop_ || !specialize_queue_.empty(); });
    if (specialize_queue_.empty()) return;
    SpecializeJob job = std::move(specialize_queue_.front());
    specialize_queue_.pop_front();
    lock.unlock();
    job.pipeline = job.create();
    job.create = nullptr;
    lock.lock();
    specialize_done_.push_back(std::move(job));
    specialize_has_done_.store(true, std::memory_order_release);
  }
}

void Fh1NativeExecutor::StopSpecializeThread() {
  if (!specialize_thread_) return;
  {
    // The worker finishes what is queued, so every pipeline lands in a map
    // that Shutdown destroys.
    std::lock_guard<std::mutex> lock(specialize_mutex_);
    specialize_stop_ = true;
  }
  specialize_cond_.notify_all();
  rex::thread::Wait(specialize_thread_.get(), false);
  specialize_thread_.reset();
  specialize_stop_ = false;
  CollectSpecialized();
}

VkDescriptorSet Fh1NativeExecutor::AllocateDescriptorSet(VkDescriptorSetLayout layout) {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  // A frame reopens a slot only after the frame kDescriptorPoolFrames earlier
  // completed (the command processor keeps no more frames in flight).
  const uint64_t frame = command_processor_.GetCurrentFrame();
  const uint32_t slot = uint32_t(frame % kDescriptorPoolFrames);
  auto& pools = descriptor_pools_[slot];
  if (descriptor_pool_frames_[slot] != frame) {
    for (VkDescriptorPool pool : pools) dfn.vkResetDescriptorPool(device, pool, 0);
    descriptor_pool_frames_[slot] = frame;
    descriptor_pool_current_[slot] = 0;
  }
  for (;;) {
    uint32_t& current = descriptor_pool_current_[slot];
    if (current >= pools.size()) {
      const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 512}};
      VkDescriptorPoolCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      info.maxSets = 512;
      info.poolSizeCount = uint32_t(std::size(sizes));
      info.pPoolSizes = sizes;
      VkDescriptorPool pool;
      if (dfn.vkCreateDescriptorPool(device, &info, nullptr, &pool) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
      }
      pools.push_back(pool);
    }
    VkDescriptorSetAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate.descriptorPool = pools[current];
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &layout;
    VkDescriptorSet set;
    const VkResult result = dfn.vkAllocateDescriptorSets(device, &allocate, &set);
    if (result == VK_SUCCESS) return set;
    if (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL) {
      return VK_NULL_HANDLE;
    }
    ++current;
  }
}

void Fh1NativeExecutor::TransferTiles(Surface& dest, const TileRun& run) {
  const uint32_t msaa_x_log2 = uint32_t(dest.key.msaa >= uint32_t(xenos::MsaaSamples::k4X));
  const uint32_t msaa_y_log2 = uint32_t(dest.key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
  const uint32_t dest_64bpp = dest.key.Is64bpp() ? 1 : 0;
  const uint32_t tile_width = (xenos::kEdramTileWidthSamples >> msaa_x_log2) >> dest_64bpp;
  const uint32_t tile_height = xenos::kEdramTileHeightSamples >> msaa_y_log2;
  const uint32_t pitch = dest.key.pitch_tiles << dest_64bpp;
  const uint32_t first = (run.first - dest.key.base_tiles) & (xenos::kEdramTileCount - 1);
  const uint32_t end = first + run.count;
  Rect rects[3];
  uint32_t rect_count = 0;
  auto add_rect = [&](uint32_t column_first, uint32_t row_first, uint32_t column_end,
                      uint32_t row_end) {
    Rect rect = {int32_t(column_first * tile_width), int32_t(row_first * tile_height),
                 int32_t(std::min(column_end * tile_width, dest.width)),
                 int32_t(std::min(row_end * tile_height, dest.height))};
    if (rect.left < rect.right && rect.top < rect.bottom) rects[rect_count++] = HostRect(rect);
  };
  const uint32_t first_row = first / pitch, last_row = (end - 1) / pitch;
  if (first_row == last_row) {
    add_rect(first % pitch, first_row, (end - 1) % pitch + 1, first_row + 1);
  } else {
    uint32_t full_first = first_row;
    if (first % pitch) {
      add_rect(first % pitch, first_row, pitch, first_row + 1);
      ++full_first;
    }
    uint32_t full_end = last_row + 1;
    if (end % pitch) {
      --full_end;
      add_rect(0, last_row, end % pitch, last_row + 1);
    }
    if (full_first < full_end) add_rect(0, full_first, pitch, full_end);
  }
  if (rect_count) {
    TransferRects(dest, run.previous_owner, rects, rect_count, run.count,
                  tiles_.AnyStencil(run.first, run.count));
  }
}

void Fh1NativeExecutor::ClaimTileRect(const SurfaceKey& key, uint32_t column_first,
                                      uint32_t row_first, uint32_t column_end,
                                      uint32_t row_end) {
  const uint32_t packed_key = key.Pack();
  const auto claim = tiles_.ClaimRect(key.base_tiles, key.pitch_tiles, packed_key, column_first,
                                      row_first, column_end, row_end);
  if (claim.per_row) {
    for (uint32_t row = row_first; row < row_end; ++row) {
      ClaimTiles(key.base_tiles + row * key.pitch_tiles + column_first,
                 column_end - column_first, packed_key);
    }
    return;
  }
  if (Surface* surface = FindSurface(packed_key)) {
    const uint32_t msaa_y_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
    EnsureSurfaceRows(*surface, row_end * (xenos::kEdramTileHeightSamples >> msaa_y_log2));
  }
  const uint32_t previous_owner = claim.previous_owner;
  if (previous_owner == kNoOwner) return;
  Surface* dest = FindSurface(packed_key);
  if (!dest) return;
  const uint32_t msaa_x_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k4X));
  const uint32_t msaa_y_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
  const uint32_t tile_width = xenos::kEdramTileWidthSamples >> msaa_x_log2;
  const uint32_t tile_height = xenos::kEdramTileHeightSamples >> msaa_y_log2;
  const Rect rect = {int32_t(column_first * tile_width), int32_t(row_first * tile_height),
                     int32_t(std::min(column_end * tile_width, dest->width)),
                     int32_t(std::min(row_end * tile_height, dest->height))};
  if (rect.left < rect.right && rect.top < rect.bottom) {
    bool tiles_stencil = false;
    for (uint32_t row = row_first; row < row_end && !tiles_stencil; ++row) {
      tiles_stencil = tiles_.AnyStencil(key.base_tiles + row * key.pitch_tiles + column_first,
                                        column_end - column_first);
    }
    const Rect host_rect = HostRect(rect);
    TransferRects(*dest, previous_owner, &host_rect, 1,
                  (column_end - column_first) * (row_end - row_first), tiles_stencil);
  }
}

void Fh1NativeExecutor::TransferRects(Surface& dest, uint32_t previous_owner, const Rect* rects,
                                      uint32_t rect_count, uint32_t tile_count,
                                      bool tiles_stencil) {
  GpuTimer gpu_timer(*this, kGpuTransfers);
  command_processor_.Checkpoint(VulkanCommandProcessor::CheckpointKind::kTransfer);
  Surface* source = FindSurface(previous_owner);
  if (!source) return Skip("transfer_source_missing");
  if ((!dest.key.is_depth &&
       !Fh1IsResolveColorFormatSupported(xenos::ColorRenderTargetFormat(dest.key.format))) ||
      (!source->key.is_depth &&
       !Fh1IsResolveColorFormatSupported(xenos::ColorRenderTargetFormat(source->key.format)))) {
    return Skip("transfer_format");
  }
  {
    static const std::string skip_pairs = REXCVAR_GET(fh1_debug_skip_transfers);
    if (!skip_pairs.empty() &&
        skip_pairs.find(source->key.Describe() + "=" + dest.key.Describe()) != std::string::npos) {
      Count("debug_transfer_skipped");
      return;
    }
  }
  Count("transfer");
  ++transfer_count_;
  const bool source_uniform_stencil =
      source->key.is_depth && source->stencil_uniform &&
      REXCVAR_GET(fh1_uniform_stencil_fast_clear);
  const uint8_t source_uniform_value = source_uniform_stencil ? source->stencil_uniform_value : 0;
  const bool source_stencil =
      source->key.is_depth
          ? (source->stencil_nonzero && tiles_stencil &&
             !(source_uniform_stencil && source_uniform_value == 0))
          : true;
  const bool fast_uniform_stencil = source_stencil && source_uniform_stencil;
  uint32_t pass_count = 1;
  if (dest.key.is_depth) {
    if (!EnsureTransferWords(dest)) return Skip("transfer_words_buffer");
    dest.stencil_nonzero |= source_stencil;
    if (source_stencil) {
      if (!fast_uniform_stencil ||
          (dest.stencil_uniform && dest.stencil_uniform_value != source_uniform_value)) {
        dest.stencil_uniform = false;
      }
    } else if (dest.stencil_uniform && dest.stencil_uniform_value != 0) {
      dest.stencil_uniform = false;
    }
    pass_count = (source_stencil && !fast_uniform_stencil) ? 9 : 1;
    if (!source_stencil) Count("transfer_stencil_skipped");
    if (fast_uniform_stencil) Count("transfer_stencil_uniform_cleared");
  }
  counters_.Count("transfer_tile_passes", uint64_t(tile_count) * pass_count);
  if (gpu_query_pool_ != VK_NULL_HANDLE) {
    transfer_volume_[source->key.Describe() + "->" + dest.key.Describe()] +=
        uint64_t(tile_count) * pass_count;
  }
  for (uint32_t i = 0; i < rect_count; ++i) {
    pending_transfers_.push_back({dest.key.Pack(), previous_owner, rects[i], source_stencil,
                                  fast_uniform_stencil, source_uniform_value});
  }
}

void Fh1NativeExecutor::FlushTransfers() {
  GpuTimer gpu_timer(*this, kGpuTransfers);
  command_processor_.Checkpoint(VulkanCommandProcessor::CheckpointKind::kTransfer);
  if (pending_transfers_.empty()) return;
  std::stable_sort(pending_transfers_.begin(), pending_transfers_.end(),
                   [](const PendingTransfer& a, const PendingTransfer& b) {
                     return a.dest != b.dest ? a.dest < b.dest : a.source < b.source;
                   });
  for (size_t group = 0; group < pending_transfers_.size();) {
    size_t group_end = group;
    while (group_end < pending_transfers_.size() &&
           pending_transfers_[group_end].dest == pending_transfers_[group].dest) {
      ++group_end;
    }
    if (Surface* dest = FindSurface(pending_transfers_[group].dest)) {
      uint64_t label_timing = UINT64_MAX;
      if (gpu_query_pool_ != VK_NULL_HANDLE) {
        const Surface* first_source = FindSurface(pending_transfers_[group].source);
        const std::string label = fmt::format("T {}={}",
            first_source ? first_source->key.Describe() : std::string("?"), dest->key.Describe());
        command_processor_.EndRenderPass();
        label_timing = (uint64_t(GpuLabel(label)) << 32) | GpuBegin();
      }
      struct EndLabel {
        Fh1NativeExecutor& executor;
        uint64_t token;
        ~EndLabel() { executor.EndLabelGpuTiming(token); }
      } end_label{*this, label_timing};
      if (dest->key.is_depth) {
        FlushDepthTransfers(*dest, group, group_end);
      } else {
        FlushColorTransfers(*dest, group, group_end);
      }
    }
    group = group_end;
  }
  pending_transfers_.clear();
}

void Fh1NativeExecutor::FlushColorTransfers(Surface& dest, size_t first, size_t end) {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  for (size_t i = first; i < end; ++i) {
    if (Surface* source = FindSurface(pending_transfers_[i].source)) {
      TransitionForSampling(*source, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }
  }
  TransitionForAttachment(dest);
  const bool dest_uint = dest.uint_view != VK_NULL_HANDLE;
  BeginSurfaceRendering(dest, dest_uint);
  auto& command_buffer = command_processor_.deferred_command_buffer();
  const uint32_t flags = TransferFlags();
  const uint32_t sample_mask =
      dest.key.msaa == uint32_t(xenos::MsaaSamples::k2X) && dest.samples == 4 ? 0b1001u
                                                                             : UINT32_MAX;
  for (size_t i = first; i < end;) {
    size_t source_end = i;
    while (source_end < end &&
           pending_transfers_[source_end].source == pending_transfers_[i].source) {
      ++source_end;
    }
    Surface* source = FindSurface(pending_transfers_[i].source);
    VkDescriptorSet set = source ? AllocateDescriptorSet(transfer_set_layout_) : VK_NULL_HANDLE;
    if (!set) {
      Skip("transfer_descriptor");
      i = source_end;
      continue;
    }
    VkDescriptorImageInfo images[2] = {
        {VK_NULL_HANDLE, source->sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, source->stencil_view ? source->stencil_view : source->sampled_view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet writes[2] = {};
    for (uint32_t w = 0; w < 2; ++w) {
      writes[w].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[w].dstSet = set;
      writes[w].dstBinding = w ? kBindingStencil : kBindingSource;
      writes[w].descriptorCount = 1;
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      writes[w].pImageInfo = &images[w];
    }
    dfn.vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
    TransferPipelineKey key;
    key.dest_kind = dest_uint ? kTransferDestUint : 0;
    key.dest_format = dest_uint ? dest.uint_format : dest.format;
    key.dest_samples = dest.samples;
    key.sample_mask = sample_mask;
    key.source_kind = SourceKind(source->key.is_depth, source->key.format);
    key.source_msaa = source->samples > 1;
    const uint32_t constants[kTransferConstantCount] = {LayoutConstant(dest),
                                                        LayoutConstant(*source), flags};
    SpecializeTransfer(key, constants);
    VkPipeline pipeline = GetTransferPipeline(key);
    if (!pipeline) {
      Skip("transfer_pipeline");
      i = source_end;
      continue;
    }
    command_processor_.BindExternalGraphicsPipeline(pipeline);
    command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                           transfer_pipeline_layout_, 0, 1, &set, 0, nullptr);
    command_buffer.CmdVkPushConstants(transfer_pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                      sizeof(constants), constants);
    for (; i < source_end; ++i) {
      const Rect& rect = pending_transfers_[i].rect;
      command_processor_.SetViewport({float(rect.left), float(rect.top),
                                      float(rect.right - rect.left),
                                      float(rect.bottom - rect.top), 0.0f, 1.0f});
      command_processor_.SetScissor(
          {{rect.left, rect.top},
           {uint32_t(rect.right - rect.left), uint32_t(rect.bottom - rect.top)}});
      command_buffer.CmdVkDraw(3, 1, 0, 0);
    }
  }
  Count("transfer_batch");
}

// With stencil export, depth and stencil in one pass per source, read
// straight from it as color transfers are: no EDRAM words buffer, no compute
// pass, no pass per stencil bit.
void Fh1NativeExecutor::FlushDepthTransfersExported(Surface& dest, size_t first, size_t end) {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  for (size_t i = first; i < end; ++i) {
    if (Surface* source = FindSurface(pending_transfers_[i].source)) {
      TransitionForSampling(*source, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }
  }
  TransitionForAttachment(dest);
  BeginSurfaceRendering(dest, false);
  auto& command_buffer = command_processor_.deferred_command_buffer();
  const uint32_t flags = TransferFlags();
  const uint32_t sample_mask =
      dest.key.msaa == uint32_t(xenos::MsaaSamples::k2X) && dest.samples == 4 ? 0b1001u
                                                                             : UINT32_MAX;
  // The exported value replaces the reference, which still has to be set.
  command_buffer.CmdVkSetStencilReference(VK_STENCIL_FACE_FRONT_AND_BACK, 0);
  for (size_t i = first; i < end;) {
    size_t source_end = i;
    while (source_end < end &&
           pending_transfers_[source_end].source == pending_transfers_[i].source) {
      ++source_end;
    }
    Surface* source = FindSurface(pending_transfers_[i].source);
    VkDescriptorSet set = source ? AllocateDescriptorSet(transfer_set_layout_) : VK_NULL_HANDLE;
    if (!set) {
      Skip("transfer_descriptor");
      i = source_end;
      continue;
    }
    VkDescriptorImageInfo images[2] = {
        {VK_NULL_HANDLE, source->sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, source->stencil_view ? source->stencil_view : source->sampled_view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet writes[2] = {};
    for (uint32_t w = 0; w < 2; ++w) {
      writes[w].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[w].dstSet = set;
      writes[w].dstBinding = w ? kBindingStencil : kBindingSource;
      writes[w].descriptorCount = 1;
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      writes[w].pImageInfo = &images[w];
    }
    dfn.vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
    TransferPipelineKey key;
    key.dest_kind = kTransferDestDepthStencil;
    key.dest_format = dest.format;
    key.dest_samples = dest.samples;
    key.sample_mask = sample_mask;
    key.source_kind = SourceKind(source->key.is_depth, source->key.format);
    key.source_msaa = source->samples > 1;
    const uint32_t constants[kTransferConstantCount] = {LayoutConstant(dest),
                                                        LayoutConstant(*source), flags};
    SpecializeTransfer(key, constants);
    VkPipeline pipeline = GetTransferPipeline(key);
    if (!pipeline) {
      Skip("transfer_pipeline");
      i = source_end;
      continue;
    }
    command_processor_.BindExternalGraphicsPipeline(pipeline);
    command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                           transfer_pipeline_layout_, 0, 1, &set, 0, nullptr);
    command_buffer.CmdVkPushConstants(transfer_pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                      sizeof(constants), constants);
    for (; i < source_end; ++i) {
      const Rect& rect = pending_transfers_[i].rect;
      command_processor_.SetViewport({float(rect.left), float(rect.top),
                                      float(rect.right - rect.left),
                                      float(rect.bottom - rect.top), 0.0f, 1.0f});
      command_processor_.SetScissor(
          {{rect.left, rect.top},
           {uint32_t(rect.right - rect.left), uint32_t(rect.bottom - rect.top)}});
      command_buffer.CmdVkDraw(3, 1, 0, 0);
    }
  }
  Count("transfer_batch");
  Count("transfer_stencil_exported");
}

bool Fh1NativeExecutor::EnsureTransferWords(const Surface& dest) {
  const VkDeviceSize size = VkDeviceSize(dest.width) * dest.height * scale_ * scale_ *
                            dest.samples * sizeof(uint32_t);
  if (transfer_words_ && transfer_words_size_ >= size) return true;
  if (transfer_words_) {
    retired_buffers_.emplace_back(transfer_words_, transfer_words_memory_);
    transfer_words_ = VK_NULL_HANDLE;
    transfer_words_memory_ = VK_NULL_HANDLE;
  }
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          command_processor_.GetVulkanDevice(), size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal, transfer_words_,
          transfer_words_memory_)) {
    transfer_words_size_ = 0;
    return false;
  }
  transfer_words_size_ = size;
  return true;
}

void Fh1NativeExecutor::FlushDepthTransfers(Surface& dest, size_t first, size_t end) {
  if (stencil_export_) {
    FlushDepthTransfersExported(dest, first, end);
    return;
  }
  if (!EnsureTransferWords(dest)) {
    Skip("transfer_words_buffer");
    return;
  }
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  auto& command_buffer = command_processor_.deferred_command_buffer();
  const uint32_t flags = TransferFlags();

  // The EDRAM words of every rectangle, one source at a time, by compute.
  for (size_t i = first; i < end; ++i) {
    if (Surface* source = FindSurface(pending_transfers_[i].source)) {
      TransitionForSampling(*source, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
  }
  command_processor_.PushBufferMemoryBarrier(
      transfer_words_, 0, VK_WHOLE_SIZE,
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
  command_processor_.SubmitBarriers(true);
  bool any_bitwise_stencil = false;
  bool any_uniform_stencil = false;
  for (size_t i = first; i < end; ++i) {
    if (pending_transfers_[i].stencil) {
      if (pending_transfers_[i].uniform_stencil) {
        any_uniform_stencil = true;
      } else {
        any_bitwise_stencil = true;
      }
    }
  }
  for (size_t i = first; i < end;) {
    size_t source_end = i;
    while (source_end < end &&
           pending_transfers_[source_end].source == pending_transfers_[i].source) {
      ++source_end;
    }
    Surface* source = FindSurface(pending_transfers_[i].source);
    VkPipeline pipeline =
        source ? GetComputePipeline(true, SourceKind(source->key.is_depth, source->key.format),
                                    source->samples > 1)
               : VK_NULL_HANDLE;
    VkDescriptorSet set = pipeline ? AllocateDescriptorSet(compute_set_layout_) : VK_NULL_HANDLE;
    if (!set) {
      Skip("transfer_words_pipeline");
      i = source_end;
      continue;
    }
    VkDescriptorImageInfo images[2] = {
        {VK_NULL_HANDLE, source->sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, source->stencil_view ? source->stencil_view : source->sampled_view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkDescriptorBufferInfo buffer = {transfer_words_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3] = {};
    for (uint32_t w = 0; w < 3; ++w) {
      writes[w].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[w].dstSet = set;
      writes[w].descriptorCount = 1;
    }
    writes[0].dstBinding = kBindingSource;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[0].pImageInfo = &images[0];
    writes[1].dstBinding = kBindingStencil;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[1].pImageInfo = &images[1];
    writes[2].dstBinding = kBindingMemory;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &buffer;
    dfn.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
    command_processor_.BindExternalComputePipeline(pipeline);
    command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                           compute_pipeline_layout_, 0, 1, &set, 0, nullptr);
    command_processor_.BeginDebugLabel("fh1 transfer words");
    struct EndLabel {
      VulkanCommandProcessor& processor;
      ~EndLabel() { processor.EndDebugLabel(); }
    } end_label{command_processor_};
    for (; i < source_end; ++i) {
      const Rect& rect = pending_transfers_[i].rect;
      const uint32_t constants[kComputeConstantCount] = {
          uint32_t(rect.left) | (uint32_t(rect.top) << 16),
          uint32_t(rect.right - rect.left) | (uint32_t(rect.bottom - rect.top) << 16),
          LayoutConstant(dest), LayoutConstant(*source), flags, dest.width * scale_,
          dest.samples, 0};
      command_buffer.CmdVkPushConstants(compute_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                        sizeof(constants), constants);
      command_buffer.CmdVkDispatch((uint32_t(rect.right - rect.left) + 7) / 8,
                                   (uint32_t(rect.bottom - rect.top) + 7) / 8, 1);
    }
  }
  command_processor_.PushBufferMemoryBarrier(
      transfer_words_, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);

  // The depth pass (which resets stencil to 0), then one pass per stencil bit
  // over the rectangles whose source may have nonzero stencil.
  TransitionForAttachment(dest);
  VkDescriptorSet words_set = AllocateDescriptorSet(words_set_layout_);
  if (!words_set) {
    Skip("transfer_descriptor");
    return;
  }
  VkDescriptorBufferInfo words_buffer = {transfer_words_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet write = {};
  write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write.dstSet = words_set;
  write.dstBinding = kBindingSource;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo = &words_buffer;
  dfn.vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
  BeginSurfaceRendering(dest, false);
  const uint32_t sample_mask =
      dest.key.msaa == uint32_t(xenos::MsaaSamples::k2X) && dest.samples == 4 ? 0b1001u
                                                                             : UINT32_MAX;
  bool set_bound = false;
  const bool stencil_passes = any_bitwise_stencil && !REXCVAR_GET(fh1_debug_skip_stencil_transfers);
  for (uint32_t pass = 0; pass < (stencil_passes ? 9u : 1u); ++pass) {
    TransferPipelineKey key;
    key.dest_kind = pass ? 1 + pass : 1;
    key.dest_format = dest.format;
    key.dest_samples = dest.samples;
    key.sample_mask = sample_mask;
    key.source_kind = kTransferSourceWords;
    key.source_msaa = false;
    VkPipeline pipeline = GetTransferPipeline(key);
    if (!pipeline) {
      Skip("transfer_pipeline");
      break;
    }
    command_processor_.BindExternalGraphicsPipeline(pipeline);
    if (!set_bound) {
      command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                             words_pipeline_layout_, 0, 1, &words_set, 0,
                                             nullptr);
      set_bound = true;
    }
    const uint32_t constants[kTransferConstantCount] = {
        LayoutConstant(dest), (dest.width * scale_) | (dest.samples << 16),
        flags | (pass ? (pass - 1) << 8 : 0)};
    command_buffer.CmdVkPushConstants(words_pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                      sizeof(constants), constants);
    command_buffer.CmdVkSetStencilReference(VK_STENCIL_FACE_FRONT_AND_BACK, pass ? 0xFF : 0);
    for (size_t i = first; i < end; ++i) {
      if (pass && (!pending_transfers_[i].stencil || pending_transfers_[i].uniform_stencil)) {
        continue;
      }
      const Rect& rect = pending_transfers_[i].rect;
      command_processor_.SetViewport({float(rect.left), float(rect.top),
                                      float(rect.right - rect.left),
                                      float(rect.bottom - rect.top), 0.0f, 1.0f});
      command_processor_.SetScissor(
          {{rect.left, rect.top},
           {uint32_t(rect.right - rect.left), uint32_t(rect.bottom - rect.top)}});
      command_buffer.CmdVkDraw(3, 1, 0, 0);
    }
  }
  if (any_uniform_stencil && !REXCVAR_GET(fh1_debug_skip_stencil_transfers)) {
    for (size_t i = first; i < end; ++i) {
      if (!pending_transfers_[i].uniform_stencil) continue;
      const Rect& rect = pending_transfers_[i].rect;
      VkClearAttachment clear = {};
      clear.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
      clear.clearValue.depthStencil.stencil = pending_transfers_[i].uniform_stencil_value;
      VkClearRect vk_rect = {};
      vk_rect.rect = {{rect.left, rect.top},
                      {uint32_t(rect.right - rect.left), uint32_t(rect.bottom - rect.top)}};
      vk_rect.layerCount = 1;
      command_buffer.CmdVkClearAttachments(1, &clear, 1, &vk_rect);
    }
  }
  Count("transfer_batch");
}

void Fh1NativeExecutor::GetResolveSources(const SurfaceKey& resolve_key, int32_t x0, int32_t y0,
                                          int32_t x1, int32_t y1,
                                          std::vector<SourceRect>& sources_out) {
  sources_out.clear();
  const uint32_t msaa_x_log2 = uint32_t(resolve_key.msaa >= uint32_t(xenos::MsaaSamples::k4X));
  const uint32_t msaa_y_log2 = uint32_t(resolve_key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
  const uint32_t is_64bpp = resolve_key.Is64bpp() ? 1 : 0;
  const int32_t tile_width = int32_t((xenos::kEdramTileWidthSamples >> msaa_x_log2) >> is_64bpp);
  const int32_t tile_height = int32_t(xenos::kEdramTileHeightSamples >> msaa_y_log2);
  for (const auto& rect : tiles_.SplitByOwner(resolve_key.base_tiles,
                                              resolve_key.pitch_tiles << is_64bpp, tile_width,
                                              tile_height, x0, y0, x1, y1)) {
    SourceRect source;
    source.rect = {rect.left, rect.top, rect.right, rect.bottom};
    source.unowned = rect.owner == kNoOwner;
    source.surface = source.unowned ? nullptr : FindSurface(rect.owner);
    sources_out.push_back(source);
  }
}

bool Fh1NativeExecutor::DrawMayWriteNonzeroStencil(reg::RB_DEPTHCONTROL depth_control) const {
  if (!depth_control.stencil_enable) return false;
  const RegisterFile& regs = register_file_;
  auto may_write = [](xenos::StencilOp op, uint32_t reference) {
    switch (op) {
      case xenos::StencilOp::kKeep:
      case xenos::StencilOp::kZero:
        return false;
      case xenos::StencilOp::kReplace:
        return reference != 0;
      default:
        return true;
    }
  };
  auto face = [&](const reg::RB_STENCILREFMASK& mask, xenos::StencilOp fail,
                  xenos::StencilOp zfail, xenos::StencilOp zpass) {
    const uint32_t reference = mask.stencilref & mask.stencilwritemask;
    return mask.stencilwritemask != 0 &&
           (may_write(fail, reference) || may_write(zfail, reference) ||
            may_write(zpass, reference));
  };
  const auto front = regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK);
  if (face(front, depth_control.stencilfail, depth_control.stencilzfail,
           depth_control.stencilzpass)) {
    return true;
  }
  return depth_control.backface_enable &&
         face(regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF),
              depth_control.stencilfail_bf, depth_control.stencilzfail_bf,
              depth_control.stencilzpass_bf);
}

bool Fh1NativeExecutor::ClaimDepthOverwriteTiles(const SurfaceKey& key, uint32_t length,
                                                 bool stencil_overwritten, bool stencil_written) {
  const uint32_t msaa_x_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k4X));
  const uint32_t msaa_y_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
  const uint32_t tile_width = xenos::kEdramTileWidthSamples >> msaa_x_log2;
  const uint32_t tile_height = xenos::kEdramTileHeightSamples >> msaa_y_log2;
  const auto image_rect = [this](Fh1DepthOverwrite::Rect rect) {
    // The interpreter's rectangles are in guest pixels, before alias scaling.
    if (shared_depth_alias_draw_) {
      for (auto& coordinate : rect.inner) coordinate *= 2;
      for (auto& coordinate : rect.outer) coordinate *= 2;
    }
    return rect;
  };
  for (const auto& guest_rect : depth_overwrite_.rects()) {
    const auto rect = image_rect(guest_rect);
    const uint32_t column_end = (uint32_t(rect.outer[2]) + tile_width - 1) / tile_width;
    const uint32_t row_end = (uint32_t(rect.outer[3]) + tile_height - 1) / tile_height;
    if (column_end > key.pitch_tiles || (row_end - 1) * key.pitch_tiles + column_end > length) {
      return false;
    }
  }
  for (const auto& guest_rect : depth_overwrite_.rects()) {
    const auto rect = image_rect(guest_rect);
    ClaimOverwrittenDepthTiles(key, rect.inner, stencil_overwritten);
    const uint32_t column_first = uint32_t(rect.outer[0]) / tile_width;
    const uint32_t column_end = (uint32_t(rect.outer[2]) + tile_width - 1) / tile_width;
    const uint32_t row_first = uint32_t(rect.outer[1]) / tile_height;
    const uint32_t row_end = (uint32_t(rect.outer[3]) + tile_height - 1) / tile_height;
    uint32_t inner_column_first = (uint32_t(rect.inner[0]) + tile_width - 1) / tile_width;
    uint32_t inner_column_end = uint32_t(rect.inner[2]) / tile_width;
    uint32_t inner_row_first = (uint32_t(rect.inner[1]) + tile_height - 1) / tile_height;
    uint32_t inner_row_end = uint32_t(rect.inner[3]) / tile_height;
    if (inner_column_first >= inner_column_end || inner_row_first >= inner_row_end) {
      inner_column_first = inner_column_end = column_first;
      inner_row_first = inner_row_end = row_first;
    }
    ClaimTileRect(key, column_first, row_first, column_end, inner_row_first);
    ClaimTileRect(key, column_first, inner_row_end, column_end, row_end);
    ClaimTileRect(key, column_first, inner_row_first, inner_column_first, inner_row_end);
    ClaimTileRect(key, inner_column_end, inner_row_first, column_end, inner_row_end);
    ClaimTileRect(key, inner_column_first, inner_row_first, inner_column_end, inner_row_end);
    if (stencil_written) {
      for (uint32_t row = row_first; row < row_end; ++row) {
        MarkTileStencil(key.base_tiles + row * key.pitch_tiles + column_first,
                        column_end - column_first, true);
      }
    }
  }
  Count("depth_overwrite_draw");
  return true;
}

void Fh1NativeExecutor::ClaimOverwrittenDepthTiles(const SurfaceKey& key,
                                                   const std::array<int32_t, 4>& rect,
                                                   bool stencil_overwritten) {
  const uint32_t msaa_x_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k4X));
  const uint32_t msaa_y_log2 = uint32_t(key.msaa >= uint32_t(xenos::MsaaSamples::k2X));
  const uint32_t tile_width = xenos::kEdramTileWidthSamples >> msaa_x_log2;
  const uint32_t tile_height = xenos::kEdramTileHeightSamples >> msaa_y_log2;
  const uint32_t column_first = (uint32_t(rect[0]) + tile_width - 1) / tile_width;
  const uint32_t column_end = std::min(uint32_t(rect[2]) / tile_width, key.pitch_tiles);
  const uint32_t row_first = (uint32_t(rect[1]) + tile_height - 1) / tile_height;
  const uint32_t row_end = uint32_t(rect[3]) / tile_height;
  if (column_first >= column_end || row_first >= row_end) return;
  const uint32_t packed_key = key.Pack();
  Surface* dest = FindSurface(packed_key);
  if (!dest) return;
  if (!stencil_overwritten) {
    for (uint32_t row = row_first; row < row_end; ++row) {
      for (uint32_t column = column_first; column < column_end; ++column) {
        if (tiles_.StencilNonzero(key.base_tiles + row * key.pitch_tiles + column)) return;
      }
    }
  }
  for (uint32_t row = row_first; row < row_end; ++row) {
    ClaimTiles(key.base_tiles + row * key.pitch_tiles + column_first, column_end - column_first,
               packed_key, false);
  }
  if (!stencil_overwritten && dest->stencil_nonzero) {
    const Rect clear_rect =
        HostRect({int32_t(column_first * tile_width), int32_t(row_first * tile_height),
                  int32_t(std::min(column_end * tile_width, dest->width)),
                  int32_t(std::min(row_end * tile_height, dest->height))});
    TransitionForAttachment(*dest);
    BeginSurfaceRendering(*dest, false);
    VkClearAttachment clear = {};
    clear.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
    VkClearRect vk_rect = {};
    vk_rect.rect = {{clear_rect.left, clear_rect.top},
                    {uint32_t(clear_rect.right - clear_rect.left),
                     uint32_t(clear_rect.bottom - clear_rect.top)}};
    vk_rect.layerCount = 1;
    command_processor_.deferred_command_buffer().CmdVkClearAttachments(1, &clear, 1, &vk_rect);
  }
  Count("depth_overwrite_claim");
}

bool Fh1NativeExecutor::ShouldSkipDrawForNative3dBypass(bool memexport, bool rasterization_done,
                                                        bool occlusion_query_active) const {
  if (!initialized_ || (!native_3d_bypass_frame_ && !native_full_bypass_frame_)) return false;
  if (memexport) return false;
  const bool keep_readback_targets = HasReadbackTargetsConfigured();
  if (native_full_bypass_frame_ && !keep_readback_targets) return true;
  if (!native_full_bypass_frame_ && occlusion_query_active) return false;
  if (!rasterization_done) return true;
  const auto color_info =
      register_file_.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
  const auto mode_control = register_file_.Get<reg::RB_MODECONTROL>();
  const auto depth_ctrl = register_file_.Get<reg::RB_DEPTHCONTROL>();
  const uint32_t rt0_mask = register_file_.values[XE_GPU_REG_RB_COLOR_MASK] & 0xFu;
  const bool allow_mode =
      mode_control.edram_mode == xenos::EdramMode::kColorDepth ||
      (mode_control.edram_mode == xenos::EdramMode::kDepthOnly &&
       (depth_ctrl.stencil_enable || (keep_readback_targets && depth_ctrl.z_write_enable)));
  if (color_info.color_format == xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10) {
    if (native_full_bypass_frame_) return true;
    if (!allow_mode) return true;
    if (rt0_mask == 0u && !depth_ctrl.stencil_enable && !depth_ctrl.z_write_enable) {
      return true;  // Zero-effect HUD/state draw; avoids pointless PrepareTargets/BindTargets.
    }
    return false;  // Main HUD overlay pass (captured into Transmittance-Alpha RT).
  }
  const bool is_rgba8 =
      color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8 ||
      color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
  if (is_rgba8 && allow_mode &&
      (rt0_mask != 0u || depth_ctrl.stencil_enable || depth_ctrl.z_write_enable)) {
    return false;  // Keep UI4 custom renderer RTTs (minimap/badges) and GPU->CPU readback targets.
  }
  return true;
}

bool Fh1NativeExecutor::IsFm3SceneCompositePixelShader(const VulkanShader* pixel_shader) const {
  if (!pixel_shader || REXCVAR_GET(fh1_hud_pass) != "fm3") return false;
  const std::string& listed = REXCVAR_GET(fh1_hud_scene_pixel_shader);
  if (listed.empty()) return false;
  return std::strtoull(listed.c_str(), nullptr, 16) == pixel_shader->ucode_data_hash();
}

void Fh1NativeExecutor::PrepareTargets(const Fh1DrawInfo& draw) {
  if (!initialized_) return;
  native_3d_skip_draw_ = false;
  native_hud_transmittance_draw_ = false;
  fm3_scene_composite_draw_ = false;
  if (native_3d_bypass_frame_) {
    if (ShouldSkipDrawForNative3dBypass(draw.memexport, draw.rasterization_done,
                                        draw.occlusion_query_active)) {
      native_3d_skip_draw_ = true;
      pending_targets_valid_ = false;
      Count("native_3d_bypass_skip_draw");
      return;
    }
    const auto color_info =
        register_file_.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
    const bool is_hud_rt =
        color_info.color_format == xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10;
    if (!native_full_bypass_frame_ && !draw.memexport && is_hud_rt) {
      native_hud_transmittance_draw_ = true;
      hud_draw_ = true;
    }
  }
  const bool enabled = REXCVAR_GET(fh1_shared_depth_alias);
  if (enabled != shared_depth_alias_enabled_) {
    shared_depth_alias_enabled_ = enabled;
    for (auto& memo : prepare_memos_) memo = {};
    for (auto& recent : recent_prepares_) recent = {};
  }
  shared_depth_alias_draw_ = false;
  const auto depth_control = draw.normalized_depth_control;
  const bool reads_depth = depth_control.z_enable &&
      depth_control.zfunc != xenos::CompareFunction::kAlways &&
      depth_control.zfunc != xenos::CompareFunction::kNever;
  const auto window = register_file_.Get<reg::PA_SC_WINDOW_OFFSET>();
  const bool untile_shifted = UntileSurface() &&
      (window.window_x_offset || window.window_y_offset);
  if (enabled && !single_sample_msaa_ && !two_sample_msaa_ && !untile_shifted &&
      !draw.memexport && !draw.occlusion_query_active && !reads_depth &&
      (register_file_[XE_GPU_REG_PA_SC_AA_MASK] & 0xFFFF) == 0xFFFF &&
      (!draw.pixel_shader || !draw.pixel_shader->writes_depth()) && draw.rasterization_done &&
      (draw.normalized_depth_control.z_enable || draw.normalized_depth_control.stencil_enable)) {
    const auto surface = register_file_.Get<reg::RB_SURFACE_INFO>();
    const auto depth = register_file_.Get<reg::RB_DEPTH_INFO>();
    shared_depth_alias_draw_ = surface.msaa_samples == xenos::MsaaSamples::k4X &&
        Fh1PitchTiles(surface.surface_pitch, uint32_t(surface.msaa_samples)) == 16 &&
        depth.depth_base == 0 && depth.depth_format == xenos::DepthRenderTargetFormat::kD24FS8;
    if (shared_depth_alias_draw_ && draw.pixel_shader) {
      uint32_t position;
      const uint32_t interpolators = draw.pixel_shader->GetInterpolatorInputMask(
          register_file_.Get<reg::SQ_PROGRAM_CNTL>(),
          register_file_.Get<reg::SQ_CONTEXT_MISC>(), position);
      const auto color = register_file_.Get<reg::RB_COLORCONTROL>();
      // Position generation and texture derivatives still use the shader's global scale.
      shared_depth_alias_draw_ = !interpolators && position == UINT32_MAX &&
          !draw.pixel_shader->uses_texture_fetch_instruction_results() &&
          !draw.pixel_shader->kills_pixels() && !color.alpha_test_enable &&
          !color.alpha_to_mask_enable;
    }
  }
  // The extent estimate reads vertices when clipping is off.
  const bool memo_allowed = draw.state_epoch && !draw.memexport && !shared_depth_alias_draw_ &&
                            !register_file_.Get<reg::PA_CL_CLIP_CNTL>().clip_disable;
  PrepareMemo& memo =
      prepare_memos_[draw.state_is_hash ? (draw.state_epoch >> 40) & (std::size(prepare_memos_) - 1)
                                        : 0];
  ++prepare_calls_;
  if (memo_allowed && memo.state_epoch == draw.state_epoch &&
      memo.vertex_shader == draw.vertex_shader &&
      memo.depth_control == draw.normalized_depth_control.value &&
      memo.color_mask == draw.normalized_color_mask &&
      memo.rasterization_done == draw.rasterization_done &&
      memo.generation == tiles_.generation()) {
    ++prepare_memo_hits_;
    pending_targets_valid_ = true;
    pending_used_bits_ = memo.used_bits;
    std::memcpy(pending_keys_, memo.keys, sizeof(memo.keys));
    return;
  }
  PrepareTargetsImpl(draw);
  const bool may_overwrite_depth =
      pending_used_bits_ == 1 && draw.normalized_depth_control.z_enable &&
      draw.normalized_depth_control.z_write_enable &&
      draw.normalized_depth_control.zfunc == xenos::CompareFunction::kAlways;
  if (memo_allowed && !may_overwrite_depth) {
    memo.state_epoch = draw.state_epoch;
    memo.vertex_shader = draw.vertex_shader;
    memo.depth_control = draw.normalized_depth_control.value;
    memo.color_mask = draw.normalized_color_mask;
    memo.rasterization_done = draw.rasterization_done;
    memo.generation = tiles_.generation();
    memo.used_bits = pending_used_bits_;
    std::memcpy(memo.keys, pending_keys_, sizeof(memo.keys));
  } else {
    memo.state_epoch = 0;
  }
}

void Fh1NativeExecutor::PrepareTargetsImpl(const Fh1DrawInfo& draw) {
  pending_targets_valid_ = true;
  pending_used_bits_ = 0;
  if (draw.memexport) return;
  const RegisterFile& regs = register_file_;
  const auto surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t msaa = uint32_t(surface_info.msaa_samples);
  const uint32_t pitch_tiles = Fh1PitchTiles(surface_info.surface_pitch, msaa);
  uint32_t used_bits = 0;
  SurfaceKey* keys = pending_keys_;
  if (draw.rasterization_done && pitch_tiles) {
    if (draw.normalized_depth_control.z_enable || draw.normalized_depth_control.stencil_enable) {
      const auto depth_info = regs.Get<reg::RB_DEPTH_INFO>();
      keys[0] = MakeDepthKey(depth_info.depth_base, pitch_tiles, msaa, depth_info.depth_format);
      used_bits |= 1;
    }
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (!(draw.normalized_color_mask & (0xFu << (4 * i)))) continue;
      const auto color_info =
          regs.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[i]);
      keys[1 + i] = MakeColorKey(color_info.color_base, pitch_tiles, msaa, color_info.color_format);
      used_bits |= 1u << (1 + i);
    }
    for (uint32_t i = 1; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
      if (!(used_bits & (1u << i))) continue;
      for (uint32_t j = 0; j < 1 + xenos::kMaxColorRenderTargets; ++j) {
        if (j != i && (j == 0 || j > i) && (used_bits & (1u << j)) &&
            keys[j].base_tiles == keys[i].base_tiles) {
          used_bits &= ~(1u << j);
        }
      }
    }
  }
  shared_depth_alias_draw_ &= bool(used_bits & 1);
  pending_used_bits_ = used_bits;
  if (!used_bits) return;

  if (shared_depth_alias_draw_) {
    // The 4x samples occupy the same 2x2 EDRAM words as the 1x pixels.
    for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
      if (used_bits & (1u << i)) keys[i].msaa = uint32_t(xenos::MsaaSamples::k1X);
    }
    Count("shared_depth_alias_draw");
  }

  const uint32_t msaa_y_log2 = uint32_t(msaa >= uint32_t(xenos::MsaaSamples::k2X));
  auto length_for_height = [&](uint32_t height) {
    return ((height << msaa_y_log2) + xenos::kEdramTileHeightSamples - 1) /
           xenos::kEdramTileHeightSamples * pitch_tiles;
  };
  const uint32_t surface_height = SurfaceHeight(pitch_tiles, msaa);
  const bool depth_stencil_written =
      (used_bits & 1) && DrawMayWriteNonzeroStencil(draw.normalized_depth_control);
  const bool may_overwrite_depth =
      used_bits == 1 && draw.normalized_depth_control.z_enable &&
      draw.normalized_depth_control.z_write_enable &&
      draw.normalized_depth_control.zfunc == xenos::CompareFunction::kAlways;
  PrepareSignature signature;
  signature.generation = tiles_.generation();
  signature.used_bits = used_bits;
  signature.stencil_written = depth_stencil_written;
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (used_bits & (1u << i)) signature.keys[i] = keys[i].Pack();
  }
  // With no tile changed since a recent preparation of the same targets, a
  // claim no longer than that one is already in place; when that one covered
  // the whole surface, the draw's extent need not even be estimated. Draws
  // alternating between a few target sets all hit.
  const PrepareSignature* same_targets = nullptr;
  if (!may_overwrite_depth) {
    for (const PrepareSignature& recent : recent_prepares_) {
      if (recent.length_tiles && signature.SameTargets(recent)) {
        same_targets = &recent;
        break;
      }
    }
  }
  if (same_targets && same_targets->length_tiles >= length_for_height(surface_height)) return;
  const uint32_t height_used =
      std::min(surface_height, draw.vertex_shader
                                   ? draw_extent_estimator_.EstimateMaxY(true, *draw.vertex_shader)
                                   : surface_height);
  const uint32_t length_tiles_32bpp = length_for_height(height_used);
  signature.length_tiles = length_tiles_32bpp;
  if (same_targets && length_tiles_32bpp <= same_targets->length_tiles) return;

  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if ((used_bits & (1u << i)) &&
        !GetOrCreateSurface(keys[i], height_used * draw_coordinate_scale())) {
      used_bits &= ~(1u << i);
    }
  }
  pending_used_bits_ = used_bits;
  if (depth_stencil_written && (used_bits & 1)) {
    if (Surface* depth_surface = FindSurface(keys[0].Pack())) {
      depth_surface->stencil_nonzero = true;
      depth_surface->stencil_uniform = false;
    }
  }
  std::vector<std::pair<uint32_t, uint32_t>> bases;
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (used_bits & (1u << i)) bases.emplace_back(keys[i].base_tiles, i);
  }
  std::sort(bases.begin(), bases.end());
  bool stencil_overwritten = false;
  const bool depth_overwritten =
      used_bits == 1 &&
      depth_overwrite_.Derive(draw, REXCVAR_GET(half_pixel_offset), stencil_overwritten);
  for (size_t i = 0; i < bases.size(); ++i) {
    const SurfaceKey& key = keys[bases[i].second];
    const uint32_t next_base = i + 1 < bases.size()
                                   ? bases[i + 1].first
                                   : xenos::kEdramTileCount + bases[0].first;
    const uint32_t length =
        std::min(length_tiles_32bpp << uint32_t(key.Is64bpp()), next_base - key.base_tiles);
    if (depth_overwritten &&
        ClaimDepthOverwriteTiles(key, length, stencil_overwritten, depth_stencil_written)) {
      continue;
    }
    if (native_hud_transmittance_draw_ && !key.is_depth) {
      // Main HUD draws target hud_transmittance_image_, never EDRAM color RT0.
      continue;
    }
    ClaimTiles(key.base_tiles, length, key.Pack());
    if (!key.is_depth || depth_stencil_written) MarkTileStencil(key.base_tiles, length, true);
  }
  FlushTransfers();
  if (used_bits == signature.used_bits && !may_overwrite_depth) {
    // Entries of an older generation never match, so no invalidation is
    // needed; the same targets take their old entry's place.
    signature.generation = tiles_.generation();
    PrepareSignature* slot = nullptr;
    for (PrepareSignature& recent : recent_prepares_) {
      if (recent.used_bits == signature.used_bits &&
          !std::memcmp(recent.keys, signature.keys, sizeof(signature.keys))) {
        slot = &recent;
        break;
      }
    }
    if (!slot) {
      slot = &recent_prepares_[recent_prepare_next_++ % std::size(recent_prepares_)];
    }
    *slot = signature;
  }
}

bool Fh1NativeExecutor::BindTargets(VulkanRenderTargetCache::RenderPassKey& key_out) {
  key_out = VulkanRenderTargetCache::RenderPassKey();
  bound_bits_ = 0;
  attachment_barriers_skipped_ = false;
  if (!initialized_ || native_3d_skip_draw_) return false;
  if (!pending_targets_valid_) {
    Skip("draw_targets_not_prepared");
    return false;
  }
  const uint32_t used_bits = pending_used_bits_;
  const SurfaceKey* keys = pending_keys_;
  uint64_t rendering_id = DrawRenderingId(used_bits);
  if (native_hud_transmittance_draw_ && (used_bits & 0b10)) {
    Surface* rt0 = FindSurface(keys[1].Pack());
    const uint32_t hw = rt0 ? rt0->width * scale_ : 1280u * scale_;
    const uint32_t hh = rt0 ? rt0->image_height * scale_ : 720u * scale_;
    if (!EnsureHudTransmittance(hw, hh)) {
      native_hud_transmittance_draw_ = false;
    } else {
      rendering_id ^= 0x5A5A5A5A5A5A5A5Aull;
      rendering_id |= 1ull;
    }
  }
  key_out.msaa_samples = single_sample_msaa_ || shared_depth_alias_draw_
                             ? xenos::MsaaSamples::k1X
                             : register_file_.Get<reg::RB_SURFACE_INFO>().msaa_samples;
  if (two_sample_msaa_ && key_out.msaa_samples == xenos::MsaaSamples::k4X) {
    key_out.msaa_samples = xenos::MsaaSamples::k2X;
  }
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (!(used_bits & (1u << i))) continue;
    if (i == 1 && native_hud_transmittance_draw_) {
      TransitionForAttachment(hud_transmittance_, rendering_id);
      key_out.color_0_view_format = xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT;
      bound_bits_ |= 1u << i;
      continue;
    }
    Surface* surface = FindSurface(keys[i].Pack());
    if (!surface) {
      Skip("draw_surface_create");
      return false;
    }
    TransitionForAttachment(*surface, rendering_id);
    switch (i) {
      case 0:
        key_out.depth_format = xenos::DepthRenderTargetFormat(keys[0].format);
        break;
      case 1:
        key_out.color_0_view_format = xenos::ColorRenderTargetFormat(keys[1].format);
        break;
      case 2:
        key_out.color_1_view_format = xenos::ColorRenderTargetFormat(keys[2].format);
        break;
      case 3:
        key_out.color_2_view_format = xenos::ColorRenderTargetFormat(keys[3].format);
        break;
      case 4:
        key_out.color_3_view_format = xenos::ColorRenderTargetFormat(keys[4].format);
        break;
    }
    bound_bits_ |= 1u << i;
  }
  key_out.depth_and_color_used = bound_bits_;
  // Every used surface was bound, so this is the bound surfaces' scope.
  bound_rendering_id_ = rendering_id;
  if (!used_bits) Count("draw_writes_nothing");
  draw_raster_fraction_ = 1.0f;
  const int32_t raster_percent = REXCVAR_GET(fh1_debug_raster_percent);
  if (raster_percent > 0 && raster_percent < 100 && !shared_depth_alias_draw_) {
    const std::string pitches = "," + REXCVAR_GET(fh1_debug_raster_pitches) + ",";
    for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
      if ((bound_bits_ & (1u << i)) &&
          pitches.find("," + std::to_string(keys[i].pitch_tiles) + ",") != std::string::npos) {
        draw_raster_fraction_ = float(raster_percent) * 0.01f;
        Count("draw_raster_fraction");
        break;
      }
    }
  }
  draw_shading_rate_ = {1, 1};
  if (!coarse_shading_.empty()) {
    const uint64_t id = rendering_id;
    auto it = shading_rate_by_rendering_.find(id);
    if (it == shading_rate_by_rendering_.end()) {
      std::string label;
      for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
        if (bound_bits_ & (1u << i)) label += (label.empty() ? "" : "+") + keys[i].Describe();
      }
      VkExtent2D rate = {1, 1};
      for (const auto& [rendering, entry_rate] : coarse_shading_) {
        if (rendering == label) rate = entry_rate;
      }
      it = shading_rate_by_rendering_.emplace(id, rate).first;
    }
    draw_shading_rate_ = it->second;
  }
  return true;
}

void Fh1NativeExecutor::UpdateCoarseShading() {
  const std::string spec = command_processor_.GetVulkanDevice()->properties().pipelineFragmentShadingRate
                               ? REXCVAR_GET(fh1_coarse_shading)
                               : std::string();
  if (spec == coarse_shading_spec_) return;
  coarse_shading_spec_ = spec;
  coarse_shading_.clear();
  shading_rate_by_rendering_.clear();
  size_t start = 0;
  while (start < spec.size()) {
    size_t end = spec.find(',', start);
    if (end == std::string::npos) end = spec.size();
    const std::string entry = spec.substr(start, end - start);
    start = end + 1;
    const size_t equals = entry.rfind('=');
    const size_t times = entry.rfind('x');
    if (equals == std::string::npos || times == std::string::npos || times < equals) continue;
    const uint32_t width = uint32_t(std::atoi(entry.c_str() + equals + 1));
    const uint32_t height = uint32_t(std::atoi(entry.c_str() + times + 1));
    auto valid = [](uint32_t size) { return size == 1 || size == 2 || size == 4; };
    if (!valid(width) || !valid(height)) continue;
    coarse_shading_.emplace_back(entry.substr(0, equals), VkExtent2D{width, height});
  }
}

uint64_t Fh1NativeExecutor::DrawRenderingId(uint32_t used_bits) const {
  // The scope is identified by the bound surfaces.
  uint64_t id = 0x9E3779B97F4A7C15ull;
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (!(used_bits & (1u << i))) continue;
    id = (id ^ (uint64_t(pending_keys_[i].Pack()) + i)) * 0x100000001B3ull;
  }
  id &= ~(uint64_t(1) << 63);
  return id | 1;
}

bool Fh1NativeExecutor::BeginShaderDiscovery() {
  const auto& dir = REXCVAR_GET(vulkan_shader_discovery_dir);
  if (dir.empty() || REXCVAR_GET(vulkan_shader_discovery_frame) <= 0) return false;
  if (frame_ != uint64_t(REXCVAR_GET(vulkan_shader_discovery_frame))) {
    if (shader_discovery_draws_.is_open()) shader_discovery_draws_.close();
    if (shader_discovery_resolves_.is_open()) shader_discovery_resolves_.close();
    return false;
  }
  const auto root = rex::to_path(dir);
  if (!shader_discovery_started_) {
    shader_discovery_started_ = true;
    std::error_code error;
    std::filesystem::create_directories(root, error);
    if (!error) {
      shader_discovery_draws_.open(root / "draws.jsonl", std::ios::trunc);
      shader_discovery_resolves_.open(root / "resolves.jsonl", std::ios::trunc);
    }
    if (!shader_discovery_draws_.is_open() || !shader_discovery_resolves_.is_open()) {
      REXGPU_WARN("Cannot write shader discovery to {}", dir);
    }
  }
  return shader_discovery_draws_.is_open() && shader_discovery_resolves_.is_open();
}

void Fh1NativeExecutor::DiscoverShaderDraw(const VulkanShader::VulkanTranslation* vertex,
                                          const VulkanShader::VulkanTranslation* pixel,
                                          uint32_t texture_mask, const Fh1DrawInfo& draw,
                                          bool suppressed) {
  if (!BeginShaderDiscovery()) return;
  const auto root = rex::to_path(REXCVAR_GET(vulkan_shader_discovery_dir));
  auto capture = [&](const VulkanShader::VulkanTranslation* translation) {
    if (!translation || !translation->is_valid()) return std::string();
    const auto& bytes = translation->replaced_binary().empty()
                            ? translation->translated_binary() : translation->replaced_binary();
    const auto name = VulkanShaderOverrideFilename(translation->shader().ucode_data_hash(),
                                                    translation->modification(), bytes);
    if (shader_discovery_written_.insert(name).second) {
      std::ofstream out(root / name, std::ios::binary);
      if (!out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size())) {
        REXGPU_WARN("Cannot write discovered shader {}", name);
        return std::string();
      }
    }
    return name;
  };
  const auto vs = capture(vertex), ps = capture(pixel);
  shader_discovery_draws_ << fmt::format(
      "{{\"frame\":{},\"index\":{},\"vertex\":\"{}\",\"pixel\":\"{}\",\"hud\":{},"
      "\"probe_shader\":\"{:016X}\",\"probe_rendering\":{},\"probe_on\":{},"
      "\"draw_pixel\":\"{:016X}\",\"suppressed\":{},\"surfaces\":[",
      frame_, shader_discovery_draw_index_++, vs, ps, hud_draw_,
      REXCVAR_GET(fh1_debug_skip_pixel_shader), debug_skip_rendering_,
      REXCVAR_GET(fh1_debug_skip_rendering_draws),
      draw.pixel_shader ? draw.pixel_shader->ucode_data_hash() : 0, suppressed);
  bool first = true;
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (!(bound_bits_ & (1u << i))) continue;
    const auto& key = pending_keys_[i];
    const auto* surface = FindSurface(key.Pack());
    if (!surface) continue;
    shader_discovery_draws_ << fmt::format(
        "{}{{\"slot\":{},\"key\":\"{:08X}\",\"depth\":{},\"base_tiles\":{},"
        "\"pitch_tiles\":{},\"format\":{},\"width\":{},\"height\":{},\"samples\":{}}}",
        first ? "" : ",", i, key.Pack(), key.is_depth, key.base_tiles, key.pitch_tiles,
        key.format, surface->width * scale_, surface->image_height * scale_, surface->samples);
    first = false;
  }
  shader_discovery_draws_ << "],\"textures\":[";
  first = true;
  for (uint32_t slot = 0; slot < 32; ++slot) {
    if (!(texture_mask & (1u << slot))) continue;
    const auto fetch = register_file_.GetTextureFetch(slot);
    const bool valid = fetch.type == xenos::FetchConstantType::kTexture ||
        (fetch.type == xenos::FetchConstantType::kInvalidTexture &&
         REXCVAR_GET(gpu_allow_invalid_fetch_constants));
    shader_discovery_draws_ << fmt::format("{}{{\"slot\":{},\"valid\":{}", first ? "" : ",",
                                           slot, valid);
    if (valid) {
      uint32_t width, height, layers, base, mips, mip_min, mip_max;
      texture_util::GetSubresourcesFromFetchConstant(fetch, &width, &height, &layers, &base,
                                                      &mips, &mip_min, &mip_max);
      const auto ranges = config_.textures->GetActiveTextureGuestRanges(slot);
      shader_discovery_draws_ << fmt::format(
          ",\"base\":{},\"base_length\":{},\"mips\":{},\"mips_length\":{},"
          "\"width\":{},\"height\":{},\"layers\":{},"
          "\"format\":{},\"dimension\":{},\"pitch\":{},\"tiled\":{},\"packed_mips\":{},"
          "\"mip_min\":{},\"mip_max\":{}",
          base << 12, ranges[0].second, mips << 12, ranges[1].second,
          width + 1, height + 1, layers + 1, uint32_t(fetch.format),
          uint32_t(fetch.dimension), uint32_t(fetch.pitch) << 5, bool(fetch.tiled),
          bool(fetch.packed_mips), mip_min, mip_max);
    }
    shader_discovery_draws_ << "}";
    first = false;
  }
  shader_discovery_draws_ << "]}\n";
}

void Fh1NativeExecutor::DiscoverShaderResolve(const CopyPlan& plan, uint32_t address,
                                             uint32_t length, uint32_t untile_band) {
  if (!BeginShaderDiscovery()) return;
  shader_discovery_resolves_ << fmt::format(
      "{{\"frame\":{},\"after_draw\":{},\"address\":{},\"length\":{},\"base\":{},"
      "\"pitch\":{},\"format\":{},\"sample_select\":{},\"dest_info\":{},"
      "\"untile_band\":{},\"resolve_key\":\"{:08X}\","
      "\"rect\":[{},{},{},{}],\"sources\":[",
      frame_, shader_discovery_draw_index_, address, length, plan.dest_base, plan.dest_pitch,
      uint32_t(plan.info.copy_dest_info.copy_dest_format), plan.sample_select, plan.dest_info,
      untile_band,
      plan.resolve_key.Pack(), plan.x0, plan.y0, plan.x1, plan.y1);
  bool first = true;
  for (const auto& source : plan.sources) {
    shader_discovery_resolves_ << fmt::format(
        "{}{{\"key\":\"{:08X}\",\"rect\":[{},{},{},{}]}}", first ? "" : ",",
        source.surface->key.Pack(), source.rect.left, source.rect.top, source.rect.right,
        source.rect.bottom);
    first = false;
  }
  shader_discovery_resolves_ << "]}\n";
}

void Fh1NativeExecutor::BeginDrawRendering() {
  // Pending clears of the draw's surfaces are folded into its rendering.
  Surface* bound[1 + xenos::kMaxColorRenderTargets] = {};
  uint32_t clear_width = UINT32_MAX, clear_height = UINT32_MAX;
  bool clears = false;
  if (pending_clear_surfaces_) {
    for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
      if (!(bound_bits_ & (1u << i))) continue;
      bound[i] = FindSurface(pending_keys_[i].Pack());
      if (!bound[i]) continue;
      clears |= !bound[i]->pending_clears.empty();
      clear_width = std::min(clear_width, bound[i]->width * scale_);
      clear_height = std::min(clear_height, bound[i]->image_height * scale_);
    }
    if (clears) {
      FoldPendingClears(bound, clear_width, clear_height, nullptr, nullptr, true);
    }
  }
  const uint64_t bound_id = bound_rendering_id_;
  if (command_processor_.IsFh1RenderingOpen(bound_id)) {
    // The draw continues the open rendering unless pending barriers end it;
    // then it begins anew below as before.
    command_processor_.SubmitBarriers(false);
    if (command_processor_.IsFh1RenderingOpen(bound_id)) {
      const int32_t split = REXCVAR_GET(fh1_debug_rendering_split_draws);
      if (split <= 0 || ++rendering_draws_ < uint32_t(split)) {
        attachment_barriers_skipped_ = false;
        rendering_id_ = bound_id;
        if (clears) FoldPendingClears(bound, clear_width, clear_height, nullptr, nullptr, false);
        return;
      }
      command_processor_.EndRenderPass();
      Count("debug_rendering_split");
      // Ordered after the previous instance like any rendering break.
      attachment_barriers_skipped_ = true;
    }
  }
  rendering_draws_ = 0;
  VkRenderingAttachmentInfo colors[xenos::kMaxColorRenderTargets] = {};
  VkRenderingAttachmentInfo depth = {};
  uint32_t color_count = 0;
  uint32_t width = UINT32_MAX, height = UINT32_MAX;
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (!(bound_bits_ & (1u << i))) continue;
    if (i == 1 && native_hud_transmittance_draw_ && hud_transmittance_.view != VK_NULL_HANDLE) {
      VkRenderingAttachmentInfo& attachment = colors[0];
      attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      attachment.imageView = hud_transmittance_.view;
      attachment.imageLayout = hud_transmittance_.layout;
      attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      if (!hud_transmittance_cleared_) {
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        hud_transmittance_cleared_ = true;
      } else {
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      }
      hud_transmittance_has_draws_ = true;
      attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      color_count = 1;
      width = std::min(width, hud_transmittance_.width);
      height = std::min(height, hud_transmittance_.height);
      continue;
    }
    Surface* surface = FindSurface(pending_keys_[i].Pack());
    if (!surface) continue;
    VkRenderingAttachmentInfo& attachment = i ? colors[i - 1] : depth;
    attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    attachment.imageView = surface->view;
    attachment.imageLayout = surface->layout;
    attachment.resolveMode = VK_RESOLVE_MODE_NONE;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    {
      static const int32_t debug_ops = REXCVAR_GET(fh1_debug_attachment_ops);
      if (debug_ops & 1) attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      if (((debug_ops & 2) && surface->samples > 1) || ((debug_ops & 4) && !i)) {
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      }
    }
    if (i) color_count = i;
    width = std::min(width, surface->width * scale_);
    height = std::min(height, surface->image_height * scale_);
  }
  if (width == UINT32_MAX) {
    // No attachments: the surface pitch bounds the draw.
    const auto surface_info = register_file_.Get<reg::RB_SURFACE_INFO>();
    const uint32_t msaa = uint32_t(surface_info.msaa_samples);
    const uint32_t pitch_tiles = std::max(Fh1PitchTiles(surface_info.surface_pitch, msaa), 1u);
    const uint32_t msaa_x_log2 = uint32_t(msaa >= uint32_t(xenos::MsaaSamples::k4X));
    width = pitch_tiles * (xenos::kEdramTileWidthSamples >> msaa_x_log2) * scale_;
    height = SurfaceHeight(pitch_tiles, msaa) * scale_;
  }
  const uint64_t id = bound_id;
  if (attachment_barriers_skipped_) {
    attachment_barriers_skipped_ = false;
    // Pending barriers (such as texture loads) end the rendering.
    command_processor_.SubmitBarriers(false);
    if (!command_processor_.IsFh1RenderingOpen(id)) {
      // Writes in another rendering instance are ordered by a barrier.
      Count("draw_attachment_barrier_late");
      for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
        if (!(bound_bits_ & (1u << i))) continue;
        if (i == 1 && native_hud_transmittance_draw_ && hud_transmittance_.image != VK_NULL_HANDLE) {
          TransitionForAttachment(hud_transmittance_);
          continue;
        }
        if (Surface* surface = FindSurface(pending_keys_[i].Pack())) {
          TransitionForAttachment(*surface);
        }
      }
    }
  }
  VkRenderingInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  info.renderArea.extent = {width, height};
  info.layerCount = 1;
  info.colorAttachmentCount = color_count;
  info.pColorAttachments = color_count ? colors : nullptr;
  if (bound_bits_ & 1) {
    info.pDepthAttachment = &depth;
    info.pStencilAttachment = &depth;
  }
  if (clears) FoldPendingClears(bound, clear_width, clear_height, colors, &depth, true);
  rendering_id_ = id;
  const auto& skip_renderings = REXCVAR_GET(fh1_debug_skip_renderings);
  if (gpu_query_pool_ != VK_NULL_HANDLE || !skip_renderings.empty()) {
    std::string label;
    for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
      if (bound_bits_ & (1u << i)) label += (label.empty() ? "" : "+") + pending_keys_[i].Describe();
    }
    if (label.empty()) label = "none";
    debug_skip_rendering_ = !skip_renderings.empty() &&
        ("," + skip_renderings + ",").find("," + label + ",") != std::string::npos;
    if (gpu_query_pool_ != VK_NULL_HANDLE) GpuMarkRendering(GpuLabel(label));
  }
  if (vis_frame_) VisMarkRendering();
  command_processor_.SubmitBarriersAndBeginFh1Rendering(info, id);
  if (clears) FoldPendingClears(bound, clear_width, clear_height, nullptr, nullptr, false);
}

bool Fh1NativeExecutor::DebugSkipRenderingDraw(const Fh1DrawInfo& draw) {
  if (!debug_skip_rendering_ || !REXCVAR_GET(fh1_debug_skip_rendering_draws)) return false;
  const uint64_t shader = REXCVAR_GET(fh1_debug_skip_pixel_shader);
  if (shader && (!draw.pixel_shader || draw.pixel_shader->ucode_data_hash() != shader)) return false;
  if (draw.memexport || draw.occlusion_query_active) {
    Count("debug_rendering_draw_preserved");
    return false;
  }
  Count("debug_rendering_draw_skipped");
  return true;
}

void Fh1NativeExecutor::NativeDrawIssued(const Fh1DrawInfo& draw) {
  if (!initialized_) return;
  if (inspection_) {
    for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
      if (bound_bits_ & (1u << i)) ++inspection_draws_[pending_keys_[i].Pack()];
    }
  }
  pending_targets_valid_ = false;
  if (draw.occlusion_query_active) Count("draw_in_occlusion_query");
  ++draws_;
}

void Fh1NativeExecutor::ClearSurfaceRect(Surface& surface, const Rect& guest_rect,
                                         uint32_t clear_value, uint32_t clear_value_lo) {
  if (REXCVAR_GET(fh1_debug_skip_clears)) return;
  const Rect rect = HostRect(guest_rect);
  VkClearAttachment clear = {};
  if (surface.key.is_depth) {
    const uint32_t depth_bits = (clear_value >> 8) & 0xFFFFFF;
    clear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    clear.clearValue.depthStencil.depth =
        xenos::DepthRenderTargetFormat(surface.key.format) ==
                xenos::DepthRenderTargetFormat::kD24FS8
            ? xenos::Float20e4To32(depth_bits) * 0.5f
            : xenos::UNorm24To32(depth_bits);
    const uint8_t clear_stencil = uint8_t(clear_value & 0xFF);
    clear.clearValue.depthStencil.stencil = clear_stencil;
    const bool full_clear =
        guest_rect.left <= 0 && guest_rect.top <= 0 &&
        guest_rect.right >= int32_t(surface.width) &&
        guest_rect.bottom >= int32_t(surface.image_height);
    if (full_clear) {
      surface.stencil_uniform = true;
      surface.stencil_uniform_value = clear_stencil;
      surface.stencil_nonzero = clear_stencil != 0;
    } else {
      surface.stencil_nonzero |= clear_stencil != 0;
      if (surface.stencil_uniform && surface.stencil_uniform_value != clear_stencil) {
        surface.stencil_uniform = false;
      }
    }
  } else {
    clear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    float* color = clear.clearValue.color.float32;
    switch (xenos::ColorRenderTargetFormat(surface.key.format)) {
      case xenos::ColorRenderTargetFormat::k_8_8_8_8:
      case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
        for (uint32_t i = 0; i < 4; ++i) {
          color[i] = float((clear_value >> (8 * i)) & 0xFF) / 255.0f;
        }
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10:
        for (uint32_t i = 0; i < 3; ++i) {
          color[i] = float((clear_value >> (10 * i)) & 0x3FF) / 1023.0f;
        }
        color[3] = float(clear_value >> 30) / 3.0f;
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
        for (uint32_t i = 0; i < 3; ++i) {
          color[i] = xenos::Float7e3To32((clear_value >> (10 * i)) & 0x3FF);
        }
        color[3] = float(clear_value >> 30) / 3.0f;
        break;
      case xenos::ColorRenderTargetFormat::k_32_FLOAT:
        std::memcpy(&color[0], &clear_value, sizeof(float));
        break;
      case xenos::ColorRenderTargetFormat::k_16_16:
      case xenos::ColorRenderTargetFormat::k_16_16_16_16:
      case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT: {
        const bool is_float =
            surface.key.format == uint32_t(xenos::ColorRenderTargetFormat::k_16_16_FLOAT) ||
            surface.key.format == uint32_t(xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT);
        const uint32_t words[2] = {surface.key.Is64bpp() ? clear_value_lo : clear_value,
                                   clear_value};
        for (uint32_t i = 0; i < (surface.key.Is64bpp() ? 4u : 2u); ++i) {
          const uint16_t bits = uint16_t(words[i >> 1] >> (16 * (i & 1)));
          color[i] = is_float ? HalfToFloat(bits)
                              : std::max(float(int16_t(bits)) / 32767.0f, -1.0f);
        }
        break;
      }
      case xenos::ColorRenderTargetFormat::k_32_32_FLOAT:
        std::memcpy(&color[0], &clear_value_lo, sizeof(float));
        std::memcpy(&color[1], &clear_value, sizeof(float));
        break;
      default:
        if (clear_value || clear_value_lo) return Skip("clear_format");
        break;
    }
  }
  VkClearRect vk_rect = {};
  vk_rect.rect = {{rect.left, rect.top},
                  {uint32_t(rect.right - rect.left), uint32_t(rect.bottom - rect.top)}};
  vk_rect.layerCount = 1;
  if (surface.pending_clears.empty()) ++pending_clear_surfaces_;
  surface.pending_clears.push_back({clear, vk_rect});
  if (!REXCVAR_GET(fh1_fold_clears)) FlushPendingClears(surface);
}

void Fh1NativeExecutor::FlushPendingClears(Surface& surface) {
  if (surface.pending_clears.empty()) return;
  const std::vector<Surface::PendingClear> clears = std::move(surface.pending_clears);
  surface.pending_clears.clear();
  --pending_clear_surfaces_;
  GpuTimer gpu_timer(*this, kGpuClears);
  command_processor_.Checkpoint(VulkanCommandProcessor::CheckpointKind::kClear);
  TransitionForAttachment(surface);
  BeginSurfaceRendering(surface, false);
  for (const Surface::PendingClear& pending : clears) {
    command_processor_.deferred_command_buffer().CmdVkClearAttachments(1, &pending.clear, 1,
                                                                       &pending.rect);
  }
  // Whatever renders into the surface next is ordered after the clears.
  TransitionForAttachment(surface);
  Count("clear_flushed");
}

void Fh1NativeExecutor::FoldPendingClears(Surface* const* bound, uint32_t width, uint32_t height,
                                          VkRenderingAttachmentInfo* colors,
                                          VkRenderingAttachmentInfo* depth, bool before_begin) {
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    Surface* surface = bound[i];
    if (!surface || surface->pending_clears.empty()) continue;
    auto& pending = surface->pending_clears;
    if (before_begin) {
      bool fits = true;
      for (const Surface::PendingClear& clear : pending) {
        const VkRect2D& r = clear.rect.rect;
        fits = fits && r.offset.x >= 0 && r.offset.y >= 0 &&
               uint32_t(r.offset.x) + r.extent.width <= width &&
               uint32_t(r.offset.y) + r.extent.height <= height;
      }
      if (!fits) {
        // Clears beyond the rendering's area keep a rendering of their own.
        FlushPendingClears(*surface);
        TransitionForAttachment(*surface);
        continue;
      }
      VkRenderingAttachmentInfo* attachment = i ? (colors ? &colors[i - 1] : nullptr) : depth;
      const VkRect2D& last = pending.back().rect.rect;
      if (attachment && !last.offset.x && !last.offset.y && last.extent.width == width &&
          last.extent.height == height) {
        // The last clear covers the whole rendering: it replaces the load.
        attachment->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment->clearValue = pending.back().clear.clearValue;
        pending.clear();
        --pending_clear_surfaces_;
        Count("clear_load_op");
      }
      continue;
    }
    for (const Surface::PendingClear& clear : pending) {
      VkClearAttachment attachment_clear = clear.clear;
      attachment_clear.colorAttachment = i ? i - 1 : 0;
      command_processor_.deferred_command_buffer().CmdVkClearAttachments(1, &attachment_clear, 1,
                                                                         &clear.rect);
      Count("clear_folded");
    }
    pending.clear();
    --pending_clear_surfaces_;
  }
}

bool Fh1NativeExecutor::ResolveToMemory(const SourceRect& source, const SurfaceKey& resolve_key,
                                        uint32_t sample_select, uint32_t dest_info,
                                        uint32_t dest_base, uint32_t dest_pitch,
                                        VkBuffer buffer, VkDeviceSize memory_offset,
                                        VkDeviceSize memory_range, bool unscaled_dest,
                                        VkImageView image_view, uint32_t image_row,
                                        uint32_t image_endian, VkImageView image2_view,
                                        uint32_t image2_endian) {
  GpuTimer gpu_timer(*this, kGpuResolves);
  command_processor_.Checkpoint(VulkanCommandProcessor::CheckpointKind::kResolve);
  Surface& surface = *source.surface;
  struct LabelTimer {
    Fh1NativeExecutor& executor;
    uint32_t label = UINT32_MAX, begin = UINT32_MAX;
    ~LabelTimer() {
      if (begin != UINT32_MAX) executor.GpuEnd(GpuPhase(kGpuPhases + label), begin);
    }
  } label_timer{*this};
  if (gpu_query_pool_ != VK_NULL_HANDLE) {
    label_timer.label = GpuLabel(fmt::format("R {} {}x{}", surface.key.Describe(),
                                             source.rect.right - source.rect.left,
                                             source.rect.bottom - source.rect.top));
    label_timer.begin = GpuBegin();
  }
  const bool depth = surface.key.is_depth;
  const bool msaa = surface.samples > 1;
  const uint32_t kind = SourceKind(depth, surface.key.format);
  // With a texture image, the variant that also writes it.
  if (image_view != VK_NULL_HANDLE && !image_pipelines_[kind][msaa] &&
      kImageShaders[kind][msaa].code) {
    image_pipelines_[kind][msaa] = ui::vulkan::util::CreateComputePipeline(
        command_processor_.GetVulkanDevice(), image_pipeline_layout_,
        kImageShaders[kind][msaa].code, kImageShaders[kind][msaa].size, nullptr, "main",
        command_processor_.UsePersistentVkPipelineCache());
  }
  if (image_view != VK_NULL_HANDLE && !image_pipelines_[kind][msaa]) {
    Skip("resolve_image_pipeline");
    return false;
  }
  VkPipeline pipeline = image_view != VK_NULL_HANDLE ? image_pipelines_[kind][msaa]
                                                     : GetComputePipeline(false, kind, msaa);
  const VkPipelineLayout pipeline_layout =
      image_view != VK_NULL_HANDLE ? image_pipeline_layout_ : compute_pipeline_layout_;
  if (!pipeline) {
    Skip("resolve_pipeline_create");
    return false;
  }
  VkDescriptorSet set = AllocateDescriptorSet(
      image_view != VK_NULL_HANDLE ? image_set_layout_ : compute_set_layout_);
  if (!set) {
    Skip("resolve_descriptor");
    return false;
  }
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  TransitionForSampling(surface, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  command_processor_.SubmitBarriers(true);
  VkDescriptorImageInfo images[2] = {
      {VK_NULL_HANDLE, surface.sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, surface.stencil_view ? surface.stencil_view : surface.sampled_view,
       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  VkDescriptorBufferInfo buffer_info = {buffer, memory_offset, memory_range};
  const VkDescriptorImageInfo image_info = {VK_NULL_HANDLE, image_view, VK_IMAGE_LAYOUT_GENERAL};
  // Without a second texture the binding repeats the first, never written.
  const VkDescriptorImageInfo image2_info = {
      VK_NULL_HANDLE, image2_view != VK_NULL_HANDLE ? image2_view : image_view,
      VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet writes[5] = {};
  for (uint32_t w = 0; w < 5; ++w) {
    writes[w].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[w].dstSet = set;
    writes[w].descriptorCount = 1;
  }
  writes[0].dstBinding = kBindingSource;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  writes[0].pImageInfo = &images[0];
  writes[1].dstBinding = kBindingStencil;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  writes[1].pImageInfo = &images[1];
  writes[2].dstBinding = kBindingMemory;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[2].pBufferInfo = &buffer_info;
  writes[3].dstBinding = kBindingImage;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[3].pImageInfo = &image_info;
  writes[4].dstBinding = kBindingImage2;
  writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[4].pImageInfo = &image2_info;
  vulkan_device->functions().vkUpdateDescriptorSets(
      vulkan_device->device(), image_view != VK_NULL_HANDLE ? 5 : 3, writes, 0, nullptr);
  const SurfaceKey& owner = surface.key;
  const uint32_t host_sample_mode = HostSampleMode(surface);
  const Rect rect = unscaled_dest ? source.rect : HostRect(source.rect);
  uint32_t constants[kComputeConstantCount + 3];
  constants[0] = uint32_t(rect.left) | (uint32_t(rect.top) << 16);
  constants[1] = uint32_t(rect.right - rect.left) | (uint32_t(rect.bottom - rect.top) << 16);
  constants[2] = PackLayout(resolve_key.base_tiles, resolve_key.pitch_tiles, resolve_key.msaa,
                            resolve_key.Is64bpp(), resolve_key.is_depth, resolve_key.format);
  constants[3] = PackLayout(owner.base_tiles, owner.pitch_tiles, owner.msaa, owner.Is64bpp(),
                            owner.is_depth, owner.format) |
                 (host_sample_mode << 27);
  // Reading the owner in its own layout, with the rectangle inside its pitch
  // and EDRAM, every sample is the owner's own: the shader then skips the
  // EDRAM relocation (two divisions by the pitch per sample on the GPU). 2x
  // readers selecting samples 2 or 3 step into the next row and keep it.
  {
    const uint32_t msaa_x_log2 = uint32_t(owner.msaa >= uint32_t(xenos::MsaaSamples::k4X));
    const uint32_t msaa_y_log2 = uint32_t(owner.msaa >= uint32_t(xenos::MsaaSamples::k2X));
    const uint32_t columns = owner.pitch_tiles << uint32_t(owner.Is64bpp());
    const uint32_t right_columns =
        (uint32_t(source.rect.right) << msaa_x_log2) << uint32_t(owner.Is64bpp());
    const uint32_t bottom_rows = uint32_t(source.rect.bottom) << msaa_y_log2;
    const uint32_t select = sample_select & 0xFFFFu;
    const bool select_in_pixel =
        owner.msaa != uint32_t(xenos::MsaaSamples::k2X) ||
        select == uint32_t(xenos::CopySampleSelect::k0) ||
        select == uint32_t(xenos::CopySampleSelect::k1) ||
        select == uint32_t(xenos::CopySampleSelect::k01);
    if (resolve_key.base_tiles == owner.base_tiles &&
        resolve_key.pitch_tiles == owner.pitch_tiles && resolve_key.msaa == owner.msaa &&
        resolve_key.Is64bpp() == owner.Is64bpp() && resolve_key.is_depth == owner.is_depth &&
        source.rect.left >= 0 && source.rect.top >= 0 && columns &&
        right_columns <= columns * 80 &&
        ((bottom_rows + 15) / 16) * columns <= 2048 && select_in_pixel) {
      constants[3] |= 1u << 30;
    }
  }
  // A single-sampled MSAA owner keeps one value for all of a pixel's guest
  // samples, and a reader with its MSAA and width finds each of its pixel's
  // samples in the same owner pixel: averaging 2 or 4 of them loads the same
  // texel again for the same result (v * n / n is exact), so read one.
  if (host_sample_mode == 3 && resolve_key.msaa == owner.msaa &&
      resolve_key.Is64bpp() == owner.Is64bpp()) {
    const uint32_t select = sample_select & 0xFFFFu;
    if (select >= uint32_t(xenos::CopySampleSelect::k01) &&
        select <= uint32_t(xenos::CopySampleSelect::k0123)) {
      sample_select = (sample_select & ~0xFFFFu) |
                      (select == uint32_t(xenos::CopySampleSelect::k23) ? 2u : 0u);
    }
  }
  constants[4] = sample_select;
  constants[5] = dest_info | ((scale_ - 1) << 20) | (unscaled_dest ? 1u << 22 : 0u);
  constants[6] = dest_base;
  constants[7] = dest_pitch;
  constants[8] = image_row * scale_;
  constants[9] = image_endian;
  constants[10] = image2_view != VK_NULL_HANDLE ? image2_endian | (1u << 5) : 0u;
  if (image_view != VK_NULL_HANDLE && resolve_textures_only_) {
    constants[10] |= 1u << 6;
    Count("debug_resolve_textures_only");
  }
  if (const VkPipeline specialized = GetSpecializedResolvePipeline(
          image_view != VK_NULL_HANDLE, kind, msaa, constants)) {
    pipeline = specialized;
  }
  auto& command_buffer = command_processor_.deferred_command_buffer();
  command_processor_.BindExternalComputePipeline(pipeline);
  command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                                         &set, 0, nullptr);
  command_buffer.CmdVkPushConstants(
      pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
      uint32_t(sizeof(uint32_t)) * (image_view != VK_NULL_HANDLE ? kComputeConstantCount + 3
                                                                 : kComputeConstantCount),
      constants);
  command_processor_.BeginDebugLabel(image_view != VK_NULL_HANDLE ? "fh1 resolve and texture"
                                                                  : "fh1 resolve");
  // 16x16 groups, as fh1_native_resolve_memory.cs.hlsl's Vulkan variants.
  // FR-1 census: which kinds of resolve hold the pool.
  const uint32_t rect_width = uint32_t(source.rect.right - source.rect.left);
  const uint32_t resolve_class = (msaa ? 1u : 0u) | (depth ? 2u : 0u) |
                                 (image_view != VK_NULL_HANDLE ? 4u : 0u) |
                                 (rect_width >= surface.width ? 8u : 0u);
  static constexpr const char* kClassNames[16] = {
      "resolve_class_0",  "resolve_class_1",  "resolve_class_2",  "resolve_class_3",
      "resolve_class_4",  "resolve_class_5",  "resolve_class_6",  "resolve_class_7",
      "resolve_class_8",  "resolve_class_9",  "resolve_class_10", "resolve_class_11",
      "resolve_class_12", "resolve_class_13", "resolve_class_14", "resolve_class_15"};
  counters_.Count(kClassNames[resolve_class],
                  rect_width * uint32_t(source.rect.bottom - source.rect.top));
  if (!REXCVAR_GET(fh1_debug_skip_resolve_dispatches) &&
      !((uint32_t(REXCVAR_GET(fh1_debug_skip_resolve_classes)) >> resolve_class) & 1)) {
    command_buffer.CmdVkDispatch((uint32_t(rect.right - rect.left) + 15) / 16,
                                 (uint32_t(rect.bottom - rect.top) + 15) / 16, 1);
  } else {
    Count("debug_resolve_dispatch_skipped");
  }
  command_processor_.EndDebugLabel();
  return true;
}

bool Fh1NativeExecutor::PlanCopy(CopyPlan& plan) {
  plan = CopyPlan();
  const Fh1ResolveFlags flags{config_.depth_float24_round, config_.gamma_as_unorm16,
                              config_.fixed16_truncated};
  if (!Fh1PlanResolve(register_file_, memory_, flags, plan)) return false;
  if (plan.copy) {
    GetResolveSources(plan.resolve_key, plan.x0, plan.y0, plan.x1, plan.y1, plan.sources);
  }
  return true;
}

bool Fh1NativeExecutor::NativeResolve(uint32_t& written_address, uint32_t& written_length) {
  written_address = 0;
  written_length = 0;
  if (!initialized_) return false;
  if (native_full_bypass_frame_) {
    if (!HasReadbackTargetsConfigured()) {
      Count("native_full_bypass_skip_resolve");
      return true;
    }
    // Keep RGBA8 color resolves and clears so configured GPU->CPU readback
    // targets (e.g. FM3 vinyl liveries, road strips, car thumbnails) execute
    // and write back to guest RAM; Resolve() filters exact readback sizes.
    const auto color_info =
        register_file_.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
    const auto copy_control = register_file_.Get<reg::RB_COPY_CONTROL>();
    const bool is_rgba8 =
        color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8 ||
        color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
    const bool is_readback_candidate =
        is_rgba8 && (copy_control.copy_src_select <= 3u || copy_control.color_clear_enable ||
                     copy_control.depth_clear_enable);
    if (!is_readback_candidate) {
      Count("native_full_bypass_skip_resolve");
      return true;
    }
  } else if (native_3d_bypass_frame_) {
    // Allow RGBA8 UI4 custom renderer RTT color resolves (circular minimap) and
    // HUD/small-RTT depth/stencil clears; skip all 3D scene and shadow resolves.
    const auto color_info =
        register_file_.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
    const auto copy_control = register_file_.Get<reg::RB_COPY_CONTROL>();
    const bool is_rgba8 =
        color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8 ||
        color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
    const bool is_ui_rtt_color = is_rgba8 && copy_control.copy_src_select <= 3u;
    const bool is_hud_depth_clear =
        copy_control.depth_clear_enable &&
        (color_info.color_format == xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10 ||
         is_rgba8);
    if (!is_ui_rtt_color && !is_hud_depth_clear) {
      Count("native_3d_bypass_skip_resolve");
      return true;
    }
  }
  if (!Resolve(&written_address, &written_length)) {
    return native_3d_bypass_frame_;
  }
  // At scale the resolve reads one-off captures back itself.
  if (scale_ == 1 && written_length && IsOneOffResolve(written_address, written_length)) {
    QueueResolveReadback(written_address, written_length);
  }
  if (written_length && !REXCVAR_GET(fh1_resolve_dump_dir).empty() &&
      (!REXCVAR_GET(fh1_resolve_dump_frame) ||
       frame_ == uint64_t(REXCVAR_GET(fh1_resolve_dump_frame)))) {
    DumpResolveOutput(written_address, written_length);
  }
  return true;
}

void Fh1NativeExecutor::DumpResolveOutput(uint32_t address, uint32_t length) {
  // As the D3D12 command processor's fh1_resolve_dump_dir: every resolve's
  // output bytes, waiting for the GPU after each.
  static uint32_t sequence = 0;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkBuffer buffer;
  VkDeviceMemory memory;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, length, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, buffer, memory)) {
    return;
  }
  config_.memory->Use(VulkanSharedMemory::Usage::kRead);
  command_processor_.SubmitBarriers(true);
  const VkBufferCopy region = {address, 0, length};
  command_processor_.deferred_command_buffer().CmdVkCopyBuffer(config_.memory->buffer(), buffer,
                                                               1, &region);
  command_processor_.Fh1AwaitAllQueueOperations();
  void* mapped = nullptr;
  if (dfn.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
    char name[64];
    std::snprintf(name, sizeof(name), "%05u_%08X_%u.bin", sequence++, address, length);
    std::ofstream(std::filesystem::path(REXCVAR_GET(fh1_resolve_dump_dir)) / name,
                  std::ios::binary)
        .write(static_cast<const char*>(mapped), std::streamsize(length));
    dfn.vkUnmapMemory(device, memory);
  }
  dfn.vkDestroyBuffer(device, buffer, nullptr);
  dfn.vkFreeMemory(device, memory, nullptr);
}

bool Fh1NativeExecutor::IsReadbackResolveSize(uint32_t width, uint32_t height) {
  const std::string sizes = REXCVAR_GET(fh1_readback_resolve_sizes);
  if (sizes != readback_sizes_text_) {
    readback_sizes_text_ = sizes;
    readback_sizes_.clear();
    size_t start = 0;
    while (start < sizes.size()) {
      size_t end = sizes.find(',', start);
      if (end == std::string::npos) end = sizes.size();
      uint32_t w = 0, h = 0;
      if (std::sscanf(sizes.substr(start, end - start).c_str(), "%ux%u", &w, &h) == 2) {
        readback_sizes_.push_back((uint64_t(w) << 32) | h);
      }
      start = end + 1;
    }
  }
  const uint64_t size = (uint64_t(width) << 32) | height;
  return std::find(readback_sizes_.begin(), readback_sizes_.end(), size) != readback_sizes_.end();
}

void Fh1NativeExecutor::RefreshReadbackTargetsConfigured() {
  const bool configured = !REXCVAR_GET(fh1_readback_resolve_sizes).empty() ||
                          !REXCVAR_GET(fh1_readback_enclosing_sizes).empty();
  readback_targets_configured_.store(configured, std::memory_order_release);
}

void Fh1NativeExecutor::ParseReadbackEnclosingSizesIfChanged() {
  const std::string sizes = REXCVAR_GET(fh1_readback_enclosing_sizes);
  if (sizes != readback_enclosing_text_) {
    readback_enclosing_text_ = sizes;
    readback_enclosing_sizes_.clear();
    readback_enclosings_.clear();
    size_t start = 0;
    while (start < sizes.size()) {
      size_t end = sizes.find(',', start);
      if (end == std::string::npos) end = sizes.size();
      uint32_t w = 0, h = 0;
      if (std::sscanf(sizes.substr(start, end - start).c_str(), "%ux%u", &w, &h) == 2) {
        readback_enclosing_sizes_.push_back((uint64_t(w) << 32) | h);
      }
      start = end + 1;
    }
  }
}

bool Fh1NativeExecutor::MatchesReadbackEnclosing(uint32_t image_base, uint32_t image_width,
                                                 uint32_t image_height, uint32_t extent_start,
                                                 uint32_t extent_length) {
  ParseReadbackEnclosingSizesIfChanged();
  if (readback_enclosing_sizes_.empty() || !extent_length) return false;
  const uint64_t expiry = uint64_t(REXCVAR_GET(fh1_readback_enclosing_frames));
  const uint64_t extent_end = uint64_t(extent_start) + extent_length;
  for (const ReadbackEnclosing& e : readback_enclosings_) {
    if (frame_ > e.last_frame + expiry) continue;
    if (extent_start >= e.address && extent_end <= uint64_t(e.address) + e.length &&
        e.address != image_base) {
      return !e.recurring;
    }
  }
  const uint64_t size = (uint64_t(image_width) << 32) | image_height;
  if (std::find(readback_enclosing_sizes_.begin(), readback_enclosing_sizes_.end(), size) ==
      readback_enclosing_sizes_.end()) {
    return false;
  }
  for (const ReadbackEnclosing& e : readback_enclosings_) {
    if (frame_ > e.last_frame + expiry) continue;
    if (e.address == image_base) {
      return !e.recurring;
    }
  }
  return true;
}

bool Fh1NativeExecutor::IsReadbackEnclosed(uint32_t image_base, uint32_t image_width,
                                           uint32_t image_height, uint32_t extent_start,
                                           uint32_t extent_length) {
  ParseReadbackEnclosingSizesIfChanged();
  if (readback_enclosing_sizes_.empty() || !extent_length) return false;
  if (image_width >= 1024 && image_height >= 1024 && readback_enclosing_seen_.size() < 16 &&
      readback_enclosing_seen_.insert(image_base).second) {
    REXGPU_INFO("FH1 large resolve destination: {:08X} {}x{}, extent {:08X}+{:X}", image_base,
                image_width, image_height, extent_start, extent_length);
  }
  const uint64_t expiry = uint64_t(REXCVAR_GET(fh1_readback_enclosing_frames));
  std::erase_if(readback_enclosings_, [&](const ReadbackEnclosing& e) {
    return frame_ > e.last_frame + expiry;
  });
  const uint64_t extent_end = uint64_t(extent_start) + extent_length;
  // A resolve into a declared image: read back unless that image is
  // rendered again and again (a render target, not a built texture).
  for (ReadbackEnclosing& e : readback_enclosings_) {
    if (extent_start >= e.address && extent_end <= uint64_t(e.address) + e.length &&
        e.address != image_base) {
      e.last_frame = frame_;
      if (e.recurring) return false;
      Count("resolve_readback_enclosed");
      return true;
    }
  }
  const uint64_t size = (uint64_t(image_width) << 32) | image_height;
  if (std::find(readback_enclosing_sizes_.begin(), readback_enclosing_sizes_.end(), size) ==
      readback_enclosing_sizes_.end()) {
    return false;
  }
  // The image's own resolve (its base, or its first strip): declares it.
  const uint32_t length = uint32_t(std::max<uint64_t>(extent_end, image_base) - image_base);
  auto it = std::find_if(readback_enclosings_.begin(), readback_enclosings_.end(),
                         [&](const ReadbackEnclosing& e) { return e.address == image_base; });
  if (it == readback_enclosings_.end()) {
    if (readback_enclosings_.size() >= 16) readback_enclosings_.erase(readback_enclosings_.begin());
    readback_enclosings_.push_back({image_base, length, frame_, frame_, false});
    REXGPU_INFO("FH1 resolve read back with what is resolved into it: {:08X} {}x{}", image_base,
                image_width, image_height);
  } else {
    it->length = std::max(it->length, length);
    // Declared again after the frames that build it: rendered every frame.
    const int32_t quiet = REXCVAR_GET(fh1_readback_resolve_quiet_frames);
    if (!it->recurring && quiet > 0 && frame_ > it->first_frame + 8 &&
        frame_ <= it->last_frame + uint64_t(quiet)) {
      it->recurring = true;
      REXGPU_INFO("FH1 resolve {:08X} {}x{} is rendered again: not read back", image_base,
                  image_width, image_height);
    }
    it->last_frame = frame_;
    if (it->recurring) return false;
  }
  Count("resolve_readback_enclosing");
  return true;
}

bool Fh1NativeExecutor::IsOneOffResolve(uint32_t address, uint32_t length) {
  // As the D3D12 executor: the first frames of each run of resolves to a new,
  // large range are read back (car thumbnails the game saves). So is a
  // resolve to a range already resolved more times this frame than in the
  // previous one: a capture drawn after the frame into one of its own
  // targets, such as the photo mode picture the game encodes (#399).
  constexpr uint64_t kRunGapFrames = 4, kRunReadbackFrames = 2, kIdleFrames = 300,
                     kNewFrames = 120;
  constexpr uint32_t kMinLength = 256 * 1024;
  ResolveReadback& readback = resolve_readbacks_[(uint64_t(address) << 32) | length];
  if (readback.count_frame != frame_) {
    readback.previous_count = readback.count_frame + 1 == frame_ ? readback.count : 0;
    readback.count = 0;
    readback.count_frame = frame_;
  }
  ++readback.count;
  if (!readback.last_used_frame || frame_ > readback.last_used_frame + kRunGapFrames) {
    if (!readback.last_used_frame || frame_ > readback.last_used_frame + kIdleFrames) {
      readback.new_since_frame = frame_;
    }
    readback.run_start_frame = frame_;
  }
  readback.last_used_frame = frame_;
  const bool extra = readback.previous_count && readback.count > readback.previous_count;
  return length >= kMinLength &&
         (extra || (frame_ < readback.run_start_frame + kRunReadbackFrames &&
                    frame_ < readback.new_since_frame + kNewFrames));
}

void Fh1NativeExecutor::QueueResolveReadback(uint32_t address, uint32_t length) {
  if (readback_used_ + length > readback_size_) {
    // The pending copies target the current buffer.
    FlushResolveReadbacks();
    if (length > readback_size_) {
      const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
      const auto& dfn = vulkan_device->functions();
      const VkDevice device = vulkan_device->device();
      if (readback_buffer_) dfn.vkDestroyBuffer(device, readback_buffer_, nullptr);
      if (readback_memory_) dfn.vkFreeMemory(device, readback_memory_, nullptr);
      readback_buffer_ = VK_NULL_HANDLE;
      readback_memory_ = VK_NULL_HANDLE;
      readback_mapped_ = nullptr;
      readback_size_ = 0;
      VkDeviceSize size = 8 << 20;
      while (size < length) size *= 2;
      void* mapped = nullptr;
      if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
              vulkan_device, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              ui::vulkan::util::MemoryPurpose::kReadback, readback_buffer_, readback_memory_) ||
          dfn.vkMapMemory(device, readback_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) !=
              VK_SUCCESS) {
        return Skip("resolve_readback_buffer");
      }
      readback_mapped_ = static_cast<const uint8_t*>(mapped);
      readback_size_ = size;
    }
  }
  PendingReadback readback = {address, length, readback_used_};
  readback_used_ += (VkDeviceSize(length) + 255) & ~VkDeviceSize(255);
  config_.memory->Use(VulkanSharedMemory::Usage::kRead);
  command_processor_.SubmitBarriers(true);
  const VkBufferCopy region = {address, readback.offset, length};
  command_processor_.deferred_command_buffer().CmdVkCopyBuffer(config_.memory->buffer(),
                                                               readback_buffer_, 1, &region);
  pending_readbacks_.push_back(readback);
  Count("resolve_readback_one_off");
}

void Fh1NativeExecutor::QueueDeferredReadback(uint32_t address, uint32_t length) {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (length > kDeferredReadbackSize) return;
  if (!deferred_readback_buffer_) {
    void* mapped = nullptr;
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kDeferredReadbackSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            ui::vulkan::util::MemoryPurpose::kReadback, deferred_readback_buffer_,
            deferred_readback_memory_) ||
        dfn.vkMapMemory(device, deferred_readback_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) !=
            VK_SUCCESS) {
      return Skip("resolve_readback_deferred_buffer");
    }
    deferred_readback_mapped_ = static_cast<const uint8_t*>(mapped);
  }
  const VkDeviceSize size = (VkDeviceSize(length) + 255) & ~VkDeviceSize(255);
  if (deferred_readback_next_ + size > kDeferredReadbackSize) deferred_readback_next_ = 0;
  const VkDeviceSize offset = deferred_readback_next_;
  // The ring is far larger than the copies in flight; if the GPU is that far
  // behind, this frame's copy is dropped rather than waited for.
  ApplyCompletedDeferredReadbacks();
  for (const DeferredReadback& pending : deferred_readbacks_) {
    if (pending.offset < offset + size && offset < pending.offset + pending.length) {
      Count("resolve_readback_deferred_dropped");
      return;
    }
  }
  deferred_readback_next_ = offset + size;
  config_.memory->Use(VulkanSharedMemory::Usage::kRead);
  command_processor_.SubmitBarriers(true);
  const VkBufferCopy region = {address, offset, length};
  command_processor_.deferred_command_buffer().CmdVkCopyBuffer(
      config_.memory->buffer(), deferred_readback_buffer_, 1, &region);
  deferred_readbacks_.push_back(
      {address, length, offset, command_processor_.GetCurrentSubmission()});
  Count("resolve_readback_deferred");
}

void Fh1NativeExecutor::ApplyCompletedDeferredReadbacks() {
  if (deferred_readbacks_.empty()) return;
  const uint64_t completed = command_processor_.GetCompletedSubmission();
  if (deferred_readbacks_.front().submission > completed) return;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  VkMappedMemoryRange range = {};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = deferred_readback_memory_;
  range.size = VK_WHOLE_SIZE;
  vulkan_device->functions().vkInvalidateMappedMemoryRanges(vulkan_device->device(), 1, &range);
  // In order: a later resolve over the same bytes wins, as on the GPU.
  while (!deferred_readbacks_.empty() && deferred_readbacks_.front().submission <= completed) {
    const DeferredReadback& pending = deferred_readbacks_.front();
    config_.memory->CopyReadbackToGuest(pending.address,
                                        deferred_readback_mapped_ + pending.offset,
                                        pending.length);
    deferred_readbacks_.pop_front();
  }
}

void Fh1NativeExecutor::FlushResolveReadbacks() {
  ApplyCompletedDeferredReadbacks();
  if (pending_readbacks_.empty()) return;
  command_processor_.Fh1AwaitAllQueueOperations();
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkMappedMemoryRange range = {};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = readback_memory_;
  range.size = VK_WHOLE_SIZE;
  dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
  // In order: a later resolve over the same bytes wins, as on the GPU.
  for (PendingReadback& pending : pending_readbacks_) {
    config_.memory->CopyReadbackToGuest(pending.address, readback_mapped_ + pending.offset,
                                        pending.length);
  }
  pending_readbacks_.clear();
  readback_used_ = 0;
  // Everything has completed now, the deferred copies included.
  ApplyCompletedDeferredReadbacks();
  Count("resolve_readback_flush");
}

namespace {
// Once per kind: which guest copy (source and destination formats, samples)
// the backend lacks, so a device report names it.
void LogSkippedResolve(const Fh1ResolvePlan& plan) {
  static std::mutex logged_mutex;
  static std::unordered_set<std::string> logged;
  std::lock_guard lock(logged_mutex);
  if (logged.insert(std::string(plan.skip) + ":" + plan.kind).second) {
    REXGPU_WARN("FH1 native executor (Vulkan) skipped a resolve: {} {} dest_info=0x{:08X}",
                plan.skip, plan.kind, plan.info.copy_dest_info.value);
  }
}
}  // namespace

namespace {
// fh1_trace_resolve_cpu_accesses: guest CPU accesses of armed resolved ranges.
void LogResolvedRangeAccess(void*, uint32_t physical_address, uint32_t length, bool is_write) {
  static std::atomic<uint32_t> logs{0};
  static std::atomic<uint32_t> repeats[256];
  const uint32_t address = memory::CurrentAccessFaultVirtualAddress();
  if (repeats[((address >> 12) ^ uint32_t(is_write)) & 255].fetch_add(1) % 64 ||
      logs.fetch_add(1) >= 1000) {
    return;
  }
  const auto* thread_state = runtime::ThreadState::Get();
  const PPCContext* context = thread_state ? thread_state->context() : nullptr;
  REXGPU_INFO("Resolved range page {:08X}+{:X}: guest CPU {} at {:08X}, thread 0x{:X}, lr {:08X}",
              physical_address, length, is_write ? "write" : "read", address,
              rex::thread::current_thread_id(), context ? uint32_t(context->lr) : 0u);
}
}  // namespace

bool Fh1NativeExecutor::Resolve(uint32_t* written_address, uint32_t* written_length) {
  const RegisterFile& regs = register_file_;
  if (hud_unblend_pending_) UnblendHudAtResolve();
  // Untiled tiling: a later tile's band is at its screen rows of the
  // surfaces, past the EDRAM rows its window offset maps it to.
  const uint32_t untile_band =
      UntileSurface() ? uint32_t(std::max(0, -int32_t(regs.Get<reg::PA_SC_WINDOW_OFFSET>()
                                                         .window_y_offset)))
                     : 0u;
  // UP-1.3: each predicated tile's resolve ends a band of the scene depth
  // (the window offset moves its screen rows to the top of EDRAM).
  // Untiled, the scene is whole at its first tile's resolve, before the
  // last band is copied down over it: the FR-3b occlusion grid reduces it
  // there (the camera copy still waits for the HUD).
  if (camera_tracking_enabled_ && camera_scene_depth_valid_ && (!UntileSurface() || !untile_band)) {
    const auto depth_info = regs.Get<reg::RB_DEPTH_INFO>();
    const auto surface_info = regs.Get<reg::RB_SURFACE_INFO>();
    const uint32_t msaa = uint32_t(surface_info.msaa_samples);
    if (MakeDepthKey(depth_info.depth_base, Fh1PitchTiles(surface_info.surface_pitch, msaa),
                     msaa, depth_info.depth_format)
            .Pack() == camera_scene_depth_) {
      if (UntileSurface()) {
        ReduceOcclusionDepth();
        // FM3 clears the scene depth at this resolve, before its HUD.
        if (REXCVAR_GET(fh1_hud_pass) == "fm3") SnapshotCameraDepth(0);
      } else {
        SnapshotCameraDepth(uint32_t(
            std::max(0, -int32_t(regs.Get<reg::PA_SC_WINDOW_OFFSET>().window_y_offset))));
      }
    }
  }
  if (untile_height_ && !untile_band) EndUntiledTiling();
  CopyPlan plan;
  if (!PlanCopy(plan)) {
    if (plan.empty) {
      Count("resolve_empty");
      return true;
    }
    LogSkippedResolve(plan);
    Skip(plan.skip);
    return false;
  }
  bool succeeded = true;
  if (native_full_bypass_frame_ && plan.copy) {
    // Stage 4 full bypass with configured GPU->CPU readback targets: keep only
    // resolves matching fh1_readback_resolve_sizes or fh1_readback_enclosing_sizes
    // (e.g. FM3 2048x2048/1024x1024 liveries, 32x512 road strips, 512x256/256x128
    // car thumbnails) and skip all other copies.
    const uint32_t rw = uint32_t(plan.x1 - plan.x0);
    const uint32_t rh = uint32_t(plan.y1 - plan.y0);
    const uint32_t img_w = plan.info.copy_dest_coordinate_info.pitch_aligned_div_32 << 5;
    const uint32_t img_h = plan.info.copy_dest_coordinate_info.height_aligned_div_32 << 5;
    const bool keep_readback =
        !plan.copying_depth &&
        (IsReadbackResolveSize(rw, rh) ||
         MatchesReadbackEnclosing(plan.info.copy_dest_base, img_w, img_h,
                                  plan.info.copy_dest_extent_start,
                                  plan.info.copy_dest_extent_length));
    if (keep_readback) {
      Count("native_full_bypass_keep_readback_resolve");
    } else {
      plan.copy = false;
      Count("native_full_bypass_skip_resolve");
      const auto copy_ctrl = regs.Get<reg::RB_COPY_CONTROL>();
      if (!copy_ctrl.color_clear_enable && !copy_ctrl.depth_clear_enable) {
        return true;
      }
    }
  } else if (native_3d_bypass_frame_ && plan.copy) {
    // Stage 3 Native 3D bypass only needs RGBA8 UI4 custom RTT copies (minimap/badges)
    // and HUD depth/stencil clears; skip 3D depth resolves and 2_10_10_10 backbuffer
    // ResolveToMemory copies (main HUD is already captured into hud_transmittance_image_).
    const bool is_main_hud_rt =
        plan.color_info.color_format ==
        xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10;
    if (plan.copying_depth || is_main_hud_rt) {
      plan.copy = false;
      Count("native_3d_bypass_skip_resolve");
      const auto copy_ctrl = regs.Get<reg::RB_COPY_CONTROL>();
      if (!copy_ctrl.color_clear_enable && !copy_ctrl.depth_clear_enable) {
        return true;
      }
    }
  }
  if (inspection_ && plan.copy) InspectResolve(plan, untile_band);
  const int32_t x0 = plan.x0, y0 = plan.y0, x1 = plan.x1, y1 = plan.y1;
  const Rect rect = {x0, y0, x1, y1};
  const uint32_t msaa = plan.msaa;
  const uint32_t pitch_tiles = plan.pitch_tiles;
  const auto& resolve_info = plan.info;
  const auto& color_info = plan.color_info;
  const auto& depth_info = plan.depth_info;

  if (plan.skip) {
    LogSkippedResolve(plan);
    Skip(plan.skip);
    succeeded = false;
  } else if (plan.copy) {
    const uint32_t extent_start = resolve_info.copy_dest_extent_start;
    const uint32_t extent_length = resolve_info.copy_dest_extent_length;
    // The shader addresses guest memory from dest_base; the descriptor starts
    // at an aligned offset at or before both it and the written extent.
    const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
    const VkDeviceSize alignment =
        std::max<VkDeviceSize>(vulkan_device->properties().minStorageBufferOffsetAlignment, 4);
    const VkDeviceSize offset =
        VkDeviceSize(std::min(plan.dest_base, extent_start)) & ~(alignment - 1);
    const VkDeviceSize range = VkDeviceSize(extent_start) + extent_length - offset;
    // At scale the destination is the texture cache's scaled resolve buffer
    // from the scaled destination base, which the shader addresses relative
    // to (as the D3D12 executor's scaled resolve range). Under Stage 4 full
    // bypass only CPU readback targets execute, so resolve directly unscaled
    // into shared memory and avoid allocating/binding scaled_resolve_buffer_.
    const bool resolve_scaled = scale_ > 1 && !native_full_bypass_frame_;
    VkBuffer target = config_.memory->buffer();
    VkDeviceSize target_offset = offset, target_range = range;
    uint32_t dest_base = uint32_t(plan.dest_base - offset);
    if (resolve_scaled) {
      const uint32_t base = resolve_info.copy_dest_base;
      const uint32_t range_unscaled = extent_start - base + extent_length;
      uint64_t scaled_base, scaled_length, use_start, use_length;
      if (!config_.textures->GetScaledResolveRange(base, range_unscaled, 2, scaled_base,
                                                   scaled_length) ||
          !config_.textures->GetScaledResolveRange(extent_start, extent_length, 2, use_start,
                                                   use_length) ||
          !config_.textures->CommitScaledResolveRange(base, range_unscaled, 2)) {
        Skip("resolve_scaled_memory");
        return false;
      }
      config_.textures->UseScaledResolveBufferForWrite(use_start, use_length);
      target = config_.textures->scaled_resolve_buffer();
      target_offset = scaled_base;
      target_range = scaled_length;
      dest_base = plan.dest_base - base;
    } else {
      config_.memory->RequestRange(extent_start, extent_length);
      config_.memory->Use(VulkanSharedMemory::Usage::kComputeWrite,
                          std::make_pair(extent_start, extent_length));
    }
    // Current textures of the destination's format and layout over it are
    // written directly as well, and stay current. Depth (the 24_8 word) goes
    // to 24_8 or 24_8_FLOAT textures, converted as their loads do.
    direct_resolve_targets_.clear();
    const uint32_t pack = plan.dest_info & 7u;
    uint32_t direct_resolve_conversion = 0;
    const bool direct_resolve_unscaled_at_scale = scale_ > 1 && !resolve_scaled;
    if (!direct_resolve_unscaled_at_scale && REXCVAR_GET(fh1_resolve_to_textures) &&
        (pack <= 2 || pack == 4)) {
      const xenos::TextureFormat formats[2] = {
          pack == 0   ? xenos::TextureFormat::k_8_8_8_8
          : pack == 1 ? xenos::TextureFormat::k_2_10_10_10
          : pack == 2 ? xenos::TextureFormat::k_32_FLOAT
                      : xenos::TextureFormat::k_24_8,
          xenos::TextureFormat::k_24_8_FLOAT};
      // Depth words also go to 8_8_8_8 textures as they are (FH1 reads its
      // depth that way too).
      const bool two_targets = REXCVAR_GET(fh1_resolve_two_textures);
      const uint32_t format_count = pack != 4 ? 1u : two_targets ? 3u : 2u;
      direct_resolve_conversions_.clear();
      for (uint32_t i = 0; i < format_count && direct_resolve_targets_.size() < 2; ++i) {
        config_.textures->FindDirectResolveTargets(
            plan.dest_base, extent_start, extent_length,
            i < 2 ? formats[i] : xenos::TextureFormat::k_8_8_8_8, plan.dest_pitch,
            uint32_t(plan.x1), uint32_t(plan.y1), scale_ > 1, direct_resolve_candidates_,
            plan.x0 == 0 && plan.y0 == 0);
        for (const TextureCache::DirectResolveTarget& candidate : direct_resolve_candidates_) {
          if (direct_resolve_targets_.size() >= (two_targets ? 2u : 1u)) break;
          // A second texture shares the rows of the first.
          if (!direct_resolve_targets_.empty() &&
              candidate.row_offset != direct_resolve_targets_[0].row_offset) {
            continue;
          }
          direct_resolve_targets_.push_back(candidate);
          direct_resolve_conversions_.push_back(pack == 4 && i < 2 ? i + 1 : 0);
        }
      }
      if (!direct_resolve_conversions_.empty()) {
        direct_resolve_conversion = direct_resolve_conversions_[0];
      }
    }
    resolve_textures_only_ = REXCVAR_GET(fh1_debug_resolve_textures_only) &&
                             extent_length > 4096;
    // Up to two textures, written by the resolve's own dispatch; any others
    // reload.
    VkImageView direct_resolve_view = VK_NULL_HANDLE, direct_resolve_view2 = VK_NULL_HANDLE;
    if (!direct_resolve_targets_.empty()) {
      direct_resolve_view =
          config_.textures->PrepareDirectResolveWrite(*direct_resolve_targets_[0].texture);
      if (direct_resolve_view == VK_NULL_HANDLE) {
        direct_resolve_targets_.clear();
      } else if (direct_resolve_targets_.size() > 1) {
        direct_resolve_view2 =
            config_.textures->PrepareDirectResolveWrite(*direct_resolve_targets_[1].texture);
        if (direct_resolve_view2 == VK_NULL_HANDLE) direct_resolve_targets_.resize(1);
      }
    }
    bool complete = true;
    for (const SourceRect& source : plan.sources) {
      if (source.rect.left >= source.rect.right || source.rect.top >= source.rect.bottom) {
        continue;
      }
      if (!source.surface) {
        Skip(source.unowned ? "resolve_tiles_unowned" : "resolve_owner_missing");
        complete = false;
        continue;
      }
      const SurfaceKey& owner = source.surface->key;
      if (!owner.is_depth &&
          !Fh1IsResolveColorFormatSupported(xenos::ColorRenderTargetFormat(owner.format))) {
        Skip("resolve_owner_format");
        complete = false;
        continue;
      }
      if (owner.Pack() != (plan.copying_depth
                               ? plan.resolve_key.Pack()
                               : MakeColorKey(color_info.color_base, pitch_tiles, msaa,
                                              color_info.color_format)
                                     .Pack())) {
        Count("resolve_through_alias");
      }
      // The screen's shadow mask: 1x 8888 color at EDRAM tile 720, pitch 16
      // tiles, a copy of the whole scene without clears (fh1_shadow_mask, read
      // by a title hook). 1280x720, or with set_fh1_scene_size the scene's
      // width and its height rounded up to 16 rows (960x544).
      const uint32_t scene_w =
          command_processor_.fh1_scene_width() ? command_processor_.fh1_scene_width() : 1280;
      const uint32_t scene_h = command_processor_.fh1_scene_width()
                                   ? (command_processor_.fh1_scene_height() + 15) & ~15u
                                   : 720;
      if (!plan.copying_depth && msaa == 0 && pitch_tiles == 16 &&
          color_info.color_base == 720 &&
          color_info.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8 && x0 == 0 &&
          y0 == 0 && x1 == scene_w && y1 == scene_h &&
          !regs.Get<reg::RB_COPY_CONTROL>().color_clear_enable) {
        command_processor_.set_fh1_shadow_mask(extent_start, extent_length);
      }
      if (untile_band) {
        uint32_t& band = untile_bands_[source.surface->key.Pack()];
        band = std::max(band, untile_band);
      }
      if (!ResolveToMemory(
              source, plan.resolve_key, plan.sample_select | (untile_band << 16), plan.dest_info,
              dest_base,
              plan.dest_pitch, target, target_offset, target_range,
              direct_resolve_unscaled_at_scale, direct_resolve_view,
              direct_resolve_targets_.empty() ? 0 : direct_resolve_targets_[0].row_offset,
              direct_resolve_targets_.empty()
                  ? 0
                  : uint32_t(direct_resolve_targets_[0].texture->key().endianness) |
                        (direct_resolve_conversion << 3),
              direct_resolve_view2,
              direct_resolve_targets_.size() > 1
                  ? uint32_t(direct_resolve_targets_[1].texture->key().endianness) |
                        (direct_resolve_conversions_[1] << 3)
                  : 0)) {
        complete = false;
      }
    }
    if (scene_copy_.base && !plan.copying_depth && x0 == 0 && y0 == 0 &&
        plan.sources.size() == 1 && plan.sources[0].surface &&
        plan.sources[0].surface->key.Pack() == plan.resolve_key.Pack()) {
      Surface& surface = *plan.sources[0].surface;
      const int32_t exp_bias = int32_t(int8_t((plan.dest_info >> 8) & 0xFF));
      const uint32_t row_bytes = plan.dest_pitch * 4;
      const uint32_t offset = resolve_info.copy_dest_base - scene_copy_.base;
      if (surface.format == VK_FORMAT_R16G16B16A16_UNORM && scene_copy_.image &&
          scene_copy_.layout && !offset) {
        CopySceneForHost(surface, plan.sources[0].rect, scene_copy_.image, *scene_copy_.layout,
                         0);
        scene_copy_exp_bias_ = exp_bias;
      } else if (surface.format == VK_FORMAT_R16G16B16A16_SFLOAT && scene_copy_.band_image &&
                 scene_copy_.band_layout && (plan.dest_info & 7u) == 1u && row_bytes &&
                 resolve_info.copy_dest_base >= scene_copy_.base && offset % row_bytes == 0 &&
                 (offset / row_bytes) % 32 == 0 &&
                 offset / row_bytes * scale_ < scene_copy_.height) {
        // A band: its rows of the texture are 32-row aligned, so its offset
        // is whole rows in the tiled layout too.
        CopySceneForHost(surface, plan.sources[0].rect, scene_copy_.band_image,
                         *scene_copy_.band_layout, offset / row_bytes * scale_);
        scene_band_exp_bias_ = exp_bias;
      }
    }
    // One-off captures the CPU reads also need the guest layout at scale:
    // resolved again unscaled into the guest memory copy, from each guest
    // pixel's first host pixel, and read back. Small resolves also need an
    // unscaled copy: the 32x32 scene luminance the auto exposure samples is
    // also read at guest size, and stale there it pins the exposure at its
    // daytime limit, overexposing the screen until about noon (#444).
    constexpr uint32_t kUnscaledCopyMaxLength = 4096;
    bool listed = written_address && !plan.copying_depth &&
                  IsReadbackResolveSize(uint32_t(plan.x1 - plan.x0), uint32_t(plan.y1 - plan.y0));
    if (listed) {
      // Frame + 1, so 0 is never resolved.
      uint64_t& last = readback_size_frames_[extent_start];
      const int32_t quiet = REXCVAR_GET(fh1_readback_resolve_quiet_frames);
      const bool recent = last && quiet > 0 && frame_ + 1 <= last + uint64_t(quiet);
      if (!last && readback_size_frames_.size() <= 256) {
        REXGPU_INFO("FH1 resolve read back: {:08X}+{:X} {}x{} (address {})", extent_start,
                    extent_length, plan.x1 - plan.x0, plan.y1 - plan.y0,
                    readback_size_frames_.size());
      }
      last = frame_ + 1;
      if (recent) {
        listed = false;
        Count("resolve_readback_recent");
      }
    }
    if (written_address && !plan.copying_depth &&
        IsReadbackEnclosed(resolve_info.copy_dest_base,
                           resolve_info.copy_dest_coordinate_info.pitch_aligned_div_32 << 5,
                           resolve_info.copy_dest_coordinate_info.height_aligned_div_32 << 5,
                           extent_start, extent_length)) {
      listed = true;
    }
    const bool one_off =
        listed || (scale_ > 1 && written_address && IsOneOffResolve(extent_start, extent_length));
    bool unscaled_copy_complete = !resolve_scaled && complete;
    if (resolve_scaled && written_address &&
        (one_off || extent_length <= kUnscaledCopyMaxLength)) {
      config_.memory->RequestRange(extent_start, extent_length);
      config_.memory->Use(VulkanSharedMemory::Usage::kComputeWrite,
                          std::make_pair(extent_start, extent_length));
      bool unscaled_complete = true;
      for (const SourceRect& source : plan.sources) {
        if (!source.surface || source.rect.left >= source.rect.right ||
            source.rect.top >= source.rect.bottom ||
            (!source.surface->key.is_depth &&
             !Fh1IsResolveColorFormatSupported(
                 xenos::ColorRenderTargetFormat(source.surface->key.format)))) {
          continue;
        }
        unscaled_complete &= ResolveToMemory(
            source, plan.resolve_key, plan.sample_select | (untile_band << 16), plan.dest_info,
            uint32_t(plan.dest_base - offset), plan.dest_pitch, config_.memory->buffer(), offset,
            range, true);
      }
      if (unscaled_complete && one_off) QueueResolveReadback(extent_start, extent_length);
      unscaled_copy_complete = complete && unscaled_complete;
    } else if ((listed || (scale_ > 1 && one_off)) && complete) {
      // Unscaled (or Stage 4 full bypass resolving directly to guest layout):
      // the resolve already wrote the guest layout.
      QueueResolveReadback(extent_start, extent_length);
    }

    // GPU validity tracking preserves this resolve, but CPU exposure reads
    // still need its bytes in guest RAM (seen at lr 830A4880 on Apple silicon).
    if (written_address && unscaled_copy_complete && extent_length &&
        extent_length <= kUnscaledCopyMaxLength &&
        plan.info.copy_dest_info.copy_dest_format == xenos::ColorFormat::k_32_FLOAT &&
        REXCVAR_GET(fh1_readback_small_float_resolves)) {
      luminance_readback_guest_addr_.store(extent_start, std::memory_order_relaxed);
      luminance_readback_length_.store(extent_length, std::memory_order_relaxed);
      QueueDeferredReadback(extent_start, extent_length);
    }
    // Invalidates textures over the range (and marks or clears scaled status).
    config_.textures->MarkRangeAsResolved(extent_start, extent_length, resolve_scaled);
    if (REXCVAR_GET(fh1_texture_reload_probe)) {
      REXGPU_INFO("FH1 resolve dest {:08X}+{:X} pack {} rect {},{}-{},{} pitch {} direct {:08X} {}",
                  plan.dest_base, extent_length, pack, plan.x0, plan.y0, plan.x1, plan.y1,
                  plan.dest_pitch,
                  direct_resolve_targets_.empty()
                      ? 0u
                      : uint32_t(direct_resolve_targets_[0].texture->key().base_page << 12),
                  complete ? "complete" : "incomplete");
    }
    if (complete && !direct_resolve_targets_.empty()) {
      config_.textures->CompleteDirectResolve(direct_resolve_targets_);
      counters_.Count("resolve_to_texture", direct_resolve_targets_.size());
    }
    if (REXCVAR_GET(fh1_trace_resolve_cpu_accesses)) {
      static void* const callback =
          memory_.RegisterPhysicalMemoryAccessCallback(LogResolvedRangeAccess, nullptr);
      (void)callback;
      memory_.EnablePhysicalMemoryAccessCallbacks(extent_start, extent_length, false, false,
                                                  true);
      static std::unordered_set<uint64_t> logged_ranges;
      if (logged_ranges.size() < 300 &&
          logged_ranges.insert((uint64_t(extent_start) << 32) | extent_length).second) {
        REXGPU_INFO("Resolve range {:08X}+{:X} (format {}, {}x{})", extent_start, extent_length,
                    uint32_t(plan.info.copy_dest_info.copy_dest_format), plan.x1 - plan.x0,
                    plan.y1 - plan.y0);
      }
    }
    if (written_address) *written_address = extent_start;
    if (written_length) *written_length = extent_length;
    if (complete) {
      DiscoverShaderResolve(plan, extent_start, extent_length, untile_band);
      ++resolves_;
      Count(plan.sources.size() > 1 ? "resolve_multi_owner" : "resolve_single_owner");
    }
    succeeded = complete;
  }

  // Clears target the surface configured at the original base and take
  // ownership of the cleared tiles.
  const uint32_t msaa_x_log2 = uint32_t(msaa >= uint32_t(xenos::MsaaSamples::k4X));
  const uint32_t msaa_y_log2 = uint32_t(msaa >= uint32_t(xenos::MsaaSamples::k2X));
  auto clear = [&](SurfaceKey key, uint32_t value, uint32_t value_lo) {
    const auto window = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
    const bool shared = REXCVAR_GET(fh1_shared_depth_alias) &&
        !single_sample_msaa_ && !two_sample_msaa_ &&
        (!UntileSurface() || (!window.window_x_offset && !window.window_y_offset)) && key.is_depth &&
        key.base_tiles == 0 && key.pitch_tiles == 16 &&
        key.msaa == uint32_t(xenos::MsaaSamples::k4X) &&
        key.format == uint32_t(xenos::DepthRenderTargetFormat::kD24FS8);
    if (shared) key.msaa = uint32_t(xenos::MsaaSamples::k1X);
    Surface* surface = GetOrCreateSurface(key, std::max(uint32_t(y1), 1u) * (shared ? 2u : 1u));
    if (!surface) return Skip("resolve_clear_surface");
    const uint32_t is_64bpp = key.Is64bpp() ? 1 : 0;
    const uint32_t tile_width = (xenos::kEdramTileWidthSamples >> msaa_x_log2) >> is_64bpp;
    const uint32_t tile_height = xenos::kEdramTileHeightSamples >> msaa_y_log2;
    const uint32_t pitch = key.pitch_tiles << is_64bpp;
    const uint32_t column_first = uint32_t(x0) / tile_width;
    const uint32_t column_end = (uint32_t(x1) + tile_width - 1) / tile_width;
    const uint32_t inner_first = (uint32_t(x0) + tile_width - 1) / tile_width;
    const uint32_t inner_end = std::max(inner_first, uint32_t(x1) / tile_width);
    for (uint32_t row = uint32_t(y0) / tile_height;
         row < (uint32_t(y1) + tile_height - 1) / tile_height; ++row) {
      const uint32_t row_base = key.base_tiles + row * pitch;
      const bool row_covered =
          row * tile_height >= uint32_t(y0) && (row + 1) * tile_height <= uint32_t(y1);
      if (!row_covered || inner_first >= inner_end) {
        ClaimTiles(row_base + column_first, column_end - column_first, key.Pack());
        continue;
      }
      if (column_first < inner_first) {
        ClaimTiles(row_base + column_first, inner_first - column_first, key.Pack());
      }
      ClaimTiles(row_base + inner_first, inner_end - inner_first, key.Pack(), false);
      if (inner_end < column_end) {
        ClaimTiles(row_base + inner_end, column_end - inner_end, key.Pack());
      }
    }
    for (uint32_t row = uint32_t(y0) / tile_height;
         row < (uint32_t(y1) + tile_height - 1) / tile_height; ++row) {
      const uint32_t row_base = key.base_tiles + row * pitch;
      const bool row_covered =
          row * tile_height >= uint32_t(y0) && (row + 1) * tile_height <= uint32_t(y1);
      if (!key.is_depth || (value & 0xFF)) {
        MarkTileStencil(row_base + column_first, column_end - column_first, true);
      } else if (row_covered && inner_first < inner_end) {
        MarkTileStencil(row_base + inner_first, inner_end - inner_first, false);
      }
    }
    FlushTransfers();
    Rect clear_rect = rect;
    if (shared) {
      clear_rect = {rect.left * 2, rect.top * 2, rect.right * 2, rect.bottom * 2};
    }
    if (untile_band) {
      clear_rect.top += int32_t(untile_band);
      clear_rect.bottom += int32_t(untile_band);
      uint32_t& band = untile_bands_[key.Pack()];
      band = std::max(band, untile_band);
    }
    ClearSurfaceRect(*surface, clear_rect, value, value_lo);
    Count(key.is_depth ? "clear_depth" : "clear_color");
  };
  if (resolve_info.IsClearingColor()) {
    clear(MakeColorKey(color_info.color_base, pitch_tiles, msaa, color_info.color_format),
          regs[XE_GPU_REG_RB_COLOR_CLEAR], regs[XE_GPU_REG_RB_COLOR_CLEAR_LO]);
  }
  if (resolve_info.IsClearingDepth()) {
    clear(MakeDepthKey(depth_info.depth_base, pitch_tiles, msaa, depth_info.depth_format),
          regs[XE_GPU_REG_RB_DEPTH_CLEAR], 0);
  }
  return succeeded;
}

void Fh1NativeExecutor::OnSwap(uint64_t frame) {
  if (inspection_) FinishInspection(frame);
  BeginInspection();
  hud_snapshot_ready_ = hud_snapshot_taken_;
  hud_snapshot_taken_ = false;
  hud_unblend_ready_ = hud_unblend_done_;
  hud_unblend_done_ = false;
  hud_unblend_pending_ = false;
  hud_scene_base_ = UINT32_MAX;
  hud_transmittance_ready_ = hud_transmittance_has_draws_;
  hud_transmittance_has_draws_ = false;
  hud_transmittance_cleared_ = false;
  const bool was_3d_bypass = native_3d_bypass_frame_.load(std::memory_order_relaxed);
  const bool was_full_bypass = native_full_bypass_frame_.load(std::memory_order_relaxed);
  const bool now_3d_bypass = native_3d_bypass_requested_.load(std::memory_order_acquire);
  const bool now_full_bypass =
      now_3d_bypass && native_full_bypass_requested_.load(std::memory_order_acquire);
  RefreshReadbackTargetsConfigured();
  native_3d_bypass_frame_.store(now_3d_bypass, std::memory_order_release);
  native_full_bypass_frame_.store(now_full_bypass, std::memory_order_release);
  if ((was_full_bypass && !now_full_bypass) ||
      (was_3d_bypass && !now_3d_bypass)) {
    // Invalidate stale EDRAM tile ownership (depth/minimap tiles left behind after
    // TrimIdle3dSurfaces) and texture cache bindings before Xenos resumes Map/Pause/UI draws.
    tiles_.Reset();
    for (auto& memo : prepare_memos_) memo = {};
    for (auto& recent : recent_prepares_) recent = {};
    for (SurfaceFront& front : surface_front_) front = SurfaceFront();
    for (auto& [key, surface] : surfaces_) {
      surface.pending_clears.clear();
    }
    pending_clear_surfaces_ = 0;
    command_processor_.ClearCaches();
  }
  if (native_3d_bypass_frame_) {
    if (++native_bypass_idle_frames_ == 120u) {
      TrimIdle3dSurfaces();
    }
  } else {
    native_bypass_idle_frames_ = 0;
  }
  native_3d_skip_draw_ = false;
  native_hud_transmittance_draw_ = false;
  fm3_scene_composite_draw_ = false;
  camera_depth_rows_ready_ = camera_depth_rows_;
  camera_depth_rows_ = 0;
  FinishCameraFrame();
  AdvanceJitter();
  if (!initialized_) return;
  if (!native_full_bypass_frame_) {
    UpdateOcclusionGrid();
  }
  ApplyCompletedDeferredReadbacks();
  ReleaseRetiredImages(false);
  if (!native_full_bypass_frame_) {
    UpdateCoarseShading();
  }
  GpuDrain();
  if (vis_query_pool_ != VK_NULL_HANDLE) {
    if (vis_frame_) {
      vis_frame_ = false;
      vis_pending_ = vis_reset_;
      vis_submission_ = command_processor_.GetCurrentSubmission();
      vis_retries_ = 0;
    }
    VisDrain();
    vis_ordinals_.clear();
    if (!vis_pending_ && frame % uint64_t(REXCVAR_GET(fh1_visibility_census)) == 0) {
      vis_frame_ = true;
      vis_reset_ = false;
      vis_label_ = UINT32_MAX;
      vis_draws_.clear();
    }
  }
  frame_ = frame;
  PERF_counter_set(kFh1TransferSpecializationEntries, specialized_transfer_pipelines_);
  PERF_counter_set(kFh1ResolveSpecializationEntries, specialized_resolve_pipelines_.size());
  if (frame % uint64_t(REXCVAR_GET(fh1_native_stats_frames)) == 0) LogStats(frame);
}

bool Fh1NativeExecutor::IsHudTarget() const {
  if (!initialized_) return false;
  const auto color_info =
      register_file_.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
  const auto hud_format = REXCVAR_GET(fh1_hud_pass) == "fm3"
                              ? xenos::ColorRenderTargetFormat::k_8_8_8_8
                              : xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10;
  return color_info.color_format == hud_format && color_info.color_base == hud_scene_base_;
}

void Fh1NativeExecutor::MaybeSnapshotBeforeHud(const Fh1DrawInfo& draw) {
  NoteCameraDraw(draw);
  hud_draw_ = false;
  fm3_scene_composite_draw_ = false;
  if (!initialized_ || draw.memexport || !draw.rasterization_done ||
      !(draw.normalized_color_mask & 0xF)) {
    return;
  }
  const auto color_info =
      register_file_.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
  const bool fm3_hud_mode = (REXCVAR_GET(fh1_hud_pass) == "fm3");
  if (fm3_hud_mode) {
    // FM3 draws its scene in float 2_10_10_10 (shown as 16_16_16_16 for
    // blending), runs its post passes, and draws the HUD last in 8_8_8_8 at
    // the scene's base over the post's output.
    if (color_info.color_format == xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
        color_info.color_format ==
            xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16) {
      if (draw_uses_camera_matrix_) hud_scene_base_ = color_info.color_base;
      return;
    }
    const std::string& listed_fm3 = REXCVAR_GET(fh1_hud_scene_pixel_shader);
    const bool is_fm3_scene_composite =
        draw.pixel_shader && !listed_fm3.empty() &&
        std::strtoull(listed_fm3.c_str(), nullptr, 16) == draw.pixel_shader->ucode_data_hash();
    if (color_info.color_format != xenos::ColorRenderTargetFormat::k_8_8_8_8 ||
        (!native_3d_bypass_frame_ && !is_fm3_scene_composite &&
         color_info.color_base != hud_scene_base_)) {
      return;
    }
  } else {
    if (color_info.color_format == xenos::ColorRenderTargetFormat::k_2_10_10_10) {
      // FH1 composites the scene into the front buffer last in this format.
      hud_scene_base_ = color_info.color_base;
      return;
    }
    if (color_info.color_format != xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10 ||
        color_info.color_base != hud_scene_base_) {
      return;
    }
  }
  if (fm3_hud_mode) {
    // FM3 draws its HUD on a cleared target, then the scene under it with
    // one draw (blending by one minus the HUD's coverage): the HUD layer
    // before that draw is the copy, which UnblendHudAtResolve takes off the
    // frame. The scene's depth was copied at its resolve.
    const std::string& listed = REXCVAR_GET(fh1_hud_scene_pixel_shader);
    if (draw.pixel_shader && !listed.empty() &&
        std::strtoull(listed.c_str(), nullptr, 16) == draw.pixel_shader->ucode_data_hash()) {
      const auto surface_info = register_file_.Get<reg::RB_SURFACE_INFO>();
      const uint32_t msaa = uint32_t(surface_info.msaa_samples);
      Surface* hud_surface = FindSurface(MakeColorKey(
          color_info.color_base, Fh1PitchTiles(surface_info.surface_pitch, msaa), msaa,
          color_info.color_format).Pack());
      SnapshotHudScene(hud_surface);
      if (hud_snapshot_taken_) {
        ResolveFm3HudToTransmittance(hud_surface);
        hud_unblend_pending_ = !native_3d_bypass_frame_;
      }
      if (native_3d_bypass_frame_) {
        fm3_scene_composite_draw_ = true;
      }
      return;
    }
    hud_draw_ = true;
    return;
  }
  hud_draw_ = true;
  // Untiled, the scene depth is whole by the HUD.
  if (untile_height_) SnapshotCameraDepth(0);
  const auto surface_info = register_file_.Get<reg::RB_SURFACE_INFO>();
  const uint32_t msaa = uint32_t(surface_info.msaa_samples);
  // The HUD's view shares the scene's surface.
  SnapshotHudScene(FindSurface(MakeColorKey(color_info.color_base,
                                            Fh1PitchTiles(surface_info.surface_pitch, msaa),
                                            msaa, color_info.color_format)
                                   .Pack()));
}

void Fh1NativeExecutor::SnapshotHudScene(Surface* surface) {
  // FM3's HUD layer may be multisampled: the un-blend resolves it.
  const bool fm3_hud_mode = (REXCVAR_GET(fh1_hud_pass) == "fm3");
  const bool allow_bypass_snapshot = fm3_hud_mode && native_3d_bypass_frame_ && !native_full_bypass_frame_;
  if ((!hud_snapshot_enabled_ && !allow_bypass_snapshot) || hud_snapshot_taken_ || !surface ||
      (surface->samples != 1 && !fm3_hud_mode)) {
    return;
  }
  hud_snapshot_taken_ = true;
  const uint32_t width = surface->width * scale_;
  // The rows the image holds: on demand they may stop short of the period.
  const uint32_t height = surface->image_height * scale_;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  command_processor_.EndRenderPass();
  if (hud_snapshot_.image != VK_NULL_HANDLE &&
      (hud_snapshot_.width != width || hud_snapshot_.height != height ||
       hud_snapshot_.format != surface->format || hud_snapshot_.samples != surface->samples)) {
    // Earlier frames may still read it; only on a resolution change.
    command_processor_.Fh1AwaitAllQueueOperations();
    DestroyHudSnapshot();
  }
  if (hud_snapshot_.image == VK_NULL_HANDLE) {
    VkImageCreateInfo image_info = {};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = surface->format;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VkSampleCountFlagBits(surface->samples);
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!ui::vulkan::util::CreateDedicatedAllocationImage(
            vulkan_device, image_info, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
            hud_snapshot_.image, hud_snapshot_.memory)) {
      Skip("hud_snapshot_create");
      return;
    }
    VkImageViewCreateInfo view_info = {};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = hud_snapshot_.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = surface->format;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (dfn.vkCreateImageView(device, &view_info, nullptr, &hud_snapshot_.view) != VK_SUCCESS) {
      DestroyHudSnapshot();
      Skip("hud_snapshot_create");
      return;
    }
    hud_snapshot_.samples = surface->samples;
    hud_snapshot_.format = surface->format;
    hud_snapshot_.width = width;
    hud_snapshot_.height = height;
  }
  // The image outlives the surface it was made for: same size, other key.
  hud_snapshot_.key = surface->key;
  Transition(*surface, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_TRANSFER_READ_BIT);
  Transition(hud_snapshot_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT);
  command_processor_.SubmitBarriers(true);
  VkImageCopy region = {};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstSubresource = region.srcSubresource;
  region.extent = {width, height, 1};
  command_processor_.deferred_command_buffer().CmdVkCopyImage(
      surface->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, hud_snapshot_.image,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
  Count("hud_snapshot");
}

void Fh1NativeExecutor::CopySceneForHost(Surface& surface, const Rect& rect, VkImage dest,
                                          VkImageLayout& layout, uint32_t dest_row) {
  if (surface.samples != 1) {
    Count("scene_copy_samples");
    return;
  }
  const uint32_t width = std::min(uint32_t(rect.right - rect.left) * scale_, scene_copy_.width);
  const uint32_t height =
      std::min(uint32_t(rect.bottom - rect.top) * scale_, scene_copy_.height - dest_row);
  if (!width || !height) return;
  Transition(surface, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_TRANSFER_READ_BIT);
  const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  command_processor_.PushImageMemoryBarrier(
      dest, range, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, layout,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  command_processor_.SubmitBarriers(true);
  VkImageCopy region = {};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstSubresource = region.srcSubresource;
  region.srcOffset = {int32_t(uint32_t(rect.left) * scale_), int32_t(uint32_t(rect.top) * scale_),
                      0};
  region.dstOffset = {0, int32_t(dest_row), 0};
  region.extent = {width, height, 1};
  command_processor_.deferred_command_buffer().CmdVkCopyImage(
      surface.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dest,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
  command_processor_.PushImageMemoryBarrier(
      dest, range, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  Count(dest == scene_copy_.band_image ? "scene_band_copy" : "scene_copy");
}

VkImageView Fh1NativeExecutor::TakeHudSnapshot(uint32_t width, uint32_t height) {
  const bool ready = hud_snapshot_ready_;
  hud_snapshot_ready_ = false;
  if (REXCVAR_GET(fh1_hud_pass) == "fm3") {
    // The copy is FM3's HUD layer; the scene is what the un-blend made of it.
    const bool unblended = hud_unblend_ready_;
    hud_unblend_ready_ = false;
    if (!ready || !unblended || hud_unblend_.view == VK_NULL_HANDLE ||
        hud_unblend_.width < width || hud_unblend_.height < height) {
      return VK_NULL_HANDLE;
    }
    TransitionForSampling(hud_unblend_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    return hud_unblend_.view;
  }
  if (!ready || hud_snapshot_.view == VK_NULL_HANDLE || hud_snapshot_.width < width ||
      hud_snapshot_.height < height) {
    return VK_NULL_HANDLE;
  }
  TransitionForSampling(hud_snapshot_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  return hud_snapshot_.view;
}

void Fh1NativeExecutor::DestroyHudSnapshot() {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (hud_snapshot_.view) dfn.vkDestroyImageView(device, hud_snapshot_.view, nullptr);
  if (hud_snapshot_.image) dfn.vkDestroyImage(device, hud_snapshot_.image, nullptr);
  if (hud_snapshot_.memory) dfn.vkFreeMemory(device, hud_snapshot_.memory, nullptr);
  hud_snapshot_ = Surface();
  hud_snapshot_ready_ = false;
  DestroyHudUnblendImage();
}

void Fh1NativeExecutor::DestroyHudUnblendImage() {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (hud_unblend_.view) dfn.vkDestroyImageView(device, hud_unblend_.view, nullptr);
  if (hud_unblend_.image) dfn.vkDestroyImage(device, hud_unblend_.image, nullptr);
  if (hud_unblend_.memory) dfn.vkFreeMemory(device, hud_unblend_.memory, nullptr);
  hud_unblend_ = Surface();
  hud_unblend_ready_ = false;
  hud_unblend_done_ = false;
}

namespace {
// fh1_hud_pass fm3. FM3 draws its HUD first, over a target cleared to 0, with
// SRC_ALPHA / ONE_MINUS_SRC_ALPHA colour and ONE_MINUS_DST_ALPHA / ONE alpha:
// a premultiplied HUD layer H with its coverage A. Its last draw puts the
// scene S under it with ONE_MINUS_DST_ALPHA / ONE, so the frame is
// F = S (1 - A) + H, and S = (F - H) / (1 - A), per sample. Under a nearly
// opaque HUD the error grows as 1 / (1 - A) and the scene is unknown: there
// the scene is filled from the nearest recovered pixels (text and needles are
// a few pixels wide), so frame generation does not move a copy of the HUD with
// the road. The swap's HUD mask still finds these pixels: they differ from
// the frame.
const char* const kHudUnblendSource = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(push_constant) uniform HudUnblendConstants {
  uvec2 size;
  float opaque;
  // The host samples the guest's are in (2x MSAA on 4 host samples: 0 and 3).
  uint sample_mask;
} c;
#if MULTISAMPLED
layout(set = 0, binding = 0) uniform texture2DMS frame;
layout(set = 0, binding = 1) uniform texture2DMS hud;
#else
layout(set = 0, binding = 0) uniform texture2D frame;
layout(set = 0, binding = 1) uniform texture2D hud;
#endif
layout(set = 0, binding = 2, rgba16f) writeonly uniform image2D scene;
// The scene at a pixel, averaged over its samples the HUD leaves recoverable;
// returns how many those are.
float Recover(ivec2 pixel, out vec3 s) {
  s = vec3(0.0);
  float count = 0.0;
#if MULTISAMPLED
  for (int i = 0; i < 4; ++i) {
    if ((c.sample_mask & (1u << i)) == 0u) continue;
    vec4 f = texelFetch(frame, pixel, i);
    vec4 h = texelFetch(hud, pixel, i);
#else
  {
    vec4 f = texelFetch(frame, pixel, 0);
    vec4 h = texelFetch(hud, pixel, 0);
#endif
    if (h.a < c.opaque) {
      s += clamp((f.rgb - h.rgb) / (1.0 - h.a), 0.0, 1.0);
      count += 1.0;
    }
  }
  if (count > 0.0) s /= count;
  return count;
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), c.size))) {
    return;
  }
  if (c.opaque < 0.0) {
    vec4 h_sum = vec4(0.0);
    float h_cnt = 0.0;
#if MULTISAMPLED
    for (int i = 0; i < 4; ++i) {
      if ((c.sample_mask & (1u << i)) == 0u) continue;
      h_sum += texelFetch(hud, pixel, i);
      h_cnt += 1.0;
    }
#else
    h_sum = texelFetch(hud, pixel, 0);
    h_cnt = 1.0;
#endif
    vec4 h = h_cnt > 0.0 ? (h_sum / h_cnt) : vec4(0.0);
    imageStore(scene, pixel, vec4(h.rgb, clamp(1.0 - h.a, 0.0, 1.0)));
    return;
  }
  vec3 s;
  if (Recover(pixel, s) == 0.0) {
    // The nearest ring, in steps of 2 pixels, with recovered pixels.
    const ivec2 kDirections[8] = ivec2[8](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1),
                                          ivec2(1, 1), ivec2(-1, 1), ivec2(1, -1), ivec2(-1, -1));
    ivec2 last = ivec2(c.size) - 1;
    vec3 sum = vec3(0.0);
    float found = 0.0;
    for (int radius = 2; radius <= 32 && found == 0.0; radius += 2) {
      for (int d = 0; d < 8; ++d) {
        vec3 neighbour;
        if (Recover(clamp(pixel + kDirections[d] * radius, ivec2(0), last), neighbour) > 0.0) {
          sum += neighbour;
          found += 1.0;
        }
      }
    }
    s = found > 0.0 ? sum / found : vec3(0.0);
  }
  imageStore(scene, pixel, vec4(s, 1.0));
}
)";
}  // namespace

bool Fh1NativeExecutor::EnsureHudUnblendPipeline(bool multisampled) {
  if (hud_unblend_pipelines_[multisampled] != VK_NULL_HANDLE) return true;
  if (hud_unblend_failed_[multisampled]) return false;
  hud_unblend_failed_[multisampled] = true;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (hud_unblend_set_layout_ == VK_NULL_HANDLE) {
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
                                        &hud_unblend_set_layout_) != VK_SUCCESS) {
      return false;
    }
    VkPushConstantRange push_constant_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                               sizeof(uint32_t) * 4};
    VkPipelineLayoutCreateInfo pipeline_layout_info = {};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &hud_unblend_set_layout_;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push_constant_range;
    if (dfn.vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr,
                                   &hud_unblend_pipeline_layout_) != VK_SUCCESS) {
      return false;
    }
    const uint32_t set_count = uint32_t(hud_unblend_sets_.size());
    VkDescriptorPoolSize pool_sizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * set_count},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, set_count}};
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = set_count;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &hud_unblend_descriptor_pool_) !=
        VK_SUCCESS) {
      return false;
    }
    std::array<VkDescriptorSetLayout, std::tuple_size_v<decltype(hud_unblend_sets_)>> layouts;
    layouts.fill(hud_unblend_set_layout_);
    VkDescriptorSetAllocateInfo set_info = {};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_info.descriptorPool = hud_unblend_descriptor_pool_;
    set_info.descriptorSetCount = set_count;
    set_info.pSetLayouts = layouts.data();
    if (dfn.vkAllocateDescriptorSets(device, &set_info, hud_unblend_sets_.data()) != VK_SUCCESS) {
      return false;
    }
  }
  const std::string source = std::string(
                                 "#version 450\n"
                                 "#extension GL_EXT_samplerless_texture_functions : require\n"
                                 "#define MULTISAMPLED ") +
                             (multisampled ? "1" : "0") + "\n" + kHudUnblendSource;
  std::vector<uint32_t> spirv;
  std::string error;
  if (!command_processor_.CompileGlslToSpirv(VK_SHADER_STAGE_COMPUTE_BIT, source, spirv, error)) {
    REXGPU_WARN("Failed to compile the HUD un-blend shader: {}", error);
    return false;
  }
  hud_unblend_pipelines_[multisampled] = ui::vulkan::util::CreateComputePipeline(
      vulkan_device, hud_unblend_pipeline_layout_, spirv.data(), spirv.size() * sizeof(uint32_t));
  if (hud_unblend_pipelines_[multisampled] == VK_NULL_HANDLE) return false;
  hud_unblend_failed_[multisampled] = false;
  return true;
}

void Fh1NativeExecutor::DestroyHudUnblendPipeline() {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  for (VkPipeline& pipeline : hud_unblend_pipelines_) {
    if (pipeline) dfn.vkDestroyPipeline(device, pipeline, nullptr);
    pipeline = VK_NULL_HANDLE;
  }
  if (hud_unblend_descriptor_pool_) {
    dfn.vkDestroyDescriptorPool(device, hud_unblend_descriptor_pool_, nullptr);
  }
  if (hud_unblend_pipeline_layout_) {
    dfn.vkDestroyPipelineLayout(device, hud_unblend_pipeline_layout_, nullptr);
  }
  if (hud_unblend_set_layout_) {
    dfn.vkDestroyDescriptorSetLayout(device, hud_unblend_set_layout_, nullptr);
  }
  hud_unblend_descriptor_pool_ = VK_NULL_HANDLE;
  hud_unblend_pipeline_layout_ = VK_NULL_HANDLE;
  hud_unblend_set_layout_ = VK_NULL_HANDLE;
  hud_unblend_sets_ = {};
}

// The HUD pass's first resolve, after the draw that put the scene under the
// HUD: its target holds the finished frame F.
void Fh1NativeExecutor::UnblendHudAtResolve() {
  hud_unblend_pending_ = false;
  const RegisterFile& regs = register_file_;
  if (regs.Get<reg::RB_COPY_CONTROL>().copy_src_select >= 4) return;  // depth
  const auto color_info = regs.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[0]);
  const auto surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t msaa = uint32_t(surface_info.msaa_samples);
  const uint32_t packed = MakeColorKey(color_info.color_base,
                                       Fh1PitchTiles(surface_info.surface_pitch, msaa), msaa,
                                       color_info.color_format)
                              .Pack();
  Surface* frame = FindSurface(packed);
  if (!frame || packed != hud_snapshot_.key.Pack() || frame->samples != hud_snapshot_.samples ||
      frame->sampled_view == VK_NULL_HANDLE || hud_snapshot_.view == VK_NULL_HANDLE ||
      !EnsureHudUnblendPipeline(frame->samples > 1)) {
    Count("hud_unblend_skipped");
    return;
  }
  const uint32_t width = hud_snapshot_.width;
  const uint32_t height = std::min(hud_snapshot_.height, frame->image_height * scale_);
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  command_processor_.EndRenderPass();
  if (hud_unblend_.image != VK_NULL_HANDLE &&
      (hud_unblend_.width != hud_snapshot_.width || hud_unblend_.height != hud_snapshot_.height)) {
    command_processor_.Fh1AwaitAllQueueOperations();
    DestroyHudUnblendImage();
  }
  if (hud_unblend_.image == VK_NULL_HANDLE) {
    VkImageCreateInfo image_info = {};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    image_info.extent = {hud_snapshot_.width, hud_snapshot_.height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!ui::vulkan::util::CreateDedicatedAllocationImage(
            vulkan_device, image_info, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
            hud_unblend_.image, hud_unblend_.memory)) {
      hud_unblend_ = Surface();
      Skip("hud_unblend_create");
      return;
    }
    VkImageViewCreateInfo view_info = {};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = hud_unblend_.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = image_info.format;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (dfn.vkCreateImageView(device, &view_info, nullptr, &hud_unblend_.view) != VK_SUCCESS) {
      DestroyHudUnblendImage();
      Skip("hud_unblend_create");
      return;
    }
    hud_unblend_.format = image_info.format;
    hud_unblend_.width = hud_snapshot_.width;
    hud_unblend_.height = hud_snapshot_.height;
    hud_unblend_.image_height = hud_snapshot_.height;
  }
  TransitionForSampling(*frame, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  TransitionForSampling(hud_snapshot_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  Transition(hud_unblend_, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_SHADER_WRITE_BIT);
  command_processor_.SubmitBarriers(true);
  const VkDescriptorSet set = hud_unblend_sets_[(frame_ % 4u) * 2u];
  const VkDescriptorImageInfo images[3] = {
      {VK_NULL_HANDLE, frame->sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, hud_snapshot_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, hud_unblend_.view, VK_IMAGE_LAYOUT_GENERAL},
  };
  VkWriteDescriptorSet writes[3] = {};
  for (uint32_t i = 0; i < 3; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType =
        i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[i].pImageInfo = &images[i];
  }
  dfn.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
  DeferredCommandBuffer& command_buffer = command_processor_.deferred_command_buffer();
  command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                         hud_unblend_pipeline_layout_, 0, 1, &set, 0, nullptr);
  struct {
    uint32_t size[2];
    float opaque;
    uint32_t sample_mask;
  } constants = {{width, height}, float(REXCVAR_GET(fh1_hud_unblend_opaque)),
                 frame->key.msaa == uint32_t(xenos::MsaaSamples::k2X) && frame->samples == 4
                     ? 0b1001u
                     : (1u << frame->samples) - 1u};
  command_buffer.CmdVkPushConstants(hud_unblend_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(constants), &constants);
  command_processor_.BindExternalComputePipeline(hud_unblend_pipelines_[frame->samples > 1]);
  command_buffer.CmdVkDispatch((width + 7) / 8, (height + 7) / 8, 1);
  hud_unblend_done_ = true;
  Count("hud_unblend");
}

void Fh1NativeExecutor::ResolveFm3HudToTransmittance(Surface* surface) {
  if (!surface || hud_snapshot_.view == VK_NULL_HANDLE || hud_snapshot_.width == 0 ||
      hud_snapshot_.height == 0 || !EnsureHudUnblendPipeline(hud_snapshot_.samples > 1) ||
      !EnsureHudTransmittance(hud_snapshot_.width, hud_snapshot_.height)) {
    return;
  }
  const uint32_t width = hud_snapshot_.width;
  const uint32_t height = hud_snapshot_.height;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  command_processor_.EndRenderPass();
  TransitionForSampling(hud_snapshot_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  Transition(hud_transmittance_, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_SHADER_WRITE_BIT);
  command_processor_.SubmitBarriers(true);
  const VkDescriptorSet set = hud_unblend_sets_[(frame_ % 4u) * 2u + 1u];
  const VkDescriptorImageInfo images[3] = {
      {VK_NULL_HANDLE, hud_snapshot_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, hud_snapshot_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, hud_transmittance_.view, VK_IMAGE_LAYOUT_GENERAL},
  };
  VkWriteDescriptorSet writes[3] = {};
  for (uint32_t i = 0; i < 3; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType =
        i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[i].pImageInfo = &images[i];
  }
  dfn.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
  DeferredCommandBuffer& command_buffer = command_processor_.deferred_command_buffer();
  command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                         hud_unblend_pipeline_layout_, 0, 1, &set, 0, nullptr);
  struct {
    uint32_t size[2];
    float opaque;
    uint32_t sample_mask;
  } constants = {{width, height}, -1.0f,
                 hud_snapshot_.key.msaa == uint32_t(xenos::MsaaSamples::k2X) &&
                         hud_snapshot_.samples == 4
                     ? 0b1001u
                     : (1u << hud_snapshot_.samples) - 1u};
  command_buffer.CmdVkPushConstants(hud_unblend_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(constants), &constants);
  command_processor_.BindExternalComputePipeline(hud_unblend_pipelines_[hud_snapshot_.samples > 1]);
  command_buffer.CmdVkDispatch((width + 7) / 8, (height + 7) / 8, 1);
  hud_transmittance_has_draws_ = true;
  Count("fm3_hud_transmittance");
}

bool Fh1NativeExecutor::EnsureHudTransmittance(uint32_t width, uint32_t height) {
  if (width == 0 || height == 0) return false;
  if (hud_transmittance_.image != VK_NULL_HANDLE &&
      hud_transmittance_.width == width && hud_transmittance_.height == height) {
    return true;
  }
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (hud_transmittance_.image != VK_NULL_HANDLE) {
    command_processor_.EndRenderPass();
    command_processor_.Fh1AwaitAllQueueOperations();
    DestroyHudTransmittance();
  }
  VkImageCreateInfo image_info = {};
  image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_info.imageType = VK_IMAGE_TYPE_2D;
  image_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  image_info.extent = {width, height, 1};
  image_info.mipLevels = 1;
  image_info.arrayLayers = 1;
  image_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          vulkan_device, image_info, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          hud_transmittance_.image, hud_transmittance_.memory)) {
    return false;
  }
  VkImageViewCreateInfo view_info = {};
  view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_info.image = hud_transmittance_.image;
  view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (dfn.vkCreateImageView(device, &view_info, nullptr, &hud_transmittance_.view) != VK_SUCCESS) {
    DestroyHudTransmittance();
    return false;
  }
  hud_transmittance_.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  hud_transmittance_.width = width;
  hud_transmittance_.height = height;
  hud_transmittance_.image_height = height;
  hud_transmittance_.samples = 1;
  hud_transmittance_.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  return true;
}

void Fh1NativeExecutor::DestroyHudTransmittance() {
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const auto& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (hud_transmittance_.view) dfn.vkDestroyImageView(device, hud_transmittance_.view, nullptr);
  if (hud_transmittance_.image) dfn.vkDestroyImage(device, hud_transmittance_.image, nullptr);
  if (hud_transmittance_.memory) dfn.vkFreeMemory(device, hud_transmittance_.memory, nullptr);
  hud_transmittance_ = Surface();
  hud_transmittance_ready_ = false;
  hud_transmittance_cleared_ = false;
  hud_transmittance_has_draws_ = false;
}

VkImageView Fh1NativeExecutor::TakeHudTransmittance(uint32_t /*width*/, uint32_t /*height*/) {
  const bool ready = hud_transmittance_ready_;
  hud_transmittance_ready_ = false;
  if (native_full_bypass_frame_ || !ready || hud_transmittance_.view == VK_NULL_HANDLE ||
      hud_transmittance_.width == 0 || hud_transmittance_.height == 0) {
    return VK_NULL_HANDLE;
  }
  TransitionForSampling(hud_transmittance_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  return hud_transmittance_.view;
}

void Fh1NativeExecutor::TrimIdle3dSurfaces() {
  if (!initialized_ || surfaces_.empty()) return;
  uint64_t freed_bytes = 0;
  uint32_t freed_count = 0;
  const uint64_t sub = command_processor_.GetCurrentSubmission();
  for (auto it = surfaces_.begin(); it != surfaces_.end();) {
    Surface& surface = it->second;
    const bool keep =
        surface.key.is_depth ||
        (!surface.key.is_depth &&
         (surface.key.format == uint32_t(xenos::ColorRenderTargetFormat::k_8_8_8_8) ||
          surface.key.format == uint32_t(xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) ||
          surface.key.format ==
              uint32_t(xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10)));
    if (keep) {
      ++it;
      continue;
    }
    tiles_.ReleaseOwner(it->first);
    for (SurfaceFront& front : surface_front_) {
      front = SurfaceFront();
    }
    if (!surface.pending_clears.empty()) --pending_clear_surfaces_;
    surface_bytes_ -= surface.bytes;
    freed_bytes += surface.bytes;
    ++freed_count;
    RetiredImage retired;
    retired.submission = sub;
    retired.image = surface.image;
    retired.memory = surface.memory;
    retired.views[0] = surface.view;
    retired.views[1] = surface.uint_view;
    retired.views[2] =
        surface.sampled_view != surface.view && surface.sampled_view != surface.uint_view
            ? surface.sampled_view
            : VK_NULL_HANDLE;
    retired.views[3] = surface.stencil_view;
    retired_images_.push_back(retired);
    it = surfaces_.erase(it);
  }
  if (freed_count > 0) {
    REXGPU_INFO(
        "Native 3D bypass trimmed {} idle Xenos 3D EDRAM surfaces ({:.1f} MB) after 120 frames",
        freed_count, double(freed_bytes) / (1024.0 * 1024.0));
  }
}

void Fh1NativeExecutor::WriteWarmLuminance(float adapted_luminance) {
  if (!std::isfinite(adapted_luminance)) return;
  adapted_luminance = std::clamp(adapted_luminance, 0.01f, 8.0f);
  const uint32_t addr = luminance_readback_guest_addr_.load(std::memory_order_relaxed);
  const uint32_t len = luminance_readback_length_.load(std::memory_order_relaxed);
  if (!addr || len < 4 || len > 4096) return;
  auto* dst = memory_.TranslatePhysical<uint32_t*>(addr);
  if (!dst) return;
  uint32_t bits = 0;
  std::memcpy(&bits, &adapted_luminance, sizeof(bits));
  const uint32_t be_bits = rex::byte_swap(bits);
  const uint32_t count = len >> 2;
  for (uint32_t i = 0; i < count; ++i) dst[i] = be_bits;
}

void Fh1NativeExecutor::LogStats(uint64_t frame) {
  REXGPU_INFO(
      "FH1 native executor (Vulkan) frame={} draws={} resolves={} surfaces={} skips={{{}}} "
      "stats={{{}}}",
      frame, draws_, resolves_, surfaces_.size(), counters_.FormatSkips(),
      counters_.FormatStats());
  {
    uint64_t tested = 0, culled = 0;
    rex::system::TakeFh1OcclusionCounts(tested, culled);
    if (tested) {
      REXGPU_INFO("FH1 occlusion culling: tested={} culled={} ({:.1f} %)", tested, culled,
                  100.0 * double(culled) / double(tested));
    }
  }
  if (gpu_frames_) {
    const double tick_ns = command_processor_.GetVulkanDevice()->properties().timestampPeriod;
    const double scale = tick_ns / 1e6 / double(gpu_frames_);
    REXGPU_INFO(
        "FH1 native executor (Vulkan) gpu ms/frame over {} frames ({} dropped): frame {:.3f} "
        "transfers {:.3f} resolves {:.3f} clears {:.3f} texture_reloads {:.3f} texture_loads "
        "{:.3f}",
        gpu_frames_, gpu_dropped_frames_, gpu_ticks_[kGpuFrame] * scale, gpu_ticks_[kGpuTransfers] * scale,
        gpu_ticks_[kGpuResolves] * scale, gpu_ticks_[kGpuClears] * scale,
        gpu_ticks_[kGpuTextureReloads] * scale, gpu_ticks_[kGpuTextureLoads] * scale);
    std::vector<std::pair<uint64_t, uint32_t>> heavy;
    for (uint32_t i = 0; i < gpu_label_ticks_.size(); ++i) heavy.emplace_back(gpu_label_ticks_[i], i);
    std::sort(heavy.begin(), heavy.end(), std::greater<>());
    std::string top;
    for (size_t i = 0; i < heavy.size() && i < 64; ++i) {
      top += fmt::format("{}{} {:.2f}ms x{:.1f}", i ? "; " : "", gpu_labels_[heavy[i].second],
                         heavy[i].first * scale,
                         double(gpu_label_counts_[heavy[i].second]) / double(gpu_frames_));
    }
    REXGPU_INFO("FH1 native executor (Vulkan) gpu ms/frame by draw rendering: {}", top);
    if (!heavy.empty()) {
      std::vector<std::pair<uint64_t, std::string>> enders;
      for (const auto& [key, count] : gpu_label_enders_) {
        if (key.first == heavy[0].second) enders.emplace_back(count, key.second);
      }
      std::sort(enders.begin(), enders.end(), std::greater<>());
      std::string list;
      for (size_t i = 0; i < enders.size() && i < 8; ++i) {
        list += fmt::format("{}{:.1f} {}", i ? "; " : "", double(enders[i].first) / double(gpu_frames_), enders[i].second);
      }
      REXGPU_INFO("FH1 native executor (Vulkan) heaviest rendering ended by, per frame: {}", list);
    }
    gpu_label_enders_.clear();
    std::fill(gpu_label_ticks_.begin(), gpu_label_ticks_.end(), 0);
    std::fill(gpu_label_counts_.begin(), gpu_label_counts_.end(), 0);
    gpu_ticks_ = {};
    gpu_frames_ = 0;
    gpu_dropped_frames_ = 0;
  }
  if (!transfer_volume_.empty()) {
    std::vector<std::pair<uint64_t, std::string>> volume;
    for (const auto& [pair, tiles] : transfer_volume_) volume.emplace_back(tiles, pair);
    std::sort(volume.begin(), volume.end(), std::greater<>());
    std::string top;
    for (size_t i = 0; i < volume.size() && i < 8; ++i) {
      top += fmt::format("{}{}={}", i ? " " : "", volume[i].second, volume[i].first);
    }
    REXGPU_INFO("FH1 native executor (Vulkan) transfer tile-passes: {}", top);
    transfer_volume_.clear();
  }
  const uint64_t window_frames = frame >= 600 ? 600 : std::max<uint64_t>(frame, 1);
  const auto causes = command_processor_.TakeFh1RenderingCauses();
  const double per_frame = 1.0 / double(window_frames);
  REXGPU_INFO(
      "FH1 native executor (Vulkan) per frame over {} frames: renderings {:.1f} barrier "
      "batches {:.1f}; renderings begun after barriers on the same surfaces {:.1f}, barriers "
      "and new surfaces {:.1f}, new surfaces {:.1f}, other work {:.1f}",
      window_frames, double(command_processor_.TakeRenderingBeginCount()) * per_frame,
      double(command_processor_.TakeBarrierBatchCount()) * per_frame,
      double(causes[VulkanCommandProcessor::kFh1RenderingBarriersSameSurfaces]) * per_frame,
      double(causes[VulkanCommandProcessor::kFh1RenderingBarriersNewSurfaces]) * per_frame,
      double(causes[VulkanCommandProcessor::kFh1RenderingNewSurfaces]) * per_frame,
      double(causes[VulkanCommandProcessor::kFh1RenderingEndedElsewhere]) * per_frame);
  std::vector<std::pair<uint64_t, std::string>> enders;
  for (auto& [name, count] : command_processor_.TakeFh1RenderingEnders()) {
    enders.emplace_back(count, name);
  }
  std::sort(enders.begin(), enders.end(), std::greater<>());
  std::string top;
  for (size_t i = 0; i < enders.size() && i < 6; ++i) {
    top += fmt::format("{}{:.1f} {}", i ? "; " : "", double(enders[i].first) * per_frame,
                       enders[i].second);
  }
  if (!top.empty()) {
    REXGPU_INFO("FH1 native executor (Vulkan) renderings ended by other work, per frame: {}", top);
  }
  // Cumulative shared-memory uploads by kind (as the D3D12 executor logs):
  // requests that uploaded, page ranges, bytes, and bytes uploaded again
  // within the same frame.
  using Kind = SharedMemory::UploadKind;
  const auto stats = [this](Kind kind) {
    const SharedMemory::UploadStats& s = config_.memory->upload_stats(kind);
    return fmt::format("{}/{}/{:.1f}MB (repeat {:.1f}MB)", s.requests, s.ranges,
                       double(s.bytes) / 1048576.0, double(s.repeat_bytes) / 1048576.0);
  };
  REXGPU_INFO("Shared memory uploads since start: vertex {} index {} texture {} memexport {} "
              "other {}",
              stats(Kind::kVertex), stats(Kind::kIndex), stats(Kind::kTexture),
              stats(Kind::kMemexport), stats(Kind::kOther));
}

uint32_t Fh1NativeExecutor::GpuBegin() {
  if (gpu_query_pool_ == VK_NULL_HANDLE) return UINT32_MAX;
  GpuProfileSlot& slot = gpu_slots_[gpu_slot_];
  if (slot.pending) return UINT32_MAX;  // The previous results are not read yet.
  auto& command_buffer = command_processor_.deferred_command_buffer();
  const uint32_t base = gpu_slot_ * kGpuProfileQueries;
  if (!slot.used) {
    // Queries are reset outside rendering; the next draw begins it again.
    command_processor_.EndRenderPass();
    command_buffer.CmdVkResetQueryPool(gpu_query_pool_, base, kGpuProfileQueries);
    // Query 0: where the frame's measured work starts.
    command_buffer.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpu_query_pool_,
                                       base);
    slot.used = 1;
  }
  // The last query stays for the frame's end (GpuEndFrame), so a full slot
  // still closes.
  if (slot.used + 3 > kGpuProfileQueries) return UINT32_MAX;
  const uint32_t query = slot.used++;
  command_buffer.CmdVkWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpu_query_pool_,
                                     base + query);
  return query;
}

void Fh1NativeExecutor::GpuEnd(GpuPhase phase, uint32_t begin) {
  if (begin == UINT32_MAX) return;
  GpuProfileSlot& slot = gpu_slots_[gpu_slot_];
  if (slot.used + 1 >= kGpuProfileQueries) return;
  const uint32_t query = slot.used++;
  command_processor_.deferred_command_buffer().CmdVkWriteTimestamp(
      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpu_query_pool_,
      gpu_slot_ * kGpuProfileQueries + query);
  slot.spans.push_back({uint32_t(phase), begin, query});
}

uint32_t Fh1NativeExecutor::GpuLabel(const std::string& label) {
  auto [it, inserted] = gpu_label_ids_.try_emplace(label, uint32_t(gpu_labels_.size()));
  if (inserted) {
    gpu_labels_.push_back(label);
    gpu_label_ticks_.push_back(0);
    gpu_label_counts_.push_back(0);
  }
  return it->second;
}

void Fh1NativeExecutor::GpuMarkRendering(uint32_t label) {
  // Outside any rendering: the timestamp before it begins.
  if (gpu_rendering_label_ != UINT32_MAX) {
    std::string ender = command_processor_.last_rendering_ender();
    if (ender.size() > 60) ender = ender.substr(0, 60);
    ++gpu_label_enders_[{gpu_rendering_label_, ender}];
  }
  command_processor_.SubmitBarriers(true);
  if (gpu_rendering_label_ != UINT32_MAX) {
    GpuEnd(GpuPhase(kGpuPhases + gpu_rendering_label_), gpu_rendering_begin_);
  }
  gpu_rendering_label_ = label;
  gpu_rendering_begin_ = label == UINT32_MAX ? UINT32_MAX : GpuBegin();
}

void Fh1NativeExecutor::GpuRenderingEnded(const char* ender) {
  if (gpu_query_pool_ == VK_NULL_HANDLE || gpu_rendering_label_ == UINT32_MAX) return;
  std::string name = ender;
  if (name.size() > 60) name = name.substr(0, 60);
  ++gpu_label_enders_[{gpu_rendering_label_, name}];
  GpuEnd(GpuPhase(kGpuPhases + gpu_rendering_label_), gpu_rendering_begin_);
  gpu_rendering_label_ = UINT32_MAX;
  gpu_rendering_begin_ = UINT32_MAX;
}

void Fh1NativeExecutor::VisMarkRendering() {
  // Outside rendering: the queries are reset once, before the frame's first
  // draw rendering; draws before it are not counted.
  if (!vis_reset_) {
    command_processor_.EndRenderPass();
    command_processor_.deferred_command_buffer().CmdVkResetQueryPool(vis_query_pool_, 0,
                                                                     kVisQueries);
    vis_reset_ = true;
  }
  std::string label;
  for (uint32_t i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (bound_bits_ & (1u << i)) label += (label.empty() ? "" : "+") + pending_keys_[i].Describe();
  }
  if (label.empty()) label = "none";
  auto [it, inserted] = vis_label_ids_.try_emplace(label, uint32_t(vis_labels_.size()));
  if (inserted) {
    vis_labels_.push_back(label);
    vis_totals_.emplace_back();
  }
  vis_label_ = it->second;
}

bool Fh1NativeExecutor::VisOracleSkip(uint64_t key) {
  const uint64_t ordinal = vis_ordinals_[key]++;
  vis_key_ = key ^ (ordinal + 1) * 0x9E3779B97F4A7C15ull;
  ++vis_oracle_draws_;
  if (vis_frame_ || !REXCVAR_GET(fh1_visibility_oracle_skip)) return false;
  const auto it = vis_oracle_.find(vis_key_);
  if (it == vis_oracle_.end() || !(it->second & 1) ||
      (REXCVAR_GET(fh1_visibility_oracle_late_only) && !(it->second & 2))) {
    return false;
  }
  ++vis_oracle_skips_;
  return true;
}

bool Fh1NativeExecutor::VisNoDepth() const {
  return vis_frame_ && REXCVAR_GET(fh1_visibility_census_no_depth);
}

uint32_t Fh1NativeExecutor::VisBegin(const Fh1DrawInfo& draw, reg::RB_DEPTHCONTROL depth,
                                     uint32_t vertex_count) {
  if (!vis_frame_ || !vis_reset_ || vis_label_ == UINT32_MAX) return UINT32_MAX;
  // Queries of one type cannot nest: the title's own query owns the pool.
  if (draw.occlusion_query_active || vis_draws_.size() >= kVisQueries) {
    ++vis_skipped_;
    return UINT32_MAX;
  }
  uint32_t kind = 3;
  if (depth.z_enable && depth.zfunc != xenos::CompareFunction::kAlways) {
    const Shader* pixel = draw.pixel_shader;
    const bool late =
        pixel && (!pixel->implicit_early_z_write_allowed() ||
                  (pixel->writes_color_target(0) &&
                   draw_util::DoesCoverageDependOnAlpha(register_file_.Get<reg::RB_COLORCONTROL>())));
    kind = depth.z_write_enable ? (late ? 1 : 0) : 2;
  }
  const uint32_t query = uint32_t(vis_draws_.size());
  vis_draws_.push_back({vis_key_, vis_label_, vertex_count, kind});
  command_processor_.deferred_command_buffer().CmdVkBeginQuery(vis_query_pool_, query, 0);
  return query;
}

void Fh1NativeExecutor::VisEnd(uint32_t query) {
  if (query == UINT32_MAX) return;
  command_processor_.deferred_command_buffer().CmdVkEndQuery(vis_query_pool_, query);
}

void Fh1NativeExecutor::VisDrain() {
  if (!vis_pending_ || command_processor_.GetCompletedSubmission() < vis_submission_) return;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  std::vector<uint64_t> results(vis_draws_.size() * 2);
  if (!vis_draws_.empty()) {
    const VkResult result = vulkan_device->functions().vkGetQueryPoolResults(
        vulkan_device->device(), vis_query_pool_, 0, uint32_t(vis_draws_.size()),
        results.size() * sizeof(uint64_t), results.data(), 2 * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    bool unavailable = result != VK_SUCCESS && result != VK_NOT_READY;
    for (size_t i = 0; i < vis_draws_.size() && !unavailable; ++i) {
      unavailable = !results[i * 2 + 1];
    }
    if (unavailable && vis_retries_++ < 8) return;
    if (unavailable) {
      REXGPU_WARN("FH1 native executor (Vulkan): visibility census frame dropped");
      vis_pending_ = false;
      return;
    }
  }
  vis_pending_ = false;
  for (size_t i = 0; i < vis_draws_.size(); ++i) {
    const VisDraw& draw = vis_draws_[i];
    const uint64_t samples = results[i * 2];
    uint64_t* v = vis_totals_[draw.label].v[draw.kind];
    v[0] += 1;
    v[1] += samples == 0;
    v[2] += samples < 64;
    v[3] += draw.vertices;
    v[4] += samples == 0 ? draw.vertices : 0;
    vis_oracle_[draw.key] = uint8_t(samples == 0) | uint8_t(draw.kind == 1) << 1;
  }
  if (vis_oracle_.size() > 1000000) vis_oracle_.clear();
  if (++vis_frames_ % 10) return;
  // Cumulative, by label and kind, the busiest renderings first.
  std::vector<std::pair<uint64_t, uint32_t>> order;
  uint64_t all[5] = {};
  for (uint32_t label = 0; label < vis_totals_.size(); ++label) {
    uint64_t draws = 0;
    for (const auto& kind : vis_totals_[label].v) {
      draws += kind[0];
      for (int i = 0; i < 5; ++i) all[i] += kind[i];
    }
    order.emplace_back(draws, label);
  }
  std::sort(order.begin(), order.end(), std::greater<>());
  const double frames = double(vis_frames_);
  const auto share = [](uint64_t part, uint64_t whole) {
    return 100.0 * double(part) / double(std::max<uint64_t>(whole, 1));
  };
  REXGPU_INFO(
      "FH1 visibility census over {} frames: {:.0f} draws a frame, {:.1f} % pass no samples "
      "({:.1f} % of vertices), {:.1f} % under 64; {} skipped",
      vis_frames_, double(all[0]) / frames, share(all[1], all[0]), share(all[4], all[3]),
      share(all[2], all[0]), vis_skipped_);
  REXGPU_INFO("FH1 visibility oracle: {} of {} draws dropped since the last report",
              vis_oracle_skips_, vis_oracle_draws_);
  vis_oracle_skips_ = 0;
  vis_oracle_draws_ = 0;
  static const char* const kKinds[] = {"z-write", "z-write-late", "z-test", "no-z"};
  for (size_t i = 0; i < order.size() && i < 12; ++i) {
    const VisTotals& totals = vis_totals_[order[i].second];
    for (uint32_t kind = 0; kind < kVisKinds; ++kind) {
      const uint64_t* v = totals.v[kind];
      if (!v[0]) continue;
      REXGPU_INFO(
          "FH1 visibility census {} {}: {:.1f} draws a frame, hidden {:.1f} % (vertices "
          "{:.1f} % of {:.0f} a frame), under 64 samples {:.1f} %",
          vis_labels_[order[i].second], kKinds[kind], double(v[0]) / frames, share(v[1], v[0]),
          share(v[4], v[3]), double(v[3]) / frames, share(v[2], v[0]));
    }
  }
}

void Fh1NativeExecutor::GpuEndFrame() {
  if (gpu_query_pool_ == VK_NULL_HANDLE) return;
  GpuMarkRendering(UINT32_MAX);
  GpuProfileSlot& slot = gpu_slots_[gpu_slot_];
  if (slot.pending || !slot.used || slot.used >= kGpuProfileQueries) return;
  const uint32_t query = slot.used++;
  command_processor_.deferred_command_buffer().CmdVkWriteTimestamp(
      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpu_query_pool_,
      gpu_slot_ * kGpuProfileQueries + query);
  slot.spans.push_back({uint32_t(kGpuFrame), 0, query});
  slot.submission = command_processor_.GetCurrentSubmission();
  slot.pending = true;
  gpu_slot_ = (gpu_slot_ + 1) % kGpuProfileSlots;
}

void Fh1NativeExecutor::GpuDrain() {
  if (gpu_query_pool_ == VK_NULL_HANDLE) return;
  const ui::vulkan::VulkanDevice* vulkan_device = command_processor_.GetVulkanDevice();
  const uint64_t completed = command_processor_.GetCompletedSubmission();
  std::vector<uint64_t> ticks;
  for (uint32_t index = 0; index < kGpuProfileSlots; ++index) {
    GpuProfileSlot& slot = gpu_slots_[index];
    if (!slot.pending || slot.submission > completed) continue;
    // Each query's value and availability: a query the frame wrote but the
    // driver reports unavailable (Turnip, in the untiled race) costs only the
    // spans that use it, not the whole frame.
    ticks.resize(size_t(slot.used) * 2);
    const VkResult result = vulkan_device->functions().vkGetQueryPoolResults(
        vulkan_device->device(), gpu_query_pool_, index * kGpuProfileQueries, slot.used,
        ticks.size() * sizeof(uint64_t), ticks.data(), 2 * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    uint32_t unavailable = 0;
    for (uint32_t query = 0; query < slot.used; ++query) {
      unavailable += !ticks[size_t(query) * 2 + 1];
    }
    if (result != VK_SUCCESS && result != VK_NOT_READY) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        REXGPU_WARN("FH1 native executor (Vulkan): GPU profile results failed ({}), {} queries",
                    int(result), slot.used);
      }
    } else if (unavailable && slot.retries < 8) {
      // Timestamps that land in a later submission than the one the slot
      // waited on: read the slot again at the next swap.
      ++slot.retries;
      continue;
    } else if (unavailable) {
      static uint32_t warned = 0;
      if (warned < 4) {
        ++warned;
        uint32_t first = 0;
        while (first < slot.used && ticks[size_t(first) * 2 + 1]) ++first;
        REXGPU_WARN(
            "FH1 native executor (Vulkan): GPU profile: {} of {} queries unavailable after {} "
            "swaps (first {})",
            unavailable, slot.used, slot.retries, first);
      }
    }
    const auto available = [&](uint32_t query) { return ticks[size_t(query) * 2 + 1] != 0; };
    const auto tick = [&](uint32_t query) { return ticks[size_t(query) * 2]; };
    bool frame_measured = false;
    // MoltenVK samples timestamps at Metal encoder boundaries, and one after
    // the frame's last encoder may never become available: end the frame at
    // its latest available timestamp instead.
    uint64_t frame_end_tick = 0;
    for (uint32_t query = 1; query < slot.used; ++query) {
      if (available(query)) frame_end_tick = std::max(frame_end_tick, tick(query));
    }
    for (const auto& span : slot.spans) {
      if (span[0] == uint32_t(kGpuFrame) && available(span[1]) &&
          (available(span[2]) || frame_end_tick > tick(span[1]))) {
        frame_measured = true;
      }
    }
    if ((result == VK_SUCCESS || result == VK_NOT_READY) && frame_measured) {
      for (const auto& [phase, begin, end] : slot.spans) {
        if (phase == uint32_t(kGpuFrame) && available(begin) && !available(end)) {
          if (frame_end_tick > tick(begin)) gpu_ticks_[phase] += frame_end_tick - tick(begin);
          continue;
        }
        if (!available(begin) || !available(end) || tick(end) <= tick(begin)) continue;
        if (phase < kGpuPhases) {
          gpu_ticks_[phase] += tick(end) - tick(begin);
        } else if (phase - kGpuPhases < gpu_label_ticks_.size()) {
          gpu_label_ticks_[phase - kGpuPhases] += tick(end) - tick(begin);
          ++gpu_label_counts_[phase - kGpuPhases];
        }
      }
      ++gpu_frames_;
    } else {
      ++gpu_dropped_frames_;
    }
    slot = GpuProfileSlot();
  }
}

}  // namespace rex::graphics::vulkan
