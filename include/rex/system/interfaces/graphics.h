/**
 * @file        system/interfaces/graphics.h
 * @brief       Abstract graphics system interface for dependency injection
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include <rex/system/xtypes.h>
#include <rex/graphics/fh1_frame_inspector.h>

// Forward declarations
namespace rex::runtime {
class FunctionDispatcher;
}
namespace rex::ui {
class GraphicsProvider;
class Presenter;
class WindowedAppContext;
}  // namespace rex::ui
namespace rex::system {

struct NativeGuestOutputRenderContext;
class KernelState;
}

namespace rex::system {

enum class NativeGuestOutputBackend : uint32_t {
  kUnsupported = 0,
  kD3D12 = 1,
  kVulkan = 2,
  // No device: the null backend's swaps (no image, device or context).
  kNull = 3,
  // Direct3D 11 (feature level 11_0).
  kD3D11 = 4,
};

enum class NativeGuestOutputPhase : uint32_t {
  // The guest output has been presented (the only notification).
  kPresented = 1,
};

// Which renderer produced the guest output of a kPresented notification.
enum class NativeGuestOutputPresenter : uint32_t {
  // The FH1 native executor, the only drawing renderer.
  kNativeExecutor = 2,
  // The null backend, which draws nothing.
  kNull = 3,
};

struct NativeGuestOutputRenderContext {
  NativeGuestOutputBackend backend = NativeGuestOutputBackend::kUnsupported;
  NativeGuestOutputPhase phase = NativeGuestOutputPhase::kPresented;
  uint32_t guest_output_width = 0;
  uint32_t guest_output_height = 0;
  uint32_t display_width = 0;
  uint32_t display_height = 0;
  uint32_t output_format = 0;
  void* device = nullptr;
  void* command_context = nullptr;
  void* guest_output = nullptr;
  uint32_t guest_output_state = 0;
  uint64_t submission = 0;
  uint64_t completed_submission = 0;
  uint64_t frame_sequence = 0;
  bool use_pwl_gamma_ramp = false;
  NativeGuestOutputPresenter presenter = NativeGuestOutputPresenter::kNativeExecutor;
};

// Borrowed-VkDevice native 3D scene bridge (Phase 4). All Vulkan handles are
// passed as opaque pointers/uint64_t so rex/system/interfaces/graphics.h stays
// API-agnostic.
struct NativeVulkanDeviceInfo {
  void* instance = nullptr;
  void* physical_device = nullptr;
  void* device = nullptr;
  void* get_instance_proc_addr = nullptr;
  uint32_t graphics_queue_family = 0;
  void* graphics_queue = nullptr;
  void* transfer_queue = nullptr;
  void* queue_lock_user = nullptr;
  void (*lock_queue)(void* user, uint32_t queue_index) = nullptr;
  void (*unlock_queue)(void* user, uint32_t queue_index) = nullptr;
  uint32_t enabled_feature_bits = 0;
};

struct NativePreSwapRequest {
  uint64_t frame_sequence = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t display_surface_width = 0;   // Physical swapchain / display surface width (0 if unknown)
  uint32_t display_surface_height = 0;  // Physical swapchain / display surface height (0 if unknown)
  uint32_t color_format = 0;            // VkFormat (VK_FORMAT_A2B10G10R10_UNORM_PACK32)
  bool want_motion_vectors = false;
  bool want_depth = false;
  bool has_hud = false;
  float jitter_x = 0.0f;  // Render-pixel Halton jitter (upscaler convention)
  float jitter_y = 0.0f;
};

struct NativePreSwapResult {
  bool active = false;
  // Invoked on the executing primary VkCommandBuffer before HUD composite and
  // Xenos PWL gamma ramp. Must leave `color_image` in SHADER_READ_ONLY_OPTIMAL.
  void (*record_callback)(void* vk_command_buffer, void* user) = nullptr;
  void* record_user = nullptr;
  uint64_t color_image = 0;
  uint64_t color_view = 0;
  uint64_t native_hud_view = 0;
  uint64_t depth_image = 0;
  uint64_t depth_view = 0;
  uint64_t motion_image = 0;
  uint64_t motion_view = 0;
  // Optional decoupled Native render & display aspect sizes (compare_mode == 0).
  uint32_t render_width = 0;
  uint32_t render_height = 0;
  uint32_t display_width = 0;
  uint32_t display_height = 0;
  bool pre_scaled_render = false;
  bool suppress_swap_post_aa = false;
  float adapted_luminance = 0.0f;
  float near_plane = 0.25f;
  float far_plane = 12000.0f;
  float fov_y = 1.0472f;
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  bool cut = false;
  // Compare mode (0..5): 0 = full native (with bypass), 1 = half-half
  // (Xenos | Native), 2 = HUD-less Xenos | Native split/diff, 3 = HUD-less
  // Xenos | Native lockstep SBS, 4 = HUD-only transmittance diff/split,
  // 5 = Stage 4 HUD lockstep SBS.
  uint32_t compare_mode = 0;
  float compare_split = 0.5f;
  bool skip_hud_composite = false;
};

struct NativeSceneBridge {
  void* user = nullptr;
  void (*on_device_ready)(void* user, const NativeVulkanDeviceInfo& info) = nullptr;
  void (*on_device_shutdown)(void* user) = nullptr;
  // Called at IssueSwapImpl before PWL gamma; fills `out` if this frame uses
  // native 3D rendering.
  bool (*on_prepare_swap)(void* user, const NativePreSwapRequest& req,
                          NativePreSwapResult& out) = nullptr;
  // Called after the command buffer for this frame has been recorded/submitted
  // (or skipped), releasing per-frame callback state.
  void (*on_finish_swap)(void* user, uint64_t frame_sequence) = nullptr;
};

// Notified after the guest output has been presented. The callback observes
// the presented frame and must not modify the guest output; the return value
// is ignored.
using NativeGuestOutputRenderer = bool (*)(
    const NativeGuestOutputRenderContext& context);

class NativeGuestOutputRendererRegistration {
 public:
  void Set(NativeGuestOutputRenderer renderer) {
    renderer_.store(renderer, std::memory_order_release);
  }
  NativeGuestOutputRenderer Get() const {
    return renderer_.load(std::memory_order_acquire);
  }
  bool IsRegistered() const { return Get() != nullptr; }
  bool Invoke(const NativeGuestOutputRenderContext& context) const {
    NativeGuestOutputRenderer renderer = Get();
    return renderer ? renderer(context) : false;
  }

 private:
  std::atomic<NativeGuestOutputRenderer> renderer_{nullptr};
};

enum class GraphicsShaderStage : uint32_t {
  kVertex = 1,
  kPixel = 2,
  // Host geometry shaders (guest hash 0, the key as the specialization).
  kGeometry = 3,
};

struct GraphicsShaderTextureBinding {
  uint32_t bindless_descriptor_index = 0;
  uint32_t fetch_constant = 0;
  uint32_t dimension = 0;
  uint32_t is_signed = 0;
};

struct GraphicsShaderSamplerBinding {
  uint32_t bindless_descriptor_index = 0;
  uint32_t fetch_constant = 0;
  uint32_t mag_filter = 0;
  uint32_t min_filter = 0;
  uint32_t mip_filter = 0;
  uint32_t aniso_filter = 0;
};

// The bytecode and binding views are borrowed for the duration of the callback
// only. The observer is diagnostic and cannot alter translation or draw state.
struct GraphicsShaderTranslationObservation {
  GraphicsShaderStage stage = GraphicsShaderStage::kVertex;
  uint64_t guest_hash = 0;
  uint64_t specialization_mask = 0;
  const uint8_t* bytecode = nullptr;
  size_t bytecode_size = 0;
  uint32_t translator_version = 0;
  // rex::graphics::Fh1ShaderPack::Backend and its device feature bits.
  uint32_t backend = 0;
  uint32_t device_features = 0;
  bool bindless_resources = false;
  bool edram_rov = false;
  bool gamma_render_target_as_unorm8 = false;
  bool msaa_2x = false;
  uint32_t draw_resolution_scale_x = 1;
  uint32_t draw_resolution_scale_y = 1;
  const GraphicsShaderTextureBinding* texture_bindings = nullptr;
  size_t texture_binding_count = 0;
  const GraphicsShaderSamplerBinding* sampler_bindings = nullptr;
  size_t sampler_binding_count = 0;
  uint32_t used_texture_mask = 0;
};

using GraphicsShaderTranslationObserver = void (*)(
    const GraphicsShaderTranslationObservation& observation);

struct GraphicsFinalDrawTextureIdentity {
  uint32_t fetch_constant = 0;
  uint32_t fetch_words[6] = {};
  uint64_t allocation_id = 0;
  uint64_t payload_generation = 0;
  uint32_t outdated_mask = 0;
};


class IGraphicsSystem {
 public:
  virtual ~IGraphicsSystem() = default;

  // Build the provider + presenter. Safe to call standalone (without a
  // Runtime) to stand up a window + ImGui for an installer. Idempotent.
  // Must be called before SetupGuestGpu if presentation is desired: some
  // backends (e.g. Vulkan) bake swapchain support into the provider, and
  // a headless provider from SetupGuestGpu cannot be upgraded in place.
  virtual X_STATUS SetupPresentation(ui::WindowedAppContext* app_context) = 0;

  // Wire the GPU into the guest address space: MMIO, command processor,
  // vsync worker. Needs the Runtime's dispatcher + kernel state. If
  // SetupPresentation has not been called, a headless provider is built.
  virtual X_STATUS SetupGuestGpu(runtime::FunctionDispatcher* function_dispatcher,
                                 KernelState* kernel_state) = 0;

  virtual bool has_presentation() const = 0;

  // --- Optional capabilities, default no-op -------------------------------

  // Host presentation objects for ReXApp's overlay wiring; custom systems may
  // leave these null.
  virtual ui::GraphicsProvider* provider() const { return nullptr; }
  virtual ui::Presenter* presenter() const { return nullptr; }

  // Optional read-only shader translation observation; observers cannot alter
  // translation or draw behavior.
  virtual void SetShaderTranslationObserver(
      GraphicsShaderTranslationObserver observer) {
    (void)observer;
  }
  virtual void SetNativeGuestOutputRenderer(NativeGuestOutputRenderer renderer) {
    (void)renderer;
  }
  virtual bool HasNativeGuestOutputRenderer() const { return false; }
  // The draw resolution scale the renderer uses, 0 when unknown.
  virtual uint32_t draw_resolution_scale() const { return 0; }
  // FH1: the guest memory of the screen's shadow mask texture, once the GPU
  // backend has resolved it (the Vulkan FH1 executor), for a title hook that
  // replaces the shadow passes with a lit mask; resolves counts its resolves.
  virtual bool fh1_shadow_mask(uint32_t* base, uint32_t* length, uint32_t* resolves) const {
    return false;
  }
  // FH1 (#1070): the scene's size when the title runs its scaled bands
  // (CommandProcessor::set_fh1_scene_size); 0x0 for 1280x720.
  virtual void set_fh1_scene_size(uint32_t width, uint32_t height) {
    (void)width;
    (void)height;
  }
  // Phase 4: register an external borrowed-VkDevice native 3D scene producer,
  // toggle FH1 3D skip + Transmittance-Alpha HUD capture, and write warm
  // adapted luminance into the guest's 32x32 CPU-readback resolve buffer.
  virtual void SetNativeSceneBridge(const NativeSceneBridge* bridge) { (void)bridge; }
  virtual void SetNative3dBypassActive(bool active) { (void)active; }
  virtual bool IsNative3dBypassActive() const { return false; }
  virtual void SetNativeFullBypassActive(bool active) { (void)active; }
  virtual bool IsNativeFullBypassActive() const { return false; }
  virtual void WriteFh1WarmLuminance(float adapted_luminance) { (void)adapted_luminance; }

  // Guest GPU services reached from the xboxkrnl Vd* exports.
  virtual void SetInterruptCallback(uint32_t callback, uint32_t user_data) {
    (void)callback;
    (void)user_data;
  }
  virtual void InitializeRingBuffer(uint32_t ptr, uint32_t size_log2) {
    (void)ptr;
    (void)size_log2;
  }
  virtual void EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2) {
    (void)ptr;
    (void)block_size_log2;
  }

  // Persistent shader/pipeline storage under the cache root. Default: none.
  virtual void InitializeShaderStorage(const std::filesystem::path& cache_root, uint32_t title_id,
                                       bool blocking) {
    (void)cache_root;
    (void)title_id;
    (void)blocking;
  }
  // Wait for any background shader/AOT pipeline prewarm to finish and flush the
  // compiled driver pipeline cache to disk. Returns the number of prewarmed
  // pipelines awaited (0 if none were active).
  virtual uint64_t WaitForShaderStoragePrewarm() { return 0; }

  // One-shot convenience for callers that don't care about the split.
  X_STATUS Setup(runtime::FunctionDispatcher* function_dispatcher, KernelState* kernel_state,
                 ui::WindowedAppContext* app_context, bool with_presentation) {
    if (with_presentation && !has_presentation()) {
      X_STATUS status = SetupPresentation(app_context);
      if (XFAILED(status)) {
        return status;
      }
    }
    return SetupGuestGpu(function_dispatcher, kernel_state);
  }

  // Stop and restart consuming the guest's command buffers (the app in the
  // background); guest threads then wait on the GPU as on a stalled frame.
  virtual void Pause() {}
  virtual void Resume() {}
  // The system is short of memory (Android's onTrimMemory): release caches
  // the renderer can rebuild.
  virtual void ReduceMemory() {}

  virtual void Shutdown() = 0;

  // Optional desktop diagnostics. Snapshots contain CPU-owned data only.
  virtual std::shared_ptr<graphics::Fh1FrameInspector> frame_inspector() const { return {}; }
  virtual bool OpenInspectionDump(const std::filesystem::path&, graphics::Fh1InspectionView) {
    return false;
  }
};

}  // namespace rex::system
