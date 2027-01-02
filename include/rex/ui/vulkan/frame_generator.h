#pragma once
/**
 * Vulkan frame generators (docs/UPSCALING_BACKLOG.md UP-4, UP-5 in Pinyon
 * Shift): from the finished frame the presenter is about to show, and the
 * previous one, a provider writes the frame halfway between them. The
 * presenter shows the generated frame first and the real one half a frame
 * later; nothing on the guest side (its swaps, the step gate, the flip
 * counters) sees the generated frames.
 */

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <rex/ui/upscaler.h>
#include <rex/ui/vulkan/api.h>
#include <rex/ui/vulkan/upscaler.h>

namespace rex {
namespace ui {
namespace vulkan {

class VulkanDevice;

struct FrameGeneratorInfo {
  // Stable name for settings: "fsr3", "dlss", "lsfg".
  std::string id;
  std::string name;
  std::string version;
  bool available = false;
  std::string unavailable_reason;
  // Inputs the provider reads besides the two finished frames.
  bool uses_depth = false;
  bool uses_motion_vectors = false;
  // Generated frames it can make between two real ones (3 for 4x).
  uint32_t max_generated = 1;
};

// present_color is the finished frame at the display size, in
// VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; depth and motion_vectors are the
// render-size camera inputs (as for the temporal upscalers), also shader-read,
// or null; output is VK_IMAGE_LAYOUT_GENERAL, writable by compute shaders.
struct VulkanFrameGeneratorInputs {
  VulkanUpscalerImage present_color;
  // Optional previous real frame's present_color (ping-ponged by the presenter
  // in SHADER_READ_ONLY_OPTIMAL) so generators like MVFG can sample it directly
  // without a full-resolution vkCmdCopyImage every frame.
  VulkanUpscalerImage prev_present_color;
  VulkanUpscalerImage depth;
  VulkanUpscalerImage motion_vectors;
  VulkanUpscalerImage output;
  // With SetGeneratedCount above 1: the later generated frames, in order
  // (output is the first, nearest the previous real frame).
  std::array<VulkanUpscalerImage, 2> extra_outputs = {};
  uint32_t output_count = 1;
  // Render size, motion vector scale, camera, jitter, the time since the
  // previous real frame, and reset (a cut, a resize, a skipped frame).
  UpscalerFrame frame;
  // Grows by one for each real frame given to Dispatch.
  uint64_t frame_id = 0;
  // Where the game's picture is in present_color (letterboxing leaves bars
  // that the camera inputs do not cover).
  int32_t generation_x = 0;
  int32_t generation_y = 0;
  uint32_t generation_width = 0;
  uint32_t generation_height = 0;
};

class VulkanFrameGenerator {
 public:
  virtual ~VulkanFrameGenerator() = default;

  virtual const FrameGeneratorInfo& info() const = 0;
  // Re-probes dynamic/user-supplied providers (e.g. Lossless.dll imported at runtime).
  virtual void RefreshAvailability() {}
  // Resources for this display size and frames rendered up to the maximum
  // render size; kept if they already fit. The previous resources must be
  // out of use by the GPU. False if the provider cannot run.
  virtual bool Prepare(uint32_t display_width, uint32_t display_height,
                       uint32_t max_render_width, uint32_t max_render_height) = 0;
  // Records the generation of the frame between the previous Dispatch's
  // present_color and this one's into output; false if nothing was recorded.
  virtual bool Dispatch(VkCommandBuffer command_buffer,
                        const VulkanFrameGeneratorInputs& inputs) = 0;
  // Optional split-submit seam for hybrid GPU+NPU frame generation.
  virtual bool RequiresSplitSubmit() const { return false; }
  virtual VkSemaphore GetPrePassSignalSemaphore() const { return VK_NULL_HANDLE; }
  virtual int ExportPrePassSyncFd() { return -1; }
  virtual VkSemaphore ImportPostPassSyncFd(int sync_fd) {
    (void)sync_fd;
    return VK_NULL_HANDLE;
  }
  virtual bool RecordPrePass(VkCommandBuffer command_buffer,
                             const VulkanFrameGeneratorInputs& inputs,
                             int* out_wait_sync_fd = nullptr) {
    (void)command_buffer;
    (void)inputs;
    if (out_wait_sync_fd) *out_wait_sync_fd = -1;
    return false;
  }
  virtual bool ExecuteExternal(const VulkanFrameGeneratorInputs& inputs, int wait_sync_fd,
                               int* out_signal_sync_fd = nullptr) {
    (void)inputs;
    (void)wait_sync_fd;
    if (out_signal_sync_fd) *out_signal_sync_fd = -1;
    return false;
  }
  virtual bool RecordPostPass(VkCommandBuffer command_buffer,
                              const VulkanFrameGeneratorInputs& inputs) {
    (void)command_buffer;
    (void)inputs;
    return false;
  }
  // Frees what Prepare made (the GPU must be done with it).
  virtual void Release() = 0;
  // Generated frames per Dispatch, up to info().max_generated; set while
  // released (before the next Prepare).
  virtual void SetGeneratedCount(uint32_t count) { (void)count; }
};

// FSR 3.1 frame generation through the FidelityFX API (the same runtime as
// the FSR upscalers), or null when the build has no FidelityFX API.
std::unique_ptr<VulkanFrameGenerator> CreateVulkanFfxFrameGenerator(const VulkanDevice* device);
// UP-4.3: null when present_dlss_frame_generation is off.
std::unique_ptr<VulkanFrameGenerator> CreateVulkanDlssFrameGenerator(const VulkanDevice* device);
// UP-5.2: LSFG 3.1 from the player's own Lossless.dll, its shaders translated
// at run time. Unavailable (with a reason) when no Lossless.dll is found.
std::unique_ptr<VulkanFrameGenerator> CreateVulkanLsfgFrameGenerator(const VulkanDevice* device);
// Lightweight Vulkan compute motion-vector 2x frame generator (works on every
// Vulkan 1.1+ device including Android without external SDK runtimes).
std::unique_ptr<VulkanFrameGenerator> CreateVulkanMvfgFrameGenerator(const VulkanDevice* device);
// Hybrid Qualcomm Hexagon HTP NPU 2x frame generator (dynamic QNN / LiteRT).
std::unique_ptr<VulkanFrameGenerator> CreateVulkanQnnFrameGenerator(const VulkanDevice* device);
// Qualcomm Adreno Neural Fusion 2x frame generator (dynamic libanf.so on 8 Elite+).
std::unique_ptr<VulkanFrameGenerator> CreateVulkanAnfFrameGenerator(const VulkanDevice* device);

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
