#pragma once
/**
 * Vulkan temporal upscaler providers (rex/ui/upscaler.h).
 */

#include <cstdint>
#include <memory>
#include <vector>

#include <rex/ui/upscaler.h>
#include <rex/ui/vulkan/api.h>

namespace rex {
namespace ui {
namespace vulkan {

class VulkanDevice;

struct VulkanUpscalerImage {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t width = 0;
  uint32_t height = 0;
  // Images that were created with storage usage (the output must be).
  VkImageUsageFlags usage = 0;
};

// Inputs are in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, readable by compute
// shaders; the output is in VK_IMAGE_LAYOUT_GENERAL, writable by them. Missing
// optional inputs have a null image.
struct VulkanUpscalerInputs {
  VulkanUpscalerImage color;
  // R32_SFLOAT or a depth format, 0 near and 1 far unless depth_inverted.
  VulkanUpscalerImage depth;
  // RG16_SFLOAT, in render pixels after motion_vector_scale.
  VulkanUpscalerImage motion_vectors;
  VulkanUpscalerImage reactive_mask;
  VulkanUpscalerImage transparency_mask;
  VulkanUpscalerImage output;
  UpscalerFrame frame;
};

class VulkanUpscaler {
 public:
  virtual ~VulkanUpscaler() = default;

  virtual const UpscalerInfo& info() const = 0;
  // Re-probes dynamic/user-supplied providers (e.g. Lossless.dll imported at runtime).
  virtual void RefreshAvailability() {}
  // Creates the provider's resources for frames up to these sizes, or keeps
  // them if they already fit. The previous resources must be out of use by
  // the GPU. False if the provider cannot run.
  virtual bool Prepare(uint32_t max_render_width, uint32_t max_render_height,
                       uint32_t max_output_width, uint32_t max_output_height, bool hdr) = 0;
  // Records the upscale; false if nothing was recorded.
  virtual bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) = 0;
  // Optional split-submit seam for external co-processors (e.g. Qualcomm Hexagon
  // HTP NPU). GPU-only providers keep RequiresSplitSubmit() == false with zero
  // behavioral change.
  virtual bool RequiresSplitSubmit() const { return false; }
  virtual VkSemaphore GetPrePassSignalSemaphore() const { return VK_NULL_HANDLE; }
  virtual int ExportPrePassSyncFd() { return -1; }
  virtual VkSemaphore ImportPostPassSyncFd(int sync_fd) {
    (void)sync_fd;
    return VK_NULL_HANDLE;
  }
  virtual bool RecordPrePass(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs,
                             int* out_wait_sync_fd = nullptr) {
    (void)command_buffer;
    (void)inputs;
    if (out_wait_sync_fd) *out_wait_sync_fd = -1;
    return false;
  }
  virtual bool ExecuteExternal(const VulkanUpscalerInputs& inputs, int wait_sync_fd,
                               int* out_signal_sync_fd = nullptr) {
    (void)inputs;
    (void)wait_sync_fd;
    if (out_signal_sync_fd) *out_signal_sync_fd = -1;
    return false;
  }
  virtual bool RecordPostPass(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) {
    (void)command_buffer;
    (void)inputs;
    return false;
  }
  // Frees the resources Prepare made (the GPU must be done with them).
  virtual void Release() = 0;
};

// The temporal providers built into this build, available or not.
std::vector<std::unique_ptr<VulkanUpscaler>> CreateVulkanUpscalers(const VulkanDevice* device);

// DLSS through NGX, or null when the build has no DLSS (REX_HAS_DLSS).
std::unique_ptr<VulkanUpscaler> CreateVulkanDlssUpscaler(const VulkanDevice* device);

// Intel XeSS Super Resolution (DP4a + XMX), or null when the build has no XeSS.
std::unique_ptr<VulkanUpscaler> CreateVulkanXessUpscaler(const VulkanDevice* device);
std::vector<const char*> GetVulkanXessInstanceExtensions();
std::vector<const char*> GetVulkanXessDeviceExtensions(VkInstance instance,
                                                       VkPhysicalDevice physical_device);

// Lightweight built-in Karis-weighted TAA / TAA-U provider (every Vulkan device).
std::unique_ptr<VulkanUpscaler> CreateVulkanTaaUpscaler(const VulkanDevice* device);

// Mobile-tuned 2-pass Qualcomm SGSR 2 temporal AA & upscaler (every Vulkan device).
std::unique_ptr<VulkanUpscaler> CreateVulkanSgsr2Upscaler(const VulkanDevice* device);

// Qualcomm Hexagon HTP NPU neural super resolution (dynamic QNN / LiteRT).
std::unique_ptr<VulkanUpscaler> CreateVulkanQnnUpscaler(const VulkanDevice* device);

// Qualcomm Adreno Neural Fusion (dynamic libanf.so on Snapdragon 8 Elite+).
std::unique_ptr<VulkanUpscaler> CreateVulkanAnfUpscaler(const VulkanDevice* device);

// Lossless Scaling 1 (LS1) spatial CNN upscaler from the player's Lossless.dll.
std::unique_ptr<VulkanUpscaler> CreateVulkanLs1Upscaler(const VulkanDevice* device);

// Extensions the providers need on the instance, and on a device of this
// vendor (NGX for DLSS). Instance and device creation enable those that are
// supported. The names stay valid for the life of the process.
std::vector<const char*> GetVulkanUpscalerInstanceExtensions();
std::vector<const char*> GetVulkanUpscalerDeviceExtensions(VkInstance instance,
                                                           VkPhysicalDevice physical_device,
                                                           uint32_t vendor_id);

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
