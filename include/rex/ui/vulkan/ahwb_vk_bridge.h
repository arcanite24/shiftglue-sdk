#pragma once
/**
 * Ring-buffered AHardwareBuffer <-> VkBuffer + VK_KHR_external_semaphore_fd
 * zero-copy bridge for GPU <-> Qualcomm Hexagon HTP NPU handoff, with explicit
 * staging fallback and telemetry counters.
 */

#include <array>
#include <cstdint>
#include <string>

#include <rex/ui/vulkan/api.h>

struct AHardwareBuffer;

namespace rex {
namespace ui {
namespace vulkan {

class VulkanDevice;

enum class AhwbBridgeMode : uint8_t {
  kUninitialized = 0,
  kAhwbZeroCopy = 1,  // Android AHardwareBuffer BLOB + VK_ANDROID_external_memory
  kHostStaging = 2,   // Portable host-visible VkBuffer / staging fallback
};

struct AhwbBridgeTelemetry {
  AhwbBridgeMode active_mode = AhwbBridgeMode::kUninitialized;
  uint64_t zero_copy_binds = 0;
  uint64_t staging_fallbacks = 0;
  uint64_t sync_fd_handoffs = 0;
  uint32_t slot_count = 0;
  size_t slot_bytes = 0;
};

struct AhwbBufferSlot {
  AHardwareBuffer* ahwb = nullptr;
  VkBuffer vk_buffer = VK_NULL_HANDLE;
  VkDeviceMemory vk_memory = VK_NULL_HANDLE;
  VkSemaphore gpu_to_npu_sem = VK_NULL_HANDLE;
  VkSemaphore npu_to_gpu_sem = VK_NULL_HANDLE;
  void* mapped_ptr = nullptr;
  size_t size_bytes = 0;
  int dma_buf_fd = -1;
};

class AhwbVkBridge {
 public:
  static constexpr uint32_t kRingSlots = 3;

  AhwbVkBridge() = default;
  ~AhwbVkBridge();

  AhwbVkBridge(const AhwbVkBridge&) = delete;
  AhwbVkBridge& operator=(const AhwbVkBridge&) = delete;

  // Initializes ring-buffered transfer slots of size_bytes each. When running
  // on Android with VK_ANDROID_external_memory_android_hardware_buffer enabled,
  // allocates AHARDWAREBUFFER_FORMAT_BLOB zero-copy buffers; otherwise falls
  // back cleanly to portable host staging memory with explicit telemetry.
  bool Initialize(const VulkanDevice* device, size_t slot_bytes);
  void Release();

  bool IsInitialized() const noexcept {
    return telemetry_.active_mode != AhwbBridgeMode::kUninitialized;
  }
  AhwbBufferSlot& AcquireNextSlot();
  int ExportGpuToNpuSyncFd(AhwbBufferSlot& slot);
  bool ImportNpuToGpuSyncFd(AhwbBufferSlot& slot, int sync_fd);

  AhwbBridgeTelemetry GetTelemetry() const noexcept { return telemetry_; }

 private:
  const VulkanDevice* device_ = nullptr;
  std::array<AhwbBufferSlot, kRingSlots> slots_{};
  uint32_t next_slot_ = 0;
  AhwbBridgeTelemetry telemetry_{};
};

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
