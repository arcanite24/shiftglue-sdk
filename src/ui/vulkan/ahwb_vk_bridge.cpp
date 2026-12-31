/**
 * Ring-buffered AHardwareBuffer <-> VkBuffer + VK_KHR_external_semaphore_fd
 * zero-copy bridge for GPU <-> Qualcomm Hexagon HTP NPU handoff.
 */

#include <rex/ui/vulkan/ahwb_vk_bridge.h>

#include <cstdlib>
#include <cstring>

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>

#if defined(__ANDROID__)
#include <android/hardware_buffer.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

#if defined(__ANDROID__)
struct AndroidNativeHandle {
  int version;
  int numFds;
  int numInts;
  int data[1];
};

using PfnAhwbAllocate = int (*)(const AHardwareBuffer_Desc*, AHardwareBuffer**);
using PfnAhwbRelease = void (*)(AHardwareBuffer*);
using PfnAhwbLock = int (*)(AHardwareBuffer*, uint64_t, int32_t, const ARect*, void**);
using PfnAhwbUnlock = int (*)(AHardwareBuffer*, int32_t*);
using PfnAhwbGetNativeHandle = const AndroidNativeHandle* (*)(const AHardwareBuffer*);

struct AndroidAhwbFuncs {
  void* lib = nullptr;
  PfnAhwbAllocate allocate = nullptr;
  PfnAhwbRelease release = nullptr;
  PfnAhwbLock lock = nullptr;
  PfnAhwbUnlock unlock = nullptr;
  PfnAhwbGetNativeHandle get_native_handle = nullptr;

  static AndroidAhwbFuncs& Get() {
    static AndroidAhwbFuncs f;
    static bool loaded = false;
    if (!loaded) {
      loaded = true;
      f.lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
      if (f.lib) {
        f.allocate = reinterpret_cast<PfnAhwbAllocate>(dlsym(f.lib, "AHardwareBuffer_allocate"));
        f.release = reinterpret_cast<PfnAhwbRelease>(dlsym(f.lib, "AHardwareBuffer_release"));
        f.lock = reinterpret_cast<PfnAhwbLock>(dlsym(f.lib, "AHardwareBuffer_lock"));
        f.unlock = reinterpret_cast<PfnAhwbUnlock>(dlsym(f.lib, "AHardwareBuffer_unlock"));
        f.get_native_handle = reinterpret_cast<PfnAhwbGetNativeHandle>(
            dlsym(f.lib, "AHardwareBuffer_getNativeHandle"));
      }
    }
    return f;
  }

  bool Ready() const { return allocate && release && lock && unlock; }
};
#endif

}  // namespace

AhwbVkBridge::~AhwbVkBridge() { Release(); }

bool AhwbVkBridge::Initialize(const VulkanDevice* device, size_t slot_bytes) {
  Release();
  if (slot_bytes == 0) return false;
  device_ = device;
  telemetry_ = {};
  telemetry_.slot_count = kRingSlots;
  telemetry_.slot_bytes = slot_bytes;

#if defined(__ANDROID__)
  const bool can_ahwb =
      device_ != nullptr &&
      device_->extensions().ext_ANDROID_external_memory_android_hardware_buffer &&
      AndroidAhwbFuncs::Get().Ready();
  if (can_ahwb) {
    auto& afn = AndroidAhwbFuncs::Get();
    const auto& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    bool all_ok = true;

    for (uint32_t i = 0; i < kRingSlots; ++i) {
      AHardwareBuffer_Desc desc = {};
      desc.width = static_cast<uint32_t>(slot_bytes);
      desc.height = 1;
      desc.layers = 1;
      desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
      // Pure zero-copy GPU <-> NPU AHardwareBuffer (avoids CPU cache maintenance overhead).
      desc.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER |
                   AHARDWAREBUFFER_USAGE_CPU_READ_NEVER |
                   AHARDWAREBUFFER_USAGE_CPU_WRITE_NEVER;
      if (afn.allocate(&desc, &slots_[i].ahwb) != 0 || !slots_[i].ahwb) {
        all_ok = false;
        break;
      }
      if (afn.get_native_handle) {
        const AndroidNativeHandle* nh = afn.get_native_handle(slots_[i].ahwb);
        if (nh && nh->numFds >= 1 && nh->data[0] >= 0) {
          slots_[i].dma_buf_fd = dup(nh->data[0]);
        }
      }

      VkExternalMemoryBufferCreateInfo ext_buf = {
          VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
      ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
      VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bci.pNext = &ext_buf;
      bci.size = slot_bytes;
      bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (dfn.vkCreateBuffer(vk_dev, &bci, nullptr, &slots_[i].vk_buffer) != VK_SUCCESS) {
        all_ok = false;
        break;
      }

      if (!dfn.vkGetAndroidHardwareBufferPropertiesANDROID) {
        all_ok = false;
        break;
      }
      VkAndroidHardwareBufferPropertiesANDROID props = {
          VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
      if (dfn.vkGetAndroidHardwareBufferPropertiesANDROID(vk_dev, slots_[i].ahwb, &props) !=
          VK_SUCCESS) {
        all_ok = false;
        break;
      }
      uint32_t mem_idx = UINT32_MAX;
      for (uint32_t bit = 0; bit < 32; ++bit) {
        if (props.memoryTypeBits & (1u << bit)) {
          mem_idx = bit;
          break;
        }
      }
      if (mem_idx == UINT32_MAX) {
        all_ok = false;
        break;
      }
      VkImportAndroidHardwareBufferInfoANDROID import_info = {
          VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
      import_info.buffer = slots_[i].ahwb;
      VkMemoryDedicatedAllocateInfo ded_info = {
          VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
      ded_info.pNext = &import_info;
      ded_info.buffer = slots_[i].vk_buffer;
      VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      mai.pNext = &ded_info;
      mai.allocationSize = props.allocationSize;
      mai.memoryTypeIndex = mem_idx;
      if (dfn.vkAllocateMemory(vk_dev, &mai, nullptr, &slots_[i].vk_memory) == VK_SUCCESS &&
          dfn.vkBindBufferMemory(vk_dev, slots_[i].vk_buffer, slots_[i].vk_memory, 0) ==
              VK_SUCCESS) {
        slots_[i].size_bytes = slot_bytes;
        ++telemetry_.zero_copy_binds;
      } else {
        all_ok = false;
        break;
      }

      if (device_->extensions().ext_KHR_external_semaphore_fd) {
        VkExportSemaphoreCreateInfo esci = {VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        sci.pNext = &esci;
        dfn.vkCreateSemaphore(vk_dev, &sci, nullptr, &slots_[i].gpu_to_npu_sem);
        dfn.vkCreateSemaphore(vk_dev, &sci, nullptr, &slots_[i].npu_to_gpu_sem);
      }
    }

    if (all_ok) {
      telemetry_.active_mode = AhwbBridgeMode::kAhwbZeroCopy;
      REXLOG_INFO("AhwbVkBridge: initialized {}x {} B zero-copy AHardwareBuffer ring", kRingSlots,
                  slot_bytes);
      return true;
    }
    Release();
  }
#endif

  // Portable host-staging fallback (desktop CTests or devices without AHWB).
  for (uint32_t i = 0; i < kRingSlots; ++i) {
    slots_[i].mapped_ptr = std::calloc(1, slot_bytes);
    if (!slots_[i].mapped_ptr) {
      Release();
      return false;
    }
    slots_[i].size_bytes = slot_bytes;
  }
  telemetry_.active_mode = AhwbBridgeMode::kHostStaging;
  telemetry_.slot_count = kRingSlots;
  telemetry_.slot_bytes = slot_bytes;
  ++telemetry_.staging_fallbacks;
  return true;
}

void AhwbVkBridge::Release() {
  for (uint32_t i = 0; i < kRingSlots; ++i) {
    auto& s = slots_[i];
    if (device_) {
      const auto& dfn = device_->functions();
      const VkDevice vk_dev = device_->device();
      if (s.gpu_to_npu_sem != VK_NULL_HANDLE) {
        dfn.vkDestroySemaphore(vk_dev, s.gpu_to_npu_sem, nullptr);
      }
      if (s.npu_to_gpu_sem != VK_NULL_HANDLE) {
        dfn.vkDestroySemaphore(vk_dev, s.npu_to_gpu_sem, nullptr);
      }
      if (s.vk_buffer != VK_NULL_HANDLE) {
        dfn.vkDestroyBuffer(vk_dev, s.vk_buffer, nullptr);
      }
      if (s.vk_memory != VK_NULL_HANDLE) {
        dfn.vkFreeMemory(vk_dev, s.vk_memory, nullptr);
      }
    }
#if defined(__ANDROID__)
    if (s.ahwb && AndroidAhwbFuncs::Get().release) {
      AndroidAhwbFuncs::Get().release(s.ahwb);
    }
    if (s.dma_buf_fd >= 0) {
      close(s.dma_buf_fd);
    }
#endif
    if (s.mapped_ptr && telemetry_.active_mode == AhwbBridgeMode::kHostStaging) {
      std::free(s.mapped_ptr);
    }
    s = {};
  }
  device_ = nullptr;
  next_slot_ = 0;
  telemetry_.active_mode = AhwbBridgeMode::kUninitialized;
}

AhwbBufferSlot& AhwbVkBridge::AcquireNextSlot() {
  const uint32_t idx = next_slot_ % kRingSlots;
  next_slot_ = (next_slot_ + 1u) % kRingSlots;
  return slots_[idx];
}

int AhwbVkBridge::ExportGpuToNpuSyncFd(AhwbBufferSlot& slot) {
#if defined(__ANDROID__)
  if (device_ && device_->extensions().ext_KHR_external_semaphore_fd &&
      device_->functions().vkGetSemaphoreFdKHR && slot.gpu_to_npu_sem != VK_NULL_HANDLE) {
    VkSemaphoreGetFdInfoKHR info = {VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    info.semaphore = slot.gpu_to_npu_sem;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fd = -1;
    if (device_->functions().vkGetSemaphoreFdKHR(device_->device(), &info, &fd) == VK_SUCCESS) {
      ++telemetry_.sync_fd_handoffs;
      return fd;
    }
  }
#else
  (void)slot;
#endif
  return -1;
}

bool AhwbVkBridge::ImportNpuToGpuSyncFd(AhwbBufferSlot& slot, int sync_fd) {
#if defined(__ANDROID__)
  if (sync_fd < 0) return false;
  if (device_ && device_->extensions().ext_KHR_external_semaphore_fd &&
      device_->functions().vkImportSemaphoreFdKHR && slot.npu_to_gpu_sem != VK_NULL_HANDLE) {
    VkImportSemaphoreFdInfoKHR info = {VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    info.semaphore = slot.npu_to_gpu_sem;
    info.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    info.fd = sync_fd;
    if (device_->functions().vkImportSemaphoreFdKHR(device_->device(), &info) == VK_SUCCESS) {
      ++telemetry_.sync_fd_handoffs;
      return true;
    }
  }
  close(sync_fd);
#else
  (void)slot;
  (void)sync_fd;
#endif
  return false;
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
