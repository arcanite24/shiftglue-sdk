/**
 * Clean-room Qualcomm Adreno Neural Fusion (ANF) Temporal Super Resolution
 * provider (id = "anf_sr"). Dynamically loads libanf.so matching the official
 * SnapdragonGameStudios/adreno-neural-fusion Vulkan C ABI
 * (ANF_TECHNIQUE_ID_SR_TEMPORAL + anfQueryTechniqueRequirements).
 * Falls back cleanly to SGSR 2 when libanf.so or Snapdragon 8 Elite+ is absent.
 */

#include <cstdint>
#include <memory>
#include <string>

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/npu_device_probe.h>
#include <rex/ui/vulkan/upscaler.h>

#if defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

// Clean-room Adreno Neural Fusion C ABI symbols (SnapdragonGameStudios/adreno-neural-fusion).
[[maybe_unused]] constexpr uint32_t kAnfTechniqueIdSrTemporal = 1u;

using PfnAnfQueryTechniqueRequirements = int32_t (*)(uint32_t technique_id,
                                                     VkPhysicalDevice physical_device,
                                                     void* out_requirements);
using PfnAnfDestroyContext = void (*)(void* context);

class VulkanAnfUpscaler final : public VulkanUpscaler {
 public:
  explicit VulkanAnfUpscaler(const VulkanDevice* device) : device_(device) {
    info_.id = "anf_sr";
    info_.name = "Adreno Neural Fusion SR";
    info_.version = "1.0";
    info_.kind = UpscalerKind::kTemporal;
    info_.mode_mask = (1u << uint32_t(UpscalerMode::kCount)) - 1;
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.uses_jitter = true;
    info_.uses_reactive_mask = false;
    info_.available = false;

    const NpuCapabilities caps = ProbeNpuCapabilities(device_);
    if (!caps.unavailable_reason_anf.empty()) {
      info_.unavailable_reason = caps.unavailable_reason_anf;
      return;
    }

#if defined(__ANDROID__)
    anf_lib_ = dlopen(caps.anf_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!anf_lib_) {
      const char* err = dlerror();
      info_.unavailable_reason =
          std::string("dlopen(libanf.so) failed: ") + (err ? err : "unknown");
      return;
    }
    query_req_ = reinterpret_cast<PfnAnfQueryTechniqueRequirements>(
        dlsym(anf_lib_, "anfQueryTechniqueRequirements"));
    destroy_ctx_ =
        reinterpret_cast<PfnAnfDestroyContext>(dlsym(anf_lib_, "anfDestroyContext"));
    if (!query_req_) {
      dlclose(anf_lib_);
      anf_lib_ = nullptr;
      info_.unavailable_reason =
          "libanf.so missing ANF Vulkan entry points (anfQueryTechniqueRequirements)";
      return;
    }
    // Do not call into libanf.so with an unverified struct pointer until Phase 2
    // wires the exact ANF Vulkan SDK headers and context creation; keep
    // available = false so GetTemporalUpscaler() falls back cleanly to SGSR 2.
    if (!anf_ctx_) {
      dlclose(anf_lib_);
      anf_lib_ = nullptr;
      info_.unavailable_reason =
          "Detected libanf.so on Snapdragon 8 Elite; live ANF SR context dispatch pending Phase 2 "
          "SDK integration (falling back to SGSR 2)";
      return;
    }
    info_.available = true;
#else
    info_.unavailable_reason = "Requires libanf.so on Snapdragon 8 Elite+ (Android)";
#endif
  }

  ~VulkanAnfUpscaler() override { Release(); }

  const UpscalerInfo& info() const override { return info_; }

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    (void)max_render_width;
    (void)max_render_height;
    (void)max_output_width;
    (void)max_output_height;
    (void)hdr;
    return info_.available && anf_ctx_ != nullptr;
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
    (void)command_buffer;
    (void)inputs;
    return false;
  }

  void Release() override {
    if (anf_ctx_ && destroy_ctx_) {
      destroy_ctx_(anf_ctx_);
      anf_ctx_ = nullptr;
    }
#if defined(__ANDROID__)
    if (anf_lib_) {
      dlclose(anf_lib_);
      anf_lib_ = nullptr;
    }
#endif
  }

 private:
  const VulkanDevice* device_ = nullptr;
  UpscalerInfo info_{};
  void* anf_lib_ = nullptr;
  void* anf_ctx_ = nullptr;
  PfnAnfQueryTechniqueRequirements query_req_ = nullptr;
  PfnAnfDestroyContext destroy_ctx_ = nullptr;
};

}  // namespace

std::unique_ptr<VulkanUpscaler> CreateVulkanAnfUpscaler(const VulkanDevice* device) {
  return std::make_unique<VulkanAnfUpscaler>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
