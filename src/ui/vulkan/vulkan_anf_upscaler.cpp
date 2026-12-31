/**
 * Qualcomm Adreno Neural Fusion (ANF) Temporal Super Resolution provider
 * (id = "anf_sr"). Dynamically loads libanf.so (GetAnfFunctions) against the
 * official BSD-3-Clause ANF Vulkan C ABI headers. Falls back cleanly to SGSR 2
 * when libanf.so or a supported GPU (Adreno 840/845/850 on stock Qualcomm
 * Vulkan + OpenCL) is absent.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <rex/logging.h>
#include <rex/ui/vulkan/api.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/npu_device_probe.h>
#include <rex/ui/vulkan/upscaler.h>

#include <anf.h>
#include <anf_sr.h>
#include <anf_types.h>
#include <anf_types_vk.h>

#if defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

using PfnGetAnfFunctions = void (*)(AnfFunctions*);

void AnfSrLogCallback(AnfLogLevel level, const char* message) {
  if (!message) return;
  if (level == ANF_LOG_LEVEL_ERROR) {
    REXLOG_WARN("ANF[SR] error: {}", message);
  } else if (level == ANF_LOG_LEVEL_WARNING) {
    REXLOG_WARN("ANF[SR] warn: {}", message);
  } else {
    REXLOG_INFO("ANF[SR]: {}", message);
  }
}

AnfFormat VkFormatToAnfFormat(VkFormat fmt) noexcept {
  switch (fmt) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
      return ANF_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      return ANF_FORMAT_B10G11R11_UFLOAT;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return ANF_FORMAT_R16G16B16A16_FLOAT;
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
      return ANF_FORMAT_D32_FLOAT;
    case VK_FORMAT_D24_UNORM_S8_UINT:
      return ANF_FORMAT_D24S8_UNORM;
    case VK_FORMAT_R16G16_SFLOAT:
      return ANF_FORMAT_R16G16_FLOAT;
    default:
      return ANF_FORMAT_UNKNOWN;
  }
}

AnfResourceParamDesc MakeAnfTexParam(AnfResourceLabel label, const VulkanUpscalerImage& img,
                                     VkImageLayout layout) {
  AnfResourceParamDesc desc = {};
  desc.header.type = ANF_STYPE_RESOURCE_PARAM_DESC;
  desc.resourceLabel = label;
  desc.resourceDesc.header.type = ANF_STYPE_RESOURCE_DESC;
  desc.resourceDesc.type = ANF_RESOURCE_TYPE_TEXTURE2D;
  desc.resourceDesc.format = VkFormatToAnfFormat(img.format);
  desc.resourceDesc.layout = static_cast<uint32_t>(layout);
  desc.resourceDesc.textureDims.width = img.width;
  desc.resourceDesc.textureDims.height = img.height;
  desc.resourceDesc.textureDims.numArrayLayers = 1u;
  desc.resourceDesc.textureDims.mipCount = 1u;
  desc.resourceDesc.resource = reinterpret_cast<AnfClientResource>(img.image);
  return desc;
}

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
    if (!device_ || !device_->vulkan_instance()) {
      info_.unavailable_reason = "Vulkan device unavailable for ANF SR";
      return;
    }
    anf_lib_ = dlopen(caps.anf_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!anf_lib_) {
      anf_lib_ = dlopen("libanf.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!anf_lib_) {
      const char* err = dlerror();
      info_.unavailable_reason =
          std::string("dlopen(libanf.so) failed: ") + (err ? err : "unknown");
      return;
    }
    auto get_fns = reinterpret_cast<PfnGetAnfFunctions>(dlsym(anf_lib_, "GetAnfFunctions"));
    if (!get_fns) {
      ShutdownInstance();
      info_.unavailable_reason = "libanf.so missing GetAnfFunctions entry point";
      return;
    }
    get_fns(&anf_);
    if (!anf_.CreateInstance || !anf_.DestroyInstance || !anf_.SetInstanceClientAPIAdapterInfo ||
        !anf_.IsTechniqueSupported || !anf_.QueryTechniqueRequirements || !anf_.CreateTechnique ||
        !anf_.DestroyTechnique || !anf_.DispatchTechnique) {
      ShutdownInstance();
      info_.unavailable_reason = "libanf.so returned incomplete AnfFunctions table";
      return;
    }

    if (anf_.QueryAnfVersion) {
      AnfVersion ver = {};
      if (anf_.QueryAnfVersion(&ver) == ANF_RESULT_SUCCESS) {
        info_.version = std::to_string(ver.major) + "." + std::to_string(ver.minor) + "." +
                        std::to_string(ver.build);
      }
    }

    AnfApplicationInfo app_info = {};
    app_info.header.type = ANF_STYPE_APPLICATION_INFO;
    app_info.pApplicationName = "PinyonShift";
    app_info.applicationVersion = 1u;
    app_info.pEngineName = "ShiftEngine";
    app_info.engineVersion = 1u;

    AnfInstanceCreateInfo inst_ci = {};
    inst_ci.header.type = ANF_STYPE_INSTANCE_CREATE_INFO;
    inst_ci.clientApi = ANF_CLIENT_API_VULKAN;
    inst_ci.logLevel = ANF_LOG_LEVEL_WARNING;
    inst_ci.logMessageCallback = AnfSrLogCallback;
    inst_ci.pApplicationInfo = &app_info;

    if (anf_.CreateInstance(&inst_ci, &anf_instance_) != ANF_RESULT_SUCCESS || !anf_instance_) {
      ShutdownInstance();
      info_.unavailable_reason = "AnfCreateInstance failed (falling back to SGSR 2)";
      return;
    }

    const AnfTechniqueRequirements* reqs = nullptr;
    if (anf_.QueryTechniqueRequirements(anf_instance_, ANF_TECHNIQUE_ID_SR_TEMPORAL, &reqs) !=
            ANF_RESULT_SUCCESS ||
        !reqs) {
      ShutdownInstance();
      info_.unavailable_reason =
          "AnfQueryTechniqueRequirements(SR_TEMPORAL) failed (falling back to SGSR 2)";
      return;
    }

    AnfAdapterInfoVulkan adapter = {};
    adapter.header.type = ANF_STYPE_ADAPTER_INFO_VULKAN;
    adapter.instance = device_->vulkan_instance()->instance();
    adapter.physicalDevice = device_->physical_device();
    adapter.device = device_->device();

    const AnfResult sup_res =
        anf_.IsTechniqueSupported(anf_instance_, ANF_TECHNIQUE_ID_SR_TEMPORAL, &adapter.header);
    if (sup_res != ANF_RESULT_SUCCESS) {
      ShutdownInstance();
      info_.unavailable_reason =
          "Adreno Neural Fusion SR not supported on " + caps.gpu_model +
          " (requires Adreno 840/845/850 stock Qualcomm Vulkan + OpenCL; falling back to SGSR 2)";
      REXLOG_INFO("VulkanAnfUpscaler: {}", info_.unavailable_reason);
      return;
    }

    const uint32_t qfam = device_->queue_family_graphics_compute();
    if (qfam == UINT32_MAX || qfam >= device_->queue_families().size() ||
        device_->queue_families()[qfam].queues.empty()) {
      ShutdownInstance();
      info_.unavailable_reason = "Graphics/compute Vulkan queue unavailable for ANF SR";
      return;
    }
    VkQueue gfx_queue = device_->queue_families()[qfam].queues[0]->queue;
    uint32_t qfam_copy = qfam;
    AnfQueueInfoVulkan queue_info = {};
    queue_info.header.type = ANF_STYPE_QUEUE_INFO_VULKAN;
    queue_info.numQueues = 1u;
    queue_info.pQueues = &gfx_queue;
    queue_info.pQueueFamilyIndices = &qfam_copy;
    adapter.header.pNext = &queue_info.header;

    if (anf_.SetInstanceClientAPIAdapterInfo(anf_instance_, &adapter.header) !=
        ANF_RESULT_SUCCESS) {
      ShutdownInstance();
      info_.unavailable_reason =
          "AnfSetInstanceClientAPIAdapterInfo failed for SR (falling back to SGSR 2)";
      return;
    }

    info_.available = true;
    REXLOG_INFO("VulkanAnfUpscaler: Adreno Neural Fusion SR v{} active on {}", info_.version,
                caps.gpu_model);
#else
    info_.unavailable_reason =
        "Requires libanf.so on Adreno 840/845/850 (Snapdragon 8 Elite Gen 5/6+ Android)";
#endif
  }

  ~VulkanAnfUpscaler() override {
    Release();
    ShutdownInstance();
  }

  const UpscalerInfo& info() const override { return info_; }

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    (void)hdr;
    if (!info_.available || !anf_instance_ || !max_render_width || !max_render_height ||
        !max_output_width || !max_output_height) {
      return false;
    }
    return EnsureTechnique(max_render_width, max_render_height, max_output_width,
                           max_output_height);
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
    if (!info_.available || !anf_instance_ || command_buffer == VK_NULL_HANDLE ||
        !inputs.color.image || !inputs.depth.image || !inputs.motion_vectors.image ||
        !inputs.output.image) {
      return false;
    }
    const uint32_t in_w = inputs.color.width;
    const uint32_t in_h = inputs.color.height;
    const uint32_t out_w = inputs.output.width;
    const uint32_t out_h = inputs.output.height;
    if (!EnsureTechnique(in_w, in_h, out_w, out_h)) {
      return false;
    }

    std::array<AnfResourceParamDesc, 4> params = {
        MakeAnfTexParam(ANF_RESOURCE_LABEL_INPUT_COLOR, inputs.color,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        MakeAnfTexParam(ANF_RESOURCE_LABEL_DEPTH, inputs.depth,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        MakeAnfTexParam(ANF_RESOURCE_LABEL_MOTION_VECTORS, inputs.motion_vectors,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        MakeAnfTexParam(ANF_RESOURCE_LABEL_OUTPUT_COLOR, inputs.output, VK_IMAGE_LAYOUT_GENERAL),
    };
    for (const auto& p : params) {
      if (p.resourceDesc.format == ANF_FORMAT_UNKNOWN) {
        return false;
      }
    }

    AnfSRDispatch sr_dispatch = {};
    sr_dispatch.header.type = ANF_STYPE_SR_DISPATCH;
    sr_dispatch.jitterOffset.x = std::clamp(inputs.frame.jitter_x, -0.5f, 0.5f);
    sr_dispatch.jitterOffset.y = std::clamp(inputs.frame.jitter_y, -0.5f, 0.5f);

    AnfTechniqueDispatchInfo dispatch_info = {};
    dispatch_info.header.type = ANF_STYPE_TECHNIQUE_DISPATCH_INFO;
    dispatch_info.commandList = reinterpret_cast<AnfClientCommandList>(command_buffer);
    dispatch_info.pResources = params.data();
    dispatch_info.numResources = static_cast<uint32_t>(params.size());
    dispatch_info.reset = inputs.frame.reset ? ANF_TRUE : ANF_FALSE;
    dispatch_info.pTechniqueGroupDispatchInfo = &sr_dispatch.header;

    return anf_.DispatchTechnique(technique_, &dispatch_info) == ANF_RESULT_SUCCESS;
  }

  void Release() override {
    if (technique_ && anf_instance_ && anf_.DestroyTechnique) {
      anf_.DestroyTechnique(anf_instance_, technique_);
    }
    technique_ = nullptr;
    tech_in_w_ = 0;
    tech_in_h_ = 0;
    tech_out_w_ = 0;
    tech_out_h_ = 0;
  }

 private:
  bool EnsureTechnique(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
    if (technique_ && tech_in_w_ == in_w && tech_in_h_ == in_h && tech_out_w_ == out_w &&
        tech_out_h_ == out_h) {
      return true;
    }
    Release();
    if (!anf_instance_ || !anf_.CreateTechnique || !in_w || !in_h || !out_w || !out_h) {
      return false;
    }

    AnfTechniqueVulkanCreateInfo vk_ci = {};
    vk_ci.header.type = ANF_STYPE_TECHNIQUE_VULKAN_CREATE_INFO;

    AnfSRCreateInfo sr_ci = {};
    sr_ci.header.type = ANF_STYPE_SR_CREATE_INFO;
    sr_ci.inputSize = {in_w, in_h};
    sr_ci.outputSize = {out_w, out_h};

    AnfTechniqueCreateInfo ci = {};
    ci.header.type = ANF_STYPE_TECHNIQUE_CREATE_INFO;
    ci.techniqueId = ANF_TECHNIQUE_ID_SR_TEMPORAL;
    ci.flags = 0u;  // Recorded mode inline in VulkanPresenter's command buffer.
    ci.maxInFlight = 3u;
    ci.pClientApiCreateInfo = &vk_ci.header;
    ci.pTechniqueGroupCreateInfo = &sr_ci.header;

    if (anf_.CreateTechnique(anf_instance_, &ci, &technique_) != ANF_RESULT_SUCCESS ||
        !technique_) {
      technique_ = nullptr;
      return false;
    }
    tech_in_w_ = in_w;
    tech_in_h_ = in_h;
    tech_out_w_ = out_w;
    tech_out_h_ = out_h;
    return true;
  }

  void ShutdownInstance() {
    if (anf_instance_ && anf_.DestroyInstance) {
      anf_.DestroyInstance(anf_instance_);
    }
    anf_instance_ = nullptr;
    anf_ = {};
#if defined(__ANDROID__)
    if (anf_lib_) {
      dlclose(anf_lib_);
      anf_lib_ = nullptr;
    }
#endif
  }

  const VulkanDevice* device_ = nullptr;
  UpscalerInfo info_{};
  void* anf_lib_ = nullptr;
  AnfFunctions anf_{};
  AnfInstance anf_instance_ = nullptr;
  AnfTechnique technique_ = nullptr;
  uint32_t tech_in_w_ = 0;
  uint32_t tech_in_h_ = 0;
  uint32_t tech_out_w_ = 0;
  uint32_t tech_out_h_ = 0;
};

}  // namespace

std::unique_ptr<VulkanUpscaler> CreateVulkanAnfUpscaler(const VulkanDevice* device) {
  return std::make_unique<VulkanAnfUpscaler>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
