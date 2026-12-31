/**
 * Qualcomm Adreno Neural Fusion (ANF) Temporal Frame Generation provider
 * (id = "anf_fg", 2x). Dynamically loads libanf.so (GetAnfFunctions) against
 * the official BSD-3-Clause ANF Vulkan C ABI headers and dispatches in
 * immediate mode via VulkanPresenter's split-submit semaphore seam. Falls back
 * cleanly to MVFG when libanf.so or a supported GPU (Adreno 840/845/850 on
 * stock Qualcomm Vulkan + OpenCL) is absent.
 */

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <rex/logging.h>
#include <rex/ui/vulkan/api.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/frame_generator.h>
#include <rex/ui/vulkan/npu_device_probe.h>
#include <rex/ui/vulkan/util.h>

#include <anf.h>
#include <anf_fg.h>
#include <anf_types.h>
#include <anf_types_vk.h>

#if defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

constexpr uint32_t kAnfFgRingSlots = 3u;

using PfnGetAnfFunctions = void (*)(AnfFunctions*);

void AnfFgLogCallback(AnfLogLevel level, const char* message) {
  if (!message) return;
  if (level == ANF_LOG_LEVEL_ERROR) {
    REXLOG_WARN("ANF[FG] error: {}", message);
  } else if (level == ANF_LOG_LEVEL_WARNING) {
    REXLOG_WARN("ANF[FG] warn: {}", message);
  } else {
    REXLOG_INFO("ANF[FG]: {}", message);
  }
}

AnfFormat VkFormatToAnfFgFormat(VkFormat fmt) noexcept {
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

AnfResourceParamDesc MakeAnfFgTexParam(AnfResourceLabel label, VkImage image, VkFormat fmt,
                                       uint32_t width, uint32_t height, VkImageLayout layout) {
  AnfResourceParamDesc desc = {};
  desc.header.type = ANF_STYPE_RESOURCE_PARAM_DESC;
  desc.resourceLabel = label;
  desc.resourceDesc.header.type = ANF_STYPE_RESOURCE_DESC;
  desc.resourceDesc.type = ANF_RESOURCE_TYPE_TEXTURE2D;
  desc.resourceDesc.format = VkFormatToAnfFgFormat(fmt);
  desc.resourceDesc.layout = static_cast<uint32_t>(layout);
  desc.resourceDesc.textureDims.width = width;
  desc.resourceDesc.textureDims.height = height;
  desc.resourceDesc.textureDims.numArrayLayers = 1u;
  desc.resourceDesc.textureDims.mipCount = 1u;
  desc.resourceDesc.resource = reinterpret_cast<AnfClientResource>(image);
  return desc;
}

class VulkanAnfFrameGenerator final : public VulkanFrameGenerator {
 public:
  explicit VulkanAnfFrameGenerator(const VulkanDevice* device) : device_(device) {
    info_.id = "anf_fg";
    info_.name = "Adreno Neural Fusion FG (2x)";
    info_.version = "1.0";
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.max_generated = 1;
    info_.available = false;

    const NpuCapabilities caps = ProbeNpuCapabilities(device_);
    if (!caps.unavailable_reason_anf.empty()) {
      info_.unavailable_reason = caps.unavailable_reason_anf;
      return;
    }

#if defined(__ANDROID__)
    if (!device_ || !device_->vulkan_instance()) {
      info_.unavailable_reason = "Vulkan device unavailable for ANF FG";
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
    inst_ci.logMessageCallback = AnfFgLogCallback;
    inst_ci.pApplicationInfo = &app_info;

    if (anf_.CreateInstance(&inst_ci, &anf_instance_) != ANF_RESULT_SUCCESS || !anf_instance_) {
      ShutdownInstance();
      info_.unavailable_reason = "AnfCreateInstance failed (falling back to MVFG)";
      return;
    }

    const AnfTechniqueRequirements* reqs = nullptr;
    if (anf_.QueryTechniqueRequirements(anf_instance_, ANF_TECHNIQUE_ID_FG_TEMPORAL, &reqs) !=
            ANF_RESULT_SUCCESS ||
        !reqs) {
      ShutdownInstance();
      info_.unavailable_reason =
          "AnfQueryTechniqueRequirements(FG_TEMPORAL) failed (falling back to MVFG)";
      return;
    }

    AnfAdapterInfoVulkan adapter = {};
    adapter.header.type = ANF_STYPE_ADAPTER_INFO_VULKAN;
    adapter.instance = device_->vulkan_instance()->instance();
    adapter.physicalDevice = device_->physical_device();
    adapter.device = device_->device();

    const AnfResult sup_res =
        anf_.IsTechniqueSupported(anf_instance_, ANF_TECHNIQUE_ID_FG_TEMPORAL, &adapter.header);
    if (sup_res != ANF_RESULT_SUCCESS) {
      ShutdownInstance();
      info_.unavailable_reason =
          "Adreno Neural Fusion FG not supported on " + caps.gpu_model +
          " (requires Adreno 840/845/850 stock Qualcomm Vulkan + OpenCL; falling back to MVFG)";
      REXLOG_INFO("VulkanAnfFrameGenerator: {}", info_.unavailable_reason);
      return;
    }

    const uint32_t qfam = device_->queue_family_graphics_compute();
    if (qfam == UINT32_MAX || qfam >= device_->queue_families().size() ||
        device_->queue_families()[qfam].queues.empty()) {
      ShutdownInstance();
      info_.unavailable_reason = "Graphics/compute Vulkan queue unavailable for ANF FG";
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
          "AnfSetInstanceClientAPIAdapterInfo failed for FG (falling back to MVFG)";
      return;
    }

    info_.available = true;
    REXLOG_INFO("VulkanAnfFrameGenerator: Adreno Neural Fusion FG v{} active on {}", info_.version,
                caps.gpu_model);
#else
    info_.unavailable_reason =
        "Requires libanf.so on Adreno 840/845/850 (Snapdragon 8 Elite Gen 5/6+ Android)";
#endif
  }

  ~VulkanAnfFrameGenerator() override {
    Release();
    ShutdownInstance();
  }

  const FrameGeneratorInfo& info() const override { return info_; }

  bool RequiresSplitSubmit() const override {
    return info_.available && prepared_ && technique_ != nullptr;
  }

  VkSemaphore GetPrePassSignalSemaphore() const override {
    return ready_sems_[active_slot_];
  }

  int ExportPrePassSyncFd() override {
    // Immediate-mode ANF uses native VkSemaphore GPU-to-GPU sync directly.
    return -1;
  }

  VkSemaphore ImportPostPassSyncFd(int sync_fd) override {
    (void)sync_fd;
    return done_sems_[active_slot_];
  }

  bool Prepare(uint32_t display_width, uint32_t display_height, uint32_t max_render_width,
               uint32_t max_render_height) override {
    (void)max_render_width;
    (void)max_render_height;
    if (!info_.available || !device_ || !anf_instance_ || !display_width || !display_height) {
      return false;
    }
    if (prepared_ && width_ == display_width && height_ == display_height && technique_) {
      return true;
    }
    Release();

    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < kAnfFgRingSlots; ++i) {
      if (dfn.vkCreateSemaphore(vk_dev, &sci, nullptr, &ready_sems_[i]) != VK_SUCCESS ||
          dfn.vkCreateSemaphore(vk_dev, &sci, nullptr, &done_sems_[i]) != VK_SUCCESS) {
        Release();
        return false;
      }
    }

    AnfTechniqueVulkanCreateInfo vk_ci = {};
    vk_ci.header.type = ANF_STYPE_TECHNIQUE_VULKAN_CREATE_INFO;

    AnfFGCreateInfo fg_ci = {};
    fg_ci.header.type = ANF_STYPE_FG_CREATE_INFO;
    fg_ci.inputSize = {display_width, display_height};

    AnfTechniqueCreateInfo ci = {};
    ci.header.type = ANF_STYPE_TECHNIQUE_CREATE_INFO;
    ci.techniqueId = ANF_TECHNIQUE_ID_FG_TEMPORAL;
    ci.flags = ANF_TECHNIQUE_CREATE_FLAG_DISPATCH_IMMEDIATE;
    ci.maxInFlight = kAnfFgRingSlots;
    ci.pClientApiCreateInfo = &vk_ci.header;
    ci.pTechniqueGroupCreateInfo = &fg_ci.header;

    if (anf_.CreateTechnique(anf_instance_, &ci, &technique_) != ANF_RESULT_SUCCESS ||
        !technique_) {
      Release();
      return false;
    }

    width_ = display_width;
    height_ = display_height;
    prepared_ = true;
    return true;
  }

  bool RecordPrePass(VkCommandBuffer command_buffer, const VulkanFrameGeneratorInputs& inputs,
                     int* out_wait_sync_fd) override {
    if (out_wait_sync_fd) *out_wait_sync_fd = -1;
    if (!prepared_ || !device_ || !inputs.present_color.image || !inputs.output.image ||
        !inputs.depth.image || !inputs.motion_vectors.image) {
      return false;
    }
    active_slot_ = ring_idx_++ % kAnfFgRingSlots;

    // ANF FG requires depth & motion_vectors to match AnfFGCreateInfo dimensions.
    // Blit them into full-size staging images when render size != display size.
    const bool need_depth_blit =
        (inputs.depth.width != width_ || inputs.depth.height != height_);
    const bool need_mv_blit =
        (inputs.motion_vectors.width != width_ || inputs.motion_vectors.height != height_);
    active_depth_img_ = inputs.depth.image;
    active_depth_fmt_ = inputs.depth.format;
    active_mv_img_ = inputs.motion_vectors.image;
    active_mv_fmt_ = inputs.motion_vectors.format;

    if (need_depth_blit) {
      if (!EnsureResizedImage(depth_resized_, depth_resized_mem_, depth_resized_fmt_,
                              inputs.depth.format)) {
        return false;
      }
      BlitToFullRes(command_buffer, inputs.depth.image, inputs.depth.width, inputs.depth.height,
                    depth_resized_, VK_FILTER_NEAREST);
      active_depth_img_ = depth_resized_;
      active_depth_fmt_ = depth_resized_fmt_;
    }
    if (need_mv_blit) {
      if (!EnsureResizedImage(mv_resized_, mv_resized_mem_, mv_resized_fmt_,
                              inputs.motion_vectors.format)) {
        return false;
      }
      BlitToFullRes(command_buffer, inputs.motion_vectors.image, inputs.motion_vectors.width,
                    inputs.motion_vectors.height, mv_resized_, VK_FILTER_LINEAR);
      active_mv_img_ = mv_resized_;
      active_mv_fmt_ = mv_resized_fmt_;
    }
    return true;
  }

  bool ExecuteExternal(const VulkanFrameGeneratorInputs& inputs, int wait_sync_fd,
                       int* out_signal_sync_fd) override {
    (void)wait_sync_fd;
    if (out_signal_sync_fd) *out_signal_sync_fd = -1;
    if (!prepared_ || !technique_ || !device_ || !inputs.present_color.image ||
        !inputs.output.image || !active_depth_img_ || !active_mv_img_) {
      return false;
    }

    std::array<AnfResourceParamDesc, 4> params = {
        MakeAnfFgTexParam(ANF_RESOURCE_LABEL_INPUT_COLOR, inputs.present_color.image,
                          inputs.present_color.format, width_, height_,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        MakeAnfFgTexParam(ANF_RESOURCE_LABEL_DEPTH, active_depth_img_, active_depth_fmt_, width_,
                          height_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        MakeAnfFgTexParam(ANF_RESOURCE_LABEL_MOTION_VECTORS, active_mv_img_, active_mv_fmt_, width_,
                          height_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        MakeAnfFgTexParam(ANF_RESOURCE_LABEL_OUTPUT_COLOR, inputs.output.image,
                          inputs.output.format, width_, height_, VK_IMAGE_LAYOUT_GENERAL),
    };
    for (const auto& p : params) {
      if (p.resourceDesc.format == ANF_FORMAT_UNKNOWN) {
        return false;
      }
    }

    AnfClientSyncObject wait_objs[1] = {
        reinterpret_cast<AnfClientSyncObject>(ready_sems_[active_slot_]),
    };
    AnfClientSyncObject signal_objs[1] = {
        reinterpret_cast<AnfClientSyncObject>(done_sems_[active_slot_]),
    };

    AnfTechniqueDispatchImmediateInfo imm = {};
    imm.header.type = ANF_STYPE_TECHNIQUE_DISPATCH_IMMEDIATE_INFO;
    imm.pWaitSyncObjects = wait_objs;
    imm.numWaitSyncObjects = 1u;
    imm.pSignalSyncObjects = signal_objs;
    imm.numSignalSyncObjects = 1u;

    AnfFGDispatch fg_dispatch = {};
    fg_dispatch.header.type = ANF_STYPE_FG_DISPATCH;

    AnfTechniqueDispatchInfo dispatch_info = {};
    dispatch_info.header.type = ANF_STYPE_TECHNIQUE_DISPATCH_INFO;
    dispatch_info.header.pNext = &imm.header;
    dispatch_info.commandList = nullptr;
    dispatch_info.pResources = params.data();
    dispatch_info.numResources = static_cast<uint32_t>(params.size());
    dispatch_info.reset = inputs.frame.reset ? ANF_TRUE : ANF_FALSE;
    dispatch_info.pTechniqueGroupDispatchInfo = &fg_dispatch.header;

    const VulkanDevice::Queue::Acquisition q =
        device_->AcquireQueue(device_->queue_family_graphics_compute(), 0);
    (void)q;
    return anf_.DispatchTechnique(technique_, &dispatch_info) == ANF_RESULT_SUCCESS;
  }

  bool RecordPostPass(VkCommandBuffer command_buffer,
                      const VulkanFrameGeneratorInputs& inputs) override {
    (void)command_buffer;
    (void)inputs;
    return prepared_ && technique_ != nullptr;
  }

  bool Dispatch(VkCommandBuffer command_buffer,
                const VulkanFrameGeneratorInputs& inputs) override {
    (void)command_buffer;
    (void)inputs;
    // ANF FG runs in immediate mode via the split-submit seam.
    return false;
  }

  void Release() override {
    prepared_ = false;
    if (technique_ && anf_instance_ && anf_.DestroyTechnique) {
      anf_.DestroyTechnique(anf_instance_, technique_);
    }
    technique_ = nullptr;
    if (device_) {
      const VulkanDevice::Functions& dfn = device_->functions();
      const VkDevice vk_dev = device_->device();
      for (uint32_t i = 0; i < kAnfFgRingSlots; ++i) {
        if (ready_sems_[i]) dfn.vkDestroySemaphore(vk_dev, ready_sems_[i], nullptr);
        if (done_sems_[i]) dfn.vkDestroySemaphore(vk_dev, done_sems_[i], nullptr);
        ready_sems_[i] = VK_NULL_HANDLE;
        done_sems_[i] = VK_NULL_HANDLE;
      }
      if (depth_resized_) dfn.vkDestroyImage(vk_dev, depth_resized_, nullptr);
      if (depth_resized_mem_) dfn.vkFreeMemory(vk_dev, depth_resized_mem_, nullptr);
      if (mv_resized_) dfn.vkDestroyImage(vk_dev, mv_resized_, nullptr);
      if (mv_resized_mem_) dfn.vkFreeMemory(vk_dev, mv_resized_mem_, nullptr);
    }
    depth_resized_ = VK_NULL_HANDLE;
    depth_resized_mem_ = VK_NULL_HANDLE;
    depth_resized_fmt_ = VK_FORMAT_UNDEFINED;
    mv_resized_ = VK_NULL_HANDLE;
    mv_resized_mem_ = VK_NULL_HANDLE;
    mv_resized_fmt_ = VK_FORMAT_UNDEFINED;
    width_ = 0;
    height_ = 0;
  }

 private:
  bool EnsureResizedImage(VkImage& img, VkDeviceMemory& mem, VkFormat& cur_fmt, VkFormat fmt) {
    if (img != VK_NULL_HANDLE && cur_fmt == fmt) return true;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    if (img) dfn.vkDestroyImage(vk_dev, img, nullptr);
    if (mem) dfn.vkFreeMemory(vk_dev, mem, nullptr);
    img = VK_NULL_HANDLE;
    mem = VK_NULL_HANDLE;
    cur_fmt = VK_FORMAT_UNDEFINED;

    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {width_, height_, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (dfn.vkCreateImage(vk_dev, &ici, nullptr, &img) != VK_SUCCESS) {
      return false;
    }
    VkMemoryRequirements reqs = {};
    dfn.vkGetImageMemoryRequirements(vk_dev, img, &reqs);
    uint32_t mem_type = UINT32_MAX;
    const uint32_t mask = reqs.memoryTypeBits & device_->memory_types().device_local;
    const uint32_t search = mask ? mask : reqs.memoryTypeBits;
    for (uint32_t bit = 0; bit < 32u; ++bit) {
      if (search & (1u << bit)) {
        mem_type = bit;
        break;
      }
    }
    if (mem_type == UINT32_MAX) {
      dfn.vkDestroyImage(vk_dev, img, nullptr);
      img = VK_NULL_HANDLE;
      return false;
    }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = mem_type;
    if (dfn.vkAllocateMemory(vk_dev, &mai, nullptr, &mem) != VK_SUCCESS ||
        dfn.vkBindImageMemory(vk_dev, img, mem, 0) != VK_SUCCESS) {
      if (mem) dfn.vkFreeMemory(vk_dev, mem, nullptr);
      dfn.vkDestroyImage(vk_dev, img, nullptr);
      img = VK_NULL_HANDLE;
      mem = VK_NULL_HANDLE;
      return false;
    }
    cur_fmt = fmt;
    return true;
  }

  void BlitToFullRes(VkCommandBuffer cmd, VkImage src, uint32_t src_w, uint32_t src_h, VkImage dst,
                     VkFilter filter) {
    const VulkanDevice::Functions& dfn = device_->functions();
    VkImageMemoryBarrier pre[2] = {};
    pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].image = src;
    pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre[1].srcAccessMask = 0;
    pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[1].image = dst;
    pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

    VkImageBlit region = {};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {int32_t(src_w), int32_t(src_h), 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffsets[1] = {int32_t(width_), int32_t(height_), 1};
    dfn.vkCmdBlitImage(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filter);

    VkImageMemoryBarrier post[2] = {};
    post[0] = pre[0];
    post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    post[1] = pre[1];
    post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                             post);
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
  FrameGeneratorInfo info_{};
  void* anf_lib_ = nullptr;
  AnfFunctions anf_{};
  AnfInstance anf_instance_ = nullptr;
  AnfTechnique technique_ = nullptr;
  std::array<VkSemaphore, kAnfFgRingSlots> ready_sems_{};
  std::array<VkSemaphore, kAnfFgRingSlots> done_sems_{};
  uint32_t ring_idx_ = 0;
  uint32_t active_slot_ = 0;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  bool prepared_ = false;
  VkImage depth_resized_ = VK_NULL_HANDLE;
  VkDeviceMemory depth_resized_mem_ = VK_NULL_HANDLE;
  VkFormat depth_resized_fmt_ = VK_FORMAT_UNDEFINED;
  VkImage mv_resized_ = VK_NULL_HANDLE;
  VkDeviceMemory mv_resized_mem_ = VK_NULL_HANDLE;
  VkFormat mv_resized_fmt_ = VK_FORMAT_UNDEFINED;
  VkImage active_depth_img_ = VK_NULL_HANDLE;
  VkFormat active_depth_fmt_ = VK_FORMAT_UNDEFINED;
  VkImage active_mv_img_ = VK_NULL_HANDLE;
  VkFormat active_mv_fmt_ = VK_FORMAT_UNDEFINED;
};

}  // namespace

std::unique_ptr<VulkanFrameGenerator> CreateVulkanAnfFrameGenerator(const VulkanDevice* device) {
  return std::make_unique<VulkanAnfFrameGenerator>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
