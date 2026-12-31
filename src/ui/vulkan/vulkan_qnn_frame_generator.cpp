/**
 * Hybrid Qualcomm Hexagon HTP NPU Frame Generator (id = "qnn_fg", 2x).
 * Combines Adreno INT8 NHWC pre-pack compute shader + half-res Hexagon HTP
 * disocclusion/fusion U-Net + post-unpack compute shader via the 2-submit
 * sync_fd VulkanFrameGenerator split-submit seam. Strictly gates availability
 * on a materialized executable HTP graph so MVFG fallback never breaks.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <rex/logging.h>
#include <rex/ui/vulkan/ahwb_vk_bridge.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/frame_generator.h>
#include <rex/ui/vulkan/npu_device_probe.h>
#include <rex/ui/vulkan/qnn_htp_backend.h>
#include <rex/ui/vulkan/util.h>

#include "ui/shaders/vulkan_spirv/npu_pack_nhwc_int8_cs.h"
#include "ui/shaders/vulkan_spirv/npu_unpack_nhwc_int8_cs.h"

namespace rex {
namespace ui {
namespace vulkan {

namespace {

struct NpuFgPackPushConstants {
  uint32_t input_size[2];
  float input_inv[2];
  uint32_t flags;
  uint32_t pad[3];
};
static_assert(sizeof(NpuFgPackPushConstants) == 32);

struct NpuFgUnpackPushConstants {
  uint32_t output_size[2];
  float sharpness;
  uint32_t flags;
};
static_assert(sizeof(NpuFgUnpackPushConstants) == 16);

class VulkanQnnFrameGenerator final : public VulkanFrameGenerator {
 public:
  explicit VulkanQnnFrameGenerator(const VulkanDevice* device) : device_(device) {
    info_.id = "qnn_fg";
    info_.name = "Qualcomm NPU FG (2x)";
    info_.version = "1.0";
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.max_generated = 1;
    info_.available = false;

    caps_ = ProbeNpuCapabilities(device_);
    if (!caps_.unavailable_reason_qnn.empty()) {
      info_.unavailable_reason = caps_.unavailable_reason_qnn;
      return;
    }
    const std::vector<NpuModelPack> models = DiscoverNpuModelPacks(DefaultNpuModelsDir(), "fg");
    if (models.empty()) {
      info_.unavailable_reason =
          "Install a half-res INT8 optical-flow/fusion FG model pack (.qnn.bin or .tflite) in "
          "npu/models/ (falling back to MVFG)";
      return;
    }
    selected_model_ = models.front();
    std::string init_err;
    if (!backend_.Initialize(caps_, selected_model_.path, 0, 0, 0, &init_err)) {
      info_.unavailable_reason =
          init_err.empty() ? "Failed to initialize Qualcomm QNN HTP FG backend" : init_err;
      return;
    }
    info_.version = std::string(caps_.arch_name) + " (" + selected_model_.name + ")";
    if (!backend_.HasExecutableGraph()) {
      info_.unavailable_reason =
          "Detected Hexagon " + caps_.arch_name + " + " + selected_model_.name +
          "; no executable HTP graph materialized (falling back to MVFG)";
      backend_.Shutdown();
      return;
    }
    info_.available = (device_ != nullptr);
  }

  ~VulkanQnnFrameGenerator() override { Release(); }

  const FrameGeneratorInfo& info() const override { return info_; }

  bool RequiresSplitSubmit() const override {
    return info_.available && prepared_ && backend_.IsReady() && backend_.HasExecutableGraph();
  }

  VkSemaphore GetPrePassSignalSemaphore() const override {
    return active_in_slot_ ? active_in_slot_->gpu_to_npu_sem : VK_NULL_HANDLE;
  }

  int ExportPrePassSyncFd() override {
    return active_in_slot_ ? ahwb_in_.ExportGpuToNpuSyncFd(*active_in_slot_) : -1;
  }

  VkSemaphore ImportPostPassSyncFd(int sync_fd) override {
    if (!active_out_slot_ || sync_fd < 0) return VK_NULL_HANDLE;
    return ahwb_out_.ImportNpuToGpuSyncFd(*active_out_slot_, sync_fd)
               ? active_out_slot_->npu_to_gpu_sem
               : VK_NULL_HANDLE;
  }

  bool Prepare(uint32_t display_width, uint32_t display_height, uint32_t max_render_width,
               uint32_t max_render_height) override {
    (void)max_render_width;
    (void)max_render_height;
    if (!info_.available || !device_ || !backend_.IsReady() || !backend_.HasExecutableGraph() ||
        !display_width || !display_height) {
      return false;
    }
    if (!EnsureComputePipelines()) {
      Release();
      return false;
    }
    // Half-res INT8 input keeps Hexagon HTP within VTCM budget (~1.8-3.5 ms).
    const uint32_t half_w = std::max(1u, display_width / 2u);
    const uint32_t half_h = std::max(1u, display_height / 2u);
    const size_t in_bytes = size_t(half_w) * size_t(half_h) * 4u;
    const size_t out_bytes = size_t(display_width) * size_t(display_height) * 4u;
    if (!ahwb_in_.Initialize(device_, in_bytes) || !ahwb_out_.Initialize(device_, out_bytes)) {
      Release();
      return false;
    }
    half_width_ = half_w;
    half_height_ = half_h;
    prepared_ = true;
    return true;
  }

  bool RecordPrePass(VkCommandBuffer command_buffer, const VulkanFrameGeneratorInputs& inputs,
                     int* out_wait_sync_fd) override {
    if (out_wait_sync_fd) *out_wait_sync_fd = -1;
    if (!prepared_ || !device_ || pack_pipeline_ == VK_NULL_HANDLE || !inputs.present_color.view ||
        !inputs.output.view || half_width_ == 0 || half_height_ == 0) {
      return false;
    }
    active_in_slot_ = &ahwb_in_.AcquireNextSlot();
    active_out_slot_ = &ahwb_out_.AcquireNextSlot();
    if (active_in_slot_->vk_buffer == VK_NULL_HANDLE ||
        active_out_slot_->vk_buffer == VK_NULL_HANDLE) {
      return false;
    }

    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    const uint32_t dset_idx = ring_idx_++ % AhwbVkBridge::kRingSlots;
    const VkDescriptorSet dset = pack_dsets_[dset_idx];
    const bool has_cam = inputs.depth.view != VK_NULL_HANDLE &&
                         inputs.motion_vectors.view != VK_NULL_HANDLE;
    VkDescriptorImageInfo img_infos[3] = {
        {sampler_, inputs.present_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.depth.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.motion_vectors.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkDescriptorBufferInfo buf_info = {active_in_slot_->vk_buffer, 0, active_in_slot_->size_bytes};
    VkWriteDescriptorSet writes[4] = {};
    for (uint32_t b = 0; b < 3; ++b) {
      writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[b].dstSet = dset;
      writes[b].dstBinding = b;
      writes[b].descriptorCount = 1;
      writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      writes[b].pImageInfo = &img_infos[b];
    }
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = dset;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].pBufferInfo = &buf_info;
    dfn.vkUpdateDescriptorSets(vk_dev, 4, writes, 0, nullptr);

    NpuFgPackPushConstants pc = {};
    pc.input_size[0] = half_width_;
    pc.input_size[1] = half_height_;
    pc.input_inv[0] = 1.0f / float(half_width_);
    pc.input_inv[1] = 1.0f / float(half_height_);
    pc.flags = has_cam ? 1u : 0u;

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pack_pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pack_layout_, 0, 1,
                                &dset, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, pack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                           &pc);
    dfn.vkCmdDispatch(command_buffer, (half_width_ + 15u) / 16u, (half_height_ + 7u) / 8u, 1u);

    VkBufferMemoryBarrier bb = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = active_in_slot_->vk_buffer;
    bb.offset = 0;
    bb.size = active_in_slot_->size_bytes;
    dfn.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &bb, 0,
                             nullptr);
    return true;
  }

  bool ExecuteExternal(const VulkanFrameGeneratorInputs& inputs, int wait_sync_fd,
                       int* out_signal_sync_fd) override {
    (void)inputs;
    if (out_signal_sync_fd) *out_signal_sync_fd = -1;
    if (!prepared_ || !active_in_slot_ || !active_out_slot_) {
      return false;
    }
    QnnHtpExecutionRequest req{};
    req.input_ptr = active_in_slot_->mapped_ptr;
    req.input_bytes = active_in_slot_->size_bytes;
    req.output_ptr = active_out_slot_->mapped_ptr;
    req.output_bytes = active_out_slot_->size_bytes;
    req.input_dma_fd = active_in_slot_->dma_buf_fd;
    req.output_dma_fd = active_out_slot_->dma_buf_fd;
    req.wait_sync_fd = wait_sync_fd;
    req.width = half_width_;
    req.height = half_height_;
    return backend_.ExecuteSyncOrFallback(req, 10);
  }

  bool RecordPostPass(VkCommandBuffer command_buffer,
                      const VulkanFrameGeneratorInputs& inputs) override {
    if (!prepared_ || !device_ || unpack_pipeline_ == VK_NULL_HANDLE || !active_out_slot_ ||
        active_out_slot_->vk_buffer == VK_NULL_HANDLE || !inputs.output.view ||
        inputs.frame.output_width == 0 || inputs.frame.output_height == 0) {
      return false;
    }
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    const uint32_t dset_idx = (ring_idx_ - 1u) % AhwbVkBridge::kRingSlots;
    const VkDescriptorSet dset = unpack_dsets_[dset_idx];
    VkDescriptorBufferInfo buf_info = {active_out_slot_->vk_buffer, 0,
                                       active_out_slot_->size_bytes};
    VkDescriptorImageInfo out_info = {VK_NULL_HANDLE, inputs.output.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2] = {};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = dset;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &buf_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = dset;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &out_info;
    dfn.vkUpdateDescriptorSets(vk_dev, 2, writes, 0, nullptr);

    NpuFgUnpackPushConstants pc = {};
    pc.output_size[0] = inputs.frame.output_width;
    pc.output_size[1] = inputs.frame.output_height;
    pc.sharpness = 0.0f;
    pc.flags = 0u;

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_layout_, 0,
                                1, &dset, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
    dfn.vkCmdDispatch(command_buffer, (inputs.frame.output_width + 15u) / 16u,
                      (inputs.frame.output_height + 7u) / 8u, 1u);
    return true;
  }

  bool Dispatch(VkCommandBuffer command_buffer,
                const VulkanFrameGeneratorInputs& inputs) override {
    int wait_fd = -1;
    int signal_fd = -1;
    if (!RecordPrePass(command_buffer, inputs, &wait_fd)) return false;
    if (!ExecuteExternal(inputs, wait_fd, &signal_fd)) return false;
    if (signal_fd >= 0 && active_out_slot_) {
      ahwb_out_.ImportNpuToGpuSyncFd(*active_out_slot_, signal_fd);
    }
    return RecordPostPass(command_buffer, inputs);
  }

  void Release() override {
    prepared_ = false;
    active_in_slot_ = nullptr;
    active_out_slot_ = nullptr;
    DestroyComputePipelines();
    ahwb_in_.Release();
    ahwb_out_.Release();
    backend_.Shutdown();
  }

 private:
  bool EnsureComputePipelines() {
    if (pack_pipeline_ != VK_NULL_HANDLE && unpack_pipeline_ != VK_NULL_HANDLE) return true;
    if (!device_) return false;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();

    VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (dfn.vkCreateSampler(vk_dev, &sci, nullptr, &sampler_) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding pack_bindings[4] = {};
    for (uint32_t i = 0; i < 3; ++i) {
      pack_bindings[i].binding = i;
      pack_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      pack_bindings[i].descriptorCount = 1;
      pack_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    pack_bindings[3].binding = 3;
    pack_bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pack_bindings[3].descriptorCount = 1;
    pack_bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dsl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl.bindingCount = 4;
    dsl.pBindings = pack_bindings;
    if (dfn.vkCreateDescriptorSetLayout(vk_dev, &dsl, nullptr, &pack_dset_layout_) != VK_SUCCESS) {
      return false;
    }

    VkDescriptorSetLayoutBinding unpack_bindings[2] = {};
    unpack_bindings[0].binding = 0;
    unpack_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    unpack_bindings[0].descriptorCount = 1;
    unpack_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    unpack_bindings[1].binding = 1;
    unpack_bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    unpack_bindings[1].descriptorCount = 1;
    unpack_bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    dsl.bindingCount = 2;
    dsl.pBindings = unpack_bindings;
    if (dfn.vkCreateDescriptorSetLayout(vk_dev, &dsl, nullptr, &unpack_dset_layout_) !=
        VK_SUCCESS) {
      return false;
    }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NpuFgPackPushConstants)};
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &pack_dset_layout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (dfn.vkCreatePipelineLayout(vk_dev, &plci, nullptr, &pack_layout_) != VK_SUCCESS) {
      return false;
    }

    pcr.size = sizeof(NpuFgUnpackPushConstants);
    plci.pSetLayouts = &unpack_dset_layout_;
    if (dfn.vkCreatePipelineLayout(vk_dev, &plci, nullptr, &unpack_layout_) != VK_SUCCESS) {
      return false;
    }

    VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * AhwbVkBridge::kRingSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * AhwbVkBridge::kRingSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, AhwbVkBridge::kRingSlots},
    };
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2 * AhwbVkBridge::kRingSlots;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(vk_dev, &dpci, nullptr, &dpool_) != VK_SUCCESS) return false;

    std::array<VkDescriptorSetLayout, AhwbVkBridge::kRingSlots> pack_layouts;
    std::array<VkDescriptorSetLayout, AhwbVkBridge::kRingSlots> unpack_layouts;
    pack_layouts.fill(pack_dset_layout_);
    unpack_layouts.fill(unpack_dset_layout_);
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool_;
    dsai.descriptorSetCount = AhwbVkBridge::kRingSlots;
    dsai.pSetLayouts = pack_layouts.data();
    if (dfn.vkAllocateDescriptorSets(vk_dev, &dsai, pack_dsets_.data()) != VK_SUCCESS) return false;
    dsai.pSetLayouts = unpack_layouts.data();
    if (dfn.vkAllocateDescriptorSets(vk_dev, &dsai, unpack_dsets_.data()) != VK_SUCCESS) {
      return false;
    }

    pack_pipeline_ = util::CreateComputePipeline(device_, pack_layout_, npu_pack_nhwc_int8_cs,
                                                 sizeof(npu_pack_nhwc_int8_cs));
    unpack_pipeline_ = util::CreateComputePipeline(device_, unpack_layout_, npu_unpack_nhwc_int8_cs,
                                                   sizeof(npu_unpack_nhwc_int8_cs));
    return pack_pipeline_ != VK_NULL_HANDLE && unpack_pipeline_ != VK_NULL_HANDLE;
  }

  void DestroyComputePipelines() {
    if (!device_) return;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    if (pack_pipeline_) dfn.vkDestroyPipeline(vk_dev, pack_pipeline_, nullptr);
    if (unpack_pipeline_) dfn.vkDestroyPipeline(vk_dev, unpack_pipeline_, nullptr);
    if (pack_layout_) dfn.vkDestroyPipelineLayout(vk_dev, pack_layout_, nullptr);
    if (unpack_layout_) dfn.vkDestroyPipelineLayout(vk_dev, unpack_layout_, nullptr);
    if (dpool_) dfn.vkDestroyDescriptorPool(vk_dev, dpool_, nullptr);
    if (pack_dset_layout_) dfn.vkDestroyDescriptorSetLayout(vk_dev, pack_dset_layout_, nullptr);
    if (unpack_dset_layout_) dfn.vkDestroyDescriptorSetLayout(vk_dev, unpack_dset_layout_, nullptr);
    if (sampler_) dfn.vkDestroySampler(vk_dev, sampler_, nullptr);
    pack_pipeline_ = VK_NULL_HANDLE;
    unpack_pipeline_ = VK_NULL_HANDLE;
    pack_layout_ = VK_NULL_HANDLE;
    unpack_layout_ = VK_NULL_HANDLE;
    dpool_ = VK_NULL_HANDLE;
    pack_dset_layout_ = VK_NULL_HANDLE;
    unpack_dset_layout_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
  }

  const VulkanDevice* device_ = nullptr;
  FrameGeneratorInfo info_{};
  NpuCapabilities caps_{};
  NpuModelPack selected_model_{};
  QnnHtpBackend backend_{};
  AhwbVkBridge ahwb_in_{};
  AhwbVkBridge ahwb_out_{};
  AhwbBufferSlot* active_in_slot_ = nullptr;
  AhwbBufferSlot* active_out_slot_ = nullptr;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout pack_dset_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout unpack_dset_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, AhwbVkBridge::kRingSlots> pack_dsets_{};
  std::array<VkDescriptorSet, AhwbVkBridge::kRingSlots> unpack_dsets_{};
  VkPipelineLayout pack_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout unpack_layout_ = VK_NULL_HANDLE;
  VkPipeline pack_pipeline_ = VK_NULL_HANDLE;
  VkPipeline unpack_pipeline_ = VK_NULL_HANDLE;
  uint32_t ring_idx_ = 0;
  uint32_t half_width_ = 0;
  uint32_t half_height_ = 0;
  bool prepared_ = false;
};

}  // namespace

std::unique_ptr<VulkanFrameGenerator> CreateVulkanQnnFrameGenerator(const VulkanDevice* device) {
  return std::make_unique<VulkanQnnFrameGenerator>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
