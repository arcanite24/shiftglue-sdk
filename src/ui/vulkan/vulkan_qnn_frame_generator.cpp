/**
 * Hybrid Qualcomm Hexagon HTP NPU Frame Generator (id = "qnn_fg", 2x).
 * Combines 2-frame Adreno motion-compensated INT8 NHWC pre-pack compute shader
 * + half-res Hexagon HTP disocclusion/fusion ConvNet + full-res guided post-unpack
 * compute shader via the 2-submit sync_fd VulkanFrameGenerator split-submit seam.
 * Strictly gates availability on a materialized executable HTP graph so MVFG
 * fallback never breaks.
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

#include "ui/shaders/vulkan_spirv/npu_fg_pack_nhwc_int8_cs.h"
#include "ui/shaders/vulkan_spirv/npu_fg_unpack_nhwc_int8_cs.h"

namespace rex {
namespace ui {
namespace vulkan {

namespace {

struct NpuFgPackPushConstants {
  uint32_t input_size[2];
  float input_inv[2];
  float mv_scale[2];
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(NpuFgPackPushConstants) == 32);

struct NpuFgUnpackPushConstants {
  uint32_t output_size[2];
  uint32_t npu_size[2];
  float output_inv[2];
  float mv_scale[2];
  uint32_t flags;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(NpuFgUnpackPushConstants) == 48);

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
      std::string rt_status;
      const bool rt_ok = QnnHtpBackend::ProbeHtpRuntime(caps_, &rt_status);
      if (rt_ok && !rt_status.empty()) {
        REXLOG_INFO("VulkanQnnFrameGenerator: {}", rt_status);
        info_.unavailable_reason =
            rt_status + "; install an INT8 FG model pack (.qnn.bin) in npu/models/ (fallback: MVFG)";
      } else {
        info_.unavailable_reason =
            "Install a half-res INT8 optical-flow/fusion FG model pack (.qnn.bin) in "
            "npu/models/ (falling back to MVFG)";
      }
      return;
    }
    bool loaded_any = false;
    std::string last_err;
    // Latency-critical 2x frame generation uses kBalanced (PERF + HMX TURBO +
    // 1000 us HMX timeout) so Hexagon completes well within an 8.3 ms 120 Hz slot.
    backend_.SetPowerProfile(QnnHtpPowerProfile::kBalanced);
    for (const NpuModelPack& cand : models) {
      std::string init_err;
      if (backend_.Initialize(caps_, cand.path, 0, 0, 0, &init_err) &&
          backend_.HasExecutableGraph()) {
        selected_model_ = cand;
        loaded_any = true;
        break;
      }
      last_err = init_err;
      backend_.Shutdown();
    }
    if (!loaded_any) {
      info_.unavailable_reason =
          last_err.empty() ? "Failed to initialize Qualcomm QNN HTP FG backend" : last_err;
      return;
    }
    info_.version = std::string(caps_.arch_name) + " (" + selected_model_.name + ")";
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
    if (prepared_) {
      return true;
    }
    if (!EnsureComputePipelines()) {
      Release();
      return false;
    }
    const auto& in_dims = backend_.InputDims();
    const auto& out_dims = backend_.OutputDims();
    half_width_ =
        (in_dims.size() >= 3 && in_dims[2] > 0) ? in_dims[2] : std::max(1u, display_width / 2u);
    half_height_ =
        (in_dims.size() >= 2 && in_dims[1] > 0) ? in_dims[1] : std::max(1u, display_height / 2u);
    in_channels_ = (in_dims.size() >= 4 && in_dims[3] > 0) ? in_dims[3] : 8u;
    out_width_ = (out_dims.size() >= 3 && out_dims[2] > 0) ? out_dims[2] : half_width_;
    out_height_ = (out_dims.size() >= 2 && out_dims[1] > 0) ? out_dims[1] : half_height_;
    out_channels_ = (out_dims.size() >= 4 && out_dims[3] > 0) ? out_dims[3] : 4u;

    const size_t in_bytes = size_t(half_width_) * size_t(half_height_) * size_t(in_channels_);
    const size_t out_bytes = size_t(out_width_) * size_t(out_height_) * size_t(out_channels_);
    if (!ahwb_in_.Initialize(device_, in_bytes) || !ahwb_out_.Initialize(device_, out_bytes)) {
      Release();
      return false;
    }
    prepared_ = true;
    async_primed_ = false;
    prev_out_slot_ = nullptr;
    post_out_slot_ = nullptr;
    REXLOG_INFO(
        "VulkanQnnFrameGenerator: prepared {} ({}x{}x{} -> {}x{}x{}, ahwb_mode={}, async=1)",
        selected_model_.name, half_width_, half_height_, in_channels_, out_width_, out_height_,
        out_channels_, int(ahwb_in_.GetTelemetry().active_mode));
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
    const bool has_cam =
        inputs.depth.view != VK_NULL_HANDLE && inputs.motion_vectors.view != VK_NULL_HANDLE;
    const bool has_prev = inputs.prev_present_color.view != VK_NULL_HANDLE && !inputs.frame.reset;
    VkDescriptorImageInfo img_infos[4] = {
        {sampler_, has_prev ? inputs.prev_present_color.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, inputs.present_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.depth.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.motion_vectors.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkDescriptorBufferInfo buf_info = {active_in_slot_->vk_buffer, 0, active_in_slot_->size_bytes};
    VkWriteDescriptorSet writes[5] = {};
    for (uint32_t b = 0; b < 4; ++b) {
      writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[b].dstSet = dset;
      writes[b].dstBinding = b;
      writes[b].descriptorCount = 1;
      writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      writes[b].pImageInfo = &img_infos[b];
    }
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = dset;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &buf_info;
    dfn.vkUpdateDescriptorSets(vk_dev, 5, writes, 0, nullptr);

    const float rw = float(std::max(1u, inputs.frame.render_width));
    const float rh = float(std::max(1u, inputs.frame.render_height));
    NpuFgPackPushConstants pc = {};
    pc.input_size[0] = half_width_;
    pc.input_size[1] = half_height_;
    pc.input_inv[0] = 1.0f / float(half_width_);
    pc.input_inv[1] = 1.0f / float(half_height_);
    pc.mv_scale[0] = inputs.frame.motion_vector_scale_x / rw;
    pc.mv_scale[1] = inputs.frame.motion_vector_scale_y / rh;
    pc.flags = (has_cam ? 1u : 0u) | (has_prev ? 2u : 0u);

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

    // Double-buffered async Hexagon FG pipeline:
    // - Frame 0 / reset: execute synchronously to prime prev_out_slot_.
    // - Frame N >= 1: await already-finished frame N-1 job (~0.01 ms), submit
    //   frame N asynchronously onto the non-Prime worker (0 ms CPU/GPU stall),
    //   and blend prev_out_slot_'s half-res NPU confidence/fill with exact
    //   current-frame full-res MV warp in RecordPostPass().
    bool ok = false;
    if (!async_primed_ || inputs.frame.reset || !prev_out_slot_) {
      if (backend_.HasInFlightAsync()) {
        backend_.WaitAsync(35);
      }
      ok = backend_.ExecuteSyncOrFallback(req, 35);
      if (ok) {
        post_out_slot_ = active_out_slot_;
        prev_out_slot_ = active_out_slot_;
        async_primed_ = true;
      }
    } else {
      const bool prev_ok = backend_.WaitAsync(35);
      post_out_slot_ = prev_out_slot_;
      const bool sub_ok = backend_.SubmitAsync(req);
      if (sub_ok) {
        prev_out_slot_ = active_out_slot_;
      }
      ok = prev_ok && sub_ok;
      if (!ok) {
        async_primed_ = false;
      }
    }

    if (ok) {
      const auto t = backend_.GetTelemetry();
      if (!logged_first_exec_) {
        logged_first_exec_ = true;
        REXLOG_INFO(
            "VulkanQnnFrameGenerator: first live Hexagon {} async 2x FG frame executed ({:.2f} ms, "
            "dma_buf_regs={}, perf_infra={})",
            caps_.arch_name, t.last_npu_ms, t.dma_buf_registrations, t.perf_infra_active ? 1 : 0);
      } else if (t.executed_frames > 0 && (t.executed_frames % 300u) == 0u) {
        REXLOG_INFO(
            "VulkanQnnFrameGenerator: Hexagon {} FG stats ({}f): avg_npu={:.2f} ms last={:.2f} ms "
            "profile={} fallbacks={}",
            caps_.arch_name, t.executed_frames, t.avg_npu_ms, t.last_npu_ms,
            uint32_t(t.active_power_profile), t.fallback_count);
      }
    }
    return ok;
  }

  bool RecordPostPass(VkCommandBuffer command_buffer,
                      const VulkanFrameGeneratorInputs& inputs) override {
    AhwbBufferSlot* read_slot = post_out_slot_ ? post_out_slot_ : active_out_slot_;
    if (!prepared_ || !device_ || unpack_pipeline_ == VK_NULL_HANDLE || !read_slot ||
        read_slot->vk_buffer == VK_NULL_HANDLE || !inputs.output.view ||
        inputs.output.width == 0 || inputs.output.height == 0) {
      return false;
    }
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    const uint32_t dset_idx = (ring_idx_ - 1u) % AhwbVkBridge::kRingSlots;
    const VkDescriptorSet dset = unpack_dsets_[dset_idx];
    const bool has_cam = inputs.motion_vectors.view != VK_NULL_HANDLE;
    const bool has_prev = inputs.prev_present_color.view != VK_NULL_HANDLE && !inputs.frame.reset;

    VkDescriptorBufferInfo buf_info = {read_slot->vk_buffer, 0, read_slot->size_bytes};
    VkDescriptorImageInfo img_infos[3] = {
        {sampler_, has_prev ? inputs.prev_present_color.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, inputs.present_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.motion_vectors.view : inputs.present_color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkDescriptorImageInfo out_info = {VK_NULL_HANDLE, inputs.output.view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[5] = {};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = dset;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &buf_info;
    for (uint32_t i = 0; i < 3; ++i) {
      writes[1 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[1 + i].dstSet = dset;
      writes[1 + i].dstBinding = 1 + i;
      writes[1 + i].descriptorCount = 1;
      writes[1 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      writes[1 + i].pImageInfo = &img_infos[i];
    }
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = dset;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[4].pImageInfo = &out_info;
    dfn.vkUpdateDescriptorSets(vk_dev, 5, writes, 0, nullptr);

    const uint32_t out_w = inputs.output.width;
    const uint32_t out_h = inputs.output.height;
    const float rw = float(std::max(1u, inputs.frame.render_width));
    const float rh = float(std::max(1u, inputs.frame.render_height));
    NpuFgUnpackPushConstants pc = {};
    pc.output_size[0] = out_w;
    pc.output_size[1] = out_h;
    pc.npu_size[0] = out_width_;
    pc.npu_size[1] = out_height_;
    pc.output_inv[0] = 1.0f / float(out_w);
    pc.output_inv[1] = 1.0f / float(out_h);
    pc.mv_scale[0] = inputs.frame.motion_vector_scale_x / rw;
    pc.mv_scale[1] = inputs.frame.motion_vector_scale_y / rh;
    pc.flags = (has_cam ? 1u : 0u) | (has_prev ? 2u : 0u);

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_layout_, 0,
                                1, &dset, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
    dfn.vkCmdDispatch(command_buffer, (out_w + 15u) / 16u, (out_h + 7u) / 8u, 1u);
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
    async_primed_ = false;
    active_in_slot_ = nullptr;
    active_out_slot_ = nullptr;
    prev_out_slot_ = nullptr;
    post_out_slot_ = nullptr;
    backend_.Shutdown();
    DestroyComputePipelines();
    ahwb_in_.Release();
    ahwb_out_.Release();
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

    VkDescriptorSetLayoutBinding pack_bindings[5] = {};
    for (uint32_t i = 0; i < 4; ++i) {
      pack_bindings[i].binding = i;
      pack_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      pack_bindings[i].descriptorCount = 1;
      pack_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    pack_bindings[4].binding = 4;
    pack_bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pack_bindings[4].descriptorCount = 1;
    pack_bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dsl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl.bindingCount = 5;
    dsl.pBindings = pack_bindings;
    if (dfn.vkCreateDescriptorSetLayout(vk_dev, &dsl, nullptr, &pack_dset_layout_) != VK_SUCCESS) {
      return false;
    }

    VkDescriptorSetLayoutBinding unpack_bindings[5] = {};
    unpack_bindings[0].binding = 0;
    unpack_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    unpack_bindings[0].descriptorCount = 1;
    unpack_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    for (uint32_t i = 0; i < 3; ++i) {
      unpack_bindings[1 + i].binding = 1 + i;
      unpack_bindings[1 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      unpack_bindings[1 + i].descriptorCount = 1;
      unpack_bindings[1 + i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    unpack_bindings[4].binding = 4;
    unpack_bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    unpack_bindings[4].descriptorCount = 1;
    unpack_bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    dsl.bindingCount = 5;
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
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 7 * AhwbVkBridge::kRingSlots},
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

    pack_pipeline_ = util::CreateComputePipeline(device_, pack_layout_, npu_fg_pack_nhwc_int8_cs,
                                                 sizeof(npu_fg_pack_nhwc_int8_cs));
    unpack_pipeline_ = util::CreateComputePipeline(
        device_, unpack_layout_, npu_fg_unpack_nhwc_int8_cs, sizeof(npu_fg_unpack_nhwc_int8_cs));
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
  AhwbBufferSlot* prev_out_slot_ = nullptr;
  AhwbBufferSlot* post_out_slot_ = nullptr;
  bool async_primed_ = false;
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
  uint32_t in_channels_ = 8;
  uint32_t out_width_ = 0;
  uint32_t out_height_ = 0;
  uint32_t out_channels_ = 4;
  bool logged_first_exec_ = false;
  bool prepared_ = false;
};

}  // namespace

std::unique_ptr<VulkanFrameGenerator> CreateVulkanQnnFrameGenerator(const VulkanDevice* device) {
  return std::make_unique<VulkanQnnFrameGenerator>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
