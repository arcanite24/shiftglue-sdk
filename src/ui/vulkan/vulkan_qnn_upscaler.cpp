/**
 * Qualcomm Hexagon HTP NPU Temporal Super Resolution provider (id = "qnn_sr").
 * Uses clean-room dynamic QNN HTP dispatch + AHardwareBuffer zero-copy ring
 * buffers + Adreno INT8 NHWC pack/unpack compute shaders via the 2-submit
 * sync_fd VulkanUpscaler split-submit seam. Strictly gates availability on a
 * materialized executable HTP graph so SGSR 2 fallback never breaks.
 */

#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <rex/logging.h>
#include <rex/ui/vulkan/ahwb_vk_bridge.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/npu_device_probe.h>
#include <rex/ui/vulkan/qnn_htp_backend.h>
#include <rex/ui/vulkan/upscaler.h>
#include <rex/ui/vulkan/util.h>

#include "ui/shaders/vulkan_spirv/npu_pack_nhwc_int8_cs.h"
#include "ui/shaders/vulkan_spirv/npu_unpack_nhwc_int8_cs.h"

namespace rex {
namespace ui {
namespace vulkan {

namespace {

struct NpuPackPushConstants {
  uint32_t input_size[2];
  float input_inv[2];
  uint32_t flags;
  uint32_t pad[3];
};
static_assert(sizeof(NpuPackPushConstants) == 32);

struct NpuUnpackPushConstants {
  uint32_t output_size[2];
  uint32_t npu_size[2];
  float output_inv[2];
  float mv_scale[2];
  float sharpness;
  uint32_t flags;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(NpuUnpackPushConstants) == 48);

class VulkanQnnUpscaler final : public VulkanUpscaler {
 public:
  explicit VulkanQnnUpscaler(const VulkanDevice* device) : device_(device) {
    info_.id = "qnn_sr";
    info_.name = "Qualcomm NPU SR (HTP)";
    info_.version = "1.0";
    info_.kind = UpscalerKind::kTemporal;
    info_.mode_mask = (1u << uint32_t(UpscalerMode::kCount)) - 1;
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.uses_jitter = true;
    info_.uses_reactive_mask = false;
    info_.available = false;

    caps_ = ProbeNpuCapabilities(device_);
    if (!caps_.unavailable_reason_qnn.empty()) {
      info_.unavailable_reason = caps_.unavailable_reason_qnn;
      return;
    }
    const std::vector<NpuModelPack> models = DiscoverNpuModelPacks(DefaultNpuModelsDir(), "sr");
    if (models.empty()) {
      std::string rt_status;
      const bool rt_ok = QnnHtpBackend::ProbeHtpRuntime(caps_, &rt_status);
      if (rt_ok && !rt_status.empty()) {
        REXLOG_INFO("VulkanQnnUpscaler: {}", rt_status);
        info_.unavailable_reason =
            rt_status + "; install an INT8 SR model pack (.qnn.bin) in npu/models/ (fallback: SGSR 2)";
      } else {
        info_.unavailable_reason =
            "Install an INT8 SR model pack (e.g. QuickSRNet-Small / XLSR .qnn.bin) in "
            "npu/models/ (falling back to SGSR 2)";
      }
      return;
    }
    bool loaded_any = false;
    std::string last_err;
    backend_.SetPowerProfile(QnnHtpPowerProfile::kAsyncEco);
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
          last_err.empty() ? "Failed to initialize Qualcomm QNN HTP SR backend" : last_err;
      return;
    }
    info_.version = std::string(caps_.arch_name) + " (" + selected_model_.name + ")";
    info_.available = (device_ != nullptr);
  }

  ~VulkanQnnUpscaler() override { Release(); }

  const UpscalerInfo& info() const override { return info_; }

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

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    (void)hdr;
    if (!info_.available || !device_ || !backend_.IsReady() || !backend_.HasExecutableGraph() ||
        !max_render_width || !max_render_height || !max_output_width || !max_output_height) {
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
    model_in_w_ = (in_dims.size() >= 3 && in_dims[2] > 0) ? in_dims[2] : max_render_width;
    model_in_h_ = (in_dims.size() >= 2 && in_dims[1] > 0) ? in_dims[1] : max_render_height;
    model_out_w_ = (out_dims.size() >= 3 && out_dims[2] > 0) ? out_dims[2] : max_output_width;
    model_out_h_ = (out_dims.size() >= 2 && out_dims[1] > 0) ? out_dims[1] : max_output_height;
    const size_t in_bytes = size_t(model_in_w_) * size_t(model_in_h_) * 4u;
    const size_t out_bytes = size_t(model_out_w_) * size_t(model_out_h_) * 4u;
    if (!ahwb_in_.Initialize(device_, in_bytes) || !ahwb_out_.Initialize(device_, out_bytes)) {
      Release();
      return false;
    }
    if (!EnsureHistoryImages(max_output_width, max_output_height)) {
      Release();
      return false;
    }
    prepared_ = true;
    async_primed_ = false;
    history_valid_ = false;
    prev_out_slot_ = nullptr;
    post_out_slot_ = nullptr;
    REXLOG_INFO("VulkanQnnUpscaler: prepared {} ({}x{} -> {}x{}, ahwb_mode={}, async=1, temporal=1)",
                selected_model_.name, model_in_w_, model_in_h_, model_out_w_, model_out_h_,
                int(ahwb_in_.GetTelemetry().active_mode));
    return true;
  }

  bool RecordPrePass(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs,
                     int* out_wait_sync_fd) override {
    if (out_wait_sync_fd) *out_wait_sync_fd = -1;
    if (!prepared_ || !device_ || pack_pipeline_ == VK_NULL_HANDLE || !inputs.color.view ||
        !inputs.output.view || inputs.frame.render_width == 0 || inputs.frame.render_height == 0) {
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
        {sampler_, inputs.color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.depth.view : inputs.color.view,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_, has_cam ? inputs.motion_vectors.view : inputs.color.view,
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

    NpuPackPushConstants pc = {};
    pc.input_size[0] = model_in_w_;
    pc.input_size[1] = model_in_h_;
    pc.input_inv[0] = 1.0f / float(model_in_w_);
    pc.input_inv[1] = 1.0f / float(model_in_h_);
    pc.flags = has_cam ? 1u : 0u;

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pack_pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pack_layout_, 0, 1,
                                &dset, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, pack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                           &pc);
    dfn.vkCmdDispatch(command_buffer, (model_in_w_ + 15u) / 16u, (model_in_h_ + 7u) / 8u, 1u);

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

  bool ExecuteExternal(const VulkanUpscalerInputs& inputs, int wait_sync_fd,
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
    req.width = model_in_w_;
    req.height = model_in_h_;

    // Double-buffered async Hexagon pipeline:
    // - Frame 0 / reset: execute synchronously so frame 0 is never black and
    //   populates prev_out_slot_.
    // - Frame N >= 1: await the already-finished frame N-1 job (~0.01 ms),
    //   enqueue frame N asynchronously onto the non-Prime NPU worker thread
    //   (0 ms GPU stall), and unpack frame N-1 in RecordPostPass().
    bool ok = false;
    if (!async_primed_ || inputs.frame.reset || !prev_out_slot_) {
      if (backend_.HasInFlightAsync()) {
        backend_.WaitAsync(25);
      }
      ok = backend_.ExecuteSyncOrFallback(req, 25);
      if (ok) {
        post_out_slot_ = active_out_slot_;
        prev_out_slot_ = active_out_slot_;
        async_primed_ = true;
        history_valid_ = false;
      }
    } else {
      const bool prev_ok = backend_.WaitAsync(25);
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
            "VulkanQnnUpscaler: first live Hexagon {} async SR frame executed ({:.2f} ms, "
            "dma_buf_regs={}, perf_infra={})",
            caps_.arch_name, t.last_npu_ms, t.dma_buf_registrations, t.perf_infra_active ? 1 : 0);
      } else if (t.executed_frames > 0 && (t.executed_frames % 300u) == 0u) {
        REXLOG_INFO(
            "VulkanQnnUpscaler: Hexagon {} SR stats ({}f): avg_npu={:.2f} ms last={:.2f} ms "
            "profile={} fallbacks={}",
            caps_.arch_name, t.executed_frames, t.avg_npu_ms, t.last_npu_ms,
            uint32_t(t.active_power_profile), t.fallback_count);
      }
    }
    return ok;
  }

  bool RecordPostPass(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
    AhwbBufferSlot* read_slot = post_out_slot_ ? post_out_slot_ : active_out_slot_;
    if (!prepared_ || !device_ || unpack_pipeline_ == VK_NULL_HANDLE || !read_slot ||
        read_slot->vk_buffer == VK_NULL_HANDLE || !inputs.output.view ||
        inputs.frame.output_width == 0 || inputs.frame.output_height == 0) {
      return false;
    }
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    const uint32_t dset_idx = (ring_idx_ - 1u) % AhwbVkBridge::kRingSlots;
    const VkDescriptorSet dset = unpack_dsets_[dset_idx];
    const uint32_t hist_read_idx = history_write_idx_ ^ 1u;
    const uint32_t hist_write_idx = history_write_idx_;

    // Transition write history image to GENERAL and read history image to SHADER_READ_ONLY.
    VkImageMemoryBarrier hbars[2] = {};
    uint32_t hbar_count = 0;
    {
      VkImageMemoryBarrier& b = hbars[hbar_count++];
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      b.oldLayout = history_layouts_[hist_write_idx];
      b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = history_images_[hist_write_idx];
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      history_layouts_[hist_write_idx] = VK_IMAGE_LAYOUT_GENERAL;
    }
    if (history_layouts_[hist_read_idx] != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      VkImageMemoryBarrier& b = hbars[hbar_count++];
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      b.oldLayout = history_layouts_[hist_read_idx];
      b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = history_images_[hist_read_idx];
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      history_layouts_[hist_read_idx] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    dfn.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                             hbar_count, hbars);

    const bool has_motion = inputs.motion_vectors.view != VK_NULL_HANDLE;
    const bool use_history = history_valid_ && !inputs.frame.reset &&
                             inputs.frame.output_width == history_w_ &&
                             inputs.frame.output_height == history_h_;

    VkDescriptorBufferInfo buf_info = {read_slot->vk_buffer, 0, read_slot->size_bytes};
    VkDescriptorImageInfo hist_read_info = {sampler_, history_views_[hist_read_idx],
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo mv_info = {
        sampler_, has_motion ? inputs.motion_vectors.view : history_views_[hist_read_idx],
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo out_info = {VK_NULL_HANDLE, inputs.output.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hist_write_info = {VK_NULL_HANDLE, history_views_[hist_write_idx],
                                             VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[5] = {};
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
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &hist_read_info;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = dset;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &mv_info;
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = dset;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[3].pImageInfo = &out_info;
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = dset;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[4].pImageInfo = &hist_write_info;
    dfn.vkUpdateDescriptorSets(vk_dev, 5, writes, 0, nullptr);

    const float rw = float(inputs.frame.render_width ? inputs.frame.render_width : 1u);
    const float rh = float(inputs.frame.render_height ? inputs.frame.render_height : 1u);
    NpuUnpackPushConstants pc = {};
    pc.output_size[0] = inputs.frame.output_width;
    pc.output_size[1] = inputs.frame.output_height;
    pc.npu_size[0] = model_out_w_;
    pc.npu_size[1] = model_out_h_;
    pc.output_inv[0] = 1.0f / float(inputs.frame.output_width);
    pc.output_inv[1] = 1.0f / float(inputs.frame.output_height);
    pc.mv_scale[0] = inputs.frame.motion_vector_scale_x / rw;
    pc.mv_scale[1] = inputs.frame.motion_vector_scale_y / rh;
    pc.sharpness = inputs.frame.sharpness;
    pc.flags = (use_history ? 2u : 0u) | (has_motion ? 4u : 0u);

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, unpack_layout_, 0,
                                1, &dset, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
    dfn.vkCmdDispatch(command_buffer, (inputs.frame.output_width + 15u) / 16u,
                      (inputs.frame.output_height + 7u) / 8u, 1u);

    history_write_idx_ ^= 1u;
    history_valid_ = true;
    return true;
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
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
    history_valid_ = false;
    active_in_slot_ = nullptr;
    active_out_slot_ = nullptr;
    prev_out_slot_ = nullptr;
    post_out_slot_ = nullptr;
    backend_.Shutdown();
    DestroyHistoryImages();
    DestroyComputePipelines();
    ahwb_in_.Release();
    ahwb_out_.Release();
  }

 private:
  bool EnsureHistoryImages(uint32_t width, uint32_t height) {
    if (history_images_[0] != VK_NULL_HANDLE && history_w_ == width && history_h_ == height) {
      return true;
    }
    DestroyHistoryImages();
    if (!device_ || width == 0 || height == 0) return false;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    for (uint32_t i = 0; i < 2; ++i) {
      VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ici.imageType = VK_IMAGE_TYPE_2D;
      ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      ici.extent = {width, height, 1};
      ici.mipLevels = 1;
      ici.arrayLayers = 1;
      ici.samples = VK_SAMPLE_COUNT_1_BIT;
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (dfn.vkCreateImage(vk_dev, &ici, nullptr, &history_images_[i]) != VK_SUCCESS) {
        DestroyHistoryImages();
        return false;
      }
      VkMemoryRequirements mr{};
      dfn.vkGetImageMemoryRequirements(vk_dev, history_images_[i], &mr);
      const uint32_t local_bits = device_->memory_types().device_local & mr.memoryTypeBits;
      const uint32_t mem_idx =
          static_cast<uint32_t>(std::countr_zero(local_bits ? local_bits : mr.memoryTypeBits));
      VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      mai.allocationSize = mr.size;
      mai.memoryTypeIndex = mem_idx;
      if (dfn.vkAllocateMemory(vk_dev, &mai, nullptr, &history_mems_[i]) != VK_SUCCESS ||
          dfn.vkBindImageMemory(vk_dev, history_images_[i], history_mems_[i], 0) != VK_SUCCESS) {
        DestroyHistoryImages();
        return false;
      }
      VkImageViewCreateInfo ivci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      ivci.image = history_images_[i];
      ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      if (dfn.vkCreateImageView(vk_dev, &ivci, nullptr, &history_views_[i]) != VK_SUCCESS) {
        DestroyHistoryImages();
        return false;
      }
      history_layouts_[i] = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    history_w_ = width;
    history_h_ = height;
    history_write_idx_ = 0;
    history_valid_ = false;
    return true;
  }

  void DestroyHistoryImages() {
    if (!device_) return;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice vk_dev = device_->device();
    for (uint32_t i = 0; i < 2; ++i) {
      if (history_views_[i]) dfn.vkDestroyImageView(vk_dev, history_views_[i], nullptr);
      if (history_images_[i]) dfn.vkDestroyImage(vk_dev, history_images_[i], nullptr);
      if (history_mems_[i]) dfn.vkFreeMemory(vk_dev, history_mems_[i], nullptr);
      history_views_[i] = VK_NULL_HANDLE;
      history_images_[i] = VK_NULL_HANDLE;
      history_mems_[i] = VK_NULL_HANDLE;
      history_layouts_[i] = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    history_w_ = 0;
    history_h_ = 0;
  }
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

    VkDescriptorSetLayoutBinding unpack_bindings[5] = {};
    unpack_bindings[0].binding = 0;
    unpack_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    unpack_bindings[0].descriptorCount = 1;
    unpack_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    for (uint32_t i = 1; i <= 2; ++i) {
      unpack_bindings[i].binding = i;
      unpack_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      unpack_bindings[i].descriptorCount = 1;
      unpack_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    for (uint32_t i = 3; i <= 4; ++i) {
      unpack_bindings[i].binding = i;
      unpack_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      unpack_bindings[i].descriptorCount = 1;
      unpack_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    dsl.bindingCount = 5;
    dsl.pBindings = unpack_bindings;
    if (dfn.vkCreateDescriptorSetLayout(vk_dev, &dsl, nullptr, &unpack_dset_layout_) !=
        VK_SUCCESS) {
      return false;
    }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NpuPackPushConstants)};
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &pack_dset_layout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (dfn.vkCreatePipelineLayout(vk_dev, &plci, nullptr, &pack_layout_) != VK_SUCCESS) {
      return false;
    }

    pcr.size = sizeof(NpuUnpackPushConstants);
    plci.pSetLayouts = &unpack_dset_layout_;
    if (dfn.vkCreatePipelineLayout(vk_dev, &plci, nullptr, &unpack_layout_) != VK_SUCCESS) {
      return false;
    }

    VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 * AhwbVkBridge::kRingSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * AhwbVkBridge::kRingSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * AhwbVkBridge::kRingSlots},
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
  UpscalerInfo info_{};
  NpuCapabilities caps_{};
  NpuModelPack selected_model_{};
  QnnHtpBackend backend_{};
  AhwbVkBridge ahwb_in_{};
  AhwbVkBridge ahwb_out_{};
  AhwbBufferSlot* active_in_slot_ = nullptr;
  AhwbBufferSlot* active_out_slot_ = nullptr;
  AhwbBufferSlot* prev_out_slot_ = nullptr;
  AhwbBufferSlot* post_out_slot_ = nullptr;
  VkImage history_images_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkDeviceMemory history_mems_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkImageView history_views_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkImageLayout history_layouts_[2] = {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED};
  uint32_t history_w_ = 0;
  uint32_t history_h_ = 0;
  uint32_t history_write_idx_ = 0;
  bool history_valid_ = false;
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
  uint32_t model_in_w_ = 0;
  uint32_t model_in_h_ = 0;
  uint32_t model_out_w_ = 0;
  uint32_t model_out_h_ = 0;
  bool logged_first_exec_ = false;
  bool prepared_ = false;
};

}  // namespace

std::unique_ptr<VulkanUpscaler> CreateVulkanQnnUpscaler(const VulkanDevice* device) {
  return std::make_unique<VulkanQnnUpscaler>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
