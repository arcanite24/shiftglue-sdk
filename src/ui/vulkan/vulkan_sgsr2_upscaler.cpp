/**
 * Qualcomm SGSR 2 (Snapdragon Game Super Resolution 2) 2-pass Vulkan compute
 * temporal upscaler & anti-aliasing provider.
 * Works on every Vulkan 1.1+ device (tuned for Adreno FP16 + TMU bandwidth).
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/upscaler.h>
#include <rex/ui/vulkan/util.h>

#include "ui/shaders/vulkan_spirv/sgsr2_convert_cs.h"
#include "ui/shaders/vulkan_spirv/sgsr2_upscale_cs.h"

namespace rex {
namespace ui {
namespace vulkan {

namespace {

constexpr uint32_t kConvertBindings = 4;
constexpr uint32_t kUpscaleBindings = 5;
constexpr uint32_t kDescriptorSetCount = 8;

struct Sgsr2ConvertPushConstants {
  uint32_t render_size[2];
  float render_inv[2];
  uint32_t flags;
  uint32_t pad[3];
};
static_assert(sizeof(Sgsr2ConvertPushConstants) == 32);

struct Sgsr2UpscalePushConstants {
  uint32_t render_size[2];
  uint32_t output_size[2];
  float render_inv[2];
  float output_inv[2];
  float jitter_px[2];
  float sharpness;
  uint32_t flags;
};
static_assert(sizeof(Sgsr2UpscalePushConstants) == 48);

class VulkanSgsr2Upscaler final : public VulkanUpscaler {
 public:
  explicit VulkanSgsr2Upscaler(const VulkanDevice* device) : device_(device) {
    info_.id = "sgsr2";
    info_.name = "Qualcomm SGSR 2";
    info_.version = "2.0";
    info_.kind = UpscalerKind::kTemporal;
    info_.mode_mask = (1u << uint32_t(UpscalerMode::kCount)) - 1;
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.uses_jitter = true;
    info_.uses_reactive_mask = false;
    info_.available = device_ != nullptr;
  }

  ~VulkanSgsr2Upscaler() override { Release(); }

  const UpscalerInfo& info() const override { return info_; }

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    (void)hdr;
    if (!info_.available || !max_render_width || !max_render_height || !max_output_width ||
        !max_output_height) {
      return false;
    }
    if (upscale_pipeline_ != VK_NULL_HANDLE && history_width_ == max_output_width &&
        history_height_ == max_output_height && convert_width_ >= max_render_width &&
        convert_height_ >= max_render_height) {
      return true;
    }
    if (!EnsurePipelines()) {
      return false;
    }
    DestroyImages();
    if (!CreateImages(max_render_width, max_render_height, max_output_width, max_output_height)) {
      DestroyImages();
      return false;
    }
    convert_width_ = max_render_width;
    convert_height_ = max_render_height;
    history_width_ = max_output_width;
    history_height_ = max_output_height;
    history_index_ = 0;
    history_valid_ = false;
    return true;
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
    if (convert_pipeline_ == VK_NULL_HANDLE || upscale_pipeline_ == VK_NULL_HANDLE ||
        !inputs.color.view || !inputs.output.view || !inputs.frame.render_width ||
        !inputs.frame.render_height || !inputs.frame.output_width || !inputs.frame.output_height ||
        inputs.frame.render_width > convert_width_ ||
        inputs.frame.render_height > convert_height_ ||
        inputs.frame.output_width > history_width_ ||
        inputs.frame.output_height > history_height_) {
      return false;
    }

    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();

    const uint32_t src_idx = history_index_;
    const uint32_t dst_idx = 1u - history_index_;
    const bool has_camera =
        inputs.depth.view != VK_NULL_HANDLE && inputs.motion_vectors.view != VK_NULL_HANDLE;
    const bool reset_history = inputs.frame.reset || !history_valid_;
    const VkImageSubresourceRange color_range = util::InitializeSubresourceRange();

    // Pass 1: Convert (render resolution) - closest-depth motion dilation + luma + depth edge.
    {
      VkImageMemoryBarrier to_gen = {};
      to_gen.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      to_gen.srcAccessMask =
          motion_luma_.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
              ? VK_ACCESS_SHADER_READ_BIT
              : (motion_luma_.layout == VK_IMAGE_LAYOUT_GENERAL ? VK_ACCESS_SHADER_WRITE_BIT : 0);
      to_gen.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      to_gen.oldLayout = motion_luma_.layout;
      to_gen.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      to_gen.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      to_gen.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      to_gen.image = motion_luma_.image;
      to_gen.subresourceRange = color_range;
      dfn.vkCmdPipelineBarrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_gen);
      motion_luma_.layout = VK_IMAGE_LAYOUT_GENERAL;

      const VkDescriptorSet set = convert_sets_[descriptor_index_];
      const VkImageView depth_view = has_camera ? inputs.depth.view : inputs.color.view;
      const VkImageView motion_view = has_camera ? inputs.motion_vectors.view : inputs.color.view;
      const VkDescriptorImageInfo infos[kConvertBindings] = {
          {sampler_nearest_, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {sampler_nearest_, motion_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {sampler_nearest_, inputs.color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {VK_NULL_HANDLE, motion_luma_.view, VK_IMAGE_LAYOUT_GENERAL},
      };
      const VkDescriptorType types[kConvertBindings] = {
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      VkWriteDescriptorSet writes[kConvertBindings] = {};
      for (uint32_t i = 0; i < kConvertBindings; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = types[i];
        writes[i].pImageInfo = &infos[i];
      }
      dfn.vkUpdateDescriptorSets(device, kConvertBindings, writes, 0, nullptr);

      Sgsr2ConvertPushConstants pc = {};
      pc.render_size[0] = inputs.frame.render_width;
      pc.render_size[1] = inputs.frame.render_height;
      pc.render_inv[0] = 1.0f / float(inputs.frame.render_width);
      pc.render_inv[1] = 1.0f / float(inputs.frame.render_height);
      pc.flags = has_camera ? 1u : 0u;

      dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, convert_pipeline_);
      dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  convert_pipeline_layout_, 0, 1, &set, 0, nullptr);
      dfn.vkCmdPushConstants(command_buffer, convert_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(pc), &pc);
      dfn.vkCmdDispatch(command_buffer, (inputs.frame.render_width + 15u) / 16u,
                        (inputs.frame.render_height + 7u) / 8u, 1u);
    }

    // Barriers before Pass 2: motion_luma -> SHADER_READ, history[src] -> SHADER_READ,
    // history[dst] -> GENERAL.
    {
      std::array<VkImageMemoryBarrier, 3> barriers = {};
      uint32_t count = 0;

      {
        VkImageMemoryBarrier& b = barriers[count++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = motion_luma_.image;
        b.subresourceRange = color_range;
        motion_luma_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      }
      if (history_[src_idx].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        VkImageMemoryBarrier& b = barriers[count++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = history_[src_idx].layout == VK_IMAGE_LAYOUT_GENERAL
                              ? VK_ACCESS_SHADER_WRITE_BIT
                              : 0;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = history_[src_idx].layout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = history_[src_idx].image;
        b.subresourceRange = color_range;
        history_[src_idx].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      }
      {
        VkImageMemoryBarrier& b = barriers[count++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = history_[dst_idx].layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                              ? VK_ACCESS_SHADER_READ_BIT
                              : (history_[dst_idx].layout == VK_IMAGE_LAYOUT_GENERAL
                                     ? VK_ACCESS_SHADER_WRITE_BIT
                                     : 0);
        b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = history_[dst_idx].layout;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = history_[dst_idx].image;
        b.subresourceRange = color_range;
        history_[dst_idx].layout = VK_IMAGE_LAYOUT_GENERAL;
      }
      dfn.vkCmdPipelineBarrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, count, barriers.data());
    }

    // Pass 2: SGSR 2 Upscale + temporal AA (output resolution).
    {
      const VkDescriptorSet set = upscale_sets_[descriptor_index_];
      descriptor_index_ = (descriptor_index_ + 1) % kDescriptorSetCount;

      const VkDescriptorImageInfo infos[kUpscaleBindings] = {
          {sampler_linear_, inputs.color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {sampler_linear_, history_[src_idx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {sampler_nearest_, motion_luma_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {VK_NULL_HANDLE, history_[dst_idx].view, VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, inputs.output.view, VK_IMAGE_LAYOUT_GENERAL},
      };
      const VkDescriptorType types[kUpscaleBindings] = {
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      VkWriteDescriptorSet writes[kUpscaleBindings] = {};
      for (uint32_t i = 0; i < kUpscaleBindings; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = types[i];
        writes[i].pImageInfo = &infos[i];
      }
      dfn.vkUpdateDescriptorSets(device, kUpscaleBindings, writes, 0, nullptr);

      Sgsr2UpscalePushConstants pc = {};
      pc.render_size[0] = inputs.frame.render_width;
      pc.render_size[1] = inputs.frame.render_height;
      pc.output_size[0] = inputs.frame.output_width;
      pc.output_size[1] = inputs.frame.output_height;
      pc.render_inv[0] = 1.0f / float(inputs.frame.render_width);
      pc.render_inv[1] = 1.0f / float(inputs.frame.render_height);
      pc.output_inv[0] = 1.0f / float(inputs.frame.output_width);
      pc.output_inv[1] = 1.0f / float(inputs.frame.output_height);
      pc.jitter_px[0] = inputs.frame.jitter_x;
      pc.jitter_px[1] = inputs.frame.jitter_y;
      pc.sharpness = std::clamp(inputs.frame.sharpness, 0.0f, 1.0f);
      pc.flags = (has_camera ? 1u : 0u) | (reset_history ? 2u : 0u);

      dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, upscale_pipeline_);
      dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  upscale_pipeline_layout_, 0, 1, &set, 0, nullptr);
      dfn.vkCmdPushConstants(command_buffer, upscale_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(pc), &pc);
      dfn.vkCmdDispatch(command_buffer, (inputs.frame.output_width + 15u) / 16u,
                        (inputs.frame.output_height + 7u) / 8u, 1u);
    }

    // Make the written history readable for the next frame.
    VkImageMemoryBarrier post_barrier = {};
    post_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    post_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post_barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    post_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post_barrier.image = history_[dst_idx].image;
    post_barrier.subresourceRange = color_range;
    dfn.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &post_barrier);
    history_[dst_idx].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    history_index_ = dst_idx;
    history_valid_ = true;
    return true;
  }

  void Release() override {
    if (!device_) return;
    DestroyImages();
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, convert_pipeline_);
    util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, upscale_pipeline_);
    util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device, convert_pipeline_layout_);
    util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device, upscale_pipeline_layout_);
    util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device, descriptor_pool_);
    util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device, convert_set_layout_);
    util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device, upscale_set_layout_);
    util::DestroyAndNullHandle(dfn.vkDestroySampler, device, sampler_linear_);
    util::DestroyAndNullHandle(dfn.vkDestroySampler, device, sampler_nearest_);
    convert_sets_.fill(VK_NULL_HANDLE);
    upscale_sets_.fill(VK_NULL_HANDLE);
    pipeline_failed_ = false;
  }

 private:
  struct ImageSlot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };

  bool EnsurePipelines() {
    if (convert_pipeline_ != VK_NULL_HANDLE && upscale_pipeline_ != VK_NULL_HANDLE) return true;
    if (pipeline_failed_) return false;
    pipeline_failed_ = true;

    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();

    auto create_sampler = [&](VkFilter filter, VkSampler& out) -> bool {
      VkSamplerCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
      info.magFilter = filter;
      info.minFilter = filter;
      info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      return dfn.vkCreateSampler(device, &info, nullptr, &out) == VK_SUCCESS;
    };
    if (!create_sampler(VK_FILTER_LINEAR, sampler_linear_) ||
        !create_sampler(VK_FILTER_NEAREST, sampler_nearest_)) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    auto create_set_layout = [&](const VkDescriptorType* types, uint32_t count,
                                 VkDescriptorSetLayout& out) -> bool {
      std::array<VkDescriptorSetLayoutBinding, 8> bindings = {};
      for (uint32_t i = 0; i < count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      }
      VkDescriptorSetLayoutCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
      info.bindingCount = count;
      info.pBindings = bindings.data();
      return dfn.vkCreateDescriptorSetLayout(device, &info, nullptr, &out) == VK_SUCCESS;
    };

    const VkDescriptorType convert_types[kConvertBindings] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    };
    const VkDescriptorType upscale_types[kUpscaleBindings] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    };
    if (!create_set_layout(convert_types, kConvertBindings, convert_set_layout_) ||
        !create_set_layout(upscale_types, kUpscaleBindings, upscale_set_layout_)) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    auto create_pipe_layout = [&](VkDescriptorSetLayout set_layout, uint32_t pc_size,
                                  VkPipelineLayout& out) -> bool {
      VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
      VkPipelineLayoutCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
      info.setLayoutCount = 1;
      info.pSetLayouts = &set_layout;
      info.pushConstantRangeCount = 1;
      info.pPushConstantRanges = &range;
      return dfn.vkCreatePipelineLayout(device, &info, nullptr, &out) == VK_SUCCESS;
    };
    if (!create_pipe_layout(convert_set_layout_, sizeof(Sgsr2ConvertPushConstants),
                            convert_pipeline_layout_) ||
        !create_pipe_layout(upscale_set_layout_, sizeof(Sgsr2UpscalePushConstants),
                            upscale_pipeline_layout_)) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (3 + 3) * kDescriptorSetCount},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (1 + 2) * kDescriptorSetCount},
    };
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 2 * kDescriptorSetCount;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    std::array<VkDescriptorSetLayout, kDescriptorSetCount> conv_layouts;
    conv_layouts.fill(convert_set_layout_);
    VkDescriptorSetAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = descriptor_pool_;
    alloc_info.descriptorSetCount = kDescriptorSetCount;
    alloc_info.pSetLayouts = conv_layouts.data();
    if (dfn.vkAllocateDescriptorSets(device, &alloc_info, convert_sets_.data()) != VK_SUCCESS) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    std::array<VkDescriptorSetLayout, kDescriptorSetCount> up_layouts;
    up_layouts.fill(upscale_set_layout_);
    alloc_info.pSetLayouts = up_layouts.data();
    if (dfn.vkAllocateDescriptorSets(device, &alloc_info, upscale_sets_.data()) != VK_SUCCESS) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    convert_pipeline_ = util::CreateComputePipeline(device_, convert_pipeline_layout_,
                                                    sgsr2_convert_cs, sizeof(sgsr2_convert_cs));
    upscale_pipeline_ = util::CreateComputePipeline(device_, upscale_pipeline_layout_,
                                                    sgsr2_upscale_cs, sizeof(sgsr2_upscale_cs));
    if (convert_pipeline_ == VK_NULL_HANDLE || upscale_pipeline_ == VK_NULL_HANDLE) {
      REXLOG_WARN("VulkanSgsr2Upscaler: failed to create compute pipelines");
      Release();
      pipeline_failed_ = true;
      return false;
    }

    pipeline_failed_ = false;
    return true;
  }

  bool CreateImageSlot(ImageSlot& slot, uint32_t width, uint32_t height, VkFormat format) {
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    VkImageCreateInfo image_info = {};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = format;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!util::CreateDedicatedAllocationImage(device_, image_info,
                                              util::MemoryPurpose::kDeviceLocal, slot.image,
                                              slot.memory)) {
      return false;
    }
    VkImageViewCreateInfo view_info = {};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = slot.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = util::InitializeSubresourceRange();
    if (dfn.vkCreateImageView(device, &view_info, nullptr, &slot.view) != VK_SUCCESS) {
      return false;
    }
    slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
  }

  bool CreateImages(uint32_t render_w, uint32_t render_h, uint32_t out_w, uint32_t out_h) {
    if (!CreateImageSlot(motion_luma_, render_w, render_h, VK_FORMAT_R16G16B16A16_SFLOAT)) {
      REXLOG_WARN("VulkanSgsr2Upscaler: failed to allocate {}x{} convert buffer", render_w,
                  render_h);
      return false;
    }
    for (ImageSlot& slot : history_) {
      if (!CreateImageSlot(slot, out_w, out_h, VK_FORMAT_R16G16B16A16_SFLOAT)) {
        REXLOG_WARN("VulkanSgsr2Upscaler: failed to allocate {}x{} history buffer", out_w, out_h);
        return false;
      }
    }
    return true;
  }

  void DestroySlot(ImageSlot& slot) {
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, slot.view);
    util::DestroyAndNullHandle(dfn.vkDestroyImage, device, slot.image);
    util::DestroyAndNullHandle(dfn.vkFreeMemory, device, slot.memory);
    slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  }

  void DestroyImages() {
    if (!device_) return;
    DestroySlot(motion_luma_);
    for (ImageSlot& slot : history_) {
      DestroySlot(slot);
    }
    convert_width_ = convert_height_ = 0;
    history_width_ = history_height_ = 0;
    history_valid_ = false;
  }

  const VulkanDevice* device_ = nullptr;
  UpscalerInfo info_;
  VkSampler sampler_linear_ = VK_NULL_HANDLE;
  VkSampler sampler_nearest_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout convert_set_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout upscale_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout convert_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout upscale_pipeline_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kDescriptorSetCount> convert_sets_ = {};
  std::array<VkDescriptorSet, kDescriptorSetCount> upscale_sets_ = {};
  uint32_t descriptor_index_ = 0;
  VkPipeline convert_pipeline_ = VK_NULL_HANDLE;
  VkPipeline upscale_pipeline_ = VK_NULL_HANDLE;
  bool pipeline_failed_ = false;
  ImageSlot motion_luma_ = {};
  std::array<ImageSlot, 2> history_ = {};
  uint32_t convert_width_ = 0;
  uint32_t convert_height_ = 0;
  uint32_t history_width_ = 0;
  uint32_t history_height_ = 0;
  uint32_t history_index_ = 0;
  bool history_valid_ = false;
};

}  // namespace

std::unique_ptr<VulkanUpscaler> CreateVulkanSgsr2Upscaler(const VulkanDevice* device) {
  if (!device) return nullptr;
  return std::make_unique<VulkanSgsr2Upscaler>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
