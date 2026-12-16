/**
 * Native Karis-weighted TAA / TAA-U Vulkan upscaler provider.
 * Works on every Vulkan device without external SDK runtimes.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/upscaler.h>
#include <rex/ui/vulkan/util.h>

#include "ui/shaders/vulkan_spirv/taa_cs.h"

namespace rex {
namespace ui {
namespace vulkan {

namespace {

constexpr uint32_t kBindingCount = 6;
constexpr uint32_t kDescriptorSetCount = 8;

struct TaaPushConstants {
  uint32_t render_size[2];
  uint32_t output_size[2];
  float render_inv[2];
  float output_inv[2];
  float jitter_px[2];
  float sharpness;
  uint32_t flags;
};
static_assert(sizeof(TaaPushConstants) == 48);

class VulkanTaaUpscaler final : public VulkanUpscaler {
 public:
  explicit VulkanTaaUpscaler(const VulkanDevice* device) : device_(device) {
    info_.id = "taa";
    info_.name = "Native TAA";
    info_.version = "1.0";
    info_.kind = UpscalerKind::kTemporal;
    info_.mode_mask = (1u << uint32_t(UpscalerMode::kCount)) - 1;
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.uses_jitter = true;
    info_.uses_reactive_mask = false;
    info_.available = device_ != nullptr;
  }

  ~VulkanTaaUpscaler() override { Release(); }

  const UpscalerInfo& info() const override { return info_; }

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    (void)max_render_width;
    (void)max_render_height;
    (void)hdr;
    if (!info_.available || !max_output_width || !max_output_height) {
      return false;
    }
    if (pipeline_ != VK_NULL_HANDLE && history_width_ == max_output_width &&
        history_height_ == max_output_height) {
      return true;
    }
    if (!EnsurePipeline()) {
      return false;
    }
    DestroyHistory();
    if (!CreateHistory(max_output_width, max_output_height)) {
      DestroyHistory();
      return false;
    }
    history_width_ = max_output_width;
    history_height_ = max_output_height;
    history_index_ = 0;
    history_valid_ = false;
    return true;
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
    if (pipeline_ == VK_NULL_HANDLE || !inputs.color.view || !inputs.output.view ||
        !inputs.frame.render_width || !inputs.frame.render_height || !inputs.frame.output_width ||
        !inputs.frame.output_height || inputs.frame.output_width > history_width_ ||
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
    std::array<VkImageMemoryBarrier, 2> pre_barriers = {};
    uint32_t pre_count = 0;

    if (history_[src_idx].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      VkImageMemoryBarrier& b = pre_barriers[pre_count++];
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
      VkImageMemoryBarrier& b = pre_barriers[pre_count++];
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
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, pre_count,
        pre_barriers.data());

    const VkDescriptorSet set = descriptor_sets_[descriptor_index_];
    descriptor_index_ = (descriptor_index_ + 1) % kDescriptorSetCount;

    const VkImageView depth_view = has_camera ? inputs.depth.view : inputs.color.view;
    const VkImageView motion_view = has_camera ? inputs.motion_vectors.view : inputs.color.view;
    const VkDescriptorImageInfo infos[kBindingCount] = {
        {sampler_linear_, inputs.color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_linear_, history_[src_idx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_nearest_, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_nearest_, motion_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, history_[dst_idx].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, inputs.output.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    const VkDescriptorType types[kBindingCount] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    };
    VkWriteDescriptorSet writes[kBindingCount] = {};
    for (uint32_t i = 0; i < kBindingCount; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = types[i];
      writes[i].pImageInfo = &infos[i];
    }
    dfn.vkUpdateDescriptorSets(device, kBindingCount, writes, 0, nullptr);

    TaaPushConstants pc = {};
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

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0,
                                1, &set, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
    dfn.vkCmdDispatch(command_buffer, (inputs.frame.output_width + 15u) / 16u,
                      (inputs.frame.output_height + 7u) / 8u, 1u);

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
    DestroyHistory();
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, pipeline_);
    util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device, pipeline_layout_);
    util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device, descriptor_pool_);
    util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device, set_layout_);
    util::DestroyAndNullHandle(dfn.vkDestroySampler, device, sampler_linear_);
    util::DestroyAndNullHandle(dfn.vkDestroySampler, device, sampler_nearest_);
    descriptor_sets_.fill(VK_NULL_HANDLE);
    pipeline_failed_ = false;
  }

 private:
  struct HistoryImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };

  bool EnsurePipeline() {
    if (pipeline_ != VK_NULL_HANDLE) return true;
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
      REXLOG_WARN("VulkanTaaUpscaler: failed to create samplers");
      Release();
      pipeline_failed_ = true;
      return false;
    }

    const VkDescriptorType types[kBindingCount] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    };
    VkDescriptorSetLayoutBinding bindings[kBindingCount] = {};
    for (uint32_t i = 0; i < kBindingCount; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = types[i];
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_layout_info = {};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = kBindingCount;
    set_layout_info.pBindings = bindings;
    if (dfn.vkCreateDescriptorSetLayout(device, &set_layout_info, nullptr, &set_layout_) !=
        VK_SUCCESS) {
      REXLOG_WARN("VulkanTaaUpscaler: failed to create descriptor set layout");
      Release();
      pipeline_failed_ = true;
      return false;
    }

    VkPushConstantRange push_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TaaPushConstants)};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push_range;
    if (dfn.vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout_) !=
        VK_SUCCESS) {
      REXLOG_WARN("VulkanTaaUpscaler: failed to create pipeline layout");
      Release();
      pipeline_failed_ = true;
      return false;
    }

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * kDescriptorSetCount},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kDescriptorSetCount},
    };
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = kDescriptorSetCount;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS) {
      REXLOG_WARN("VulkanTaaUpscaler: failed to create descriptor pool");
      Release();
      pipeline_failed_ = true;
      return false;
    }

    std::array<VkDescriptorSetLayout, kDescriptorSetCount> layouts;
    layouts.fill(set_layout_);
    VkDescriptorSetAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = descriptor_pool_;
    alloc_info.descriptorSetCount = kDescriptorSetCount;
    alloc_info.pSetLayouts = layouts.data();
    if (dfn.vkAllocateDescriptorSets(device, &alloc_info, descriptor_sets_.data()) != VK_SUCCESS) {
      REXLOG_WARN("VulkanTaaUpscaler: failed to allocate descriptor sets");
      Release();
      pipeline_failed_ = true;
      return false;
    }

    pipeline_ = util::CreateComputePipeline(device_, pipeline_layout_, taa_cs, sizeof(taa_cs));
    if (pipeline_ == VK_NULL_HANDLE) {
      REXLOG_WARN("VulkanTaaUpscaler: failed to create compute pipeline");
      Release();
      pipeline_failed_ = true;
      return false;
    }
    pipeline_failed_ = false;
    return true;
  }

  bool CreateHistory(uint32_t width, uint32_t height) {
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    for (HistoryImage& slot : history_) {
      VkImageCreateInfo image_info = {};
      image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
      image_info.imageType = VK_IMAGE_TYPE_2D;
      image_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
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
        REXLOG_WARN("VulkanTaaUpscaler: failed to allocate {}x{} history image", width, height);
        return false;
      }
      VkImageViewCreateInfo view_info = {};
      view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      view_info.image = slot.image;
      view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view_info.format = image_info.format;
      view_info.subresourceRange = util::InitializeSubresourceRange();
      if (dfn.vkCreateImageView(device, &view_info, nullptr, &slot.view) != VK_SUCCESS) {
        REXLOG_WARN("VulkanTaaUpscaler: failed to create history image view");
        return false;
      }
      slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    return true;
  }

  void DestroyHistory() {
    if (!device_) return;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    for (HistoryImage& slot : history_) {
      util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, slot.view);
      util::DestroyAndNullHandle(dfn.vkDestroyImage, device, slot.image);
      util::DestroyAndNullHandle(dfn.vkFreeMemory, device, slot.memory);
      slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    history_width_ = 0;
    history_height_ = 0;
    history_valid_ = false;
  }

  const VulkanDevice* device_ = nullptr;
  UpscalerInfo info_;
  VkSampler sampler_linear_ = VK_NULL_HANDLE;
  VkSampler sampler_nearest_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kDescriptorSetCount> descriptor_sets_ = {};
  uint32_t descriptor_index_ = 0;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  bool pipeline_failed_ = false;
  std::array<HistoryImage, 2> history_ = {};
  uint32_t history_width_ = 0;
  uint32_t history_height_ = 0;
  uint32_t history_index_ = 0;
  bool history_valid_ = false;
};

}  // namespace

std::unique_ptr<VulkanUpscaler> CreateVulkanTaaUpscaler(const VulkanDevice* device) {
  if (!device) return nullptr;
  return std::make_unique<VulkanTaaUpscaler>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
