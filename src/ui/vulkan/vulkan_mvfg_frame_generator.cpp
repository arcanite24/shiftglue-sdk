/**
 * Lightweight Vulkan compute Motion-Vector Frame Generation (MV-FG 2x).
 * Works on every Vulkan 1.1+ GPU (Android Adreno/Mali, handhelds, desktop)
 * using Native ForzaTech's depth + per-pixel motion vectors without external SDKs.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/frame_generator.h>
#include <rex/ui/vulkan/util.h>

#include "ui/shaders/vulkan_spirv/mvfg_cs.h"

namespace rex {
namespace ui {
namespace vulkan {

namespace {

constexpr uint32_t kBindingCount = 5;
constexpr uint32_t kDescriptorSetCount = 8;

struct MvfgPushConstants {
  uint32_t output_size[2];
  uint32_t render_size[2];
  float output_inv[2];
  float render_inv[2];
  float gen_origin_uv[2];
  float gen_size_uv[2];
  float gen_inv_uv[2];
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(MvfgPushConstants) == 64);

class VulkanMvfgFrameGenerator final : public VulkanFrameGenerator {
 public:
  explicit VulkanMvfgFrameGenerator(const VulkanDevice* device) : device_(device) {
    info_.id = "mvfg";
    info_.name = "Motion-Vector FG (2x)";
    info_.version = "1.0";
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.available = device_ != nullptr;
  }

  ~VulkanMvfgFrameGenerator() override { Release(); }

  const FrameGeneratorInfo& info() const override { return info_; }

  bool Prepare(uint32_t display_width, uint32_t display_height, uint32_t max_render_width,
               uint32_t max_render_height) override {
    (void)max_render_width;
    (void)max_render_height;
    if (!info_.available || !display_width || !display_height) {
      return false;
    }
    if (pipeline_ != VK_NULL_HANDLE && display_width_ == display_width &&
        display_height_ == display_height) {
      return true;
    }
    if (!EnsurePipeline()) {
      return false;
    }
    DestroyPrevImage();
    if (!CreatePrevImage(display_width, display_height)) {
      DestroyPrevImage();
      return false;
    }
    display_width_ = display_width;
    display_height_ = display_height;
    prev_valid_ = false;
    return true;
  }

  bool Dispatch(VkCommandBuffer command_buffer,
                const VulkanFrameGeneratorInputs& inputs) override {
    if (pipeline_ == VK_NULL_HANDLE || !inputs.present_color.image || !inputs.present_color.view ||
        !inputs.output.view || inputs.frame.output_width != display_width_ ||
        inputs.frame.output_height != display_height_) {
      return false;
    }

    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    const VkImageSubresourceRange color_range = util::InitializeSubresourceRange();
    const bool has_camera =
        inputs.depth.view != VK_NULL_HANDLE && inputs.motion_vectors.view != VK_NULL_HANDLE &&
        inputs.frame.render_width > 0 && inputs.frame.render_height > 0;
    if (!has_camera) {
      return false;
    }
    const bool has_external_prev = inputs.prev_present_color.view != VK_NULL_HANDLE;
    const bool reset_fg = (!has_external_prev && !prev_valid_) || inputs.frame.reset;

    // On first frame or reset, bind present_color as a valid placeholder view
    // and set reset flag (bit 1) so the shader outputs curr_color cleanly.
    if (!has_external_prev && !reset_fg && prev_layout_ != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      VkImageMemoryBarrier b = {};
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.srcAccessMask = prev_layout_ == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                            ? VK_ACCESS_TRANSFER_WRITE_BIT
                            : 0;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      b.oldLayout = prev_layout_;
      b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = prev_image_;
      b.subresourceRange = color_range;
      dfn.vkCmdPipelineBarrier(
          command_buffer,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
      prev_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    const VkDescriptorSet set = descriptor_sets_[descriptor_index_];
    descriptor_index_ = (descriptor_index_ + 1) % kDescriptorSetCount;

    const VkImageView prev_bound_view =
        reset_fg ? inputs.present_color.view
                 : (has_external_prev ? inputs.prev_present_color.view : prev_view_);
    const VkDescriptorImageInfo infos[kBindingCount] = {
        {sampler_linear_, prev_bound_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_linear_, inputs.present_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_nearest_, inputs.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler_nearest_, inputs.motion_vectors.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, inputs.output.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    const VkDescriptorType types[kBindingCount] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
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

    const float out_w = float(display_width_);
    const float out_h = float(display_height_);
    const uint32_t gw = inputs.generation_width ? inputs.generation_width : display_width_;
    const uint32_t gh = inputs.generation_height ? inputs.generation_height : display_height_;

    MvfgPushConstants pc = {};
    pc.output_size[0] = display_width_;
    pc.output_size[1] = display_height_;
    pc.render_size[0] = inputs.frame.render_width;
    pc.render_size[1] = inputs.frame.render_height;
    pc.output_inv[0] = 1.0f / out_w;
    pc.output_inv[1] = 1.0f / out_h;
    pc.render_inv[0] = 1.0f / float(inputs.frame.render_width);
    pc.render_inv[1] = 1.0f / float(inputs.frame.render_height);
    pc.gen_origin_uv[0] = float(inputs.generation_x) / out_w;
    pc.gen_origin_uv[1] = float(inputs.generation_y) / out_h;
    pc.gen_size_uv[0] = std::max(float(gw) / out_w, 1e-4f);
    pc.gen_size_uv[1] = std::max(float(gh) / out_h, 1e-4f);
    pc.gen_inv_uv[0] = 1.0f / pc.gen_size_uv[0];
    pc.gen_inv_uv[1] = 1.0f / pc.gen_size_uv[1];
    pc.flags = 1u | (reset_fg ? 2u : 0u);

    dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_,
                                0, 1, &set, 0, nullptr);
    dfn.vkCmdPushConstants(command_buffer, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
    dfn.vkCmdDispatch(command_buffer, (display_width_ + 15u) / 16u, (display_height_ + 7u) / 8u,
                      1u);

    // When the presenter ping-pongs state.color/color_prev directly, skip the
    // full-resolution vkCmdCopyImage (-14.4 MB/frame DRAM bandwidth + 4 barriers).
    if (!has_external_prev) {
      VkImageMemoryBarrier pre[2] = {};
      pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
      pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre[0].image = inputs.present_color.image;
      pre[0].subresourceRange = color_range;

      pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      pre[1].srcAccessMask = prev_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                 ? VK_ACCESS_SHADER_READ_BIT
                                 : 0;
      pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      pre[1].oldLayout = prev_layout_;
      pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre[1].image = prev_image_;
      pre[1].subresourceRange = color_range;

      dfn.vkCmdPipelineBarrier(
          command_buffer,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

      VkImageCopy copy = {};
      copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      copy.dstSubresource = copy.srcSubresource;
      copy.extent = {display_width_, display_height_, 1};
      dfn.vkCmdCopyImage(command_buffer, inputs.present_color.image,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prev_image_,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

      VkImageMemoryBarrier post[2] = {};
      post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      post[0].image = inputs.present_color.image;
      post[0].subresourceRange = color_range;

      post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      post[1].image = prev_image_;
      post[1].subresourceRange = color_range;

      dfn.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               0, 0, nullptr, 0, nullptr, 2, post);
      prev_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      prev_valid_ = true;
    }

    return true;
  }

  void Release() override {
    if (!device_) return;
    DestroyPrevImage();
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
      Release();
      pipeline_failed_ = true;
      return false;
    }

    const VkDescriptorType types[kBindingCount] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    };
    VkDescriptorSetLayoutBinding bindings[kBindingCount] = {};
    for (uint32_t i = 0; i < kBindingCount; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = types[i];
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info = {};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = kBindingCount;
    set_info.pBindings = bindings;
    if (dfn.vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout_) != VK_SUCCESS) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    VkPushConstantRange push_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MvfgPushConstants)};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push_range;
    if (dfn.vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout_) !=
        VK_SUCCESS) {
      Release();
      pipeline_failed_ = true;
      return false;
    }

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * kDescriptorSetCount},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 * kDescriptorSetCount},
    };
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = kDescriptorSetCount;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS) {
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
      Release();
      pipeline_failed_ = true;
      return false;
    }

    pipeline_ = util::CreateComputePipeline(device_, pipeline_layout_, mvfg_cs, sizeof(mvfg_cs));
    if (pipeline_ == VK_NULL_HANDLE) {
      REXLOG_WARN("VulkanMvfgFrameGenerator: failed to create compute pipeline");
      Release();
      pipeline_failed_ = true;
      return false;
    }
    pipeline_failed_ = false;
    return true;
  }

  bool CreatePrevImage(uint32_t width, uint32_t height) {
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    VkImageCreateInfo image_info = {};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!util::CreateDedicatedAllocationImage(device_, image_info,
                                              util::MemoryPurpose::kDeviceLocal, prev_image_,
                                              prev_memory_)) {
      REXLOG_WARN("VulkanMvfgFrameGenerator: failed to allocate {}x{} prev frame", width, height);
      return false;
    }
    VkImageViewCreateInfo view_info = {};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = prev_image_;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = image_info.format;
    view_info.subresourceRange = util::InitializeSubresourceRange();
    if (dfn.vkCreateImageView(device, &view_info, nullptr, &prev_view_) != VK_SUCCESS) {
      return false;
    }
    prev_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
  }

  void DestroyPrevImage() {
    if (!device_) return;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    util::DestroyAndNullHandle(dfn.vkDestroyImageView, device, prev_view_);
    util::DestroyAndNullHandle(dfn.vkDestroyImage, device, prev_image_);
    util::DestroyAndNullHandle(dfn.vkFreeMemory, device, prev_memory_);
    prev_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    display_width_ = display_height_ = 0;
    prev_valid_ = false;
  }

  const VulkanDevice* device_ = nullptr;
  FrameGeneratorInfo info_;
  VkSampler sampler_linear_ = VK_NULL_HANDLE;
  VkSampler sampler_nearest_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kDescriptorSetCount> descriptor_sets_ = {};
  uint32_t descriptor_index_ = 0;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  bool pipeline_failed_ = false;
  VkImage prev_image_ = VK_NULL_HANDLE;
  VkDeviceMemory prev_memory_ = VK_NULL_HANDLE;
  VkImageView prev_view_ = VK_NULL_HANDLE;
  VkImageLayout prev_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
  uint32_t display_width_ = 0;
  uint32_t display_height_ = 0;
  bool prev_valid_ = false;
};

}  // namespace

std::unique_ptr<VulkanFrameGenerator> CreateVulkanMvfgFrameGenerator(const VulkanDevice* device) {
  if (!device) return nullptr;
  return std::make_unique<VulkanMvfgFrameGenerator>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
