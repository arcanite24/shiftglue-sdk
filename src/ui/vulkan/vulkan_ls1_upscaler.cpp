/**
 * Lossless Scaling 1 (LS1) spatial CNN upscaler.
 *
 * Clean-room Vulkan compute integration reading LS1 DXBC shaders in memory from
 * the player's own Lossless.dll (never bundled, downloaded, or cached on disk).
 * Supports both LS1 Quality (4-pass CNN + blend) and LS1 Performance (2-pass
 * CNN + blend) across all 5 sharpness shader levels (0..4).
 */

#include <rex/ui/vulkan/upscaler.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/instance.h>
#include <rex/ui/vulkan/util.h>

#include "vulkan_lsfg_common.h"

#if REX_HAS_LSFG
#include "lsfg_shaders.h"
#endif

REXCVAR_DEFINE_BOOL(present_ls1_performance, false, "UI/Presenter",
                    "LS1 performance mode: 2-pass spatial CNN instead of 4-pass quality")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DECLARE(double, present_fsr_sharpness_reduction);

namespace rex {
namespace ui {
namespace vulkan {

namespace {

constexpr uint32_t kDescriptorRingSize = 8u;
constexpr uint32_t kMaxLs1Passes = 4u;
constexpr uint32_t kLs1BlendResourceId = 146u;

struct Ls1ConstantBuffer {
  uint32_t input_consts1[4];  // in_w, in_h, crop_w, crop_h
  uint32_t input_consts2[4];  // crop_x, crop_y, hdr_flag, 0
  uint32_t output_consts[4];  // out_w, out_h, out_x, out_y
};
static_assert(sizeof(Ls1ConstantBuffer) == 48u);

#if REX_HAS_LSFG
struct ReflectedBinding {
  uint32_t binding = 0;
  VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
};

// Reflects exact descriptor types from a translated SPIR-V compute shader so
// descriptor layouts and writes match DXVK's renumbered binding order exactly.
bool ReflectSpirvBindings(const std::vector<uint8_t>& spirv,
                          std::vector<ReflectedBinding>& out_bindings) {
  out_bindings.clear();
  if (spirv.size() < 20u || (spirv.size() & 3u) != 0u) return false;
  const uint32_t* words = reinterpret_cast<const uint32_t*>(spirv.data());
  const size_t count = spirv.size() / sizeof(uint32_t);
  if (words[0] != 0x07230203u) return false;

  constexpr uint16_t kOpTypeStruct = 30u;
  constexpr uint16_t kOpTypeImage = 25u;
  constexpr uint16_t kOpTypeSampler = 26u;
  constexpr uint16_t kOpTypeSampledImage = 27u;
  constexpr uint16_t kOpTypePointer = 32u;
  constexpr uint16_t kOpVariable = 59u;
  constexpr uint16_t kOpDecorate = 71u;
  constexpr uint16_t kOpFunction = 54u;
  constexpr uint32_t kDecorationBinding = 33u;

  std::unordered_map<uint32_t, VkDescriptorType> base_types;
  std::unordered_map<uint32_t, uint32_t> ptr_to_pointee;
  std::unordered_map<uint32_t, uint32_t> var_to_ptr_type;
  std::unordered_map<uint32_t, uint32_t> var_to_binding;

  for (size_t i = 5u; i < count;) {
    const uint32_t hdr = words[i];
    const uint16_t wc = static_cast<uint16_t>(hdr >> 16u);
    const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
    if (wc == 0u || i + wc > count) return false;
    if (op == kOpFunction) break;
    if (op == kOpTypeStruct && wc >= 2u) {
      base_types[words[i + 1u]] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    } else if (op == kOpTypeSampler && wc >= 2u) {
      base_types[words[i + 1u]] = VK_DESCRIPTOR_TYPE_SAMPLER;
    } else if (op == kOpTypeSampledImage && wc >= 2u) {
      base_types[words[i + 1u]] = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    } else if (op == kOpTypeImage && wc >= 8u) {
      const uint32_t sampled = words[i + 7u];
      base_types[words[i + 1u]] =
          (sampled == 2u) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    } else if (op == kOpTypePointer && wc >= 4u) {
      ptr_to_pointee[words[i + 1u]] = words[i + 3u];
    } else if (op == kOpVariable && wc >= 4u) {
      var_to_ptr_type[words[i + 2u]] = words[i + 1u];
    } else if (op == kOpDecorate && wc >= 4u && words[i + 2u] == kDecorationBinding) {
      var_to_binding[words[i + 1u]] = words[i + 3u];
    }
    i += wc;
  }

  for (const auto& [var_id, binding] : var_to_binding) {
    const auto vt = var_to_ptr_type.find(var_id);
    if (vt == var_to_ptr_type.end()) return false;
    const auto pt = ptr_to_pointee.find(vt->second);
    if (pt == ptr_to_pointee.end()) return false;
    const auto bt = base_types.find(pt->second);
    if (bt == base_types.end()) return false;
    out_bindings.push_back({binding, bt->second});
  }
  std::sort(out_bindings.begin(), out_bindings.end(),
            [](const ReflectedBinding& a, const ReflectedBinding& b) {
              return a.binding < b.binding;
            });
  return !out_bindings.empty();
}

uint32_t SharpnessBucketFromReduction(double reduction) {
  if (reduction >= 1.5) return 0u;
  if (reduction >= 0.75) return 1u;
  if (reduction >= 0.35) return 2u;
  if (reduction >= 0.1) return 3u;
  return 4u;
}
#endif

class VulkanLs1Upscaler final : public VulkanUpscaler {
 public:
  explicit VulkanLs1Upscaler(const VulkanDevice* device) : device_(device) {
    info_.id = "ls1";
    info_.name = "Lossless Scaling (LS1)";
    info_.version = "1.0";
    info_.kind = UpscalerKind::kTemporal;
    info_.mode_mask = (1u << uint32_t(UpscalerMode::kCount)) - 1;
    info_.uses_depth = false;
    info_.uses_motion_vectors = false;
    info_.uses_jitter = false;
    info_.uses_reactive_mask = false;
#if REX_HAS_LSFG
    ProbeDll(true);
#else
    info_.unavailable_reason = "this build has no Lossless.dll support";
#endif
  }

  ~VulkanLs1Upscaler() override { Release(); }

  const UpscalerInfo& info() const override { return info_; }

  void RefreshAvailability() override {
#if REX_HAS_LSFG
    ProbeDll(false);
#endif
  }

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    (void)max_output_width;
    (void)max_output_height;
#if REX_HAS_LSFG
    ProbeDll(false);
    if (!info_.available || !max_render_width || !max_render_height) {
      return false;
    }
    bool want_perf = REXCVAR_GET(present_ls1_performance);
    if (want_perf && !has_perf_shaders_) want_perf = false;
    if (!want_perf && !has_quality_shaders_) want_perf = true;
    const uint32_t want_sharp =
        SharpnessBucketFromReduction(REXCVAR_GET(present_fsr_sharpness_reduction));

    if (pipelines_ready_ && (want_perf != active_perf_ || want_sharp != active_sharpness_)) {
      DestroyPipelines();
    }
    if (!pipelines_ready_) {
      if (!BuildPipelines(want_perf, want_sharp)) {
        DestroyPipelines();
        return false;
      }
      active_perf_ = want_perf;
      active_sharpness_ = want_sharp;
      pipelines_ready_ = true;
    }
    if (!EnsureCommonResources()) {
      return false;
    }
    if (images_perf_ != want_perf) {
      DestroyImages();
      images_perf_ = want_perf;
    }
    if (!EnsureSizeImages(max_render_width, max_render_height, want_perf)) {
      return false;
    }
    hdr_ = hdr;
    return true;
#else
    (void)max_render_width;
    (void)max_render_height;
    (void)hdr;
    return false;
#endif
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
#if REX_HAS_LSFG
    if (!pipelines_ready_ || !inputs.color.view || !inputs.output.view ||
        !inputs.frame.render_width || !inputs.frame.render_height || !inputs.frame.output_width ||
        !inputs.frame.output_height) {
      return false;
    }
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();

    const uint32_t in_w = inputs.frame.render_width;
    const uint32_t in_h = inputs.frame.render_height;
    const uint32_t out_w = inputs.frame.output_width;
    const uint32_t out_h = inputs.frame.output_height;
    SizeImages* imgs = EnsureSizeImages(in_w, in_h, active_perf_);
    if (!imgs) {
      return false;
    }

    const uint32_t slot = ring_index_;
    ring_index_ = (ring_index_ + 1u) % kDescriptorRingSize;

    // Upload 48-byte LS1 constant buffer into current ring slot.
    // InputConsts1 = (crop_w, crop_h, full_src_tex_w, full_src_tex_h) per shader 146.
    Ls1ConstantBuffer cb{};
    cb.input_consts1[0] = in_w;
    cb.input_consts1[1] = in_h;
    cb.input_consts1[2] = inputs.color.width ? inputs.color.width : in_w;
    cb.input_consts1[3] = inputs.color.height ? inputs.color.height : in_h;
    cb.input_consts2[0] = 0u;
    cb.input_consts2[1] = 0u;
    cb.input_consts2[2] = hdr_ ? 1u : 0u;
    cb.input_consts2[3] = 0u;
    cb.output_consts[0] = out_w;
    cb.output_consts[1] = out_h;
    cb.output_consts[2] = 0u;
    cb.output_consts[3] = 0u;
    const VkDeviceSize cb_offset = VkDeviceSize(slot) * cb_stride_;
    std::memcpy(static_cast<uint8_t*>(cb_mapped_) + cb_offset, &cb, sizeof(cb));

    auto transition = [&](ImageSlot& img, VkImageLayout new_layout, VkAccessFlags dst_access) {
      VkImageMemoryBarrier b{};
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.srcAccessMask = (img.layout == VK_IMAGE_LAYOUT_GENERAL)
                            ? VK_ACCESS_SHADER_WRITE_BIT
                            : (img.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                   ? VK_ACCESS_SHADER_READ_BIT
                                   : 0u);
      b.dstAccessMask = dst_access;
      b.oldLayout = img.layout;
      b.newLayout = new_layout;
      b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = img.image;
      b.subresourceRange = util::InitializeSubresourceRange();
      dfn.vkCmdPipelineBarrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
      img.layout = new_layout;
    };

    auto dispatch_pass = [&](uint32_t pass_idx, VkImageView srv0, VkImageView srv1,
                             VkImageView uav0, uint32_t gx, uint32_t gy) {
      const PassPipeline& pass = passes_[pass_idx];
      const VkDescriptorSet set = pass.sets[slot];
      std::array<VkDescriptorBufferInfo, 2> buf_infos{};
      std::array<VkDescriptorImageInfo, 8> img_infos{};
      std::array<VkWriteDescriptorSet, 8> writes{};
      uint32_t buf_n = 0u;
      uint32_t img_n = 0u;
      uint32_t write_n = 0u;
      uint32_t srv_n = 0u;
      for (const ReflectedBinding& rb : pass.bindings) {
        VkWriteDescriptorSet& w = writes[write_n++];
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = rb.binding;
        w.descriptorCount = 1u;
        w.descriptorType = rb.type;
        if (rb.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
          VkDescriptorBufferInfo& bi = buf_infos[buf_n++];
          bi.buffer = cb_buffer_;
          bi.offset = cb_offset;
          bi.range = sizeof(Ls1ConstantBuffer);
          w.pBufferInfo = &bi;
        } else if (rb.type == VK_DESCRIPTOR_TYPE_SAMPLER) {
          VkDescriptorImageInfo& ii = img_infos[img_n++];
          ii.sampler = sampler_linear_;
          w.pImageInfo = &ii;
        } else if (rb.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
          VkDescriptorImageInfo& ii = img_infos[img_n++];
          ii.imageView = (srv_n == 0u) ? srv0 : srv1;
          ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          w.pImageInfo = &ii;
          ++srv_n;
        } else if (rb.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
          VkDescriptorImageInfo& ii = img_infos[img_n++];
          ii.imageView = uav0;
          ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
          w.pImageInfo = &ii;
        }
      }
      dfn.vkUpdateDescriptorSets(device, write_n, writes.data(), 0, nullptr);
      dfn.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
      dfn.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pass.pipeline_layout, 0, 1, &set, 0, nullptr);
      dfn.vkCmdDispatch(command_buffer, gx, gy, 1u);
    };

    const uint32_t in_gx = (in_w + 15u) / 16u;
    const uint32_t in_gy = (in_h + 15u) / 16u;
    const uint32_t out_gx = (out_w + 15u) / 16u;
    const uint32_t out_gy = (out_h + 15u) / 16u;

    if (active_perf_) {
      // 2-pass LS1_P: color -> effect_tex (exact 2x in_w x 2x in_h) -> blend -> output
      transition(imgs->effect_tex, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT);
      dispatch_pass(0u, inputs.color.view, VK_NULL_HANDLE, imgs->effect_tex.view, in_gx, in_gy);
      transition(imgs->effect_tex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT);
      dispatch_pass(1u, imgs->effect_tex.view, inputs.color.view, inputs.output.view, out_gx,
                    out_gy);
    } else {
      // 4-pass LS1 Quality: color -> feat0 -> feat1 -> effect_tex (exact 2x) -> output
      transition(imgs->feat0, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT);
      dispatch_pass(0u, inputs.color.view, VK_NULL_HANDLE, imgs->feat0.view, in_gx, in_gy);
      transition(imgs->feat0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
      transition(imgs->feat1, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT);
      dispatch_pass(1u, imgs->feat0.view, VK_NULL_HANDLE, imgs->feat1.view, in_gx, in_gy);
      transition(imgs->feat1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
      transition(imgs->effect_tex, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT);
      dispatch_pass(2u, imgs->feat1.view, VK_NULL_HANDLE, imgs->effect_tex.view, in_gx, in_gy);
      transition(imgs->effect_tex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT);
      dispatch_pass(3u, imgs->effect_tex.view, inputs.color.view, inputs.output.view, out_gx,
                    out_gy);
    }
    return true;
#else
    (void)command_buffer;
    (void)inputs;
    return false;
#endif
  }

  void Release() override {
#if REX_HAS_LSFG
    if (!device_) return;
    DestroyPipelines();
    DestroyImages();
    DestroyCommonResources();
#endif
  }

 private:
  struct ImageSlot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };

#if REX_HAS_LSFG
  struct PassPipeline {
    std::vector<ReflectedBinding> bindings;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kDescriptorRingSize> sets{};
  };

  void ProbeDll(bool force) {
    const std::filesystem::path dll = lossless_detail::FindLosslessDll();
    const std::string dll_str = dll.string();
    if (!force && dll_str == loaded_dll_path_) {
      return;
    }
    loaded_dll_path_ = dll_str;
    resources_.clear();
    has_quality_shaders_ = false;
    has_perf_shaders_ = false;
    info_.available = false;
    if (dll.empty()) {
      info_.unavailable_reason = "no Lossless.dll selected (choose it in Settings or Launcher)";
      return;
    }
    if (!device_) {
      info_.unavailable_reason = "no Vulkan device";
      return;
    }
    if (const std::string missing = lossless_detail::MissingLs1Feature(*device_);
        !missing.empty()) {
      info_.unavailable_reason = missing;
      return;
    }
    resources_ = lsfg::ReadRcdataResources(dll);
    const bool has_blend = resources_.count(kLs1BlendResourceId) != 0u;
    bool perf_ok = has_blend;
    for (uint32_t id = 141u; id <= 145u; ++id) {
      if (!resources_.count(id)) perf_ok = false;
    }
    bool qual_ok = has_blend;
    for (uint32_t id = 147u; id <= 161u; ++id) {
      if (!resources_.count(id)) qual_ok = false;
    }
    has_perf_shaders_ = perf_ok;
    has_quality_shaders_ = qual_ok;
    if (!has_perf_shaders_ && !has_quality_shaders_) {
      info_.unavailable_reason = "Lossless.dll lacks LS1 upscaler shaders";
      resources_.clear();
      return;
    }
    info_.available = true;
    info_.unavailable_reason.clear();
    REXLOG_INFO("LS1: loaded shaders from {} (quality={} perf={})", dll_str, has_quality_shaders_,
                has_perf_shaders_);
  }

  bool BuildPassPipeline(PassPipeline& out, uint32_t resource_id) {
    const auto it = resources_.find(resource_id);
    if (it == resources_.end()) return false;
    std::vector<uint8_t> spirv;
    try {
      spirv = lsfg::TranslateShader(it->second);
    } catch (const std::exception& ex) {
      REXLOG_ERROR("LS1: failed to translate shader {}: {}", resource_id, ex.what());
      return false;
    }
    if (!ReflectSpirvBindings(spirv, out.bindings)) {
      REXLOG_ERROR("LS1: failed to reflect SPIR-V bindings for shader {}", resource_id);
      return false;
    }
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();

    std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
    std::map<VkDescriptorType, uint32_t> type_counts;
    for (const ReflectedBinding& rb : out.bindings) {
      VkDescriptorSetLayoutBinding lb{};
      lb.binding = rb.binding;
      lb.descriptorType = rb.type;
      lb.descriptorCount = 1u;
      lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      layout_bindings.push_back(lb);
      type_counts[rb.type] += kDescriptorRingSize;
    }
    VkDescriptorSetLayoutCreateInfo dsl_info{};
    dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_info.bindingCount = uint32_t(layout_bindings.size());
    dsl_info.pBindings = layout_bindings.data();
    if (dfn.vkCreateDescriptorSetLayout(device, &dsl_info, nullptr, &out.set_layout) !=
        VK_SUCCESS) {
      return false;
    }
    VkPipelineLayoutCreateInfo pl_info{};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 1u;
    pl_info.pSetLayouts = &out.set_layout;
    if (dfn.vkCreatePipelineLayout(device, &pl_info, nullptr, &out.pipeline_layout) != VK_SUCCESS) {
      return false;
    }
    out.pipeline = util::CreateComputePipeline(
        device_, out.pipeline_layout, reinterpret_cast<const uint32_t*>(spirv.data()), spirv.size());
    if (out.pipeline == VK_NULL_HANDLE) {
      REXLOG_ERROR("LS1: failed to compile compute pipeline for shader {}", resource_id);
      return false;
    }
    std::vector<VkDescriptorPoolSize> pool_sizes;
    for (const auto& [type, cnt] : type_counts) {
      pool_sizes.push_back({type, cnt});
    }
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = kDescriptorRingSize;
    pool_info.poolSizeCount = uint32_t(pool_sizes.size());
    pool_info.pPoolSizes = pool_sizes.data();
    if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &out.pool) != VK_SUCCESS) {
      return false;
    }
    std::array<VkDescriptorSetLayout, kDescriptorRingSize> set_layouts{};
    set_layouts.fill(out.set_layout);
    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = out.pool;
    alloc_info.descriptorSetCount = kDescriptorRingSize;
    alloc_info.pSetLayouts = set_layouts.data();
    return dfn.vkAllocateDescriptorSets(device, &alloc_info, out.sets.data()) == VK_SUCCESS;
  }

  bool BuildPipelines(bool perf, uint32_t sharpness) {
    if (perf) {
      pass_count_ = 2u;
      if (!BuildPassPipeline(passes_[0], 141u + sharpness)) return false;
      if (!BuildPassPipeline(passes_[1], kLs1BlendResourceId)) return false;
    } else {
      pass_count_ = 4u;
      const uint32_t base = 147u + sharpness * 3u;
      if (!BuildPassPipeline(passes_[0], base)) return false;
      if (!BuildPassPipeline(passes_[1], base + 1u)) return false;
      if (!BuildPassPipeline(passes_[2], base + 2u)) return false;
      if (!BuildPassPipeline(passes_[3], kLs1BlendResourceId)) return false;
    }
    REXLOG_INFO("LS1: pipelines ready (perf={} sharpness={})", perf, sharpness);
    return true;
  }

  void DestroyPipelines() {
    if (!device_) return;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    for (PassPipeline& pass : passes_) {
      util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device, pass.pipeline);
      util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device, pass.pipeline_layout);
      util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device, pass.pool);
      util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, device, pass.set_layout);
      pass.sets.fill(VK_NULL_HANDLE);
      pass.bindings.clear();
    }
    pass_count_ = 0u;
    pipelines_ready_ = false;
  }

  bool EnsureCommonResources() {
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    if (sampler_linear_ == VK_NULL_HANDLE) {
      VkSamplerCreateInfo si{};
      si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
      si.magFilter = VK_FILTER_LINEAR;
      si.minFilter = VK_FILTER_LINEAR;
      si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      if (dfn.vkCreateSampler(device, &si, nullptr, &sampler_linear_) != VK_SUCCESS) {
        return false;
      }
    }
    if (cb_buffer_ == VK_NULL_HANDLE) {
      const VkDeviceSize align =
          std::max<VkDeviceSize>(device_->properties().minUniformBufferOffsetAlignment, 64u);
      cb_stride_ = (sizeof(Ls1ConstantBuffer) + align - 1u) & ~(align - 1u);
      const VkDeviceSize total_size = cb_stride_ * kDescriptorRingSize;
      if (!util::CreateDedicatedAllocationBuffer(
              device_, total_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
              util::MemoryPurpose::kUpload, cb_buffer_, cb_memory_)) {
        return false;
      }
      if (dfn.vkMapMemory(device, cb_memory_, 0, total_size, 0, &cb_mapped_) != VK_SUCCESS) {
        return false;
      }
    }
    return true;
  }

  void DestroyCommonResources() {
    if (!device_) return;
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    if (cb_mapped_ && cb_memory_ != VK_NULL_HANDLE) {
      dfn.vkUnmapMemory(device, cb_memory_);
      cb_mapped_ = nullptr;
    }
    util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, cb_buffer_);
    util::DestroyAndNullHandle(dfn.vkFreeMemory, device, cb_memory_);
    util::DestroyAndNullHandle(dfn.vkDestroySampler, device, sampler_linear_);
  }

  VkFormat ChooseEffectFormat() const {
    VkFormatProperties props{};
    device_->vulkan_instance()->functions().vkGetPhysicalDeviceFormatProperties(
        device_->physical_device(), VK_FORMAT_R8_SNORM, &props);
    constexpr VkFormatFeatureFlags kNeed =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((props.optimalTilingFeatures & kNeed) == kNeed) {
      return VK_FORMAT_R8_SNORM;
    }
    return VK_FORMAT_R16_SFLOAT;
  }

  bool CreateImageSlot(ImageSlot& slot, uint32_t w, uint32_t h, VkFormat format) {
    const VulkanDevice::Functions& dfn = device_->functions();
    const VkDevice device = device_->device();
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1u};
    ii.mipLevels = 1u;
    ii.arrayLayers = 1u;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!util::CreateDedicatedAllocationImage(device_, ii, util::MemoryPurpose::kDeviceLocal,
                                              slot.image, slot.memory)) {
      return false;
    }
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = slot.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = util::InitializeSubresourceRange();
    if (dfn.vkCreateImageView(device, &vi, nullptr, &slot.view) != VK_SUCCESS) {
      return false;
    }
    slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
  }

  struct SizeImages {
    ImageSlot effect_tex{};
    ImageSlot feat0{};
    ImageSlot feat1{};
  };

  SizeImages* EnsureSizeImages(uint32_t w, uint32_t h, bool perf) {
    const uint64_t key = (uint64_t(w) << 32u) | uint64_t(h);
    auto it = size_images_.find(key);
    if (it != size_images_.end()) {
      return &it->second;
    }
    SizeImages imgs{};
    const VkFormat effect_fmt = ChooseEffectFormat();
    if (!CreateImageSlot(imgs.effect_tex, w * 2u, h * 2u, effect_fmt)) {
      return nullptr;
    }
    if (!perf) {
      if (!CreateImageSlot(imgs.feat0, w, h, VK_FORMAT_R8G8B8A8_UNORM) ||
          !CreateImageSlot(imgs.feat1, w, h, VK_FORMAT_R8G8B8A8_UNORM)) {
        DestroySlot(imgs.effect_tex);
        DestroySlot(imgs.feat0);
        DestroySlot(imgs.feat1);
        return nullptr;
      }
    }
    auto [inserted, _] = size_images_.emplace(key, imgs);
    REXLOG_INFO("LS1: allocated exact {}x{} -> {}x{} intermediates (perf={})", w, h, w * 2u, h * 2u,
                perf);
    return &inserted->second;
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
    for (auto& [key, imgs] : size_images_) {
      DestroySlot(imgs.effect_tex);
      DestroySlot(imgs.feat0);
      DestroySlot(imgs.feat1);
    }
    size_images_.clear();
  }

  std::string loaded_dll_path_;
  std::map<uint32_t, std::vector<uint8_t>> resources_;
  bool has_quality_shaders_ = false;
  bool has_perf_shaders_ = false;
  bool pipelines_ready_ = false;
  bool active_perf_ = false;
  bool images_perf_ = false;
  bool hdr_ = false;
  uint32_t active_sharpness_ = 0u;
  uint32_t pass_count_ = 0u;
  uint32_t ring_index_ = 0u;
  VkSampler sampler_linear_ = VK_NULL_HANDLE;
  VkBuffer cb_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory cb_memory_ = VK_NULL_HANDLE;
  void* cb_mapped_ = nullptr;
  VkDeviceSize cb_stride_ = 64u;
  std::array<PassPipeline, kMaxLs1Passes> passes_{};
  std::unordered_map<uint64_t, SizeImages> size_images_;
#endif
  [[maybe_unused]] const VulkanDevice* device_ = nullptr;
  UpscalerInfo info_;
};

}  // namespace

std::unique_ptr<VulkanUpscaler> CreateVulkanLs1Upscaler(const VulkanDevice* device) {
  return std::make_unique<VulkanLs1Upscaler>(device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
