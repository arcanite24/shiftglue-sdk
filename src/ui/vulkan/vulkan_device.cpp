/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2025 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <cstring>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <rex/assert.h>
#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/platform.h>
#include <rex/string.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/upscaler.h>

REXCVAR_DEFINE_BOOL(vulkan_diagnostic_checkpoints, false, "UI/Vulkan",
                    "Diagnostics: on NVIDIA, mark draws, copies, texture loads and executor "
                    "passes with VK_NV_device_diagnostic_checkpoints and log the last ones the "
                    "GPU reached if the device is lost")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_pipeline_statistics, false, "UI/Vulkan",
                    "Diagnostics: log the driver's statistics (instructions, registers, "
                    "spills) for every graphics pipeline, where the driver reports them "
                    "through VK_KHR_pipeline_executable_properties")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_image_compression_report, false, "UI/Vulkan",
                    "Diagnostics: log once per kind of texture and render target whether the "
                    "driver compresses it (VK_EXT_image_compression_control, Arm AFBC)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_fragment_shading_rate, true, "UI/Vulkan",
                    "Enable VK_KHR_fragment_shading_rate where the device has it, so chosen "
                    "passes may be shaded once per 2x2 pixels (fh1_coarse_shading)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_require_fragment_stores_and_atomics, true, "UI/Vulkan",
                    "Deprecated and ignored for parity; fragmentStoresAndAtomics is always "
                    "required for Vulkan GPU emulation")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
// Experimental, opt-in: Mali (G710 and others) doesn't expose
// vertexPipelineStoresAndAtomics. With this false the device is accepted
// without it and vertex shader memory export is skipped (pixel shader memory
// export still works), logged once per shader. Skipping drops guest memory
// writes, so results may differ from parity even when the title runs.
REXCVAR_DEFINE_BOOL(vulkan_require_vertex_pipeline_stores_and_atomics, true, "UI/Vulkan",
                    "Require vertexPipelineStoresAndAtomics for Vulkan GPU emulation (experimental: "
                    "false allows devices without it, skipping vertex shader memory export and "
                    "its guest memory writes)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
// Apple Silicon / MoltenVK does not expose geometryShader or fillModeNonSolid,
// and many mobile drivers (Mali, older Adreno, the emulator over MoltenVK)
// lack one or both; default both to false there so the device can still be
// selected and the vertex-shader expansion paths are used.
REXCVAR_DEFINE_BOOL(vulkan_require_geometry_shader, !REX_PLATFORM_MAC && !REX_PLATFORM_ANDROID, "UI/Vulkan",
                    "Require geometryShader support for Vulkan GPU emulation (disable to allow "
                    "fallback primitive emulation paths)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_BOOL(vulkan_require_fill_mode_non_solid,
                    !REX_PLATFORM_MAC && !REX_PLATFORM_ANDROID, "UI/Vulkan",
                    "Require fillModeNonSolid support for Vulkan GPU emulation (disable to "
                    "allow fallback to solid fill for line/point polygon modes)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

REXCVAR_DEFINE_BOOL(vulkan_debug_object_names, !REX_PLATFORM_ANDROID, "UI/Vulkan",
                    "Name Vulkan objects for capture tools (VK_EXT_debug_utils). Off on "
                    "Android: the emulator's Mesa-based driver crashes naming objects its "
                    "gfxstream layer does not back with Mesa objects")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_INT32(vulkan_max_api_version_minor, 0, "UI/Vulkan",
                     "Diagnostics: treat the device as Vulkan 1.<n> at most (1 or 2; 0 = no cap), "
                     "so the 1.1 and 1.2 setup paths can be tested on a newer driver (#618)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vulkan_capability_report, REX_PLATFORM_ANDROID, "UI/Vulkan",
                    "Log one VULKAN_CAPABILITY_REPORT line per device: the features, "
                    "extensions, limits, memory heaps and render-target formats the renderer "
                    "reads or assumes (AP-2.0)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

namespace rex {
namespace ui {
namespace vulkan {

namespace {

// AP-2.0: everything the renderer reads or assumes about a device, in one log
// line, so a report from any device answers what it lacks before a
// fallback is chosen. Logged before the device is accepted or rejected.
void LogCapabilityReport(const VulkanInstance* vulkan_instance, VkPhysicalDevice physical_device,
                         const VkPhysicalDeviceProperties& properties,
                         const VkPhysicalDeviceFeatures& features) {
  const VulkanInstance::Functions& ifn = vulkan_instance->functions();
  std::string report = "{";
  auto add = [&](std::string_view key, const std::string& value) {
    if (report.size() > 1) {
      report += ",";
    }
    report += fmt::format("\"{}\":{}", key, value);
  };
  auto quoted = [](std::string_view value) {
    std::string out = "\"";
    for (char c : value) {
      if (c == '"' || c == '\\') {
        out += '\\';
      }
      out += c;
    }
    return out + "\"";
  };
  add("device", quoted(properties.deviceName));
  add("vendor_id", fmt::format("{}", properties.vendorID));
  add("device_id", fmt::format("{}", properties.deviceID));
  add("api_version", quoted(fmt::format("{}.{}.{}", VK_API_VERSION_MAJOR(properties.apiVersion),
                                        VK_API_VERSION_MINOR(properties.apiVersion),
                                        VK_API_VERSION_PATCH(properties.apiVersion))));
  add("driver_version", fmt::format("{}", properties.driverVersion));

  std::string feature_list = "{";
#define REX_REPORT_FEATURE(name) \
  feature_list += fmt::format("{}\"" #name "\":{}", feature_list.size() > 1 ? "," : "", \
                              features.name ? "true" : "false");
  REX_REPORT_FEATURE(independentBlend)
  REX_REPORT_FEATURE(geometryShader)
  REX_REPORT_FEATURE(fillModeNonSolid)
  REX_REPORT_FEATURE(sampleRateShading)
  REX_REPORT_FEATURE(fragmentStoresAndAtomics)
  REX_REPORT_FEATURE(vertexPipelineStoresAndAtomics)
  REX_REPORT_FEATURE(sparseBinding)
  REX_REPORT_FEATURE(sparseResidencyBuffer)
  REX_REPORT_FEATURE(sparseResidencyImage2D)
  REX_REPORT_FEATURE(textureCompressionBC)
  REX_REPORT_FEATURE(textureCompressionETC2)
  REX_REPORT_FEATURE(textureCompressionASTC_LDR)
  REX_REPORT_FEATURE(shaderStorageImageMultisample)
  REX_REPORT_FEATURE(shaderClipDistance)
  REX_REPORT_FEATURE(depthClamp)
  REX_REPORT_FEATURE(depthBiasClamp)
  REX_REPORT_FEATURE(samplerAnisotropy)
  REX_REPORT_FEATURE(fullDrawIndexUint32)
  REX_REPORT_FEATURE(imageCubeArray)
  REX_REPORT_FEATURE(shaderInt64)
  REX_REPORT_FEATURE(shaderFloat64)
#undef REX_REPORT_FEATURE
  add("features", feature_list + "}");

  const VkPhysicalDeviceLimits& limits = properties.limits;
  add("limits",
      fmt::format("{{\"maxStorageBufferRange\":{},\"maxPushConstantsSize\":{},"
                  "\"maxPerStageDescriptorSampledImages\":{},"
                  "\"maxPerStageDescriptorStorageBuffers\":{},\"maxImageDimension2D\":{},"
                  "\"maxColorAttachments\":{},\"framebufferColorSampleCounts\":{},"
                  "\"sampledImageIntegerSampleCounts\":{},\"minStorageBufferOffsetAlignment\":{},"
                  "\"maxComputeSharedMemorySize\":{},\"timestampPeriod\":{}}}",
                  limits.maxStorageBufferRange, limits.maxPushConstantsSize,
                  limits.maxPerStageDescriptorSampledImages,
                  limits.maxPerStageDescriptorStorageBuffers, limits.maxImageDimension2D,
                  limits.maxColorAttachments, uint32_t(limits.framebufferColorSampleCounts),
                  uint32_t(limits.sampledImageIntegerSampleCounts),
                  limits.minStorageBufferOffsetAlignment, limits.maxComputeSharedMemorySize,
                  limits.timestampPeriod));

  uint32_t extension_count = 0;
  ifn.vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &extension_count, nullptr);
  std::vector<VkExtensionProperties> extensions(extension_count);
  if (extension_count) {
    ifn.vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &extension_count,
                                             extensions.data());
  }
  std::string extension_list = "[";
  for (uint32_t i = 0; i < extension_count; ++i) {
    extension_list += (i ? "," : "") + quoted(extensions[i].extensionName);
  }
  add("extensions", extension_list + "]");

  VkPhysicalDeviceMemoryProperties memory = {};
  ifn.vkGetPhysicalDeviceMemoryProperties(physical_device, &memory);
  std::string heap_list = "[";
  for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
    heap_list += fmt::format("{}{{\"bytes\":{},\"device_local\":{}}}", i ? "," : "",
                             memory.memoryHeaps[i].size,
                             (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                                 ? "true"
                                 : "false");
  }
  add("memory_heaps", heap_list + "]");

  // The render-target, depth and storage formats render_target_cache.cpp and
  // the executor use, with their optimal-tiling features (hex VkFormatFeatureFlags).
  static constexpr std::pair<VkFormat, const char*> kFormats[] = {
      {VK_FORMAT_R8G8B8A8_UNORM, "R8G8B8A8_UNORM"},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, "A2B10G10R10_UNORM"},
      {VK_FORMAT_R16G16B16A16_SNORM, "R16G16B16A16_SNORM"},
      {VK_FORMAT_R16G16B16A16_UNORM, "R16G16B16A16_UNORM"},
      {VK_FORMAT_R16G16B16A16_SFLOAT, "R16G16B16A16_SFLOAT"},
      {VK_FORMAT_R16G16_SNORM, "R16G16_SNORM"},
      {VK_FORMAT_R16G16_SFLOAT, "R16G16_SFLOAT"},
      {VK_FORMAT_R16G16_UINT, "R16G16_UINT"},
      {VK_FORMAT_R16G16B16A16_UINT, "R16G16B16A16_UINT"},
      {VK_FORMAT_R32_SFLOAT, "R32_SFLOAT"},
      {VK_FORMAT_R32G32_SFLOAT, "R32G32_SFLOAT"},
      {VK_FORMAT_R32_UINT, "R32_UINT"},
      {VK_FORMAT_R32G32_UINT, "R32G32_UINT"},
      {VK_FORMAT_B10G11R11_UFLOAT_PACK32, "B10G11R11_UFLOAT"},
      {VK_FORMAT_D24_UNORM_S8_UINT, "D24_UNORM_S8_UINT"},
      {VK_FORMAT_D32_SFLOAT_S8_UINT, "D32_SFLOAT_S8_UINT"},
      {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, "BC1_RGBA_UNORM"},
      {VK_FORMAT_BC3_UNORM_BLOCK, "BC3_UNORM"},
      {VK_FORMAT_BC5_UNORM_BLOCK, "BC5_UNORM"},
      {VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, "ETC2_R8G8B8A8_UNORM"},
      {VK_FORMAT_ASTC_4x4_UNORM_BLOCK, "ASTC_4x4_UNORM"},
  };
  std::string format_list = "{";
  for (const auto& [format, name] : kFormats) {
    VkFormatProperties format_properties = {};
    ifn.vkGetPhysicalDeviceFormatProperties(physical_device, format, &format_properties);
    format_list += fmt::format("{}\"{}\":\"{:X}\"", format_list.size() > 1 ? "," : "", name,
                               uint32_t(format_properties.optimalTilingFeatures));
  }
  add("formats", format_list + "}");

  // What this device lacks that the renderer would use, and what it does
  // instead: the reference device's first log answers AP-2.3 and AP-2.4.
  const auto format_features = [&](VkFormat format) {
    VkFormatProperties format_properties = {};
    ifn.vkGetPhysicalDeviceFormatProperties(physical_device, format, &format_properties);
    return format_properties.optimalTilingFeatures;
  };
  constexpr VkFormatFeatureFlags kDepth =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
  constexpr VkFormatFeatureFlags kGuestOutput =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
      VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
  std::string missing_list = "[";
  const auto missing = [&](const char* what, const char* instead) {
    missing_list += fmt::format("{}{{\"what\":{},\"instead\":{}}}",
                                missing_list.size() > 1 ? "," : "", quoted(what),
                                quoted(instead));
  };
  const bool depth24 = (format_features(VK_FORMAT_D24_UNORM_S8_UINT) & kDepth) == kDepth;
  const bool depth32 = (format_features(VK_FORMAT_D32_SFLOAT_S8_UINT) & kDepth) == kDepth;
  if (!depth24 && !depth32) {
    missing("D24_UNORM_S8_UINT and D32_SFLOAT_S8_UINT", "nothing: no depth buffer, unsupported");
  } else if (!depth24) {
    missing("D24_UNORM_S8_UINT", "24-bit depth kept in D32_SFLOAT_S8_UINT");
  }
  if ((format_features(VK_FORMAT_A2B10G10R10_UNORM_PACK32) & kGuestOutput) != kGuestOutput) {
    missing("A2B10G10R10_UNORM sampled, color and storage",
            "nothing: the guest output image cannot be created, unsupported");
  }
  if (!features.textureCompressionBC) {
    missing("textureCompressionBC", "BC textures decoded to RGBA8 on the GPU, 4 to 8 times the memory");
  }
  if (!features.geometryShader) {
    missing("geometryShader", "rectangle and point lists expanded in the vertex shader");
  }
  if (!features.sparseBinding) {
    missing("sparseBinding", "shared memory as one 512 MB allocation; resolution scale 1x only");
  }
  if (!features.shaderStorageImageMultisample) {
    missing("shaderStorageImageMultisample",
            "nothing checks it yet: a candidate for wrong multisampled surfaces");
  }
  add("missing", missing_list + "]");
  REXLOG_INFO("VULKAN_CAPABILITY_REPORT {}}}", report);
}

}  // namespace

template <typename Structure, VkStructureType StructureType>
struct VulkanFeatures {
  Structure supported = {StructureType};
  Structure enabled = {StructureType};

  void Link(VkPhysicalDeviceFeatures2& supported_features_2,
            VkDeviceCreateInfo& device_create_info) {
    supported.pNext = supported_features_2.pNext;
    supported_features_2.pNext = &supported;
    enabled.pNext = const_cast<void*>(device_create_info.pNext);
    device_create_info.pNext = &enabled;
  }
};

std::unique_ptr<VulkanDevice> VulkanDevice::CreateIfSupported(
    const VulkanInstance* const vulkan_instance, const VkPhysicalDevice physical_device,
    const bool with_gpu_emulation, const bool with_swapchain) {
  assert_not_null(vulkan_instance);
  assert_not_null(physical_device);

  const VulkanInstance::Functions& ifn = vulkan_instance->functions();

  // Get supported Vulkan 1.0 properties and features.

  VkPhysicalDeviceProperties properties = {};
  ifn.vkGetPhysicalDeviceProperties(physical_device, &properties);

  const uint32_t unclamped_api_version = properties.apiVersion;
  if (const int32_t max_minor = REXCVAR_GET(vulkan_max_api_version_minor);
      max_minor > 0 && VK_API_VERSION_MINOR(properties.apiVersion) > uint32_t(max_minor)) {
    properties.apiVersion = VK_MAKE_API_VERSION(0, 1, uint32_t(max_minor), 0);
  }
  if (vulkan_instance->api_version() < VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    // From the VkApplicationInfo specification:
    //
    // "The Khronos validation layers will treat apiVersion as the highest API
    // version the application targets, and will validate API usage against the
    // minimum of that version and the implementation version (instance or
    // device, depending on context). If an application tries to use
    // functionality from a greater version than this, a validation error will
    // be triggered."
    //
    // "Vulkan 1.0 implementations were required to return
    // VK_ERROR_INCOMPATIBLE_DRIVER if apiVersion was larger than 1.0."
    properties.apiVersion =
        VK_MAKE_API_VERSION(0, 1, 0, VK_API_VERSION_PATCH(properties.apiVersion));
  }

  VkPhysicalDeviceFeatures supported_features = {};
  ifn.vkGetPhysicalDeviceFeatures(physical_device, &supported_features);

  if (REXCVAR_GET(vulkan_capability_report)) {
    LogCapabilityReport(vulkan_instance, physical_device, properties, supported_features);
  }

  if (with_gpu_emulation) {
    if (!supported_features.independentBlend) {
      // Not trivial to work around:
      // - Affects not only the blend equation, but also the color write mask.
      // - Can't reuse the blend state of the first attachment for all because
      //   some attachments may have a format that doesn't support blending.
      // - Not possible to split the draw into per-attachment draws because of
      //   depth / stencil.
      // Not supported only on the proprietary driver for the Qualcomm
      // Adreno 4xx, where the driver is largely experimental and doesn't expose
      // a lot of the functionality available in the hardware.
      REXLOG_WARN(
          "Vulkan device '{}' doesn't support the independentBlend feature "
          "required for GPU emulation",
          properties.deviceName);
      return nullptr;
    }
    if (!supported_features.fragmentStoresAndAtomics) {
      REXLOG_WARN(
          "Vulkan device '{}' doesn't support fragmentStoresAndAtomics, which "
          "is required for Vulkan GPU emulation parity",
          properties.deviceName);
      return nullptr;
    }
    if (!supported_features.vertexPipelineStoresAndAtomics) {
      if (REXCVAR_GET(vulkan_require_vertex_pipeline_stores_and_atomics)) {
        REXLOG_WARN(
            "Vulkan device '{}' doesn't support vertexPipelineStoresAndAtomics, but "
            "vulkan_require_vertex_pipeline_stores_and_atomics=true",
            properties.deviceName);
        return nullptr;
      }
      REXLOG_WARN(
          "Vulkan device '{}' doesn't support vertexPipelineStoresAndAtomics; "
          "experimental: vertex shader memory export will be skipped "
          "(vulkan_require_vertex_pipeline_stores_and_atomics=false)",
          properties.deviceName);
    }
    if (REXCVAR_GET(vulkan_require_geometry_shader) && !supported_features.geometryShader) {
      REXLOG_WARN(
          "Vulkan device '{}' doesn't support geometryShader, but "
          "vulkan_require_geometry_shader=true",
          properties.deviceName);
      return nullptr;
    }
    if (REXCVAR_GET(vulkan_require_fill_mode_non_solid) && !supported_features.fillModeNonSolid) {
      REXLOG_WARN(
          "Vulkan device '{}' doesn't support fillModeNonSolid, but "
          "vulkan_require_fill_mode_non_solid=true",
          properties.deviceName);
      return nullptr;
    }
  }

  // Enable needed extensions.

  std::unique_ptr<VulkanDevice> device(new VulkanDevice(vulkan_instance, physical_device));
  device->object_names_enabled_ = vulkan_instance->extensions().ext_EXT_debug_utils &&
                                  REXCVAR_GET(vulkan_debug_object_names);

  const bool get_physical_device_properties2_supported =
      vulkan_instance->extensions().ext_1_1_KHR_get_physical_device_properties2;

  // Name pointers from `requested_extensions` will be used in the enabled
  // extensions vector.
  std::unordered_map<std::string, bool*> requested_extensions;

  const auto request_promoted_extension = [&](const char* const name, uint32_t const major,
                                              uint32_t const minor, bool* const supported_ptr) {
    assert_not_null(supported_ptr);
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, major, minor, 0)) {
      *supported_ptr = true;
    } else {
      requested_extensions.emplace(name, supported_ptr);
    }
  };

#define XE_UI_VULKAN_STRUCT_EXTENSION(name) \
  requested_extensions.emplace("VK_" #name, &device->extensions_.ext_##name);
#define XE_UI_VULKAN_LOCAL_EXTENSION(name) requested_extensions.emplace("VK_" #name, &ext_##name);
#define XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(name, major, minor) \
  request_promoted_extension("VK_" #name, major, minor,            \
                             &device->extensions_.ext_##major##_##minor##_##name);
#define XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(name, major, minor) \
  request_promoted_extension("VK_" #name, major, minor, &ext_##major##_##minor##_##name);

  bool ext_KHR_portability_subset = false;
  bool ext_1_2_KHR_driver_properties = false;
  if (get_physical_device_properties2_supported) {
    // #164. Must be enabled according to the specification if the physical
    // device is a portability subset one.
    XE_UI_VULKAN_LOCAL_EXTENSION(KHR_portability_subset)
    // #197
    XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_driver_properties, 1, 2)
  }

  // Used by the Vulkan Memory Allocator and potentially by Xenia.
  // #128.
  XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_dedicated_allocation, 1, 1)
  // #147. Also must be enabled for VK_KHR_dedicated_allocation and
  // VK_KHR_sampler_ycbcr_conversion.
  XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_get_memory_requirements2, 1, 1)
  // #158. Also must be enabled for VK_KHR_sampler_ycbcr_conversion.
  XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_bind_memory2, 1, 1)
  if (get_physical_device_properties2_supported) {
    // #238.
    XE_UI_VULKAN_STRUCT_EXTENSION(EXT_memory_budget)
  }
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    // #414.
    XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_maintenance4, 1, 3)
    // #55.
    XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_dynamic_rendering, 1, 3)
  }

  if (with_swapchain) {
    // #2.
    XE_UI_VULKAN_STRUCT_EXTENSION(KHR_swapchain)
    // #93, for Android presentation timing when VK_KHR_present_wait is absent.
    XE_UI_VULKAN_STRUCT_EXTENSION(GOOGLE_display_timing)
    if (get_physical_device_properties2_supported) {
      // #295 and #249, for presentation pacing (vulkan_present_wait).
      XE_UI_VULKAN_STRUCT_EXTENSION(KHR_present_id)
      XE_UI_VULKAN_STRUCT_EXTENSION(KHR_present_wait)
    }
    // #106, for HDR10 output (present_hdr).
    XE_UI_VULKAN_STRUCT_EXTENSION(EXT_hdr_metadata)
    // #506, NVIDIA Reflex (present_reflex): needs present ids and the 1.2
    // timeline semaphores its sleep signals.
    if (get_physical_device_properties2_supported &&
        properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
      XE_UI_VULKAN_STRUCT_EXTENSION(NV_low_latency2)
    }
  }

  bool ext_1_2_KHR_sampler_mirror_clamp_to_edge = false;
  bool ext_1_1_KHR_maintenance1 = false;
  bool ext_1_2_KHR_shader_float_controls = false;
  bool ext_EXT_fragment_shader_interlock = false;
  bool ext_1_3_EXT_shader_demote_to_helper_invocation = false;
  bool ext_EXT_non_seamless_cube_map = false;
  bool ext_EXT_mutable_descriptor_type = false;
  bool ext_KHR_global_priority = false;
  bool ext_EXT_global_priority = false;
  bool ext_EXT_global_priority_query = false;
  if (with_gpu_emulation) {
    // Request KHR/EXT global priority so the graphics/compute queue can ask
    // WDDM for HIGH priority against background GPU compute workloads.
    if (get_physical_device_properties2_supported) {
      XE_UI_VULKAN_LOCAL_EXTENSION(KHR_global_priority)
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_global_priority)
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_global_priority_query)
    }
    // #15.
    XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_sampler_mirror_clamp_to_edge, 1, 2)
    // #70. Must be enabled for VK_KHR_sampler_ycbcr_conversion.
    XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_maintenance1, 1, 1)
    // #81.
    XE_UI_VULKAN_STRUCT_EXTENSION(KHR_push_descriptor)
    // #141.
    XE_UI_VULKAN_STRUCT_EXTENSION(EXT_shader_stencil_export)
    // #148.
    XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_image_format_list, 1, 2)
    if (get_physical_device_properties2_supported) {
      // #157.
      XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_sampler_ycbcr_conversion, 1, 1)
      // #198. Also must be enabled for VK_KHR_spirv_1_4.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_shader_float_controls, 1, 2)
      // #252.
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_fragment_shader_interlock)
      // #277.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(EXT_shader_demote_to_helper_invocation, 1, 3)
      // #423.
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_non_seamless_cube_map)
      // Required by Intel XeSS Vulkan backend when supported.
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_mutable_descriptor_type)
      // Required for non-black YCbCr border color parity with D3D12.
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_custom_border_color)
      // Required for true null descriptors in bindless texture bindings.
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_robustness2)
    }
    if (get_physical_device_properties2_supported && REXCVAR_GET(vulkan_pipeline_statistics)) {
      // #270.
      XE_UI_VULKAN_STRUCT_EXTENSION(KHR_pipeline_executable_properties)
    }
    if (get_physical_device_properties2_supported &&
        REXCVAR_GET(vulkan_image_compression_report)) {
      // #339.
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_image_compression_control)
    }
    if (REXCVAR_GET(vulkan_diagnostic_checkpoints)) {
      // #207.
      XE_UI_VULKAN_STRUCT_EXTENSION(NV_device_diagnostic_checkpoints)
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
      // #237.
      XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_spirv_1_4, 1, 2)
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0) &&
        REXCVAR_GET(vulkan_fragment_shading_rate)) {
      // #227, for coarse shading of chosen passes (needs
      // VK_KHR_create_renderpass2, core in 1.2).
      XE_UI_VULKAN_STRUCT_EXTENSION(KHR_fragment_shading_rate)
    }
#if defined(VK_KHR_external_memory_fd)
    XE_UI_VULKAN_STRUCT_EXTENSION(KHR_external_memory_fd)
#endif
#if defined(VK_KHR_external_semaphore_fd)
    XE_UI_VULKAN_STRUCT_EXTENSION(KHR_external_semaphore_fd)
#endif
#if defined(VK_ANDROID_external_memory_android_hardware_buffer)
    XE_UI_VULKAN_STRUCT_EXTENSION(ANDROID_external_memory_android_hardware_buffer)
#endif
    requested_extensions.emplace("VK_QCOM_tile_memory_heap",
                                 &device->extensions_.ext_QCOM_tile_memory_heap);
    requested_extensions.emplace("VK_QCOM_image_processing",
                                 &device->extensions_.ext_QCOM_image_processing);
  }

#undef XE_UI_VULKAN_STRUCT_EXTENSION
#undef XE_UI_VULKAN_LOCAL_EXTENSION
#undef XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION
#undef XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION

  // Upscaler providers' extensions (DLSS's NGX on NVIDIA), enabled when
  // supported.
  std::deque<bool> upscaler_extensions_enabled;
  for (const char* name : GetVulkanUpscalerDeviceExtensions(vulkan_instance->instance(),
                                                            physical_device,
                                                            properties.vendorID)) {
    upscaler_extensions_enabled.push_back(false);
    requested_extensions.emplace(name, &upscaler_extensions_enabled.back());
  }

  std::vector<const char*> enabled_extensions;
  {
    uint32_t supported_extension_count = 0;
    const VkResult get_supported_extension_count_result = ifn.vkEnumerateDeviceExtensionProperties(
        physical_device, nullptr, &supported_extension_count, nullptr);
    if (get_supported_extension_count_result != VK_SUCCESS &&
        get_supported_extension_count_result != VK_INCOMPLETE) {
      REXLOG_WARN("Failed to get the Vulkan device '{}' extension count", properties.deviceName);
      return nullptr;
    }
    if (supported_extension_count) {
      std::vector<VkExtensionProperties> supported_extensions(supported_extension_count);
      if (ifn.vkEnumerateDeviceExtensionProperties(physical_device, nullptr,
                                                   &supported_extension_count,
                                                   supported_extensions.data()) != VK_SUCCESS) {
        REXLOG_WARN("Failed to get the Vulkan device '{}' extensions", properties.deviceName);
        return nullptr;
      }
      assert_true(supported_extension_count == supported_extensions.size());
      for (const VkExtensionProperties& supported_extension : supported_extensions) {
        const auto requested_extension_it =
            requested_extensions.find(supported_extension.extensionName);
        if (requested_extension_it == requested_extensions.cend()) {
          continue;
        }
        assert_not_null(requested_extension_it->second);
        if (!*requested_extension_it->second) {
          enabled_extensions.emplace_back(requested_extension_it->first.c_str());
          *requested_extension_it->second = true;
        }
      }
    }
  }

  if (with_swapchain && !device->extensions_.ext_KHR_swapchain) {
    REXLOG_WARN("Vulkan device '{}' doesn't support swapchains", properties.deviceName);
    return nullptr;
  }

  VkDeviceCreateInfo device_create_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};

  device_create_info.enabledExtensionCount = uint32_t(enabled_extensions.size());
  device_create_info.ppEnabledExtensionNames = enabled_extensions.data();

  // Get supported Vulkan 1.1+ and extension properties and features.
  //
  // The property and feature structures are initialized to zero or to the
  // minimum / maximum requirements for the simplicity of handling unavailable
  // VK_KHR_get_physical_device_properties2.

  VkPhysicalDeviceProperties2 properties_2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};

  VkPhysicalDeviceFeatures2 supported_features_2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};

  VulkanFeatures<VkPhysicalDeviceVulkan11Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES>
      features_1_1;
  VulkanFeatures<VkPhysicalDeviceVulkan12Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES>
      features_1_2;
  VulkanFeatures<VkPhysicalDeviceVulkan13Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES>
      features_1_3;
  VulkanFeatures<VkPhysicalDevicePortabilitySubsetFeaturesKHR,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR>
      features_KHR_portability_subset;
  VkPhysicalDeviceVulkan12Properties properties_1_2 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
  VkPhysicalDeviceDriverPropertiesKHR properties_1_2_KHR_driver_properties = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceFloatControlsProperties properties_1_2_KHR_shader_float_controls = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
  VkPhysicalDeviceSubgroupProperties properties_1_1_subgroup = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceMaintenance3Properties properties_1_1_maintenance3 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
  VulkanFeatures<VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT>
      features_EXT_fragment_shader_interlock;
  VulkanFeatures<VkPhysicalDeviceDynamicRenderingFeaturesKHR,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR>
      features_1_3_KHR_dynamic_rendering;
  VulkanFeatures<VkPhysicalDeviceShaderDemoteToHelperInvocationFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES_EXT>
      features_1_3_EXT_shader_demote_to_helper_invocation;
  VulkanFeatures<VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT>
      features_EXT_non_seamless_cube_map;
  VulkanFeatures<VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT>
      features_EXT_mutable_descriptor_type;
  VulkanFeatures<VkPhysicalDeviceCustomBorderColorFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT>
      features_EXT_custom_border_color;
  VkPhysicalDeviceCustomBorderColorPropertiesEXT properties_EXT_custom_border_color = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT};
  VulkanFeatures<VkPhysicalDeviceRobustness2FeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT>
      features_EXT_robustness2;
  VulkanFeatures<VkPhysicalDevicePresentIdFeaturesKHR,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR>
      features_KHR_present_id;
  VulkanFeatures<VkPhysicalDevicePresentWaitFeaturesKHR,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR>
      features_KHR_present_wait;
  VulkanFeatures<VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR>
      features_KHR_pipeline_executable_properties;
  VulkanFeatures<VkPhysicalDeviceFragmentShadingRateFeaturesKHR,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR>
      features_KHR_fragment_shading_rate;
  VulkanFeatures<VkPhysicalDeviceImageCompressionControlFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT>
      features_EXT_image_compression_control;

  if (get_physical_device_properties2_supported) {
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
      features_1_1.Link(supported_features_2, device_create_info);
      features_1_2.Link(supported_features_2, device_create_info);
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
      features_1_3.Link(supported_features_2, device_create_info);
    } else {
      // Requested once, above, into the device's extension set (a second
      // request under the same name was dropped, so 1.1 and 1.2 drivers that
      // expose the extension never had the feature enabled).
      if (device->extensions_.ext_1_3_KHR_dynamic_rendering) {
        features_1_3_KHR_dynamic_rendering.Link(supported_features_2, device_create_info);
      }
      if (ext_1_3_EXT_shader_demote_to_helper_invocation) {
        features_1_3_EXT_shader_demote_to_helper_invocation.Link(supported_features_2,
                                                                 device_create_info);
      }
    }
    if (ext_KHR_portability_subset) {
      features_KHR_portability_subset.Link(supported_features_2, device_create_info);
    }
    if (ext_1_2_KHR_driver_properties) {
      properties_1_2_KHR_driver_properties.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_2_KHR_driver_properties;
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
      properties_1_2.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_2;
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
      properties_1_1_subgroup.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_1_subgroup;
      properties_1_1_maintenance3.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_1_maintenance3;
    }
    if (ext_1_2_KHR_shader_float_controls) {
      properties_1_2_KHR_shader_float_controls.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_2_KHR_shader_float_controls;
    }
    if (ext_EXT_fragment_shader_interlock) {
      features_EXT_fragment_shader_interlock.Link(supported_features_2, device_create_info);
    }
    if (ext_EXT_non_seamless_cube_map) {
      features_EXT_non_seamless_cube_map.Link(supported_features_2, device_create_info);
    }
    if (ext_EXT_mutable_descriptor_type) {
      features_EXT_mutable_descriptor_type.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_EXT_custom_border_color) {
      features_EXT_custom_border_color.Link(supported_features_2, device_create_info);
      properties_EXT_custom_border_color.pNext = properties_2.pNext;
      properties_2.pNext = &properties_EXT_custom_border_color;
    }
    if (device->extensions_.ext_EXT_robustness2) {
      features_EXT_robustness2.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_KHR_present_id) {
      features_KHR_present_id.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_KHR_present_wait) {
      features_KHR_present_wait.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_KHR_pipeline_executable_properties) {
      features_KHR_pipeline_executable_properties.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_KHR_fragment_shading_rate) {
      features_KHR_fragment_shading_rate.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_EXT_image_compression_control) {
      features_EXT_image_compression_control.Link(supported_features_2, device_create_info);
    }
    ifn.vkGetPhysicalDeviceProperties2(physical_device, &properties_2);
    ifn.vkGetPhysicalDeviceFeatures2(physical_device, &supported_features_2);
  }

  uint32_t queue_family_count = 0;
  ifn.vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, nullptr);
  std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
  ifn.vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count,
                                               queue_families.data());

  device->queue_families_.resize(queue_family_count);

  uint32_t first_queue_family_graphics_compute_sparse_binding = UINT32_MAX;
  uint32_t first_queue_family_graphics_compute = UINT32_MAX;
  uint32_t first_queue_family_sparse_binding = UINT32_MAX;
  bool has_presentation_queue_family = false;

  for (uint32_t queue_family_index = 0; queue_family_index < queue_family_count;
       ++queue_family_index) {
    QueueFamily& queue_family = device->queue_families_[queue_family_index];
    const VkQueueFamilyProperties& queue_family_properties = queue_families[queue_family_index];

    const VkQueueFlags queue_unsupported_flags = ~queue_family_properties.queueFlags;

    if (!(queue_unsupported_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
      first_queue_family_graphics_compute =
          std::min(queue_family_index, first_queue_family_graphics_compute);
    }

    if (with_gpu_emulation && supported_features.sparseBinding &&
        !(queue_unsupported_flags & VK_QUEUE_SPARSE_BINDING_BIT)) {
      first_queue_family_sparse_binding =
          std::min(queue_family_index, first_queue_family_sparse_binding);
      if (!(queue_unsupported_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
        first_queue_family_graphics_compute_sparse_binding =
            std::min(queue_family_index, first_queue_family_graphics_compute_sparse_binding);
      }
    }

    if (with_swapchain) {
#if REX_PLATFORM_WIN32
      queue_family.may_support_presentation =
          vulkan_instance->extensions().ext_KHR_win32_surface &&
          ifn.vkGetPhysicalDeviceWin32PresentationSupportKHR(physical_device, queue_family_index);
#else
      queue_family.may_support_presentation = true;
#endif
      if (queue_family.may_support_presentation) {
        queue_family.queues.resize(std::max(size_t(1), queue_family.queues.size()));
        has_presentation_queue_family = true;
      }
    }
  }

  if (first_queue_family_graphics_compute == UINT32_MAX) {
    // Not valid according to the Vulkan specification, but for safety.
    REXLOG_WARN(
        "Vulkan device '{}' doesn't provide a graphics and compute queue "
        "family",
        properties.deviceName);
    return nullptr;
  }

  if (with_swapchain && !has_presentation_queue_family) {
    REXLOG_WARN(
        "Vulkan device '{}' doesn't provide a queue family that supports "
        "presentation",
        properties.deviceName);
    return nullptr;
  }

  // Get the queues to create.

  if (first_queue_family_sparse_binding == UINT32_MAX) {
    // Not valid not to provide a sparse binding queue if the sparseBinding
    // feature is supported according to the Vulkan specification, but for
    // safety and simplicity.
    supported_features.sparseBinding = VK_FALSE;
  }
  if (!supported_features.sparseBinding) {
    supported_features.sparseResidencyBuffer = VK_FALSE;
    supported_features.sparseResidencyImage2D = VK_FALSE;
    supported_features.sparseResidencyImage3D = VK_FALSE;
    supported_features.sparseResidency2Samples = VK_FALSE;
    supported_features.sparseResidency4Samples = VK_FALSE;
    supported_features.sparseResidency8Samples = VK_FALSE;
    supported_features.sparseResidency16Samples = VK_FALSE;
    supported_features.sparseResidencyAliased = VK_FALSE;
  }

  // Prefer using one queue for everything whenever possible for simplicity.
  // TODO(Triang3l): Research if separate queues for purposes like composition,
  // swapchain image presentation, and sparse binding, may be beneficial.

  if (first_queue_family_graphics_compute_sparse_binding != UINT32_MAX) {
    device->queue_family_graphics_compute_ = first_queue_family_graphics_compute_sparse_binding;
    device->queue_family_sparse_binding_ = first_queue_family_graphics_compute_sparse_binding;
  } else {
    device->queue_family_graphics_compute_ = first_queue_family_graphics_compute;
    device->queue_family_sparse_binding_ = first_queue_family_sparse_binding;
  }

  const size_t wanted_gc_queues =
      (with_gpu_emulation &&
       queue_families[device->queue_family_graphics_compute_].queueCount >= 2)
          ? 2
          : 1;
  device->queue_families_[device->queue_family_graphics_compute_].queues.resize(std::max(
      wanted_gc_queues,
      device->queue_families_[device->queue_family_graphics_compute_].queues.size()));
  if (device->queue_family_sparse_binding_ != UINT32_MAX) {
    device->queue_families_[device->queue_family_sparse_binding_].queues.resize(std::max(
        size_t(1), device->queue_families_[device->queue_family_sparse_binding_].queues.size()));
  }

  size_t max_enabled_queues_per_family = 0;
  for (const QueueFamily& queue_family : device->queue_families_) {
    max_enabled_queues_per_family =
        std::max(queue_family.queues.size(), max_enabled_queues_per_family);
  }
  const std::vector<float> queue_priorities(max_enabled_queues_per_family, 1.0f);
  std::vector<VkDeviceQueueCreateInfo> queue_create_infos;
  size_t gc_queue_create_info_index = SIZE_MAX;
  for (size_t queue_family_index = 0; queue_family_index < device->queue_families_.size();
       ++queue_family_index) {
    const QueueFamily& queue_family = device->queue_families_[queue_family_index];
    if (queue_family.queues.empty()) {
      continue;
    }
    if (queue_family_index == device->queue_family_graphics_compute_) {
      gc_queue_create_info_index = queue_create_infos.size();
    }
    VkDeviceQueueCreateInfo& queue_create_info = queue_create_infos.emplace_back();
    queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_create_info.pNext = nullptr;
    queue_create_info.flags = 0;
    queue_create_info.queueFamilyIndex = uint32_t(queue_family_index);
    queue_create_info.queueCount = uint32_t(queue_family.queues.size());
    queue_create_info.pQueuePriorities = queue_priorities.data();
  }
  bool global_priority_query_supported = false;
  bool global_priority_high_listed = false;
  bool global_priority_high_requested = false;
#if defined(VK_KHR_global_priority)
  VkDeviceQueueGlobalPriorityCreateInfoKHR gc_global_priority_info = {
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
  gc_global_priority_info.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
  if (with_gpu_emulation && get_physical_device_properties2_supported &&
      gc_queue_create_info_index != SIZE_MAX &&
      (ext_KHR_global_priority || ext_EXT_global_priority)) {
    const bool have_query_ext = ext_KHR_global_priority || ext_EXT_global_priority_query;
    auto get_qf_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties2>(
        ifn.vkGetInstanceProcAddr(vulkan_instance->instance(),
                                  "vkGetPhysicalDeviceQueueFamilyProperties2"));
    if (!get_qf_props2) {
      get_qf_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties2>(
          ifn.vkGetInstanceProcAddr(vulkan_instance->instance(),
                                    "vkGetPhysicalDeviceQueueFamilyProperties2KHR"));
    }
    if (have_query_ext && get_qf_props2 && queue_family_count > 0) {
      global_priority_query_supported = true;
      std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> prio_props(queue_family_count);
      std::vector<VkQueueFamilyProperties2> qf_props2(queue_family_count);
      for (uint32_t i = 0; i < queue_family_count; ++i) {
        prio_props[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR};
        qf_props2[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2};
        qf_props2[i].pNext = &prio_props[i];
      }
      get_qf_props2(physical_device, &queue_family_count, qf_props2.data());
      const uint32_t gc_qf = device->queue_family_graphics_compute_;
      if (gc_qf < prio_props.size()) {
        for (uint32_t i = 0; i < prio_props[gc_qf].priorityCount; ++i) {
          if (prio_props[gc_qf].priorities[i] == VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR) {
            global_priority_high_listed = true;
            break;
          }
        }
      }
    }
    if (global_priority_high_listed) {
      queue_create_infos[gc_queue_create_info_index].pNext = &gc_global_priority_info;
      global_priority_high_requested = true;
    }
  }
#endif
  device_create_info.queueCreateInfoCount = uint32_t(queue_create_infos.size());
  device_create_info.pQueueCreateInfos = queue_create_infos.data();

  // Enable needed features and copy the properties.
  //
  // Enabling only actually used features because drivers may take more optimal
  // paths when certain features are disabled. Also, in VK_EXT_shader_object,
  // the state that the application must set for the draw depends on which
  // features are enabled.

  device->properties_.apiVersion = properties.apiVersion;
  device->properties_.driverVersion = properties.driverVersion;
  device->properties_.vendorID = properties.vendorID;
  device->properties_.deviceID = properties.deviceID;
  rex::string::copy_truncating(device->properties_.deviceName, properties.deviceName,
                               sizeof(device->properties_.deviceName));

  REXLOG_INFO(
      "Vulkan device '{}': API {}.{}.{}, vendor 0x{:04X}, device 0x{:04X}, "
      "driver version 0x{:X}",
      properties.deviceName, VK_VERSION_MAJOR(properties.apiVersion),
      VK_VERSION_MINOR(properties.apiVersion), VK_VERSION_PATCH(properties.apiVersion),
      properties.vendorID, properties.deviceID, properties.driverVersion);
  if (unclamped_api_version != properties.apiVersion) {
    REXLOG_INFO(
        "Device supports Vulkan API {}.{}.{}, but the used version is limited "
        "by the instance",
        VK_VERSION_MAJOR(unclamped_api_version), VK_VERSION_MINOR(unclamped_api_version),
        VK_VERSION_PATCH(unclamped_api_version));
  }

  REXLOG_INFO("Enabled Vulkan device extensions:");
  for (uint32_t enabled_extension_index = 0;
       enabled_extension_index < device_create_info.enabledExtensionCount;
       ++enabled_extension_index) {
    REXLOG_INFO("* {}", device_create_info.ppEnabledExtensionNames[enabled_extension_index]);
  }

  REXLOG_INFO("Vulkan device properties and enabled features:");

  VkPhysicalDeviceFeatures enabled_features = {};
  device_create_info.pEnabledFeatures = &enabled_features;

#define XE_UI_VULKAN_LIMIT(name)                     \
  device->properties_.name = properties.limits.name; \
  REXLOG_INFO("* " #name ": {}", properties.limits.name);
#define XE_UI_VULKAN_ENUM_LIMIT(name, type)          \
  device->properties_.name = properties.limits.name; \
  REXLOG_INFO("* " #name ": {}", vk::to_string(vk::type(properties.limits.name)));
#define XE_UI_VULKAN_FEATURE(name)                    \
  enabled_features.name = supported_features.name;    \
  device->properties_.name = supported_features.name; \
  if (supported_features.name) {                      \
    REXLOG_INFO("* " #name);                          \
  }
#define XE_UI_VULKAN_PROPERTY_2(structure, name) \
  device->properties_.name = structure.name;     \
  REXLOG_INFO("* " #name ": {}", structure.name);
#define XE_UI_VULKAN_ENUM_PROPERTY_2(structure, name, type) \
  device->properties_.name = structure.name;                \
  REXLOG_INFO("* " #name ": {}", vk::to_string(vk::type(structure.name)));
#define XE_UI_VULKAN_FEATURE_2(structure, name)        \
  structure.enabled.name = structure.supported.name;   \
  device->properties_.name = structure.supported.name; \
  if (structure.supported.name) {                      \
    REXLOG_INFO("* " #name);                           \
  }
#define XE_UI_VULKAN_FEATURE_IMPLIED(name) \
  device->properties_.name = true;         \
  REXLOG_INFO("* " #name);

  if (ext_1_2_KHR_driver_properties) {
    XE_UI_VULKAN_ENUM_PROPERTY_2(properties_1_2_KHR_driver_properties, driverID, DriverId);
    REXLOG_INFO("* driverName: {}", properties_1_2_KHR_driver_properties.driverName);
    if (properties_1_2_KHR_driver_properties.driverInfo[0]) {
      REXLOG_INFO("* driverInfo: {}", properties_1_2_KHR_driver_properties.driverInfo);
    }
    REXLOG_INFO("* conformanceVersion: {}.{}.{}.{}",
                properties_1_2_KHR_driver_properties.conformanceVersion.major,
                properties_1_2_KHR_driver_properties.conformanceVersion.minor,
                properties_1_2_KHR_driver_properties.conformanceVersion.subminor,
                properties_1_2_KHR_driver_properties.conformanceVersion.patch);
  }

  XE_UI_VULKAN_LIMIT(maxImageDimension2D)
  XE_UI_VULKAN_LIMIT(maxImageDimension3D)
  XE_UI_VULKAN_LIMIT(maxImageDimensionCube)
  XE_UI_VULKAN_LIMIT(maxImageArrayLayers)
  XE_UI_VULKAN_LIMIT(maxTexelBufferElements)
  XE_UI_VULKAN_LIMIT(maxStorageBufferRange)
  XE_UI_VULKAN_LIMIT(maxSamplerAllocationCount)
  XE_UI_VULKAN_LIMIT(maxPerStageDescriptorSamplers)
  XE_UI_VULKAN_LIMIT(maxPerStageDescriptorStorageBuffers)
  XE_UI_VULKAN_LIMIT(maxPerStageDescriptorSampledImages)
  XE_UI_VULKAN_LIMIT(maxPerStageResources)
  XE_UI_VULKAN_LIMIT(maxVertexOutputComponents)
  XE_UI_VULKAN_LIMIT(maxTessellationEvaluationOutputComponents)
  XE_UI_VULKAN_LIMIT(maxGeometryInputComponents)
  XE_UI_VULKAN_LIMIT(maxGeometryOutputComponents)
  XE_UI_VULKAN_LIMIT(maxFragmentInputComponents)
  XE_UI_VULKAN_LIMIT(maxFragmentCombinedOutputResources)
  XE_UI_VULKAN_LIMIT(maxSamplerAnisotropy)
  XE_UI_VULKAN_LIMIT(maxSamplerLodBias)
  XE_UI_VULKAN_LIMIT(timestampPeriod)
  XE_UI_VULKAN_LIMIT(maxViewportDimensions[0])
  XE_UI_VULKAN_LIMIT(maxViewportDimensions[1])
  XE_UI_VULKAN_LIMIT(minUniformBufferOffsetAlignment)
  XE_UI_VULKAN_LIMIT(minStorageBufferOffsetAlignment)
  XE_UI_VULKAN_LIMIT(maxFramebufferWidth)
  XE_UI_VULKAN_LIMIT(maxFramebufferHeight)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferColorSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferDepthSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferStencilSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferNoAttachmentsSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageColorSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageIntegerSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageDepthSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageStencilSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_LIMIT(standardSampleLocations)
  XE_UI_VULKAN_LIMIT(optimalBufferCopyOffsetAlignment)
  XE_UI_VULKAN_LIMIT(optimalBufferCopyRowPitchAlignment)
  XE_UI_VULKAN_LIMIT(nonCoherentAtomSize)

  if (with_gpu_emulation) {
    XE_UI_VULKAN_FEATURE(robustBufferAccess)
    XE_UI_VULKAN_FEATURE(fullDrawIndexUint32)
    XE_UI_VULKAN_FEATURE(independentBlend)
    XE_UI_VULKAN_FEATURE(geometryShader)
    XE_UI_VULKAN_FEATURE(tessellationShader)
    XE_UI_VULKAN_FEATURE(sampleRateShading)
    XE_UI_VULKAN_FEATURE(depthClamp)
    XE_UI_VULKAN_FEATURE(fillModeNonSolid)
    XE_UI_VULKAN_FEATURE(samplerAnisotropy)
    XE_UI_VULKAN_FEATURE(occlusionQueryPrecise)
    XE_UI_VULKAN_FEATURE(vertexPipelineStoresAndAtomics)
    XE_UI_VULKAN_FEATURE(fragmentStoresAndAtomics)
    XE_UI_VULKAN_FEATURE(shaderClipDistance)
    XE_UI_VULKAN_FEATURE(shaderCullDistance)
    XE_UI_VULKAN_FEATURE(sparseBinding)
    XE_UI_VULKAN_FEATURE(sparseResidencyBuffer)
    XE_UI_VULKAN_FEATURE(shaderSampledImageArrayDynamicIndexing)
    // UP-5.2: LSFG's shaders, translated from DXBC, use typed storage images
    // without a declared format.
    XE_UI_VULKAN_FEATURE(shaderStorageImageReadWithoutFormat)
    XE_UI_VULKAN_FEATURE(shaderStorageImageWriteWithoutFormat)
    XE_UI_VULKAN_FEATURE(multiDrawIndirect)
    XE_UI_VULKAN_FEATURE(drawIndirectFirstInstance)
    XE_UI_VULKAN_FEATURE(textureCompressionBC)
  }

  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
    // 16-bit/8-bit/FP16/DP4a ML shader features for FSR 4.1.2 (INT8/FP8),
    // Intel XeSS 3.0.2 (DP4a/XMX), and LSFG FP16 acceleration.
    XE_UI_VULKAN_FEATURE_2(features_1_1, storageBuffer16BitAccess);
    XE_UI_VULKAN_FEATURE_2(features_1_1, uniformAndStorageBuffer16BitAccess);
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_1_2, samplerMirrorClampToEdge);
#if defined(REXGLUE_ENABLE_CS_PROBES)
      if (rex::cvar::Query<bool>("gpu_async_fence_probe")) {
        XE_UI_VULKAN_FEATURE_2(features_1_2, timelineSemaphore);
      }
#endif
      XE_UI_VULKAN_FEATURE_2(features_1_2, uniformBufferStandardLayout);
      XE_UI_VULKAN_FEATURE_2(features_1_2, scalarBlockLayout);
      XE_UI_VULKAN_FEATURE_2(features_1_2, runtimeDescriptorArray);
      XE_UI_VULKAN_FEATURE_2(features_1_2, shaderSampledImageArrayNonUniformIndexing);
      XE_UI_VULKAN_FEATURE_2(features_1_2, drawIndirectCount);
      XE_UI_VULKAN_FEATURE_2(features_1_2, descriptorBindingSampledImageUpdateAfterBind);
      XE_UI_VULKAN_FEATURE_2(features_1_2, descriptorBindingStorageImageUpdateAfterBind);
      XE_UI_VULKAN_FEATURE_2(features_1_2, descriptorBindingPartiallyBound);
      XE_UI_VULKAN_FEATURE_2(features_1_2, descriptorBindingVariableDescriptorCount);
      XE_UI_VULKAN_FEATURE_2(features_1_2, descriptorBindingUpdateUnusedWhilePending);
      XE_UI_VULKAN_FEATURE_2(features_1_2, shaderFloat16);
      XE_UI_VULKAN_FEATURE_2(features_1_2, shaderInt8);
      XE_UI_VULKAN_FEATURE_2(features_1_2, storageBuffer8BitAccess);
      XE_UI_VULKAN_FEATURE_2(features_1_2, uniformAndStorageBuffer8BitAccess);
      XE_UI_VULKAN_FEATURE_2(features_1_2, shaderSubgroupExtendedTypes);
      XE_UI_VULKAN_FEATURE_2(features_1_2, bufferDeviceAddress);
      XE_UI_VULKAN_PROPERTY_2(properties_1_2, maxDescriptorSetUpdateAfterBindSampledImages);
      XE_UI_VULKAN_PROPERTY_2(properties_1_2, maxDescriptorSetUpdateAfterBindSamplers);
      XE_UI_VULKAN_PROPERTY_2(properties_1_2, maxPerStageDescriptorUpdateAfterBindSampledImages);
      XE_UI_VULKAN_PROPERTY_2(properties_1_2, maxPerStageDescriptorUpdateAfterBindSamplers);
      XE_UI_VULKAN_PROPERTY_2(properties_1_2, maxUpdateAfterBindDescriptorsInAllPools);
    }
    // The SPIR-V that LSFG frame generation's shaders are translated to
    // (vulkan_lsfg_frame_generator.cpp) declares the Vulkan memory model.
    XE_UI_VULKAN_FEATURE_2(features_1_2, vulkanMemoryModel);
  } else {
    if (ext_1_2_KHR_sampler_mirror_clamp_to_edge) {
      XE_UI_VULKAN_FEATURE_IMPLIED(samplerMirrorClampToEdge)
    }
  }

  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_1_3, shaderDemoteToHelperInvocation);
      XE_UI_VULKAN_FEATURE_2(features_1_3, dynamicRendering);
      XE_UI_VULKAN_FEATURE_2(features_1_3, synchronization2);
      XE_UI_VULKAN_FEATURE_2(features_1_3, shaderIntegerDotProduct);
      XE_UI_VULKAN_FEATURE_2(features_1_3, maintenance4);
      XE_UI_VULKAN_FEATURE_2(features_1_3, subgroupSizeControl);
      XE_UI_VULKAN_FEATURE_2(features_1_3, computeFullSubgroups);
    }
  } else {
    if (device->extensions_.ext_1_3_KHR_dynamic_rendering) {
      if (with_gpu_emulation) {
        XE_UI_VULKAN_FEATURE_2(features_1_3_KHR_dynamic_rendering, dynamicRendering);
      }
    }
    if (ext_1_3_EXT_shader_demote_to_helper_invocation) {
      if (with_gpu_emulation) {
        XE_UI_VULKAN_FEATURE_2(features_1_3_EXT_shader_demote_to_helper_invocation,
                               shaderDemoteToHelperInvocation);
      }
    }
  }

  if (ext_KHR_portability_subset) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, constantAlphaColorBlendFactors)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, imageViewFormatReinterpretation)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, imageViewFormatSwizzle)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, pointPolygons)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, separateStencilMaskRef)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset,
                             shaderSampleRateInterpolationFunctions)
    }
  } else {
    // Not a portability subset device.
    XE_UI_VULKAN_FEATURE_IMPLIED(constantAlphaColorBlendFactors)
    XE_UI_VULKAN_FEATURE_IMPLIED(imageViewFormatReinterpretation)
    XE_UI_VULKAN_FEATURE_IMPLIED(imageViewFormatSwizzle)
    XE_UI_VULKAN_FEATURE_IMPLIED(pointPolygons)
    XE_UI_VULKAN_FEATURE_IMPLIED(separateStencilMaskRef)
    XE_UI_VULKAN_FEATURE_IMPLIED(shaderSampleRateInterpolationFunctions)
  }

  device->properties_.subgroupQuadFragment =
      (properties_1_1_subgroup.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
      (properties_1_1_subgroup.supportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT);
  REXLOG_INFO("* subgroupQuadFragment: {}", device->properties_.subgroupQuadFragment);

  if (get_physical_device_properties2_supported &&
      properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    XE_UI_VULKAN_PROPERTY_2(properties_1_1_maintenance3, maxPerSetDescriptors);
  }

  if (ext_1_2_KHR_shader_float_controls) {
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls,
                            shaderSignedZeroInfNanPreserveFloat32);
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls,
                            shaderDenormFlushToZeroFloat32);
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls, shaderRoundingModeRTEFloat32);
  }

  if (ext_EXT_fragment_shader_interlock) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_fragment_shader_interlock, fragmentShaderSampleInterlock)
      XE_UI_VULKAN_FEATURE_2(features_EXT_fragment_shader_interlock, fragmentShaderPixelInterlock)
    }
  }

  if (ext_EXT_non_seamless_cube_map) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_non_seamless_cube_map, nonSeamlessCubeMap)
    }
  }

  if (ext_EXT_mutable_descriptor_type) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_mutable_descriptor_type, mutableDescriptorType)
    }
  }

  if (device->extensions_.ext_EXT_custom_border_color) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_custom_border_color, customBorderColors)
      XE_UI_VULKAN_FEATURE_2(features_EXT_custom_border_color, customBorderColorWithoutFormat)
    }
    XE_UI_VULKAN_PROPERTY_2(properties_EXT_custom_border_color, maxCustomBorderColorSamplers)
  }

  if (device->extensions_.ext_EXT_robustness2) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_robustness2, nullDescriptor)
    }
  }

  if (device->extensions_.ext_KHR_present_id) {
    XE_UI_VULKAN_FEATURE_2(features_KHR_present_id, presentId)
  }
  if (device->extensions_.ext_NV_low_latency2) {
    XE_UI_VULKAN_FEATURE_2(features_1_2, timelineSemaphore);
  }
  if (device->extensions_.ext_KHR_present_wait) {
    XE_UI_VULKAN_FEATURE_2(features_KHR_present_wait, presentWait)
  }
  if (device->extensions_.ext_KHR_pipeline_executable_properties) {
    XE_UI_VULKAN_FEATURE_2(features_KHR_pipeline_executable_properties, pipelineExecutableInfo)
  }
  if (device->extensions_.ext_KHR_fragment_shading_rate) {
    XE_UI_VULKAN_FEATURE_2(features_KHR_fragment_shading_rate, pipelineFragmentShadingRate)
  }
  if (device->extensions_.ext_EXT_image_compression_control) {
    XE_UI_VULKAN_FEATURE_2(features_EXT_image_compression_control, imageCompressionControl)
  }

#undef XE_UI_VULKAN_LIMIT
#undef XE_UI_VULKAN_ENUM_LIMIT
#undef XE_UI_VULKAN_FEATURE
#undef XE_UI_VULKAN_PROPERTY_2
#undef XE_UI_VULKAN_ENUM_PROPERTY_2
#undef XE_UI_VULKAN_FEATURE_2

  // Create the device.

  VkResult device_create_result =
      ifn.vkCreateDevice(physical_device, &device_create_info, nullptr, &device->device_);
  const char* global_priority_granted = global_priority_high_requested ? "HIGH" : "MEDIUM";
#if defined(VK_KHR_global_priority)
  if (device_create_result == VK_ERROR_NOT_PERMITTED_EXT && global_priority_high_requested &&
      gc_queue_create_info_index != SIZE_MAX) {
    queue_create_infos[gc_queue_create_info_index].pNext = nullptr;
    global_priority_granted = "MEDIUM (fallback: NOT_PERMITTED)";
    device_create_result =
        ifn.vkCreateDevice(physical_device, &device_create_info, nullptr, &device->device_);
  }
#endif
  if (device_create_result != VK_SUCCESS) {
    REXLOG_ERROR(
        "Failed to create a Vulkan logical device from the physical device "
        "'{}': {}",
        properties.deviceName, vk::to_string(vk::Result(device_create_result)));
    return nullptr;
  }
  if (with_gpu_emulation) {
    REXLOG_INFO(
        "Vulkan queue family {} global priority: {} (query_supported={}, high_listed={})",
        device->queue_family_graphics_compute_, global_priority_granted,
        global_priority_query_supported, global_priority_high_listed);
  }

  // Load device functions.

  bool functions_loaded = true;

  Functions& dfn = device->functions_;

#define XE_UI_VULKAN_FUNCTION(name) \
  functions_loaded &=               \
      (dfn.name = PFN_##name(ifn.vkGetDeviceProcAddr(device->device_, #name))) != nullptr;

  // Vulkan 1.0.
#include <rex/ui/vulkan/functions/device_1_0.inc>

  // Extensions promoted to a Vulkan version supported by the device.
#define XE_UI_VULKAN_FUNCTION_PROMOTED(extension_name, core_name)                                \
  functions_loaded &=                                                                            \
      (dfn.core_name = PFN_##core_name(ifn.vkGetDeviceProcAddr(device->device_, #core_name))) != \
      nullptr;
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
#include <rex/ui/vulkan/functions/device_1_1_khr_bind_memory2.inc>
#include <rex/ui/vulkan/functions/device_1_1_khr_get_memory_requirements2.inc>
  }
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
#include <rex/ui/vulkan/functions/device_1_3_khr_dynamic_rendering.inc>
#include <rex/ui/vulkan/functions/device_1_3_khr_maintenance4.inc>
  }
#undef XE_UI_VULKAN_FUNCTION_PROMOTED

  // Non-promoted extensions, and extensions promoted to a Vulkan version not
  // supported by the device.
#define XE_UI_VULKAN_FUNCTION_PROMOTED(extension_name, core_name) \
  functions_loaded &= (dfn.core_name = PFN_##core_name(           \
                           ifn.vkGetDeviceProcAddr(device->device_, #extension_name))) != nullptr;
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    if (device->extensions_.ext_1_1_KHR_get_memory_requirements2) {
#include <rex/ui/vulkan/functions/device_1_1_khr_get_memory_requirements2.inc>
    }
    if (device->extensions_.ext_1_1_KHR_bind_memory2) {
#include <rex/ui/vulkan/functions/device_1_1_khr_bind_memory2.inc>
    }
  }
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 3, 0)) {
    if (device->extensions_.ext_1_3_KHR_dynamic_rendering) {
#include <rex/ui/vulkan/functions/device_1_3_khr_dynamic_rendering.inc>
    }
    if (device->extensions_.ext_1_3_KHR_maintenance4) {
#include <rex/ui/vulkan/functions/device_1_3_khr_maintenance4.inc>
    }
  }
  if (device->extensions_.ext_KHR_swapchain) {
#include <rex/ui/vulkan/functions/device_khr_swapchain.inc>
  }
  if (device->extensions_.ext_NV_device_diagnostic_checkpoints) {
#include <rex/ui/vulkan/functions/device_nv_device_diagnostic_checkpoints.inc>
  }
  if (device->extensions_.ext_KHR_push_descriptor) {
#include <rex/ui/vulkan/functions/device_khr_push_descriptor.inc>
  }
  if (device->extensions_.ext_KHR_present_wait) {
#include <rex/ui/vulkan/functions/device_khr_present_wait.inc>
  }
  if (device->extensions_.ext_GOOGLE_display_timing) {
#include <rex/ui/vulkan/functions/device_google_display_timing.inc>
  }
  if (device->extensions_.ext_EXT_hdr_metadata) {
#include <rex/ui/vulkan/functions/device_ext_hdr_metadata.inc>
  }
  if (device->extensions_.ext_NV_low_latency2) {
#include <rex/ui/vulkan/functions/device_nv_low_latency2.inc>
  }
  if (device->extensions_.ext_KHR_fragment_shading_rate) {
#include <rex/ui/vulkan/functions/device_khr_fragment_shading_rate.inc>
  }
#if defined(VK_KHR_external_semaphore_fd)
  if (device->extensions_.ext_KHR_external_semaphore_fd) {
    dfn.vkGetSemaphoreFdKHR = PFN_vkGetSemaphoreFdKHR(
        ifn.vkGetDeviceProcAddr(device->device_, "vkGetSemaphoreFdKHR"));
    dfn.vkImportSemaphoreFdKHR = PFN_vkImportSemaphoreFdKHR(
        ifn.vkGetDeviceProcAddr(device->device_, "vkImportSemaphoreFdKHR"));
  }
#endif
#if defined(VK_ANDROID_external_memory_android_hardware_buffer)
  if (device->extensions_.ext_ANDROID_external_memory_android_hardware_buffer) {
    dfn.vkGetAndroidHardwareBufferPropertiesANDROID =
        PFN_vkGetAndroidHardwareBufferPropertiesANDROID(ifn.vkGetDeviceProcAddr(
            device->device_, "vkGetAndroidHardwareBufferPropertiesANDROID"));
  }
#endif
#undef XE_UI_VULKAN_FUNCTION_PROMOTED

#undef XE_UI_VULKAN_FUNCTION

  if (!functions_loaded) {
    REXLOG_ERROR("Failed to get all Vulkan device function pointers for '{}'",
                 properties.deviceName);
    return nullptr;
  }

  // Get the queues.

  for (size_t queue_family_index = 0; queue_family_index < device->queue_families_.size();
       ++queue_family_index) {
    QueueFamily& queue_family = device->queue_families_[queue_family_index];
    for (size_t queue_index = 0; queue_index < queue_family.queues.size(); ++queue_index) {
      VkQueue queue;
      dfn.vkGetDeviceQueue(device->device_, uint32_t(queue_family_index), uint32_t(queue_index),
                           &queue);
      queue_family.queues[queue_index] = std::make_unique<Queue>(queue);
    }
  }

  // Get the memory types.

  VkPhysicalDeviceMemoryProperties memory_properties;
  ifn.vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
  for (uint32_t memory_type_index = 0; memory_type_index < memory_properties.memoryTypeCount;
       ++memory_type_index) {
    const uint32_t memory_type_bit = uint32_t(1) << memory_type_index;
    const VkMemoryPropertyFlags memory_type_flags =
        memory_properties.memoryTypes[memory_type_index].propertyFlags;
    if (memory_type_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      device->memory_types_.device_local |= memory_type_bit;
    }
    if (memory_type_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      device->memory_types_.host_visible |= memory_type_bit;
    }
    if (memory_type_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
      device->memory_types_.host_coherent |= memory_type_bit;
    }
    if (memory_type_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
      device->memory_types_.host_cached |= memory_type_bit;
    }
  }

  return device;
}

void VulkanDevice::ReportImageCompression(VkImage image, const VkImageCreateInfo& info,
                                          const char* what) const {
  if (!extensions_.ext_EXT_image_compression_control || image == VK_NULL_HANDLE) {
    return;
  }
  uint64_t key = uint64_t(info.format) | (uint64_t(info.usage & 0xFFFF) << 32) |
                 (uint64_t(info.flags & 0xFF) << 48) | (uint64_t(info.mipLevels > 1) << 56);
  for (const char* c = what; *c; ++c) key = key * 31 + uint8_t(*c);
  {
    std::lock_guard<std::mutex> lock(image_compression_reported_mutex_);
    for (uint64_t reported : image_compression_reported_) {
      if (reported == key) return;
    }
    image_compression_reported_.push_back(key);
  }
  static const auto get_layout = PFN_vkGetImageSubresourceLayout2EXT(
      vulkan_instance_->functions().vkGetDeviceProcAddr(device_, "vkGetImageSubresourceLayout2EXT"));
  if (!get_layout) {
    return;
  }
  VkImageSubresource2EXT subresource = {VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_EXT};
  const bool is_depth = info.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                        info.format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                        info.format == VK_FORMAT_D32_SFLOAT || info.format == VK_FORMAT_D16_UNORM;
  subresource.imageSubresource.aspectMask =
      is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageCompressionPropertiesEXT compression = {
      VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT};
  VkSubresourceLayout2EXT layout = {VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_EXT};
  layout.pNext = &compression;
  get_layout(device_, image, &subresource, &layout);
  const char* state =
      compression.imageCompressionFlags & VK_IMAGE_COMPRESSION_DISABLED_EXT ? "uncompressed"
      : compression.imageCompressionFlags & VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT
          ? "fixed-rate"
          : compression.imageCompressionFlags & VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT
              ? "fixed-rate"
              : "default (compressed where eligible)";
  REXLOG_INFO("Image compression: {} format {} usage 0x{:X} flags 0x{:X} {}x{} levels {}: {} "
              "(flags 0x{:X})",
              what, uint32_t(info.format), uint32_t(info.usage), uint32_t(info.flags),
              info.extent.width, info.extent.height, info.mipLevels, state,
              uint32_t(compression.imageCompressionFlags));
}

VulkanDevice::~VulkanDevice() {
  if (device_) {
    vulkan_instance_->functions().vkDestroyDevice(device_, nullptr);
  }
}

VulkanDevice::VulkanDevice(const VulkanInstance* const vulkan_instance,
                           const VkPhysicalDevice physical_device)
    : vulkan_instance_(vulkan_instance), physical_device_(physical_device) {
  assert_not_null(vulkan_instance);
  assert_not_null(physical_device);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
