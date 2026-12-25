/**
 * Intel XeSS Super Resolution (DP4a + XMX) on Vulkan.
 *
 * Built with REXGLUE_XESS_PROVIDER (cmake/rexglue_xess.cmake, on by default on
 * 64-bit Windows), which downloads Intel's XeSS 3.0.2 headers and libxess.dll
 * at configure time; nothing of the XeSS SDK is committed. libxess.dll is
 * loaded dynamically from upscalers/xess/<version>/ beside the executable
 * (newest folder wins), so missing DLLs simply mark XeSS unavailable without
 * failing process startup.
 */

#include <rex/ui/vulkan/upscaler.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/instance.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(REX_HAS_XESS) && REX_HAS_XESS
#define XESS_TYPES_ONLY
#include <xess/xess_vk.h>
#undef XESS_TYPES_ONLY
#endif

REXCVAR_DEFINE_STRING(present_xess_runtime, "", "UI/Presenter",
                      "Folder holding Intel XeSS (libxess.dll); empty searches "
                      "upscalers/xess/<version> next to the executable, newest first");

namespace rex {
namespace ui {
namespace vulkan {

#if defined(REX_HAS_XESS) && REX_HAS_XESS && defined(_WIN32)
namespace {

using PfnXessGetVersion = xess_result_t (*)(xess_version_t*);
using PfnXessVKGetRequiredInstanceExtensions =
    xess_result_t (*)(uint32_t*, const char* const**, uint32_t*);
using PfnXessVKGetRequiredDeviceExtensions =
    xess_result_t (*)(VkInstance, VkPhysicalDevice, uint32_t*, const char* const**);
using PfnXessVKCreateContext =
    xess_result_t (*)(VkInstance, VkPhysicalDevice, VkDevice, xess_context_handle_t*);
using PfnXessVKInit = xess_result_t (*)(xess_context_handle_t, const xess_vk_init_params_t*);
using PfnXessVKExecute =
    xess_result_t (*)(xess_context_handle_t, VkCommandBuffer, const xess_vk_execute_params_t*);
using PfnXessDestroyContext = xess_result_t (*)(xess_context_handle_t);
using PfnXessSetVelocityScale = xess_result_t (*)(xess_context_handle_t, float, float);
using PfnXessSetLoggingCallback =
    xess_result_t (*)(xess_context_handle_t, xess_logging_level_t, xess_app_log_callback_t);

bool VersionLess(const std::string& a, const std::string& b) {
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    uint64_t x = 0, y = 0;
    while (i < a.size() && a[i] >= '0' && a[i] <= '9') x = x * 10 + uint64_t(a[i++] - '0');
    while (j < b.size() && b[j] >= '0' && b[j] <= '9') y = y * 10 + uint64_t(b[j++] - '0');
    if (x != y) return x < y;
    if (i < a.size()) ++i;
    if (j < b.size()) ++j;
  }
  return false;
}

void XessLogCallback(const char* message, xess_logging_level_t level) {
  if (!message) return;
  std::string text(message);
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
  if (level >= XESS_LOGGING_LEVEL_ERROR) {
    REXLOG_WARN("XeSS: {}", text);
  } else {
    REXLOG_DEBUG("XeSS: {}", text);
  }
}

struct XessRuntime {
  HMODULE module = nullptr;
  PfnXessGetVersion get_version = nullptr;
  PfnXessVKGetRequiredInstanceExtensions get_instance_exts = nullptr;
  PfnXessVKGetRequiredDeviceExtensions get_device_exts = nullptr;
  PfnXessVKCreateContext create_context = nullptr;
  PfnXessVKInit init = nullptr;
  PfnXessVKExecute execute = nullptr;
  PfnXessDestroyContext destroy_context = nullptr;
  PfnXessSetVelocityScale set_velocity_scale = nullptr;
  PfnXessSetLoggingCallback set_logging_callback = nullptr;
  std::string version;
  std::string failure_reason;

  bool loaded() const {
    return module && create_context && init && execute && destroy_context;
  }
};

const XessRuntime& GetXessRuntime() {
  static XessRuntime runtime;
  static std::once_flag once;
  std::call_once(once, [] {
    constexpr const char* kDllName = "libxess.dll";
    std::vector<std::filesystem::path> candidates;
    const std::string configured = REXCVAR_GET(present_xess_runtime);
    if (!configured.empty()) {
      const std::filesystem::path p(configured);
      candidates.push_back(std::filesystem::is_directory(p) ? (p / kDllName) : p);
    } else {
      const std::filesystem::path root =
          rex::filesystem::GetExecutableFolder() / "upscalers" / "xess";
      std::vector<std::filesystem::path> versions;
      std::error_code ec;
      for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (entry.is_directory(ec)) versions.push_back(entry.path());
      }
      std::sort(versions.begin(), versions.end(), [](const auto& a, const auto& b) {
        return VersionLess(b.filename().string(), a.filename().string());
      });
      for (const auto& v : versions) candidates.push_back(v / kDllName);
      candidates.push_back(root / kDllName);
    }

    std::filesystem::path chosen;
    for (const auto& path : candidates) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(path, ec)) continue;
      HMODULE mod = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
      if (!mod) continue;
      runtime.module = mod;
      chosen = path;
      break;
    }
    if (!runtime.module) {
      runtime.failure_reason = "no libxess.dll in upscalers/xess";
      REXLOG_INFO("XeSS runtime unavailable: {}", runtime.failure_reason);
      return;
    }

    auto sym = [&](const char* name) -> FARPROC {
      return GetProcAddress(runtime.module, name);
    };
    runtime.get_version = reinterpret_cast<PfnXessGetVersion>(sym("xessGetVersion"));
    runtime.get_instance_exts = reinterpret_cast<PfnXessVKGetRequiredInstanceExtensions>(
        sym("xessVKGetRequiredInstanceExtensions"));
    runtime.get_device_exts = reinterpret_cast<PfnXessVKGetRequiredDeviceExtensions>(
        sym("xessVKGetRequiredDeviceExtensions"));
    runtime.create_context = reinterpret_cast<PfnXessVKCreateContext>(sym("xessVKCreateContext"));
    runtime.init = reinterpret_cast<PfnXessVKInit>(sym("xessVKInit"));
    runtime.execute = reinterpret_cast<PfnXessVKExecute>(sym("xessVKExecute"));
    runtime.destroy_context = reinterpret_cast<PfnXessDestroyContext>(sym("xessDestroyContext"));
    runtime.set_velocity_scale =
        reinterpret_cast<PfnXessSetVelocityScale>(sym("xessSetVelocityScale"));
    runtime.set_logging_callback =
        reinterpret_cast<PfnXessSetLoggingCallback>(sym("xessSetLoggingCallback"));

    if (!runtime.loaded()) {
      runtime.failure_reason = "libxess.dll missing Vulkan entry points";
      REXLOG_WARN("XeSS: {}", runtime.failure_reason);
      return;
    }

    xess_version_t ver = {};
    if (runtime.get_version && runtime.get_version(&ver) == XESS_RESULT_SUCCESS) {
      runtime.version = std::to_string(ver.major) + "." + std::to_string(ver.minor) + "." +
                        std::to_string(ver.patch);
    } else {
      runtime.version = chosen.parent_path().filename().string();
    }
    REXLOG_INFO("XeSS runtime loaded: {} (v{})", chosen.string(), runtime.version);
  });
  return runtime;
}

std::deque<std::string> g_xess_ext_names;
std::mutex g_xess_ext_mutex;

std::vector<const char*> KeepXessExtensions(const char* const* exts, uint32_t count) {
  std::lock_guard<std::mutex> lock(g_xess_ext_mutex);
  std::vector<const char*> out;
  for (uint32_t i = 0; exts && i < count; ++i) {
    if (!exts[i] || !exts[i][0]) continue;
    g_xess_ext_names.emplace_back(exts[i]);
    out.push_back(g_xess_ext_names.back().c_str());
  }
  return out;
}

xess_quality_settings_t QualityForRatio(float ratio) {
  if (ratio <= 1.01f) return XESS_QUALITY_SETTING_AA;
  if (ratio <= 1.35f) return XESS_QUALITY_SETTING_ULTRA_QUALITY;
  if (ratio <= 1.55f) return XESS_QUALITY_SETTING_QUALITY;
  if (ratio <= 1.78f) return XESS_QUALITY_SETTING_BALANCED;
  if (ratio <= 2.25f) return XESS_QUALITY_SETTING_PERFORMANCE;
  return XESS_QUALITY_SETTING_ULTRA_PERFORMANCE;
}

xess_vk_image_view_info MakeImageViewInfo(const VulkanUpscalerImage& img,
                                          VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
  xess_vk_image_view_info info = {};
  info.imageView = img.view;
  info.image = img.image;
  info.subresourceRange.aspectMask = aspect;
  info.subresourceRange.baseMipLevel = 0;
  info.subresourceRange.levelCount = 1;
  info.subresourceRange.baseArrayLayer = 0;
  info.subresourceRange.layerCount = 1;
  info.format = img.format;
  info.width = img.width;
  info.height = img.height;
  return info;
}

VkImageAspectFlags DepthAspect(VkFormat fmt) {
  switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return VK_IMAGE_ASPECT_DEPTH_BIT;
    default:
      return VK_IMAGE_ASPECT_COLOR_BIT;
  }
}

class VulkanXessUpscaler final : public VulkanUpscaler {
 public:
  explicit VulkanXessUpscaler(const VulkanDevice* device) : device_(device) {
    info_.id = "xess";
    info_.name = "Intel XeSS Super Resolution";
    info_.kind = UpscalerKind::kTemporal;
    info_.mode_mask = (1u << uint32_t(UpscalerMode::kCount)) - 1;
    info_.uses_depth = true;
    info_.uses_motion_vectors = true;
    info_.uses_jitter = true;

    const XessRuntime& rt = GetXessRuntime();
    if (!rt.loaded()) {
      info_.unavailable_reason = rt.failure_reason.empty() ? "libxess.dll unavailable"
                                                           : rt.failure_reason;
      return;
    }
    const xess_result_t res = rt.create_context(device_->vulkan_instance()->instance(),
                                                device_->physical_device(), device_->device(),
                                                &context_);
    if (res != XESS_RESULT_SUCCESS || !context_) {
      info_.unavailable_reason = "XeSS unsupported on this GPU (" + std::to_string(int(res)) + ")";
      REXLOG_INFO("XeSS unavailable on {}: result {}", device_->properties().deviceName, int(res));
      context_ = nullptr;
      return;
    }
    if (rt.set_logging_callback) {
      rt.set_logging_callback(context_, XESS_LOGGING_LEVEL_WARNING, XessLogCallback);
    }
    info_.available = true;
    info_.version = rt.version;
    REXLOG_INFO("XeSS {} available on {}", info_.version, device_->properties().deviceName);
  }

  ~VulkanXessUpscaler() override {
    Release();
    if (context_) {
      GetXessRuntime().destroy_context(context_);
      context_ = nullptr;
    }
  }

  const UpscalerInfo& info() const override { return info_; }

  bool Prepare(uint32_t max_render_width, uint32_t max_render_height, uint32_t max_output_width,
               uint32_t max_output_height, bool hdr) override {
    if (!info_.available || !context_ || !max_render_width || !max_render_height ||
        !max_output_width || !max_output_height) {
      return false;
    }
    const float ratio = std::max(float(max_output_width) / float(max_render_width),
                                 float(max_output_height) / float(max_render_height));
    const xess_quality_settings_t quality = QualityForRatio(ratio);
    if (initialized_ && output_width_ == max_output_width && output_height_ == max_output_height &&
        quality_ == quality && hdr_ == hdr) {
      return true;
    }
    output_width_ = max_output_width;
    output_height_ = max_output_height;
    quality_ = quality;
    hdr_ = hdr;
    // Defer xessVKInit until first Dispatch (or run with current flags) so
    // depth_inverted and reactive_mask flags match the actual frame inputs.
    return InitContext(depth_inverted_, has_reactive_);
  }

  bool Dispatch(VkCommandBuffer command_buffer, const VulkanUpscalerInputs& inputs) override {
    if (!info_.available || !context_ || !inputs.color.image || !inputs.depth.image ||
        !inputs.motion_vectors.image || !inputs.output.image) {
      return false;
    }
    const bool reactive = inputs.reactive_mask.image != VK_NULL_HANDLE;
    const bool depth_inv = inputs.frame.depth_inverted;
    if (!initialized_ || depth_inv != depth_inverted_ || reactive != has_reactive_) {
      if (!InitContext(depth_inv, reactive)) {
        return false;
      }
    }
    const XessRuntime& rt = GetXessRuntime();
    if (rt.set_velocity_scale) {
      rt.set_velocity_scale(context_, inputs.frame.motion_vector_scale_x,
                            inputs.frame.motion_vector_scale_y);
    }

    xess_vk_execute_params_t params = {};
    params.colorTexture = MakeImageViewInfo(inputs.color);
    params.velocityTexture = MakeImageViewInfo(inputs.motion_vectors);
    params.depthTexture = MakeImageViewInfo(inputs.depth, DepthAspect(inputs.depth.format));
    if (reactive) {
      params.responsivePixelMaskTexture = MakeImageViewInfo(inputs.reactive_mask);
    }
    params.outputTexture = MakeImageViewInfo(inputs.output);
    params.jitterOffsetX = inputs.frame.jitter_x;
    params.jitterOffsetY = inputs.frame.jitter_y;
    params.exposureScale = 1.0f;
    params.resetHistory = inputs.frame.reset ? 1u : 0u;
    params.inputWidth = inputs.frame.render_width;
    params.inputHeight = inputs.frame.render_height;

    return rt.execute(context_, command_buffer, &params) == XESS_RESULT_SUCCESS;
  }

  void Release() override {
    initialized_ = false;
    output_width_ = output_height_ = 0;
  }

 private:
  bool InitContext(bool depth_inverted, bool has_reactive) {
    if (!context_ || !output_width_ || !output_height_) return false;
    xess_vk_init_params_t params = {};
    params.outputResolution = {output_width_, output_height_};
    params.qualitySetting = quality_;
    uint32_t flags = XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE;
    if (!hdr_) flags |= XESS_INIT_FLAG_LDR_INPUT_COLOR;
    if (depth_inverted) flags |= XESS_INIT_FLAG_INVERTED_DEPTH;
    if (has_reactive) flags |= XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK;
    params.initFlags = flags;
    const xess_result_t res = GetXessRuntime().init(context_, &params);
    if (res != XESS_RESULT_SUCCESS) {
      REXLOG_WARN("XeSS: xessVKInit({}x{}, quality={}, flags=0x{:X}) failed with {}",
                  output_width_, output_height_, int(quality_), flags, int(res));
      initialized_ = false;
      return false;
    }
    depth_inverted_ = depth_inverted;
    has_reactive_ = has_reactive;
    initialized_ = true;
    return true;
  }

  const VulkanDevice* device_;
  UpscalerInfo info_;
  xess_context_handle_t context_ = nullptr;
  bool initialized_ = false;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  xess_quality_settings_t quality_ = XESS_QUALITY_SETTING_QUALITY;
  bool hdr_ = false;
  bool depth_inverted_ = false;
  bool has_reactive_ = false;
};

}  // namespace

std::vector<const char*> GetVulkanXessInstanceExtensions() {
  const XessRuntime& rt = GetXessRuntime();
  if (!rt.loaded() || !rt.get_instance_exts) return {};
  uint32_t count = 0;
  const char* const* exts = nullptr;
  uint32_t min_api = 0;
  if (rt.get_instance_exts(&count, &exts, &min_api) != XESS_RESULT_SUCCESS) {
    return {};
  }
  return KeepXessExtensions(exts, count);
}

std::vector<const char*> GetVulkanXessDeviceExtensions(VkInstance instance,
                                                       VkPhysicalDevice physical_device) {
  const XessRuntime& rt = GetXessRuntime();
  if (!rt.loaded() || !rt.get_device_exts) return {};
  uint32_t count = 0;
  const char* const* exts = nullptr;
  if (rt.get_device_exts(instance, physical_device, &count, &exts) != XESS_RESULT_SUCCESS) {
    return {};
  }
  return KeepXessExtensions(exts, count);
}

std::unique_ptr<VulkanUpscaler> CreateVulkanXessUpscaler(const VulkanDevice* device) {
  return std::make_unique<VulkanXessUpscaler>(device);
}

#else

std::vector<const char*> GetVulkanXessInstanceExtensions() { return {}; }
std::vector<const char*> GetVulkanXessDeviceExtensions(VkInstance, VkPhysicalDevice) { return {}; }
std::unique_ptr<VulkanUpscaler> CreateVulkanXessUpscaler(const VulkanDevice*) { return nullptr; }

#endif  // defined(REX_HAS_XESS) && REX_HAS_XESS && defined(_WIN32)

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
