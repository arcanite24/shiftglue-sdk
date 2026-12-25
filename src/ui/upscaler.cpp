#include <rex/ui/upscaler.h>

#include <algorithm>
#include <atomic>
#include <mutex>

namespace rex {
namespace ui {

float GetUpscalerModeRatio(UpscalerMode mode) {
  switch (mode) {
    case UpscalerMode::kQuality:
      return 1.5f;
    case UpscalerMode::kBalanced:
      return 1.7f;
    case UpscalerMode::kPerformance:
      return 2.0f;
    case UpscalerMode::kUltraPerformance:
      return 3.0f;
    case UpscalerMode::kAuto:
    case UpscalerMode::kNativeAa:
    default:
      return 1.0f;
  }
}

const char* GetUpscalerModeName(UpscalerMode mode) {
  switch (mode) {
    case UpscalerMode::kAuto:
      return "auto";
    case UpscalerMode::kNativeAa:
      return "nativeaa";
    case UpscalerMode::kQuality:
      return "quality";
    case UpscalerMode::kBalanced:
      return "balanced";
    case UpscalerMode::kPerformance:
      return "performance";
    case UpscalerMode::kUltraPerformance:
      return "ultra_performance";
    default:
      return "";
  }
}

namespace {
std::atomic<bool> temporal_upscaler_active = false;
std::atomic<float> temporal_upscaler_render_scale = 1.0f;
std::mutex available_providers_mutex;
std::vector<std::string> available_upscaler_ids;
std::vector<std::string> available_frame_generator_ids;
}  // namespace

bool IsTemporalUpscalerActive() {
  return temporal_upscaler_active.load(std::memory_order_relaxed);
}

void SetTemporalUpscalerActive(bool active, float render_scale) {
  temporal_upscaler_render_scale.store(active ? render_scale : 1.0f, std::memory_order_relaxed);
  temporal_upscaler_active.store(active, std::memory_order_relaxed);
}

float GetTemporalUpscalerRenderScale() {
  return temporal_upscaler_render_scale.load(std::memory_order_relaxed);
}

void SetAvailableUpscalers(std::vector<std::string> ids) {
  std::lock_guard<std::mutex> lock(available_providers_mutex);
  available_upscaler_ids = std::move(ids);
}

bool IsUpscalerAvailable(std::string_view id) {
  if (id == "bilinear" || id == "cas" || id == "fsr") {
    return true;
  }
  std::lock_guard<std::mutex> lock(available_providers_mutex);
  return std::find(available_upscaler_ids.begin(), available_upscaler_ids.end(), id) !=
         available_upscaler_ids.end();
}

void SetAvailableFrameGenerators(std::vector<std::string> ids) {
  std::lock_guard<std::mutex> lock(available_providers_mutex);
  available_frame_generator_ids = std::move(ids);
}

bool IsFrameGeneratorAvailable(std::string_view id) {
  std::lock_guard<std::mutex> lock(available_providers_mutex);
  return std::find(available_frame_generator_ids.begin(), available_frame_generator_ids.end(),
                   id) != available_frame_generator_ids.end();
}

std::vector<UpscalerInfo> GetSpatialUpscalerInfos() {
  std::vector<UpscalerInfo> infos(3);
  infos[0].id = "bilinear";
  infos[0].name = "Bilinear";
  infos[1].id = "cas";
  infos[1].name = "AMD FidelityFX CAS";
  infos[1].version = "1.0";
  infos[2].id = "fsr";
  infos[2].name = "AMD FidelityFX Super Resolution 1";
  infos[2].version = "1.0";
  for (UpscalerInfo& info : infos) {
    info.kind = UpscalerKind::kSpatial;
    info.available = true;
  }
  return infos;
}

}  // namespace ui
}  // namespace rex
