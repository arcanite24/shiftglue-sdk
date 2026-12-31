#pragma once
/**
 * Clean-room Qualcomm Hexagon HTP NPU & Adreno Neural Fusion capability probe
 * and model-pack validator (zero compile-time proprietary runtime dependencies).
 */

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace rex {
namespace ui {
namespace vulkan {

class VulkanDevice;

enum class HexagonArch : uint8_t {
  kUnknown = 0,
  kV73 = 73,  // Snapdragon 8 Gen 2 (SM8550 / QCS8550 / Adreno 740)
  kV75 = 75,  // Snapdragon 8 Gen 3 (SM8650 / Adreno 750)
  kV79 = 79,  // Snapdragon 8 Gen Elite (SM8750 / Adreno 830)
  kV81 = 81,  // Snapdragon 8 Elite Gen 5 (SM8850 / Adreno 840)
  kV85 = 85,  // Snapdragon 8 Elite Gen 6+ (Adreno 845 / 850)
};

const char* HexagonArchName(HexagonArch arch) noexcept;
const char* HexagonQnnStubLibraryName(HexagonArch arch) noexcept;
const char* HexagonQnnSkelLibraryName(HexagonArch arch) noexcept;

// Pure SoC/GPU string classifier (testable on desktop without Android sysfs).
HexagonArch DetectHexagonArchFromSocModel(std::string_view soc_model,
                                          std::string_view gpu_model = {}) noexcept;

struct NpuModelPack {
  std::string name;
  std::string path;
  std::string format;  // "qnn_bin" or "tflite"
  std::string role;    // "sr" or "fg"
  uint32_t scale_factor = 0;
  uint32_t input_width = 0;
  uint32_t input_height = 0;
  uint32_t input_channels = 0;
  uint32_t output_channels = 0;
  bool valid = false;
  std::string error;
};

struct NpuCapabilities {
  HexagonArch arch = HexagonArch::kUnknown;
  std::string soc_model;
  std::string gpu_model;
  std::string arch_name = "unknown";

  bool has_cdsprpc = false;          // /vendor/lib64/libcdsprpc.so
  bool has_fastrpc_cdsp = false;     // /dev/fastrpc-cdsp
  bool has_qnn_htp = false;          // libQnnHtp.so + arch stub
  std::string qnn_runtime_dir;
  bool has_qnn_skel = false;         // libQnnHtpVxxSkel.so on ADSP search path
  std::string qnn_skel_dir;
  bool has_litert_qualcomm = false;  // libLiteRtDispatch_Qualcomm.so
  std::string litert_runtime_dir;
  bool has_anf = false;              // libanf.so (Adreno Neural Fusion)
  std::string anf_lib_path;

  bool vk_ahwb_external_memory = false;
  bool vk_external_memory_fd = false;
  bool vk_external_semaphore_fd = false;
  bool vk_qcom_tile_memory_heap = false;
  bool vk_qcom_image_processing = false;

  std::string unavailable_reason_qnn;
  std::string unavailable_reason_anf;
};

// Default state-root-relative NPU directories (<state_root>/npu/runtime and
// <state_root>/npu/models), reading PINYON_SHIFT_STATE_ROOT when set.
std::filesystem::path DefaultNpuRootDir();
std::filesystem::path DefaultNpuRuntimeDir();
std::filesystem::path DefaultNpuModelsDir();

// Validates a .qnn.bin or .tflite model file and optional sibling .json
// manifest against expected tensor dimensions (0 = wildcard). Rejects corrupt
// or truncated binaries and mismatched dimensions loudly in out.error.
NpuModelPack ValidateModelPackFile(const std::filesystem::path& path,
                                   uint32_t expected_in_w = 0,
                                   uint32_t expected_in_h = 0,
                                   uint32_t expected_in_c = 0);

// Scans models_dir for valid .qnn.bin / .tflite model packs. role_filter may
// be empty, "sr", or "fg".
std::vector<NpuModelPack> DiscoverNpuModelPacks(const std::filesystem::path& models_dir,
                                                std::string_view role_filter = {});

// Probes Qualcomm Hexagon HTP, FastRPC, QNN/LiteRT runtime libraries,
// libanf.so, and Vulkan external-memory/sync extensions.
NpuCapabilities ProbeNpuCapabilities(const VulkanDevice* device,
                                     const std::filesystem::path& runtime_search_root = {});

// Pure fallback target resolver for NPU/ANF providers when unavailable.
std::string_view ResolveUpscalerFallbackId(std::string_view requested_id, bool available) noexcept;
std::string_view ResolveFrameGenFallbackId(std::string_view requested_id, bool available) noexcept;

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
