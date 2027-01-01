/**
 * Clean-room Qualcomm Hexagon HTP NPU & Adreno Neural Fusion capability probe
 * and model-pack validator.
 */

#include <rex/ui/vulkan/npu_device_probe.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#include <unistd.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

std::string ToLowerAscii(std::string_view sv) {
  std::string out(sv);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool ContainsInsensitive(std::string_view haystack, std::string_view needle) {
  if (needle.empty()) return true;
  return ToLowerAscii(haystack).find(ToLowerAscii(needle)) != std::string::npos;
}

bool FileExistsNonEmpty(const std::filesystem::path& p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec) && std::filesystem::file_size(p, ec) > 0;
}

bool ParseJsonUint(const std::string& text, const char* key, uint32_t& out) {
  const std::string pat = std::string("\"") + key + "\"\\s*:\\s*([0-9]+)";
  std::smatch m;
  if (std::regex_search(text, m, std::regex(pat))) {
    out = static_cast<uint32_t>(std::strtoul(m[1].str().c_str(), nullptr, 10));
    return true;
  }
  return false;
}

bool ParseJsonString(const std::string& text, const char* key, std::string& out) {
  const std::string pat = std::string("\"") + key + "\"\\s*:\\s*\"([^\"]+)\"";
  std::smatch m;
  if (std::regex_search(text, m, std::regex(pat))) {
    out = m[1].str();
    return true;
  }
  return false;
}

std::string ReadEnvString(const char* name) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string{};
}

#if defined(__ANDROID__)
std::string ReadAndroidProp(const char* name) {
  char buf[PROP_VALUE_MAX] = {};
  const int len = __system_property_get(name, buf);
  return (len > 0) ? std::string(buf, size_t(len)) : std::string{};
}
#endif

}  // namespace

const char* HexagonArchName(HexagonArch arch) noexcept {
  switch (arch) {
    case HexagonArch::kV73:
      return "V73";
    case HexagonArch::kV75:
      return "V75";
    case HexagonArch::kV79:
      return "V79";
    case HexagonArch::kV81:
      return "V81";
    case HexagonArch::kV85:
      return "V85";
    default:
      return "unknown";
  }
}

const char* HexagonQnnStubLibraryName(HexagonArch arch) noexcept {
  switch (arch) {
    case HexagonArch::kV73:
      return "libQnnHtpV73Stub.so";
    case HexagonArch::kV75:
      return "libQnnHtpV75Stub.so";
    case HexagonArch::kV79:
      return "libQnnHtpV79Stub.so";
    case HexagonArch::kV81:
      return "libQnnHtpV81Stub.so";
    case HexagonArch::kV85:
      return "libQnnHtpV85Stub.so";
    default:
      return "";
  }
}

const char* HexagonQnnSkelLibraryName(HexagonArch arch) noexcept {
  switch (arch) {
    case HexagonArch::kV73:
      return "libQnnHtpV73Skel.so";
    case HexagonArch::kV75:
      return "libQnnHtpV75Skel.so";
    case HexagonArch::kV79:
      return "libQnnHtpV79Skel.so";
    case HexagonArch::kV81:
      return "libQnnHtpV81Skel.so";
    case HexagonArch::kV85:
      return "libQnnHtpV85Skel.so";
    default:
      return "";
  }
}

HexagonArch DetectHexagonArchFromSocModel(std::string_view soc_model,
                                          std::string_view gpu_model) noexcept {
  // Snapdragon 8 Elite Gen 6+ (Adreno 845 / 850) -> Hexagon V85
  if (ContainsInsensitive(soc_model, "SM8950") || ContainsInsensitive(gpu_model, "850") ||
      ContainsInsensitive(gpu_model, "845")) {
    return HexagonArch::kV85;
  }
  // Snapdragon 8 Elite Gen 5 (SM8850 / Adreno 840) -> Hexagon V81
  if (ContainsInsensitive(soc_model, "SM8850") || ContainsInsensitive(gpu_model, "840")) {
    return HexagonArch::kV81;
  }
  // Snapdragon 8 Gen Elite (SM8750 / Adreno 830) -> Hexagon V79
  if (ContainsInsensitive(soc_model, "SM8750") || ContainsInsensitive(soc_model, "QCS8750") ||
      ContainsInsensitive(soc_model, "8 ELITE") || ContainsInsensitive(gpu_model, "830") ||
      ContainsInsensitive(gpu_model, "ADRENO (TM) 8")) {
    return HexagonArch::kV79;
  }
  // Snapdragon 8 Gen 3 (SM8650 / Adreno 750) -> Hexagon V75
  if (ContainsInsensitive(soc_model, "SM8650") || ContainsInsensitive(soc_model, "QCS8650") ||
      ContainsInsensitive(gpu_model, "750")) {
    return HexagonArch::kV75;
  }
  // Snapdragon 8 Gen 2 (SM8550 / QCS8550 / Adreno 740) -> Hexagon V73
  if (ContainsInsensitive(soc_model, "SM8550") || ContainsInsensitive(soc_model, "QCS8550") ||
      ContainsInsensitive(soc_model, "SM8635") || ContainsInsensitive(gpu_model, "740")) {
    return HexagonArch::kV73;
  }
  return HexagonArch::kUnknown;
}

std::filesystem::path DefaultNpuRootDir() {
  const std::string state_root = ReadEnvString("PINYON_SHIFT_STATE_ROOT");
  if (!state_root.empty()) {
    return std::filesystem::path(state_root) / "npu";
  }
  return std::filesystem::path("npu");
}

std::filesystem::path DefaultNpuRuntimeDir() { return DefaultNpuRootDir() / "runtime"; }

std::filesystem::path DefaultNpuModelsDir() { return DefaultNpuRootDir() / "models"; }

NpuModelPack ValidateModelPackFile(const std::filesystem::path& path, uint32_t expected_in_w,
                                   uint32_t expected_in_h, uint32_t expected_in_c) {
  NpuModelPack pack{};
  pack.path = path.string();
  pack.name = path.filename().string();

  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    pack.error = "model pack file does not exist";
    return pack;
  }
  const uintmax_t fsize = std::filesystem::file_size(path, ec);
  if (ec || fsize < 32u) {
    pack.error = "model pack file is truncated (< 32 bytes)";
    return pack;
  }

  const std::string lower_name = ToLowerAscii(pack.name);
  const bool is_qnn = lower_name.size() > 8 &&
                      lower_name.compare(lower_name.size() - 8, 8, ".qnn.bin") == 0;
  const bool is_npuw = lower_name.size() > 5 &&
                       lower_name.compare(lower_name.size() - 5, 5, ".npuw") == 0;
  const bool is_tflite = lower_name.size() > 7 &&
                         lower_name.compare(lower_name.size() - 7, 7, ".tflite") == 0;
  if (!is_qnn && !is_npuw && !is_tflite) {
    pack.error = "unsupported model pack extension (expected .qnn.bin, .npuw, or .tflite)";
    return pack;
  }
  pack.format = is_qnn ? "qnn_bin" : (is_npuw ? "npuw" : "tflite");

  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    pack.error = "failed to open model pack file";
    return pack;
  }
  uint8_t header[32] = {};
  ifs.read(reinterpret_cast<char*>(header), sizeof(header));
  if (ifs.gcount() < 16) {
    pack.error = "failed to read model pack header";
    return pack;
  }

  if (is_tflite) {
    // TFLite FlatBuffer file identifier "TFL3" sits at byte offset 4..7.
    if (std::memcmp(header + 4, "TFL3", 4) != 0) {
      pack.error = "corrupt .tflite header (missing TFL3 FlatBuffer magic)";
      return pack;
    }
  } else if (is_npuw) {
    // Portable W8A8 weight pack compiled on-device via libQnnHtpPrepare.so for
    // any Hexagon architecture (V73/V75/V79/V81/V85) and resolution.
    const bool magic_sr =
        (std::memcmp(header, "QSR2", 4) == 0) || (std::memcmp(header, "QSRW", 4) == 0);
    const bool magic_fg =
        (std::memcmp(header, "QFG2", 4) == 0) || (std::memcmp(header, "FGFW", 4) == 0);
    if (!magic_sr && !magic_fg) {
      pack.error = "corrupt .npuw header (expected QSR2/QFG2 portable weight magic)";
      return pack;
    }
  } else {
    // PinyonShift QNN model-pack container magic ("QNNB" wrapping raw
    // qnn-context-binary-generator payload + metadata, or "QNNC"/"\x7fELF").
    // Raw uncontainerized QAIRT context binaries require libQnnSystem.so
    // (QnnSystemContext_getBinaryInfo) in Phase 2.
    const bool magic_qnnb = (std::memcmp(header, "QNNB", 4) == 0);
    const bool magic_qnnc = (std::memcmp(header, "QNNC", 4) == 0);
    const bool magic_elf = (header[0] == 0x7Fu && header[1] == 'E' && header[2] == 'L' &&
                            header[3] == 'F');
    if (!magic_qnnb && !magic_qnnc && !magic_elf) {
      pack.error =
          "corrupt .qnn.bin header (expected PinyonShift QNNB container or QNNC/ELF header)";
      return pack;
    }
  }

  // Infer default role from filename unless overridden by sibling manifest JSON.
  if (ContainsInsensitive(lower_name, "fg") || ContainsInsensitive(lower_name, "flow") ||
      ContainsInsensitive(lower_name, "rife") || ContainsInsensitive(lower_name, "ifrnet")) {
    pack.role = "fg";
  } else {
    pack.role = "sr";
  }
  pack.scale_factor = (pack.role == "sr") ? 2u : 1u;
  pack.input_channels = (pack.role == "fg") ? 8u : 3u;
  pack.output_channels = 3u;

  // Optional sibling manifest JSON (<model>.json) carries explicit tensor dims.
  std::filesystem::path manifest_path = path;
  manifest_path += ".json";
  if (std::filesystem::is_regular_file(manifest_path, ec)) {
    std::ifstream mfs(manifest_path);
    if (mfs) {
      std::string json((std::istreambuf_iterator<char>(mfs)), std::istreambuf_iterator<char>());
      ParseJsonString(json, "role", pack.role);
      ParseJsonUint(json, "scale_factor", pack.scale_factor);
      ParseJsonUint(json, "input_width", pack.input_width);
      ParseJsonUint(json, "input_height", pack.input_height);
      ParseJsonUint(json, "input_channels", pack.input_channels);
      ParseJsonUint(json, "output_channels", pack.output_channels);
    }
  }

  if (expected_in_w > 0 && pack.input_width > 0 && pack.input_width != expected_in_w) {
    pack.error = "tensor input_width mismatch (expected " + std::to_string(expected_in_w) +
                 ", got " + std::to_string(pack.input_width) + ")";
    return pack;
  }
  if (expected_in_h > 0 && pack.input_height > 0 && pack.input_height != expected_in_h) {
    pack.error = "tensor input_height mismatch (expected " + std::to_string(expected_in_h) +
                 ", got " + std::to_string(pack.input_height) + ")";
    return pack;
  }
  if (expected_in_c > 0 && pack.input_channels > 0 && pack.input_channels != expected_in_c) {
    pack.error = "tensor input_channels mismatch (expected " + std::to_string(expected_in_c) +
                 ", got " + std::to_string(pack.input_channels) + ")";
    return pack;
  }

  pack.valid = true;
  return pack;
}

std::vector<NpuModelPack> DiscoverNpuModelPacks(const std::filesystem::path& models_dir,
                                                std::string_view role_filter) {
  std::vector<NpuModelPack> found;
  std::error_code ec;
  if (!std::filesystem::is_directory(models_dir, ec)) {
    return found;
  }
  for (const auto& entry : std::filesystem::directory_iterator(models_dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const std::string lower = ToLowerAscii(entry.path().filename().string());
    const bool is_model =
        (lower.size() > 8 && lower.compare(lower.size() - 8, 8, ".qnn.bin") == 0) ||
        (lower.size() > 5 && lower.compare(lower.size() - 5, 5, ".npuw") == 0) ||
        (lower.size() > 7 && lower.compare(lower.size() - 7, 7, ".tflite") == 0);
    if (!is_model) continue;
    NpuModelPack pack = ValidateModelPackFile(entry.path());
    if (!pack.valid) {
      REXLOG_WARN("NPU model pack '{}' rejected: {}", pack.name, pack.error);
      continue;
    }
    if (!role_filter.empty() && pack.role != role_filter) {
      continue;
    }
    found.push_back(std::move(pack));
  }
  auto fmt_rank = [](const std::string& f) -> int {
    if (f == "qnn_bin") return 0;
    if (f == "npuw") return 1;
    return 2;
  };
  std::sort(found.begin(), found.end(), [&](const NpuModelPack& a, const NpuModelPack& b) {
    const int ra = fmt_rank(a.format);
    const int rb = fmt_rank(b.format);
    if (ra != rb) return ra < rb;
    return a.name < b.name;
  });
  return found;
}

NpuCapabilities ProbeNpuCapabilities(const VulkanDevice* device,
                                     const std::filesystem::path& runtime_search_root) {
  NpuCapabilities caps{};
  if (device) {
    caps.gpu_model = device->properties().deviceName;
    caps.vk_ahwb_external_memory =
        device->extensions().ext_ANDROID_external_memory_android_hardware_buffer;
    caps.vk_external_memory_fd = device->extensions().ext_KHR_external_memory_fd;
    caps.vk_external_semaphore_fd = device->extensions().ext_KHR_external_semaphore_fd;
    caps.vk_qcom_tile_memory_heap = device->extensions().ext_QCOM_tile_memory_heap;
    caps.vk_qcom_image_processing = device->extensions().ext_QCOM_image_processing;
  }

#if defined(__ANDROID__)
  caps.soc_model = ReadAndroidProp("ro.soc.model");
  if (caps.soc_model.empty()) {
    caps.soc_model = ReadAndroidProp("ro.board.platform");
  }
  caps.has_cdsprpc = (access("/vendor/lib64/libcdsprpc.so", R_OK) == 0);
  caps.has_fastrpc_cdsp = (access("/dev/fastrpc-cdsp", R_OK) == 0);
#else
  caps.soc_model = ReadEnvString("PINYON_SHIFT_SOC_MODEL");
#endif
  if (caps.gpu_model.empty()) {
    caps.gpu_model = ReadEnvString("PINYON_SHIFT_ADRENO_MODEL");
  }
  caps.arch = DetectHexagonArchFromSocModel(caps.soc_model, caps.gpu_model);
  caps.arch_name = HexagonArchName(caps.arch);

  std::vector<std::filesystem::path> search_dirs;
  if (!runtime_search_root.empty()) {
    search_dirs.push_back(runtime_search_root);
  }
  const std::string extra_dir = ReadEnvString("PINYON_SHIFT_NPU_RUNTIME_DIR");
  if (!extra_dir.empty()) {
    search_dirs.emplace_back(extra_dir);
  }
  const std::string native_lib_dir = ReadEnvString("PINYON_SHIFT_NATIVE_LIB_DIR");
  if (!native_lib_dir.empty()) {
    search_dirs.emplace_back(native_lib_dir);
  }
  search_dirs.push_back(DefaultNpuRuntimeDir());
#if defined(__ANDROID__)
  search_dirs.emplace_back("/vendor/lib64");
#endif

  const char* stub_name = HexagonQnnStubLibraryName(caps.arch);
  const char* skel_name = HexagonQnnSkelLibraryName(caps.arch);
  for (const auto& dir : search_dirs) {
    if (!caps.has_qnn_htp && FileExistsNonEmpty(dir / "libQnnHtp.so")) {
      const bool has_stub =
          (stub_name[0] == '\0') || FileExistsNonEmpty(dir / stub_name);
      if (has_stub) {
        caps.has_qnn_htp = true;
        caps.qnn_runtime_dir = dir.string();
      }
    }
    if (!caps.has_qnn_skel && skel_name[0] != '\0' && FileExistsNonEmpty(dir / skel_name)) {
      caps.has_qnn_skel = true;
      caps.qnn_skel_dir = dir.string();
    }
    if (!caps.has_litert_qualcomm &&
        FileExistsNonEmpty(dir / "libLiteRtDispatch_Qualcomm.so")) {
      caps.has_litert_qualcomm = true;
      caps.litert_runtime_dir = dir.string();
    }
    if (!caps.has_anf && FileExistsNonEmpty(dir / "libanf.so")) {
      caps.has_anf = true;
      caps.anf_lib_path = (dir / "libanf.so").string();
    }
  }
#if defined(__ANDROID__)
  if (!caps.has_qnn_skel && skel_name[0] != '\0') {
    for (const char* dsp_dir : {"/vendor/dsp/cdsp", "/vendor/lib/rfsa/adsp"}) {
      if (FileExistsNonEmpty(std::filesystem::path(dsp_dir) / skel_name)) {
        caps.has_qnn_skel = true;
        caps.qnn_skel_dir = dsp_dir;
        break;
      }
    }
  }
#endif

  // Construct clear, honest unavailability explanations.
  if (caps.arch == HexagonArch::kUnknown) {
    caps.unavailable_reason_qnn =
        "Requires Qualcomm Snapdragon 8 Gen 2/3/Elite+ (Hexagon HTP V73/V75/V79/V81/V85)";
  } else if (!caps.has_cdsprpc && !caps.has_fastrpc_cdsp) {
    caps.unavailable_reason_qnn =
        "Qualcomm FastRPC CDSP (/vendor/lib64/libcdsprpc.so) unavailable on this device";
  } else if (!caps.has_qnn_htp && !caps.has_litert_qualcomm) {
    caps.unavailable_reason_qnn =
        "Install QNN HTP runtime (libQnnHtp.so + " + std::string(stub_name) +
        ") in npu/runtime/ and a model pack in npu/models/";
  } else if (caps.has_qnn_htp && !caps.has_qnn_skel && skel_name[0] != '\0') {
    caps.unavailable_reason_qnn =
        "Downloading/missing Hexagon DSP skel (" + std::string(skel_name) +
        ") in npu/runtime/ (falling back to GPU)";
  }

  const bool is_anf_arch =
      (caps.arch == HexagonArch::kV79 || caps.arch == HexagonArch::kV81 ||
       caps.arch == HexagonArch::kV85);
  if (!is_anf_arch) {
    caps.unavailable_reason_anf =
        "Requires Adreno 840/845/850 (Snapdragon 8 Elite Gen 5/6+) + libanf.so";
  } else if (!caps.has_anf) {
    caps.unavailable_reason_anf =
        "Install libanf.so (Qualcomm Adreno Neural Fusion SDK) in npu/runtime/";
  }

  return caps;
}

std::string_view ResolveUpscalerFallbackId(std::string_view requested_id, bool available) noexcept {
  if (available) return requested_id;
  if (requested_id == "qnn_sr" || requested_id == "anf_sr") {
    return "sgsr2";
  }
  return {};
}

std::string_view ResolveFrameGenFallbackId(std::string_view requested_id, bool available) noexcept {
  if (available) return requested_id;
  if (requested_id == "qnn_fg" || requested_id == "anf_fg") {
    return "mvfg";
  }
  return {};
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
