/**
 * Clean-room Qualcomm QNN HTP / LiteRT NPU runtime loader & async execution
 * backend. Dynamically loads libQnnHtp.so (via QnnInterface_getProviders v2
 * vtable) and optional libQnnSystem.so (via QnnSystemInterface_getProviders)
 * via dlopen() so zero proprietary blobs exist at compile time. Supports
 * zero-copy DMA-BUF / ION tensor binding via QnnMem_register with raw-buffer
 * fallback and strict handle-gated execution.
 */

#include <rex/ui/vulkan/qnn_htp_backend.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include <rex/logging.h>

#if defined(__ANDROID__) || defined(__linux__)
#include <dlfcn.h>
#include <poll.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

// Process-wide timestamp of last HTP graph execution so one idle backend
// instance never drops the DSP voltage corner while another instance is active.
std::atomic<int64_t> g_last_htp_exec_ns{0};

int64_t MonoNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void PinWorkerOffPrimeCores() {
#if defined(__ANDROID__)
  long ncpu = sysconf(_SC_NPROCESSORS_CONF);
  if (ncpu <= 2 || ncpu > 64) return;
  std::vector<long> max_khz(static_cast<size_t>(ncpu), 0);
  long peak_khz = 0;
  for (long i = 0; i < ncpu; ++i) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) +
                    "/cpufreq/cpuinfo_max_freq");
    long khz = 0;
    if (f >> khz) {
      max_khz[static_cast<size_t>(i)] = khz;
      if (khz > peak_khz) peak_khz = khz;
    }
  }
  if (peak_khz <= 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  int added = 0;
  for (long i = 0; i < ncpu; ++i) {
    if (max_khz[static_cast<size_t>(i)] > 0 &&
        max_khz[static_cast<size_t>(i)] < peak_khz - 100000) {
      CPU_SET(static_cast<int>(i), &set);
      ++added;
    }
  }
  if (added > 0) {
    sched_setaffinity(0, sizeof(set), &set);
  }
#endif
}

struct PortableLayerPack {
  uint32_t kh = 0;
  uint32_t kw = 0;
  uint32_t cin = 0;
  uint32_t cout = 0;
  float w_scale = 0.0f;
  int32_t w_offset = 0;
  float b_scale = 0.0f;
  int32_t b_offset = 0;
  float out_scale = 0.0f;
  int32_t out_offset = 0;
  uint32_t has_relu = 0;
  uint32_t has_anchor_skip = 0;
  std::vector<int8_t> weights;
  std::vector<int32_t> bias;
};

bool LoadPortableWeightPack(const std::filesystem::path& path, char magic_out[5],
                            uint32_t& dts_mode, std::vector<PortableLayerPack>& layers) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  ifs.read(magic_out, 4);
  magic_out[4] = '\0';
  uint32_t num_layers = 0;
  ifs.read(reinterpret_cast<char*>(&num_layers), 4);
  ifs.read(reinterpret_cast<char*>(&dts_mode), 4);
  if (!ifs || num_layers == 0 || num_layers > 64u) return false;
  layers.resize(num_layers);
  for (uint32_t i = 0; i < num_layers; ++i) {
    auto& ly = layers[i];
    ifs.read(reinterpret_cast<char*>(&ly.kh), 4);
    ifs.read(reinterpret_cast<char*>(&ly.kw), 4);
    ifs.read(reinterpret_cast<char*>(&ly.cin), 4);
    ifs.read(reinterpret_cast<char*>(&ly.cout), 4);
    ifs.read(reinterpret_cast<char*>(&ly.w_scale), 4);
    ifs.read(reinterpret_cast<char*>(&ly.w_offset), 4);
    ifs.read(reinterpret_cast<char*>(&ly.b_scale), 4);
    ifs.read(reinterpret_cast<char*>(&ly.b_offset), 4);
    ifs.read(reinterpret_cast<char*>(&ly.out_scale), 4);
    ifs.read(reinterpret_cast<char*>(&ly.out_offset), 4);
    ifs.read(reinterpret_cast<char*>(&ly.has_relu), 4);
    ifs.read(reinterpret_cast<char*>(&ly.has_anchor_skip), 4);
    if (!ifs || ly.kh == 0 || ly.kw == 0 || ly.cin == 0 || ly.cout == 0 || ly.kh > 15u ||
        ly.kw > 15u || ly.cin > 512u || ly.cout > 512u) {
      return false;
    }
    const size_t w_count = size_t(ly.kh) * size_t(ly.kw) * size_t(ly.cin) * size_t(ly.cout);
    ly.weights.resize(w_count);
    ly.bias.resize(ly.cout);
    ifs.read(reinterpret_cast<char*>(ly.weights.data()), static_cast<std::streamsize>(w_count));
    ifs.read(reinterpret_cast<char*>(ly.bias.data()),
             static_cast<std::streamsize>(ly.bias.size() * sizeof(int32_t)));
  }
  return ifs.good();
}

const char* PowerProfileName(QnnHtpPowerProfile p) noexcept {
  switch (p) {
    case QnnHtpPowerProfile::kAsyncEco:
      return "async_eco";
    case QnnHtpPowerProfile::kAsyncMid:
      return "async_mid";
    case QnnHtpPowerProfile::kBalanced:
      return "balanced";
    case QnnHtpPowerProfile::kIdle:
      return "idle";
    default:
      return "unknown";
  }
}

using PfnLiteRtGetDispatchApi = int32_t (*)(void* out_api);

void AppendAdspDir(std::string& path_list, const std::string& dir) {
  if (dir.empty()) return;
  if (path_list.find(dir) != std::string::npos) return;
  if (!path_list.empty()) path_list += ";";
  path_list += dir;
}

void ConfigureAdspLibraryPath(const NpuCapabilities& caps) {
#if defined(__ANDROID__)
  std::string updated;
  AppendAdspDir(updated, caps.qnn_skel_dir);
  AppendAdspDir(updated, caps.qnn_runtime_dir);
  AppendAdspDir(updated, DefaultNpuRuntimeDir().string());
  if (const char* native_dir = std::getenv("PINYON_SHIFT_NATIVE_LIB_DIR");
      native_dir && *native_dir) {
    AppendAdspDir(updated, native_dir);
  }
  if (const char* cur = std::getenv("ADSP_LIBRARY_PATH"); cur && *cur) {
    AppendAdspDir(updated, cur);
  }
  AppendAdspDir(updated, "/vendor/lib/rfsa/adsp");
  AppendAdspDir(updated, "/vendor/dsp/cdsp");
  AppendAdspDir(updated, "/system/lib/rfsa/adsp");
  setenv("ADSP_LIBRARY_PATH", updated.c_str(), 1);
#else
  (void)caps;
#endif
}

#if defined(__ANDROID__)
void* OpenQnnSharedLib(const std::string& runtime_dir, const char* filename) {
  if (!runtime_dir.empty()) {
    const std::string full = (std::filesystem::path(runtime_dir) / filename).string();
    if (void* h = dlopen(full.c_str(), RTLD_NOW | RTLD_LOCAL)) {
      return h;
    }
  }
  return dlopen(filename, RTLD_NOW | RTLD_LOCAL);
}

bool ResolveQnnV2Interface(void* lib_handle, qnn_abi::InterfaceV2Table* out_table,
                           std::string* out_version_str, std::string* out_error) {
  auto get_providers = reinterpret_cast<qnn_abi::PfnInterfaceGetProviders>(
      dlsym(lib_handle, "QnnInterface_getProviders"));
  if (!get_providers) {
    if (out_error) *out_error = "libQnnHtp.so missing QnnInterface_getProviders symbol";
    return false;
  }
  const qnn_abi::InterfaceRecord** providers = nullptr;
  uint32_t num_providers = 0;
  const qnn_abi::ErrorHandle rc = get_providers(&providers, &num_providers);
  if (rc != qnn_abi::kSuccess || num_providers == 0 || !providers) {
    if (out_error) {
      *out_error = "QnnInterface_getProviders returned 0 providers (rc=" + std::to_string(rc) + ")";
    }
    return false;
  }

  const qnn_abi::InterfaceRecord* best = nullptr;
  for (uint32_t i = 0; i < num_providers; ++i) {
    if (!providers[i]) continue;
    if (providers[i]->api_version.core_api_version.major == qnn_abi::kCoreApiMajorV2) {
      if (!best || providers[i]->api_version.core_api_version.minor >
                       best->api_version.core_api_version.minor) {
        best = providers[i];
      }
    }
  }
  if (!best) {
    if (out_error) *out_error = "libQnnHtp.so exposed no QNN Core API v2.x provider";
    return false;
  }
  *out_table = best->v2;
  if (out_version_str) {
    const auto& v = best->api_version.core_api_version;
    *out_version_str =
        std::to_string(v.major) + "." + std::to_string(v.minor) + "." + std::to_string(v.patch);
  }
  if (!out_table->backend_create || !out_table->backend_free ||
      !out_table->context_create_from_binary || !out_table->context_free ||
      !out_table->graph_retrieve || !out_table->graph_execute) {
    if (out_error) {
      *out_error = "QNN v2 provider vtable missing required backend/context/graph pointers";
    }
    return false;
  }
  return true;
}

QnnTensorSpec CopyTensorSpec(const qnn_abi::Tensor& src, uint32_t fallback_type) {
  QnnTensorSpec spec{};
  const qnn_abi::TensorV1& v1 = src.v1;
  spec.id = v1.id;
  spec.name = v1.name ? std::string(v1.name) : std::string{};
  spec.type = (v1.type != qnn_abi::kTensorTypeUndefined) ? v1.type : fallback_type;
  spec.data_format = v1.data_format;
  spec.data_type = v1.data_type;
  spec.quantize_params = v1.quantize_params;
  if (v1.dimensions && v1.rank > 0 && v1.rank <= 8u) {
    spec.dims.assign(v1.dimensions, v1.dimensions + v1.rank);
  }
  return spec;
}

bool ExtractGraphMetadataWithSystemLib(void* sys_handle, const uint8_t* payload_ptr,
                                       uint64_t payload_size, std::string* out_graph_name,
                                       std::vector<QnnTensorSpec>* out_inputs,
                                       std::vector<QnnTensorSpec>* out_outputs,
                                       std::string* out_error) {
  auto get_sys_providers = reinterpret_cast<qnn_abi::PfnSystemInterfaceGetProviders>(
      dlsym(sys_handle, "QnnSystemInterface_getProviders"));
  if (!get_sys_providers) {
    return false;
  }
  const qnn_abi::SystemInterfaceRecord** providers = nullptr;
  uint32_t num_providers = 0;
  if (get_sys_providers(&providers, &num_providers) != qnn_abi::kSuccess || num_providers == 0 ||
      !providers || !providers[0]) {
    return false;
  }
  const auto& v1 = providers[0]->v1;
  if (!v1.system_context_create || !v1.system_context_get_binary_info || !v1.system_context_free) {
    return false;
  }
  qnn_abi::SystemContextHandle sys_ctx = nullptr;
  if (v1.system_context_create(&sys_ctx) != qnn_abi::kSuccess || !sys_ctx) {
    return false;
  }
  const qnn_abi::BinaryInfo* bin_info = nullptr;
  uint32_t bin_info_size = 0;
  const qnn_abi::ErrorHandle rc = v1.system_context_get_binary_info(
      sys_ctx, const_cast<uint8_t*>(payload_ptr), payload_size, &bin_info, &bin_info_size);
  if (rc != qnn_abi::kSuccess || !bin_info) {
    v1.system_context_free(sys_ctx);
    if (out_error) {
      *out_error =
          "libQnnSystem rejected QNN context binary payload (rc=" + std::to_string(rc) + ")";
    }
    return false;
  }

  uint32_t num_graphs = 0;
  const qnn_abi::GraphInfo* graphs = nullptr;
  if (bin_info->version == qnn_abi::kBinaryInfoV1) {
    num_graphs = bin_info->v1.num_graphs;
    graphs = bin_info->v1.graphs;
  } else if (bin_info->version == qnn_abi::kBinaryInfoV2) {
    num_graphs = bin_info->v2.num_graphs;
    graphs = bin_info->v2.graphs;
  } else if (bin_info->version == qnn_abi::kBinaryInfoV3) {
    num_graphs = bin_info->v3.num_graphs;
    graphs = bin_info->v3.graphs;
  }

  if (num_graphs > 0 && graphs) {
    const qnn_abi::GraphInfo& g = graphs[0];
    const char* gname = nullptr;
    uint32_t n_in = 0;
    const qnn_abi::Tensor* ins = nullptr;
    uint32_t n_out = 0;
    const qnn_abi::Tensor* outs = nullptr;
    if (g.version == qnn_abi::kGraphInfoV1) {
      gname = g.v1.graph_name;
      n_in = g.v1.num_graph_inputs;
      ins = g.v1.graph_inputs;
      n_out = g.v1.num_graph_outputs;
      outs = g.v1.graph_outputs;
    } else if (g.version == qnn_abi::kGraphInfoV2) {
      gname = g.v2.graph_name;
      n_in = g.v2.num_graph_inputs;
      ins = g.v2.graph_inputs;
      n_out = g.v2.num_graph_outputs;
      outs = g.v2.graph_outputs;
    } else if (g.version == qnn_abi::kGraphInfoV3) {
      gname = g.v3.graph_name;
      n_in = g.v3.num_graph_inputs;
      ins = g.v3.graph_inputs;
      n_out = g.v3.num_graph_outputs;
      outs = g.v3.graph_outputs;
    }
    if (gname && *gname && out_graph_name) {
      *out_graph_name = gname;
    }
    if (out_inputs && ins && n_in > 0 && n_in <= 16u) {
      out_inputs->clear();
      for (uint32_t i = 0; i < n_in; ++i) {
        out_inputs->push_back(CopyTensorSpec(ins[i], qnn_abi::kTensorTypeAppWrite));
      }
    }
    if (out_outputs && outs && n_out > 0 && n_out <= 16u) {
      out_outputs->clear();
      for (uint32_t i = 0; i < n_out; ++i) {
        out_outputs->push_back(CopyTensorSpec(outs[i], qnn_abi::kTensorTypeAppRead));
      }
    }
  }
  v1.system_context_free(sys_ctx);
  return true;
}
#endif

}  // namespace

QnnHtpBackend::~QnnHtpBackend() { Shutdown(); }

bool QnnHtpBackend::ProbeHtpRuntime(const NpuCapabilities& caps, std::string* details_out) {
#if defined(__ANDROID__)
  if (caps.arch == HexagonArch::kUnknown || !caps.has_qnn_htp) {
    if (details_out) {
      *details_out = caps.unavailable_reason_qnn.empty() ? "QNN HTP unavailable"
                                                         : caps.unavailable_reason_qnn;
    }
    return false;
  }
  ConfigureAdspLibraryPath(caps);
  void* lib = OpenQnnSharedLib(caps.qnn_runtime_dir, "libQnnHtp.so");
  if (!lib) {
    if (details_out) {
      const char* err = dlerror();
      *details_out = std::string("dlopen(libQnnHtp.so) failed: ") + (err ? err : "unknown");
    }
    return false;
  }
  qnn_abi::InterfaceV2Table ops{};
  std::string api_ver;
  std::string err;
  if (!ResolveQnnV2Interface(lib, &ops, &api_ver, &err)) {
    dlclose(lib);
    if (details_out) *details_out = err;
    return false;
  }
  qnn_abi::BackendHandle backend = nullptr;
  const qnn_abi::ErrorHandle brc = ops.backend_create(nullptr, nullptr, &backend);
  if (brc != qnn_abi::kSuccess || !backend) {
    dlclose(lib);
    if (details_out) {
      *details_out = "QnnBackend_create failed on Hexagon " + caps.arch_name + " (rc=" +
                     std::to_string(brc) + ")";
    }
    return false;
  }
  qnn_abi::DeviceHandle dev = nullptr;
  qnn_abi::ErrorHandle drc = qnn_abi::kSuccess;
  if (ops.device_create) {
    drc = ops.device_create(nullptr, nullptr, &dev);
    if (dev && ops.device_free) {
      ops.device_free(dev);
    }
  }
  ops.backend_free(backend);
  dlclose(lib);
  if (details_out) {
    *details_out = "QNN HTP API v" + api_ver + " ready on Hexagon " + caps.arch_name +
                   " (device_create rc=" + std::to_string(drc) +
                   ", skel=" + (caps.has_qnn_skel ? caps.qnn_skel_dir : "missing") + ")";
  }
  return true;
#else
  (void)caps;
  if (details_out) *details_out = "QNN HTP probe is Android-only";
  return false;
#endif
}

bool QnnHtpBackend::Initialize(const NpuCapabilities& caps,
                               const std::filesystem::path& model_path,
                               uint32_t expected_in_w, uint32_t expected_in_h,
                               uint32_t expected_in_c, std::string* error_out) {
  Shutdown();

  auto fail = [&](const std::string& msg) -> bool {
    Shutdown();
    if (error_out) *error_out = msg;
    REXLOG_INFO("QnnHtpBackend: {}", msg);
    return false;
  };

  // Validate model pack container / FlatBuffer header & tensor dimensions first
  // so corrupt or mismatched packs fail loudly on every platform.
  NpuModelPack pack = ValidateModelPackFile(model_path, expected_in_w, expected_in_h, expected_in_c);
  if (!pack.valid) {
    return fail("invalid model pack '" + model_path.string() + "': " + pack.error);
  }

  if (caps.arch == HexagonArch::kUnknown) {
    return fail(caps.unavailable_reason_qnn.empty()
                    ? "Qualcomm Hexagon HTP (V73/V75/V79/V81/V85) not detected"
                    : caps.unavailable_reason_qnn);
  }

#if defined(__ANDROID__)
  // Portable .npuw weight pack: compile once on-device via libQnnHtpPrepare.so
  // with O:3 + VTCM=8MB for the active Hexagon arch & resolution, and cache to
  // <stateRoot>/npu/cache/.
  std::filesystem::path effective_model_path = model_path;
  if (pack.format == "npuw" && caps.has_qnn_htp) {
    const uint32_t comp_w = expected_in_w ? expected_in_w : 960u;
    const uint32_t comp_h = expected_in_h ? expected_in_h : 540u;
    std::filesystem::path cached_bin;
    std::string comp_err;
    if (!CompilePortableWeightPackLocked(caps, model_path, comp_w, comp_h, &cached_bin,
                                         &comp_err)) {
      return fail(comp_err.empty() ? "on-device QNN HTP graph compilation failed" : comp_err);
    }
    effective_model_path = cached_bin;
    pack.format = "qnn_bin";
  }

  // Read validated model binary bytes into memory (max 256 MiB).
  std::ifstream ifs(effective_model_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return fail("failed to open validated model pack binary");
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0 || sz > 256 * 1024 * 1024) {
    return fail("model pack size out of bounds (max 256 MiB)");
  }
  ifs.seekg(0, std::ios::beg);
  model_bytes_.resize(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(model_bytes_.data()), sz)) {
    return fail("short read on model pack binary");
  }

  // Strip optional 16-byte PinyonShift "QNNB" container prefix if present to
  // obtain raw QAIRT context binary payload.
  const uint8_t* payload_ptr = model_bytes_.data();
  uint64_t payload_size = model_bytes_.size();
  if (pack.format == "qnn_bin" && payload_size > 16u && std::memcmp(payload_ptr, "QNNB", 4) == 0) {
    payload_ptr += 16u;
    payload_size -= 16u;
  }

  if (pack.format == "qnn_bin" && caps.has_qnn_htp) {
    ConfigureAdspLibraryPath(caps);
    qnn_lib_handle_ = OpenQnnSharedLib(caps.qnn_runtime_dir, "libQnnHtp.so");
    if (!qnn_lib_handle_) {
      const char* err = dlerror();
      return fail(std::string("dlopen(libQnnHtp.so) failed: ") + (err ? err : "unknown"));
    }

    std::string api_ver;
    std::string iface_err;
    if (!ResolveQnnV2Interface(qnn_lib_handle_, &qnn_ops_, &api_ver, &iface_err)) {
      return fail(iface_err);
    }

    // Optional libQnnSystem.so inspection extracts exact graph & tensor specs.
    qnn_sys_lib_handle_ = OpenQnnSharedLib(caps.qnn_runtime_dir, "libQnnSystem.so");
    if (qnn_sys_lib_handle_) {
      std::string sys_err;
      if (!ExtractGraphMetadataWithSystemLib(qnn_sys_lib_handle_, payload_ptr, payload_size,
                                             &graph_name_, &input_specs_, &output_specs_,
                                             &sys_err) &&
          !sys_err.empty()) {
        return fail(sys_err);
      }
    }

    const qnn_abi::ErrorHandle brc = qnn_ops_.backend_create(nullptr, nullptr, &qnn_backend_handle_);
    if (brc != qnn_abi::kSuccess || !qnn_backend_handle_) {
      return fail("QnnBackend_create failed on Hexagon " + caps.arch_name + " (rc=" +
                  std::to_string(brc) + ")");
    }
    if (qnn_ops_.device_create) {
      if (qnn_ops_.device_create(nullptr, nullptr, &qnn_device_handle_) != qnn_abi::kSuccess) {
        qnn_device_handle_ = nullptr;
      }
    }
    InitPerfInfrastructureLocked();
    if (has_power_config_id_) {
      ApplyPowerProfileLocked(desired_power_profile_);
    }
    const qnn_abi::ErrorHandle crc = qnn_ops_.context_create_from_binary(
        qnn_backend_handle_, qnn_device_handle_, nullptr, payload_ptr, payload_size,
        &qnn_context_handle_, nullptr);
    if (crc != qnn_abi::kSuccess || !qnn_context_handle_) {
      return fail("QnnContext_createFromBinary failed for " + pack.name + " (rc=" +
                  std::to_string(crc) + ")");
    }

    // Retrieve graph by inspected name first, then "main" or filename stem.
    const std::string stem = model_path.stem().stem().string();
    std::vector<std::string> candidate_names;
    if (!graph_name_.empty()) candidate_names.push_back(graph_name_);
    candidate_names.emplace_back("main");
    if (!stem.empty()) candidate_names.push_back(stem);
    for (const std::string& cand : candidate_names) {
      if (qnn_ops_.graph_retrieve(qnn_context_handle_, cand.c_str(), &qnn_graph_handle_) ==
              qnn_abi::kSuccess &&
          qnn_graph_handle_) {
        graph_name_ = cand;
        break;
      }
    }
    if (!qnn_graph_handle_) {
      return fail("QnnGraph_retrieve failed for graph '" + graph_name_ + "' / 'main' / '" + stem +
                  "'");
    }

    // Synthesize fallback single-input / single-output INT8 NHWC specs if
    // libQnnSystem.so was not present to inspect the binary metadata.
    if (input_specs_.empty()) {
      QnnTensorSpec in_spec{};
      in_spec.name = "input";
      in_spec.type = qnn_abi::kTensorTypeAppWrite;
      in_spec.data_type = qnn_abi::kDataTypeUfixedPoint8;
      in_spec.quantize_params.encoding_definition = qnn_abi::kDefinitionDefined;
      in_spec.quantize_params.quantization_encoding = qnn_abi::kQuantEncodingScaleOffset;
      in_spec.quantize_params.scale_offset = {1.0f / 255.0f, 0};
      in_spec.dims = {1u, pack.input_height ? pack.input_height : expected_in_h,
                      pack.input_width ? pack.input_width : expected_in_w,
                      pack.input_channels ? pack.input_channels : 4u};
      input_specs_.push_back(std::move(in_spec));
    }
    if (output_specs_.empty()) {
      QnnTensorSpec out_spec{};
      out_spec.name = "output";
      out_spec.type = qnn_abi::kTensorTypeAppRead;
      out_spec.data_type = qnn_abi::kDataTypeUfixedPoint8;
      out_spec.quantize_params.encoding_definition = qnn_abi::kDefinitionDefined;
      out_spec.quantize_params.quantization_encoding = qnn_abi::kQuantEncodingScaleOffset;
      out_spec.quantize_params.scale_offset = {1.0f / 255.0f, 0};
      const uint32_t scale = pack.scale_factor ? pack.scale_factor : 1u;
      out_spec.dims = {1u, (pack.input_height ? pack.input_height : expected_in_h) * scale,
                       (pack.input_width ? pack.input_width : expected_in_w) * scale, 4u};
      output_specs_.push_back(std::move(out_spec));
    }

    telemetry_.using_litert = false;
    telemetry_.burst_power_active = has_power_config_id_;
    telemetry_.perf_infra_active = has_power_config_id_;
    telemetry_.active_power_profile = applied_power_profile_;
    REXLOG_INFO("QnnHtpBackend: loaded QNN v{} graph '{}' ({} in, {} out) on Hexagon {} (perf={})",
                api_ver, graph_name_, input_specs_.size(), output_specs_.size(), caps.arch_name,
                has_power_config_id_ ? PowerProfileName(applied_power_profile_) : "default");
  } else if (pack.format == "tflite" && caps.has_litert_qualcomm) {
    ConfigureAdspLibraryPath(caps);
    litert_lib_handle_ =
        OpenQnnSharedLib(caps.litert_runtime_dir, "libLiteRtDispatch_Qualcomm.so");
    if (!litert_lib_handle_) {
      const char* err = dlerror();
      return fail(std::string("dlopen(libLiteRtDispatch_Qualcomm.so) failed: ") +
                  (err ? err : "unknown"));
    }
    auto get_api = reinterpret_cast<PfnLiteRtGetDispatchApi>(
        dlsym(litert_lib_handle_, "LiteRtGetDispatchApi"));
    if (!get_api) {
      return fail("libLiteRtDispatch_Qualcomm.so missing LiteRtGetDispatchApi symbol");
    }
    return fail("LiteRT Qualcomm dispatch found, but compiled LiteRT graph execution requires "
                "libLiteRt.so host runtime");
  } else {
    return fail(caps.unavailable_reason_qnn.empty()
                    ? "QNN HTP runtime not installed in npu/runtime/"
                    : caps.unavailable_reason_qnn);
  }

  loaded_model_ = std::move(pack);
  stop_worker_.store(false, std::memory_order_release);
  worker_ = std::thread(&QnnHtpBackend::WorkerMain, this);
  ready_.store(true, std::memory_order_release);
  return true;
#else
  (void)caps;
  return fail("Qualcomm Hexagon HTP execution is only supported on Android Snapdragon devices");
#endif
}

void QnnHtpBackend::DeregisterAllMemsLocked() {
#if defined(__ANDROID__)
  if (qnn_ops_.mem_deregister && !registered_dma_mems_.empty()) {
    std::vector<qnn_abi::MemHandle> handles;
    handles.reserve(registered_dma_mems_.size());
    for (const auto& kv : registered_dma_mems_) {
      if (kv.second) handles.push_back(kv.second);
    }
    if (!handles.empty()) {
      qnn_ops_.mem_deregister(handles.data(), static_cast<uint32_t>(handles.size()));
    }
  }
#endif
  registered_dma_mems_.clear();
}

void QnnHtpBackend::Shutdown() {
  ready_.store(false, std::memory_order_release);
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_worker_.store(true, std::memory_order_release);
    }
    cv_work_.notify_all();
    worker_.join();
  }
#if defined(__ANDROID__)
  DeregisterAllMemsLocked();
  if (has_power_config_id_ && perf_infra_.destroy_power_config_id) {
    perf_infra_.destroy_power_config_id(power_config_id_);
  }
  has_power_config_id_ = false;
  power_config_id_ = 0;
  perf_infra_ = {};
  if (qnn_lib_handle_) {
    if (qnn_context_handle_ && qnn_ops_.context_free) {
      qnn_ops_.context_free(qnn_context_handle_, nullptr);
    }
    if (qnn_device_handle_ && qnn_ops_.device_free) {
      qnn_ops_.device_free(qnn_device_handle_);
    }
    if (qnn_backend_handle_ && qnn_ops_.backend_free) {
      qnn_ops_.backend_free(qnn_backend_handle_);
    }
    dlclose(qnn_lib_handle_);
    qnn_lib_handle_ = nullptr;
  }
  if (qnn_sys_lib_handle_) {
    dlclose(qnn_sys_lib_handle_);
    qnn_sys_lib_handle_ = nullptr;
  }
  if (qnn_prepare_lib_handle_) {
    dlclose(qnn_prepare_lib_handle_);
    qnn_prepare_lib_handle_ = nullptr;
  }
  if (litert_lib_handle_) {
    dlclose(litert_lib_handle_);
    litert_lib_handle_ = nullptr;
  }
#endif
  qnn_ops_ = {};
  qnn_backend_handle_ = nullptr;
  qnn_device_handle_ = nullptr;
  qnn_context_handle_ = nullptr;
  qnn_graph_handle_ = nullptr;
  has_pending_job_ = false;
  job_in_flight_ = false;
  job_completed_ = false;
  job_succeeded_ = false;
  consecutive_slow_frames_ = 0;
  consecutive_fast_frames_ = 0;
  applied_power_profile_ = QnnHtpPowerProfile::kIdle;
  graph_name_.clear();
  input_specs_.clear();
  output_specs_.clear();
  model_bytes_.clear();
  loaded_model_ = {};
}

void QnnHtpBackend::SetPowerProfile(QnnHtpPowerProfile profile) {
  std::lock_guard<std::mutex> lock(mutex_);
  desired_power_profile_ = profile;
  if (has_power_config_id_ && applied_power_profile_ != profile) {
    ApplyPowerProfileLocked(profile);
  }
}

void QnnHtpBackend::InitPerfInfrastructureLocked() {
#if defined(__ANDROID__)
  if (!qnn_ops_.device_get_infrastructure) return;
  const void* raw_infra = nullptr;
  if (qnn_ops_.device_get_infrastructure(&raw_infra) != qnn_abi::kSuccess || !raw_infra) {
    return;
  }
  const auto* htp_infra = static_cast<const qnn_abi::HtpDeviceInfrastructure*>(raw_infra);
  if (htp_infra->infra_type != qnn_abi::kHtpDeviceInfraTypePerf ||
      !htp_infra->perf_infra.create_power_config_id || !htp_infra->perf_infra.set_power_config) {
    return;
  }
  perf_infra_ = htp_infra->perf_infra;
  uint32_t cfg_id = 0;
  if (perf_infra_.create_power_config_id(0u, 0u, &cfg_id) == qnn_abi::kSuccess) {
    power_config_id_ = cfg_id;
    has_power_config_id_ = true;
  }
#endif
}

bool QnnHtpBackend::ApplyPowerProfileLocked(QnnHtpPowerProfile profile) {
#if defined(__ANDROID__)
  if (!has_power_config_id_ || !perf_infra_.set_power_config) return false;
  if (profile == QnnHtpPowerProfile::kIdle) {
    const int64_t since_ms = (MonoNowNs() - g_last_htp_exec_ns.load(std::memory_order_acquire)) /
                             1000000LL;
    if (since_ms >= 0 && since_ms < 450) {
      return false;
    }
  }

  qnn_abi::HtpPowerConfig dcvs{};
  qnn_abi::HtpPowerConfig rpc_lat{};
  qnn_abi::HtpPowerConfig rpc_poll{};
  qnn_abi::HtpPowerConfig hmx{};
  qnn_abi::HtpPowerConfig hmx_to{};

  dcvs.option = qnn_abi::kHtpPowerOptDcvsV3;
  dcvs.dcvs_v3_config.context_id = power_config_id_;
  dcvs.dcvs_v3_config.set_dcvs_enable = 1u;
  dcvs.dcvs_v3_config.dcvs_enable = 1u;
  dcvs.dcvs_v3_config.set_sleep_latency = 1u;
  dcvs.dcvs_v3_config.set_sleep_disable = 1u;
  dcvs.dcvs_v3_config.sleep_disable = 0u;
  dcvs.dcvs_v3_config.set_bus_params = 1u;
  dcvs.dcvs_v3_config.set_core_params = 1u;

  rpc_lat.option = qnn_abi::kHtpPowerOptRpcControlLatency;
  rpc_poll.option = qnn_abi::kHtpPowerOptRpcPollingTime;
  hmx_to.option = qnn_abi::kHtpPowerOptHmxTimeoutIntervalUs;
  hmx.option = qnn_abi::kHtpPowerOptHmxV2;
  hmx.hmx_v2_config.hmx_pick_default = 0u;

  switch (profile) {
    case QnnHtpPowerProfile::kAsyncEco:
      dcvs.dcvs_v3_config.power_mode = qnn_abi::kHtpPowerModePowerSaver;
      dcvs.dcvs_v3_config.sleep_latency = 500u;
      dcvs.dcvs_v3_config.bus_voltage_corner_min = qnn_abi::kHtpVcornerSvs2;
      dcvs.dcvs_v3_config.bus_voltage_corner_target = qnn_abi::kHtpVcornerSvs;
      dcvs.dcvs_v3_config.bus_voltage_corner_max = qnn_abi::kHtpVcornerNom;
      dcvs.dcvs_v3_config.core_voltage_corner_min = qnn_abi::kHtpVcornerSvs2;
      dcvs.dcvs_v3_config.core_voltage_corner_target = qnn_abi::kHtpVcornerSvs;
      dcvs.dcvs_v3_config.core_voltage_corner_max = qnn_abi::kHtpVcornerNom;
      rpc_lat.rpc_control_latency_config = 100u;
      rpc_poll.rpc_polling_time_config = 0u;
      hmx_to.hmx_timeout_interval_us_config = 250u;
      hmx.hmx_v2_config.hmx_voltage_corner_min = qnn_abi::kHtpExpVcornerLowSvs;
      hmx.hmx_v2_config.hmx_voltage_corner_target = qnn_abi::kHtpExpVcornerSvs;
      hmx.hmx_v2_config.hmx_voltage_corner_max = qnn_abi::kHtpExpVcornerSvs;
      hmx.hmx_v2_config.hmx_perf_mode = qnn_abi::kHtpClkPerfLow;
      break;
    case QnnHtpPowerProfile::kAsyncMid:
      dcvs.dcvs_v3_config.power_mode = qnn_abi::kHtpPowerModePowerSaver;
      dcvs.dcvs_v3_config.sleep_latency = 200u;
      dcvs.dcvs_v3_config.bus_voltage_corner_min = qnn_abi::kHtpVcornerSvs2;
      dcvs.dcvs_v3_config.bus_voltage_corner_target = qnn_abi::kHtpVcornerNom;
      dcvs.dcvs_v3_config.bus_voltage_corner_max = qnn_abi::kHtpVcornerNom;
      dcvs.dcvs_v3_config.core_voltage_corner_min = qnn_abi::kHtpVcornerSvs2;
      dcvs.dcvs_v3_config.core_voltage_corner_target = qnn_abi::kHtpVcornerNom;
      dcvs.dcvs_v3_config.core_voltage_corner_max = qnn_abi::kHtpVcornerNom;
      rpc_lat.rpc_control_latency_config = 100u;
      rpc_poll.rpc_polling_time_config = 0u;
      hmx_to.hmx_timeout_interval_us_config = 500u;
      hmx.hmx_v2_config.hmx_voltage_corner_min = qnn_abi::kHtpExpVcornerLowSvs;
      hmx.hmx_v2_config.hmx_voltage_corner_target = qnn_abi::kHtpExpVcornerNom;
      hmx.hmx_v2_config.hmx_voltage_corner_max = qnn_abi::kHtpExpVcornerNom;
      hmx.hmx_v2_config.hmx_perf_mode = qnn_abi::kHtpClkPerfLow;
      break;
    case QnnHtpPowerProfile::kBalanced:
      dcvs.dcvs_v3_config.power_mode = qnn_abi::kHtpPowerModePerformance;
      dcvs.dcvs_v3_config.sleep_latency = 100u;
      dcvs.dcvs_v3_config.bus_voltage_corner_min = qnn_abi::kHtpVcornerSvs2;
      dcvs.dcvs_v3_config.bus_voltage_corner_target = qnn_abi::kHtpVcornerNom;
      dcvs.dcvs_v3_config.bus_voltage_corner_max = qnn_abi::kHtpVcornerTurbo;
      dcvs.dcvs_v3_config.core_voltage_corner_min = qnn_abi::kHtpVcornerSvs2;
      dcvs.dcvs_v3_config.core_voltage_corner_target = qnn_abi::kHtpVcornerNom;
      dcvs.dcvs_v3_config.core_voltage_corner_max = qnn_abi::kHtpVcornerTurbo;
      rpc_lat.rpc_control_latency_config = 100u;
      rpc_poll.rpc_polling_time_config = 150u;
      hmx_to.hmx_timeout_interval_us_config = 1000u;
      hmx.hmx_v2_config.hmx_voltage_corner_min = qnn_abi::kHtpExpVcornerLowSvs;
      hmx.hmx_v2_config.hmx_voltage_corner_target = qnn_abi::kHtpExpVcornerNom;
      hmx.hmx_v2_config.hmx_voltage_corner_max = qnn_abi::kHtpExpVcornerTurbo;
      hmx.hmx_v2_config.hmx_perf_mode = qnn_abi::kHtpClkPerfHigh;
      break;
    case QnnHtpPowerProfile::kIdle:
    default:
      dcvs.dcvs_v3_config.power_mode = qnn_abi::kHtpPowerModePowerSaver;
      dcvs.dcvs_v3_config.sleep_latency = 500u;
      dcvs.dcvs_v3_config.bus_voltage_corner_min = qnn_abi::kHtpVcornerDisable;
      dcvs.dcvs_v3_config.bus_voltage_corner_target = qnn_abi::kHtpVcornerDisable;
      dcvs.dcvs_v3_config.bus_voltage_corner_max = qnn_abi::kHtpVcornerDisable;
      dcvs.dcvs_v3_config.core_voltage_corner_min = qnn_abi::kHtpVcornerDisable;
      dcvs.dcvs_v3_config.core_voltage_corner_target = qnn_abi::kHtpVcornerDisable;
      dcvs.dcvs_v3_config.core_voltage_corner_max = qnn_abi::kHtpVcornerDisable;
      rpc_lat.rpc_control_latency_config = 100u;
      rpc_poll.rpc_polling_time_config = 0u;
      hmx_to.hmx_timeout_interval_us_config = 250u;
      hmx.hmx_v2_config.hmx_pick_default = 1u;
      break;
  }

  // Try full 5-option vote (including HMX timeout + HMX v2), gracefully
  // falling back to 4 or 3 options on older QNN HTP drivers.
  const qnn_abi::HtpPowerConfig* cfgs5[6] = {&dcvs, &rpc_lat, &rpc_poll, &hmx, &hmx_to, nullptr};
  const qnn_abi::HtpPowerConfig* cfgs4[5] = {&dcvs, &rpc_lat, &rpc_poll, &hmx, nullptr};
  const qnn_abi::HtpPowerConfig* cfgs3[4] = {&dcvs, &rpc_lat, &rpc_poll, nullptr};
  if (perf_infra_.set_power_config(power_config_id_, cfgs5) == qnn_abi::kSuccess ||
      perf_infra_.set_power_config(power_config_id_, cfgs4) == qnn_abi::kSuccess ||
      perf_infra_.set_power_config(power_config_id_, cfgs3) == qnn_abi::kSuccess) {
    applied_power_profile_ = profile;
    telemetry_.active_power_profile = profile;
    return true;
  }
  return false;
#else
  (void)profile;
  return false;
#endif
}

bool QnnHtpBackend::CompilePortableWeightPackLocked(const NpuCapabilities& caps,
                                                    const std::filesystem::path& weight_path,
                                                    uint32_t in_w, uint32_t in_h,
                                                    std::filesystem::path* out_cached_bin,
                                                    std::string* out_error) {
#if defined(__ANDROID__)
  const std::filesystem::path cache_dir = DefaultNpuRootDir() / "cache";
  std::error_code ec;
  std::filesystem::create_directories(cache_dir, ec);
  const std::string cache_name = weight_path.stem().string() + "_" + caps.arch_name + "_" +
                                 std::to_string(in_w) + "x" + std::to_string(in_h) + "_o3.qnn.bin";
  const std::filesystem::path cache_path = cache_dir / cache_name;
  if (std::filesystem::is_regular_file(cache_path, ec) &&
      std::filesystem::file_size(cache_path, ec) > 1024u) {
    if (out_cached_bin) *out_cached_bin = cache_path;
    return true;
  }

  char magic[5] = {};
  uint32_t dts_mode = 0;
  std::vector<PortableLayerPack> layers;
  if (!LoadPortableWeightPack(weight_path, magic, dts_mode, layers)) {
    if (out_error) *out_error = "failed to parse portable .npuw weight pack";
    return false;
  }

  ConfigureAdspLibraryPath(caps);
  if (!qnn_prepare_lib_handle_) {
    qnn_prepare_lib_handle_ = OpenQnnSharedLib(caps.qnn_skel_dir, "libQnnHtpPrepare.so");
    if (!qnn_prepare_lib_handle_) {
      qnn_prepare_lib_handle_ = OpenQnnSharedLib(caps.qnn_runtime_dir, "libQnnHtpPrepare.so");
    }
  }
  void* tmp_htp = OpenQnnSharedLib(caps.qnn_runtime_dir, "libQnnHtp.so");
  if (!tmp_htp) {
    if (out_error) *out_error = "dlopen(libQnnHtp.so) failed during on-device prepare";
    return false;
  }
  qnn_abi::InterfaceV2Table ops{};
  std::string api_ver;
  if (!ResolveQnnV2Interface(tmp_htp, &ops, &api_ver, out_error) || !ops.context_create ||
      !ops.graph_create || !ops.graph_add_node || !ops.graph_finalize ||
      !ops.tensor_create_graph_tensor || !ops.context_get_binary_size || !ops.context_get_binary) {
    dlclose(tmp_htp);
    if (out_error && out_error->empty()) {
      *out_error = "QNN HTP vtable missing graph prepare/finalize symbols";
    }
    return false;
  }

  qnn_abi::BackendHandle be = nullptr;
  qnn_abi::DeviceHandle dev = nullptr;
  qnn_abi::ContextHandle ctx = nullptr;
  qnn_abi::GraphHandle graph = nullptr;
  auto cleanup = [&]() {
    if (ctx && ops.context_free) ops.context_free(ctx, nullptr);
    if (dev && ops.device_free) ops.device_free(dev);
    if (be && ops.backend_free) ops.backend_free(be);
    dlclose(tmp_htp);
  };

  if (ops.backend_create(nullptr, nullptr, &be) != qnn_abi::kSuccess || !be) {
    cleanup();
    if (out_error) *out_error = "QnnBackend_create failed during on-device compile";
    return false;
  }
  if (ops.device_create) {
    if (ops.device_create(nullptr, nullptr, &dev) != qnn_abi::kSuccess) dev = nullptr;
  }
  if (ops.context_create(be, dev, nullptr, &ctx) != qnn_abi::kSuccess || !ctx) {
    cleanup();
    if (out_error) *out_error = "QnnContext_create failed during on-device compile";
    return false;
  }

  // Configure HTP graph with O:3 optimization + 8 MB VTCM (falling back to 4 MB / default).
  qnn_abi::HtpGraphCustomConfig opt_cfg{};
  opt_cfg.option = qnn_abi::kHtpGraphConfigOptionOptimization;
  opt_cfg.optimization_option.type = qnn_abi::kHtpGraphOptTypeFinalizeOptimizationFlag;
  opt_cfg.optimization_option.float_value = 3.0f;
  qnn_abi::HtpGraphCustomConfig vtcm_cfg{};
  vtcm_cfg.option = qnn_abi::kHtpGraphConfigOptionVtcmSize;
  vtcm_cfg.vtcm_size_in_mb = (caps.arch == HexagonArch::kV73) ? 4u : 8u;
  qnn_abi::GraphConfig gcfg0{};
  gcfg0.option = qnn_abi::kGraphConfigOptionCustom;
  gcfg0.custom_config = &opt_cfg;
  qnn_abi::GraphConfig gcfg1{};
  gcfg1.option = qnn_abi::kGraphConfigOptionCustom;
  gcfg1.custom_config = &vtcm_cfg;
  const qnn_abi::GraphConfig* gcfgs[3] = {&gcfg0, &gcfg1, nullptr};

  if (ops.graph_create(ctx, "main", gcfgs, &graph) != qnn_abi::kSuccess || !graph) {
    vtcm_cfg.vtcm_size_in_mb = 4u;
    if (ops.graph_create(ctx, "main", gcfgs, &graph) != qnn_abi::kSuccess || !graph) {
      if (ops.graph_create(ctx, "main", nullptr, &graph) != qnn_abi::kSuccess || !graph) {
        cleanup();
        if (out_error) *out_error = "QnnGraph_create failed during on-device compile";
        return false;
      }
    }
  }

  std::vector<std::string> names;
  std::vector<std::vector<uint32_t>> dim_store;
  names.reserve(96);
  dim_store.reserve(96);
  auto alloc_name = [&](const std::string& s) -> const char* {
    names.push_back(s);
    return names.back().c_str();
  };
  auto alloc_dims = [&](std::initializer_list<uint32_t> d) -> std::vector<uint32_t>& {
    dim_store.emplace_back(d);
    return dim_store.back();
  };
  auto make_u8 = [&](const char* nm, uint32_t ttype, std::vector<uint32_t>& d, float sc,
                     int32_t off) -> qnn_abi::Tensor {
    qnn_abi::Tensor t{};
    t.version = qnn_abi::kTensorVersion1;
    t.v1.name = nm;
    t.v1.type = ttype;
    t.v1.data_format = qnn_abi::kTensorDataFormatFlatBuffer;
    t.v1.data_type = qnn_abi::kDataTypeUfixedPoint8;
    t.v1.quantize_params.encoding_definition = qnn_abi::kDefinitionDefined;
    t.v1.quantize_params.quantization_encoding = qnn_abi::kQuantEncodingScaleOffset;
    t.v1.quantize_params.scale_offset = {sc, off};
    t.v1.rank = static_cast<uint32_t>(d.size());
    t.v1.dimensions = d.data();
    t.v1.mem_type = qnn_abi::kTensorMemTypeRaw;
    return t;
  };
  auto make_static = [&](const char* nm, uint32_t dtype, std::vector<uint32_t>& d, void* ptr,
                         uint32_t bytes, bool quant, float sc, int32_t off) -> qnn_abi::Tensor {
    qnn_abi::Tensor t{};
    t.version = qnn_abi::kTensorVersion1;
    t.v1.name = nm;
    t.v1.type = qnn_abi::kTensorTypeStatic;
    t.v1.data_format = qnn_abi::kTensorDataFormatFlatBuffer;
    t.v1.data_type = dtype;
    if (quant) {
      t.v1.quantize_params.encoding_definition = qnn_abi::kDefinitionDefined;
      t.v1.quantize_params.quantization_encoding = qnn_abi::kQuantEncodingScaleOffset;
      t.v1.quantize_params.scale_offset = {sc, off};
    } else {
      t.v1.quantize_params.encoding_definition = qnn_abi::kDefinitionUndefined;
      t.v1.quantize_params.quantization_encoding = qnn_abi::kQuantEncodingUndefined;
    }
    t.v1.rank = static_cast<uint32_t>(d.size());
    t.v1.dimensions = d.data();
    t.v1.mem_type = qnn_abi::kTensorMemTypeRaw;
    t.v1.client_buf = {ptr, bytes};
    return t;
  };

  auto& in_dims = alloc_dims({1u, in_h, in_w, layers[0].cin});
  qnn_abi::Tensor cur =
      make_u8(alloc_name("input"), qnn_abi::kTensorTypeAppWrite, in_dims, 1.0f / 255.0f, 0);
  if (ops.tensor_create_graph_tensor(graph, &cur) != qnn_abi::kSuccess) {
    cleanup();
    return false;
  }

  uint32_t stride_vals[2] = {1u, 1u};
  uint32_t pad_vals[4] = {1u, 1u, 1u, 1u};
  auto& stride_dims = alloc_dims({2u});
  auto& pad_dims = alloc_dims({2u, 2u});

  for (size_t i = 0; i < layers.size(); ++i) {
    auto& ly = layers[i];
    const bool is_last = (i + 1 == layers.size());
    const bool is_final = is_last && (dts_mode == 0u) && (ly.has_relu == 0u);
    auto& wd = alloc_dims({ly.kh, ly.kw, ly.cin, ly.cout});
    qnn_abi::Tensor wt =
        make_static(alloc_name("w_" + std::to_string(i)), qnn_abi::kDataTypeSfixedPoint8, wd,
                    ly.weights.data(), static_cast<uint32_t>(ly.weights.size()), true, ly.w_scale,
                    ly.w_offset);
    auto& bd = alloc_dims({ly.cout});
    qnn_abi::Tensor bt = make_static(
        alloc_name("b_" + std::to_string(i)), qnn_abi::kDataTypeSfixedPoint32, bd, ly.bias.data(),
        static_cast<uint32_t>(ly.bias.size() * sizeof(int32_t)), true, ly.b_scale, ly.b_offset);
    auto& od = alloc_dims({1u, in_h, in_w, ly.cout});
    qnn_abi::Tensor conv_out = make_u8(
        alloc_name(is_final ? "output" : ("conv_out_" + std::to_string(i))),
        is_final ? qnn_abi::kTensorTypeAppRead : qnn_abi::kTensorTypeNative, od, ly.out_scale,
        ly.out_offset);
    if (ops.tensor_create_graph_tensor(graph, &wt) != qnn_abi::kSuccess ||
        ops.tensor_create_graph_tensor(graph, &bt) != qnn_abi::kSuccess ||
        ops.tensor_create_graph_tensor(graph, &conv_out) != qnn_abi::kSuccess) {
      cleanup();
      return false;
    }

    qnn_abi::Param params[2] = {};
    params[0].param_type = qnn_abi::kParamTypeTensor;
    params[0].name = "stride";
    params[0].tensor_param = make_static(alloc_name("stride_" + std::to_string(i)),
                                         qnn_abi::kDataTypeUint32, stride_dims, stride_vals,
                                         sizeof(stride_vals), false, 0.0f, 0);
    ops.tensor_create_graph_tensor(graph, &params[0].tensor_param);
    params[1].param_type = qnn_abi::kParamTypeTensor;
    params[1].name = "pad_amount";
    params[1].tensor_param = make_static(alloc_name("pad_" + std::to_string(i)),
                                         qnn_abi::kDataTypeUint32, pad_dims, pad_vals,
                                         sizeof(pad_vals), false, 0.0f, 0);
    ops.tensor_create_graph_tensor(graph, &params[1].tensor_param);

    qnn_abi::Tensor ins[3] = {cur, wt, bt};
    qnn_abi::OpConfig op{};
    op.version = qnn_abi::kOpConfigVersion1;
    op.v1.name = alloc_name("conv_" + std::to_string(i));
    op.v1.package_name = "qti.aisw";
    op.v1.type_name = "Conv2d";
    op.v1.num_of_params = 2u;
    op.v1.params = params;
    op.v1.num_of_inputs = 3u;
    op.v1.input_tensors = ins;
    op.v1.num_of_outputs = 1u;
    op.v1.output_tensors = &conv_out;
    if (ops.graph_add_node(graph, op) != qnn_abi::kSuccess) {
      cleanup();
      return false;
    }
    cur = conv_out;

    if (ly.has_relu) {
      const bool relu_final = is_last && (dts_mode == 0u);
      auto& rd = alloc_dims({1u, in_h, in_w, ly.cout});
      qnn_abi::Tensor ro = make_u8(
          alloc_name(relu_final ? "output" : ("relu_out_" + std::to_string(i))),
          relu_final ? qnn_abi::kTensorTypeAppRead : qnn_abi::kTensorTypeNative, rd, ly.out_scale,
          ly.out_offset);
      if (ops.tensor_create_graph_tensor(graph, &ro) != qnn_abi::kSuccess) {
        cleanup();
        return false;
      }
      qnn_abi::OpConfig rop{};
      rop.version = qnn_abi::kOpConfigVersion1;
      rop.v1.name = alloc_name("relu_" + std::to_string(i));
      rop.v1.package_name = "qti.aisw";
      rop.v1.type_name = "Relu";
      rop.v1.num_of_inputs = 1u;
      rop.v1.input_tensors = &cur;
      rop.v1.num_of_outputs = 1u;
      rop.v1.output_tensors = &ro;
      if (ops.graph_add_node(graph, rop) != qnn_abi::kSuccess) {
        cleanup();
        return false;
      }
      cur = ro;
    }
  }

  if (dts_mode >= 2u) {
    uint32_t bs_vals[2] = {dts_mode, dts_mode};
    auto& bs_dims = alloc_dims({2u});
    auto& dts_od = alloc_dims(
        {1u, in_h * dts_mode, in_w * dts_mode, layers.back().cout / (dts_mode * dts_mode)});
    qnn_abi::Tensor dts_out =
        make_u8(alloc_name("output"), qnn_abi::kTensorTypeAppRead, dts_od, 1.0f / 255.0f, 0);
    if (ops.tensor_create_graph_tensor(graph, &dts_out) != qnn_abi::kSuccess) {
      cleanup();
      return false;
    }
    qnn_abi::Param dts_params[2] = {};
    dts_params[0].param_type = qnn_abi::kParamTypeTensor;
    dts_params[0].name = "block_size";
    dts_params[0].tensor_param = make_static(alloc_name("dts_bs"), qnn_abi::kDataTypeUint32,
                                             bs_dims, bs_vals, sizeof(bs_vals), false, 0.0f, 0);
    ops.tensor_create_graph_tensor(graph, &dts_params[0].tensor_param);
    dts_params[1].param_type = qnn_abi::kParamTypeScalar;
    dts_params[1].name = "mode";
    dts_params[1].scalar_param.data_type = qnn_abi::kDataTypeUint32;
    dts_params[1].scalar_param.uint32_value = 0u;  // DCR

    qnn_abi::OpConfig dop{};
    dop.version = qnn_abi::kOpConfigVersion1;
    dop.v1.name = alloc_name("depth_to_space");
    dop.v1.package_name = "qti.aisw";
    dop.v1.type_name = "DepthToSpace";
    dop.v1.num_of_params = 2u;
    dop.v1.params = dts_params;
    dop.v1.num_of_inputs = 1u;
    dop.v1.input_tensors = &cur;
    dop.v1.num_of_outputs = 1u;
    dop.v1.output_tensors = &dts_out;
    if (ops.graph_add_node(graph, dop) != qnn_abi::kSuccess) {
      cleanup();
      return false;
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  if (ops.graph_finalize(graph, nullptr, nullptr) != qnn_abi::kSuccess) {
    cleanup();
    if (out_error) *out_error = "QnnGraph_finalize failed (is libQnnHtpPrepare.so installed?)";
    return false;
  }
  uint64_t bin_size = 0;
  if (ops.context_get_binary_size(ctx, &bin_size) != qnn_abi::kSuccess || bin_size == 0) {
    cleanup();
    return false;
  }
  std::vector<uint8_t> bin(static_cast<size_t>(bin_size));
  uint64_t written = 0;
  if (ops.context_get_binary(ctx, bin.data(), bin_size, &written) != qnn_abi::kSuccess ||
      written == 0) {
    cleanup();
    return false;
  }
  const double compile_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::ofstream ofs(cache_path, std::ios::binary);
  if (!ofs || !ofs.write(reinterpret_cast<const char*>(bin.data()),
                         static_cast<std::streamsize>(written))) {
    cleanup();
    return false;
  }
  ofs.close();
  cleanup();
  REXLOG_INFO("QnnHtpBackend: compiled {} on-device for Hexagon {} ({}x{}, O:3+VTCM) in {:.1f} ms -> {}",
              weight_path.filename().string(), caps.arch_name, in_w, in_h, compile_ms,
              cache_path.filename().string());
  if (out_cached_bin) *out_cached_bin = cache_path;
  return true;
#else
  (void)caps;
  (void)weight_path;
  (void)in_w;
  (void)in_h;
  (void)out_cached_bin;
  if (out_error) *out_error = "on-device QNN compile is Android-only";
  return false;
#endif
}

QnnHtpTelemetry QnnHtpBackend::GetTelemetry() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return telemetry_;
}

bool QnnHtpBackend::SubmitAsync(const QnnHtpExecutionRequest& req) {
  if (!IsReady() || !HasExecutableGraph()) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++telemetry_.fallback_count;
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (job_in_flight_ && !job_completed_) {
      // Previous async job has not completed yet — do not clobber it.
      return false;
    }
    pending_req_ = req;
    has_pending_job_ = true;
    job_in_flight_ = true;
    job_completed_ = false;
    job_succeeded_ = false;
  }
  cv_work_.notify_one();
  return true;
}

bool QnnHtpBackend::WaitAsync(uint32_t timeout_ms) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!job_in_flight_) {
    return true;
  }
  const bool finished = cv_done_.wait_for(
      lock, std::chrono::milliseconds(timeout_ms), [this]() { return job_completed_; });
  if (!finished) {
    ++telemetry_.fallback_count;
    return false;
  }
  const bool ok = job_succeeded_;
  job_in_flight_ = false;
  if (!ok) {
    ++telemetry_.fallback_count;
  }
  return ok;
}

bool QnnHtpBackend::HasInFlightAsync() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return job_in_flight_;
}

bool QnnHtpBackend::ExecuteSyncOrFallback(const QnnHtpExecutionRequest& req, uint32_t timeout_ms) {
  if (!SubmitAsync(req)) {
    return false;
  }
  return WaitAsync(timeout_ms);
}

void QnnHtpBackend::WorkerMain() {
  PinWorkerOffPrimeCores();
  while (true) {
    QnnHtpExecutionRequest req{};
    bool woke_idle = false;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      const bool got_work = cv_work_.wait_for(lock, std::chrono::milliseconds(500), [this]() {
        return stop_worker_.load(std::memory_order_acquire) || has_pending_job_;
      });
      if (stop_worker_.load(std::memory_order_acquire)) {
        break;
      }
      if (!got_work) {
        woke_idle = true;
      } else {
        req = pending_req_;
        has_pending_job_ = false;
      }
    }

    if (woke_idle) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (has_power_config_id_ && applied_power_profile_ != QnnHtpPowerProfile::kIdle) {
        ApplyPowerProfileLocked(QnnHtpPowerProfile::kIdle);
      }
      continue;
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (has_power_config_id_ && applied_power_profile_ != desired_power_profile_) {
        ApplyPowerProfileLocked(desired_power_profile_);
      }
    }

    double ms = 0.0;
    const bool ok = ExecuteOnHtpLocked(req, &ms);
    if (ok) {
      g_last_htp_exec_ns.store(MonoNowNs(), std::memory_order_release);
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (ok) {
        ++telemetry_.executed_frames;
        telemetry_.last_npu_ms = ms;
        telemetry_.avg_npu_ms =
            (telemetry_.executed_frames == 1) ? ms : (telemetry_.avg_npu_ms * 0.9 + ms * 0.1);
        // Adaptive gear-shifting for async_eco: upshift if HTP exceeds 10.5 ms
        // for 10 consecutive frames; downshift if comfortably under 5.5 ms.
        if (has_power_config_id_ && desired_power_profile_ != QnnHtpPowerProfile::kBalanced) {
          if (ms > 10.5) {
            ++consecutive_slow_frames_;
            consecutive_fast_frames_ = 0;
            if (consecutive_slow_frames_ >= 10u) {
              consecutive_slow_frames_ = 0;
              const auto next = (applied_power_profile_ == QnnHtpPowerProfile::kAsyncEco)
                                    ? QnnHtpPowerProfile::kAsyncMid
                                    : QnnHtpPowerProfile::kBalanced;
              if (next != applied_power_profile_) {
                ApplyPowerProfileLocked(next);
              }
            }
          } else if (ms < 5.5) {
            ++consecutive_fast_frames_;
            consecutive_slow_frames_ = 0;
            if (consecutive_fast_frames_ >= 60u &&
                applied_power_profile_ != QnnHtpPowerProfile::kAsyncEco) {
              consecutive_fast_frames_ = 0;
              ApplyPowerProfileLocked(QnnHtpPowerProfile::kAsyncEco);
            }
          } else {
            consecutive_slow_frames_ = 0;
            consecutive_fast_frames_ = 0;
          }
        }
      }
      job_succeeded_ = ok;
      job_completed_ = true;
    }
    cv_done_.notify_one();
  }
}

qnn_abi::MemHandle QnnHtpBackend::GetOrRegisterDmaBufLocked(int dma_fd, void* mapped_ptr,
                                                            const QnnTensorSpec& spec) {
#if defined(__ANDROID__)
  if (dma_fd < 0 || !qnn_context_handle_ || !qnn_ops_.mem_register || spec.dims.empty()) {
    return nullptr;
  }
  if (auto it = registered_dma_mems_.find(dma_fd); it != registered_dma_mems_.end()) {
    return it->second;
  }

  qnn_abi::MemDescriptor desc{};
  desc.mem_shape.num_dim = static_cast<uint32_t>(spec.dims.size());
  desc.mem_shape.dim_size = const_cast<uint32_t*>(spec.dims.data());
  desc.mem_shape.shape_config = nullptr;
  desc.data_type = spec.data_type;

  // Prefer QNN_MEM_TYPE_DMA_BUF (modern Android), fall back to QNN_MEM_TYPE_ION.
  qnn_abi::MemHandle handle = nullptr;
  desc.mem_type = qnn_abi::kMemTypeDmaBuf;
  desc.dma_buf_info.fd = dma_fd;
  desc.dma_buf_info.data = mapped_ptr;
  if (qnn_ops_.mem_register(qnn_context_handle_, &desc, 1u, &handle) != qnn_abi::kSuccess ||
      !handle) {
    handle = nullptr;
    desc.mem_type = qnn_abi::kMemTypeIon;
    desc.ion_info.fd = dma_fd;
    if (qnn_ops_.mem_register(qnn_context_handle_, &desc, 1u, &handle) != qnn_abi::kSuccess) {
      handle = nullptr;
    }
  }
  if (handle) {
    registered_dma_mems_.emplace(dma_fd, handle);
    ++telemetry_.dma_buf_registrations;
  }
  return handle;
#else
  (void)dma_fd;
  (void)mapped_ptr;
  (void)spec;
  return nullptr;
#endif
}

bool QnnHtpBackend::ExecuteOnHtpLocked(const QnnHtpExecutionRequest& req, double* out_npu_ms) {
  if (out_npu_ms) *out_npu_ms = 0.0;
  if (!qnn_graph_handle_ || !qnn_ops_.graph_execute || req.input_bytes == 0 ||
      req.output_bytes == 0 || input_specs_.empty() || output_specs_.empty()) {
    return false;
  }
#if defined(__ANDROID__)
  // Wait on GPU->NPU sync_fd via poll() before closing (zero vkQueueWaitIdle).
  // Allow up to 25 ms so heavy MSAA 2x / streaming GPU frames do not
  // spuriously trip a fallback before the pre-pass compute shader retires.
  if (req.wait_sync_fd >= 0) {
    struct pollfd pfd {};
    pfd.fd = req.wait_sync_fd;
    pfd.events = POLLIN;
    const int prc = poll(&pfd, 1, 25);
    close(req.wait_sync_fd);
    if (prc <= 0 || (pfd.revents & (POLLERR | POLLNVAL)) != 0) {
      return false;
    }
  }

  auto build_tensor = [&](const QnnTensorSpec& spec, int dma_fd, void* ptr,
                          size_t bytes) -> qnn_abi::Tensor {
    qnn_abi::Tensor t{};
    t.version = qnn_abi::kTensorVersion1;
    t.v1.id = spec.id;
    t.v1.name = spec.name.empty() ? nullptr : spec.name.c_str();
    t.v1.type = spec.type;
    t.v1.data_format = spec.data_format;
    t.v1.data_type = spec.data_type;
    t.v1.quantize_params = spec.quantize_params;
    t.v1.rank = static_cast<uint32_t>(spec.dims.size());
    t.v1.dimensions = spec.dims.empty() ? nullptr : const_cast<uint32_t*>(spec.dims.data());
    if (qnn_abi::MemHandle mh = GetOrRegisterDmaBufLocked(dma_fd, ptr, spec)) {
      t.v1.mem_type = qnn_abi::kTensorMemTypeMemHandle;
      t.v1.mem_handle = mh;
    } else {
      t.v1.mem_type = qnn_abi::kTensorMemTypeRaw;
      t.v1.client_buf.data = ptr;
      t.v1.client_buf.data_size = static_cast<uint32_t>(bytes);
    }
    return t;
  };

  qnn_abi::Tensor in_tensor = build_tensor(input_specs_[0], req.input_dma_fd,
                                           const_cast<void*>(req.input_ptr), req.input_bytes);
  qnn_abi::Tensor out_tensor =
      build_tensor(output_specs_[0], req.output_dma_fd, req.output_ptr, req.output_bytes);
  if (in_tensor.v1.mem_type == qnn_abi::kTensorMemTypeRaw && !in_tensor.v1.client_buf.data) {
    return false;
  }
  if (out_tensor.v1.mem_type == qnn_abi::kTensorMemTypeRaw && !out_tensor.v1.client_buf.data) {
    return false;
  }

  // Time only the actual Hexagon HTP graph_execute() call, excluding upstream
  // GPU scene render time waited on wait_sync_fd.
  const auto t_exec = std::chrono::steady_clock::now();
  const bool exec_ok =
      qnn_ops_.graph_execute(qnn_graph_handle_, &in_tensor, 1u, &out_tensor, 1u, nullptr,
                             nullptr) == qnn_abi::kSuccess;
  if (out_npu_ms) {
    *out_npu_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t_exec)
                      .count();
  }
  return exec_ok;
#else
  return false;
#endif
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
