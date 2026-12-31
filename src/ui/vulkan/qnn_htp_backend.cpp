/**
 * Clean-room Qualcomm QNN HTP / LiteRT NPU runtime loader & async execution
 * backend. Dynamically loads libQnnHtp.so (via QnnInterface_getProviders v2
 * vtable) and optional libQnnSystem.so (via QnnSystemInterface_getProviders)
 * via dlopen() so zero proprietary blobs exist at compile time. Supports
 * zero-copy DMA-BUF / ION tensor binding via QnnMem_register with raw-buffer
 * fallback and strict handle-gated execution.
 */

#include <rex/ui/vulkan/qnn_htp_backend.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include <rex/logging.h>

#if defined(__ANDROID__) || defined(__linux__)
#include <dlfcn.h>
#include <poll.h>
#include <unistd.h>
#endif

namespace rex {
namespace ui {
namespace vulkan {

namespace {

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
  // Read validated model binary bytes into memory (max 256 MiB).
  std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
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
    telemetry_.burst_power_active = true;
    REXLOG_INFO("QnnHtpBackend: loaded QNN v{} graph '{}' ({} in, {} out) on Hexagon {}", api_ver,
                graph_name_, input_specs_.size(), output_specs_.size(), caps.arch_name);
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
  graph_name_.clear();
  input_specs_.clear();
  output_specs_.clear();
  model_bytes_.clear();
  loaded_model_ = {};
}

QnnHtpTelemetry QnnHtpBackend::GetTelemetry() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return telemetry_;
}

bool QnnHtpBackend::ExecuteSyncOrFallback(const QnnHtpExecutionRequest& req, uint32_t timeout_ms) {
  if (!IsReady() || !HasExecutableGraph()) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++telemetry_.fallback_count;
    return false;
  }
  std::unique_lock<std::mutex> lock(mutex_);
  pending_req_ = req;
  has_pending_job_ = true;
  job_completed_ = false;
  job_succeeded_ = false;
  cv_work_.notify_one();

  const bool finished = cv_done_.wait_for(
      lock, std::chrono::milliseconds(timeout_ms), [this]() { return job_completed_; });
  if (!finished || !job_succeeded_) {
    ++telemetry_.fallback_count;
    return false;
  }
  return true;
}

void QnnHtpBackend::WorkerMain() {
  while (true) {
    QnnHtpExecutionRequest req{};
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_work_.wait(lock, [this]() {
        return stop_worker_.load(std::memory_order_acquire) || has_pending_job_;
      });
      if (stop_worker_.load(std::memory_order_acquire)) {
        break;
      }
      req = pending_req_;
      has_pending_job_ = false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = ExecuteOnHtpLocked(req);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (ok) {
        ++telemetry_.executed_frames;
        telemetry_.last_npu_ms = ms;
        telemetry_.avg_npu_ms =
            (telemetry_.executed_frames == 1) ? ms : (telemetry_.avg_npu_ms * 0.9 + ms * 0.1);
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

bool QnnHtpBackend::ExecuteOnHtpLocked(const QnnHtpExecutionRequest& req) {
  if (!qnn_graph_handle_ || !qnn_ops_.graph_execute || req.input_bytes == 0 ||
      req.output_bytes == 0 || input_specs_.empty() || output_specs_.empty()) {
    return false;
  }
#if defined(__ANDROID__)
  // Wait on GPU->NPU sync_fd via poll() before closing (zero vkQueueWaitIdle).
  if (req.wait_sync_fd >= 0) {
    struct pollfd pfd {};
    pfd.fd = req.wait_sync_fd;
    pfd.events = POLLIN;
    const int prc = poll(&pfd, 1, 8);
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

  return qnn_ops_.graph_execute(qnn_graph_handle_, &in_tensor, 1u, &out_tensor, 1u, nullptr,
                                nullptr) == qnn_abi::kSuccess;
#else
  return false;
#endif
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
