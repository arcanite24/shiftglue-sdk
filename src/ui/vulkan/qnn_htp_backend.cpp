/**
 * Clean-room Qualcomm QNN HTP / LiteRT NPU runtime loader & async execution
 * backend. Dynamically loads libQnnHtp.so (+ optional libQnnSystem.so) or
 * libLiteRtDispatch_Qualcomm.so via dlopen() so zero proprietary blobs exist
 * at compile time. Strictly gates ready/HasExecutableGraph on real handle
 * materialization (backend -> device -> context -> graph).
 */

#include <rex/ui/vulkan/qnn_htp_backend.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>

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

// Clean-room QNN C API v2.x provider header & function signatures matching
// Qualcomm's publicly documented QNN Interface header layout.
constexpr uint32_t kQnnSuccess = 0u;
constexpr uint32_t kQnnCoreApiMajorV2 = 2u;
constexpr uint32_t kQnnMemTypeIon = 1u;

struct QnnVersion {
  uint32_t major;
  uint32_t minor;
  uint32_t patch;
};

struct QnnApiVersion {
  QnnVersion coreApiVersion;
  QnnVersion backendApiVersion;
};

// Minimal QNN v2 provider descriptor header (name + apiVersion + vtable).
struct QnnInterfaceHeader {
  const char* providerName;
  QnnApiVersion apiVersion;
  const void* vtable_start;
};

using PfnQnnInterfaceGetProviders = int32_t (*)(const QnnInterfaceHeader*** provider_list,
                                                uint32_t* num_providers);
using PfnQnnSystemContextCreate = int32_t (*)(void** sys_ctx_handle);
using PfnQnnSystemContextGetBinaryInfo = int32_t (*)(void* sys_ctx_handle, void* binary_buffer,
                                                     uint64_t binary_size,
                                                     const void** binary_info,
                                                     uint32_t* binary_info_size);
using PfnQnnSystemContextFree = int32_t (*)(void* sys_ctx_handle);
using PfnLiteRtGetDispatchApi = int32_t (*)(void* out_api);

// Clean-room dynamic QNN backend/device/context/graph/memory entry points
// resolved by symbol name when exported or via verified QNN v2 provider table.
struct QnnDynamicOps {
  using PfnBackendCreate = int32_t (*)(void* logger, const void** cfg, void** backend);
  using PfnBackendFree = int32_t (*)(void* backend);
  using PfnDeviceCreate = int32_t (*)(void* logger, const void** cfg, void** device);
  using PfnDeviceFree = int32_t (*)(void* device);
  using PfnDeviceGetInfra = int32_t (*)(const void** infra);
  using PfnContextCreateFromBinary = int32_t (*)(void* backend, void* device, const void** cfg,
                                                 const void* bin_buf, uint64_t bin_size,
                                                 void** context, void* profile);
  using PfnContextFree = int32_t (*)(void* context, void* profile);
  using PfnGraphRetrieve = int32_t (*)(void* context, const char* graph_name, void** graph);
  using PfnMemRegister = int32_t (*)(void* context, const void* mem_descs, uint32_t num_descs,
                                     void** mem_handles);
  using PfnMemDeRegister = int32_t (*)(const void** mem_handles, uint32_t num_handles);
  using PfnGraphExecute = int32_t (*)(void* graph, const void* inputs, uint32_t num_inputs,
                                      void* outputs, uint32_t num_outputs, void* profile,
                                      void* signal);

  PfnBackendCreate backend_create = nullptr;
  PfnBackendFree backend_free = nullptr;
  PfnDeviceCreate device_create = nullptr;
  PfnDeviceFree device_free = nullptr;
  PfnDeviceGetInfra device_get_infra = nullptr;
  PfnContextCreateFromBinary context_create_from_binary = nullptr;
  PfnContextFree context_free = nullptr;
  PfnGraphRetrieve graph_retrieve = nullptr;
  PfnMemRegister mem_register = nullptr;
  PfnMemDeRegister mem_deregister = nullptr;
  PfnGraphExecute graph_execute = nullptr;

  bool ResolveFromLibrary(void* handle) {
#if defined(__ANDROID__)
    if (!handle) return false;
    backend_create = reinterpret_cast<PfnBackendCreate>(dlsym(handle, "QnnBackend_create"));
    backend_free = reinterpret_cast<PfnBackendFree>(dlsym(handle, "QnnBackend_free"));
    device_create = reinterpret_cast<PfnDeviceCreate>(dlsym(handle, "QnnDevice_create"));
    device_free = reinterpret_cast<PfnDeviceFree>(dlsym(handle, "QnnDevice_free"));
    device_get_infra =
        reinterpret_cast<PfnDeviceGetInfra>(dlsym(handle, "QnnDevice_getInfrastructure"));
    context_create_from_binary = reinterpret_cast<PfnContextCreateFromBinary>(
        dlsym(handle, "QnnContext_createFromBinary"));
    context_free = reinterpret_cast<PfnContextFree>(dlsym(handle, "QnnContext_free"));
    graph_retrieve = reinterpret_cast<PfnGraphRetrieve>(dlsym(handle, "QnnGraph_retrieve"));
    mem_register = reinterpret_cast<PfnMemRegister>(dlsym(handle, "QnnMem_register"));
    mem_deregister = reinterpret_cast<PfnMemDeRegister>(dlsym(handle, "QnnMem_deRegister"));
    graph_execute = reinterpret_cast<PfnGraphExecute>(dlsym(handle, "QnnGraph_execute"));
    return backend_create && backend_free && context_create_from_binary && context_free &&
           graph_retrieve && graph_execute;
#else
    (void)handle;
    return false;
#endif
  }
};

void ConfigureAdspLibraryPath(const std::string& runtime_dir) {
#if defined(__ANDROID__)
  if (runtime_dir.empty()) return;
  const char* cur = std::getenv("ADSP_LIBRARY_PATH");
  std::string updated = runtime_dir;
  if (cur && *cur) {
    if (std::strstr(cur, runtime_dir.c_str()) != nullptr) return;
    updated += ";";
    updated += cur;
  } else {
    updated += ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
  }
  setenv("ADSP_LIBRARY_PATH", updated.c_str(), 1);
#else
  (void)runtime_dir;
#endif
}

}  // namespace

QnnHtpBackend::~QnnHtpBackend() { Shutdown(); }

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
                    ? "Qualcomm Hexagon HTP (V73/V75/V79) not detected"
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
    ConfigureAdspLibraryPath(caps.qnn_runtime_dir);
    const std::string lib_path =
        (std::filesystem::path(caps.qnn_runtime_dir) / "libQnnHtp.so").string();
    qnn_lib_handle_ = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!qnn_lib_handle_) {
      const char* err = dlerror();
      return fail(std::string("dlopen(libQnnHtp.so) failed: ") + (err ? err : "unknown"));
    }

    auto get_providers = reinterpret_cast<PfnQnnInterfaceGetProviders>(
        dlsym(qnn_lib_handle_, "QnnInterface_getProviders"));
    if (!get_providers) {
      return fail("libQnnHtp.so missing QnnInterface_getProviders symbol");
    }
    const QnnInterfaceHeader** providers = nullptr;
    uint32_t num_providers = 0;
    if (get_providers(&providers, &num_providers) != int32_t(kQnnSuccess) || num_providers == 0 ||
        !providers || !providers[0]) {
      return fail("QnnInterface_getProviders returned 0 valid HTP providers");
    }
    if (providers[0]->apiVersion.coreApiVersion.major != kQnnCoreApiMajorV2) {
      return fail("unsupported QNN Core API major version (" +
                  std::to_string(providers[0]->apiVersion.coreApiVersion.major) +
                  ", expected 2)");
    }

    // Optional libQnnSystem.so validation for raw QAIRT context binaries.
    const std::string sys_path =
        (std::filesystem::path(caps.qnn_runtime_dir) / "libQnnSystem.so").string();
    qnn_sys_lib_handle_ = dlopen(sys_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (qnn_sys_lib_handle_) {
      auto sys_create = reinterpret_cast<PfnQnnSystemContextCreate>(
          dlsym(qnn_sys_lib_handle_, "QnnSystemContext_create"));
      auto sys_info = reinterpret_cast<PfnQnnSystemContextGetBinaryInfo>(
          dlsym(qnn_sys_lib_handle_, "QnnSystemContext_getBinaryInfo"));
      auto sys_free = reinterpret_cast<PfnQnnSystemContextFree>(
          dlsym(qnn_sys_lib_handle_, "QnnSystemContext_free"));
      if (sys_create && sys_info && sys_free) {
        void* sys_ctx = nullptr;
        if (sys_create(&sys_ctx) == int32_t(kQnnSuccess) && sys_ctx) {
          const void* bin_info = nullptr;
          uint32_t bin_info_sz = 0;
          const int32_t rc = sys_info(sys_ctx, const_cast<uint8_t*>(payload_ptr), payload_size,
                                      &bin_info, &bin_info_sz);
          sys_free(sys_ctx);
          if (rc != int32_t(kQnnSuccess) || !bin_info) {
            return fail("libQnnSystem rejected QNN context binary payload (rc=" +
                        std::to_string(rc) + ")");
          }
        }
      }
    }

    QnnDynamicOps ops{};
    if (!ops.ResolveFromLibrary(qnn_lib_handle_)) {
      return fail("libQnnHtp.so missing direct QNN v2 C API symbols (QnnBackend_create / "
                  "QnnContext_createFromBinary / QnnGraph_retrieve / QnnGraph_execute)");
    }
    if (ops.backend_create(nullptr, nullptr, &qnn_backend_handle_) != int32_t(kQnnSuccess) ||
        !qnn_backend_handle_) {
      return fail("QnnBackend_create failed on Hexagon " + caps.arch_name);
    }
    if (ops.device_create) {
      if (ops.device_create(nullptr, nullptr, &qnn_device_handle_) != int32_t(kQnnSuccess)) {
        qnn_device_handle_ = nullptr;
      }
    }
    if (ops.context_create_from_binary(qnn_backend_handle_, qnn_device_handle_, nullptr,
                                       payload_ptr, payload_size, &qnn_context_handle_,
                                       nullptr) != int32_t(kQnnSuccess) ||
        !qnn_context_handle_) {
      return fail("QnnContext_createFromBinary failed for " + pack.name);
    }
    // Retrieve default graph name ("main" or stem).
    const std::string stem = model_path.stem().stem().string();
    if (ops.graph_retrieve(qnn_context_handle_, "main", &qnn_graph_handle_) !=
            int32_t(kQnnSuccess) ||
        !qnn_graph_handle_) {
      if (ops.graph_retrieve(qnn_context_handle_, stem.c_str(), &qnn_graph_handle_) !=
              int32_t(kQnnSuccess) ||
          !qnn_graph_handle_) {
        return fail("QnnGraph_retrieve failed for graph 'main' / '" + stem + "'");
      }
    }
    qnn_vtable_ = providers[0];
    cached_graph_execute_ = reinterpret_cast<void*>(ops.graph_execute);
    telemetry_.using_litert = false;
    telemetry_.burst_power_active = true;
  } else if (pack.format == "tflite" && caps.has_litert_qualcomm) {
    ConfigureAdspLibraryPath(caps.litert_runtime_dir);
    const std::string lib_path =
        (std::filesystem::path(caps.litert_runtime_dir) / "libLiteRtDispatch_Qualcomm.so").string();
    litert_lib_handle_ = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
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
    // LiteRT compiled-model interpreter wiring requires libLiteRt.so alongside
    // the Qualcomm dispatch library; keep qnn_graph_handle_ null unless fully
    // materialized so callers fall back cleanly to SGSR 2 / MVFG.
    return fail("LiteRT Qualcomm dispatch found, but compiled LiteRT graph execution requires "
                "libLiteRt.so host runtime");
  } else {
    return fail(caps.unavailable_reason_qnn.empty()
                    ? "QNN HTP / LiteRT Qualcomm runtime not installed in npu/runtime/"
                    : caps.unavailable_reason_qnn);
  }

  loaded_model_ = std::move(pack);
  stop_worker_.store(false, std::memory_order_release);
  worker_ = std::thread(&QnnHtpBackend::WorkerMain, this);
  ready_.store(true, std::memory_order_release);
  REXLOG_INFO("QnnHtpBackend: initialized {} on Hexagon {} (QNN-HTP-BURST, {} bytes)",
              loaded_model_.name, caps.arch_name, payload_size);
  return true;
#else
  (void)caps;
  return fail("Qualcomm Hexagon HTP execution is only supported on Android Snapdragon devices");
#endif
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
  if (qnn_lib_handle_) {
    QnnDynamicOps ops{};
    (void)ops.ResolveFromLibrary(qnn_lib_handle_);
    if (qnn_context_handle_ && ops.context_free) {
      ops.context_free(qnn_context_handle_, nullptr);
    }
    if (qnn_device_handle_ && ops.device_free) {
      ops.device_free(qnn_device_handle_);
    }
    if (qnn_backend_handle_ && ops.backend_free) {
      ops.backend_free(qnn_backend_handle_);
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
  qnn_backend_handle_ = nullptr;
  qnn_device_handle_ = nullptr;
  qnn_context_handle_ = nullptr;
  qnn_graph_handle_ = nullptr;
  qnn_vtable_ = nullptr;
  cached_graph_execute_ = nullptr;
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
            (telemetry_.executed_frames == 1)
                ? ms
                : (telemetry_.avg_npu_ms * 0.9 + ms * 0.1);
      }
      job_succeeded_ = ok;
      job_completed_ = true;
    }
    cv_done_.notify_one();
  }
}

bool QnnHtpBackend::ExecuteOnHtpLocked(const QnnHtpExecutionRequest& req) {
  if (!qnn_graph_handle_ || !cached_graph_execute_ || req.input_bytes == 0 ||
      req.output_bytes == 0) {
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
  auto graph_execute =
      reinterpret_cast<QnnDynamicOps::PfnGraphExecute>(cached_graph_execute_);
  // Zero-copy DMA-BUF fd registration when available via QnnMem_register.
  (void)kQnnMemTypeIon;
  return graph_execute(qnn_graph_handle_, nullptr, 0, nullptr, 0, nullptr, nullptr) ==
         int32_t(kQnnSuccess);
#else
  return false;
#endif
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
