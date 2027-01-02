#pragma once
/**
 * Clean-room Qualcomm QNN HTP / LiteRT NPU runtime loader & async execution
 * backend (zero compile-time proprietary library dependency).
 */

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <rex/ui/vulkan/npu_device_probe.h>
#include <rex/ui/vulkan/qnn_c_abi.h>

namespace rex {
namespace ui {
namespace vulkan {

enum class QnnHtpPowerProfile : uint32_t {
  kAsyncEco = 0,
  kAsyncMid = 1,
  kBalanced = 2,
  kIdle = 3,
};

struct QnnHtpTelemetry {
  uint64_t executed_frames = 0;
  uint64_t fallback_count = 0;
  uint64_t dma_buf_registrations = 0;
  double last_npu_ms = 0.0;
  double avg_npu_ms = 0.0;
  bool burst_power_active = false;
  bool using_litert = false;
  bool perf_infra_active = false;
  QnnHtpPowerProfile active_power_profile = QnnHtpPowerProfile::kAsyncEco;
};

struct QnnHtpExecutionRequest {
  const void* input_ptr = nullptr;
  size_t input_bytes = 0;
  void* output_ptr = nullptr;
  size_t output_bytes = 0;
  int input_dma_fd = -1;
  int output_dma_fd = -1;
  int wait_sync_fd = -1;
  uint32_t width = 0;
  uint32_t height = 0;
};

struct QnnTensorSpec {
  uint32_t id = 0;
  std::string name;
  uint32_t type = qnn_abi::kTensorTypeAppWrite;
  uint32_t data_format = qnn_abi::kTensorDataFormatFlatBuffer;
  uint32_t data_type = qnn_abi::kDataTypeUfixedPoint8;
  qnn_abi::QuantizeParams quantize_params{};
  std::vector<uint32_t> dims;
};

class QnnHtpBackend {
 public:
  QnnHtpBackend() = default;
  ~QnnHtpBackend();

  QnnHtpBackend(const QnnHtpBackend&) = delete;
  QnnHtpBackend& operator=(const QnnHtpBackend&) = delete;

  // Probes libQnnHtp.so + Hexagon HTP backend/device creation without a model
  // binary, logging exact QNN API version and FastRPC/CDSP readiness.
  static bool ProbeHtpRuntime(const NpuCapabilities& caps, std::string* details_out = nullptr);

  // Dynamically loads libQnnHtp.so (via QnnInterface_getProviders v2 vtable,
  // with ADSP_LIBRARY_PATH configured) and optional libQnnSystem.so
  // (QnnSystemInterface_getProviders), validates/loads the target model pack,
  // and extracts input/output tensor metadata.
  bool Initialize(const NpuCapabilities& caps, const std::filesystem::path& model_path,
                  uint32_t expected_in_w = 0, uint32_t expected_in_h = 0,
                  uint32_t expected_in_c = 0, std::string* error_out = nullptr);

  void Shutdown();

  bool IsReady() const noexcept { return ready_.load(std::memory_order_acquire); }
  bool HasExecutableGraph() const noexcept { return qnn_graph_handle_ != nullptr; }
  const NpuModelPack& LoadedModel() const noexcept { return loaded_model_; }
  const std::vector<uint32_t>& InputDims() const noexcept {
    static const std::vector<uint32_t> kEmpty;
    return input_specs_.empty() ? kEmpty : input_specs_[0].dims;
  }
  const std::vector<uint32_t>& OutputDims() const noexcept {
    static const std::vector<uint32_t> kEmpty;
    return output_specs_.empty() ? kEmpty : output_specs_[0].dims;
  }
  QnnHtpTelemetry GetTelemetry() const;

  // Selects the Hexagon HTP DCVS + HMX power profile (async_eco, async_mid,
  // balanced, idle). Safe to call from any thread; no-ops if perf infra is
  // unavailable on the target driver.
  void SetPowerProfile(QnnHtpPowerProfile profile);

  // Submits one inference job onto the dedicated non-Prime async NPU worker
  // thread and waits up to timeout_ms for completion (returning false on
  // timeout/error so the caller can cleanly fall back to GPU).
  bool ExecuteSyncOrFallback(const QnnHtpExecutionRequest& req, uint32_t timeout_ms = 12);

  // Non-blocking double-buffered async submission: enqueues frame N onto the
  // non-Prime NPU worker thread and returns immediately (0 ms GPU stall).
  // Pair with WaitAsync() on frame N+1 before reading the completed output.
  bool SubmitAsync(const QnnHtpExecutionRequest& req);
  bool WaitAsync(uint32_t timeout_ms = 20);
  bool HasInFlightAsync() const;

 private:
  void WorkerMain();
  void InitPerfInfrastructureLocked();
  bool ApplyPowerProfileLocked(QnnHtpPowerProfile profile);
  bool CompilePortableWeightPackLocked(const NpuCapabilities& caps,
                                       const std::filesystem::path& weight_path,
                                       uint32_t in_w, uint32_t in_h,
                                       std::filesystem::path* out_cached_bin,
                                       std::string* out_error);
  bool ExecuteOnHtpLocked(const QnnHtpExecutionRequest& req, double* out_npu_ms);
  qnn_abi::MemHandle GetOrRegisterDmaBufLocked(int dma_fd, void* mapped_ptr,
                                               const QnnTensorSpec& spec);
  void DeregisterAllMemsLocked();

  std::atomic<bool> ready_{false};
  std::atomic<bool> stop_worker_{false};
  void* qnn_lib_handle_ = nullptr;
  void* qnn_sys_lib_handle_ = nullptr;
  void* qnn_prepare_lib_handle_ = nullptr;
  void* litert_lib_handle_ = nullptr;
  qnn_abi::InterfaceV2Table qnn_ops_{};
  qnn_abi::BackendHandle qnn_backend_handle_ = nullptr;
  qnn_abi::DeviceHandle qnn_device_handle_ = nullptr;
  qnn_abi::ContextHandle qnn_context_handle_ = nullptr;
  qnn_abi::GraphHandle qnn_graph_handle_ = nullptr;
  qnn_abi::HtpDevicePerfInfrastructure perf_infra_{};
  uint32_t power_config_id_ = 0;
  bool has_power_config_id_ = false;
  QnnHtpPowerProfile desired_power_profile_ = QnnHtpPowerProfile::kAsyncEco;
  QnnHtpPowerProfile applied_power_profile_ = QnnHtpPowerProfile::kIdle;
  uint32_t consecutive_slow_frames_ = 0;
  uint32_t consecutive_fast_frames_ = 0;
  std::string graph_name_;
  std::vector<QnnTensorSpec> input_specs_;
  std::vector<QnnTensorSpec> output_specs_;
  std::unordered_map<int, qnn_abi::MemHandle> registered_dma_mems_;
  NpuModelPack loaded_model_{};
  std::vector<uint8_t> model_bytes_;

  std::thread worker_;
  mutable std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  bool has_pending_job_ = false;
  bool job_in_flight_ = false;
  bool job_completed_ = false;
  bool job_succeeded_ = false;
  QnnHtpExecutionRequest pending_req_{};
  QnnHtpTelemetry telemetry_{};
};

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
