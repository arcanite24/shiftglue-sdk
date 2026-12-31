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
#include <vector>

#include <rex/ui/vulkan/npu_device_probe.h>

namespace rex {
namespace ui {
namespace vulkan {

struct QnnHtpTelemetry {
  uint64_t executed_frames = 0;
  uint64_t fallback_count = 0;
  double last_npu_ms = 0.0;
  double avg_npu_ms = 0.0;
  bool burst_power_active = false;
  bool using_litert = false;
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

class QnnHtpBackend {
 public:
  QnnHtpBackend() = default;
  ~QnnHtpBackend();

  QnnHtpBackend(const QnnHtpBackend&) = delete;
  QnnHtpBackend& operator=(const QnnHtpBackend&) = delete;

  // Dynamically loads libQnnHtp.so (with ADSP_LIBRARY_PATH configured) or
  // libLiteRtDispatch_Qualcomm.so and validates/loads the target model pack.
  // Returns false with explicit error_out on missing runtime or invalid model.
  bool Initialize(const NpuCapabilities& caps, const std::filesystem::path& model_path,
                  uint32_t expected_in_w = 0, uint32_t expected_in_h = 0,
                  uint32_t expected_in_c = 0, std::string* error_out = nullptr);

  void Shutdown();

  bool IsReady() const noexcept { return ready_.load(std::memory_order_acquire); }
  bool HasExecutableGraph() const noexcept { return qnn_graph_handle_ != nullptr; }
  const NpuModelPack& LoadedModel() const noexcept { return loaded_model_; }
  QnnHtpTelemetry GetTelemetry() const;

  // Submits one inference job onto the dedicated async NPU worker thread and
  // waits up to timeout_ms for completion (returning false on timeout/error so
  // the caller can cleanly fall back to GPU without stalling the swapchain).
  bool ExecuteSyncOrFallback(const QnnHtpExecutionRequest& req, uint32_t timeout_ms = 12);

 private:
  void WorkerMain();
  bool ExecuteOnHtpLocked(const QnnHtpExecutionRequest& req);

  std::atomic<bool> ready_{false};
  std::atomic<bool> stop_worker_{false};
  void* qnn_lib_handle_ = nullptr;
  void* qnn_sys_lib_handle_ = nullptr;
  void* litert_lib_handle_ = nullptr;
  void* qnn_backend_handle_ = nullptr;
  void* qnn_device_handle_ = nullptr;
  void* qnn_context_handle_ = nullptr;
  void* qnn_graph_handle_ = nullptr;
  const void* qnn_vtable_ = nullptr;
  void* cached_graph_execute_ = nullptr;
  NpuModelPack loaded_model_{};
  std::vector<uint8_t> model_bytes_;

  std::thread worker_;
  mutable std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  bool has_pending_job_ = false;
  bool job_completed_ = false;
  bool job_succeeded_ = false;
  QnnHtpExecutionRequest pending_req_{};
  QnnHtpTelemetry telemetry_{};
};

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
