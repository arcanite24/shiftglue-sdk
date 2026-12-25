/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <array>
#include <chrono>
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>  // __rdtsc
#endif
#include <atomic>
#include <cstring>
#include <functional>
#include <deque>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <rex/graphics/register_file.h>
#include <rex/graphics/fh1_frame_inspector.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/xenos.h>
#include <rex/memory.h>
#include <rex/memory/ring_buffer.h>
#include <rex/system/xthread.h>
#include <rex/thread.h>
#include <rex/ui/presenter.h>

namespace rex::stream {
class ByteStream;
}  // namespace rex::stream

namespace rex::system::d3d_draw {
struct Description;
}  // namespace rex::system::d3d_draw

namespace rex::system {
struct NativeSceneBridge;
}

namespace rex::graphics {

class GraphicsSystem;
class Shader;
struct D3dPageWatch;

enum class ReadbackResolveMode {
  kDisabled,
  kFast,
  kSome,
  kFull,
};

struct SwapState {
  // Lock must be held when changing data in this structure.
  std::mutex mutex;
  // Dimensions of the framebuffer textures. Should match window size.
  uint32_t width = 0;
  uint32_t height = 0;
  // Current front buffer, being drawn to the screen.
  uintptr_t front_buffer_texture = 0;
  // Current back buffer, being updated by the CP.
  uintptr_t back_buffer_texture = 0;
  // Backend data
  void* backend_data = nullptr;
  // Whether the back buffer is dirty and a swap is pending.
  bool pending = false;
};

enum class SwapMode {
  kNormal,
  kIgnored,
};

enum class GammaRampType {
  kUnknown = 0,
  kTable,
  kPWL,
};

class CommandProcessor {
 public:
  enum class SwapPostEffect {
    kNone,
    kFxaa,
    kFxaaExtreme,
    kSmaa,
  };

  CommandProcessor(GraphicsSystem* graphics_system, system::KernelState* kernel_state);
  virtual ~CommandProcessor();

  uint32_t counter() const { return counter_; }
  void increment_counter() { counter_++; }

  Shader* active_vertex_shader() const { return active_vertex_shader_; }
  Shader* active_pixel_shader() const { return active_pixel_shader_; }
  // The draw resolution scale in use (any thread): the backend sets it at
  // setup and when it switches scale at run time.
  uint32_t draw_resolution_scale() const {
    return draw_resolution_scale_.load(std::memory_order_relaxed);
  }
  uint64_t bin_mask() const { return bin_mask_; }
  uint64_t bin_select() const { return bin_select_; }
  // FH1: the last resolve of the screen's shadow mask (any thread).
  // fh1_shadow_mask_resolves counts them, so a title hook that keeps the mask
  // lit sees when the game wrote it again.
  void set_fh1_shadow_mask(uint32_t base, uint32_t length) {
    fh1_shadow_mask_.store(uint64_t(base) << 32 | length, std::memory_order_relaxed);
    fh1_shadow_mask_resolves_.fetch_add(1, std::memory_order_release);
  }
  // FH1 (#1070): the title's scene runs at a smaller size with its three
  // 720p bands scaled (pinyon_shift_fh1_scene_size). The static world's
  // command lists keep the 720p bands' window offset and window scissor;
  // while a size is set, writes of exactly those values into a surface of
  // the scene's pitch are rewritten to the scaled bands. 0x0 turns it off.
  void set_fh1_scene_size(uint32_t width, uint32_t height) {
    fh1_scene_size_.store(width && height ? (height << 16) | width : 0,
                          std::memory_order_relaxed);
  }
  virtual void SetNativeSceneBridge(const system::NativeSceneBridge* bridge) { (void)bridge; }
  virtual void SetNative3dBypassActive(bool active) { (void)active; }
  virtual bool IsNative3dBypassActive() const { return false; }
  virtual void SetNativeFullBypassActive(bool active) { (void)active; }
  virtual bool IsNativeFullBypassActive() const { return false; }
  virtual bool HasNativeReadbackTargets() const { return false; }
  virtual void WriteFh1WarmLuminance(float adapted_luminance) { (void)adapted_luminance; }
  uint32_t fh1_scene_width() const {
    return fh1_scene_size_.load(std::memory_order_relaxed) & 0xFFFF;
  }
  uint32_t fh1_scene_height() const {
    return fh1_scene_size_.load(std::memory_order_relaxed) >> 16;
  }
  bool fh1_shadow_mask(uint32_t* base, uint32_t* length, uint32_t* resolves) const {
    if (resolves) *resolves = fh1_shadow_mask_resolves_.load(std::memory_order_acquire);
    const uint64_t mask = fh1_shadow_mask_.load(std::memory_order_relaxed);
    *base = uint32_t(mask >> 32);
    *length = uint32_t(mask);
    return mask != 0;
  }

  virtual bool Initialize();
  virtual void Shutdown();

  void CallInThread(std::function<void()> fn);

  virtual void ClearCaches();
  virtual void InvalidateGpuMemory();

  // "Desired" is for the external thread managing the post-processing effect.
  SwapPostEffect GetDesiredSwapPostEffect() const { return swap_post_effect_desired_; }
  void SetDesiredSwapPostEffect(SwapPostEffect swap_post_effect);
  // Implementations must not make assumptions that the front buffer will
  // necessarily be a resolve destination - it may be a texture generated by any
  // means like written to by the CPU or loaded from a file (the disclaimer
  // screen right in the beginning of 4D530AA4 is not a resolved render target,
  // for instance).
  virtual void IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                         uint32_t frontbuffer_height) = 0;

  // May be called not only from the command processor thread when the command
  // processor is paused, and the termination of this function may be explicitly
  // awaited.
  virtual void InitializeShaderStorage(const std::filesystem::path& cache_root, uint32_t title_id,
                                       bool blocking);
  virtual uint64_t WaitForShaderStoragePrewarm() { return 0; }

  void InitializeRingBuffer(uint32_t ptr, uint32_t size_log2);
  void EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2);

  void UpdateWritePointer(uint32_t value);

  void ExecutePacket(uint32_t ptr, uint32_t count);

  // Frame dumps: while set, the recorder sees the raw (big-endian) dwords of
  // every packet executed, indirect buffers flattened into their packets.
  using PacketRecorder = std::function<void(const uint32_t* dwords, uint32_t count)>;
  void SetPacketRecorder(PacketRecorder recorder) { packet_recorder_ = std::move(recorder); }
  // Executes big-endian packets from host memory as if read from the ring.
  bool ExecuteHostPackets(const uint32_t* dwords, uint32_t count);
  // Replays a frame dump requested at startup (fh1_frame_replay); called on
  // the command processor thread once shader storage is initialized.
  virtual void RunRequestedFrameReplay() {}
  // Restore a full dump register file without triggering MMIO write effects.
  virtual void RestoreFrameDumpRegisters(std::span<const uint32_t> registers);
  virtual std::shared_ptr<Fh1FrameInspector> frame_inspector() const { return {}; }
  virtual bool OpenInspectionDump(const std::filesystem::path&, Fh1InspectionView) { return false; }

  bool is_paused() const { return paused_; }
  void Pause();
  void Resume();
  // While paused, wakes the commands thread once to release the caches it
  // can rebuild (OnReduceMemory), then pauses it again.
  void ReduceMemoryWhilePaused();

  bool Save(::rex::stream::ByteStream* stream);
  bool Restore(::rex::stream::ByteStream* stream);

 protected:
  struct IndexBufferInfo {
    xenos::IndexFormat format = xenos::IndexFormat::kInt16;
    xenos::Endian endianness = xenos::Endian::kNone;
    uint32_t count = 0;
    uint32_t guest_base = 0;
    size_t length = 0;
  };

  void WorkerThreadMain();
  virtual bool SetupContext() = 0;
  virtual void ShutdownContext() = 0;

  virtual void WriteRegister(uint32_t index, uint32_t value);
  uint32_t ReadRegisterValue(uint32_t index) const;
  virtual void WriteRegistersFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  // As WriteRegistersFromMem with host byte order values: the recorder's runs,
  // which the decoder swapped when recording them. The default swaps them back
  // for backends that only override WriteRegistersFromMem.
  virtual void WriteRegistersHost(uint32_t start_index, const uint32_t* values,
                                  uint32_t num_registers);
  // Recorder time spent executing record batches since startup (the
  // recorder thread only; RR-0.1's coverage check).
  uint64_t record_batch_ns_ = 0;
  // RR-0.1's clock: the time-stamp counter on x86 (a few cycles a read),
  // steady-clock nanoseconds elsewhere; converted to nanoseconds when logged.
  static uint64_t CostTicks() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
#endif
  }
  // With record_cost_enabled_ (gpu_draw_cost_model), the batch time by entry:
  // draw records (IssueDraw and its record handling), single register writes
  // and calls.
  bool record_cost_enabled_ = false;
  // In CostTicks units despite the names' unit, like record_batch_ticks_.
  uint64_t record_draws_ns_ = 0, record_ones_ns_ = 0, record_calls_ns_ = 0;
  uint64_t record_batch_ticks_ = 0, record_entries_ = 0;
  // PD-0.2 entry census, with record_cost_enabled_: single registers by
  // register, runs by class (render state, float, fetch, bool and loop,
  // other) with their registers, calls and batches; and on the decoder,
  // source runs and the sub-runs elision split them into.
  struct RecordCensus {
    uint64_t ones[RegisterFile::kRegisterCount] = {};
    uint64_t ones_other = 0;
    uint64_t runs[5] = {}, run_registers[5] = {};
    uint64_t calls = 0, batches = 0, draws = 0;
    // Scratch register writes: repeating the value, and written back.
    uint64_t scratch_same = 0, scratch_writeback = 0;
  };
  std::unique_ptr<RecordCensus> record_census_;
  static uint32_t RecordRunClass(uint32_t start_index);
  std::atomic<uint64_t> decode_source_runs_{0}, decode_sub_runs_{0};
  std::atomic<uint64_t> decode_shader_loads_{0}, decode_shader_loads_skipped_{0};
  std::atomic<uint64_t> decode_scratch_writes_{0}, decode_scratch_recorded_{0};
  // gpu_template_stats (DR-4.2's first stage, recorder thread): each draw's
  // signature (register state, shaders, the fetch constants it uses, the draw
  // packet) in the indirect buffer execution it belongs to, compared at the
  // buffer's end with the same buffer's previous execution, to size what a
  // compiled replay of repeated buffers could skip.
  void TemplateStatsIbBegin(uint64_t ib_key, bool repeat);
  void TemplateStatsIbEnd();
  // Parts 0-5 are the guest-side signature (TemplateStatsDraw); 6-8 are
  // filled after binding (TemplateStatsDrawHost, LS-3.3): the host image
  // views and samplers bound, and whether the draw needed an EDRAM ownership
  // transfer or a shared memory upload. A replayed command segment is invalid
  // when its bound views differ or it would need a transfer the recording did
  // not have; uploads only need revalidation.
  static constexpr size_t kTemplateParts = 9;
  static constexpr size_t kTemplateGuestParts = 6;
  void TemplateStatsDraw(const uint64_t (&parts)[kTemplateGuestParts]);
  void TemplateStatsDrawHost(uint64_t bound_views_hash, bool transferred, bool uploaded);
  void TemplateStatsFrame();
  struct TemplateStatsIb {
    uint64_t key = 0;
    bool repeat = false;
    std::vector<std::array<uint64_t, kTemplateParts>> signatures;
  };
  std::vector<TemplateStatsIb> template_stats_stack_;
  std::unordered_map<uint64_t, std::vector<std::array<uint64_t, kTemplateParts>>>
      template_stats_last_;
  std::unordered_map<uint64_t, uint32_t> template_stats_occurrences_;
  struct TemplateStatsCounts {
    uint64_t frames = 0, draws = 0, draws_in_ibs = 0, draws_in_repeated_ibs = 0,
             draws_matching = 0, draws_in_matching_runs = 0, draws_in_matching_ibs = 0,
             ibs = 0, matching_ibs = 0;
    // Draws at a matching position whose part n matches.
    uint64_t parts_matching[kTemplateParts] = {};
    uint64_t draws_matching_with_constants = 0;
    // LS-3.3: draws with a transfer or an upload; draws whose state matches
    // and whose bound views match too without a transfer (replayable as
    // recorded commands, with fresh constants); and buffers wholly so.
    uint64_t draws_transferring = 0, draws_uploading = 0, draws_replayable = 0,
             replayable_ibs = 0, draws_in_replayable_ibs = 0;
  } template_stats_;
  // A sample of buffers: the register file at their first draw, to count
  // which registers differ from the previous execution's.
  std::unordered_map<uint64_t, std::vector<uint32_t>> template_stats_registers_;
  std::unordered_map<uint32_t, uint64_t> template_stats_register_diffs_;
  // CommandProcessor::WriteRegistersFromMem's own work for host order values.
  void WriteRegistersHostBase(uint32_t start_index, const uint32_t* values,
                              uint32_t num_registers);
  std::vector<uint32_t> write_registers_host_scratch_;
  virtual void WriteRegisterRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                          uint32_t num_registers);
  void WriteALURangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteFetchRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteBoolRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteLoopRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteREGISTERSRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteALURangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteFetchRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteBoolRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteLoopRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteREGISTERSRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);

  PacketRecorder packet_recorder_;

  const reg::DC_LUT_30_COLOR* gamma_ramp_256_entry_table() const {
    return gamma_ramp_256_entry_table_;
  }
  const reg::DC_LUT_PWL_DATA* gamma_ramp_pwl_rgb() const { return gamma_ramp_pwl_rgb_[0]; }
  virtual void OnGammaRamp256EntryTableValueWritten() {}
  virtual void OnGammaRampPWLValueWritten() {}

  virtual void MakeCoherent();
  virtual void PrepareForWait();
  virtual void ReturnFromWait();

  uint32_t ExecutePrimaryBuffer(uint32_t start_index, uint32_t end_index);
  virtual void OnPrimaryBufferEnd() {}
  // Before the command processor does something the guest CPU can observe
  // (writes guest memory, raises an interrupt, swaps, advances the ring read
  // pointer): results the CPU may read from then on must be in guest memory.
  virtual void FlushCpuVisibleResults() {}
#if defined(REXGLUE_ENABLE_CS_PROBES)
  // CS-0.4: run on the recorder, before publishing a guest completion.
  virtual bool AwaitGuestGpuCompletion() { return false; }
  void AwaitGuestGpuCompletionIfRequested();
  // The default backend publishes immediately. Vulkan can retire on a worker.
  virtual void PublishGuestCompletion(std::function<void()> completion);
#endif
  virtual void ExecuteIndirectBuffer(uint32_t ptr, uint32_t length);
  bool ExecutePacket(memory::RingBuffer* reader);
  bool ExecutePacketType0(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType1(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType2(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType3(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType3_ME_INIT(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_NOP(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_INTERRUPT(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_XE_SWAP(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_INDIRECT_BUFFER(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count);
  bool ExecutePacketType3_WAIT_REG_MEM(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_REG_RMW(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_REG_TO_MEM(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_MEM_WRITE(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_COND_WRITE(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_EVENT_WRITE(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_EVENT_WRITE_SHD(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count);
  bool ExecutePacketType3_EVENT_WRITE_EXT(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count);
  virtual bool ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count);
  bool ExecutePacketType3Draw(memory::RingBuffer* reader, uint32_t packet, const char* opcode_name,
                              uint32_t viz_query_condition, uint32_t count_remaining);
  bool ExecutePacketType3_DRAW_INDX(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_DRAW_INDX_2(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_SET_CONSTANT(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_SET_CONSTANT2(memory::RingBuffer* reader, uint32_t packet,
                                        uint32_t count);
  bool ExecutePacketType3_LOAD_ALU_CONSTANT(memory::RingBuffer* reader, uint32_t packet,
                                            uint32_t count);
  bool ExecutePacketType3_SET_SHADER_CONSTANTS(memory::RingBuffer* reader, uint32_t packet,
                                               uint32_t count);
  bool ExecutePacketType3_IM_LOAD(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_IM_LOAD_IMMEDIATE(memory::RingBuffer* reader,

                                            uint32_t packet, uint32_t count);
  bool ExecutePacketType3_INVALIDATE_STATE(memory::RingBuffer* reader, uint32_t packet,
                                           uint32_t count);
  bool ExecutePacketType3_VIZ_QUERY(memory::RingBuffer* reader, uint32_t packet, uint32_t count);

  virtual Shader* LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                             const uint32_t* host_address, uint32_t dword_count) = 0;
  // With the microcode hash computed by the caller (the decoder while split);
  // backends that hash the same way take it, others hash again.
  virtual uint64_t HashShaderMicrocode(const uint32_t* host_address, uint32_t dword_count) const {
    (void)host_address;
    (void)dword_count;
    return 0;
  }
  virtual Shader* LoadShaderHashed(xenos::ShaderType shader_type, uint32_t guest_address,
                                   const uint32_t* host_address, uint32_t dword_count,
                                   uint64_t hash) {
    (void)hash;
    return LoadShader(shader_type, guest_address, host_address, dword_count);
  }

  virtual bool IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                         IndexBufferInfo* index_buffer_info, bool major_mode_explicit) = 0;
  virtual bool IssueCopy() = 0;

  // Decode/record split (gpu_record_thread, PB-2.11): this thread keeps
  // decoding PM4 against a shadow register file while a recorder thread
  // applies the register writes and runs the backend work (draws, copies,
  // shader loads, swaps) in the same order. Packets whose effects the CPU
  // sees wait for the recorder first. Backends opt in.
  virtual bool SupportsRecordThread() const { return false; }
  bool record_split() const { return record_split_; }
  // The register file the decoder reads: the shadow while split.
  RegisterFile& decode_regs() { return record_split_ ? *decode_register_file_ : *register_file_; }
  // Register writes from packets: applied directly, or recorded while split.
  void PacketWriteRegister(uint32_t index, uint32_t value);
  // `base` is guest (big-endian) data; recorded by copy while split.
  void PacketWriteRegistersFromMem(uint32_t start_index, const uint32_t* base,
                                   uint32_t num_registers);
  // Runs `fn` on the recorder in order (directly when not split).
  void RecordCall(std::function<void()> fn);
  // Hands the recorded work so far to the recorder.
  void PublishRecordBatch();
  // Bumped whenever a register other than the shader constants and the
  // per-draw ones (index buffer, draw initiator, event initiator, scratch,
  // coherency, constant flushes) changes value: derivations from register
  // state can be reused while it holds.
  uint64_t state_epoch_ = 1;
  // The same register set's content as a Zobrist-style hash, updated per
  // changed register: equal hashes mean equal state, so derivations can be
  // reused across draws and frames, not only while nothing changes.
  uint64_t state_hash_ = 0;
  // Bumped when a register of the render state block (0x2000-0x23FF: render
  // backend, VGT, clipper and setup unit) other than a per-draw one changes:
  // derivations that read only that block, such as the system constants, can
  // be reused while it holds, across shader and fetch constant writes.
  uint64_t render_state_epoch_ = 1;
  static bool IsRenderStateRegister(uint32_t index) { return index - 0x2000u < 0x400u; }
  static uint64_t StateHashTerm(uint32_t index, uint32_t value) {
    uint64_t x = (uint64_t(index) << 32 | value) * UINT64_C(0x9E3779B97F4A7C15);
    x ^= x >> 29;
    x *= UINT64_C(0xBF58476D1CE4E5B9);
    return x ^ (x >> 32);
  }
  // Registers left out of the state epoch and hash: per-draw ones, and ones
  // no draw derivation reads that change on their own every frame - the
  // command processor's (CP_RB_WPTR moves with every kick), the display
  // controller's (D1GRPH_PRIMARY_SURFACE_ADDRESS alternates with the front
  // buffer) and the host coherency range. With them in, the hash of the same
  // draw differed between frames 98 % of the time (gpu_template_stats), so
  // the hash-keyed memos missed across frames.
  static bool IsPerDrawRegister(uint32_t index) {
    return (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) ||
           (index >= XE_GPU_REG_VGT_EVENT_INITIATOR && index <= XE_GPU_REG_VGT_DRAW_INITIATOR) ||
           (index >= XE_GPU_REG_COHER_SIZE_HOST && index <= XE_GPU_REG_COHER_STATUS_HOST) ||
           (index >= 0x01C0 && index <= 0x01FF) || (index >= 0x1800 && index <= 0x19FF) ||
           index >= 0x5000;
  }
  // Returns once the recorder has run everything recorded so far; the
  // recorder is then idle until the next publish, so this thread may touch
  // backend state until it records again.
  void RecordSync();

  // "Actual" is for the command processor thread, to be read by the
  // implementations.
  SwapPostEffect GetActualSwapPostEffect() const { return swap_post_effect_actual_; }

  // Shared readback resolve mode with backend legacy-flag alias support.
  ReadbackResolveMode GetReadbackResolveMode(bool legacy_readback_resolve_enabled) const;
#if REX_HAS_VULKAN
  // Shared memexport readback enable state with backend legacy-flag override support.
  bool IsReadbackMemexportEnabled(bool legacy_backend_flag) const;
#endif  // REX_HAS_VULKAN

  memory::Memory* memory_ = nullptr;
  system::KernelState* kernel_state_ = nullptr;
  GraphicsSystem* graphics_system_ = nullptr;
  RegisterFile* register_file_ = nullptr;

  std::atomic<bool> worker_running_;
  system::object_ref<system::XHostThread> worker_thread_;

  struct PendingCall {
    std::function<void()> fn;
    // Runs on the decoding thread even when a recorder thread is split off.
    bool on_worker = false;
  };
  void CallInWorkerThread(std::function<void()> fn);
  // On the worker thread, between guest commands: parks it until Resume,
  // doing any memory reduction requested meanwhile.
  void WorkerWaitWhilePaused();
  // Called on the thread that records host GPU work, with the GPU idle.
  virtual void OnReduceMemory() {}

  // Pushed from other threads (the UI's lifecycle events), popped by the
  // worker.
  std::mutex pending_mutex_;
  std::queue<PendingCall> pending_fns_;
  std::atomic<bool> pending_any_{false};

  std::mutex pause_mutex_;
  std::condition_variable pause_signal_;
  bool worker_paused_ = false;            // Protected by pause_mutex_.
  bool reduce_memory_requested_ = false;  // Protected by pause_mutex_.

  // MicroEngine binary from PM4_ME_INIT
  std::vector<uint32_t> me_bin_;

  uint32_t counter_ = 0;

  uint32_t primary_buffer_ptr_ = 0;
  uint32_t primary_buffer_size_ = 0;

  uint32_t read_ptr_index_ = 0;
  uint32_t read_ptr_update_freq_ = 0;
  uint32_t read_ptr_writeback_ptr_ = 0;

  std::unique_ptr<rex::thread::Event> write_ptr_index_event_;
  std::atomic<uint32_t> write_ptr_index_;

  // Some titles submit writes beyond the emulated register file range in PM4
  // packets. Preserve these values so dependent packet logic can still observe
  // them instead of dropping the write entirely.
  std::unordered_map<uint32_t, uint32_t> extended_register_values_;

  uint64_t bin_select_ = 0xFFFFFFFFull;
  std::atomic<uint64_t> fh1_shadow_mask_{0};
  std::atomic<uint32_t> fh1_shadow_mask_resolves_{0};
  std::atomic<uint32_t> fh1_scene_size_{0};
  uint32_t Fh1SceneWindowRegister(uint32_t index, uint32_t value, uint32_t surface_info) const;
  uint64_t bin_mask_ = 0xFFFFFFFFull;
 public:
  // gpu_trace_bins_vblank: swaps decoded, to trace one whole frame.
  uint32_t trace_swaps_ = 0;
  // Untiled predicated tiling (the Vulkan FH1 executor): the first tile's
  // predicated packets run as if every tile's bins were selected.
  bool untile_tiling_ = false;
  bool untile_select_all_ = false;
  // fh1_untile_msaa_mask: the guest MSAA modes (bit per xenos::MsaaSamples)
  // whose tilings are untiled; a tiling on another surface keeps its tiles.
  uint32_t untile_msaa_mask_ = 7;
  bool UntileSurface(const RegisterFile& regs) const {
    return untile_tiling_ &&
           ((untile_msaa_mask_ >> uint32_t(regs.Get<reg::RB_SURFACE_INFO>().msaa_samples)) & 1);
  }
  // Untiled: the later tile (1 and up) whose two bins a packet's bin mask
  // names alone, or 0. Such packets set that tile's window offset, scissors
  // and resolve destination; FM3's 4X menus also draw a depth-only reset
  // per tile this way, at window offset 0 in the tile's own EDRAM rows.
  uint32_t UntileTileOfMask() const {
    const uint64_t mask = bin_mask_;
    if ((mask & 0xFFFFFFFFu) != mask || !(mask & ~uint64_t(3))) return 0;
    const uint32_t shift = rex::tzcnt(uint32_t(mask));
    if ((shift & 1) || mask != (uint64_t(3) << shift)) return 0;
    return shift / 2;
  }
  // Untiled: the screen rows each later tile starts at, from the window
  // offset of its own pass (0 until that pass has drawn). The first tile
  // runs a later tile's own draws there; that tile's pass then drops them.
  static constexpr uint32_t kUntileMaxTiles = 16;
  std::atomic<int32_t> untile_tile_rows_[kUntileMaxTiles] = {};
  int32_t UntileTileRows(uint32_t tile) const {
    return tile && tile < kUntileMaxTiles ? untile_tile_rows_[tile].load(std::memory_order_relaxed)
                                          : 0;
  }
  // Untiled: a later tile's pass draws nothing the first tile hasn't drawn
  // already, its objects over the whole height and its own draws in its
  // rows; any other draw in it (window offset 0) still runs.
  bool UntileLaterTileDraw(const RegisterFile& regs) const {
    const int32_t pass = TilingPassOfSelect();
    if (!pass) return false;
    if (regs.Get<reg::PA_SC_WINDOW_OFFSET>().window_y_offset) return true;
    if (pass < 0) return false;
    const uint32_t tile = UntileTileOfMask();
    return tile && UntileTileRows(tile);
  }
  // Draws the backend skipped for a later untile pass (gpu_replay_floor_probe
  // counts drawn draws as the decoded ones minus these).
  uint64_t untile_skipped_draws_ = 0;
  // A bin select of a predicated tiling pass: 0 the first tile (bins 0-1),
  // 1 and up the later ones, -1 not a tiling pass.
  int32_t TilingPassOfSelect() const {
    const uint32_t select = uint32_t(bin_select_);
    if (select == 0xFFFFFFFFu || !(select & 0x7FFFFFFFu)) return -1;
    return int32_t(rex::tzcnt(select & 0x7FFFFFFFu) / 2);
  }
  // gpu_trace_bins_vblank: the indirect buffer nesting depth.
  uint32_t trace_ib_depth_ = 0;
  // Decoder: the innermost indirect buffer being executed. Recorder: the one
  // the draw being issued came from (DrawRecord::list_ptr).
  uint32_t trace_ib_ptr_ = 0;
  uint32_t draw_list_ptr_ = 0;
 protected:
  // Forgets the shader cache's shaders (before the backend destroys them).
  void D3dShaderCacheReset();

  Shader* active_vertex_shader_ = nullptr;
  Shader* active_pixel_shader_ = nullptr;
  std::atomic<uint32_t> draw_resolution_scale_{1};
  // The next draw's index in its frame (fh1_debug_skip_draws, fh1_debug_log_draws).
  uint32_t debug_frame_draw_index_ = 0;
  uint64_t observation_frame_sequence_ = 1;
  bool paused_ = false;

  // By default (such as for tools), post-processing is disabled.
  // "Desired" is for the external thread managing the post-processing effect.
  SwapPostEffect swap_post_effect_desired_ = SwapPostEffect::kNone;
  SwapPostEffect swap_post_effect_actual_ = SwapPostEffect::kNone;

#if REX_HAS_VULKAN
  // Set by backend command processors to their legacy memexport readback cvar
  // name (for explicit-override compatibility).
  const char* legacy_readback_memexport_cvar_name_ = nullptr;
#endif  // REX_HAS_VULKAN

 private:
  // Leaves new elements uninitialized on resize: a register run is resized
  // into the batch and then overwritten whole, so zeroing it first is wasted
  // work on the decoder thread.
  template <typename T>
  struct DefaultInitAllocator : std::allocator<T> {
    template <typename U>
    struct rebind {
      using other = DefaultInitAllocator<U>;
    };
    using std::allocator<T>::allocator;
    template <typename U>
    void construct(U* p) noexcept {
      ::new (static_cast<void*>(p)) U;
    }
    template <typename U, typename... Args>
    void construct(U* p, Args&&... args) {
      ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
  };
  using RecordWords = std::vector<uint32_t, DefaultInitAllocator<uint32_t>>;
  struct RecordBatch {
    // Records: kRecordRun start count dwords (host order)..., kRecordOne index value,
    // kRecordCall function-index.
    RecordWords words;
    std::vector<std::function<void()>> fns;
  };
  static constexpr uint32_t kRecordRun = 0;
  static constexpr uint32_t kRecordOne = 1;
  static constexpr uint32_t kRecordCall = 2;
  struct DrawRecord {
    uint32_t packet;
    uint32_t initiator;
    uint32_t is_indexed;
    // PD-1.1: the draw packet's register writes the record carries instead of
    // single-register entries: 0 (written as entries), 1 (VGT_DRAW_INITIATOR)
    // or 3 (and VGT_DMA_BASE and VGT_DMA_SIZE).
    uint32_t fused_registers;
    uint32_t dma_base;
    uint32_t dma_size;
    IndexBufferInfo index_buffer_info;
    const char* opcode_name;
    // The innermost indirect buffer the draw packet was in (decoder side),
    // for censuses that group draws by command buffer.
    uint32_t list_ptr = 0;
  };
  static constexpr uint32_t kRecordDraw = 3;
  // PD-1.2: an IM_LOAD as data (type, guest address, dword count, microcode
  // pointer and hash, 64 bits each) instead of a closure.
  static constexpr uint32_t kRecordLoadShader = 4;
  static constexpr size_t kLoadShaderRecordWords = 7;
  void ExecuteLoadShaderRecord(const uint32_t* words);
  // The decoder's last recorded hashed load by shader type (vertex, pixel):
  // a load repeating it would set the same active shader, so it is not
  // recorded. Reset by an immediate load of the type.
  struct LastShaderLoad {
    bool valid = false;
    uint64_t hash = 0;
    uint32_t dword_count = 0;
  } decode_last_shader_load_[2];
  // DL-1.1 wrong-image ceiling (gpu_d3d_census_skip_visible, read at each
  // indirect buffer): the decoder skips the draws, shader loads and (at 2)
  // ALU constant packets of the buffers the D3D census counts as visible.
  // A skipped shader load is kept by type and done before the next draw
  // that runs, so the fallback draws still see their shaders.
  int32_t d3d_skip_visible_ = 0;
  struct SkippedShaderLoad {
    bool valid = false;
    xenos::ShaderType type = xenos::ShaderType::kVertex;
    uint32_t address = 0;
    const uint32_t* ucode = nullptr;
    uint32_t dword_count = 0;
  } d3d_skipped_load_[2];
  bool d3d_skipped_loads_pending_ = false;
  // The census half of a draw packet; true if the packet was skipped.
  bool D3dCensusDraw(memory::RingBuffer* reader, uint32_t count);
  // Skips an ALU constant packet of a visible buffer; true if skipped.
  bool D3dCensusSkipConstants(memory::RingBuffer* reader, uint32_t opcode, uint32_t count);
  // Registers [first, first + count) may be skipped in a visible buffer.
  bool D3dCensusSkippableRange(uint32_t first, uint32_t count) const;
  void FlushSkippedShaderLoads();
  // An IM_LOAD's work (also a D3D-level draw's pointer load).
  void LoadGuestShader(xenos::ShaderType shader_type, uint32_t addr, uint32_t size_dwords);
  // An IM_LOAD_IMMEDIATE's work; ucode is copied when recorded.
  void LoadInlineShader(xenos::ShaderType shader_type, uint32_t guest_address,
                        const uint32_t* ucode, uint32_t size_dwords);
  // Registers [*first, *first + *count) a constant packet writes; false for
  // other packets.
  static bool ConstantPacketRange(const memory::RingBuffer& reader, uint32_t opcode,
                                  uint32_t count, uint32_t* first, uint32_t* registers);
  // A predicated type-3 packet that the bin mask and select drop.
  bool PredicatedOut(uint32_t packet, uint32_t opcode) const;

  // DL-1.2 D3D-level draws (rex/system/d3d_draw.h): a marker opens a window
  // over the packets of one guest draw call, which ends at its draw packet.
  // In verify mode the packets run and are compared with the description;
  // in draw mode the packets the description covers are skipped and the
  // description is applied and drawn at the draw packet.
  struct D3dDrawWindow;
  std::unique_ptr<D3dDrawWindow> d3d_draw_;
  bool d3d_draw_open_ = false;
  void D3dDrawMarker(uint32_t id, uint32_t mode);
  // A packet inside an open window: true if it was consumed.
  bool D3dDrawType0(memory::RingBuffer* reader, uint32_t packet);
  bool D3dDrawType3(memory::RingBuffer* reader, uint32_t packet, uint32_t opcode,
                    uint32_t count);
  // Closes the window; in draw mode applies the skipped state first.
  void D3dDrawAbort(uint32_t reason);
  void D3dDrawApplyState(const system::d3d_draw::Description& description);
  void D3dDrawVerify(const memory::RingBuffer& reader, uint32_t packet, uint32_t opcode,
                     uint32_t count);
  // Draws the description's draw packet (indexed, or auto-index with
  // kFlagAutoIndex) as the packet `packet` would.
  void D3dDrawIssue(const system::d3d_draw::Description& description, uint32_t packet);
  void D3dDrawSwap();
  // Counts a drawn description as a decoded draw (the scene measure).
  void D3dDrawCountDraw();
  // DL-2.1 slice: a replacement marker (kReplaceMagic, arena offset,
  // (id << 2) | mode). Draw mode applies the description and draws it; verify
  // mode opens a DL-1.2 window over the call's packets that follow.
  void D3dSliceMarker(uint32_t offset, uint32_t id_mode);
  // DL-2.1 list compiler (d3d_list_compiler.cpp): nested buffers (display
  // lists) run from a compiled form, checked against their packet headers
  // and control words at each run; register values, draw words and inline
  // microcode are read from the buffer as it is at the run, so fixups are
  // bindings. Mode (gpu_d3d_list_compile, read at each swap): 0 off, 1
  // verify (compiled and modelled, then decoded and compared), 2 on.
  struct D3dListCompiler;
  std::unique_ptr<D3dListCompiler> d3d_lists_;
  uint32_t d3d_list_mode_ = 0;
  // Attempt 2 parts, read at each swap with the mode: the page watch
  // validates compiled lists (gpu_d3d_list_watch) and watched lists replay
  // their register writes from a host plan (gpu_d3d_list_host_regs).
  bool d3d_list_watch_ = false;
  bool d3d_list_host_regs_ = false;
  // Write watch on guest physical pages (d3d_shader_cache.cpp), shared by the
  // list compiler and the shader cache; made by the first user.
  std::unique_ptr<D3dPageWatch> d3d_page_watch_;
  D3dPageWatch& D3dPageWatchGet();
  // Shader-load cache (d3d_shader_cache.cpp): IM_LOADs reuse their hash and,
  // decoding inline, their shader while their microcode is unwritten
  // (gpu_d3d_shader_cache, read at each swap: 0 off, 1 verify, 2 on).
  struct D3dShaderCache;
  std::unique_ptr<D3dShaderCache> d3d_shader_cache_;
  uint32_t d3d_shader_cache_mode_ = 0;
  // An IM_LOAD through the shader cache: true if it set the active shader;
  // otherwise `hash` is the microcode's hash when the cache knows it (0 not).
  bool D3dShaderCacheLoad(xenos::ShaderType shader_type, uint32_t addr, uint32_t size_dwords,
                          const uint32_t* ucode, uint64_t& hash);
  void D3dShaderCacheSwap();
  // NA-2.4 owned draw programs (gpu_d3d_program, read at each swap: 0 off,
  // 1-4 the cvar's modes): the decoder brackets each run of a list the
  // game marked (system/d3d_program.h) with these calls, in order with the
  // list's draws, so the backend knows which draws a program covers. The key
  // is the buffer's (physical address << 32 | dwords).
  virtual bool SupportsDrawPrograms() const { return false; }
  virtual void DrawProgramBegin(uint64_t key) { (void)key; }
  virtual void DrawProgramEnd() {}
  uint32_t d3d_program_mode_ = 0;
  // The depth of the pilot buffer being decoded (0: none); lists it calls
  // are part of its program.
  uint32_t d3d_program_depth_ = 0;
  // Runs a nested buffer from its compiled form; false to decode it.
  bool D3dListExecute(uint32_t ptr, uint32_t count);
  // Verify: the buffer at this depth was modelled; it is decoded now and
  // compared at its draws, shader loads and end (~0u: none).
  uint32_t d3d_list_verify_depth_ = ~0u;
  void D3dListVerifyDraw();
  void D3dListVerifyLoad(uint32_t type, uint32_t address, uint32_t dwords);
  void D3dListVerifyEnd();
  void D3dListSwap();
  // Runs packets of [base, base + count words) from word `offset` on.
  void ExecutePacketsFrom(const uint32_t* base, uint32_t count, uint32_t offset);
  // PD-1.6: scratch registers whose writes do not write back (their
  // SCRATCH_UMSK bit is clear) are recorded once, with their latest value,
  // before anything that could observe them.
  uint32_t decode_pending_scratch_ = 0;
  void FlushPendingScratchWrites();
  static constexpr size_t kDrawRecordWords = (sizeof(DrawRecord) + 3) / 4;
  // The draw half of a draw packet (registers already written): the backend
  // draw and its failure reporting.
  void ExecuteDrawRecord(const DrawRecord& record);
  uint32_t record_batch_draws_ = 0;
  void StartRecordThread();
  void StopRecordThread();
  void RecordThreadMain();
  void ExecuteRecordBatch(RecordBatch& batch);
  void ExecuteRecordBatchTimed(RecordBatch& batch);
  bool record_split_ = false;
  // gpu_record_elide_unchanged_registers, read when the split starts.
  bool elide_unchanged_registers_ = false;
  // Appends a register run (big-endian source words) to the record batch.
  void RecordRegisterRun(uint32_t start_index, const uint32_t* base, uint32_t num_registers);
  std::unique_ptr<RegisterFile> decode_register_file_;
  std::unordered_map<uint32_t, uint32_t> decode_extended_register_values_;
  std::unique_ptr<RecordBatch> record_batch_;
  // The last float constant run recorded, while it is still the batch's last
  // record: a following run a short gap after it extends it instead.
  const RecordBatch* last_constant_run_batch_ = nullptr;
  size_t last_constant_run_offset_ = 0;
  size_t last_constant_run_end_ = 0;
  std::mutex record_mutex_;
  std::condition_variable record_ready_;
  std::condition_variable record_done_;
  std::deque<std::unique_ptr<RecordBatch>> record_queue_;
  std::vector<std::unique_ptr<RecordBatch>> record_free_;
  uint64_t record_published_ = 0;
  uint64_t record_completed_ = 0;
  std::atomic<uint64_t> record_completed_atomic_{0};
  // PD-1.5, under record_mutex_: whether the recorder sleeps on record_ready_
  // and how many RecordSync callers wait on record_done_, so each side
  // notifies only when someone waits.
  bool record_recorder_waiting_ = false;
  uint32_t record_sync_waiters_ = 0;
  bool record_stop_ = false;
  system::object_ref<system::XHostThread> record_thread_;

  reg::DC_LUT_30_COLOR gamma_ramp_256_entry_table_[256] = {};
  reg::DC_LUT_PWL_DATA gamma_ramp_pwl_rgb_[128][3] = {};
  uint32_t gamma_ramp_rw_component_ = 0;
  // Decoder-owned CPU time spent spinning/yielding inside WAIT_REG_MEM, excluded from kGpuDecoderCpuNs.
  int64_t reg_mem_wait_cpu_ns_ = 0;
  // CS-0.1, decoder-owned: headers (including IB links), payloads and nested
  // packets in decode order; reset on each XE_SWAP.
#if defined(REXGLUE_ENABLE_CS_PROBES)
  uint64_t session_pm4_hash_ = UINT64_C(14695981039346656037);
  uint64_t session_pm4_words_ = 0;
  uint64_t session_pm4_frame_ = 0;
#endif
};

}  // namespace rex::graphics
