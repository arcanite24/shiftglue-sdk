/**
 * @file        perf/counter.h
 * @brief       Performance counter registry and profiler
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>

#ifdef REXGLUE_ENABLE_PROFILING
#include <tracy/Tracy.hpp>
#endif

namespace rex::perf {

enum class CounterId : uint16_t {
  // Frame
  kFrameTimeUs,
  kFps,

  // GPU
  kDrawCalls,
  kCommandBufferStalls,
  kVerticesProcessed,
  kGuestFrameGpuTimeNs,
  kNativeCompositionGpuTimeNs,
  kNativeSelectionGpuTimeNs,
  kGuestFrameGpuTimingSamples,
  kNativeCompositionGpuTimingSamples,
  kNativeSelectionGpuTimingSamples,
  kNativeGpuTimingDrops,

  // Audio
  kXmaFramesDecoded,
  kXmaNoSpaceStalls,
  kXmaNoProgressStalls,
  kXmaStallRecoveries,
  kAudioFrameLatencyUs,
  kBufferQueueDepth,

  // Dispatch
  kFunctionsDispatched,
  kInterruptDispatches,

  // Threading
  kActiveThreads,
  kApcQueueDepth,
  kCriticalRegionContentions,

  // Caches
  kTextureCacheHits,
  kTextureCacheMisses,
  kPipelineCacheHits,
  kPipelineCacheMisses,

  // D3D12 memexport coherency
  kMemexportDraws,
  kMemexportBytes,
  kMemexportSyncFallbacks,
  kMemexportQueueWaits,
  kMemexportFenceWaits,

  // D3D12 resolve readback
  kResolveReadbackRequests,
  kResolveReadbackBytes,
  kResolveReadbackFastCopies,
  kResolveReadbackCacheMisses,
  kResolveReadbackFullWaits,
  kResolveReadbackWaitTimeNs,


  // Guest timing and host presentation pacing
  kGuestVblankCount,
  kGuestVblankDeltaNs,
  kSimulationTickCount,
  kSimulationTimeNs,
  kSimulationDeltaInvalid,
  kSourceFrameCount,
  kPresentCount,
  kPresentDeltaNs,
  kPresentQueueDepth,
  kPresentDeadlineMisses,
  kDuplicatePresentCount,
  kDroppedPresentCount,

  // Sampled D3D12 texture requests; append to preserve existing counter IDs.
  kTextureRequestCpuTimeNs,
  kTextureRequestTimingSamples,
  kTextureDirtyLoadAttempts,

  // FH1 native-race CPU attribution; append to preserve existing IDs.
  kFh1IssueDrawCpuTimeNs,
  kFh1PreparedSnapshotCpuTimeNs,
  kFh1PreparedObserverCpuTimeNs,
  kFh1BindingCpuTimeNs,
  kFh1IssueDrawCalls,
  kFh1MaterialSnapshotCpuTimeNs,
  kFh1MaterialSnapshotCalls,
  kFh1NativeOutputCpuTimeNs,
  kFh1TitleThreadCpuTimeNs,
  kFh1GpuThreadCpuTimeNs,

  // Texture reloads caused by GPU writes (resolves) to the texture's guest
  // range, and the guest bytes they untile; append to preserve existing IDs.
  kTextureResolveReloads,
  kTextureResolveReloadBytes,

  // Physical-memory write watches: triggers (a guest write fault or a host
  // write into watched memory), and the protection changes (system calls)
  // and pages that arming and releasing watches cost; append to preserve
  // existing IDs.
  kWriteWatchTriggers,
  kWriteWatchProtectCalls,
  kWriteWatchProtectPages,

  // CPU time of the resolve-sourced texture reloads on the GPU commands
  // thread (NP-9.1); append to preserve existing IDs.
  kTextureResolveReloadCpuTimeNs,

  // The guest clock's ratio mutex found held, the timer queue thread's
  // wake-ups and the timer callbacks it ran (NP-3.0); append to preserve
  // existing IDs.
  kClockMutexContentions,
  kTimerQueueWakeups,
  kTimerQueueCallbacks,

  // Where the GPU commands thread's frame goes (NP-9.3), as wall time: the
  // ring buffer empty (waiting for the title), WAIT_REG_MEM polls, and waits
  // for GPU fences or the submission worker; and the submission worker's
  // busy time (tape replay, ExecuteCommandLists). Append to preserve IDs.
  kGpuThreadIdleNs,
  kGpuThreadRegMemWaitNs,
  kGpuThreadFenceWaitNs,
  kGpuSubmissionBusyNs,
  // Time the GPU recorder (gpu_record_thread) spent running recorded work.
  kGpuRecorderBusyNs,
  // Time threads spent blocked on the global critical region.
  kCriticalRegionBlockedNs,
  // CPU time (not wall time) of the GPU commands thread (decoder) and the
  // GPU recorder: what they cost in power, spinning included.
  kGpuDecoderCpuNs,
  kGpuRecorderCpuNs,
  // The wait chain between the title and the GPU threads (DR-0.2):
  // WAIT_REG_MEM packets that had to wait, and those of them that slept;
  // the title's GPU fence waits that blocked, and their time.
  kGpuRegMemWaitCount,
  kGpuRegMemSleptCount,
  kTitleGpuFenceWaitCount,
  kTitleGpuFenceWaitNs,

  // Texture reloads limited to the rows GPU writes changed (DR-2.2).
  kTextureBandReloads,
  // Texture reloads limited to the array layers GPU writes changed.
  kTextureLayerReloads,

  // Memory (LS-0.4), sampled about once a second, in MiB: device-local heap
  // usage and budget (VK_EXT_memory_budget), the FH1 executor's native
  // surfaces (and their count), the texture cache and the process's resident
  // set. Gauges: each frame repeats the latest sample.
  kMemoryDeviceUsageMb,
  kMemoryDeviceBudgetMb,
  kFh1SurfaceCount,
  kFh1SurfaceMb,
  kTextureCacheMb,
  kProcessResidentMb,

  // Near-native stage 0 (NN-0.3, NN-0.5); append to preserve existing IDs.
  // The A/A harness: the value of perf_aa_toggle this frame (a no-op cvar a
  // route flips to mark windows), the CPU time perf_inject_cpu_us spent on
  // purpose, and the whole process's CPU time this frame.
  kAaToggle,
  kInjectedCpuNs,
  kProcessCpuNs,
  // Event counts the near-native items report before and after: the XMA
  // worker wake-ups a kick sets, draws the FH1 executor skipped for a later
  // untile pass, kernel-object notifies and those that had no waiter,
  // guest-range readability checks, guest RTL critical sections that looked
  // up the current thread, and host path lookups that found nothing.
  kXmaWorkEventSets,
  kFh1UntileSkippedDraws,
  kKernelObjectNotifies,
  kKernelObjectNotifiesNoWaiter,
  kGuestRangeReadableChecks,
  kRtlCriticalSectionThreadLookups,
  kHostPathLookupMisses,

  // The G0 replay-floor probe (NN-0.10, gpu_replay_floor_probe): draws the
  // decoder met, outermost indirect buffers, those whose bytes (and their
  // nested buffers') matched the last execution, and those the probe skipped;
  // drawn draws (decoded minus untile-skipped) in all, repeating and
  // skippable repeating buffers, and in skipped ones (from their capture);
  // the hashing and exit-state time, and the exit registers written.
  kGpuDecodedDraws,
  kReplayProbeIbs,
  kReplayProbeRepeatIbs,
  kReplayProbeSkippedIbs,
  kReplayProbeDrawnInIbs,
  kReplayProbeDrawnInRepeatIbs,
  kReplayProbeDrawnInSkippableRepeatIbs,
  kReplayProbeSkippedDrawnDraws,
  kReplayProbeHashNs,
  kReplayProbeApplyNs,
  kReplayProbeExitRegisters,
  // With gpu_replay_floor_probe (NN-0.10's constant-source question):
  // LOAD_ALU_CONSTANT packets and the dwords they load, the distinct
  // (address, size) sources used this frame, and the loads whose source
  // held other data than at its previous load.
  kLoadAluConstantPackets,
  kLoadAluConstantDwords,
  kLoadAluConstantSources,
  kLoadAluConstantChanged,
  // CPU time this frame of the threads perf_thread_cpu names, one slot per
  // name prefix, summed over the threads that match it (Linux and Android).
  kThreadCpuSlot0Ns,
  kThreadCpuSlot1Ns,
  kThreadCpuSlot2Ns,
  kThreadCpuSlot3Ns,
  kThreadCpuSlot4Ns,
  kThreadCpuSlot5Ns,
  kThreadCpuSlot6Ns,
  kThreadCpuSlot7Ns,
  // Write-watch protection changes (NN-2.4): their time, and those over 2 ms.
  kWriteWatchProtectNs,
  kWriteWatchSlowProtects,
  // XMA decoder opens (NN-4.1): each allocates and zero-fills a decoder state.
  kXmaDecoderOpens,
  // Single-reservation sections run without the global mutex (NN-3.1).
  kCriticalRegionUnlockedSections,
  // Vulkan renderings begun (all kinds), shared memory uploads that ended an
  // open rendering by what they were for (vertex fetch and other, guest DMA
  // index, texture), and upload bytes.
  kGpuRenderings,
  kGpuUploadSplitsVertex,
  kGpuUploadSplitsIndex,
  kGpuUploadSplitsTexture,
  kGpuUploadBytes,
  // D3D census (DL-0.1/DL-1.1, pinyon_shift_d3d_census): drawn draws the
  // census counts as visible to an API-level renderer and as fallback; with
  // gpu_d3d_census_skip_visible, the draw packets, shader loads and ALU
  // constant packets skipped in visible buffers.
  kD3dCensusVisibleDraws,
  kD3dCensusFallbackDraws,
  kD3dCensusSkippedDraws,
  kD3dCensusSkippedShaderLoads,
  kD3dCensusSkippedConstantPackets,

  // Fixed-capacity cache pressure: occupancy gauges and per-frame fallbacks.
  kFh1TransferSpecializationEntries,
  kFh1ResolveSpecializationEntries,
  kFh1TransferSpecializationFallbacks,
  kFh1ResolveSpecializationFallbacks,
  kGpuIndexArenaFallbacks,
  kGpuSamplerCapacityWaits,
  kGpuBindlessOverflows,
  kD3dProgramMarkDrops,
  kD3dProgramMarkReclaims,
  // Console-era loading census (docs/CONSOLE_ERA_RESEARCH.md CE-0.4): guest file
  // opens (and misses), reads, scatter reads, file queries, deferred XAM
  // completions and their sleep, occlusion-query ends and their queue wait,
  // device memory allocations, texture loads and their CPU time, guest delays
  // (and those the millisecond rounding shortened).
  kFileOpens,
  kFileOpenMisses,
  kFileOpenNs,
  kFileReads,
  kFileReadBytes,
  kFileReadNs,
  kFileScatterReads,
  kFileScatterSegments,
  kFileScatterBytes,
  kFileQueryInfos,
  kFileQueryInfoNs,
  kXamDeferredCompletions,
  kXamDeferredSleepNs,
  kOcclusionQueryEnds,
  kOcclusionQueryAwaitNs,
  kGpuMemoryAllocations,
  kGpuMemoryAllocationNs,
  kTextureLoads,
  kTextureLoadCpuNs,
  kGuestDelays,
  kGuestDelaysTruncated,
  kFileOpensAsync,
  kFileReadsAsync,
  kXamUiSleepNs,
  // The title's LZX archive decompression (Pinyon Shift's native decoder).
  kTitleLzxCalls,
  kTitleLzxNs,
  // External native renderer callback GPU time (bracketed around CmdExternalCallback).
  kNativeSceneGpuTimeNs,
  // Present / HUD composite / swap gamma GPU time (bracketed around RefreshGuestOutput).
  kNativePresentGpuTimeNs,

  kCount  // sentinel -- must be last
};

// Returns human-readable name for a counter (e.g. "frame_time_us")
const char* CounterName(CounterId id);

// A thread was given `name`: perf_thread_cpu may track its CPU time from now
// on (a slot whose prefix the name starts with). `tid` is the kernel thread
// id; ignored where per-thread CPU clocks are not readable by id.
void NoteNamedThread(int64_t tid, std::string_view name);

struct NamedThreadCpuSample {
  char name[48];
  int64_t tid;
  int64_t frame_cpu_ns;
};
void SetAllThreadCpuTracking(bool enabled);
size_t GetNamedThreadCpuSnapshot(NamedThreadCpuSample* out, size_t max_count);

// Set a counter to an absolute value
void SetCounter(CounterId id, int64_t value);

// Add to a counter. Lock-free and uncontended: each thread adds to its own
// block, and readers sum the blocks.
void IncrementCounter(CounterId id, int64_t delta = 1);

// Read a counter's current live value
int64_t GetCounter(CounterId id);

// Read the monotonic total of values added through IncrementCounter. Totals
// are not reset by the per-frame CSV snapshot.
int64_t GetTotalCounter(CounterId id);

// Current host thread's accumulated user + kernel CPU time, or zero if unavailable.
int64_t CurrentThreadCpuTimeNs();

// The process's resident set (working set on Windows), or zero if unknown.
uint64_t ProcessResidentBytes();

// Snapshot current values into the read buffer and zero the live counters.
// Called once per frame by Profiler::Flip().
void ResetFrameCounters();

// Spins on the calling thread for perf_inject_cpu_us of CPU time: a known
// cost the A/A harness must be able to detect (NN-0.3). Called once per frame
// by Profiler::Flip().
void InjectFrameCost();

// Read a counter from the last-frame snapshot (stable between frames).
int64_t GetSnapshotCounter(CounterId id);

// Initialize the counter system (zeroes everything). Safe to call multiple times.
void Init();

// CSV logging
void SetCsvLogPath(const std::string& path);
void WriteCsvFrame();
void FlushCsv();

// Opt-in event trace for joining title, command processor, GPU, and presenter
// work by source-frame and submission identity.
bool CriticalPathTraceEnabled();
void TraceCriticalPath(std::string_view event, int64_t source_frame,
                       int64_t value0 = 0, int64_t value1 = 0,
                       int64_t value2 = 0);

// Profiler -- coordinates Tracy frame marks and counter snapshots.
// Moved here from rex::debug to consolidate all perf code under rex::perf.
class Profiler {
 public:
  static void Startup() {
#ifdef REXGLUE_ENABLE_PROFILING
    if (!tracy::IsProfilerStarted())
      tracy::StartupProfiler();
#endif
  }
  static void OnThreadEnter(const char* name = nullptr) {
#ifdef REXGLUE_ENABLE_PROFILING
    if (name && tracy::IsProfilerStarted())
      tracy::SetThreadName(name);
#else
    (void)name;
#endif
  }
  static void OnThreadExit() {}
  static void ThreadEnter(const char* name = nullptr) { OnThreadEnter(name); }
  static void ThreadExit() {}
  static void Flip() {
#ifdef REXGLUE_ENABLE_PROFILING
    if (tracy::IsProfilerStarted()) {
      FrameMark;
    }
#endif
#ifdef REXGLUE_ENABLE_PERF_COUNTERS
    InjectFrameCost();
    ResetFrameCounters();
    WriteCsvFrame();
#endif
  }
  static void Flush() {}
  static void Shutdown() {
#ifdef REXGLUE_ENABLE_PROFILING
    if (tracy::IsProfilerStarted())
      tracy::ShutdownProfiler();
#endif
#ifdef REXGLUE_ENABLE_PERF_COUNTERS
    FlushCsv();
#endif
  }
  static bool is_enabled() {
#ifdef REXGLUE_ENABLE_PROFILING
    return tracy::IsProfilerStarted();
#else
    return false;
#endif
  }
};

// Adds the nanoseconds a scope took to `time` and, when given, one to `count`
// (the CE-0.4 load census).
class ScopedCounterNs {
 public:
  explicit ScopedCounterNs(CounterId time, CounterId count = CounterId::kCount)
      : time_(time), count_(count), begin_(std::chrono::steady_clock::now()) {}
  ~ScopedCounterNs() {
    IncrementCounter(time_, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - begin_)
                                .count());
    if (count_ != CounterId::kCount) IncrementCounter(count_);
  }
  ScopedCounterNs(const ScopedCounterNs&) = delete;
  ScopedCounterNs& operator=(const ScopedCounterNs&) = delete;

 private:
  CounterId time_;
  CounterId count_;
  std::chrono::steady_clock::time_point begin_;
};

}  // namespace rex::perf

// Perf counter macros -- compile to no-ops when counters are disabled.
#ifdef REXGLUE_ENABLE_PERF_COUNTERS

// Generic helpers for easily adding new counters
#define PERF_counter_set(id, value) rex::perf::SetCounter(rex::perf::CounterId::id, value)
#define PERF_counter_inc(id) rex::perf::IncrementCounter(rex::perf::CounterId::id)
#define PERF_counter_add(id, delta) rex::perf::IncrementCounter(rex::perf::CounterId::id, delta)

// Purpose-specific macros so callsites stay clean
#define PROFILE_FRAME_TIME_US(value) PERF_counter_set(kFrameTimeUs, value)
#define PROFILE_FPS(value) PERF_counter_set(kFps, value)
#define PROFILE_FUNCTION_DISPATCHED() PERF_counter_inc(kFunctionsDispatched)
#define PROFILE_INTERRUPT_DISPATCHED() PERF_counter_inc(kInterruptDispatches)
#define PROFILE_XMA_FRAME_DECODED() PERF_counter_inc(kXmaFramesDecoded)
#define PROFILE_XMA_NO_SPACE_STALL() PERF_counter_inc(kXmaNoSpaceStalls)
#define PROFILE_XMA_NO_PROGRESS_STALL() PERF_counter_inc(kXmaNoProgressStalls)
#define PROFILE_XMA_STALL_RECOVERY() PERF_counter_inc(kXmaStallRecoveries)
#define PROFILE_DRAW_CALL() PERF_counter_inc(kDrawCalls)
#define PROFILE_VERTICES(n) PERF_counter_add(kVerticesProcessed, n)
#define PROFILE_CMD_BUFFER_STALL() PERF_counter_inc(kCommandBufferStalls)
#define PROFILE_GUEST_FRAME_GPU_TIME_NS(n) PERF_counter_add(kGuestFrameGpuTimeNs, n)
#define PROFILE_NATIVE_SCENE_GPU_TIME_NS(n) PERF_counter_add(kNativeSceneGpuTimeNs, n)
#define PROFILE_NATIVE_PRESENT_GPU_TIME_NS(n) PERF_counter_add(kNativePresentGpuTimeNs, n)
#define PROFILE_NATIVE_COMPOSITION_GPU_TIME_NS(n) \
  PERF_counter_add(kNativeCompositionGpuTimeNs, n)
#define PROFILE_NATIVE_SELECTION_GPU_TIME_NS(n) \
  PERF_counter_add(kNativeSelectionGpuTimeNs, n)
#define PROFILE_GUEST_FRAME_GPU_TIMING_SAMPLE() \
  PERF_counter_inc(kGuestFrameGpuTimingSamples)
#define PROFILE_NATIVE_COMPOSITION_GPU_TIMING_SAMPLE() \
  PERF_counter_inc(kNativeCompositionGpuTimingSamples)
#define PROFILE_NATIVE_SELECTION_GPU_TIMING_SAMPLE() \
  PERF_counter_inc(kNativeSelectionGpuTimingSamples)
#define PROFILE_NATIVE_GPU_TIMING_DROP() PERF_counter_inc(kNativeGpuTimingDrops)
#define PROFILE_AUDIO_LATENCY_US(value) PERF_counter_set(kAudioFrameLatencyUs, value)
#define PROFILE_BUFFER_QUEUE_DEPTH(value) PERF_counter_set(kBufferQueueDepth, value)
#define PROFILE_THREAD_CREATED() PERF_counter_inc(kActiveThreads)
#define PROFILE_THREAD_EXITED() PERF_counter_add(kActiveThreads, -1)
#define PROFILE_APC_QUEUE_DEPTH(value) PERF_counter_set(kApcQueueDepth, value)
#define PROFILE_CRITICAL_REGION_CONTENTION() PERF_counter_inc(kCriticalRegionContentions)
#define PROFILE_TEXTURE_CACHE_HIT() PERF_counter_inc(kTextureCacheHits)
#define PROFILE_TEXTURE_CACHE_MISS() PERF_counter_inc(kTextureCacheMisses)
#define PROFILE_PIPELINE_CACHE_HIT() PERF_counter_inc(kPipelineCacheHits)
#define PROFILE_PIPELINE_CACHE_MISS() PERF_counter_inc(kPipelineCacheMisses)
#define PROFILE_MEMEXPORT_DRAW() PERF_counter_inc(kMemexportDraws)
#define PROFILE_MEMEXPORT_BYTES(n) PERF_counter_add(kMemexportBytes, n)
#define PROFILE_MEMEXPORT_SYNC_FALLBACK() PERF_counter_inc(kMemexportSyncFallbacks)
#define PROFILE_MEMEXPORT_QUEUE_WAIT() PERF_counter_inc(kMemexportQueueWaits)
#define PROFILE_MEMEXPORT_FENCE_WAIT() PERF_counter_inc(kMemexportFenceWaits)
#define PROFILE_RESOLVE_READBACK_REQUEST() PERF_counter_inc(kResolveReadbackRequests)
#define PROFILE_RESOLVE_READBACK_BYTES(n) PERF_counter_add(kResolveReadbackBytes, n)
#define PROFILE_RESOLVE_READBACK_FAST_COPY() PERF_counter_inc(kResolveReadbackFastCopies)
#define PROFILE_RESOLVE_READBACK_CACHE_MISS() PERF_counter_inc(kResolveReadbackCacheMisses)
#define PROFILE_RESOLVE_READBACK_FULL_WAIT() PERF_counter_inc(kResolveReadbackFullWaits)
#define PROFILE_RESOLVE_READBACK_WAIT_TIME_NS(n) PERF_counter_add(kResolveReadbackWaitTimeNs, n)
#define PROFILE_GUEST_VBLANK() PERF_counter_inc(kGuestVblankCount)
#define PROFILE_GUEST_VBLANK_DELTA_NS(value) PERF_counter_set(kGuestVblankDeltaNs, value)
#define PROFILE_SIMULATION_TICK() PERF_counter_inc(kSimulationTickCount)
#define PROFILE_SIMULATION_TIME_NS(value) PERF_counter_add(kSimulationTimeNs, value)
#define PROFILE_SIMULATION_DELTA_INVALID() PERF_counter_inc(kSimulationDeltaInvalid)
#define PROFILE_SOURCE_FRAME() PERF_counter_inc(kSourceFrameCount)
#define PROFILE_PRESENT() PERF_counter_inc(kPresentCount)
#define PROFILE_PRESENT_DELTA_NS(value) PERF_counter_set(kPresentDeltaNs, value)
#define PROFILE_PRESENT_QUEUE_DEPTH(value) PERF_counter_set(kPresentQueueDepth, value)
#define PROFILE_PRESENT_DEADLINE_MISS(n) PERF_counter_add(kPresentDeadlineMisses, n)
#define PROFILE_DUPLICATE_PRESENT() PERF_counter_inc(kDuplicatePresentCount)
#define PROFILE_DROPPED_PRESENT() PERF_counter_inc(kDroppedPresentCount)

#else

#define PERF_counter_set(id, value)
#define PERF_counter_inc(id)
#define PERF_counter_add(id, delta)

#define PROFILE_FRAME_TIME_US(value)
#define PROFILE_FPS(value)
#define PROFILE_FUNCTION_DISPATCHED()
#define PROFILE_INTERRUPT_DISPATCHED()
#define PROFILE_XMA_FRAME_DECODED()
#define PROFILE_XMA_NO_SPACE_STALL()
#define PROFILE_XMA_NO_PROGRESS_STALL()
#define PROFILE_XMA_STALL_RECOVERY()
#define PROFILE_DRAW_CALL()
#define PROFILE_VERTICES(n)
#define PROFILE_CMD_BUFFER_STALL()
#define PROFILE_GUEST_FRAME_GPU_TIME_NS(n)
#define PROFILE_NATIVE_SCENE_GPU_TIME_NS(n)
#define PROFILE_NATIVE_PRESENT_GPU_TIME_NS(n)
#define PROFILE_NATIVE_COMPOSITION_GPU_TIME_NS(n)
#define PROFILE_NATIVE_SELECTION_GPU_TIME_NS(n)
#define PROFILE_GUEST_FRAME_GPU_TIMING_SAMPLE()
#define PROFILE_NATIVE_COMPOSITION_GPU_TIMING_SAMPLE()
#define PROFILE_NATIVE_SELECTION_GPU_TIMING_SAMPLE()
#define PROFILE_NATIVE_GPU_TIMING_DROP()
#define PROFILE_AUDIO_LATENCY_US(value)
#define PROFILE_BUFFER_QUEUE_DEPTH(value)
#define PROFILE_THREAD_CREATED()
#define PROFILE_THREAD_EXITED()
#define PROFILE_APC_QUEUE_DEPTH(value)
#define PROFILE_CRITICAL_REGION_CONTENTION()
#define PROFILE_MEMEXPORT_DRAW()
#define PROFILE_MEMEXPORT_BYTES(n)
#define PROFILE_MEMEXPORT_SYNC_FALLBACK()
#define PROFILE_MEMEXPORT_QUEUE_WAIT()
#define PROFILE_MEMEXPORT_FENCE_WAIT()
#define PROFILE_RESOLVE_READBACK_REQUEST()
#define PROFILE_RESOLVE_READBACK_BYTES(n)
#define PROFILE_RESOLVE_READBACK_FAST_COPY()
#define PROFILE_RESOLVE_READBACK_CACHE_MISS()
#define PROFILE_RESOLVE_READBACK_FULL_WAIT()
#define PROFILE_RESOLVE_READBACK_WAIT_TIME_NS(n)
#define PROFILE_TEXTURE_CACHE_HIT()
#define PROFILE_TEXTURE_CACHE_MISS()
#define PROFILE_PIPELINE_CACHE_HIT()
#define PROFILE_PIPELINE_CACHE_MISS()
#define PROFILE_GUEST_VBLANK()
#define PROFILE_GUEST_VBLANK_DELTA_NS(value)
#define PROFILE_SIMULATION_TICK()
#define PROFILE_SIMULATION_TIME_NS(value)
#define PROFILE_SIMULATION_DELTA_INVALID()
#define PROFILE_SOURCE_FRAME()
#define PROFILE_PRESENT()
#define PROFILE_PRESENT_DELTA_NS(value)
#define PROFILE_PRESENT_QUEUE_DEPTH(value)
#define PROFILE_PRESENT_DEADLINE_MISS(n)
#define PROFILE_DUPLICATE_PRESENT()
#define PROFILE_DROPPED_PRESENT()

#endif
