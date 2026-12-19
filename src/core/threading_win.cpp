#include <rex/cs_scheduler.h>
/**
 * @file        core/threading_win.cpp
 * @brief       Windows platform threading implementations
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 * @license     BSD 3-Clause License
 */

#include <rex/platform.h>
#include <rex/thread.h>

static_assert(REX_PLATFORM_WIN32, "This file is Windows-only");

#include "platform_win.h"

#include <algorithm>
#include <bit>
#include <string>
#include <thread>
#include <vector>

#include <spdlog/spdlog.h>

#include <rex/assert.h>
#include <rex/chrono/chrono_steady_cast.h>
#include <rex/cvar.h>
#include <rex/perf/counter.h>

REXCVAR_DEFINE_STRING(host_cpu_simulation, "", "Kernel",
                      "Diagnostics (LS-0.5): run on these logical processors only, a list such as "
                      "0,2,4,6 or 0-7, to approximate a CPU with fewer cores and threads. "
                      "Sensitivity data only: it keeps this machine's caches, memory and clocks")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

#define LOG_LASTERROR() \
  { spdlog::error("Win32 Error 0x{:08X} in {}(...)", GetLastError(), __FUNCTION__); }

typedef HANDLE (*SetThreadDescriptionFn)(HANDLE hThread, PCWSTR lpThreadDescription);

namespace rex::thread {

namespace {
// The logical processors host_cpu_simulation limits the process to, or 0.
uint64_t g_simulated_cpu_mask = 0;

// "0,2,4,6" or "0-7" (or both, comma-separated) as a mask; 0 if malformed.
uint64_t ParseCpuList(const std::string& text) {
  uint64_t mask = 0;
  size_t position = 0;
  while (position < text.size()) {
    const size_t end = std::min(text.find(',', position), text.size());
    const std::string item = text.substr(position, end - position);
    const size_t dash = item.find('-');
    try {
      const unsigned first = std::stoul(item.substr(0, dash));
      const unsigned last = dash == std::string::npos ? first : std::stoul(item.substr(dash + 1));
      if (first > last || last >= 64) return 0;
      for (unsigned cpu = first; cpu <= last; ++cpu) mask |= uint64_t(1) << cpu;
    } catch (...) {
      return 0;
    }
    position = end + 1;
  }
  return mask;
}
}  // namespace

void EnableAffinityConfiguration() {
  HANDLE process_handle = GetCurrentProcess();
  DWORD_PTR process_affinity_mask;
  DWORD_PTR system_affinity_mask;
  GetProcessAffinityMask(process_handle, &process_affinity_mask, &system_affinity_mask);
  DWORD_PTR mask = system_affinity_mask;
  if (const std::string list = REXCVAR_GET(host_cpu_simulation); !list.empty()) {
    const uint64_t simulated = ParseCpuList(list) & system_affinity_mask;
    if (simulated) {
      // Every thread, guest CPU placement and processor count sees only
      // these processors, as on a smaller CPU.
      mask = DWORD_PTR(simulated);
      g_simulated_cpu_mask = simulated;
      SetLogicalProcessorCountOverride(uint32_t(std::popcount(simulated)));
      spdlog::warn("host_cpu_simulation: running on logical processors {} ({} of them)", list,
                   std::popcount(simulated));
    } else {
      spdlog::error("host_cpu_simulation: no usable processor in '{}'", list);
    }
  }
  SetProcessAffinityMask(process_handle, mask);
}

uint32_t current_thread_system_id() {
  return static_cast<uint32_t>(GetCurrentThreadId());
}

// https://msdn.microsoft.com/en-us/library/xcb2z8hs.aspx
#pragma pack(push, 8)
struct THREADNAME_INFO {
  DWORD dwType;      // Must be 0x1000.
  LPCSTR szName;     // Pointer to name (in user addr space).
  DWORD dwThreadID;  // Thread ID (-1=caller thread).
  DWORD dwFlags;     // Reserved for future use, must be zero.
};
#pragma pack(pop)

void raise_thread_name_exception(HANDLE thread, const std::string& name) {
  if (!IsDebuggerPresent()) {
    return;
  }
  THREADNAME_INFO info;
  info.dwType = 0x1000;
  info.szName = name.c_str();
  info.dwThreadID = ::GetThreadId(thread);
  info.dwFlags = 0;
  __try {
    RaiseException(0x406D1388, 0, sizeof(info) / sizeof(ULONG_PTR),
                   reinterpret_cast<ULONG_PTR*>(&info));
  } __except (EXCEPTION_EXECUTE_HANDLER) {  // NOLINT
  }
}

static void set_thread_name_impl(HANDLE thread, const std::string_view name) {
  auto kernel = GetModuleHandleW(L"kernel32.dll");
  if (kernel) {
    auto func = (SetThreadDescriptionFn)GetProcAddress(kernel, "SetThreadDescription");
    if (func) {
      // Convert UTF-8 name to UTF-16 using Windows API
      int size_needed =
          MultiByteToWideChar(CP_UTF8, 0, name.data(), static_cast<int>(name.size()), nullptr, 0);
      std::wstring u16name(size_needed, 0);
      MultiByteToWideChar(CP_UTF8, 0, name.data(), static_cast<int>(name.size()), u16name.data(),
                          size_needed);
      func(thread, u16name.c_str());
    }
  }
  raise_thread_name_exception(thread, std::string(name));
  const DWORD tid = (thread == GetCurrentThread()) ? GetCurrentThreadId() : GetThreadId(thread);
  if (tid != 0) rex::perf::NoteNamedThread(static_cast<int64_t>(tid), name);
}

void set_current_thread_name(const std::string_view name) {
  set_thread_name_impl(GetCurrentThread(), name);
}

void MaybeYield() {
  if (cs_scheduler::InActor()) { cs_scheduler::Sleep(0); return; }
  SwitchToThread();
  MemoryBarrier();
}

void SyncMemory() {
  MemoryBarrier();
}

void Sleep(std::chrono::microseconds duration) {
  if (cs_scheduler::InActor()) { cs_scheduler::Sleep(uint64_t(duration.count()) * 1000); return; }
  if (duration.count() < 100) {
    MaybeYield();
  } else {
    ::Sleep(static_cast<DWORD>(duration.count() / 1000));
  }
}

namespace {
// One high-resolution waitable timer per thread that waits with SleepUntil.
struct ThreadWaitTimer {
  HANDLE handle = nullptr;
  // Running estimate of how late the timer wakes, in nanoseconds; waits are
  // set that much early so the spin, not the overshoot, meets the deadline.
  int64_t overshoot_ns = 0;
  ThreadWaitTimer() {
    handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                    TIMER_ALL_ACCESS);
    if (!handle) {
      // Before Windows 10 1803: an ordinary timer, as coarse as Sleep.
      handle = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
    }
  }
  ~ThreadWaitTimer() {
    if (handle) CloseHandle(handle);
  }
};
}  // namespace

void SleepUntil(std::chrono::steady_clock::time_point deadline, std::chrono::microseconds spin) {
  using Clock = std::chrono::steady_clock;
  thread_local ThreadWaitTimer timer;
  const auto wake = deadline - spin - std::chrono::nanoseconds(timer.overshoot_ns);
  const auto now = Clock::now();
  if (now < wake) {
    // Relative due time in 100 ns units.
    LARGE_INTEGER due_time;
    due_time.QuadPart = -std::max<int64_t>(
        1, std::chrono::duration_cast<std::chrono::nanoseconds>(wake - now).count() / 100);
    if (timer.handle && SetWaitableTimer(timer.handle, &due_time, 0, nullptr, nullptr, FALSE)) {
      WaitForSingleObject(timer.handle, INFINITE);
      // Moves an eighth of the way to this wait's overshoot, capped at 2 ms
      // so a preempted wake cannot turn later waits into long spins.
      const int64_t overshoot = std::clamp<int64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - wake).count(), 0,
          2000000);
      timer.overshoot_ns += (overshoot - timer.overshoot_ns) / 8;
    } else {
      std::this_thread::sleep_until(wake);
    }
  }
  while (Clock::now() < deadline) {
    YieldProcessor();
  }
}

void WaitUntil(std::chrono::steady_clock::time_point deadline) {
  thread_local ThreadWaitTimer timer;
  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline) {
    return;
  }
  LARGE_INTEGER due_time;
  due_time.QuadPart = -std::max<int64_t>(
      1, std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count() / 100);
  if (timer.handle && SetWaitableTimer(timer.handle, &due_time, 0, nullptr, nullptr, FALSE)) {
    WaitForSingleObject(timer.handle, INFINITE);
  } else {
    std::this_thread::sleep_until(deadline);
  }
}

SleepResult AlertableSleep(std::chrono::microseconds duration) {
  if (cs_scheduler::InActor()) {
    auto result = cs_scheduler::Wait([] { return uint32_t(SleepEx(0, TRUE) == WAIT_IO_COMPLETION ? WAIT_IO_COMPLETION : WAIT_TIMEOUT); }, uint64_t(duration.count()) * 1000);
    return result == WAIT_IO_COMPLETION ? SleepResult::kAlerted : SleepResult::kSuccess;
  }
  if (SleepEx(static_cast<DWORD>(duration.count() / 1000), TRUE) == WAIT_IO_COMPLETION) {
    return SleepResult::kAlerted;
  }
  return SleepResult::kSuccess;
}

TlsHandle AllocateTlsHandle() {
  return TlsAlloc();
}

bool FreeTlsHandle(TlsHandle handle) {
  return TlsFree(handle) ? true : false;
}

uintptr_t GetTlsValue(TlsHandle handle) {
  return reinterpret_cast<uintptr_t>(TlsGetValue(handle));
}

bool SetTlsValue(TlsHandle handle, uintptr_t value) {
  return TlsSetValue(handle, reinterpret_cast<void*>(value)) ? true : false;
}

template <typename T>
class Win32Handle : public T {
 public:
  explicit Win32Handle(HANDLE handle) : handle_(handle) { assert_not_null(handle); }
  ~Win32Handle() override {
    CloseHandle(handle_);
    handle_ = nullptr;
  }

 protected:
  void* native_handle() const override { return handle_; }

  HANDLE handle_ = nullptr;
};

WaitResult Wait(WaitHandle* wait_handle, bool is_alertable, std::chrono::milliseconds timeout) {
  wait_handle = cs_scheduler::ResolveWait(wait_handle);
  cs_scheduler::Waiting pending({wait_handle});
  HANDLE handle = wait_handle->native_handle();
  DWORD result = cs_scheduler::InActor() ? cs_scheduler::Wait(
      [&] { return uint32_t(WaitForSingleObjectEx(handle, 0, is_alertable ? TRUE : FALSE)); },
      timeout == std::chrono::milliseconds::max() ? UINT64_MAX : uint64_t(timeout.count()) * 1000000) :
      WaitForSingleObjectEx(handle, DWORD(timeout.count()), is_alertable ? TRUE : FALSE);
  switch (result) {
    case WAIT_OBJECT_0:
      return WaitResult::kSuccess;
    case WAIT_ABANDONED:
      return WaitResult::kAbandoned;
    case WAIT_IO_COMPLETION:
      return WaitResult::kUserCallback;
    case WAIT_TIMEOUT:
      return WaitResult::kTimeout;
    default:
    case WAIT_FAILED:
      return WaitResult::kFailed;
  }
}

WaitResult SignalAndWait(WaitHandle* wait_handle_to_signal, WaitHandle* wait_handle_to_wait_on,
                         bool is_alertable, std::chrono::milliseconds timeout) {
  wait_handle_to_wait_on = cs_scheduler::ResolveWait(wait_handle_to_wait_on);
  cs_scheduler::Waiting pending({wait_handle_to_wait_on});
  HANDLE handle_to_signal = wait_handle_to_signal->native_handle();
  HANDLE handle_to_wait_on = wait_handle_to_wait_on->native_handle();
  bool first = true;
  DWORD result = cs_scheduler::InActor() ? cs_scheduler::Wait([&] {
    if (first) { first = false; const auto status=SignalObjectAndWait(handle_to_signal, handle_to_wait_on, 0, is_alertable ? TRUE : FALSE); cs_scheduler::Signal(wait_handle_to_signal); return uint32_t(status); }
    return uint32_t(WaitForSingleObjectEx(handle_to_wait_on, 0, is_alertable ? TRUE : FALSE));
  }, timeout == std::chrono::milliseconds::max() ? UINT64_MAX : uint64_t(timeout.count()) * 1000000) :
      SignalObjectAndWait(handle_to_signal, handle_to_wait_on, DWORD(timeout.count()), is_alertable ? TRUE : FALSE);
  switch (result) {
    case WAIT_OBJECT_0:
      return WaitResult::kSuccess;
    case WAIT_ABANDONED:
      return WaitResult::kAbandoned;
    case WAIT_IO_COMPLETION:
      return WaitResult::kUserCallback;
    case WAIT_TIMEOUT:
      return WaitResult::kTimeout;
    default:
    case WAIT_FAILED:
      return WaitResult::kFailed;
  }
}

std::pair<WaitResult, size_t> WaitMultiple(WaitHandle* wait_handles[], size_t wait_handle_count,
                                           bool wait_all, bool is_alertable,
                                           std::chrono::milliseconds timeout) {
#if defined(REXGLUE_ENABLE_CS_PROBES)
  std::vector<WaitHandle*> translated;
  if (cs_scheduler::InActor()) {
    for(size_t i=0;i<wait_handle_count;++i) translated.push_back(cs_scheduler::ResolveWait(wait_handles[i]));
    wait_handles=translated.data();
  }
  cs_scheduler::Waiting pending(std::span<WaitHandle* const>(wait_handles,wait_handle_count));
#endif
  std::vector<HANDLE> handles(wait_handle_count);
  for (size_t i = 0; i < wait_handle_count; ++i) {
    handles[i] = wait_handles[i]->native_handle();
  }
  DWORD result = cs_scheduler::InActor() ? cs_scheduler::Wait([&] {
    return uint32_t(WaitForMultipleObjectsEx(DWORD(handles.size()), handles.data(), wait_all ? TRUE : FALSE, 0, is_alertable ? TRUE : FALSE));
  }, timeout == std::chrono::milliseconds::max() ? UINT64_MAX : uint64_t(timeout.count()) * 1000000) :
      WaitForMultipleObjectsEx(DWORD(handles.size()), handles.data(), wait_all ? TRUE : FALSE,
                               DWORD(timeout.count()), is_alertable ? TRUE : FALSE);
  if (result >= WAIT_OBJECT_0 && result < WAIT_OBJECT_0 + handles.size()) {
    return std::pair<WaitResult, size_t>(WaitResult::kSuccess, result - WAIT_OBJECT_0);
  } else if (result >= WAIT_ABANDONED_0 && result < WAIT_ABANDONED_0 + handles.size()) {
    return std::pair<WaitResult, size_t>(WaitResult::kAbandoned, result - WAIT_ABANDONED_0);
  }
  switch (result) {
    case WAIT_IO_COMPLETION:
      return std::pair<WaitResult, size_t>(WaitResult::kUserCallback, 0);
    case WAIT_TIMEOUT:
      return std::pair<WaitResult, size_t>(WaitResult::kTimeout, 0);
    default:
    case WAIT_FAILED:
      return std::pair<WaitResult, size_t>(WaitResult::kFailed, 0);
  }
}

class Win32Event : public Win32Handle<Event> {
 public:
  explicit Win32Event(HANDLE handle) : Win32Handle(handle) {}
  ~Win32Event() override = default;
  void Set() override { SetEvent(handle_); cs_scheduler::Signal(this); }
  void Reset() override { ResetEvent(handle_); }
  void Pulse() override { PulseEvent(handle_); }
};

std::unique_ptr<Event> Event::CreateManualResetEvent(bool initial_state) {
  HANDLE handle = CreateEvent(nullptr, TRUE, initial_state ? TRUE : FALSE, nullptr);
  if (handle) {
    return std::make_unique<Win32Event>(handle);
  } else {
    LOG_LASTERROR();
    return nullptr;
  }
}

std::unique_ptr<Event> Event::CreateAutoResetEvent(bool initial_state) {
  HANDLE handle = CreateEvent(nullptr, FALSE, initial_state ? TRUE : FALSE, nullptr);
  if (handle) {
    return std::make_unique<Win32Event>(handle);
  } else {
    LOG_LASTERROR();
    return nullptr;
  }
}

class Win32Semaphore : public Win32Handle<Semaphore> {
 public:
  explicit Win32Semaphore(HANDLE handle) : Win32Handle(handle) {}
  ~Win32Semaphore() override = default;
  bool Release(int release_count, int* out_previous_count) override {
    const bool result=ReleaseSemaphore(handle_, release_count, reinterpret_cast<LPLONG>(out_previous_count))!=0;
    if (result) cs_scheduler::Signal(this);
    return result;
  }
};

std::unique_ptr<Semaphore> Semaphore::Create(int initial_count, int maximum_count) {
  HANDLE handle = CreateSemaphore(nullptr, initial_count, maximum_count, nullptr);
  if (handle) {
    return std::make_unique<Win32Semaphore>(handle);
  } else {
    LOG_LASTERROR();
    return nullptr;
  }
}

class Win32Mutant : public Win32Handle<Mutant> {
 public:
  explicit Win32Mutant(HANDLE handle) : Win32Handle(handle) {}
  ~Win32Mutant() = default;
  bool Release() override { const bool result=ReleaseMutex(handle_)!=0; if(result) cs_scheduler::Signal(this); return result; }
};

std::unique_ptr<Mutant> Mutant::Create(bool initial_owner) {
  HANDLE handle = CreateMutex(nullptr, initial_owner ? TRUE : FALSE, nullptr);
  if (handle) {
    return std::make_unique<Win32Mutant>(handle);
  } else {
    LOG_LASTERROR();
    return nullptr;
  }
}

class Win32Timer : public Win32Handle<Timer> {
  using WClock_ = Timer::WClock_;
  using GClock_ = Timer::GClock_;

 public:
  explicit Win32Timer(HANDLE handle) : Win32Handle(handle) {}
  ~Win32Timer() = default;

  bool SetOnceAfter(rex::chrono::hundrednanoseconds rel_time,
                    std::function<void()> opt_callback) override {
    return SetOnceAt(WClock_::now() + rel_time, std::move(opt_callback));
  }
  bool SetOnceAt(GClock_::time_point due_time, std::function<void()> opt_callback) override {
    return SetOnceAt(std::chrono::clock_cast<WClock_>(due_time), std::move(opt_callback));
  }
  bool SetOnceAt(WClock_::time_point due_time, std::function<void()> opt_callback) override {
    std::lock_guard<std::mutex> lock(mutex_);
    callback_ = std::move(opt_callback);
    LARGE_INTEGER due_time_li;
    due_time_li.QuadPart = WClock_::to_file_time(due_time);
    auto completion_routine =
        callback_ ? reinterpret_cast<PTIMERAPCROUTINE>(CompletionRoutine) : NULL;
    return SetWaitableTimer(handle_, &due_time_li, 0, completion_routine, this, FALSE) ? true
                                                                                       : false;
  }

  bool SetRepeatingAfter(rex::chrono::hundrednanoseconds rel_time, std::chrono::milliseconds period,
                         std::function<void()> opt_callback = nullptr) override {
    return SetRepeatingAt(WClock_::now() + rel_time, period, std::move(opt_callback));
  }
  bool SetRepeatingAt(GClock_::time_point due_time, std::chrono::milliseconds period,
                      std::function<void()> opt_callback = nullptr) {
    return SetRepeatingAt(std::chrono::clock_cast<WClock_>(due_time), period,
                          std::move(opt_callback));
  }
  bool SetRepeatingAt(WClock_::time_point due_time, std::chrono::milliseconds period,
                      std::function<void()> opt_callback) override {
    std::lock_guard<std::mutex> lock(mutex_);
    callback_ = std::move(opt_callback);
    LARGE_INTEGER due_time_li;
    due_time_li.QuadPart = WClock_::to_file_time(due_time);
    auto completion_routine =
        callback_ ? reinterpret_cast<PTIMERAPCROUTINE>(CompletionRoutine) : NULL;
    return SetWaitableTimer(handle_, &due_time_li, int32_t(period.count()), completion_routine,
                            this, FALSE)
               ? true
               : false;
  }

  bool Cancel() override {
    // Reset the callback immediately so that any completions don't call it.
    std::lock_guard<std::mutex> lock(mutex_);
    callback_ = nullptr;
    return CancelWaitableTimer(handle_) ? true : false;
  }

 private:
  static void CompletionRoutine(Win32Timer* timer, DWORD timer_low, DWORD timer_high) {
    // As the callback may reset the timer, store local.
    std::function<void()> callback;
    {
      std::lock_guard<std::mutex> lock(timer->mutex_);
      callback = timer->callback_;
    }
    callback();
  }

  std::mutex mutex_;
  std::function<void()> callback_;
};

std::unique_ptr<Timer> Timer::CreateManualResetTimer() {
  HANDLE handle = CreateWaitableTimer(NULL, TRUE, NULL);
  if (handle) {
    return std::make_unique<Win32Timer>(handle);
  } else {
    LOG_LASTERROR();
    return nullptr;
  }
}

std::unique_ptr<Timer> Timer::CreateSynchronizationTimer() {
  HANDLE handle = CreateWaitableTimer(NULL, FALSE, NULL);
  if (handle) {
    return std::make_unique<Win32Timer>(handle);
  } else {
    LOG_LASTERROR();
    return nullptr;
  }
}

namespace {

struct HostCore {
  uint64_t mask;
  BYTE efficiency;  // higher is more performant
};

// Physical cores of processor group 0, most performant first.
const std::vector<HostCore>& HostCores() {
  static const std::vector<HostCore> cores = [] {
    std::vector<HostCore> result;
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    std::vector<uint8_t> buffer(length);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (!length || !GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length)) {
      return result;
    }
    for (DWORD offset = 0; offset < length;) {
      auto* entry =
          reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
      const PROCESSOR_RELATIONSHIP& core = entry->Processor;
      if (core.GroupCount && core.GroupMask[0].Group == 0) {
        uint64_t mask = uint64_t(core.GroupMask[0].Mask);
        if (g_simulated_cpu_mask) mask &= g_simulated_cpu_mask;
        if (mask) result.push_back({mask, core.EfficiencyClass});
      }
      offset += entry->Size;
    }
    std::stable_sort(result.begin(), result.end(),
                     [](const HostCore& a, const HostCore& b) { return a.efficiency > b.efficiency; });
    return result;
  }();
  return cores;
}

// CPU set ids of the most performant class, or none when all are alike.
const std::vector<ULONG>& PerformanceCpuSetIds() {
  static const std::vector<ULONG> ids = [] {
    std::vector<ULONG> result;
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, GetCurrentProcess(), 0);
    std::vector<uint8_t> buffer(length);
    if (!length || !GetSystemCpuSetInformation(
                       reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), length,
                       &length, GetCurrentProcess(), 0)) {
      return result;
    }
    BYTE lowest = 0xFF, highest = 0;
    std::vector<std::pair<ULONG, BYTE>> sets;
    for (ULONG offset = 0; offset < length;) {
      auto* entry = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
      if (entry->Type == CpuSetInformation) {
        sets.emplace_back(entry->CpuSet.Id, entry->CpuSet.EfficiencyClass);
        lowest = std::min(lowest, entry->CpuSet.EfficiencyClass);
        highest = std::max(highest, entry->CpuSet.EfficiencyClass);
      }
      offset += entry->Size;
    }
    if (lowest != highest) {
      for (const auto& [id, efficiency] : sets) {
        if (efficiency == highest) {
          result.push_back(id);
        }
      }
    }
    return result;
  }();
  return ids;
}

}  // namespace

uint64_t GuestCpuAffinityMask(uint8_t guest_cpu) {
  const std::vector<HostCore>& cores = HostCores();
  return cores.empty() ? 0 : cores[guest_cpu % cores.size()].mask;
}

class Win32Thread : public Win32Handle<Thread> {
 public:
  explicit Win32Thread(HANDLE handle) : Win32Handle(handle) {}
  ~Win32Thread() = default;

  void set_name(std::string name) override {
    set_thread_name_impl(handle_, name);
    Thread::set_name(name);
  }

  int32_t priority() override { return GetThreadPriority(handle_); }
  uint32_t system_id() const override { return GetThreadId(handle_); }

  void set_priority(int32_t new_priority) override { SetThreadPriority(handle_, new_priority); }

  uint64_t affinity_mask() override {
    DWORD_PTR prev = SetThreadAffinityMask(handle_, 1);
    if (prev) {
      SetThreadAffinityMask(handle_, prev);
    }
    return static_cast<uint64_t>(prev);
  }

  void set_affinity_mask(uint64_t new_affinity_mask) override {
    SetThreadAffinityMask(handle_, new_affinity_mask);
  }

  bool PreferPerformanceCores() override {
    const std::vector<ULONG>& ids = PerformanceCpuSetIds();
    return !ids.empty() && SetThreadSelectedCpuSets(handle_, ids.data(), ULONG(ids.size()));
  }

  struct ApcData {
    std::function<void()> callback;
  };
  static void NTAPI DispatchApc(ULONG_PTR parameter) {
    auto apc_data = reinterpret_cast<ApcData*>(parameter);
    apc_data->callback();
    delete apc_data;
  }

  void QueueUserCallback(std::function<void()> callback) override {
    auto apc_data = new ApcData({std::move(callback)});
    QueueUserAPC(DispatchApc, handle_, reinterpret_cast<ULONG_PTR>(apc_data));
  }

  bool Resume(uint32_t* out_previous_suspend_count = nullptr) override {
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = 0;
    }
    DWORD result = ResumeThread(handle_);
    if (result == UINT_MAX) {
      return false;
    }
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = result;
    }
    return true;
  }

  bool Suspend(uint32_t* out_previous_suspend_count = nullptr) override {
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = 0;
    }
    DWORD result = SuspendThread(handle_);
    if (result == UINT_MAX) {
      return false;
    }
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = result;
    }
    return true;
  }

  void Terminate(int exit_code) override { TerminateThread(handle_, exit_code); }

 private:
  void AssertCallingThread() { assert_true(GetCurrentThreadId() == GetThreadId(handle_)); }
};

thread_local std::unique_ptr<Win32Thread> current_thread_ = nullptr;

struct ThreadStartData {
  std::function<void()> start_routine;
};
DWORD WINAPI ThreadStartRoutine(LPVOID parameter) {
  current_thread_ = std::make_unique<Win32Thread>(::GetCurrentThread());

  auto start_data = reinterpret_cast<ThreadStartData*>(parameter);
  start_data->start_routine();
  delete start_data;
  return 0;
}

std::unique_ptr<Thread> Thread::Create(CreationParameters params,
                                       std::function<void()> start_routine) {
  auto start_data = new ThreadStartData({std::move(start_routine)});
  HANDLE handle = CreateThread(NULL, params.stack_size, ThreadStartRoutine, start_data,
                               params.create_suspended ? CREATE_SUSPENDED : 0, NULL);
  if (handle) {
    return std::make_unique<Win32Thread>(handle);
  } else {
    LOG_LASTERROR();
    delete start_data;
    return nullptr;
  }
}

Thread* Thread::GetCurrentThread() {
  if (current_thread_) {
    return current_thread_.get();
  }

  HANDLE handle = ::GetCurrentThread();
  if (handle == INVALID_HANDLE_VALUE) {
    return nullptr;
  }

  current_thread_ = std::make_unique<Win32Thread>(handle);
  return current_thread_.get();
}

void Thread::Exit(int exit_code) {
  ExitThread(exit_code);
}

}  // namespace rex::thread
