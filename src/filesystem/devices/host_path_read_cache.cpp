/**
 * @file        src/filesystem/devices/host_path_read_cache.cpp
 * @brief       High-RAM read-only chunked RAM cache and shared handle pool
 *              for HostPathDevice files.
 */

#include "host_path_read_cache.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/filesystem/devices/host_path_device.h>
#include <rex/filesystem/devices/host_path_entry.h>
#include <rex/logging.h>
#include <rex/string/utf8.h>

REXCVAR_DEFINE_INT32(
    vfs_read_cache_mb, -1, "Filesystem",
    "RAM cache budget in MiB for read-only game files (-1 auto-scales from host RAM: 0 below "
    "24 GiB, 512 at 24+ GiB, 1536 at 48+ GiB, 4096 at 96+ GiB; 0 disables)")
    .range(-1, 16384)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::filesystem {

namespace {

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kMiB = 1024ull * 1024ull;

std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (unsigned char c : input) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

uint64_t QueryTotalPhysicalRamBytes() {
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    return static_cast<uint64_t>(status.ullTotalPhys);
  }
  return 0;
#else
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page_size = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_size > 0) {
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
  }
  return 0;
#endif
}

bool IsMutableSaveDirectoryName(std::string_view lower_part) {
  return lower_part == "user" || lower_part == "user-modded" || lower_part == "save" ||
         lower_part == "saves" || lower_part == "b13ebabebabebabe";
}

bool IsMutableSaveFileName(std::string_view lower_name) {
  return lower_name.starts_with("forzaprofile") || lower_name.starts_with("playerdatabase") ||
         lower_name.starts_with("gameplaylog") || lower_name.starts_with("versionflags");
}

bool ReadExact(FileHandle* handle, size_t offset, uint8_t* dst, size_t length,
               size_t* out_bytes_read) {
  *out_bytes_read = 0;
  while (*out_bytes_read < length) {
    size_t chunk_read = 0;
    if (!handle->Read(offset + *out_bytes_read, dst + *out_bytes_read, length - *out_bytes_read,
                      &chunk_read)) {
      return *out_bytes_read > 0;
    }
    if (chunk_read == 0) {
      break;
    }
    *out_bytes_read += chunk_read;
  }
  return true;
}

struct ChunkKey {
  uint64_t file_id = 0;
  uint64_t chunk_index = 0;
  bool operator==(const ChunkKey& other) const = default;
};

struct ChunkKeyHash {
  size_t operator()(const ChunkKey& k) const noexcept {
    uint64_t h = k.file_id ^ (k.chunk_index * 0x9E3779B97F4A7C15ull);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return static_cast<size_t>(h);
  }
};

struct CachedFileEntry {
  CachedFileEntry(uint64_t id, std::string key, std::filesystem::path path, uint64_t size,
                  uint64_t mtime, bool whole_file)
      : file_id(id),
        normalized_key(std::move(key)),
        host_path(std::move(path)),
        file_size(size),
        write_timestamp(mtime),
        whole_file_mode(whole_file) {}

  const uint64_t file_id;
  const std::string normalized_key;
  const std::filesystem::path host_path;
  const uint64_t file_size;
  const uint64_t write_timestamp;
  const bool whole_file_mode;
  std::atomic<bool> whole_file_ready{false};
  std::atomic<uint64_t> last_chunk_index{UINT64_MAX};

  std::mutex io_mutex;
  std::unique_ptr<FileHandle> handle;
  size_t open_refs = 0;
};

struct ChunkEntry {
  ChunkKey key;
  std::shared_ptr<CachedFileEntry> file;
  size_t byte_size = 0;
  bool loading = false;
  bool ready = false;
  bool failed = false;
  std::shared_ptr<std::vector<uint8_t>> data;
  std::list<ChunkKey>::iterator lru_it;
  bool in_lru = false;
};

class ReadCacheState {
 public:
  uint64_t BudgetBytes() const {
    if (budget_override_enabled_.load(std::memory_order_acquire)) {
      return budget_override_bytes_.load(std::memory_order_acquire);
    }
    const int32_t cvar_mb = REXCVAR_GET(vfs_read_cache_mb);
    if (cvar_mb == 0) {
      return 0;
    }
    if (cvar_mb > 0) {
      return static_cast<uint64_t>(cvar_mb) * kMiB;
    }
    return HostPathReadCache::DetectDefaultBudgetBytes();
  }

  size_t ChunkSize() const {
    return chunk_size_override_.load(std::memory_order_acquire);
  }

  size_t WholeFileThreshold() const {
    return whole_file_threshold_override_.load(std::memory_order_acquire);
  }

  std::shared_ptr<CachedFileEntry> GetOrCreateFile(const std::filesystem::path& host_path,
                                                   uint64_t file_size, uint64_t write_timestamp,
                                                   uint64_t budget) {
    const std::string key = ToLowerAscii(rex::path_to_utf8(host_path));
    const bool whole_file_mode =
        file_size <= WholeFileThreshold() && file_size <= budget;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = files_.find(key);
    if (it != files_.end()) {
      auto& existing = it->second;
      if (existing->file_size == file_size && existing->write_timestamp == write_timestamp) {
        return existing;
      }
      // File size or write timestamp changed: drop all cached chunks for the old
      // entry so stale bytes are never served.
      ++stale_invalidations_;
      EvictFileChunksLocked(existing->file_id);
      files_.erase(it);
    }
    auto entry = std::make_shared<CachedFileEntry>(next_file_id_++, key, host_path, file_size,
                                                   write_timestamp, whole_file_mode);
    files_.emplace(key, entry);
    return entry;
  }

  bool AcquireOpenHandle(const std::shared_ptr<CachedFileEntry>& file, bool force_open) {
    if (!force_open && file->whole_file_ready.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> io_lock(file->io_mutex);
      ++file->open_refs;
      ++handle_reuses_;
      return true;
    }
    std::lock_guard<std::mutex> io_lock(file->io_mutex);
    if (file->handle) {
      ++file->open_refs;
      ++handle_reuses_;
      return true;
    }
    if (!force_open && file->whole_file_ready.load(std::memory_order_acquire)) {
      ++file->open_refs;
      ++handle_reuses_;
      return true;
    }
    auto handle =
        FileHandle::OpenExisting(file->host_path, FileAccess::kGenericRead, false);
    if (!handle) {
      return false;
    }
    file->handle = std::move(handle);
    ++file->open_refs;
    ++file_opens_;
    return true;
  }

  void ReleaseOpenHandle(const std::shared_ptr<CachedFileEntry>& file) {
    std::lock_guard<std::mutex> io_lock(file->io_mutex);
    if (file->open_refs > 0) {
      --file->open_refs;
    }
    if (file->open_refs == 0) {
      file->handle.reset();
    }
  }

  X_STATUS ReadCached(const std::shared_ptr<CachedFileEntry>& file, std::span<uint8_t> buffer,
                      size_t byte_offset, size_t* out_bytes_read) {
    *out_bytes_read = 0;
    if (byte_offset >= file->file_size) {
      return X_STATUS_END_OF_FILE;
    }
    const size_t total_to_read =
        std::min(buffer.size(), static_cast<size_t>(file->file_size - byte_offset));
    if (total_to_read == 0) {
      return X_STATUS_SUCCESS;
    }
    const uint64_t budget = BudgetBytes();
    if (budget == 0) {
      return ReadDirect(file, byte_offset, buffer.data(), total_to_read, out_bytes_read);
    }

    const size_t chunk_size = ChunkSize();
    const bool use_whole_file = file->whole_file_mode && file->file_size <= budget;
    size_t copied = 0;
    while (copied < total_to_read) {
      const uint64_t abs_offset = static_cast<uint64_t>(byte_offset + copied);
      const uint64_t chunk_index = use_whole_file ? 0 : (abs_offset / chunk_size);
      const uint64_t chunk_base = use_whole_file ? 0 : (chunk_index * chunk_size);
      const size_t chunk_len = static_cast<size_t>(
          use_whole_file
              ? file->file_size
              : std::min<uint64_t>(chunk_size, file->file_size - chunk_base));
      const size_t in_chunk = static_cast<size_t>(abs_offset - chunk_base);
      const size_t take = std::min(total_to_read - copied, chunk_len - in_chunk);

      auto data = GetOrLoadChunk(file, chunk_index, chunk_base, chunk_len, use_whole_file, budget);
      if (!data) {
        size_t direct_read = 0;
        const X_STATUS fallback = ReadDirect(file, static_cast<size_t>(abs_offset),
                                             buffer.data() + copied, take, &direct_read);
        copied += direct_read;
        *out_bytes_read = copied;
        return fallback;
      }
      if (in_chunk >= data->size()) {
        break;
      }
      const size_t avail = std::min(take, data->size() - in_chunk);
      std::memcpy(buffer.data() + copied, data->data() + in_chunk, avail);
      copied += avail;
      if (avail < take) {
        break;
      }
      if (!use_whole_file) {
        const uint64_t prev_chunk =
            file->last_chunk_index.exchange(chunk_index, std::memory_order_acq_rel);
        if (prev_chunk != UINT64_MAX && chunk_index == prev_chunk + 1) {
          const uint64_t next_chunk = chunk_index + 1;
          const uint64_t next_base = next_chunk * chunk_size;
          if (next_base < file->file_size) {
            const size_t next_len = static_cast<size_t>(
                std::min<uint64_t>(chunk_size, file->file_size - next_base));
            EnqueueReadAhead(file, next_chunk, next_base, next_len, budget);
          }
        }
      }
    }
    *out_bytes_read = copied;
    return X_STATUS_SUCCESS;
  }

  HostPathReadCacheStats GetStats() {
    HostPathReadCacheStats stats;
    std::lock_guard<std::mutex> lock(mutex_);
    stats.file_opens = file_opens_.load(std::memory_order_relaxed);
    stats.handle_reuses = handle_reuses_.load(std::memory_order_relaxed);
    stats.chunk_hits = chunk_hits_.load(std::memory_order_relaxed);
    stats.chunk_misses = chunk_misses_.load(std::memory_order_relaxed);
    stats.evictions = evictions_;
    stats.stale_invalidations = stale_invalidations_;
    stats.bytes_cached = total_bytes_;
    stats.budget_bytes = BudgetBytes();
    stats.bypassed_files = bypassed_files_.load(std::memory_order_relaxed);
    return stats;
  }

  void RecordBypassedFile() { bypassed_files_.fetch_add(1, std::memory_order_relaxed); }

  void Clear() {
    {
      std::lock_guard<std::mutex> ra_lock(readahead_mutex_);
      readahead_queue_.clear();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    chunks_.clear();
    lru_.clear();
    total_bytes_ = 0;
    for (auto& [key, file] : files_) {
      file->whole_file_ready.store(false, std::memory_order_release);
    }
    files_.clear();
    file_opens_.store(0, std::memory_order_relaxed);
    handle_reuses_.store(0, std::memory_order_relaxed);
    chunk_hits_.store(0, std::memory_order_relaxed);
    chunk_misses_.store(0, std::memory_order_relaxed);
    evictions_ = 0;
    stale_invalidations_ = 0;
    bypassed_files_.store(0, std::memory_order_relaxed);
  }

  void SetBudgetOverride(bool enabled, uint64_t bytes) {
    budget_override_bytes_.store(bytes, std::memory_order_release);
    budget_override_enabled_.store(enabled, std::memory_order_release);
    if (enabled) {
      std::lock_guard<std::mutex> lock(mutex_);
      EvictToBudgetLocked(bytes);
    }
  }

  void SetChunkSizeOverride(size_t chunk_size, size_t whole_file_threshold) {
    chunk_size_override_.store(chunk_size, std::memory_order_release);
    whole_file_threshold_override_.store(whole_file_threshold, std::memory_order_release);
  }

 private:
  std::shared_ptr<std::vector<uint8_t>> GetOrLoadChunk(
      const std::shared_ptr<CachedFileEntry>& file, uint64_t chunk_index, uint64_t chunk_base,
      size_t chunk_len, bool use_whole_file, uint64_t budget) {
    const ChunkKey key{file->file_id, chunk_index};
    std::shared_ptr<ChunkEntry> entry;
    bool is_loader = false;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      auto it = chunks_.find(key);
      if (it != chunks_.end()) {
        entry = it->second;
        if (entry->ready) {
          TouchLruLocked(entry);
          chunk_hits_.fetch_add(1, std::memory_order_relaxed);
          return entry->data;
        }
        if (entry->loading) {
          cv_.wait(lock, [&] { return !entry->loading; });
          if (entry->ready) {
            if (entry->in_lru) {
              TouchLruLocked(entry);
            }
            chunk_hits_.fetch_add(1, std::memory_order_relaxed);
            return entry->data;
          }
          return nullptr;
        }
        // Previously failed chunk: retry under this thread.
        entry->loading = true;
        entry->failed = false;
        is_loader = true;
      } else {
        entry = std::make_shared<ChunkEntry>();
        entry->key = key;
        entry->file = file;
        entry->loading = true;
        chunks_.emplace(key, entry);
        is_loader = true;
      }
    }

    if (!is_loader) {
      return nullptr;
    }
    chunk_misses_.fetch_add(1, std::memory_order_relaxed);

    auto data = std::make_shared<std::vector<uint8_t>>(chunk_len);
    size_t read_bytes = 0;
    const X_STATUS status = ReadDirect(file, static_cast<size_t>(chunk_base), data->data(),
                                       chunk_len, &read_bytes);
    const bool ok = XSUCCEEDED(status) && read_bytes > 0;
    if (ok) {
      if (read_bytes < data->size()) {
        data->resize(read_bytes);
      }
      if (use_whole_file && read_bytes == file->file_size) {
        file->whole_file_ready.store(true, std::memory_order_release);
        // Whole file is now resident in RAM: release the OS handle immediately
        // so read-only files never hold lingering host locks.
        std::lock_guard<std::mutex> io_lock(file->io_mutex);
        file->handle.reset();
      }
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      entry->loading = false;
      if (ok) {
        entry->ready = true;
        entry->data = data;
        entry->byte_size = data->size();
        if (chunks_.find(key) == chunks_.end()) {
          // Entry was invalidated/cleared while loading; still return the bytes
          // we just read, but do not re-insert stale data into the map.
          cv_.notify_all();
          return data;
        }
        if (entry->in_lru) {
          lru_.erase(entry->lru_it);
          entry->in_lru = false;
        }
        lru_.push_front(key);
        entry->lru_it = lru_.begin();
        entry->in_lru = true;
        total_bytes_ += entry->byte_size;
        EvictToBudgetLocked(budget);
      } else {
        entry->failed = true;
        chunks_.erase(key);
      }
    }
    cv_.notify_all();
    return ok ? data : nullptr;
  }

  X_STATUS ReadDirect(const std::shared_ptr<CachedFileEntry>& file, size_t offset, uint8_t* dst,
                      size_t length, size_t* out_bytes_read) {
    *out_bytes_read = 0;
    std::lock_guard<std::mutex> io_lock(file->io_mutex);
    if (!file->handle) {
      auto handle =
          FileHandle::OpenExisting(file->host_path, FileAccess::kGenericRead, false);
      if (!handle) {
        return X_STATUS_NO_SUCH_FILE;
      }
      file->handle = std::move(handle);
      file_opens_.fetch_add(1, std::memory_order_relaxed);
    }
    if (!ReadExact(file->handle.get(), offset, dst, length, out_bytes_read)) {
      return X_STATUS_END_OF_FILE;
    }
    return X_STATUS_SUCCESS;
  }

  void TouchLruLocked(const std::shared_ptr<ChunkEntry>& entry) {
    if (!entry->in_lru) {
      return;
    }
    lru_.splice(lru_.begin(), lru_, entry->lru_it);
    entry->lru_it = lru_.begin();
  }

  void EvictFileChunksLocked(uint64_t file_id) {
    for (auto it = lru_.begin(); it != lru_.end();) {
      if (it->file_id == file_id) {
        auto cit = chunks_.find(*it);
        if (cit != chunks_.end()) {
          total_bytes_ -= cit->second->byte_size;
          cit->second->in_lru = false;
          if (cit->second->file->whole_file_mode) {
            cit->second->file->whole_file_ready.store(false, std::memory_order_release);
          }
          chunks_.erase(cit);
          ++evictions_;
        }
        it = lru_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void EvictToBudgetLocked(uint64_t budget) {
    while (total_bytes_ > budget && !lru_.empty()) {
      const ChunkKey victim_key = lru_.back();
      lru_.pop_back();
      auto it = chunks_.find(victim_key);
      if (it == chunks_.end()) {
        continue;
      }
      it->second->in_lru = false;
      total_bytes_ -= it->second->byte_size;
      if (it->second->file->whole_file_mode) {
        it->second->file->whole_file_ready.store(false, std::memory_order_release);
      }
      chunks_.erase(it);
      ++evictions_;
    }
  }

  struct ReadAheadJob {
    std::shared_ptr<CachedFileEntry> file;
    uint64_t chunk_index = 0;
    uint64_t chunk_base = 0;
    size_t chunk_len = 0;
    uint64_t budget = 0;
  };

  void EnqueueReadAhead(const std::shared_ptr<CachedFileEntry>& file, uint64_t chunk_index,
                        uint64_t chunk_base, size_t chunk_len, uint64_t budget) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (chunks_.find(ChunkKey{file->file_id, chunk_index}) != chunks_.end()) {
        return;
      }
    }
    std::lock_guard<std::mutex> ra_lock(readahead_mutex_);
    if (!readahead_started_) {
      readahead_started_ = true;
      readahead_thread_ = std::thread([this]() { ReadAheadLoop(); });
    }
    if (readahead_queue_.size() >= 4u) {
      return;
    }
    for (const auto& j : readahead_queue_) {
      if (j.file->file_id == file->file_id && j.chunk_index == chunk_index) {
        return;
      }
    }
    readahead_queue_.push_back(ReadAheadJob{file, chunk_index, chunk_base, chunk_len, budget});
    readahead_cv_.notify_one();
  }

  void ReadAheadLoop() {
    for (;;) {
      ReadAheadJob job{};
      {
        std::unique_lock<std::mutex> ra_lock(readahead_mutex_);
        readahead_cv_.wait(ra_lock,
                           [&]() { return readahead_stop_ || !readahead_queue_.empty(); });
        if (readahead_stop_) {
          return;
        }
        job = std::move(readahead_queue_.front());
        readahead_queue_.pop_front();
      }
      if (BudgetBytes() == 0) {
        continue;
      }
      (void)GetOrLoadChunk(job.file, job.chunk_index, job.chunk_base, job.chunk_len, false,
                           job.budget);
    }
  }

 public:
  ~ReadCacheState() {
    {
      std::lock_guard<std::mutex> ra_lock(readahead_mutex_);
      readahead_stop_ = true;
      readahead_queue_.clear();
    }
    readahead_cv_.notify_all();
    if (readahead_thread_.joinable()) {
      readahead_thread_.join();
    }
  }

 private:
  std::mutex readahead_mutex_;
  std::condition_variable readahead_cv_;
  std::deque<ReadAheadJob> readahead_queue_;
  std::thread readahead_thread_;
  bool readahead_started_ = false;
  bool readahead_stop_ = false;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::unordered_map<std::string, std::shared_ptr<CachedFileEntry>> files_;
  std::unordered_map<ChunkKey, std::shared_ptr<ChunkEntry>, ChunkKeyHash> chunks_;
  std::list<ChunkKey> lru_;
  uint64_t next_file_id_ = 1;
  uint64_t total_bytes_ = 0;
  uint64_t evictions_ = 0;
  uint64_t stale_invalidations_ = 0;

  std::atomic<uint64_t> file_opens_{0};
  std::atomic<uint64_t> handle_reuses_{0};
  std::atomic<uint64_t> chunk_hits_{0};
  std::atomic<uint64_t> chunk_misses_{0};
  std::atomic<uint64_t> bypassed_files_{0};

  std::atomic<bool> budget_override_enabled_{false};
  std::atomic<uint64_t> budget_override_bytes_{0};
  std::atomic<size_t> chunk_size_override_{HostPathReadCache::kChunkSize};
  std::atomic<size_t> whole_file_threshold_override_{HostPathReadCache::kWholeFileThreshold};
};

ReadCacheState& CacheState() {
  static ReadCacheState state;
  return state;
}

class CachedHostPathFile final : public File {
 public:
  CachedHostPathFile(uint32_t file_access, HostPathEntry* entry,
                     std::shared_ptr<CachedFileEntry> cached)
      : File(file_access, entry), cached_(std::move(cached)) {}

  ~CachedHostPathFile() override {
    if (cached_) {
      CacheState().ReleaseOpenHandle(cached_);
    }
  }

  void Destroy() override { delete this; }

  X_STATUS ReadSync(std::span<uint8_t> buffer, size_t byte_offset,
                    size_t* out_bytes_read) override {
    if (!(file_access_ & (FileAccess::kGenericRead | FileAccess::kFileReadData))) {
      return X_STATUS_ACCESS_DENIED;
    }
    return CacheState().ReadCached(cached_, buffer, byte_offset, out_bytes_read);
  }

  X_STATUS WriteSync(std::span<const uint8_t>, size_t, size_t*) override {
    return X_STATUS_ACCESS_DENIED;
  }

  X_STATUS SetLength(size_t) override { return X_STATUS_ACCESS_DENIED; }

 private:
  std::shared_ptr<CachedFileEntry> cached_;
};

}  // namespace

bool HostPathReadCache::IsEligiblePath(const std::filesystem::path& host_path) {
  const std::string utf8 = rex::path_to_utf8(host_path);
  const std::string lower = ToLowerAscii(utf8);
  const auto parts = rex::string::utf8_split_path(lower);
  if (parts.empty()) {
    return false;
  }
  for (size_t i = 0; i + 1 < parts.size(); ++i) {
    if (IsMutableSaveDirectoryName(parts[i])) {
      return false;
    }
  }
  if (IsMutableSaveFileName(parts.back())) {
    return false;
  }
  return true;
}

bool HostPathReadCache::IsEligibleEntry(const HostPathEntry* entry, uint32_t desired_access) {
  if (!entry || !entry->device()) {
    return false;
  }
  if (entry->attributes() & kFileAttributeDirectory) {
    return false;
  }
  if (!entry->device()->is_read_only()) {
    return false;
  }
  auto* host_device = static_cast<HostPathDevice*>(entry->device());
  if (host_device->allow_share_delete()) {
    return false;
  }
  if (desired_access &
      (FileAccess::kGenericWrite | FileAccess::kFileWriteData | FileAccess::kFileAppendData)) {
    return false;
  }
  if (entry->size() == 0) {
    return false;
  }
  return IsEligiblePath(entry->host_path());
}

uint64_t HostPathReadCache::DetectDefaultBudgetBytes() {
  static const uint64_t kDetected = []() -> uint64_t {
    const uint64_t ram = QueryTotalPhysicalRamBytes();
#if defined(__ANDROID__)
    // Android physical RAM reported by sysconf(_SC_PHYS_PAGES) excludes
    // modem/firmware carveout (~0.6-0.9 GiB), so a 12 GB device reports
    // ~11.1-11.4 GiB and an 8 GB device reports ~7.3-7.6 GiB.
    if (ram >= 11ull * kGiB) {
      return 256ull * kMiB;
    }
    if (ram >= 7ull * kGiB) {
      return 128ull * kMiB;
    }
    if (ram >= 5ull * kGiB) {
      return 64ull * kMiB;
    }
    return 0;
#else
    if (ram >= 96ull * kGiB) {
      return 4096ull * kMiB;
    }
    if (ram >= 48ull * kGiB) {
      return 1536ull * kMiB;
    }
    if (ram >= 24ull * kGiB) {
      return 512ull * kMiB;
    }
    return 0;
#endif
  }();
  return kDetected;
}

uint64_t HostPathReadCache::EffectiveBudgetBytes() {
  return CacheState().BudgetBytes();
}

bool HostPathReadCache::TryOpen(HostPathEntry* entry, uint32_t desired_access, File** out_file,
                                X_STATUS* out_status) {
  auto& state = CacheState();
  const uint64_t budget = state.BudgetBytes();
  if (budget == 0) {
    return false;
  }
  if (!IsEligibleEntry(entry, desired_access)) {
    state.RecordBypassedFile();
    return false;
  }

  auto cached =
      state.GetOrCreateFile(entry->host_path(), entry->size(), entry->write_timestamp(), budget);
  if (!state.AcquireOpenHandle(cached, false)) {
    *out_status = X_STATUS_NO_SUCH_FILE;
    return true;
  }
  *out_file = new CachedHostPathFile(desired_access, entry, std::move(cached));
  *out_status = X_STATUS_SUCCESS;
  return true;
}

HostPathReadCacheStats HostPathReadCache::GetStats() {
  return CacheState().GetStats();
}

void HostPathReadCache::Clear() {
  CacheState().Clear();
}

void HostPathReadCache::SetBudgetBytesOverrideForTesting(bool enabled, uint64_t budget_bytes) {
  CacheState().SetBudgetOverride(enabled, budget_bytes);
}

void HostPathReadCache::SetChunkSizeOverrideForTesting(size_t chunk_size,
                                                       size_t whole_file_threshold) {
  CacheState().SetChunkSizeOverride(chunk_size, whole_file_threshold);
}

}  // namespace rex::filesystem
