/**
 * @file        src/filesystem/devices/host_path_read_cache.h
 * @brief       High-RAM read-only chunked RAM cache and shared handle pool
 *              for HostPathDevice files.
 *
 * Strictly restricted to immutable read-only devices without share-delete and
 * explicit defense-in-depth exclusion of mutable save/profile paths.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include <rex/filesystem/file.h>

namespace rex::filesystem {

class HostPathEntry;

struct HostPathReadCacheStats {
  uint64_t file_opens = 0;
  uint64_t handle_reuses = 0;
  uint64_t chunk_hits = 0;
  uint64_t chunk_misses = 0;
  uint64_t evictions = 0;
  uint64_t stale_invalidations = 0;
  uint64_t bytes_cached = 0;
  uint64_t budget_bytes = 0;
  uint64_t bypassed_files = 0;
};

class HostPathReadCache {
 public:
#if defined(__ANDROID__)
  static constexpr size_t kChunkSize = 512u * 1024u;
#else
  static constexpr size_t kChunkSize = 256u * 1024u;
#endif
  static constexpr size_t kWholeFileThreshold = 16u * 1024u * 1024u;

  static bool IsEligiblePath(const std::filesystem::path& host_path);
  static bool IsEligibleEntry(const HostPathEntry* entry, uint32_t desired_access);

  // Attempts to open a read-only HostPathEntry through the RAM cache.
  // Returns true if handled (with *out_file populated on X_STATUS_SUCCESS).
  // Returns false if caching is disabled or the entry is ineligible; caller
  // should fall back to standard uncached HostPathFile opening.
  static bool TryOpen(HostPathEntry* entry, uint32_t desired_access, File** out_file,
                      X_STATUS* out_status);

  static uint64_t DetectDefaultBudgetBytes();
  static uint64_t EffectiveBudgetBytes();
  static HostPathReadCacheStats GetStats();
  static void Clear();
  static void SetBudgetBytesOverrideForTesting(bool enabled, uint64_t budget_bytes);
  static void SetChunkSizeOverrideForTesting(size_t chunk_size, size_t whole_file_threshold);
};

}  // namespace rex::filesystem
