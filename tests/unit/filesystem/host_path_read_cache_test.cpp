/**
 * @file        tests/unit/filesystem/host_path_read_cache_test.cpp
 * @brief       Unit tests and negative controls for HostPathReadCache
 */

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <rex/filesystem/devices/host_path_device.h>
#include <rex/filesystem/devices/host_path_entry.h>
#include <rex/filesystem/vfs.h>

#include "filesystem/devices/host_path_read_cache.h"

using rex::X_STATUS;

namespace {

class ScopedTempDir {
 public:
  ScopedTempDir(const char* prefix) {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "-" + std::to_string(nonce));
    std::filesystem::create_directories(path_);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

class ScopedCacheConfig {
 public:
  ScopedCacheConfig(uint64_t budget_bytes, size_t chunk_size, size_t whole_file_threshold) {
    rex::filesystem::HostPathReadCache::Clear();
    rex::filesystem::HostPathReadCache::SetBudgetBytesOverrideForTesting(true, budget_bytes);
    rex::filesystem::HostPathReadCache::SetChunkSizeOverrideForTesting(chunk_size,
                                                                      whole_file_threshold);
  }

  ~ScopedCacheConfig() {
    rex::filesystem::HostPathReadCache::Clear();
    rex::filesystem::HostPathReadCache::SetChunkSizeOverrideForTesting(
        rex::filesystem::HostPathReadCache::kChunkSize,
        rex::filesystem::HostPathReadCache::kWholeFileThreshold);
    rex::filesystem::HostPathReadCache::SetBudgetBytesOverrideForTesting(false, 0);
  }
};

std::vector<uint8_t> MakePattern(size_t size, uint8_t seed) {
  std::vector<uint8_t> data(size);
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<uint8_t>((i * 131u + seed * 17u) & 0xFFu);
  }
  return data;
}

void WriteBytes(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  REQUIRE(out.good());
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  out.close();
  REQUIRE(out.good());
}

std::vector<uint8_t> ReadAll(rex::filesystem::File* file, size_t size) {
  std::vector<uint8_t> out(size);
  size_t read = 0;
  REQUIRE(file->ReadSync(out, 0, &read) == X_STATUS_SUCCESS);
  out.resize(read);
  return out;
}

}  // namespace

TEST_CASE("HostPathReadCache caches whole read-only files and releases OS handle",
          "[filesystem][cache]") {
  CHECK(rex::filesystem::HostPathReadCache::kChunkSize == 256u * 1024u);
  CHECK(rex::filesystem::HostPathReadCache::kWholeFileThreshold == 16u * 1024u * 1024u);
  ScopedTempDir dir("rex-readcache-whole");
  ScopedCacheConfig cfg(1024 * 1024, 4096, 65536);

  const auto expected = MakePattern(10000, 3);
  WriteBytes(dir.path() / "media.bin", expected);

  rex::filesystem::VirtualFileSystem vfs;
  auto device = std::make_unique<rex::filesystem::HostPathDevice>("\\Device\\RO", dir.path(), true);
  REQUIRE(device->Initialize());
  REQUIRE(vfs.RegisterDevice(std::move(device)));
  REQUIRE(vfs.RegisterSymbolicLink("game:", "\\Device\\RO"));

  rex::filesystem::File* file = nullptr;
  rex::filesystem::FileAction action{};
  REQUIRE(vfs.OpenFile(nullptr, "game:\\media.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) == X_STATUS_SUCCESS);
  REQUIRE(file != nullptr);
  CHECK(ReadAll(file, expected.size()) == expected);
  file->Destroy();

  // Second open and partial reads must hit the RAM cache without re-opening.
  REQUIRE(vfs.OpenFile(nullptr, "game:\\media.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) == X_STATUS_SUCCESS);
  std::vector<uint8_t> slice(256);
  size_t read = 0;
  REQUIRE(file->ReadSync(slice, 1234, &read) == X_STATUS_SUCCESS);
  REQUIRE(read == slice.size());
  CHECK(std::memcmp(slice.data(), expected.data() + 1234, slice.size()) == 0);
  file->Destroy();

  const auto stats = rex::filesystem::HostPathReadCache::GetStats();
  CHECK(stats.file_opens == 1);
  CHECK(stats.handle_reuses >= 1);
  CHECK(stats.chunk_misses == 1);
  CHECK(stats.chunk_hits >= 1);
  CHECK(stats.bytes_cached == expected.size());
  CHECK(stats.bypassed_files == 0);

  // Negative check on handle leaks: deleting the cached file must succeed.
  std::error_code ec;
  CHECK(std::filesystem::remove(dir.path() / "media.bin", ec));
  CHECK(!ec);
}

TEST_CASE("HostPathReadCache handles chunked reads across boundaries and LRU eviction",
          "[filesystem][cache]") {
  ScopedTempDir dir("rex-readcache-chunk");
  // Chunk size 4096, whole-file threshold 2048 -> 16 KiB file uses 4 chunks;
  // budget 8192 holds at most 2 chunks so LRU must evict cleanly.
  ScopedCacheConfig cfg(8192, 4096, 2048);

  const auto expected = MakePattern(16384, 7);
  WriteBytes(dir.path() / "archive.bin", expected);

  rex::filesystem::VirtualFileSystem vfs;
  auto device = std::make_unique<rex::filesystem::HostPathDevice>("\\Device\\RO", dir.path(), true);
  REQUIRE(device->Initialize());
  REQUIRE(vfs.RegisterDevice(std::move(device)));
  REQUIRE(vfs.RegisterSymbolicLink("game:", "\\Device\\RO"));

  rex::filesystem::File* file = nullptr;
  rex::filesystem::FileAction action{};
  REQUIRE(vfs.OpenFile(nullptr, "game:\\archive.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) == X_STATUS_SUCCESS);

  // Read spanning chunk 0 -> chunk 1 boundary.
  std::vector<uint8_t> span_buf(2048);
  size_t read = 0;
  REQUIRE(file->ReadSync(span_buf, 3072, &read) == X_STATUS_SUCCESS);
  REQUIRE(read == span_buf.size());
  CHECK(std::memcmp(span_buf.data(), expected.data() + 3072, span_buf.size()) == 0);

  // Read chunk 2 and chunk 3, forcing eviction of chunks 0 and 1.
  REQUIRE(file->ReadSync(span_buf, 8192, &read) == X_STATUS_SUCCESS);
  CHECK(std::memcmp(span_buf.data(), expected.data() + 8192, span_buf.size()) == 0);
  REQUIRE(file->ReadSync(span_buf, 12288, &read) == X_STATUS_SUCCESS);
  CHECK(std::memcmp(span_buf.data(), expected.data() + 12288, span_buf.size()) == 0);

  // Re-reading chunk 0 must still return exact bytes after eviction.
  REQUIRE(file->ReadSync(span_buf, 0, &read) == X_STATUS_SUCCESS);
  CHECK(std::memcmp(span_buf.data(), expected.data(), span_buf.size()) == 0);

  // Past EOF returns X_STATUS_END_OF_FILE.
  CHECK(file->ReadSync(span_buf, expected.size(), &read) == X_STATUS_END_OF_FILE);
  CHECK(read == 0);
  file->Destroy();

  const auto stats = rex::filesystem::HostPathReadCache::GetStats();
  CHECK(stats.bytes_cached <= 8192);
  CHECK(stats.evictions >= 2);
}

TEST_CASE("HostPathReadCache single-flight concurrent reads stay exact", "[filesystem][cache]") {
  ScopedTempDir dir("rex-readcache-mt");
  ScopedCacheConfig cfg(1024 * 1024, 4096, 2048);

  const auto expected = MakePattern(32768, 11);
  WriteBytes(dir.path() / "stream.bin", expected);

  rex::filesystem::VirtualFileSystem vfs;
  auto device = std::make_unique<rex::filesystem::HostPathDevice>("\\Device\\RO", dir.path(), true);
  REQUIRE(device->Initialize());
  REQUIRE(vfs.RegisterDevice(std::move(device)));
  REQUIRE(vfs.RegisterSymbolicLink("game:", "\\Device\\RO"));

  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t]() {
      rex::filesystem::File* file = nullptr;
      rex::filesystem::FileAction action{};
      if (vfs.OpenFile(nullptr, "game:\\stream.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) != X_STATUS_SUCCESS ||
          !file) {
        ok.store(false);
        return;
      }
      std::vector<uint8_t> buf(1024);
      for (int i = 0; i < 64; ++i) {
        const size_t offset = ((size_t(t) * 521u + size_t(i) * 977u) % (expected.size() - buf.size()));
        size_t read = 0;
        if (file->ReadSync(buf, offset, &read) != X_STATUS_SUCCESS || read != buf.size() ||
            std::memcmp(buf.data(), expected.data() + offset, buf.size()) != 0) {
          ok.store(false);
          break;
        }
      }
      file->Destroy();
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  CHECK(ok.load());
  CHECK(rex::filesystem::HostPathReadCache::GetStats().chunk_hits > 0);
}

TEST_CASE("HostPathReadCache invalidates stale entries when size or timestamp changes",
          "[filesystem][cache]") {
  ScopedTempDir dir("rex-readcache-stale");
  ScopedCacheConfig cfg(1024 * 1024, 4096, 65536);

  const auto file_path = dir.path() / "data.bin";
  const auto v1 = MakePattern(4096, 1);
  const auto v2 = MakePattern(8192, 9);
  WriteBytes(file_path, v1);

  rex::filesystem::VirtualFileSystem vfs;
  auto device = std::make_unique<rex::filesystem::HostPathDevice>("\\Device\\RO", dir.path(), true);
  REQUIRE(device->Initialize());
  REQUIRE(vfs.RegisterDevice(std::move(device)));
  REQUIRE(vfs.RegisterSymbolicLink("game:", "\\Device\\RO"));

  rex::filesystem::File* file = nullptr;
  rex::filesystem::FileAction action{};
  REQUIRE(vfs.OpenFile(nullptr, "game:\\data.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) == X_STATUS_SUCCESS);
  CHECK(ReadAll(file, v1.size()) == v1);
  file->Destroy();

  WriteBytes(file_path, v2);
  auto* entry = vfs.ResolvePath("game:\\data.bin");
  REQUIRE(entry != nullptr);
  entry->update();

  REQUIRE(vfs.OpenFile(nullptr, "game:\\data.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) == X_STATUS_SUCCESS);
  CHECK(ReadAll(file, v2.size()) == v2);
  file->Destroy();

  CHECK(rex::filesystem::HostPathReadCache::GetStats().stale_invalidations == 1);
}

TEST_CASE("HostPathReadCache negative controls bypass writable, share-delete, and save paths",
          "[filesystem][cache]") {
  ScopedTempDir dir("rex-readcache-neg");
  ScopedCacheConfig cfg(1024 * 1024, 4096, 65536);

  const auto payload = MakePattern(2048, 5);
  WriteBytes(dir.path() / "rw" / "file.bin", payload);
  WriteBytes(dir.path() / "share" / "file.bin", payload);
  WriteBytes(dir.path() / "ro" / "user" / "settings.bin", payload);
  WriteBytes(dir.path() / "ro" / "ForzaProfile", payload);
  WriteBytes(dir.path() / "ro" / "PlayerDatabase", payload);

  rex::filesystem::VirtualFileSystem vfs;
  auto rw_dev = std::make_unique<rex::filesystem::HostPathDevice>(
      "\\Device\\RW", dir.path() / "rw", false, false);
  auto share_dev = std::make_unique<rex::filesystem::HostPathDevice>(
      "\\Device\\Share", dir.path() / "share", true, true);
  auto ro_dev = std::make_unique<rex::filesystem::HostPathDevice>(
      "\\Device\\RO", dir.path() / "ro", true, false);
  REQUIRE(rw_dev->Initialize());
  REQUIRE(share_dev->Initialize());
  REQUIRE(ro_dev->Initialize());
  REQUIRE(vfs.RegisterDevice(std::move(rw_dev)));
  REQUIRE(vfs.RegisterDevice(std::move(share_dev)));
  REQUIRE(vfs.RegisterDevice(std::move(ro_dev)));
  REQUIRE(vfs.RegisterSymbolicLink("rw:", "\\Device\\RW"));
  REQUIRE(vfs.RegisterSymbolicLink("sh:", "\\Device\\Share"));
  REQUIRE(vfs.RegisterSymbolicLink("ro:", "\\Device\\RO"));

  for (const char* path : {"rw:\\file.bin", "sh:\\file.bin", "ro:\\user\\settings.bin",
                           "ro:\\ForzaProfile", "ro:\\PlayerDatabase"}) {
    rex::filesystem::File* file = nullptr;
    rex::filesystem::FileAction action{};
    REQUIRE(vfs.OpenFile(nullptr, path, rex::filesystem::FileDisposition::kOpen,
                         rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                         &action) == X_STATUS_SUCCESS);
    CHECK(ReadAll(file, payload.size()) == payload);
    file->Destroy();
  }

  const auto stats = rex::filesystem::HostPathReadCache::GetStats();
  CHECK(stats.bytes_cached == 0);
  CHECK(stats.chunk_misses == 0);
  CHECK(stats.chunk_hits == 0);
  CHECK(stats.bypassed_files == 5);
}

TEST_CASE("HostPathReadCache budget zero disables caching completely", "[filesystem][cache]") {
  ScopedTempDir dir("rex-readcache-zero");
  ScopedCacheConfig cfg(0, 4096, 65536);

  const auto payload = MakePattern(4096, 13);
  WriteBytes(dir.path() / "asset.bin", payload);

  rex::filesystem::VirtualFileSystem vfs;
  auto device = std::make_unique<rex::filesystem::HostPathDevice>("\\Device\\RO", dir.path(), true);
  REQUIRE(device->Initialize());
  REQUIRE(vfs.RegisterDevice(std::move(device)));
  REQUIRE(vfs.RegisterSymbolicLink("game:", "\\Device\\RO"));

  rex::filesystem::File* file = nullptr;
  rex::filesystem::FileAction action{};
  REQUIRE(vfs.OpenFile(nullptr, "game:\\asset.bin", rex::filesystem::FileDisposition::kOpen,
                       rex::filesystem::FileAccess::kGenericRead, false, true, &file,
                       &action) == X_STATUS_SUCCESS);
  CHECK(ReadAll(file, payload.size()) == payload);
  file->Destroy();

  const auto stats = rex::filesystem::HostPathReadCache::GetStats();
  CHECK(stats.budget_bytes == 0);
  CHECK(stats.bytes_cached == 0);
  CHECK(stats.file_opens == 0);
}
