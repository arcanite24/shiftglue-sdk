#pragma once
/**
 * Shared Lossless.dll discovery and Vulkan feature validation for Lossless
 * Scaling Frame Generation (LSFG 3.1) and Lossless Scaling 1 (LS1) upscaler.
 *
 * Clean-room loader: Lossless.dll is strictly supplied by the player and is
 * never bundled, downloaded, or cached on disk (docs/LEGAL.md).
 */

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

REXCVAR_DECLARE(std::string, present_lsfg_dll);
REXCVAR_DECLARE(bool, present_lsfg_experimental);

namespace rex {
namespace ui {
namespace vulkan {
namespace lossless_detail {

inline std::string GetEnvString(const char* name) {
  const char* value = std::getenv(name);
  return value ? std::string(value) : std::string();
}

#if defined(_WIN32)
inline void AddRegistrySteamRoot(std::vector<std::filesystem::path>& roots, HKEY hive,
                                 const wchar_t* subkey, const wchar_t* value_name) {
  HKEY key = nullptr;
  if (RegOpenKeyExW(hive, subkey, 0, KEY_READ, &key) != ERROR_SUCCESS) {
    return;
  }
  wchar_t buf[MAX_PATH * 2]{};
  DWORD type = 0;
  DWORD size = sizeof(buf) - sizeof(wchar_t);
  if (RegQueryValueExW(key, value_name, nullptr, &type, reinterpret_cast<LPBYTE>(buf), &size) ==
          ERROR_SUCCESS &&
      (type == REG_SZ || type == REG_EXPAND_SZ) && buf[0] != L'\0') {
    roots.emplace_back(std::filesystem::path(buf));
  }
  RegCloseKey(key);
}
#endif

inline std::vector<std::filesystem::path> GetSteamLibraries() {
  namespace fs = std::filesystem;
  std::vector<fs::path> roots;
#if defined(_WIN32)
  AddRegistrySteamRoot(roots, HKEY_CURRENT_USER, L"Software\\Valve\\Steam", L"SteamPath");
  AddRegistrySteamRoot(roots, HKEY_LOCAL_MACHINE, L"SOFTWARE\\WOW6432Node\\Valve\\Steam",
                       L"InstallPath");
  AddRegistrySteamRoot(roots, HKEY_LOCAL_MACHINE, L"SOFTWARE\\Valve\\Steam", L"InstallPath");
  for (const char* variable : {"ProgramFiles(x86)", "ProgramFiles"}) {
    const std::string base = GetEnvString(variable);
    if (!base.empty()) {
      roots.push_back(fs::path(base) / "Steam");
    }
  }
#elif !defined(__ANDROID__)
  const std::string home = GetEnvString("HOME");
  if (!home.empty()) {
    roots.push_back(fs::path(home) / ".local/share/Steam");
    roots.push_back(fs::path(home) / ".steam/steam");
    roots.push_back(fs::path(home) / ".var/app/com.valvesoftware.Steam/.local/share/Steam");
  }
#endif
  std::vector<fs::path> libraries;
  auto add = [&libraries](const fs::path& path) {
    std::error_code error;
    if (!fs::is_directory(path / "steamapps", error)) {
      return;
    }
    fs::path key = fs::weakly_canonical(path, error);
    if (error) {
      key = path;
    }
    if (std::find(libraries.begin(), libraries.end(), key) == libraries.end()) {
      libraries.push_back(key);
    }
  };
  for (const fs::path& root : roots) {
    add(root);
    std::ifstream vdf(root / "steamapps" / "libraryfolders.vdf");
    std::string line;
    while (std::getline(vdf, line)) {
      const size_t key = line.find("\"path\"");
      if (key == std::string::npos) {
        continue;
      }
      const size_t open = line.find('"', key + 6);
      const size_t close = open == std::string::npos ? open : line.find('"', open + 1);
      if (close == std::string::npos) {
        continue;
      }
      std::string value;
      for (size_t i = open + 1; i < close; ++i) {
        if (line[i] == '\\' && i + 1 < close) {
          ++i;
        }
        value.push_back(line[i]);
      }
      add(fs::path(value));
    }
  }
  return libraries;
}

inline std::filesystem::path FindLosslessDll() {
  namespace fs = std::filesystem;
  std::error_code error;
  const std::string configured = REXCVAR_GET(present_lsfg_dll);
  if (!configured.empty()) {
    if (fs::is_regular_file(configured, error)) {
      return fs::path(configured);
    }
    REXLOG_WARN("Lossless: present_lsfg_dll \"{}\" is not a file", configured);
  }
  // Check local state directory (<state>/lsfg/Lossless.dll), used on Android
  // and portable desktop installs after importing via Launcher or Settings.
  const std::string state_root = GetEnvString("PINYON_SHIFT_STATE_ROOT");
  if (!state_root.empty()) {
    const fs::path local_dll = fs::path(state_root) / "lsfg" / "Lossless.dll";
    if (fs::is_regular_file(local_dll, error)) {
      return local_dll;
    }
  }
#if defined(__ANDROID__)
  const std::string drivers_dir = GetEnvString("REX_ANDROID_DRIVERS_DIR");
  if (!drivers_dir.empty()) {
    const fs::path local_dll = fs::path(drivers_dir).parent_path() / "lsfg" / "Lossless.dll";
    if (fs::is_regular_file(local_dll, error)) {
      return local_dll;
    }
  }
#endif
  if (REXCVAR_GET(present_lsfg_experimental)) {
    for (const fs::path& library : GetSteamLibraries()) {
      const fs::path dll = library / "steamapps" / "common" / "Lossless Scaling" / "Lossless.dll";
      if (fs::is_regular_file(dll, error)) {
        return dll;
      }
    }
  }
  return {};
}

inline std::string MissingLsfgFeature(const VulkanDevice& device) {
  const VulkanDevice::Properties& properties = device.properties();
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 3, 0)) {
    return "needs Vulkan 1.3";
  }
  if (!properties.vulkanMemoryModel) {
    return "needs the Vulkan memory model";
  }
  if (!properties.shaderStorageImageReadWithoutFormat ||
      !properties.shaderStorageImageWriteWithoutFormat) {
    return "needs storage images without a format";
  }
  if (!properties.nullDescriptor) {
    return "needs null descriptors";
  }
  return {};
}

inline std::string MissingLs1Feature(const VulkanDevice& device) {
  const VulkanDevice::Properties& properties = device.properties();
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 3, 0)) {
    return "needs Vulkan 1.3";
  }
  if (!properties.vulkanMemoryModel) {
    return "needs the Vulkan memory model";
  }
  if (!properties.shaderStorageImageWriteWithoutFormat) {
    return "needs storage images without a format";
  }
  return {};
}

}  // namespace lossless_detail
}  // namespace vulkan
}  // namespace ui
}  // namespace rex
