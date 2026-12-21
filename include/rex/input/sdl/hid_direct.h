#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rex::input::sdl {

/// Writes one output report (report id first) to the HID device at `path`
/// through its own handle, bypassing SDL's rumble queue. False on failure.
/// Windows only (hid_direct_win.cpp); callers guard it with _WIN32.
bool WriteHidOutputReport(const std::string& path, const uint8_t* report, size_t size);

/// Non-blocking overlapped reader for sibling HID collections (e.g. MI_01/MI_02
/// on 8BitDo Ultimate 2C Wired 2DC8:310A) that carry extra buttons like L4/R4
/// while the main interface runs in XInput mode.
class VendorHidExtraReader {
 public:
  VendorHidExtraReader() = default;
  ~VendorHidExtraReader();
  VendorHidExtraReader(const VendorHidExtraReader&) = delete;
  VendorHidExtraReader& operator=(const VendorHidExtraReader&) = delete;
  VendorHidExtraReader(VendorHidExtraReader&& other) noexcept;
  VendorHidExtraReader& operator=(VendorHidExtraReader&& other) noexcept;

  bool Open(uint16_t vendor_id, uint16_t product_id);
  void Close();
  bool Poll(uint32_t& out_extra_buttons, uint64_t& out_raw_buttons, bool log_reports);
  bool is_open() const { return impl_ != nullptr; }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace rex::input::sdl
