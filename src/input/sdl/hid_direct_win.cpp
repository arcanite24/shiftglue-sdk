/**
 * Output reports written straight to a HID device, outside SDL's rumble
 * queue. For the crash path: SDL writes one queued report every 10 ms or so,
 * and a pad busy with rumble can hold a release behind that queue until the
 * process is gone.
 */

#include <rex/input/input.h>
#include <rex/input/sdl/hid_direct.h>
#include <rex/logging.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <hidsdi.h>
#include <setupapi.h>

#include <algorithm>
#include <cstdio>
#include <cwctype>
#include <memory>
#include <string>
#include <vector>

namespace rex::input::sdl {

namespace {

bool ContainsAsciiInsensitive(const std::wstring& haystack, const wchar_t* needle) {
  std::wstring lower = haystack;
  for (wchar_t& ch : lower) {
    ch = static_cast<wchar_t>(std::towlower(ch));
  }
  return lower.find(needle) != std::wstring::npos;
}

std::string HexPacket(const uint8_t* data, size_t n) {
  std::string out;
  out.reserve(n * 3);
  char buf[4];
  for (size_t i = 0; i < n; ++i) {
    if (i) out.push_back(' ');
    std::snprintf(buf, sizeof(buf), "%02X", data[i]);
    out += buf;
  }
  return out;
}

struct HidFuncs {
  HMODULE hid_mod = nullptr;
  HMODULE setup_mod = nullptr;
  void(__stdcall* GetHidGuid)(LPGUID) = nullptr;
  BOOLEAN(__stdcall* GetAttributes)(HANDLE, PHIDD_ATTRIBUTES) = nullptr;
  BOOLEAN(__stdcall* GetPreparsedData)(HANDLE, PHIDP_PREPARSED_DATA*) = nullptr;
  BOOLEAN(__stdcall* FreePreparsedData)(PHIDP_PREPARSED_DATA) = nullptr;
  NTSTATUS(__stdcall* GetCaps)(PHIDP_PREPARSED_DATA, PHIDP_CAPS) = nullptr;
  NTSTATUS(__stdcall* GetUsages)(HIDP_REPORT_TYPE, USAGE, USHORT, PUSAGE, PULONG,
                                 PHIDP_PREPARSED_DATA, PCHAR, ULONG) = nullptr;
  HDEVINFO(WINAPI* GetClassDevsW)(const GUID*, PCWSTR, HWND, DWORD) = nullptr;
  BOOL(WINAPI* EnumDeviceInterfaces)(HDEVINFO, PSP_DEVINFO_DATA, const GUID*, DWORD,
                                     PSP_DEVICE_INTERFACE_DATA) = nullptr;
  BOOL(WINAPI* GetDeviceInterfaceDetailW)(HDEVINFO, PSP_DEVICE_INTERFACE_DATA,
                                          PSP_DEVICE_INTERFACE_DETAIL_DATA_W, DWORD, PDWORD,
                                          PSP_DEVINFO_DATA) = nullptr;
  BOOL(WINAPI* DestroyDeviceInfoList)(HDEVINFO) = nullptr;

  bool Load() {
    if (GetHidGuid) return true;
    hid_mod = LoadLibraryW(L"hid.dll");
    setup_mod = LoadLibraryW(L"setupapi.dll");
    if (!hid_mod || !setup_mod) return false;
    GetHidGuid = reinterpret_cast<decltype(GetHidGuid)>(GetProcAddress(hid_mod, "HidD_GetHidGuid"));
    GetAttributes =
        reinterpret_cast<decltype(GetAttributes)>(GetProcAddress(hid_mod, "HidD_GetAttributes"));
    GetPreparsedData = reinterpret_cast<decltype(GetPreparsedData)>(
        GetProcAddress(hid_mod, "HidD_GetPreparsedData"));
    FreePreparsedData = reinterpret_cast<decltype(FreePreparsedData)>(
        GetProcAddress(hid_mod, "HidD_FreePreparsedData"));
    GetCaps = reinterpret_cast<decltype(GetCaps)>(GetProcAddress(hid_mod, "HidP_GetCaps"));
    GetUsages = reinterpret_cast<decltype(GetUsages)>(GetProcAddress(hid_mod, "HidP_GetUsages"));
    GetClassDevsW = reinterpret_cast<decltype(GetClassDevsW)>(
        GetProcAddress(setup_mod, "SetupDiGetClassDevsW"));
    EnumDeviceInterfaces = reinterpret_cast<decltype(EnumDeviceInterfaces)>(
        GetProcAddress(setup_mod, "SetupDiEnumDeviceInterfaces"));
    GetDeviceInterfaceDetailW = reinterpret_cast<decltype(GetDeviceInterfaceDetailW)>(
        GetProcAddress(setup_mod, "SetupDiGetDeviceInterfaceDetailW"));
    DestroyDeviceInfoList = reinterpret_cast<decltype(DestroyDeviceInfoList)>(
        GetProcAddress(setup_mod, "SetupDiDestroyDeviceInfoList"));
    return GetHidGuid && GetAttributes && GetPreparsedData && FreePreparsedData && GetCaps &&
           GetUsages && GetClassDevsW && EnumDeviceInterfaces && GetDeviceInterfaceDetailW &&
           DestroyDeviceInfoList;
  }
};

HidFuncs& GetHidFuncs() {
  static HidFuncs f;
  f.Load();
  return f;
}

}  // namespace

struct VendorHidExtraReader::Impl {
  struct Endpoint {
    HANDLE handle = INVALID_HANDLE_VALUE;
    HANDLE event = nullptr;
    OVERLAPPED ov = {};
    bool pending = false;
    PHIDP_PREPARSED_DATA preparsed = nullptr;
    HIDP_CAPS caps = {};
    std::vector<uint8_t> buffer;
    std::vector<uint8_t> last_packet;
    uint32_t extra_buttons = 0;
    uint64_t raw_buttons = 0;

    void ArmRead() {
      if (handle == INVALID_HANDLE_VALUE || pending || buffer.empty()) return;
      ResetEvent(event);
      ov = {};
      ov.hEvent = event;
      DWORD read_bytes = 0;
      const BOOL ok = ReadFile(handle, buffer.data(), DWORD(buffer.size()), &read_bytes, &ov);
      if (ok || GetLastError() == ERROR_IO_PENDING) {
        pending = true;
      }
    }

    void Close(const HidFuncs& f) {
      if (handle != INVALID_HANDLE_VALUE) {
        CancelIoEx(handle, &ov);
        CloseHandle(handle);
        handle = INVALID_HANDLE_VALUE;
      }
      if (event) {
        CloseHandle(event);
        event = nullptr;
      }
      if (preparsed && f.FreePreparsedData) {
        f.FreePreparsedData(preparsed);
        preparsed = nullptr;
      }
      pending = false;
    }
  };

  uint16_t vendor_id = 0;
  uint16_t product_id = 0;
  std::vector<Endpoint> endpoints;
};

VendorHidExtraReader::~VendorHidExtraReader() { Close(); }

VendorHidExtraReader::VendorHidExtraReader(VendorHidExtraReader&& other) noexcept
    : impl_(other.impl_) {
  other.impl_ = nullptr;
}

VendorHidExtraReader& VendorHidExtraReader::operator=(VendorHidExtraReader&& other) noexcept {
  if (this != &other) {
    Close();
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

void VendorHidExtraReader::Close() {
  if (!impl_) return;
  const auto& f = GetHidFuncs();
  for (auto& ep : impl_->endpoints) {
    ep.Close(f);
  }
  delete impl_;
  impl_ = nullptr;
}

bool VendorHidExtraReader::Open(uint16_t vendor_id, uint16_t product_id) {
  Close();
  auto& f = GetHidFuncs();
  if (!f.Load() || !vendor_id || !product_id) return false;

  GUID hid_guid = {};
  f.GetHidGuid(&hid_guid);
  HDEVINFO dev_info =
      f.GetClassDevsW(&hid_guid, nullptr, nullptr, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
  if (dev_info == INVALID_HANDLE_VALUE) return false;

  auto impl = std::make_unique<Impl>();
  impl->vendor_id = vendor_id;
  impl->product_id = product_id;

  SP_DEVICE_INTERFACE_DATA iface = {};
  iface.cbSize = sizeof(iface);
  for (DWORD idx = 0; f.EnumDeviceInterfaces(dev_info, nullptr, &hid_guid, idx, &iface); ++idx) {
    DWORD needed = 0;
    f.GetDeviceInterfaceDetailW(dev_info, &iface, nullptr, 0, &needed, nullptr);
    if (!needed) continue;
    std::vector<uint8_t> detail_buf(needed, 0);
    auto* detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W*>(detail_buf.data());
    detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W);
    if (!f.GetDeviceInterfaceDetailW(dev_info, &iface, detail, needed, nullptr, nullptr)) {
      continue;
    }
    const std::wstring path(detail->DevicePath);
    // Skip XInput's IG_xx collection so we only tap sibling MI_01/MI_02 HID interfaces.
    if (ContainsAsciiInsensitive(path, L"ig_")) continue;

    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) continue;

    HIDD_ATTRIBUTES attrs = {};
    attrs.Size = sizeof(attrs);
    if (!f.GetAttributes(h, &attrs) || attrs.VendorID != vendor_id ||
        attrs.ProductID != product_id) {
      CloseHandle(h);
      continue;
    }
    PHIDP_PREPARSED_DATA preparsed = nullptr;
    HIDP_CAPS caps = {};
    if (!f.GetPreparsedData(h, &preparsed) || f.GetCaps(preparsed, &caps) != HIDP_STATUS_SUCCESS ||
        caps.InputReportByteLength == 0) {
      if (preparsed) f.FreePreparsedData(preparsed);
      CloseHandle(h);
      continue;
    }
    Impl::Endpoint ep;
    ep.handle = h;
    ep.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ep.preparsed = preparsed;
    ep.caps = caps;
    ep.buffer.assign(caps.InputReportByteLength, 0);
    ep.ArmRead();
    REXLOG_INFO(
        "VendorHID: opened {:04X}:{:04X} usagePage=0x{:04X} usage=0x{:04X} inLen={}B",
        vendor_id, product_id, caps.UsagePage, caps.Usage, caps.InputReportByteLength);
    impl->endpoints.push_back(std::move(ep));
  }
  f.DestroyDeviceInfoList(dev_info);

  if (impl->endpoints.empty()) return false;
  impl_ = impl.release();
  return true;
}

bool VendorHidExtraReader::Poll(uint32_t& out_extra_buttons, uint64_t& out_raw_buttons,
                                bool log_reports) {
  if (!impl_) return false;
  const auto& f = GetHidFuncs();
  uint32_t extra = 0;
  uint64_t raw = 0;

  for (size_t i = 0; i < impl_->endpoints.size(); ++i) {
    auto& ep = impl_->endpoints[i];
    for (int burst = 0; burst < 16 && ep.pending; ++burst) {
      DWORD bytes = 0;
      if (!GetOverlappedResult(ep.handle, &ep.ov, &bytes, FALSE)) {
        const DWORD err = GetLastError();
        if (err == ERROR_IO_INCOMPLETE) break;
        ep.pending = false;
        break;
      }
      ep.pending = false;
      if (bytes > 0) {
        if (log_reports &&
            (ep.last_packet.size() != bytes ||
             !std::equal(ep.buffer.begin(), ep.buffer.begin() + bytes, ep.last_packet.begin()))) {
          ep.last_packet.assign(ep.buffer.begin(), ep.buffer.begin() + bytes);
          REXLOG_INFO("VendorHID {:04X}:{:04X} ep{} (up=0x{:04X} u=0x{:04X}, {}B): {}",
                      impl_->vendor_id, impl_->product_id, i, ep.caps.UsagePage, ep.caps.Usage,
                      bytes, HexPacket(ep.buffer.data(), bytes));
        }
        USAGE usages[64] = {};
        ULONG usage_count = 64;
        if (f.GetUsages(HidP_Input, 0x09 /* HID_USAGE_PAGE_BUTTON */, 0, usages, &usage_count,
                        ep.preparsed, reinterpret_cast<PCHAR>(ep.buffer.data()),
                        ULONG(bytes)) == HIDP_STATUS_SUCCESS) {
          uint64_t ep_raw = 0;
          uint32_t ep_extra = 0;
          for (ULONG u = 0; u < usage_count; ++u) {
            if (usages[u] >= 1 && usages[u] <= 64) {
              ep_raw |= (uint64_t(1) << (usages[u] - 1));
            }
          }
          // 8BitDo Ultimate 2C Wired (2DC8:310A) vendor HID extra buttons:
          // expose button usages 1/2 (or 15/16) as L4/R4 while preserving raw BTN bits.
          if (impl_->vendor_id == 0x2DC8 && impl_->product_id == 0x310A) {
            if (ep_raw & (uint64_t(1) << 0)) ep_extra |= kPadExtraL4;
            if (ep_raw & (uint64_t(1) << 1)) ep_extra |= kPadExtraR4;
            if (ep_raw & (uint64_t(1) << 14)) ep_extra |= kPadExtraL4;
            if (ep_raw & (uint64_t(1) << 15)) ep_extra |= kPadExtraR4;
          }
          ep.raw_buttons = ep_raw;
          ep.extra_buttons = ep_extra;
        }
      }
      ep.ArmRead();
    }
    extra |= ep.extra_buttons;
    raw |= ep.raw_buttons;
  }

  out_extra_buttons |= extra;
  out_raw_buttons |= raw;
  return true;
}

bool WriteHidOutputReport(const std::string& path, const uint8_t* report, size_t size) {
  if (path.empty() || !report || !size) {
    return false;
  }
  // HID device paths are ASCII.
  const std::wstring wide(path.begin(), path.end());
  HANDLE device = CreateFileW(wide.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_EXISTING, 0, nullptr);
  if (device == INVALID_HANDLE_VALUE) {
    return false;
  }
  // Windows takes writes of the device's longest output report; pad with
  // zeros as hidapi does. hid.dll is loaded on demand, as SDL does.
  size_t length = size;
  if (HMODULE hid = LoadLibraryW(L"hid.dll")) {
    using GetPreparsed = BOOLEAN(__stdcall*)(HANDLE, PHIDP_PREPARSED_DATA*);
    using FreePreparsed = BOOLEAN(__stdcall*)(PHIDP_PREPARSED_DATA);
    using GetCaps = NTSTATUS(__stdcall*)(PHIDP_PREPARSED_DATA, PHIDP_CAPS);
    auto get_preparsed =
        reinterpret_cast<GetPreparsed>(GetProcAddress(hid, "HidD_GetPreparsedData"));
    auto free_preparsed =
        reinterpret_cast<FreePreparsed>(GetProcAddress(hid, "HidD_FreePreparsedData"));
    auto get_caps = reinterpret_cast<GetCaps>(GetProcAddress(hid, "HidP_GetCaps"));
    PHIDP_PREPARSED_DATA preparsed = nullptr;
    if (get_preparsed && free_preparsed && get_caps && get_preparsed(device, &preparsed)) {
      HIDP_CAPS caps = {};
      if (get_caps(preparsed, &caps) == HIDP_STATUS_SUCCESS) {
        length = std::max<size_t>(size, caps.OutputReportByteLength);
      }
      free_preparsed(preparsed);
    }
  }
  std::vector<uint8_t> buffer(length, 0);
  std::copy(report, report + size, buffer.begin());
  DWORD written = 0;
  const bool ok = WriteFile(device, buffer.data(), DWORD(buffer.size()), &written, nullptr) &&
                  written == buffer.size();
  CloseHandle(device);
  return ok;
}

}  // namespace rex::input::sdl
