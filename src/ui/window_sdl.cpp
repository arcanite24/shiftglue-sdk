/**
 * @file        ui/window_sdl.cpp
 * @brief       SDL3 implementation of the Window abstraction
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     Derived from Xenia's window_win.cc (Ben Vanik, 2020).
 */

#include <rex/ui/window_sdl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#define UTF_CPP_CPLUSPLUS 201703L  // -fno-char8_t
#include <utf8.h>

#include <rex/cvar.h>
#include <rex/graphics/video_mode_util.h>
#include <rex/logging.h>
#include <rex/platform.h>
#include <rex/ui/flags.h>
#include <rex/ui/sdl_virtual_key.h>

#if REX_PLATFORM_WIN32
#include <rex/ui/surface_win.h>
#elif REX_PLATFORM_MAC
#include <CoreFoundation/CoreFoundation.h>
#include <SDL3/SDL_metal.h>

#include <rex/ui/surface_mac.h>
#elif REX_PLATFORM_ANDROID
#include <rex/ui/surface_android.h>
#else
#include <X11/Xlib-xcb.h>
#include <rex/ui/surface_gnulinux.h>
#endif

// A full-screen window on a 5K or 6K display, or on a 4K one in a scaled
// HiDPI mode, has 15 to 20 million backing pixels: presenting into them cost
// an M4 Pro 3 ms of GPU a frame and halved its 120 fps at 1x (6016x3384 on a
// 4K TV "looks like 3008x1692"). The game draws 1280x720 to 3840x2160, so the
// automatic cap keeps a drawable no larger than 4K and the system scales it.
// macOS only.
REXCVAR_DEFINE_DOUBLE(window_max_pixel_density, 0.0, "UI/Window",
                      "Most drawable pixels per window point on a high-density (Retina) "
                      "display; the system scales the picture up to the window. 0 uses the "
                      "display's density up to 3840x2160 pixels; 4 always uses all of it (macOS)")
    .range(0.0, 4.0)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::ui {

namespace {

// Drawable pixels per window point, at most the display's own density.
float RenderDensity(SDL_Window* window, int points_width, int points_height) {
  float density = window ? SDL_GetWindowPixelDensity(window) : 1.0f;
  if (density <= 1.0f) {
    return 1.0f;
  }
#if REX_PLATFORM_MAC
  constexpr double kAutoMaxRenderPixels = 3840.0 * 2160.0;
  double cap = REXCVAR_GET(window_max_pixel_density);
  if (cap < 1.0 && points_width > 0 && points_height > 0) {
    cap = std::max(
        1.0, std::sqrt(kAutoMaxRenderPixels / (double(points_width) * double(points_height))));
  }
  return cap >= 1.0 ? std::min(density, float(cap)) : density;
#else
  // Only the Metal surface sizes its drawable from the capped size.
  (void)points_width;
  (void)points_height;
  return density;
#endif
}

}  // namespace

float GetSdlWindowRenderDensity(SDL_Window* window) {
  int points_width = 0;
  int points_height = 0;
  if (window) {
    SDL_GetWindowSize(window, &points_width, &points_height);
  }
  return RenderDensity(window, points_width, points_height);
}

bool GetSdlWindowSizeInRenderPixels(SDL_Window* window, int* width, int* height) {
  if (!SDL_GetWindowSizeInPixels(window, width, height)) {
    return false;
  }
  int points_width = 0;
  int points_height = 0;
  if (!SDL_GetWindowSize(window, &points_width, &points_height) || points_width <= 0 ||
      points_height <= 0) {
    return true;
  }
  const float density = RenderDensity(window, points_width, points_height);
  if (density >= SDL_GetWindowPixelDensity(window)) {
    return true;
  }
  *width = std::max(1, int(std::lround(points_width * density)));
  *height = std::max(1, int(std::lround(points_height * density)));
  return true;
}

namespace {

uint32_t ResolveWindowWidth(uint32_t requested_width) {
  if (REXCVAR_GET(window_width) > 0) {
    return uint32_t(REXCVAR_GET(window_width));
  }
  if (!rex::cvar::HasNonDefaultValue("window_width")) {
    if (rex::cvar::HasNonDefaultValue("video_mode_width") && REXCVAR_GET(video_mode_width) > 0) {
      return uint32_t(std::clamp(REXCVAR_GET(video_mode_width), 1, 8192));
    }
    int32_t preset_width = 0;
    int32_t preset_height = 0;
    if (rex::graphics::video_mode_util::TryGetResolutionPresetFromCVar(preset_width,
                                                                       preset_height)) {
      return uint32_t(std::clamp(preset_width, 1, 8192));
    }
  }
  return requested_width;
}

uint32_t ResolveWindowHeight(uint32_t requested_height) {
  if (REXCVAR_GET(window_height) > 0) {
    return uint32_t(REXCVAR_GET(window_height));
  }
  if (!rex::cvar::HasNonDefaultValue("window_height")) {
    if (rex::cvar::HasNonDefaultValue("video_mode_height") && REXCVAR_GET(video_mode_height) > 0) {
      return uint32_t(std::clamp(REXCVAR_GET(video_mode_height), 1, 8192));
    }
    int32_t preset_width = 0;
    int32_t preset_height = 0;
    if (rex::graphics::video_mode_util::TryGetResolutionPresetFromCVar(preset_width,
                                                                       preset_height)) {
      return uint32_t(std::clamp(preset_height, 1, 8192));
    }
  }
  return requested_height;
}

// SDL timer callback (runs on SDL's timer thread): defer the actual hide to
// the UI thread. The deferred function only touches the global SDL cursor and
// the window's nonvirtual cursor-visibility getter; the window owns the timer
// and removes it before destroying the SDL window.
Uint32 CursorAutoHideTimerCallback(void* userdata, SDL_TimerID timer_id, Uint32 interval) {
  (void)timer_id;
  (void)interval;
  auto* window = static_cast<WindowSDL*>(userdata);
  window->app_context().CallInUIThreadDeferred([window] {
    if (window->GetCursorVisibility() == Window::CursorVisibility::kAutoHidden) {
      SDL_HideCursor();
    }
  });
  return 0;  // One-shot.
}

MouseEvent::Button TranslateSDLMouseButton(Uint8 button) {
  switch (button) {
    case SDL_BUTTON_LEFT:
      return MouseEvent::Button::kLeft;
    case SDL_BUTTON_RIGHT:
      return MouseEvent::Button::kRight;
    case SDL_BUTTON_MIDDLE:
      return MouseEvent::Button::kMiddle;
    case SDL_BUTTON_X1:
      return MouseEvent::Button::kX1;
    case SDL_BUTTON_X2:
      return MouseEvent::Button::kX2;
    default:
      return MouseEvent::Button::kNone;
  }
}

}  // namespace

std::unique_ptr<Window> Window::Create(WindowedAppContext& app_context,
                                       const std::string_view title, uint32_t desired_logical_width,
                                       uint32_t desired_logical_height) {
  return std::make_unique<WindowSDL>(app_context, title, ResolveWindowWidth(desired_logical_width),
                                     ResolveWindowHeight(desired_logical_height),
                                     desired_logical_width, desired_logical_height);
}

WindowSDL::WindowSDL(WindowedAppContext& app_context, const std::string_view title,
                     uint32_t desired_logical_width, uint32_t desired_logical_height,
                     uint32_t default_logical_width, uint32_t default_logical_height)
    : Window(app_context, title, desired_logical_width, desired_logical_height),
      default_logical_width_(default_logical_width),
      default_logical_height_(default_logical_height) {}

WindowSDL::~WindowSDL() {
  EnterDestructor();
  DestroySDLWindow();
}

bool WindowSDL::OpenImpl() {
  // SDL window coordinates are physical pixels on Windows and X11. Cocoa
  // uses logical points and applies the backing scale itself.
  SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN;
#if REX_PLATFORM_ANDROID
  flags |= SDL_WINDOW_FULLSCREEN;
#endif
#if REX_PLATFORM_MAC
  int initial_width = int(GetDesiredLogicalWidth());
  int initial_height = int(GetDesiredLogicalHeight());
#else
  int initial_width = int(SizeToPhysical(GetDesiredLogicalWidth()));
  int initial_height = int(SizeToPhysical(GetDesiredLogicalHeight()));
#endif
  sdl_window_ = SDL_CreateWindow(GetTitle().c_str(), initial_width, initial_height, flags);
  if (!sdl_window_) {
    REXLOG_ERROR("SDL_CreateWindow failed: {}", SDL_GetError());
    return false;
  }
  sdl_window_id_ = SDL_GetWindowID(sdl_window_);
  sdl_app_context().RegisterWindow(sdl_window_id_, this);

  // Center on the requested display before fullscreen so SDL resolves
  // fullscreen against it.
  MoveToConfiguredMonitor();

  if (IsFullscreen()) {
    ApplyNewFullscreen();
  }
#if REX_PLATFORM_MAC
  CFPreferencesSetAppValue(CFSTR("ApplePressAndHoldEnabled"), kCFBooleanFalse,
                           kCFPreferencesCurrentApplication);
  CFPreferencesAppSynchronize(kCFPreferencesCurrentApplication);
#endif
  // SDL3 requires explicit opt in for text input events. Reapplied from the
  // desired state so a reopened window comes back with the state it had.
  ApplyTextInputActiveNow();
  ApplyCursorVisibilityNow();
  const char* hidden = std::getenv("REX_WINDOW_HIDDEN");
  if (!hidden || std::strcmp(hidden, "1") != 0) {
    SDL_ShowWindow(sdl_window_);
  }

  // Actualize state for the common Window code. Listener dispatch is handled
  // by Window::Open after OpenImpl returns; these only record initial state.
  int pixel_width = 0;
  int pixel_height = 0;
  GetSdlWindowSizeInRenderPixels(sdl_window_, &pixel_width, &pixel_height);
  WindowDestructionReceiver destruction_receiver(this);
  OnActualSizeUpdate(uint32_t(pixel_width), uint32_t(pixel_height), destruction_receiver);
  if (destruction_receiver.IsWindowDestroyed()) {
    return true;
  }
  if (SDL_GetWindowFlags(sdl_window_) & SDL_WINDOW_INPUT_FOCUS) {
    OnFocusUpdate(true, destruction_receiver);
  }
  return true;
}

void WindowSDL::RequestCloseImpl() {
  PerformClose();
}

void WindowSDL::PerformClose() {
  WindowDestructionReceiver destruction_receiver(this);
  OnBeforeClose(destruction_receiver);
  if (destruction_receiver.IsWindowDestroyed()) {
    return;
  }
  DestroySDLWindow();
  OnAfterClose();
}

void WindowSDL::DestroySDLWindow() {
  if (cursor_hide_timer_) {
    SDL_RemoveTimer(cursor_hide_timer_);
    cursor_hide_timer_ = 0;
  }
  if (sdl_window_) {
    sdl_app_context().UnregisterWindow(sdl_window_id_);
    SDL_DestroyWindow(sdl_window_);
    sdl_window_ = nullptr;
    sdl_window_id_ = 0;
  }
}

Window::SafeAreaInsets WindowSDL::GetSafeAreaInsets() const {
  SafeAreaInsets insets;
  SDL_Rect safe;
  int width = 0, height = 0, pixel_width = 0, pixel_height = 0;
  if (!sdl_window_ || !SDL_GetWindowSafeArea(sdl_window_, &safe) ||
      !SDL_GetWindowSize(sdl_window_, &width, &height) ||
      !GetSdlWindowSizeInRenderPixels(sdl_window_, &pixel_width, &pixel_height) ||
      width <= 0 || height <= 0) {
    return insets;
  }
  // The safe area is in window coordinates; the insets are pixels.
  const auto scale = [](int value, int pixels, int points) {
    return uint32_t(std::max(0, value) * int64_t(pixels) / points);
  };
  insets.left = scale(safe.x, pixel_width, width);
  insets.top = scale(safe.y, pixel_height, height);
  insets.right = scale(width - safe.x - safe.w, pixel_width, width);
  insets.bottom = scale(height - safe.y - safe.h, pixel_height, height);
  return insets;
}

void* WindowSDL::GetNativeWindowHandle() const {
#if REX_PLATFORM_WIN32
  if (!sdl_window_) {
    return nullptr;
  }
  return SDL_GetPointerProperty(SDL_GetWindowProperties(sdl_window_),
                                SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
#else
  return nullptr;
#endif
}

bool WindowSDL::SetRelativeMouseMode(bool enable) {
  if (!sdl_window_) {
    return false;
  }
  if (!SDL_SetWindowRelativeMouseMode(sdl_window_, enable)) {
    REXLOG_WARN("SDL_SetWindowRelativeMouseMode({}) failed: {}", enable, SDL_GetError());
    return false;
  }
  return enable;
}

bool WindowSDL::WarpMouseToCenter(int32_t& x_out, int32_t& y_out) {
  if (!sdl_window_) {
    return false;
  }
  int width = 0;
  int height = 0;
  SDL_GetWindowSize(sdl_window_, &width, &height);
  if (width <= 0 || height <= 0) {
    return false;
  }
  float center_x = float(width) * 0.5f;
  float center_y = float(height) * 0.5f;
  SDL_WarpMouseInWindow(sdl_window_, center_x, center_y);
  // The warp reports nothing back and compositors may drop it, so confirm.
  float actual_x = 0.0f;
  float actual_y = 0.0f;
  SDL_GetMouseState(&actual_x, &actual_y);
  if (std::fabs(actual_x - center_x) > 1.0f || std::fabs(actual_y - center_y) > 1.0f) {
    return false;
  }
  float density = GetPixelDensity();
  x_out = int32_t(center_x * density);
  y_out = int32_t(center_y * density);
  return true;
}

float WindowSDL::GetPixelDensity() const {
  return GetSdlWindowRenderDensity(sdl_window_);
}

uint32_t WindowSDL::GetLatestDpiImpl() const {
  float scale = sdl_window_ ? SDL_GetWindowDisplayScale(sdl_window_)
                            : SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay());
  if (scale <= 0.0f) {
    return GetMediumDpi();
  }
  return uint32_t(scale * float(GetMediumDpi()) + 0.5f);
}

void WindowSDL::MoveToConfiguredMonitor() {
  // 1-based enumeration order; 0 = system default.
  const int32_t monitor_index = REXCVAR_GET(monitor);
  if (monitor_index <= 0) {
    return;
  }
  int display_count = 0;
  SDL_DisplayID* displays = SDL_GetDisplays(&display_count);
  if (!displays) {
    return;
  }
  if (monitor_index <= display_count) {
    SDL_DisplayID display = displays[monitor_index - 1];
    SDL_SetWindowPosition(sdl_window_, SDL_WINDOWPOS_CENTERED_DISPLAY(display),
                          SDL_WINDOWPOS_CENTERED_DISPLAY(display));
  } else {
    REXLOG_WARN("monitor cvar is {} but only {} display(s) present; using default",
                monitor_index, display_count);
  }
  SDL_free(displays);
}

void WindowSDL::ApplyConfiguredSizeAndMonitor() {
  if (!sdl_window_) {
    return;
  }
  const std::string mode = REXCVAR_GET(display_mode);
  const bool want_fullscreen = (mode == "borderless" || mode == "fullscreen");
  // A fullscreen window keeps this as its windowed size.
#if REX_PLATFORM_MAC
  SDL_SetWindowSize(sdl_window_, int(ResolveWindowWidth(default_logical_width_)),
                    int(ResolveWindowHeight(default_logical_height_)));
#else
  SDL_SetWindowSize(sdl_window_, int(SizeToPhysical(ResolveWindowWidth(default_logical_width_))),
                    int(SizeToPhysical(ResolveWindowHeight(default_logical_height_))));
#endif
  if (REXCVAR_GET(monitor) > 0) {
    if (IsFullscreen()) {
      SDL_SetWindowFullscreen(sdl_window_, false);
    }
    MoveToConfiguredMonitor();
  } else if (!want_fullscreen) {
    const SDL_DisplayID display = SDL_GetDisplayForWindow(sdl_window_);
    SDL_SetWindowPosition(sdl_window_, SDL_WINDOWPOS_CENTERED_DISPLAY(display),
                          SDL_WINDOWPOS_CENTERED_DISPLAY(display));
  }
  SetFullscreen(want_fullscreen);
  if (want_fullscreen) {
    ApplyNewFullscreen();
  }
}

std::vector<Window::DisplayMonitorInfo> WindowSDL::EnumerateDisplays() const {
  std::vector<DisplayMonitorInfo> out;
  int display_count = 0;
  SDL_DisplayID* displays = SDL_GetDisplays(&display_count);
  if (!displays || display_count <= 0) {
    if (displays) SDL_free(displays);
    return out;
  }
  const SDL_DisplayID primary = SDL_GetPrimaryDisplay();
  out.reserve(size_t(display_count));
  for (int i = 0; i < display_count; ++i) {
    const SDL_DisplayID id = displays[i];
    DisplayMonitorInfo info;
    info.index = uint32_t(i + 1);
    const char* raw_name = SDL_GetDisplayName(id);
    info.name = raw_name && *raw_name ? std::string(raw_name)
                                      : ("Display " + std::to_string(i + 1));
    info.is_primary = (id == primary);
    if (const SDL_DisplayMode* desk = SDL_GetDesktopDisplayMode(id)) {
      info.desktop_width = uint32_t(std::max(0, desk->w));
      info.desktop_height = uint32_t(std::max(0, desk->h));
      info.desktop_refresh_hz = desk->refresh_rate;
    }
    int mode_count = 0;
    if (SDL_DisplayMode** modes = SDL_GetFullscreenDisplayModes(id, &mode_count)) {
      for (int m = 0; m < mode_count; ++m) {
        if (!modes[m] || modes[m]->w <= 0 || modes[m]->h <= 0) continue;
        DisplayModeInfo dm;
        dm.width = uint32_t(modes[m]->w);
        dm.height = uint32_t(modes[m]->h);
        dm.refresh_hz = modes[m]->refresh_rate;
        const bool dup = std::any_of(info.modes.begin(), info.modes.end(), [&](const DisplayModeInfo& e) {
          return e.width == dm.width && e.height == dm.height &&
                 std::fabs(e.refresh_hz - dm.refresh_hz) < 0.5f;
        });
        if (!dup) info.modes.push_back(dm);
      }
      SDL_free(modes);
    }
    out.push_back(std::move(info));
  }
  SDL_free(displays);
  return out;
}

Window::DisplayMonitorInfo WindowSDL::GetCurrentDisplayInfo() const {
  const auto all = EnumerateDisplays();
  if (all.empty()) return {};
  SDL_DisplayID active = sdl_window_ ? SDL_GetDisplayForWindow(sdl_window_) : SDL_GetPrimaryDisplay();
  int display_count = 0;
  SDL_DisplayID* displays = SDL_GetDisplays(&display_count);
  size_t found = 0;
  if (displays) {
    for (int i = 0; i < display_count && size_t(i) < all.size(); ++i) {
      if (displays[i] == active) {
        found = size_t(i);
        break;
      }
    }
    SDL_free(displays);
  }
  return all[found];
}

void WindowSDL::ApplyNewFullscreen() {
  if (!sdl_window_) {
    return;
  }
  if (!IsFullscreen()) {
    SDL_SetWindowFullscreenMode(sdl_window_, nullptr);
    SDL_SetWindowFullscreen(sdl_window_, false);
    return;
  }
  const std::string mode = REXCVAR_GET(display_mode);
  if (mode == "fullscreen") {
    const SDL_DisplayID display = SDL_GetDisplayForWindow(sdl_window_);
    int req_w = REXCVAR_GET(window_width);
    int req_h = REXCVAR_GET(window_height);
    if (req_w <= 0 || req_h <= 0) {
      if (const SDL_DisplayMode* desk = SDL_GetDesktopDisplayMode(display)) {
        req_w = desk->w;
        req_h = desk->h;
      }
    }
    const float req_hz = float(REXCVAR_GET(host_display_refresh_rate));
    SDL_DisplayMode closest = {};
    if (req_w > 0 && req_h > 0 &&
        SDL_GetClosestFullscreenDisplayMode(display, req_w, req_h, req_hz, true, &closest)) {
      if (!SDL_SetWindowFullscreenMode(sdl_window_, &closest)) {
        REXLOG_WARN("Exclusive fullscreen {}x{}@{:.1f}Hz failed ({}); falling back to borderless",
                    closest.w, closest.h, closest.refresh_rate, SDL_GetError());
        SDL_SetWindowFullscreenMode(sdl_window_, nullptr);
      }
    } else {
      SDL_SetWindowFullscreenMode(sdl_window_, nullptr);
    }
  } else {
    // Borderless desktop fullscreen (NULL display mode).
    SDL_SetWindowFullscreenMode(sdl_window_, nullptr);
  }
  SDL_SetWindowFullscreen(sdl_window_, true);
}

void WindowSDL::ApplyNewTitle() {
  if (!sdl_window_) {
    return;
  }
  SDL_SetWindowTitle(sdl_window_, GetTitle().c_str());
}

void WindowSDL::ApplyNewMouseCapture() {
  SDL_CaptureMouse(true);
}

void WindowSDL::ApplyNewMouseRelease() {
  SDL_CaptureMouse(false);
}

void WindowSDL::ApplyNewTextInputActive() {
  ApplyTextInputActiveNow();
}

void WindowSDL::ApplyTextInputActiveNow() {
  if (!sdl_window_) {
    return;
  }
  if (IsTextInputActive()) {
    SDL_StartTextInput(sdl_window_);
  } else {
    SDL_StopTextInput(sdl_window_);
  }
}

void WindowSDL::ApplyNewCursorVisibility(CursorVisibility old_cursor_visibility) {
  (void)old_cursor_visibility;
  ApplyCursorVisibilityNow();
}

void WindowSDL::ApplyCursorVisibilityNow() {
  switch (GetCursorVisibility()) {
    case CursorVisibility::kVisible:
      if (cursor_hide_timer_) {
        SDL_RemoveTimer(cursor_hide_timer_);
        cursor_hide_timer_ = 0;
      }
      SDL_ShowCursor();
      break;
    case CursorVisibility::kHidden:
      if (cursor_hide_timer_) {
        SDL_RemoveTimer(cursor_hide_timer_);
        cursor_hide_timer_ = 0;
      }
      SDL_HideCursor();
      break;
    case CursorVisibility::kAutoHidden:
      // Hide immediately (see the contract in window.h: switching to
      // kAutoHidden hides instantly, e.g. when entering fullscreen); the
      // mouse-motion handler reveals the cursor and re-arms the timer.
      SDL_HideCursor();
      break;
  }
}

void WindowSDL::RearmCursorAutoHideTimer() {
  if (cursor_hide_timer_) {
    SDL_RemoveTimer(cursor_hide_timer_);
  }
  cursor_hide_timer_ = SDL_AddTimer(GetCursorAutoHideDelayMs(), CursorAutoHideTimerCallback, this);
}

void WindowSDL::FocusImpl() {
  if (!sdl_window_) {
    return;
  }
  SDL_RaiseWindow(sdl_window_);
}

void WindowSDL::HandleAppBackground(bool background) {
  if (!sdl_window_) {
    return;
  }
  // Disconnect the presenter before the native window goes away; attach to
  // the new one (CreateSurfaceImpl reads it from SDL) on the way back.
  OnSurfaceChanged(!background);
}

std::unique_ptr<Surface> WindowSDL::CreateSurfaceImpl(Surface::TypeFlags allowed_types) {
  if (!sdl_window_) {
    return nullptr;
  }
#if REX_PLATFORM_WIN32
  SDL_PropertiesID props = SDL_GetWindowProperties(sdl_window_);
  if (allowed_types & Surface::kTypeFlag_Win32Hwnd) {
    HWND hwnd = static_cast<HWND>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    HINSTANCE hinstance = static_cast<HINSTANCE>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_INSTANCE_POINTER, nullptr));
    if (hwnd) {
      return std::make_unique<Win32HwndSurface>(hinstance, hwnd);
    }
  }
#elif REX_PLATFORM_MAC
  if (allowed_types & Surface::kTypeFlag_CAMetalLayer) {
    SDL_MetalView metal_view = SDL_Metal_CreateView(sdl_window_);
    if (metal_view) {
      void* layer = SDL_Metal_GetLayer(metal_view);
      if (layer) {
        return std::make_unique<CAMetalLayerSurface>(sdl_window_, metal_view, layer);
      }
      SDL_Metal_DestroyView(metal_view);
    }
  }
#elif REX_PLATFORM_ANDROID
  SDL_PropertiesID props = SDL_GetWindowProperties(sdl_window_);
  if (allowed_types & Surface::kTypeFlag_AndroidNativeWindow) {
    auto* native_window = static_cast<ANativeWindow*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr));
    if (native_window) {
      return std::make_unique<AndroidNativeWindowSurface>(native_window);
    }
  }
#else
  SDL_PropertiesID props = SDL_GetWindowProperties(sdl_window_);
  if (allowed_types & Surface::kTypeFlag_WaylandSurface) {
    auto* wl_display_ptr = static_cast<struct wl_display*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr));
    auto* wl_surface_ptr = static_cast<struct wl_surface*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr));
    if (wl_display_ptr && wl_surface_ptr) {
      return std::make_unique<WaylandSurface>(wl_display_ptr, wl_surface_ptr, sdl_window_);
    }
  }
  if (allowed_types & Surface::kTypeFlag_XcbWindow) {
    auto* display = static_cast<Display*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr));
    auto x11_window = static_cast<xcb_window_t>(
        SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
    if (display && x11_window) {
      return std::make_unique<XcbWindowSurface>(XGetXCBConnection(display), x11_window);
    }
  }
#endif
  return nullptr;
}

void WindowSDL::RequestPaintImpl() {
  // Coalesce: at most one queued paint event at a time. Callable from non-UI
  // threads; SDL_PushEvent is thread-safe. If a previously pushed paint event
  // was lost or dropped for >= 250 ms without HandlePaintEvent clearing
  // paint_pending_, re-push so presentation can never permanently wedge.
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  if (paint_pending_.exchange(true, std::memory_order_acq_rel)) {
    const int64_t since_ns = paint_pending_since_ns_.load(std::memory_order_relaxed);
    if (since_ns > 0 && now_ns - since_ns < INT64_C(250000000)) {
      return;
    }
    REXLOG_WARN("WindowSDL: paint_pending_ stale for {:.1f} ms; re-pushing paint event",
                double(now_ns - since_ns) / 1e6);
  }
  paint_pending_since_ns_.store(now_ns, std::memory_order_relaxed);
  SDL_Event event{};
  event.type = sdl_app_context().paint_event_type();
  event.user.windowID = sdl_window_id_;
  if (!SDL_PushEvent(&event)) {
    paint_pending_.store(false, std::memory_order_release);
    REXLOG_WARN("WindowSDL: SDL_PushEvent(paint) failed: {}", SDL_GetError());
  }
}

void WindowSDL::HandlePaintEvent() {
  paint_pending_.store(false, std::memory_order_release);
  paint_pending_since_ns_.store(0, std::memory_order_relaxed);
  OnPaint();
}

void WindowSDL::HandleWindowEvent(SDL_Event& event) {
  WindowDestructionReceiver destruction_receiver(this);
  switch (event.type) {
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: {
      int pixel_width = event.window.data1;
      int pixel_height = event.window.data2;
      GetSdlWindowSizeInRenderPixels(sdl_window_, &pixel_width, &pixel_height);
      OnActualSizeUpdate(uint32_t(pixel_width), uint32_t(pixel_height), destruction_receiver);
      break;
    }
    case SDL_EVENT_WINDOW_RESIZED: {
      // Track the user-driven size as the desired size for the normal state
      // only (mirrors the Win32 WM_SIZE handling).
      SDL_WindowFlags flags = SDL_GetWindowFlags(sdl_window_);
      if (!(flags & (SDL_WINDOW_MAXIMIZED | SDL_WINDOW_FULLSCREEN | SDL_WINDOW_MINIMIZED))) {
#if REX_PLATFORM_MAC
        // Cocoa reports the client size in logical points. Converting it from
        // the backing DPI a second time would halve the desired size on Retina
        // displays.
        OnDesiredLogicalSizeUpdate(uint32_t(event.window.data1), uint32_t(event.window.data2));
#else
        OnDesiredLogicalSizeUpdate(SizeToLogical(uint32_t(event.window.data1)),
                                   SizeToLogical(uint32_t(event.window.data2)));
#endif
      }
      break;
    }
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: {
      UISetupEvent e(this);
      OnDpiChanged(e, destruction_receiver);
      break;
    }
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED: {
      MonitorUpdateEvent e(this, true);
      OnMonitorUpdate(e);
      break;
    }
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
      OnFocusUpdate(true, destruction_receiver);
      break;
    case SDL_EVENT_WINDOW_FOCUS_LOST:
      OnFocusUpdate(false, destruction_receiver);
      break;
    case SDL_EVENT_WINDOW_EXPOSED:
      // The platform cannot retain the previous image; force the paint.
      OnPaint(true);
      break;
    case SDL_EVENT_WINDOW_MINIMIZED:
      OnMinimized(destruction_receiver);
      break;
    case SDL_EVENT_WINDOW_RESTORED:
      OnRestored(destruction_receiver);
      break;
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
      // SDL destroys nothing on its own; this is the veto point.
      if (SendCloseRequestToListeners(destruction_receiver)) {
        if (!destruction_receiver.IsWindowDestroyed()) {
          PerformClose();
        }
      }
      break;
    default:
      break;
  }
}

void WindowSDL::HandleDropEvent(SDL_Event& event) {
  WindowDestructionReceiver destruction_receiver(this);
  FileDropEvent e(this, std::filesystem::path(event.drop.data));
  OnFileDrop(e, destruction_receiver);
}

void WindowSDL::HandleKeyEvent(SDL_Event& event) {
  VirtualKey virtual_key = TranslateSDLScancode(event.key.scancode);
  if (virtual_key == VirtualKey::kNone) {
    return;
  }
  SDL_Keymod mod = event.key.mod;
  KeyEvent e(this, virtual_key, /*repeat_count=*/1,
             /*prev_state=*/event.key.repeat,
             /*modifier_shift_pressed=*/(mod & SDL_KMOD_SHIFT) != 0,
             /*modifier_ctrl_pressed=*/(mod & SDL_KMOD_CTRL) != 0,
             /*modifier_alt_pressed=*/(mod & SDL_KMOD_ALT) != 0,
             /*modifier_super_pressed=*/(mod & SDL_KMOD_GUI) != 0);
  WindowDestructionReceiver destruction_receiver(this);
  if (event.type == SDL_EVENT_KEY_DOWN) {
    OnKeyDown(e, destruction_receiver);
  } else {
    OnKeyUp(e, destruction_receiver);
  }
}

void WindowSDL::HandleTextInputEvent(SDL_Event& event) {
  // Replicate the Win32 WM_CHAR behavior: one OnKeyChar per codepoint with
  // the character code in the virtual key slot.
  const char* text = event.text.text;
  if (!text || !*text) {
    return;
  }
  WindowDestructionReceiver destruction_receiver(this);
  const char* it = text;
  const char* end = text + std::strlen(text);
  while (it < end) {
    uint32_t codepoint = utf8::unchecked::next(it);
    KeyEvent e(this, VirtualKey(codepoint), 1, false, false, false, false, false);
    OnKeyChar(e, destruction_receiver);
    if (destruction_receiver.IsWindowDestroyed()) {
      return;
    }
  }
}

void WindowSDL::HandleFingerEvent(SDL_Event& event) {
  int width = 0, height = 0;
  if (!GetSdlWindowSizeInRenderPixels(sdl_window_, &width, &height) || width <= 0 ||
      height <= 0) {
    return;
  }
  TouchEvent::Action action;
  switch (event.type) {
    case SDL_EVENT_FINGER_DOWN:
      action = TouchEvent::Action::kDown;
      break;
    case SDL_EVENT_FINGER_UP:
      action = TouchEvent::Action::kUp;
      break;
    case SDL_EVENT_FINGER_CANCELED:
      action = TouchEvent::Action::kCancel;
      break;
    default:
      action = TouchEvent::Action::kMove;
      break;
  }
  WindowDestructionReceiver destruction_receiver(this);
  TouchEvent e(this, uint32_t(event.tfinger.fingerID), action, event.tfinger.x * float(width),
               event.tfinger.y * float(height));
  OnTouchEvent(e, destruction_receiver);
}

void WindowSDL::HandleMouseEvent(SDL_Event& event) {
  // SDL3 reports float window coordinates; listeners expect physical pixels.
  float density = GetPixelDensity();
  WindowDestructionReceiver destruction_receiver(this);
  switch (event.type) {
    case SDL_EVENT_MOUSE_MOTION: {
      if (GetCursorVisibility() == CursorVisibility::kAutoHidden) {
        SDL_ShowCursor();
        RearmCursorAutoHideTimer();
      }
      MouseEvent e(this, MouseEvent::Button::kNone, int32_t(event.motion.x * density),
                   int32_t(event.motion.y * density), 0, 0, event.motion.xrel * density,
                   event.motion.yrel * density);
      e.set_from_touch(event.motion.which == SDL_TOUCH_MOUSEID);
      OnMouseMove(e, destruction_receiver);
      break;
    }
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP: {
      MouseEvent e(this, TranslateSDLMouseButton(event.button.button),
                   int32_t(event.button.x * density), int32_t(event.button.y * density));
      e.set_from_touch(event.button.which == SDL_TOUCH_MOUSEID);
      if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
        OnMouseDown(e, destruction_receiver);
      } else {
        OnMouseUp(e, destruction_receiver);
      }
      break;
    }
    case SDL_EVENT_MOUSE_WHEEL: {
      MouseEvent e(this, MouseEvent::Button::kNone, int32_t(event.wheel.mouse_x * density),
                   int32_t(event.wheel.mouse_y * density),
                   int32_t(event.wheel.x * float(MouseEvent::kScrollPerDetent)),
                   int32_t(event.wheel.y * float(MouseEvent::kScrollPerDetent)));
      OnMouseWheel(e, destruction_receiver);
      break;
    }
    default:
      break;
  }
}

}  // namespace rex::ui
