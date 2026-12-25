# Applies pinned in-tree SDL3 patches idempotently before add_subdirectory(sdl3)
# so upstream libsdl-org/SDL stays unmodified on clean checkouts while every build
# (Windows, Linux, macOS, Android) receives our controller & Android fixes.

set(_rex_sdl_dir "${CMAKE_CURRENT_LIST_DIR}/../thirdparty/sdl3")

# 1. Android 11+ (API 30) edge-to-edge fullscreen via WindowInsetsController
set(_rex_sdl_act "${_rex_sdl_dir}/android-project/app/src/main/java/org/libsdl/app/SDLActivity.java")
if(EXISTS "${_rex_sdl_act}")
    file(READ "${_rex_sdl_act}" _t)
    if(NOT _t MATCHES "setDecorFitsSystemWindows\\(false\\)")
        string(REPLACE
"                            window.clearFlags(WindowManager.LayoutParams.FLAG_FORCE_NOT_FULLSCREEN);\n                            SDLActivity.mFullscreenModeActive = true;"
"                            window.clearFlags(WindowManager.LayoutParams.FLAG_FORCE_NOT_FULLSCREEN);\n                            if (Build.VERSION.SDK_INT >= 30 /* Android 11 (R) */) {\n                                window.setDecorFitsSystemWindows(false);\n                                android.view.WindowInsetsController controller = window.getInsetsController();\n                                if (controller != null) {\n                                    controller.setSystemBarsBehavior(\n                                            android.view.WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);\n                                    controller.hide(android.view.WindowInsets.Type.statusBars() |\n                                                    android.view.WindowInsets.Type.navigationBars());\n                                }\n                            }\n                            SDLActivity.mFullscreenModeActive = true;"
            _t2 "${_t}")
        if(NOT _t2 STREQUAL _t)
            file(WRITE "${_rex_sdl_act}" "${_t2}")
        endif()
    endif()
endif()

# 2. Android joystick axis clamping + bitmask SOURCE_JOYSTICK matching
set(_rex_sdl_ctl "${_rex_sdl_dir}/android-project/app/src/main/java/org/libsdl/app/SDLControllerManager.java")
if(EXISTS "${_rex_sdl_ctl}")
    file(READ "${_rex_sdl_ctl}" _t)
    set(_changed FALSE)
    if(NOT _t MATCHES "prevent Sint16 wraparound")
        string(REPLACE
"                    /* Normalize the value to -1...1 */\n                    float value = (event.getAxisValue(range.getAxis(), actionPointerIndex) - range.getMin()) / range.getRange() * 2.0f - 1.0f;"
"                    /* Normalize the value to -1...1 and clamp to prevent Sint16 wraparound */\n                    float value = (event.getAxisValue(range.getAxis(), actionPointerIndex) - range.getMin()) / range.getRange() * 2.0f - 1.0f;\n                    if (value < -1.0f) {\n                        value = -1.0f;\n                    } else if (value > 1.0f) {\n                        value = 1.0f;\n                    }"
            _t2 "${_t}")
        if(NOT _t2 STREQUAL _t)
            set(_t "${_t2}")
            set(_changed TRUE)
        endif()
    endif()
    if(_t MATCHES "if \\(event\\.getSource\\(\\) == InputDevice\\.SOURCE_JOYSTICK\\)")
        string(REPLACE
"        if (event.getSource() == InputDevice.SOURCE_JOYSTICK)"
"        if ((event.getSource() & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK)"
            _t2 "${_t}")
        if(NOT _t2 STREQUAL _t)
            set(_t "${_t2}")
            set(_changed TRUE)
        endif()
    endif()
    if(_changed)
        file(WRITE "${_rex_sdl_ctl}" "${_t}")
    endif()
endif()

# 3. Android C-side joystick clamping (prevents Sint16 wraparound on Hall-effect sticks)
set(_rex_sdl_ajoy "${_rex_sdl_dir}/src/joystick/android/SDL_sysjoystick.c")
if(EXISTS "${_rex_sdl_ajoy}")
    file(READ "${_rex_sdl_ajoy}" _t)
    if(NOT _t MATCHES "SDL_lround\\(32767\\.0 \\* clamped\\)")
        string(REPLACE
"    // Android gives joy info normalized as [-1.0, 1.0] or [0.0, 1.0]\n    SDL_joylist_item *item;\n\n    SDL_LockJoysticks();\n    item = JoystickByDeviceId(device_id);\n    if (item && item->joystick) {\n        SDL_SendJoystickAxis(timestamp, item->joystick, axis, (Sint16)(32767. * value));\n    }"
"    // Android gives joy info normalized as [-1.0, 1.0] or [0.0, 1.0], but some\n    // handheld Hall-effect controllers (e.g. Odin 2 Portal rawMax=32767) can\n    // slightly exceed +1.0 at full deflection; without clamping, (Sint16)32768\n    // wraps to -32768 (inverting full down/right into full up/left).\n    SDL_joylist_item *item;\n    double clamped = (double)value;\n    int scaled;\n    if (clamped < -1.0) {\n        clamped = -1.0;\n    } else if (clamped > 1.0) {\n        clamped = 1.0;\n    }\n    scaled = (int)SDL_lround(32767.0 * clamped);\n    if (scaled < SDL_JOYSTICK_AXIS_MIN) {\n        scaled = SDL_JOYSTICK_AXIS_MIN;\n    } else if (scaled > SDL_JOYSTICK_AXIS_MAX) {\n        scaled = SDL_JOYSTICK_AXIS_MAX;\n    }\n\n    SDL_LockJoysticks();\n    item = JoystickByDeviceId(device_id);\n    if (item && item->joystick) {\n        SDL_SendJoystickAxis(timestamp, item->joystick, axis, (Sint16)scaled);\n    }"
            _t2 "${_t}")
        if(NOT _t2 STREQUAL _t)
            file(WRITE "${_rex_sdl_ajoy}" "${_t2}")
        endif()
    endif()
endif()

# 4. Windows DirectInput: allow 8BitDo Ultimate 2C Wired (2DC8:310A) extra buttons when IG_ is absent
set(_rex_sdl_dinput "${_rex_sdl_dir}/src/joystick/windows/SDL_dinputjoystick.c")
if(EXISTS "${_rex_sdl_dinput}")
    file(READ "${_rex_sdl_dinput}" _t)
    if(NOT _t MATCHES "0x2DC8 && product_id == 0x310A")
        string(REPLACE
"    type = SDL_GetGamepadTypeFromVIDPID(vendor_id, product_id, NULL, false);"
"    // 8BitDo Ultimate 2C Wired (2DC8:310A) uses the same VID/PID in both XInput\n    // (IG_00) and DirectInput (non-IG_) modes; allow DirectInput when IG_ is absent\n    // so L4/R4 and extra buttons are exposed.\n    if (vendor_id == 0x2DC8 && product_id == 0x310A) {\n        return false;\n    }\n\n    type = SDL_GetGamepadTypeFromVIDPID(vendor_id, product_id, NULL, false);"
            _t2 "${_t}")
        if(NOT _t2 STREQUAL _t)
            file(WRITE "${_rex_sdl_dinput}" "${_t2}")
        endif()
    endif()
endif()
