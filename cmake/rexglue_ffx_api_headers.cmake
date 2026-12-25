# rexglue_ffx_api_headers.cmake — AMD FidelityFX SDK 2.4.0 ("Redstone") Vulkan
# headers (MIT) and signed runtime DLLs (FSR 4.1.2 FP8/INT8/INT8-Lite, FSR 3.1.x,
# and FSR 4.0.2 Frame Generation), downloaded at configure time from the pinned
# GPUOpen-LibrariesAndSDKs/FidelityFX-SDK v2.4.0 commit and verified by SHA-256.
#
# Sets:
#   REXGLUE_FFX_API_INCLUDE_DIR  — root holding ffx_api/ forwarding headers + Kits/FidelityFX/...
#   REXGLUE_FFX_RUNTIME_DIR      — directory holding amd_fidelityfx_loader_vk.dll,
#                                  amd_fidelityfx_upscaler_vk.dll, and
#                                  amd_fidelityfx_framegeneration_vk.dll on Windows x64
#   REXGLUE_FFX_VERSION          — "2.4.0"

option(REXGLUE_FFX_API_LOADER
    "Build the FSR 2/3/4 provider that loads the FidelityFX runtime at run time" ON)

set(REXGLUE_FFX_API_INCLUDE_DIR "" CACHE INTERNAL "")
set(REXGLUE_FFX_RUNTIME_DLL "" CACHE INTERNAL "")
set(REXGLUE_FFX_RUNTIME_DIR "" CACHE INTERNAL "")
set(REXGLUE_FFX_VERSION "2.4.0" CACHE INTERNAL "")
if(REXGLUE_FIDELITYFX_SOURCE_DIR)
    set(REXGLUE_FFX_API_INCLUDE_DIR "${REXGLUE_FIDELITYFX_SOURCE_DIR}/ffx-api/include"
        CACHE INTERNAL "")
    return()
endif()
if(NOT REXGLUE_FFX_API_LOADER OR NOT REXGLUE_USE_VULKAN)
    return()
endif()

# GPUOpen-LibrariesAndSDKs/FidelityFX-SDK tag v2.4.0 (2026-10-28).
set(_rexglue_ffx_commit 7539ae8b6568ad29ed78a753404351daf3b5cca7)
set(_rexglue_ffx_base_url
    "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/${_rexglue_ffx_commit}")
set(_rexglue_ffx_dir "${CMAKE_BINARY_DIR}/ffx-api-headers-2.4")

function(_rexglue_ffx_hash path out)
    file(SHA256 "${path}" _hash)
    if(path MATCHES "\\.(h|hpp|md|txt)$")
        file(READ "${path}" _text)
        string(REPLACE "\r\n" "\n" _text "${_text}")
        string(SHA256 _hash "${_text}")
    endif()
    set(${out} ${_hash} PARENT_SCOPE)
endfunction()

function(_rexglue_ffx_fetch ok)
    set(${ok} OFF PARENT_SCOPE)
    foreach(_entry IN LISTS ARGN)
        string(REPLACE "|" ";" _entry "${_entry}")
        list(GET _entry 0 _rel)
        list(GET _entry 1 _hash)
        set(_path "${_rexglue_ffx_dir}/${_rel}")
        if(EXISTS "${_path}")
            _rexglue_ffx_hash("${_path}" _actual)
            if(_actual STREQUAL _hash)
                continue()
            endif()
        endif()
        get_filename_component(_parent "${_path}" DIRECTORY)
        file(MAKE_DIRECTORY "${_parent}")
        file(DOWNLOAD "${_rexglue_ffx_base_url}/${_rel}" "${_path}"
            STATUS _status TLS_VERIFY ON)
        list(GET _status 0 _code)
        set(_actual "")
        if(_code EQUAL 0)
            _rexglue_ffx_hash("${_path}" _actual)
        endif()
        if(NOT _actual STREQUAL _hash)
            file(REMOVE "${_path}")
            message(WARNING
                "Could not download FidelityFX SDK 2.4.0 file ${_rel} (${_status}; SHA-256 ${_actual}).")
            return()
        endif()
    endforeach()
    set(${ok} ON PARENT_SCOPE)
endfunction()

set(_rexglue_ffx_header_files
    "Kits/FidelityFX/api/include/ffx_api.h|4d9dcf243ef5efbf03340a02f16b51a22053243a22e8a9a0b3ce91c26982b4bf"
    "Kits/FidelityFX/api/include/ffx_api_types.h|53f07c113a9ba493f297656e4481b6539aed0afc9f3cc8da682aa477d270c46c"
    "Kits/FidelityFX/api/include/vk/ffx_api_vk.h|09ac1855bc4c2f711243d6982909385072ca3f8d30db44d1a82ee5bd637832ad"
    "Kits/FidelityFX/upscalers/include/ffx_upscale.h|13091e7fe5fd9c82b1fb7c044b9f08f664d9653f599d2ea500738709236fca4d"
    "Kits/FidelityFX/framegeneration/include/ffx_framegeneration.h|bc78a18aa95f5157b4699b0602700592b624788c5bc55d1762cb46a1b6557ca1"
    "Kits/FidelityFX/framegeneration/include/ffx_framegeneration_api_types.h|396596af3df63310674e8036abd2ad0fcd061e61334e7a2c76653a2be3c686b4")

_rexglue_ffx_fetch(_rexglue_ffx_headers_ok ${_rexglue_ffx_header_files})
if(NOT _rexglue_ffx_headers_ok)
    message(WARNING "FidelityFX SDK 2.4.0 headers unavailable; FSR 2/3/4 provider is left out.")
    return()
endif()

# Create stable <ffx_api/...> forwarding headers so both SDK 2.4.0 and source-built
# SDK 1.1.4 compile with the exact same #include directives.
file(MAKE_DIRECTORY "${_rexglue_ffx_dir}/ffx_api/vk")
file(WRITE "${_rexglue_ffx_dir}/ffx_api/ffx_api.h"
    "#pragma once\n#include \"../Kits/FidelityFX/api/include/ffx_api.h\"\n")
file(WRITE "${_rexglue_ffx_dir}/ffx_api/ffx_api_types.h"
    "#pragma once\n#include \"../Kits/FidelityFX/api/include/ffx_api_types.h\"\n")
file(WRITE "${_rexglue_ffx_dir}/ffx_api/vk/ffx_api_vk.h"
    "#pragma once\n#include \"../../Kits/FidelityFX/api/include/vk/ffx_api_vk.h\"\n")
file(WRITE "${_rexglue_ffx_dir}/ffx_api/ffx_upscale.h"
    "#pragma once\n#include \"../Kits/FidelityFX/upscalers/include/ffx_upscale.h\"\n")
file(WRITE "${_rexglue_ffx_dir}/ffx_api/ffx_framegeneration.h"
    "#pragma once\n#include \"../Kits/FidelityFX/framegeneration/include/ffx_framegeneration.h\"\n")

set(REXGLUE_FFX_API_INCLUDE_DIR "${_rexglue_ffx_dir}" CACHE INTERNAL "")

# AMD's signed Vulkan runtime DLLs for FidelityFX SDK 2.4.0 (FSR 4.1.2 + FSR 3.1.x + FSR 4.0.2 FG).
if(WIN32 AND REXGLUE_FIDELITYFX_RUNTIME AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(_rexglue_ffx_runtime_files
        "Kits/FidelityFX/signedbin/amd_fidelityfx_loader_vk.dll|38a56a01fb3565c0757d9f5c1e4e69de4b65e5f2e5769b323b200dc1f142bab9"
        "Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_vk.dll|4a7e895af6e0b615d40a84d59eb8c2b1054ad91cdd0c739567940270d51bdab7"
        "Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_vk.dll|d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4")
    _rexglue_ffx_fetch(_rexglue_ffx_runtime_ok ${_rexglue_ffx_runtime_files})
    if(_rexglue_ffx_runtime_ok)
        set(_rexglue_ffx_signed "${_rexglue_ffx_dir}/Kits/FidelityFX/signedbin")
        set(REXGLUE_FFX_RUNTIME_DIR "${_rexglue_ffx_signed}" CACHE INTERNAL "")
        set(REXGLUE_FFX_RUNTIME_DLL "${_rexglue_ffx_signed}/amd_fidelityfx_loader_vk.dll"
            CACHE INTERNAL "")
    else()
        message(WARNING "Could not download AMD FidelityFX SDK 2.4.0 Vulkan runtime DLLs.")
    endif()
endif()
