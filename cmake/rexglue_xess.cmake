# rexglue_xess.cmake — Intel XeSS 3.0.2 headers and Vulkan/DX12 runtime
# for the XeSS provider (src/ui/vulkan/vulkan_xess_upscaler.cpp).
#
# On by default on 64-bit Windows: nothing of the XeSS SDK is committed;
# headers and libxess.dll are downloaded at configure time from the pinned
# github.com/intel/xess commit and checked by SHA-256. The game stages
# libxess.dll and LICENSE.txt in upscalers/xess/<version>/ beside the
# executable (rexglue_helpers.cmake), where the provider loads it dynamically
# at run time; a newer version a player drops in its own folder there wins.
#
# REXGLUE_XESS_SDK_DIR may point at a local checkout of github.com/intel/xess.
#
# Sets REXGLUE_XESS_INCLUDE_DIR, REXGLUE_XESS_RUNTIME_DIR, and
# REXGLUE_XESS_VERSION when available.

option(REXGLUE_XESS_PROVIDER "Build the Intel XeSS provider and stage Intel's XeSS runtime" ON)
set(REXGLUE_XESS_SDK_DIR "" CACHE PATH "Local checkout of github.com/intel/xess")

set(REXGLUE_XESS_INCLUDE_DIR "" CACHE INTERNAL "")
set(REXGLUE_XESS_RUNTIME_DIR "" CACHE INTERNAL "")
set(REXGLUE_XESS_VERSION "3.0.2" CACHE INTERNAL "")
if(NOT REXGLUE_XESS_PROVIDER OR NOT REXGLUE_USE_VULKAN OR NOT WIN32 OR
   NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    return()
endif()

# Intel XeSS SDK 3.0.2.
set(_rexglue_xess_commit 8fe81bdbbaf00b3c1b733fd0d830c333dc84e6f0)
set(_rexglue_xess_header_files
    "inc/xess/xess.h|d01a1be9be0672b17a093a7333f78016418efe2382c17cca699e463aee8ba5cc"
    "inc/xess/xess_vk.h|6b2b219c5c1592741625c65477698937829d0a74cb5f5db7a649ff7acd42b8ac")
set(_rexglue_xess_runtime_files
    "bin/libxess.dll|251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7"
    "LICENSE.txt|e15ca2a10f34d836cfff59922c35dd9277ae8068353abb588c851f9d16d4737d")

if(REXGLUE_XESS_SDK_DIR)
    set(_rexglue_xess_dir "${REXGLUE_XESS_SDK_DIR}")
else()
    set(_rexglue_xess_dir "${CMAKE_BINARY_DIR}/intel-xess")
    set(_rexglue_xess_url
        "https://raw.githubusercontent.com/intel/xess/${_rexglue_xess_commit}")
endif()

function(_rexglue_xess_hash path out)
    file(SHA256 "${path}" _hash)
    if(path MATCHES "\\.(h|txt)$")
        file(READ "${path}" _text)
        string(REPLACE "\r\n" "\n" _text "${_text}")
        string(SHA256 _hash "${_text}")
    endif()
    set(${out} ${_hash} PARENT_SCOPE)
endfunction()

function(_rexglue_xess_fetch ok)
    set(${ok} OFF PARENT_SCOPE)
    foreach(_entry IN LISTS ARGN)
        string(REPLACE "|" ";" _entry "${_entry}")
        list(GET _entry 0 _file)
        list(GET _entry 1 _hash)
        set(_path "${_rexglue_xess_dir}/${_file}")
        if(EXISTS "${_path}")
            _rexglue_xess_hash("${_path}" _actual)
            if(_actual STREQUAL _hash)
                continue()
            endif()
            if(REXGLUE_XESS_SDK_DIR)
                message(WARNING "${_path} is not the pinned XeSS ${REXGLUE_XESS_VERSION} file.")
                return()
            endif()
        elseif(REXGLUE_XESS_SDK_DIR)
            message(WARNING "${_path} is missing.")
            return()
        endif()
        file(DOWNLOAD "${_rexglue_xess_url}/${_file}" "${_path}" STATUS _status TLS_VERIFY ON)
        list(GET _status 0 _code)
        set(_actual "")
        if(_code EQUAL 0)
            _rexglue_xess_hash("${_path}" _actual)
        endif()
        if(NOT _actual STREQUAL _hash)
            file(REMOVE "${_path}")
            message(WARNING "Could not download ${_file} from intel/xess "
                "(${_status}; SHA-256 ${_actual}).")
            return()
        endif()
    endforeach()
    set(${ok} ON PARENT_SCOPE)
endfunction()

_rexglue_xess_fetch(_rexglue_xess_ok ${_rexglue_xess_header_files})
if(NOT _rexglue_xess_ok)
    message(WARNING "The Intel XeSS provider is left out.")
    return()
endif()
set(REXGLUE_XESS_INCLUDE_DIR "${_rexglue_xess_dir}/inc" CACHE INTERNAL "")

_rexglue_xess_fetch(_rexglue_xess_ok ${_rexglue_xess_runtime_files})
if(_rexglue_xess_ok)
    set(_rexglue_xess_runtime "${CMAKE_BINARY_DIR}/intel-xess-runtime")
    file(COPY "${_rexglue_xess_dir}/bin/libxess.dll"
              "${_rexglue_xess_dir}/LICENSE.txt"
         DESTINATION "${_rexglue_xess_runtime}")
    set(REXGLUE_XESS_RUNTIME_DIR "${_rexglue_xess_runtime}" CACHE INTERNAL "")
else()
    message(WARNING "The Intel XeSS runtime is not staged; XeSS shows as unavailable.")
endif()
