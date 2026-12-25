#==========================================================
# rexglue_helpers.cmake
#
# Three helpers, each with a single responsibility:
#   rexglue_apply_target_settings(<target>)        - common compile/platform flags
#   rexglue_configure_target(<target>)             - host application
#   rexglue_configure_module_target(<target> ...)  - guest DLL module
#==========================================================
include_guard(GLOBAL)

option(REXGLUE_FIDELITYFX_RUNTIME
    "Stage AMD's FidelityFX library (FSR 2 and 3) beside the game: built from source on Linux and macOS, AMD's signed DLL on Windows"
    ON)

# Copies files into upscalers/<subdirectory>/ beside the executable whenever
# they change, not only when the executable relinks.
function(_rexglue_stage_upscaler_files target_name subdirectory)
    set(_destination "$<TARGET_FILE_DIR:${target_name}>/upscalers/${subdirectory}")
    string(MAKE_C_IDENTIFIER "${subdirectory}" _name)
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/${target_name}-stage-${_name}.stamp")
    add_custom_command(OUTPUT ${_stamp}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_destination}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ARGN} "${_destination}"
        COMMAND ${CMAKE_COMMAND} -E touch ${_stamp}
        DEPENDS ${ARGN}
        VERBATIM)
    add_custom_target(${target_name}-stage-${_name} DEPENDS ${_stamp})
    add_dependencies(${target_name} ${target_name}-stage-${_name})
endfunction()

# NVIDIA's DLSS runtime and licence (cmake/rexglue_dlss.cmake).
function(_rexglue_stage_dlss_runtime target_name)
    if(REXGLUE_DLSS_RUNTIME_DIR AND REXGLUE_DLSS_INCLUDE_DIR)
        # Frame generation's DLL is staged when present (kits made before
        # UP-4.3 do not carry it).
        set(_files "${REXGLUE_DLSS_RUNTIME_DIR}/nvngx_dlss.dll")
        if(EXISTS "${REXGLUE_DLSS_RUNTIME_DIR}/nvngx_dlssg.dll")
            list(APPEND _files "${REXGLUE_DLSS_RUNTIME_DIR}/nvngx_dlssg.dll")
        endif()
        _rexglue_stage_upscaler_files(${target_name} "dlss/${REXGLUE_DLSS_VERSION}"
            ${_files} "${REXGLUE_DLSS_RUNTIME_DIR}/LICENSE.txt")
    endif()
endfunction()

# Intel's XeSS runtime and licence (cmake/rexglue_xess.cmake).
function(_rexglue_stage_xess_runtime target_name)
    if(REXGLUE_XESS_RUNTIME_DIR AND REXGLUE_XESS_INCLUDE_DIR)
        _rexglue_stage_upscaler_files(${target_name} "xess/${REXGLUE_XESS_VERSION}"
            "${REXGLUE_XESS_RUNTIME_DIR}/libxess.dll"
            "${REXGLUE_XESS_RUNTIME_DIR}/LICENSE.txt")
    endif()
endfunction()

# The FidelityFX library the FSR provider loads, staged in
# upscalers/fidelityfx/<version>/ beside the executable: on Windows AMD's
# signed runtime (cmake/rexglue_ffx_api_headers.cmake), on Linux and macOS
# built from source by thirdparty/fidelityfx-vk (a separate CMake project).
# Android packages its own build (tools/pinyon_android.py).
function(_rexglue_stage_fidelityfx_runtime target_name)
    set(_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../thirdparty/fidelityfx-vk")
    if(WIN32)
        # An installed SDK names the licence beside its copy of the DLL.
        if(NOT REXGLUE_FFX_LICENSE)
            set(REXGLUE_FFX_LICENSE "${_source}/LICENSE.txt")
        endif()
        if(REXGLUE_FIDELITYFX_RUNTIME AND REXGLUE_USE_VULKAN AND REXGLUE_FFX_RUNTIME_DIR)
            set(_ffx_files
                "${REXGLUE_FFX_RUNTIME_DIR}/amd_fidelityfx_loader_vk.dll"
                "${REXGLUE_FFX_RUNTIME_DIR}/amd_fidelityfx_upscaler_vk.dll"
                "${REXGLUE_FFX_RUNTIME_DIR}/amd_fidelityfx_framegeneration_vk.dll")
            set(_ffx_ver "${REXGLUE_FFX_VERSION}")
            if(NOT _ffx_ver)
                set(_ffx_ver "2.4.0")
            endif()
            _rexglue_stage_upscaler_files(${target_name} "fidelityfx/${_ffx_ver}"
                ${_ffx_files} "${REXGLUE_FFX_LICENSE}")
        elseif(REXGLUE_FIDELITYFX_RUNTIME AND REXGLUE_USE_VULKAN AND REXGLUE_FFX_RUNTIME_DLL)
            _rexglue_stage_upscaler_files(${target_name} "fidelityfx/1.1.4"
                "${REXGLUE_FFX_RUNTIME_DLL}" "${REXGLUE_FFX_LICENSE}")
        endif()
        return()
    endif()
    # An installed SDK may carry the library prebuilt (REXGLUE_FFX_RUNTIME_LIBRARY
    # and its REXGLUE_FFX_LICENSE), as the game's prebuilt kit does.
    if(REXGLUE_FIDELITYFX_RUNTIME AND REXGLUE_USE_VULKAN AND NOT ANDROID
       AND REXGLUE_FFX_RUNTIME_LIBRARY AND REXGLUE_FFX_LICENSE)
        _rexglue_stage_upscaler_files(${target_name} "fidelityfx/1.1.4"
            "${REXGLUE_FFX_RUNTIME_LIBRARY}" "${REXGLUE_FFX_LICENSE}")
        return()
    endif()
    if(NOT REXGLUE_FIDELITYFX_RUNTIME OR ANDROID OR NOT REXGLUE_USE_VULKAN
       OR NOT REXGLUE_FFX_API_INCLUDE_DIR OR NOT EXISTS "${_source}/CMakeLists.txt"
       OR TARGET rexglue_fidelityfx_runtime)
        return()
    endif()
    include(ExternalProject)
    set(_binary "${CMAKE_BINARY_DIR}/fidelityfx-vk")
    set(_arguments
        -DCMAKE_BUILD_TYPE=Release
        "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
    # ExternalProject does not inherit the toolchain; compiler paths alone
    # make clang probe the host's GCC and linker instead of the pinned sysroot.
    foreach(_variable
        CMAKE_TOOLCHAIN_FILE CMAKE_MAKE_PROGRAM CMAKE_AR CMAKE_RANLIB
        CMAKE_SYSROOT CMAKE_SYSROOT_COMPILE CMAKE_SYSROOT_LINK
        CMAKE_C_COMPILER_TARGET CMAKE_CXX_COMPILER_TARGET
        CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN CMAKE_CXX_COMPILER_EXTERNAL_TOOLCHAIN
        CMAKE_C_FLAGS CMAKE_C_FLAGS_RELEASE CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_RELEASE
        CMAKE_EXE_LINKER_FLAGS CMAKE_EXE_LINKER_FLAGS_RELEASE
        CMAKE_SHARED_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS_RELEASE
        CMAKE_MODULE_LINKER_FLAGS CMAKE_MODULE_LINKER_FLAGS_RELEASE
        CMAKE_OSX_SYSROOT CMAKE_OSX_ARCHITECTURES CMAKE_OSX_DEPLOYMENT_TARGET
        CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ${CMAKE_TRY_COMPILE_PLATFORM_VARIABLES})
        if(DEFINED ${_variable})
            string(REPLACE ";" "|" _value "${${_variable}}")
            list(APPEND _arguments "-D${_variable}:STRING=${_value}")
        endif()
    endforeach()
    set(_depends "")
    if(APPLE)
        set(_library_name libamd_fidelityfx_vk.dylib)
        # The loader the game stages in vulkan/lib (install name
        # @rpath/libvulkan.1.dylib, found through the library's rpath).
        foreach(_loader Vulkan::Loader rex::vulkan-loader)
            if(TARGET ${_loader})
                list(APPEND _arguments "-DVulkan_LIBRARY=$<TARGET_FILE:${_loader}>")
                get_target_property(_imported ${_loader} IMPORTED)
                if(NOT _imported)
                    list(APPEND _depends ${_loader})
                endif()
                break()
            endif()
        endforeach()
    else()
        set(_library_name libamd_fidelityfx_vk.so)
    endif()
    ExternalProject_Add(rexglue_fidelityfx_runtime
        SOURCE_DIR "${_source}"
        BINARY_DIR "${_binary}"
        LIST_SEPARATOR "|"
        CMAKE_ARGS ${_arguments}
        BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target amd_fidelityfx_vk
        BUILD_BYPRODUCTS "${_binary}/ffx-api/${_library_name}"
        INSTALL_COMMAND ""
        DEPENDS ${_depends}
        BUILD_ALWAYS ON
        USES_TERMINAL_BUILD ON)
    # SDK 1.1.4: FSR 3.1.4 and FSR 2.3.3. Staged whenever the library
    # changes, not only when the executable relinks.
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/${target_name}-stage-fidelityfx.stamp")
    add_custom_command(OUTPUT ${_stamp}
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "$<TARGET_FILE_DIR:${target_name}>/upscalers/fidelityfx/1.1.4"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_binary}/ffx-api/${_library_name}"
            "$<TARGET_FILE_DIR:${target_name}>/upscalers/fidelityfx/1.1.4/${_library_name}"
        COMMAND ${CMAKE_COMMAND} -E touch ${_stamp}
        DEPENDS "${_binary}/ffx-api/${_library_name}" rexglue_fidelityfx_runtime
        VERBATIM)
    add_custom_target(${target_name}-stage-fidelityfx DEPENDS ${_stamp})
    add_dependencies(${target_name} ${target_name}-stage-fidelityfx)
endfunction()

function(_rexglue_stage_macos_vulkan_runtime target_name)
    if(TARGET Vulkan::Loader AND TARGET MoltenVK::MoltenVK)
        set(_rexglue_vulkan_loader Vulkan::Loader)
        set(_rexglue_moltenvk MoltenVK::MoltenVK)
        # REXGLUE_ROOT is unset when a game adds the SDK as a subdirectory.
        set(_rexglue_moltenvk_icd "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/MoltenVK_icd.json")
    elseif(TARGET rex::vulkan-loader AND TARGET rex::moltenvk)
        set(_rexglue_vulkan_loader rex::vulkan-loader)
        set(_rexglue_moltenvk rex::moltenvk)
        set(_rexglue_moltenvk_icd "${REXGLUE_MOLTENVK_ICD}")
    else()
        message(FATAL_ERROR "rexglue: pinned macOS Vulkan runtime targets are unavailable")
    endif()

    add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "$<TARGET_FILE_DIR:${target_name}>/vulkan/lib"
            "$<TARGET_FILE_DIR:${target_name}>/vulkan/share/vulkan/icd.d"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:${_rexglue_vulkan_loader}>"
            "$<TARGET_FILE_DIR:${target_name}>/vulkan/lib/libvulkan.1.dylib"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:${_rexglue_moltenvk}>"
            "$<TARGET_FILE_DIR:${target_name}>/vulkan/lib/libMoltenVK.dylib"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_rexglue_moltenvk_icd}"
            "$<TARGET_FILE_DIR:${target_name}>/vulkan/share/vulkan/icd.d/MoltenVK_icd.json"
        VERBATIM
    )
endfunction()

#==========================================================
# rexglue_apply_target_settings(<target>) - Common flags
#
# Applied to both host apps and guest DLL modules. Compile/link flags only;
# runtime DLL staging is the host's job (see rexglue_configure_target).
#==========================================================
function(rexglue_apply_target_settings target_name)
    if(UNIX AND NOT APPLE)
        # Code model (REXGLUE_X86_64_CODE_MODEL, small unless large is asked for)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            if(REXGLUE_X86_64_CODE_MODEL STREQUAL "large")
                target_link_options(${target_name} PRIVATE -Wl,--no-relax)
                target_compile_options(${target_name} PRIVATE -mcmodel=large)
            else()
                target_compile_options(${target_name} PRIVATE -mcmodel=small)
            endif()
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
            # A consumer may raise the baseline (REXGLUE_ARM64_MARCH, e.g. armv8.2-a
            # for LSE atomics instead of LL/SC loops and outline-atomic calls).
            if(NOT REXGLUE_ARM64_MARCH)
                set(REXGLUE_ARM64_MARCH armv8-a)
            endif()
            target_compile_options(${target_name} PRIVATE -march=${REXGLUE_ARM64_MARCH})
        endif()
    endif()

    if(NOT MSVC)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(${target_name} PRIVATE -msse4.1)
        endif()
    endif()
endfunction()

#==========================================================
# rexglue_configure_target(<target>) - Host application
#
# Adds:
#   - SDL3 entry point source (windowed_app_main_sdl.cpp)
#   - ReXApp base class source (rex_app.cpp)
#   - Build-config define for the version stamp
#   - $ORIGIN RPATH on UNIX so the host finds librexruntime.so next to itself
#   - Windows POST_BUILD copy of TARGET_RUNTIME_DLLS and the FidelityFX DLLs.
#     Guest modules colocate with the host (see rexglue_configure_module_target),
#     so this single copy handles them transitively.
#==========================================================
# Copies a library next to the host whenever the library's file changes. A
# POST_BUILD copy on the host runs only when the host relinks, which a
# runtime-loaded plugin, or a DLL whose exports did not change, never causes:
# the host then ran the previous build's DLL.
function(rexglue_stage_on_change target_name library_target name)
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/${target_name}-stage-${name}.stamp")
    add_custom_command(OUTPUT ${_stamp}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:${library_target}>
            $<TARGET_FILE_DIR:${target_name}>
        COMMAND ${CMAKE_COMMAND} -E touch ${_stamp}
        DEPENDS $<TARGET_FILE:${library_target}>
        VERBATIM
    )
    add_custom_target(${target_name}-stage-${name} DEPENDS ${_stamp})
    get_target_property(_imported ${library_target} IMPORTED)
    if(NOT _imported)
        add_dependencies(${target_name}-stage-${name} ${library_target})
    endif()
    add_dependencies(${target_name} ${target_name}-stage-${name})
endfunction()

function(rexglue_configure_target target_name)
    cmake_parse_arguments(ARG "" "" "GPU_PLUGINS" ${ARGN})

    target_sources(${target_name} PRIVATE
        ${REXGLUE_SHARE_DIR}/windowed_app_main_sdl.cpp
        ${REXGLUE_SHARE_DIR}/rex_app.cpp)

    target_compile_definitions(${target_name} PRIVATE
        REXGLUE_BUILD_CONFIG="$<CONFIG>")

    if(UNIX AND NOT APPLE)
        set_target_properties(${target_name} PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_WITH_INSTALL_RPATH ON
        )
    elseif(APPLE)
        # macOS analogue of $ORIGIN: resolve @rpath dylibs (librexruntime,
        # libTracyClient, ...) next to the executable. Pairs with the runtime
        # dylib staging below so the app is self-contained.
        set_target_properties(${target_name} PROPERTIES
            INSTALL_RPATH "@executable_path"
            BUILD_WITH_INSTALL_RPATH ON
        )
    endif()

    rexglue_apply_target_settings(${target_name})

    if(WIN32)
        # Stage runtime DLLs (rexruntime, TracyClient, etc.) next to the host
        # binary on every link. copy_if_different is a no-op when up to date.
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND "$<$<BOOL:$<TARGET_RUNTIME_DLLS:${target_name}>>:${CMAKE_COMMAND};-E;copy_if_different;$<TARGET_RUNTIME_DLLS:${target_name}>;$<TARGET_FILE_DIR:${target_name}>>"
            COMMAND_EXPAND_LISTS
            VERBATIM
        )
    elseif(APPLE)
        # macOS: $<TARGET_RUNTIME_DLLS> does not resolve imported dylibs, so
        # stage the shared runtime libraries explicitly next to the executable
        # (paired with the @executable_path rpath above). Everything else the
        # runtime links (fmt, spdlog, SDL3, ...) is static. Target names
        # differ between an in-tree build and an installed SDK import.
        foreach(_rexglue_runtime_lib rex::runtime rexruntime rex::TracyClient TracyClient)
            if(TARGET ${_rexglue_runtime_lib})
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:${_rexglue_runtime_lib}>
                        $<TARGET_FILE_DIR:${target_name}>
                    VERBATIM
                )
            endif()
        endforeach()
    endif()

    if(WIN32)
        # FidelityFX is linked PRIVATE by rexui (to avoid propagating DLL
        # requirements to tool-mode targets), so copy its DLLs explicitly.
        foreach(_fx amd_fidelityfx_vk amd_fidelityfx_dx12)
            if(TARGET ${_fx})
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:${_fx}>
                        $<TARGET_FILE_DIR:${target_name}>
                    VERBATIM
                )
            endif()
        endforeach()
    endif()

    # Stage requested GPU emulation plugins next to the executable. Plugins
    # are runtime-loaded (never linked), so TARGET_RUNTIME_DLLS misses them.
    foreach(_plugin IN LISTS ARG_GPU_PLUGINS)
        if(TARGET rexgpu-${_plugin})
            # In-tree build: depend on it so it gets built.
            set(_plugin_target rexgpu-${_plugin})
            add_dependencies(${target_name} ${_plugin_target})
        elseif(TARGET rex::gpu-${_plugin})
            # Installed SDK import.
            set(_plugin_target rex::gpu-${_plugin})
        else()
            message(FATAL_ERROR
                "rexglue_configure_target: unknown GPU plugin '${_plugin}' "
                "(no target rexgpu-${_plugin} or rex::gpu-${_plugin})")
        endif()
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:${_plugin_target}>
                $<TARGET_FILE_DIR:${target_name}>
            VERBATIM
        )
        rexglue_stage_on_change(${target_name} ${_plugin_target} gpu-${_plugin})
        unset(_plugin_target)
    endforeach()
    # The runtime DLL too: a change that keeps its exports keeps its import
    # library, so the host does not relink and its POST_BUILD copy skips it.
    if(WIN32)
        foreach(_rexglue_runtime_lib rexruntime rex::runtime)
            if(TARGET ${_rexglue_runtime_lib})
                rexglue_stage_on_change(${target_name} ${_rexglue_runtime_lib} runtime)
                break()
            endif()
        endforeach()
    endif()

    if(APPLE AND REXGLUE_USE_VULKAN)
        _rexglue_stage_macos_vulkan_runtime(${target_name})
    endif()
    _rexglue_stage_fidelityfx_runtime(${target_name})
    _rexglue_stage_dlss_runtime(${target_name})
    _rexglue_stage_xess_runtime(${target_name})
endfunction()

#==========================================================
# rexglue_configure_module_target(<target> [HOST <host_target>])
#   - Guest DLL module
#
# Output is colocated with HOST (or CMAKE_RUNTIME_OUTPUT_DIRECTORY) so the
# host's LoadUserModule finds it; the host is wired to depend on the module
# so a top-level build of the host pulls in all guest DLLs. No runtime DLL
# staging here; the host's POST_BUILD copy covers shared dependencies.
#==========================================================
function(rexglue_configure_module_target target_name)
    cmake_parse_arguments(ARG "" "HOST" "" ${ARGN})

    if(ARG_HOST)
        set_target_properties(${target_name} PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY $<TARGET_FILE_DIR:${ARG_HOST}>
            RUNTIME_OUTPUT_DIRECTORY $<TARGET_FILE_DIR:${ARG_HOST}>
            ARCHIVE_OUTPUT_DIRECTORY $<TARGET_FILE_DIR:${ARG_HOST}>
        )
        # Defer add_dependencies so the host target may be declared after
        # this module call. Wrapping in EVAL CODE expands the variables now,
        # which DEFER CALL otherwise treats as literal argument text.
        cmake_language(EVAL CODE
            "cmake_language(DEFER CALL add_dependencies ${ARG_HOST} ${target_name})")
    elseif(CMAKE_RUNTIME_OUTPUT_DIRECTORY)
        set_target_properties(${target_name} PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
            ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        )
    endif()

    if(UNIX AND NOT APPLE)
        set_target_properties(${target_name} PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_WITH_INSTALL_RPATH ON
        )
    endif()

    rexglue_apply_target_settings(${target_name})
endfunction()

#==========================================================
# rexglue_embed_metadata(<target> DIRECTORY <dir> [PREFIX <relative-prefix>])
#
# Embeds files into the host executable as metadata assets. Runtime lookups use
# paths relative to the metadata root, so embedding metadata/icons with PREFIX
# icons makes "icons/foo.png" resolve without a loose sidecar file.
#==========================================================
function(rexglue_embed_metadata target_name)
    cmake_parse_arguments(ARG "" "DIRECTORY;PREFIX" "" ${ARGN})

    if(NOT TARGET ${target_name})
        message(FATAL_ERROR "rexglue_embed_metadata: target '${target_name}' does not exist")
    endif()
    if(NOT ARG_DIRECTORY)
        message(FATAL_ERROR "rexglue_embed_metadata: DIRECTORY is required")
    endif()
    if(NOT IS_DIRECTORY "${ARG_DIRECTORY}")
        message(FATAL_ERROR "rexglue_embed_metadata: '${ARG_DIRECTORY}' is not a directory")
    endif()

    file(GLOB_RECURSE _rexglue_metadata_files
        CONFIGURE_DEPENDS
        "${ARG_DIRECTORY}/*")

    set(_rexglue_regular_files)
    foreach(_rexglue_file IN LISTS _rexglue_metadata_files)
        if(NOT IS_DIRECTORY "${_rexglue_file}")
            list(APPEND _rexglue_regular_files "${_rexglue_file}")
        endif()
    endforeach()

    if(NOT _rexglue_regular_files)
        message(STATUS "rexglue_embed_metadata: no files found in ${ARG_DIRECTORY}")
        return()
    endif()

    string(MAKE_C_IDENTIFIER "${target_name}" _rexglue_target_id)
    set(_rexglue_output_dir "${CMAKE_CURRENT_BINARY_DIR}/rexglue_embedded_metadata")
    set(_rexglue_output "${_rexglue_output_dir}/${_rexglue_target_id}_embedded_metadata.cpp")
    file(MAKE_DIRECTORY "${_rexglue_output_dir}")

    set(_rexglue_content "// Auto-generated by rexglue_embed_metadata - DO NOT EDIT\n")
    string(APPEND _rexglue_content
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <rex/embedded_metadata.h>\n\n"
        "namespace {\n\n")

    set(_rexglue_count 0)
    foreach(_rexglue_file IN LISTS _rexglue_regular_files)
        file(RELATIVE_PATH _rexglue_rel "${ARG_DIRECTORY}" "${_rexglue_file}")
        string(REPLACE "\\" "/" _rexglue_rel "${_rexglue_rel}")
        if(ARG_PREFIX)
            string(REPLACE "\\" "/" _rexglue_prefix "${ARG_PREFIX}")
            string(REGEX REPLACE "/$" "" _rexglue_prefix "${_rexglue_prefix}")
            set(_rexglue_asset_path "${_rexglue_prefix}/${_rexglue_rel}")
        else()
            set(_rexglue_asset_path "${_rexglue_rel}")
        endif()
        string(REPLACE "\"" "\\\"" _rexglue_asset_path "${_rexglue_asset_path}")

        string(MD5 _rexglue_asset_id "${_rexglue_asset_path}")
        file(READ "${_rexglue_file}" _rexglue_hex HEX)
        string(REGEX REPLACE "([0-9A-Fa-f][0-9A-Fa-f])" "0x\\1," _rexglue_bytes "${_rexglue_hex}")

        string(APPEND _rexglue_content
            "const std::uint8_t kAsset_${_rexglue_asset_id}[] = {${_rexglue_bytes}};\n"
            "const bool kRegistered_${_rexglue_asset_id} = "
            "::rex::RegisterEmbeddedMetadataAsset(\"${_rexglue_asset_path}\", "
            "kAsset_${_rexglue_asset_id}, sizeof(kAsset_${_rexglue_asset_id}));\n\n")
        math(EXPR _rexglue_count "${_rexglue_count} + 1")
    endforeach()

    string(APPEND _rexglue_content "}  // namespace\n")
    file(WRITE "${_rexglue_output}" "${_rexglue_content}")
    target_sources(${target_name} PRIVATE "${_rexglue_output}")
    message(STATUS "Embedded ${_rexglue_count} metadata asset(s) into ${target_name}")
endfunction()
