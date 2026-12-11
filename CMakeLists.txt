cmake_minimum_required(VERSION 3.21)

project(FastDPDFNetVST3
    VERSION 1.0.0
    DESCRIPTION "Real-time VST3 noise reduction plugin powered by fast-dpdfnet (Ceva-IP/DPDFNet)"
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(FAST_DPDFNET_BUILD_TESTS "Build unit tests and C++ CLI denoiser" ON)
option(FAST_DPDFNET_RUN_VALIDATOR "Run Steinberg VST3 validator after building the plugin" ON)
set(ONNXRUNTIME_VERSION "1.21.0" CACHE STRING "ONNX Runtime prebuilt SDK version to download if ONNXRUNTIME_ROOT is not set")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional path to an existing ONNX Runtime SDK directory (containing include/ and lib/)")
set(FAST_DPDFNET_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/models" CACHE PATH "Directory of .onnx models to bundle into FastDPDFNet.vst3/Contents/Resources/models")

include(FetchContent)

# ---------------------------------------------------------------------------
# 1. Fetch Steinberg VST3 SDK (MIT licensed, headless / zero GUI dev deps)
# ---------------------------------------------------------------------------
set(SMTG_ENABLE_VSTGUI_SUPPORT OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_VST3_PLUGIN_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_VST3_HOSTING_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SMTG_CREATE_PLUGIN_LINK OFF CACHE BOOL "" FORCE)
set(SMTG_RUN_VST_VALIDATOR OFF CACHE BOOL "" FORCE)
set(SMTG_CREATE_MODULE_INFO ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    vst3sdk
    GIT_REPOSITORY https://github.com/steinbergmedia/vst3sdk.git
    GIT_TAG        v3.8.1_build_84
    GIT_SHALLOW    TRUE
    GIT_SUBMODULES "base" "cmake" "pluginterfaces" "public.sdk"
)
FetchContent_MakeAvailable(vst3sdk)

# ---------------------------------------------------------------------------
# 2. Fetch or locate ONNX Runtime C/C++ prebuilt SDK (Linux & Windows)
# ---------------------------------------------------------------------------
if(ONNXRUNTIME_ROOT AND EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_c_api.h")
    set(ORT_ROOT_DIR "${ONNXRUNTIME_ROOT}")
else()
    if(WIN32)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64|aarch64")
            set(ORT_PLATFORM "win-arm64")
        else()
            set(ORT_PLATFORM "win-x64")
        endif()
        set(ORT_ARCHIVE_EXT "zip")
    elseif(UNIX AND NOT APPLE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
            set(ORT_PLATFORM "linux-aarch64")
        else()
            set(ORT_PLATFORM "linux-x64")
        endif()
        set(ORT_ARCHIVE_EXT "tgz")
    else()
        message(FATAL_ERROR "Unsupported platform for automatic ONNX Runtime download. Please set -DONNXRUNTIME_ROOT=<path>.")
    endif()

    set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-${ORT_PLATFORM}-${ONNXRUNTIME_VERSION}.${ORT_ARCHIVE_EXT}")
    message(STATUS "Fetching ONNX Runtime ${ONNXRUNTIME_VERSION} (${ORT_PLATFORM}) from ${ORT_URL}")

    FetchContent_Declare(
        onnxruntime_prebuilt
        URL ${ORT_URL}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(onnxruntime_prebuilt)
    set(ORT_ROOT_DIR "${onnxruntime_prebuilt_SOURCE_DIR}")
endif()

set(ORT_INCLUDE_DIR "${ORT_ROOT_DIR}/include")
set(ORT_LIB_DIR "${ORT_ROOT_DIR}/lib")

if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h")
    message(FATAL_ERROR "Could not find onnxruntime_c_api.h in ${ORT_INCLUDE_DIR}")
endif()

# Locate shared library files to bundle next to the plugin & CLI binaries
if(WIN32)
    set(ORT_RUNTIME_LIBS
        "${ORT_LIB_DIR}/onnxruntime.dll"
    )
    if(EXISTS "${ORT_LIB_DIR}/onnxruntime_providers_shared.dll")
        list(APPEND ORT_RUNTIME_LIBS "${ORT_LIB_DIR}/onnxruntime_providers_shared.dll")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64|aarch64")
        set(VST3_ARCH_DIR "arm64-win")
    else()
        set(VST3_ARCH_DIR "x86_64-win")
    endif()
else()
    set(ORT_RUNTIME_LIB_SRC "${ORT_LIB_DIR}/libonnxruntime.so.${ONNXRUNTIME_VERSION}")
    if(NOT EXISTS "${ORT_RUNTIME_LIB_SRC}")
        set(ORT_RUNTIME_LIB_SRC "${ORT_LIB_DIR}/libonnxruntime.so")
    endif()
    set(ORT_RUNTIME_LIBS "${ORT_RUNTIME_LIB_SRC}")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
        set(VST3_ARCH_DIR "aarch64-linux")
    else()
        set(VST3_ARCH_DIR "x86_64-linux")
    endif()
endif()

# ---------------------------------------------------------------------------
# 3. Core C++ DSP + FastDPDFNet Inference Engine Library
# ---------------------------------------------------------------------------
add_library(fast_dpdfnet_core STATIC
    src/dsp/fft.h
    src/dsp/fft.cpp
    src/dsp/resampler.h
    src/dsp/resampler.cpp
    src/engine/base64.h
    src/engine/ort_loader.h
    src/engine/ort_loader.cpp
    src/engine/dpdfnet_engine.h
    src/engine/dpdfnet_engine.cpp
    src/engine/model_discovery.h
    src/engine/model_discovery.cpp
)

target_include_directories(fast_dpdfnet_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ORT_INCLUDE_DIR}"
)

if(UNIX AND NOT APPLE)
    target_link_libraries(fast_dpdfnet_core PUBLIC ${CMAKE_DL_LIBS} pthread)
endif()

if(MSVC)
    target_compile_options(fast_dpdfnet_core PRIVATE /W4 /permissive- /O2)
    target_compile_definitions(fast_dpdfnet_core PRIVATE _USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(fast_dpdfnet_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# 4. Steinberg VST3 Plugin Target: FastDPDFNet.vst3
# ---------------------------------------------------------------------------
smtg_add_vst3plugin(FastDPDFNet
    src/vst3/plugin_ids.h
    src/vst3/version.h
    src/vst3/processor.h
    src/vst3/processor.cpp
    src/vst3/controller.h
    src/vst3/controller.cpp
    src/vst3/plugin_factory.cpp
)

if(WIN32)
    target_sources(FastDPDFNet PRIVATE "${vst3sdk_SOURCE_DIR}/public.sdk/source/main/dllmain.cpp")
elseif(UNIX AND NOT APPLE)
    target_sources(FastDPDFNet PRIVATE "${vst3sdk_SOURCE_DIR}/public.sdk/source/main/linuxmain.cpp")
endif()

target_link_libraries(FastDPDFNet
    PRIVATE
        sdk
        fast_dpdfnet_core
)

target_include_directories(FastDPDFNet
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    target_compile_options(FastDPDFNet PRIVATE /W4 /permissive-)
    target_compile_definitions(FastDPDFNet PRIVATE _USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(FastDPDFNet PRIVATE -Wall -Wextra)
endif()

# Bundle ONNX Runtime shared libraries into FastDPDFNet.vst3/Contents/<arch>/
set(VST3_BUNDLE_ROOT "${CMAKE_BINARY_DIR}/VST3/$<CONFIG>/FastDPDFNet.vst3")
if(NOT CMAKE_CONFIGURATION_TYPES)
    set(VST3_BUNDLE_ROOT "${CMAKE_BINARY_DIR}/VST3/${CMAKE_BUILD_TYPE}/FastDPDFNet.vst3")
    if(NOT CMAKE_BUILD_TYPE)
        set(VST3_BUNDLE_ROOT "${CMAKE_BINARY_DIR}/VST3/FastDPDFNet.vst3")
    endif()
endif()

set(VST3_BUNDLE_ARCH_DIR "$<TARGET_FILE_DIR:FastDPDFNet>")
set(VST3_BUNDLE_RESOURCES_MODELS_DIR "$<TARGET_FILE_DIR:FastDPDFNet>/../Resources/models")
set(BUNDLE_NOTICES "$<TARGET_FILE_DIR:FastDPDFNet>/../Resources/licenses")
add_custom_command(TARGET FastDPDFNet POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE_NOTICES}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" "${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.md" "${BUNDLE_NOTICES}/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${vst3sdk_SOURCE_DIR}/LICENSE.txt" "${BUNDLE_NOTICES}/VST3-SDK.txt"
    VERBATIM
)
foreach(notice LICENSE ThirdPartyNotices.txt)
    if(EXISTS "${ORT_ROOT_DIR}/${notice}")
        add_custom_command(TARGET FastDPDFNet POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_ROOT_DIR}/${notice}" "${BUNDLE_NOTICES}/ONNXRuntime-${notice}"
            VERBATIM
        )
    endif()
endforeach()

foreach(ort_lib ${ORT_RUNTIME_LIBS})
    if(WIN32)
        add_custom_command(TARGET FastDPDFNet POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ort_lib}" "${VST3_BUNDLE_ARCH_DIR}/"
            COMMENT "Bundling ONNX Runtime library ${ort_lib} into FastDPDFNet.vst3"
        )
    else()
        add_custom_command(TARGET FastDPDFNet POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ort_lib}" "${VST3_BUNDLE_ARCH_DIR}/libonnxruntime.so"
            COMMENT "Bundling ONNX Runtime library into FastDPDFNet.vst3"
        )
    endif()
endforeach()

# Bundle any .onnx models present in FAST_DPDFNET_MODELS_DIR into Contents/Resources/models/
file(GLOB FAST_DPDFNET_MODEL_FILES CONFIGURE_DEPENDS "${FAST_DPDFNET_MODELS_DIR}/*.onnx")
set_property(TARGET FastDPDFNet APPEND PROPERTY LINK_DEPENDS ${FAST_DPDFNET_MODEL_FILES})
add_custom_command(TARGET FastDPDFNet POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${VST3_BUNDLE_RESOURCES_MODELS_DIR}"
    COMMAND ${CMAKE_COMMAND} -DMODELS_SRC="${FAST_DPDFNET_MODELS_DIR}" -DMODELS_DST="${VST3_BUNDLE_RESOURCES_MODELS_DIR}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_models.cmake"
    COMMENT "Bundling ONNX models into FastDPDFNet.vst3/Contents/Resources/models"
)

if(UNIX AND NOT APPLE)
    set_target_properties(FastDPDFNet PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()

# Cross-platform zip packaging target: `cmake --build build --target zip`
get_target_property(FAST_DPDFNET_BUNDLE_PATH FastDPDFNet SMTG_PLUGIN_PACKAGE_PATH)
set(FAST_DPDFNET_DIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/dist" CACHE PATH "Output directory for packaged VST3 zip archives")
set(FAST_DPDFNET_ZIP_FILE "${FAST_DPDFNET_DIST_DIR}/FastDPDFNet-${PROJECT_VERSION}-${VST3_ARCH_DIR}.zip")

add_custom_target(zip
    DEPENDS FastDPDFNet
    COMMAND ${CMAKE_COMMAND} -E make_directory "${FAST_DPDFNET_DIST_DIR}"
    COMMAND ${CMAKE_COMMAND} -E rm -f "${FAST_DPDFNET_ZIP_FILE}"
    COMMAND ${CMAKE_COMMAND} -E chdir "$<TARGET_FILE_DIR:FastDPDFNet>/../../.."
            ${CMAKE_COMMAND} -E tar cf "${FAST_DPDFNET_ZIP_FILE}" --format=zip "FastDPDFNet.vst3"
    COMMENT "Packaging FastDPDFNet.vst3 -> ${FAST_DPDFNET_ZIP_FILE}"
    VERBATIM
)

# ---------------------------------------------------------------------------
# 5. Standalone C++ CLI & Unit Tests
# ---------------------------------------------------------------------------
if(FAST_DPDFNET_BUILD_TESTS)
    enable_testing()

    add_executable(fast_dpdfnet_cli
        src/cli/main.cpp
        src/cli/wav_io.h
    )
    target_link_libraries(fast_dpdfnet_cli PRIVATE fast_dpdfnet_core)

    add_executable(fast_dpdfnet_tests
        tests/test_main.cpp
        src/cli/wav_io.h
    )
    target_link_libraries(fast_dpdfnet_tests PRIVATE fast_dpdfnet_core)

    foreach(tool_target fast_dpdfnet_cli fast_dpdfnet_tests)
        if(MSVC)
            target_compile_options(${tool_target} PRIVATE /W4 /permissive-)
            target_compile_definitions(${tool_target} PRIVATE _USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN)
        else()
            target_compile_options(${tool_target} PRIVATE -Wall -Wextra)
        endif()
        foreach(ort_lib ${ORT_RUNTIME_LIBS})
            if(WIN32)
                add_custom_command(TARGET ${tool_target} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ort_lib}" "$<TARGET_FILE_DIR:${tool_target}>/"
                )
            else()
                add_custom_command(TARGET ${tool_target} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ort_lib}" "$<TARGET_FILE_DIR:${tool_target}>/libonnxruntime.so"
                )
            endif()
        endforeach()
    endforeach()

    add_test(NAME fast_dpdfnet_unit_tests COMMAND fast_dpdfnet_tests)
    set_tests_properties(fast_dpdfnet_unit_tests PROPERTIES
        ENVIRONMENT "FAST_DPDFNET_MODEL_DIR=${FAST_DPDFNET_MODELS_DIR}"
    )
    if(EXISTS "${FAST_DPDFNET_MODELS_DIR}/dpdfnet_transparent_bt_fp32.onnx")
        add_test(NAME transparent_model COMMAND fast_dpdfnet_tests --model "${FAST_DPDFNET_MODELS_DIR}/dpdfnet_transparent_bt_fp32.onnx")
    endif()

    if(FAST_DPDFNET_RUN_VALIDATOR AND TARGET validator)
        get_target_property(FAST_DPDFNET_BUNDLE_PATH FastDPDFNet SMTG_PLUGIN_PACKAGE_PATH)
        add_test(
            NAME vst3_validator
            COMMAND $<TARGET_FILE:validator> "${FAST_DPDFNET_BUNDLE_PATH}"
        )
    endif()
endif()
