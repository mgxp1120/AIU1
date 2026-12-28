cmake_minimum_required(VERSION 3.25)
project(AIU1Native VERSION 0.1.0 LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "The native AIU1 platform layer currently requires Windows.")
endif()

option(AIU1_ENABLE_ONNXRUNTIME "Enable ONNX Runtime inference when a native package is supplied" OFF)
set(AIU1_ORT_ROOT "" CACHE PATH "Root of the Microsoft.ML.OnnxRuntime.DirectML NuGet package")

add_library(aiu1_native_core
    src/gpu_device.cpp
    src/window_catalog.cpp
    src/graphics_capture_source.cpp
    src/onnx_runtime.cpp
)
target_include_directories(aiu1_native_core PUBLIC include)
target_compile_features(aiu1_native_core PUBLIC cxx_std_20)
target_compile_definitions(aiu1_native_core PUBLIC
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    UNICODE
    _UNICODE
    WINVER=0x0A00
    _WIN32_WINNT=0x0A00
)
target_compile_options(aiu1_native_core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
    $<$<CXX_COMPILER_ID:MSVC>:/permissive->
    $<$<CXX_COMPILER_ID:MSVC>:/Zc:__cplusplus>
    $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
)
target_link_libraries(aiu1_native_core PUBLIC d3d11 dxgi dxguid windowsapp)

if(AIU1_ENABLE_ONNXRUNTIME)
    if(NOT AIU1_ORT_ROOT)
        message(FATAL_ERROR "Set AIU1_ORT_ROOT to the extracted Microsoft.ML.OnnxRuntime.DirectML package root.")
    endif()

    find_path(AIU1_ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${AIU1_ORT_ROOT}/build/native/include"
              "${AIU1_ORT_ROOT}/include"
        REQUIRED)
    find_library(AIU1_ORT_LIBRARY onnxruntime
        HINTS "${AIU1_ORT_ROOT}/runtimes/win-x64/native"
              "${AIU1_ORT_ROOT}/lib"
        REQUIRED)
    find_file(AIU1_ORT_DLL onnxruntime.dll
        HINTS "${AIU1_ORT_ROOT}/runtimes/win-x64/native"
              "${AIU1_ORT_ROOT}/build/native"
        REQUIRED)

    target_include_directories(aiu1_native_core PRIVATE "${AIU1_ORT_INCLUDE_DIR}")
    target_compile_definitions(aiu1_native_core PRIVATE AIU1_HAS_ONNXRUNTIME=1)
    target_link_libraries(aiu1_native_core PRIVATE "${AIU1_ORT_LIBRARY}")
    set(AIU1_ORT_RUNTIME_DLL "${AIU1_ORT_DLL}" CACHE FILEPATH "ONNX Runtime DLL copied beside diagnostics")
endif()

add_executable(aiu1_diagnostics src/main.cpp)
target_link_libraries(aiu1_diagnostics PRIVATE aiu1_native_core)
if(AIU1_ORT_RUNTIME_DLL)
    add_custom_command(TARGET aiu1_diagnostics POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${AIU1_ORT_RUNTIME_DLL}" "$<TARGET_FILE_DIR:aiu1_diagnostics>")
endif()

enable_testing()
add_executable(aiu1_native_tests tests/core_tests.cpp)
target_link_libraries(aiu1_native_tests PRIVATE aiu1_native_core)

# Keep assert-based checks active in Release builds (MSVC defines NDEBUG there).
if(MSVC)
    target_compile_options(aiu1_native_tests PRIVATE /UNDEBUG)
else()
    target_compile_options(aiu1_native_tests PRIVATE -UNDEBUG)
endif()

add_test(NAME aiu1_native_core_tests COMMAND aiu1_native_tests)

# The default CI deliberately omits ONNX Runtime. Verify that the model-test
# CLI reports this condition through a non-zero exit code instead of crashing.
if(NOT AIU1_ENABLE_ONNXRUNTIME)
    add_test(
        NAME aiu1_onnx_runtime_unavailable_cli
        COMMAND aiu1_diagnostics --validate-model aiu1_missing_test_model.onnx
    )
    set_tests_properties(aiu1_onnx_runtime_unavailable_cli PROPERTIES WILL_FAIL TRUE)
endif()
