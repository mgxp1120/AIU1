cmake_minimum_required(VERSION 3.25)
project(AIU1Native VERSION 0.1.0 LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "The native AIU1 platform layer currently requires Windows.")
endif()

add_library(aiu1_native_core
    src/gpu_device.cpp
    src/window_catalog.cpp
    src/graphics_capture_source.cpp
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

add_executable(aiu1_diagnostics src/main.cpp)
target_link_libraries(aiu1_diagnostics PRIVATE aiu1_native_core)

enable_testing()
add_executable(aiu1_native_tests tests/core_tests.cpp)
target_link_libraries(aiu1_native_tests PRIVATE aiu1_native_core)
add_test(NAME aiu1_native_core_tests COMMAND aiu1_native_tests)
