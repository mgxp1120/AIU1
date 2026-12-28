cmake_minimum_required(VERSION 3.25)
project(AIU1Native VERSION 0.3.0 LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "The native AIU1 platform layer currently requires Windows.")
endif()

option(AIU1_ENABLE_ONNXRUNTIME "Enable ONNX Runtime inference when a native package is supplied" OFF)
option(AIU1_BUILD_GUI "Build the Qt 6/QML desktop interface" ON)
set(AIU1_ORT_ROOT "" CACHE PATH "Root of the Microsoft.ML.OnnxRuntime.DirectML NuGet package")

add_library(aiu1_native_core
    src/gpu_device.cpp
    src/window_catalog.cpp
    src/graphics_capture_source.cpp
    src/onnx_runtime.cpp
    src/temporal_reconstructor.cpp
)
target_include_directories(aiu1_native_core PUBLIC include)
target_compile_features(aiu1_native_core PUBLIC cxx_std_20)
target_compile_definitions(aiu1_native_core PUBLIC
    WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE
    WINVER=0x0A00 _WIN32_WINNT=0x0A00
)
target_compile_options(aiu1_native_core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
    $<$<CXX_COMPILER_ID:MSVC>:/permissive->
    $<$<CXX_COMPILER_ID:MSVC>:/Zc:__cplusplus>
    $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
)
target_link_libraries(aiu1_native_core PUBLIC d3d11 dxgi dxguid windowsapp)

set(AIU1_ORT_RUNTIME_DLLS "")
if(AIU1_ENABLE_ONNXRUNTIME)
    if(NOT AIU1_ORT_ROOT)
        message(FATAL_ERROR "Set AIU1_ORT_ROOT to the extracted Microsoft.ML.OnnxRuntime.DirectML package root.")
    endif()
    find_path(AIU1_ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${AIU1_ORT_ROOT}/build/native/include" "${AIU1_ORT_ROOT}/include" REQUIRED)
    find_library(AIU1_ORT_LIBRARY onnxruntime
        HINTS "${AIU1_ORT_ROOT}/runtimes/win-x64/native" "${AIU1_ORT_ROOT}/lib" REQUIRED)
    find_file(AIU1_ORT_DLL onnxruntime.dll
        HINTS "${AIU1_ORT_ROOT}/runtimes/win-x64/native" "${AIU1_ORT_ROOT}/build/native" REQUIRED)
    target_include_directories(aiu1_native_core PRIVATE "${AIU1_ORT_INCLUDE_DIR}")
    target_compile_definitions(aiu1_native_core PUBLIC AIU1_HAS_ONNXRUNTIME=1)
    target_link_libraries(aiu1_native_core PRIVATE "${AIU1_ORT_LIBRARY}")

    # DirectML's EP and supporting native libraries may be separate DLLs.
    file(GLOB AIU1_ORT_RUNTIME_DLLS CONFIGURE_DEPENDS
        "${AIU1_ORT_ROOT}/runtimes/win-x64/native/*.dll")
    if(NOT AIU1_ORT_RUNTIME_DLLS)
        message(FATAL_ERROR "No x64 ONNX Runtime DLLs found under ${AIU1_ORT_ROOT}/runtimes/win-x64/native")
    endif()
    file(GLOB AIU1_DIRECTML_PACKAGES LIST_DIRECTORIES true
        "${AIU1_ORT_ROOT}/../Microsoft.AI.DirectML.*")
    foreach(package_dir IN LISTS AIU1_DIRECTML_PACKAGES)
        file(GLOB directml_dlls
            "${package_dir}/bin/x64-win/*.dll"
            "${package_dir}/runtimes/win-x64/native/*.dll")
        list(APPEND AIU1_ORT_RUNTIME_DLLS ${directml_dlls})
    endforeach()
    list(REMOVE_DUPLICATES AIU1_ORT_RUNTIME_DLLS)
endif()

function(aiu1_copy_ort_runtime target_name)
    if(AIU1_ENABLE_ONNXRUNTIME)
        foreach(runtime_dll IN LISTS AIU1_ORT_RUNTIME_DLLS)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${runtime_dll}" "$<TARGET_FILE_DIR:${target_name}>"
                VERBATIM)
        endforeach()
    endif()
endfunction()

add_executable(aiu1_diagnostics src/main.cpp)
target_link_libraries(aiu1_diagnostics PRIVATE aiu1_native_core)
aiu1_copy_ort_runtime(aiu1_diagnostics)

enable_testing()
add_executable(aiu1_native_tests tests/core_tests.cpp)
target_link_libraries(aiu1_native_tests PRIVATE aiu1_native_core)
if(MSVC)
    target_compile_options(aiu1_native_tests PRIVATE /UNDEBUG)
else()
    target_compile_options(aiu1_native_tests PRIVATE -UNDEBUG)
endif()
add_test(NAME aiu1_native_core_tests COMMAND aiu1_native_tests)
if(NOT AIU1_ENABLE_ONNXRUNTIME)
    add_test(NAME aiu1_onnx_runtime_unavailable_cli
        COMMAND aiu1_diagnostics --validate-model aiu1_missing_test_model.onnx)
    set_tests_properties(aiu1_onnx_runtime_unavailable_cli PROPERTIES WILL_FAIL TRUE)
endif()

if(AIU1_BUILD_GUI)
    find_package(Qt6 6.8 REQUIRED COMPONENTS Quick QuickControls2)
    qt_standard_project_setup(REQUIRES 6.8)
    qt_add_executable(aiu1_app WIN32
        src/qt_main.cpp
        src/app_controller.cpp
        src/overlay_presenter.cpp
        include/aiu1/app_controller.hpp
        include/aiu1/overlay_presenter.hpp
    )
    qt_add_qml_module(aiu1_app
        URI AIU1
        VERSION 1.0
        QML_FILES qml/Main.qml
    )
    target_include_directories(aiu1_app PRIVATE include)
    target_link_libraries(aiu1_app PRIVATE
        aiu1_native_core
        Qt6::Quick
        Qt6::QuickControls2
    )
    aiu1_copy_ort_runtime(aiu1_app)
endif()
