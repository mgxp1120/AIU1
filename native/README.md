# AIU1 native core

This is the native Windows foundation for the future real-time upscaler.

## Included

- C++20 profile definitions mirroring the Python contract (3 fixed resolution modes, 5 AI power levels).
- A bounded latest-frame queue. Stale pending frames can be explicitly discarded before inference.
- DXGI adapter enumeration, vendor identification (AMD/NVIDIA/Intel), dedicated VRAM query and D3D11 device creation checks.
- Win32 enumeration of visible candidate target windows with title, PID and client dimensions.
- Windows.Graphics.Capture source for a selected HWND. It uses a free-threaded frame pool and exposes the captured D3D11 texture while retaining the frame object. No CPU pixel readback is performed by the capture layer.
- CMake/CTest native tests and a diagnostics executable.
- An optional ONNX Runtime inference wrapper with DirectML-first/CPU fallback selection.

## Build (Visual Studio 2022 or later)

~~~powershell
cmake -S native -B build -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
.\build\Release\aiu1_diagnostics.exe
~~~

## Validate an exported model

After configuring the optional ONNX Runtime package, the diagnostics tool can load a model, inspect its IO tensor contract and run one synthetic inference:

~~~powershell
.\build\Release\aiu1_diagnostics.exe --validate-model .\exported\aiu1_Qualidade_Alta.onnx
~~~

To request a DirectML adapter (use an index reported by the normal diagnostics output):

~~~powershell
.\build\Release\aiu1_diagnostics.exe --validate-model .\exported\aiu1_Qualidade_Alta.onnx --directml-adapter 0
~~~

When the model has dynamic spatial dimensions, the one-shot validation uses the 1280×720 quality input. The command prints the selected backend, IO names/shapes and inference time. A DirectML initialization failure is reported and falls back to CPU.

## Capture requirements and limitations

- Windows 10 version 1903 (build 18362) or newer for HWND-based GraphicsCaptureItem creation.
- The caller must initialize WinRT/COM on the thread that calls start.
- The selected HWND must be valid and have a non-zero client size. Minimized/closed windows are not reliable capture targets.
- The returned texture is a capture-pool resource kept alive by the CapturedD3D11Frame frame handle. Consumers must release frames promptly; the queue is bounded to two pending frames and wait_get_latest drops older queued frames.
- This capture layer does not yet resize/present a destination swap chain, run ONNX inference for each captured frame, or make the game render at a chosen internal resolution. The game must be configured separately.
- Anti-cheat protected and exclusive-fullscreen behavior remains game/OS dependent; no injection or hooks are used.

## ONNX Runtime inference layer

OnnxRuntimeEngine supports one FP32 NCHW RGB input and one FP32 NCHW RGB output. When a DirectML adapter index is supplied, it attempts DirectML session creation first and falls back to CPU if provider/session creation fails. It records exported tensor names and shapes, validates the model contract at load time, and rejects fixed-shape mismatches before inference.

The exported PyTorch graphs use input name "image" and output name "upscaled". The native engine validates batch-one NCHW RGB layout, FP32 type and static shape compatibility. Model dimensions may be dynamic where the exporter declares them dynamic.

The first implementation uses CPU-backed input/output tensors. DirectML may accelerate graph execution, but this is not a GPU-resident zero-copy pipeline; frame readback, input normalization, output upload and presentation are not yet connected.

The default CI build compiles the explicit unavailable-runtime stub so the native platform layer remains buildable without bundling third-party binaries. To enable real ONNX inference, extract the official Microsoft.ML.OnnxRuntime.DirectML NuGet package and configure:

~~~powershell
cmake -S native -B build -A x64 -DAIU1_ENABLE_ONNXRUNTIME=ON -DAIU1_ORT_ROOT="C:/path/to/extracted/package"
cmake --build build --config Release --parallel
~~~

The package's native include, import library and runtime DLL must be present under the expected NuGet layout. This option is deliberately explicit: no unverified runtime binary is downloaded or silently bundled by the project.
