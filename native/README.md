# AIU1 native core

This is the first native Windows foundation, not yet the real-time upscaler.

## Included

- C++20 profile definitions mirroring the Python contract (3 fixed resolution modes, 5 AI power levels).
- A bounded, thread-safe latest-frame queue. When the producer gets ahead, the queue drops the oldest pending item to bound latency.
- DXGI adapter enumeration with vendor identification (AMD/NVIDIA/Intel) and an actual D3D11 device-creation attempt per hardware adapter.
- Win32 enumeration of visible candidate target windows, with title, process ID and client dimensions.
- A diagnostics executable that reports profiles, adapter names, dedicated VRAM, D3D11 availability and candidate windows.
- CMake/CTest native tests.

## Build (Visual Studio 2022)

~~~powershell
cmake -S native -B build -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
.\build\Release\aiu1_diagnostics.exe
~~~

## Not yet included

No Windows.Graphics.Capture, Desktop Duplication, D3D11/D3D12 frame sharing, ONNX Runtime, DirectML/Windows ML, GPU-resident inference, Qt/QML UI, or game presentation is wired at this stage. DXGI discovery, D3D11 device creation and window enumeration are hardware/window diagnostics, not proof that the neural model runs on the GPU.
