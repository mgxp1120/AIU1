# AIU1 — neural upscaler foundation

AIU1 is under active development. This branch has a PyTorch model/training pipeline, a Windows C++20 capture foundation, an optional ONNX Runtime wrapper and the first Qt 6/QML control interface. It is not yet a complete real-time game upscaler.

## Implemented

- Custom spatial PyTorch SR network, AdamW training, EMA checkpoints, PSNR/SSIM metrics and still-image inference.
- Three resolution profiles and five neural power settings.
- Local dataset preparation for the repository's screenshots and PBR material packs; safe color/albedo filtering and optional HUD-region loss weighting.
- C++20 DXGI/GPU and window discovery, Windows.Graphics.Capture source, bounded frame queue and an optional ONNX Runtime DirectML/CPU wrapper.
- Qt 6/QML desktop preview with resolution/power controls, GPU/window diagnostics, ONNX file selection and model validation by a synthetic inference run.
- Windows MSVC, native CTest and Python CI.

## Your images and materials

The repository contains 22 JFIF game screenshots and 14 material ZIP files. They have not yet been used to train model weights. The local preparation tool creates a derived dataset without modifying source archives. Only RGB albedo/color/diffuse/emission maps are accepted by default; normal, roughness, metallic, height/displacement, AO and packed data maps are excluded. Blender scene packs need a separate render/export step.

Run from the repository root:

~~~powershell
python -m pip install -r requirements-train.txt
python tools/prepare_training_data.py --assets-root "Imagens e modelos pra IA" --catalog assets/catalog.json --output datasets/aiu1
~~~

The generated report shows how many screenshots and albedo maps were accepted. Edit datasets/aiu1/hud_annotations.template.json to add normalized [x, y, width, height] boxes around actual HUD, crosshair, minimap and text regions, then rerun with --hud-annotations. The loss weights annotated HUD pixels more heavily (default 4×). No UI-region coordinates are invented from tags alone.

High-quality source images are paired online with synthetic low-quality versions (downsampling, blur, noise and color variation) during training. These are synthetic pairs, not captures of the same scene at two actual game settings. A few dozen references are useful for a first smoke test, not enough to claim general-purpose production quality.

Start a conservative CPU training run:

~~~powershell
python -m aiu1.training.train --data-dir datasets/aiu1 --output-dir runs/aiu1 --epochs 20 --batch-size 2 --patch-size 192 --device cpu --hud-weight 4
~~~

A Radeon RX 560 is not a CUDA device. The current PyTorch training script uses CPU unless a compatible training backend is added and verified. Do not assume DirectML inference also enables DirectML training. Check metrics and compare outputs before treating a checkpoint as usable.

After training:

~~~powershell
python -m aiu1.inference.image --checkpoint runs/aiu1/best.pt --input frame.png --output output.png --mode Qualidade --power Alta
python -m aiu1.inference.export_onnx --checkpoint runs/aiu1/best.pt --output-dir exported
~~~

## Qt desktop preview

Install Qt 6.8 with Quick, Quick Controls 2 and Quick Dialogs, then build:

~~~powershell
cmake -S native -B build/native -A x64 -DAIU1_BUILD_GUI=ON
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release --output-on-failure
.\\build\\native\\Release\\aiu1_app.exe
~~~

The UI can select the three resolution modes and five AI power levels, display GPU/window diagnostics, select an ONNX file and run a synthetic model-validation inference if ONNX Runtime is compiled in. The "start processing" action is intentionally disabled for now.

## Still missing before real-time upscaling

The HWND capture source is not yet connected to D3D texture preprocessing, per-frame ONNX inference and a presentation swap chain. The first ONNX wrapper still uses CPU-backed tensors; GPU-resident zero-copy processing, temporal reconstruction, real HUD-preservation at runtime and frame pacing are not implemented. The interface is a working control/diagnostic preview, not yet an active in-game overlay or replacement display.

There are no trained weights in this commit, and no FPS/latency claims have been measured on a physical RX 560. The Windows workflow builds and packages the Qt UI preview as an Actions artifact; that artifact is a preview app, not the finished upscaler.
