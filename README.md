
## Automated experimental training

A branch-scoped GitHub Actions workflow prepares the repository's 22 game screenshots and the eligible color/albedo maps inside the 12 non-Blender material archives, runs a 10-epoch CPU training pass, evaluates the checkpoint against bicubic on held-out source groups, and exports/verifies 15 fixed ONNX graphs. The output is an **experimental checkpoint**, not a claim of production-quality reconstruction. HUDs present in screenshots are included as image targets; an additional HUD-region loss boost is only applied when actual HUD boxes are annotated in the generated template. The workflow artifact includes the weights, metrics, evaluation report, ONNX files and annotation template. It does not publish weights as a GitHub Release.
