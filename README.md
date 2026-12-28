
## Automated experimental training

A branch-scoped GitHub Actions workflow prepares the repository's 22 game screenshots and the eligible color/albedo maps inside the 12 non-Blender material archives, runs a 10-epoch CPU training pass, evaluates the checkpoint against bicubic on held-out source groups, and exports/verifies 15 fixed ONNX graphs. The output is an **experimental checkpoint**, not a claim of production-quality reconstruction. HUDs present in screenshots are included as image targets; an additional HUD-region loss boost is only applied when actual HUD boxes are annotated in the generated template. The workflow artifact includes the weights, metrics, evaluation report, ONNX files and annotation template. It does not publish weights as a GitHub Release.


### Additional training-data coverage

The preparation allowlist includes plain RGB swatches in the Brick, Dirt, Tile and Wood folders of the bundled SBS_-_Tiny_Texture_Pack_2_-_512x512.zip. Those files do not identify a channel suffix, so this exception is restricted to that exact archive and those four folder names. The normal/roughness/metalness/AO/height/displacement exclusion filter still takes priority. The train/validation split groups those four swatch categories separately so the large pack is not treated as one monolithic source.
