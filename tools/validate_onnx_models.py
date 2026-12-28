"""Validate every exported AIU1 ONNX graph with ONNX Runtime CPU and PyTorch parity."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make the repository package importable when this script is run by path in CI.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
import torch

from aiu1.config import POWER_LEVELS, RESOLUTION_MODES
from aiu1.inference.image import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    root = args.artifact_root
    checkpoint_path = root / "runs" / "aiu1" / "best.pt"
    model_dir = root / "runs" / "aiu1" / "onnx"
    if not checkpoint_path.is_file():
        raise SystemExit(f"Missing checkpoint: {checkpoint_path}")
    model = load_model(checkpoint_path, torch.device("cpu"))
    torch.set_num_threads(2)
    rng = np.random.default_rng(20261228)
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1

    report = {"provider": "CPUExecutionProvider", "models": [], "passed": 0}
    expected_count = len(RESOLUTION_MODES) * len(POWER_LEVELS)
    for mode_name, profile in RESOLUTION_MODES.items():
        input_shape = (1, 3, profile.input_height, profile.input_width)
        output_shape = (1, 3, profile.output_height, profile.output_width)
        sample = rng.random(input_shape, dtype=np.float32)
        sample_tensor = torch.from_numpy(sample)

        for power in POWER_LEVELS:
            path = model_dir / f"aiu1_{mode_name}_{power}.onnx"
            if not path.is_file():
                raise SystemExit(f"Missing model: {path}")
            session = ort.InferenceSession(
                str(path), sess_options=session_options, providers=["CPUExecutionProvider"]
            )
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise SystemExit(f"{path.name}: expected exactly one input and one output")
            if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
                raise SystemExit(f"{path.name}: input/output must be FP32")
            if tuple(inputs[0].shape) != input_shape:
                raise SystemExit(f"{path.name}: input shape {inputs[0].shape}, expected {input_shape}")
            if tuple(outputs[0].shape) != output_shape:
                raise SystemExit(f"{path.name}: output shape {outputs[0].shape}, expected {output_shape}")

            with torch.inference_mode():
                reference = model(
                    sample_tensor, (profile.output_height, profile.output_width), power
                ).cpu().numpy()
            actual = session.run([outputs[0].name], {inputs[0].name: sample})[0]
            if actual.shape != output_shape:
                raise SystemExit(f"{path.name}: runtime output shape {actual.shape}, expected {output_shape}")
            if not np.isfinite(actual).all():
                raise SystemExit(f"{path.name}: runtime output contains NaN/Inf")
            if actual.min() < -1e-5 or actual.max() > 1.00001:
                raise SystemExit(f"{path.name}: output escaped expected [0, 1] range")
            max_abs = float(np.max(np.abs(actual - reference)))
            mean_abs = float(np.mean(np.abs(actual - reference)))
            # ONNX Runtime and PyTorch may use different FP32 kernels for
            # resize/convolution. Require both a tight maximum-error bound and
            # a low mean error instead of bitwise-like equality.
            if max_abs > 1e-3 or mean_abs > 5e-5:
                raise SystemExit(
                    f"{path.name}: ONNX/PyTorch parity failed "
                    f"(max_abs={max_abs:.7g}, mean_abs={mean_abs:.7g}; "
                    "limits: max_abs<=1e-3, mean_abs<=5e-5)"
                )
            report["models"].append({
                "file": path.name,
                "input_shape": list(input_shape),
                "output_shape": list(output_shape),
                "max_abs_error": max_abs,
                "mean_abs_error": mean_abs,
                "min_output": float(actual.min()),
                "max_output": float(actual.max()),
            })
            report["passed"] += 1
            print(
                f"PASS {path.name}: max_abs={max_abs:.6g}, "
                f"mean_abs={mean_abs:.6g}"
            )

    if report["passed"] != expected_count:
        raise SystemExit(f"Validated {report['passed']} models; expected {expected_count}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Validated all {report['passed']} ONNX models with runtime inference and PyTorch parity.")


if __name__ == "__main__":
    main()
