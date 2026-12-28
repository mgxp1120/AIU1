from pathlib import Path
import onnx
import torch
from torch import nn
from aiu1.models import AIU1Net

class TinyExport(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AIU1Net(channels=8)
    def forward(self, image):
        return self.model(image, (32, 32), "Equilibrada")

def test_exported_graph_is_valid_onnx(tmp_path: Path):
    model = TinyExport().eval()
    source = torch.rand(1, 3, 24, 24)
    target = tmp_path / "aiu1_smoke.onnx"
    torch.onnx.export(
        model, (source,), str(target),
        input_names=["image"], output_names=["upscaled"],
        opset_version=18, dynamo=False,
    )
    graph = onnx.load(str(target))
    onnx.checker.check_model(graph)
    assert graph.graph.input[0].name == "image"
    assert graph.graph.output[0].name == "upscaled"
