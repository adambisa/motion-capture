"""Make the browser demo's copy of HandNet: same weights, but it also returns its inner layers.

    uv run python -m handnet.layers     # ../weights/hand*.onnx -> ../demo/model/

Nothing is retrained. The layers are already computed on the way to the answer;
this only lists them as outputs, so the page can draw them.
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx

ROOT = Path(__file__).parents[2]

# Output name on the page -> tensor inside the network. All are taken after a ReLU6, so 0..6.
LAYERS = {
    "stem": "/stem/stem.2/Clip_output_0",
    "s1": "/s1/s1.0/block/block.1/block.1.2/Clip_output_0",
    "s2": "/s2/s2.2/block/block.1/block.1.2/Clip_output_0",
    "s3": "/s3/s3.3/block/block.1/block.1.2/Clip_output_0",
    "s4": "/s4/s4.1/block/block.1/block.1.2/Clip_output_0",
    "up16": "/smooth.2/smooth.2.1/smooth.2.1.2/Clip_output_0",
    "up8": "/smooth.1/smooth.1.1/smooth.1.1.2/Clip_output_0",
    "up4": "/smooth.0/smooth.0.1/smooth.0.1.2/Clip_output_0",
}


def expose(source: Path, target: Path) -> None:
    model = onnx.load(str(source))
    known = {v.name: v for v in onnx.shape_inference.infer_shapes(model).graph.value_info}
    for name, tensor in LAYERS.items():
        shape = [d.dim_value for d in known[tensor].type.tensor_type.shape.dim]
        model.graph.node.append(onnx.helper.make_node("Identity", [tensor], [name]))
        model.graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        )
        print(f"  {name}: {shape}")
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def largest_difference(a: Path, b: Path, height: int, width: int) -> float:
    """Between the two networks' answers on one random image."""
    image = np.random.default_rng(0).uniform(-1, 1, (1, 3, height, width)).astype(np.float32)
    answers = []
    for path in (a, b):
        net = cv2.dnn.readNetFromONNX(str(path))
        net.setInput(image)
        answers.append(net.forward("out"))
    return float(np.abs(answers[0] - answers[1]).max())


if __name__ == "__main__":
    out = ROOT / "demo" / "model"
    out.mkdir(parents=True, exist_ok=True)
    for name, size in (("hand.onnx", (192, 256)), ("hand_portrait.onnx", (256, 192))):
        source = ROOT / "weights" / name
        print(name)
        expose(source, out / name)
        difference = largest_difference(source, out / name, *size)
        print(f"  largest change in the answer: {difference:.1e}")
        if difference > 1e-5:
            raise SystemExit("the copy gives a different answer")
    shutil.copy(ROOT / "weights" / "LICENSE", out / "LICENSE")
