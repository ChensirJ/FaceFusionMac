#!/usr/bin/env python3
"""
Convert Marqo NSFW classifier (nsfw_2.onnx, Apache-2.0) to native Apple Silicon
CoreML FP16 MLProgram (NSFWGuard.mlpackage) and benchmark inference latency.
"""

import os
import time
import numpy as np
import onnx
from onnx import helper, TensorProto
import torch
import coremltools as ct
from onnx2torch import convert as onnx2torch_convert


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_SRC = os.environ.get(
    "FACEFUSION_MODELS_SRC",
    os.path.expanduser("~/PycharmProjects/facefusion/.assets/models"),
)
MODELS_DST = os.environ.get(
    "FACEFUSION_MODELS_DST",
    os.path.join(PROJECT_DIR, "Models"),
)
os.makedirs(MODELS_DST, exist_ok=True)


def sanitize_onnx(onnx_path: str) -> onnx.ModelProto:
    model = onnx.load(onnx_path)
    for node in model.graph.node:
        if node.op_type == "Clip":
            while len(node.input) > 1 and node.input[-1] == "":
                node.input.pop()
            for idx in range(1, len(node.input)):
                if node.input[idx] == "":
                    cname = f"__clip_fill_{idx}_{id(node)}"
                    val = -1e9 if idx == 1 else 1e9
                    init = helper.make_tensor(cname, TensorProto.FLOAT, [], [val])
                    model.graph.initializer.append(init)
                    node.input[idx] = cname
    return model


def main():
    onnx_path = os.path.join(MODELS_SRC, "nsfw_2.onnx")
    out_path = os.path.join(MODELS_DST, "NSFWGuard.mlpackage")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"nsfw_2.onnx not found at {onnx_path}. "
            "Set FACEFUSION_MODELS_SRC to the directory containing nsfw_2.onnx."
        )

    print(f"Converting {onnx_path} -> {out_path} ...", flush=True)
    t0 = time.time()
    onnx_model = sanitize_onnx(onnx_path)
    torch_model = onnx2torch_convert(onnx_model)
    torch_model.eval()

    example = torch.randn(1, 3, 384, 384, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, example)
        ref_out = torch_model(example).numpy()

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="input", shape=(1, 3, 384, 384), dtype=np.float32)],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(out_path)
    print(f"Saved in {time.time() - t0:.1f}s -> {out_path}", flush=True)

    loaded = ct.models.MLModel(out_path, compute_units=ct.ComputeUnit.ALL)
    feed = {"input": example.numpy().astype(np.float32)}
    out = loaded.predict(feed)["output"]
    max_diff = float(np.max(np.abs(out - ref_out)))
    print(f"Numerical check vs PyTorch: max_abs_diff = {max_diff:.5f}", flush=True)

    runs = 20
    t1 = time.time()
    for _ in range(runs):
        loaded.predict(feed)
    avg_ms = (time.time() - t1) / runs * 1000.0
    print(f"Native CoreML (ALL): {avg_ms:.2f} ms ({1000.0 / avg_ms:.1f} FPS)", flush=True)


if __name__ == "__main__":
    main()
