#!/usr/bin/env python3
"""
将 FaceFusion 的 ONNX 模型（ArcFace / CrossFace / SimSwap 256）
转换为苹果原生 CoreML FP16 MLProgram (.mlpackage) 并实测本机 M5 帧率。
"""

import os
import time
import numpy as np
import onnx
from onnx import helper, TensorProto
import torch
import coremltools as ct
from onnx2torch import convert as onnx2torch_convert


MODELS_SRC = os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models"))
MODELS_DST = os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models"))
os.makedirs(MODELS_DST, exist_ok=True)


def sanitize_onnx(onnx_path: str) -> onnx.ModelProto:
    model = onnx.load(onnx_path)
    # Fix Clip nodes with empty string '' optional min/max inputs for onnx2torch
    for node in model.graph.node:
        if node.op_type == 'Clip':
            while len(node.input) > 1 and node.input[-1] == '':
                node.input.pop()
            for idx in range(1, len(node.input)):
                if node.input[idx] == '':
                    cname = f'__clip_fill_{idx}_{id(node)}'
                    val = -1e9 if idx == 1 else 1e9
                    init = helper.make_tensor(cname, TensorProto.FLOAT, [], [val])
                    model.graph.initializer.append(init)
                    node.input[idx] = cname
    return model


def convert_and_benchmark(name: str, onnx_name: str, example_inputs, ct_inputs, ct_outputs, compute_units=ct.ComputeUnit.ALL):
    onnx_path = os.path.join(MODELS_SRC, onnx_name)
    out_path = os.path.join(MODELS_DST, f'{name}.mlpackage')
    print(f'\n=== Converting {onnx_name} -> {name}.mlpackage ===', flush=True)

    t0 = time.time()
    onnx_model = sanitize_onnx(onnx_path)
    torch_model = onnx2torch_convert(onnx_model)
    torch_model.eval()

    with torch.no_grad():
        traced = torch.jit.trace(torch_model, example_inputs)

    mlmodel = ct.convert(
        traced,
        convert_to='mlprogram',
        inputs=ct_inputs,
        outputs=ct_outputs,
        compute_precision=ct.precision.FLOAT16,
        compute_units=compute_units,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(out_path)
    print(f'  Saved in {time.time() - t0:.1f}s -> {out_path}', flush=True)

    # Benchmark native CoreML prediction
    loaded = ct.models.MLModel(out_path, compute_units=compute_units)
    feed = {}
    for inp, ex in zip(ct_inputs, example_inputs if isinstance(example_inputs, tuple) else (example_inputs,)):
        feed[inp.name] = ex.numpy().astype(np.float32)

    # Warmup
    loaded.predict(feed)
    t1 = time.time()
    runs = 20
    for _ in range(runs):
        out = loaded.predict(feed)
    avg = (time.time() - t1) / runs
    out_shapes = {k: np.asarray(v).shape for k, v in out.items()}
    print(f'  Native CoreML ({compute_units.name}): {avg*1000:.2f} ms  ({1/avg:.1f} FPS) | outputs={out_shapes}', flush=True)
    return avg


def main():
    # 1. ArcFace (1, 3, 112, 112) -> (1, 512)
    convert_and_benchmark(
        'ArcFace',
        'arcface_w600k_r50.onnx',
        torch.zeros(1, 3, 112, 112, dtype=torch.float32),
        [ct.TensorType(name='input', shape=(1, 3, 112, 112), dtype=np.float32)],
        [ct.TensorType(name='output', dtype=np.float32)],
    )

    # 2. CrossFaceSimSwap (1, 512) -> (1, 512)
    convert_and_benchmark(
        'CrossFaceSimSwap',
        'crossface_simswap.onnx',
        torch.zeros(1, 512, dtype=torch.float32),
        [ct.TensorType(name='input', shape=(1, 512), dtype=np.float32)],
        [ct.TensorType(name='output', dtype=np.float32)],
    )

    # 3. SimSwap256: target (1, 3, 256, 256), source (1, 512) -> output (1, 3, 256, 256)
    convert_and_benchmark(
        'SimSwap256',
        'simswap_256.onnx',
        (torch.zeros(1, 3, 256, 256, dtype=torch.float32), torch.zeros(1, 512, dtype=torch.float32)),
        [
            ct.TensorType(name='target', shape=(1, 3, 256, 256), dtype=np.float32),
            ct.TensorType(name='source', shape=(1, 512), dtype=np.float32),
        ],
        [ct.TensorType(name='output', dtype=np.float32)],
    )


if __name__ == '__main__':
    main()
