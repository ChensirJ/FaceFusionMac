#!/usr/bin/env python3
"""
Batch convert Milestone 1 FaceFusion processor ONNX models to native Apple Silicon FP16 CoreML (.mlpackage)
and benchmark each one on the local Apple M5 Neural Engine / GPU.
"""
import os
import sys
import time
import traceback
import numpy as np
import onnx
from onnx import numpy_helper, TensorProto
import torch
import torch.nn as nn
from onnx2torch import convert as onnx_to_torch
import coremltools as ct

SRC_DIR = os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models"))
OUT_DIR = os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models"))
os.makedirs(OUT_DIR, exist_ok=True)


def sanitize_onnx(model_path: str) -> onnx.ModelProto:
    model = onnx.load(model_path)

    # 1. Promote ALL Constant nodes to graph initializers (fixes onnx2torch ValueType.UNKNOWN & Clip dynamic min/max)
    new_nodes = []
    existing_inits = {init.name for init in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            out_name = node.output[0]
            arr = None
            for attr in node.attribute:
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t)
                elif attr.name == "value_float":
                    arr = np.array(attr.f, dtype=np.float32)
                elif attr.name == "value_floats":
                    arr = np.array(attr.floats, dtype=np.float32)
                elif attr.name == "value_int":
                    arr = np.array(attr.i, dtype=np.int64)
                elif attr.name == "value_ints":
                    arr = np.array(attr.ints, dtype=np.int64)
            if arr is not None:
                if arr.dtype == np.float16:
                    arr = arr.astype(np.float32)
                if out_name not in existing_inits:
                    model.graph.initializer.append(numpy_helper.from_array(arr, name=out_name))
                    existing_inits.add(out_name)
                continue
        new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    # 2. Upcast FP16 initializers to FP32
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))

    # 3. Fix Cast FP16 -> FP32, empty Clip inputs, Reshape allowzero=1
    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
        elif node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero" and attr.i == 1:
                    attr.i = 0
        elif node.op_type == "Clip":
            if len(node.input) >= 2 and node.input[1] == "":
                name = f"{node.name}_min_const"
                model.graph.initializer.append(
                    numpy_helper.from_array(np.array(-1e9, dtype=np.float32), name=name)
                )
                node.input[1] = name
            if len(node.input) >= 3 and node.input[2] == "":
                name = f"{node.name}_max_const"
                model.graph.initializer.append(
                    numpy_helper.from_array(np.array(1e9, dtype=np.float32), name=name)
                )
                node.input[2] = name

    # 4. Remove initializers from graph.input
    init_names = {init.name for init in model.graph.initializer}
    real_inputs = [inp for inp in model.graph.input if inp.name not in init_names]
    del model.graph.input[:]
    model.graph.input.extend(real_inputs)
    for inp in model.graph.input:
        if inp.type.tensor_type.elem_type == TensorProto.FLOAT16:
            inp.type.tensor_type.elem_type = TensorProto.FLOAT

    return model


class SingleOutputWrapper(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, *args):
        out = self.mod(*args)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


class CodeFormerWrapper(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x, weight):
        out = self.mod(x, weight.squeeze(0))
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


SPECS = [
    ("gfpgan_1.4.onnx", "GFPGAN14", [("input", (1, 3, 512, 512))], "single"),
    ("codeformer.onnx", "CodeFormer", [("input", (1, 3, 512, 512)), ("weight", (1,))], "codeformer"),
    ("modnet.onnx", "MODNet", [("input", (1, 3, 512, 512))], "single"),
    ("rmbg_1.4.onnx", "RMBG14", [("input", (1, 3, 1024, 1024))], "single"),
    ("real_esrgan_x2.onnx", "RealESRGANx2", [("input", (1, 3, 256, 256))], "single"),
    ("fran.onnx", "FRANAge", [("target", (1, 3, 512, 512)), ("direction", (2,))], "single"),
    ("deoldify.onnx", "DeOldify", [("input", (1, 3, 256, 256))], "single"),
    ("bisenet_resnet_34.onnx", "FaceParser", [("input", (1, 3, 512, 512))], "single"),
    ("xseg_2.onnx", "XSeg2", [("input", (1, 256, 256, 3))], "single"),
]

results = []

for onnx_file, pkg_name, input_specs, kind in SPECS:
    out_path = os.path.join(OUT_DIR, f"{pkg_name}.mlpackage")
    src_path = os.path.join(SRC_DIR, onnx_file)
    print(f"\n=== Converting {onnx_file} -> {pkg_name}.mlpackage ===", flush=True)
    if not os.path.exists(src_path):
        print(f"SKIP: {src_path} not found", flush=True)
        continue
    if os.path.exists(out_path):
        print(f"SKIP: {out_path} already exists", flush=True)
        continue
    try:
        t0 = time.time()
        onnx_model = sanitize_onnx(src_path)
        torch_model = onnx_to_torch(onnx_model).eval()
        if kind == "codeformer":
            wrapped = CodeFormerWrapper(torch_model).eval()
        else:
            wrapped = SingleOutputWrapper(torch_model).eval()

        dummy_inputs = []
        ct_inputs = []
        for name, shape in input_specs:
            if name == "weight":
                t = torch.tensor([0.5], dtype=torch.float32)
            elif name == "direction":
                t = torch.tensor([0.3, 0.5], dtype=torch.float32)
            else:
                t = torch.randn(*shape, dtype=torch.float32)
            dummy_inputs.append(t)
            ct_inputs.append(ct.TensorType(name=name, shape=shape, dtype=np.float32))

        with torch.no_grad():
            traced = torch.jit.trace(wrapped, tuple(dummy_inputs), strict=False)

        mlmodel = ct.convert(
            traced,
            inputs=ct_inputs,
            outputs=[ct.TensorType(name="output", dtype=np.float32)],
            minimum_deployment_target=ct.target.macOS14,
            compute_precision=ct.precision.FLOAT16,
            convert_to="mlprogram",
        )
        mlmodel.save(out_path)

        loaded = ct.models.MLModel(out_path, compute_units=ct.ComputeUnit.ALL)
        feed = {}
        for name, shape in input_specs:
            if name == "weight":
                feed[name] = np.array([0.5], dtype=np.float32)
            elif name == "direction":
                feed[name] = np.array([0.3, 0.5], dtype=np.float32)
            else:
                feed[name] = np.random.randn(*shape).astype(np.float32)
        for _ in range(2):
            loaded.predict(feed)
        iters = 5
        tb = time.time()
        for _ in range(iters):
            out = loaded.predict(feed)
        ms = (time.time() - tb) * 1000.0 / iters
        fps = 1000.0 / ms
        out_shape = list(out["output"].shape)
        print(f"OK {pkg_name}: {ms:.1f} ms ({fps:.1f} FPS) | out={out_shape} | conv={time.time()-t0:.1f}s", flush=True)
        results.append((pkg_name, ms, fps, out_shape, "OK"))
    except Exception as e:
        print(f"FAILED {pkg_name}: {e}", flush=True)
        results.append((pkg_name, 0, 0, [], f"FAIL: {e}"))

print("\n================ SUMMARY ================", flush=True)
for r in results:
    print(f"{r[0]:16s} | {r[1]:6.1f} ms | {r[2]:5.1f} FPS | out={r[3]} | {r[4]}", flush=True)
