#!/usr/bin/env python3
"""
Convert DeOldify (Frame Colorizer) and StyleGANEX Age (Age Modifier) to native FP16 CoreML.
"""
import os
import time
import numpy as np
import onnx
from onnx import numpy_helper, TensorProto
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

import onnx2torch.node_converters.conv as conv_mod
from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, OperationDescription
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OperationConverterResult, OnnxMapping, onnx_mapping_from_node

_orig_conv_converter = conv_mod._


class DynamicConv(nn.Module):
    def __init__(self, strides, pads, dilations, groups):
        super().__init__()
        self.strides = tuple(strides)
        self.pads = tuple(pads)
        self.dilations = tuple(dilations)
        self.groups = int(groups)

    def forward(self, x, w, b=None):
        if x.ndim == 3:
            # 1D Conv (e.g. DeOldify SelfAttention!)
            s = self.strides[0] if len(self.strides) >= 1 else 1
            d = self.dilations[0] if len(self.dilations) >= 1 else 1
            p = self.pads[0] if len(self.pads) >= 1 else 0
            return F.conv1d(x, w, b, stride=s, padding=p, dilation=d, groups=self.groups)
        if len(self.pads) == 4:
            pt, pl, pb, pr = self.pads
            if pt == pb and pl == pr:
                return F.conv2d(x, w, b, stride=self.strides, padding=(pt, pl), dilation=self.dilations, groups=self.groups)
            x = F.pad(x, (pl, pr, pt, pb))
            return F.conv2d(x, w, b, stride=self.strides, padding=0, dilation=self.dilations, groups=self.groups)
        return F.conv2d(x, w, b, stride=self.strides, padding=self.pads, dilation=self.dilations, groups=self.groups)


def patched_conv_converter(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    weights_name = node.input_values[1]
    if weights_name in graph.initializers:
        return _orig_conv_converter(node, graph)
    attrs = node.attributes
    return OperationConverterResult(
        torch_module=DynamicConv(
            attrs.get("strides", [1, 1]),
            attrs.get("pads", [0, 0, 0, 0]),
            attrs.get("dilations", [1, 1]),
            attrs.get("group", 1),
        ),
        onnx_mapping=onnx_mapping_from_node(node),
    )


class DynamicClip(nn.Module):
    def __init__(self, has_min: bool, has_max: bool):
        super().__init__()
        self.has_min = has_min
        self.has_max = has_max

    def forward(self, *args):
        x = args[0]
        idx = 1
        min_v = args[idx] if self.has_min and idx < len(args) else None
        if self.has_min:
            idx += 1
        max_v = args[idx] if self.has_max and idx < len(args) else None
        if min_v is not None and max_v is not None:
            return torch.clamp(x, min=min_v, max=max_v)
        elif min_v is not None:
            return torch.clamp(x, min=min_v)
        elif max_v is not None:
            return torch.clamp(x, max=max_v)
        return x


def patched_clip_converter(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    inputs = [v for v in node.input_values if v != ""]
    has_min = len(node.input_values) >= 2 and node.input_values[1] != ""
    has_max = len(node.input_values) >= 3 and node.input_values[2] != ""
    return OperationConverterResult(
        torch_module=DynamicClip(has_min, has_max),
        onnx_mapping=OnnxMapping(inputs=tuple(inputs), outputs=node.output_values),
    )


for ver in [1, 11]:
    _CONVERTER_REGISTRY[OperationDescription(domain="", operation_type="Conv", version=ver)] = patched_conv_converter
for ver in [11, 12, 13]:
    _CONVERTER_REGISTRY[OperationDescription(domain="", operation_type="Clip", version=ver)] = patched_clip_converter

from onnx2torch import convert as onnx_to_torch

SRC_DIR = os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models"))
OUT_DIR = os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models"))


def sanitize_onnx(model_path: str) -> onnx.ModelProto:
    model = onnx.load(model_path)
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

    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))

    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
        elif node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero" and attr.i == 1:
                    attr.i = 0

    init_names = {init.name for init in model.graph.initializer}
    real_inputs = [inp for inp in model.graph.input if inp.name not in init_names]
    del model.graph.input[:]
    model.graph.input.extend(real_inputs)
    for inp in model.graph.input:
        if inp.type.tensor_type.elem_type == TensorProto.FLOAT16:
            inp.type.tensor_type.elem_type = TensorProto.FLOAT
    return model


class SingleOut(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, *args):
        out = self.mod(*args)
        return out[0] if isinstance(out, (tuple, list)) else out


class StyleGANEXAgeWrapper(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, target_with_background, target, direction):
        # direction passed as (1,) float32 -> squeeze to scalar
        out = self.mod(target_with_background, target, direction.squeeze(0))
        return out[0] if isinstance(out, (tuple, list)) else out


SPECS = [
    ("deoldify.onnx", "DeOldify", [("input", (1, 3, 256, 256))], "single"),
    (
        "styleganex_age.onnx",
        "StyleGANEXAge",
        [("target_with_background", (1, 3, 384, 384)), ("target", (1, 3, 256, 256)), ("direction", (1,))],
        "age",
    ),
]

for onnx_file, pkg_name, input_specs, kind in SPECS:
    out_path = os.path.join(OUT_DIR, f"{pkg_name}.mlpackage")
    src_path = os.path.join(SRC_DIR, onnx_file)
    print(f"\n=== Converting {onnx_file} -> {pkg_name}.mlpackage ===", flush=True)
    if os.path.exists(out_path):
        print(f"SKIP: {out_path} exists", flush=True)
        continue
    try:
        t0 = time.time()
        onnx_model = sanitize_onnx(src_path)
        torch_model = onnx_to_torch(onnx_model).eval()
        wrapped = StyleGANEXAgeWrapper(torch_model).eval() if kind == "age" else SingleOut(torch_model).eval()
        dummy_inputs = [
            torch.tensor([0.5], dtype=torch.float32) if name == "direction" else torch.randn(*shape, dtype=torch.float32)
            for name, shape in input_specs
        ]
        ct_inputs = [ct.TensorType(name=name, shape=shape, dtype=np.float32) for name, shape in input_specs]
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
        feed = {
            name: (np.array([0.5], dtype=np.float32) if name == "direction" else np.random.randn(*shape).astype(np.float32))
            for name, shape in input_specs
        }
        for _ in range(2):
            loaded.predict(feed)
        tb = time.time()
        for _ in range(3):
            out = loaded.predict(feed)
        ms = (time.time() - tb) * 1000.0 / 3.0
        print(f"OK {pkg_name}: {ms:.1f} ms ({1000.0/ms:.1f} FPS) | out={list(out['output'].shape)} | conv={time.time()-t0:.1f}s", flush=True)
    except Exception as e:
        print(f"FAILED {pkg_name}: {e}", flush=True)
