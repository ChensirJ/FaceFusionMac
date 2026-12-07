#!/usr/bin/env python3
"""
Batch convert Milestone 2 FaceFusion processor ONNX models to native Apple Silicon FP16 CoreML (.mlpackage):
- Frame Colorizer: DeOldify
- Age Modifier: FRAN (fran.onnx)
- Lip Syncer: Wav2Lip GAN 96
- LivePortrait (Expression Restorer & Face Editor): all 6 sub-models!
"""
import os
import time
import traceback
import numpy as np
import onnx
from onnx import numpy_helper, TensorProto
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op


@register_torch_op
def less_equal(context, node):
    inputs = _get_inputs(context, node, expected=2)
    res = mb.less_equal(x=inputs[0], y=inputs[1], name=node.name)
    context.add(res)


@register_torch_op
def upsample_nearest3d(context, node):
    # inputs: [x, output_size, scales]
    inputs = _get_inputs(context, node)
    x = inputs[0]
    n, c, d, h, w = x.shape
    out_size = inputs[1].val if (len(inputs) > 1 and inputs[1] is not None and inputs[1].val is not None) else None
    scales = inputs[2].val if (len(inputs) > 2 and inputs[2] is not None and inputs[2].val is not None) else None
    if out_size is not None:
        sd, sh, sw = int(out_size[0] // d), int(out_size[1] // h), int(out_size[2] // w)
    elif scales is not None:
        sd, sh, sw = int(round(float(scales[0]))), int(round(float(scales[1]))), int(round(float(scales[2])))
    else:
        sd, sh, sw = 2, 2, 2
    # Pure MIL nearest-neighbor 3D upsample keeping ALL intermediate tensors rank <= 5!
    y = mb.reshape(x=x, shape=[n * c, d, h, w])
    if sh > 1 or sw > 1:
        y = mb.upsample_nearest_neighbor(x=y, scale_factor_height=float(sh), scale_factor_width=float(sw))
    if sd > 1:
        y = mb.reshape(x=y, shape=[n * c, d, 1, h * sh * w * sw])
        y = mb.tile(x=y, reps=[1, 1, sd, 1])
    res = mb.reshape(x=y, shape=[n, c, d * sd, h * sh, w * sw], name=node.name)
    context.add(res)

# --- Monkeypatches for onnx2torch ---
import onnx2torch.node_converters.conv as conv_mod
import onnx2torch.node_converters.pad as pad_mod
from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, OperationDescription
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node

_orig_conv_converter = conv_mod._


class DynamicConv2d(nn.Module):
    def __init__(self, strides, pads, dilations, groups):
        super().__init__()
        self.strides = tuple(strides)
        self.pads = tuple(pads)
        self.dilations = tuple(dilations)
        self.groups = int(groups)

    def forward(self, x, w, b=None):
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
        torch_module=DynamicConv2d(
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
        min_v = None
        max_v = None
        if self.has_min and idx < len(args):
            min_v = args[idx]
            idx += 1
        if self.has_max and idx < len(args):
            max_v = args[idx]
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
    from onnx2torch.utils.common import OnnxMapping
    return OperationConverterResult(
        torch_module=DynamicClip(has_min, has_max),
        onnx_mapping=OnnxMapping(inputs=tuple(inputs), outputs=node.output_values),
    )


for ver in [1, 11]:
    _CONVERTER_REGISTRY[OperationDescription(domain="", operation_type="Conv", version=ver)] = patched_conv_converter
for ver in [11, 12, 13]:
    _CONVERTER_REGISTRY[OperationDescription(domain="", operation_type="Clip", version=ver)] = patched_clip_converter

# Register Pad v18 using existing Pad v11/v13 converter
_pad11 = _CONVERTER_REGISTRY.get(OperationDescription(domain="", operation_type="Pad", version=11))
if _pad11 is not None:
    _CONVERTER_REGISTRY[OperationDescription(domain="", operation_type="Pad", version=18)] = _pad11

from onnx2torch import convert as onnx_to_torch

SRC_DIR = os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models"))
OUT_DIR = os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models"))


def sanitize_onnx(model_path: str) -> onnx.ModelProto:
    model = onnx.load(model_path)
    # 1. Promote Constant nodes to initializers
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


class SingleOutputWrapper(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, *args):
        out = self.mod(*args)
        return out[0] if isinstance(out, (tuple, list)) else out


class MultiOutputWrapper(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, *args):
        outs = self.mod(*args)
        # Ensure scalar outputs are 1D (1,) for clean CoreML export
        fixed = []
        for o in outs:
            fixed.append(o.reshape(1) if o.ndim == 0 else o)
        return tuple(fixed)


SPECS = [
    (
        "live_portrait_generator.onnx",
        "LPGenerator",
        [("feature_volume", (1, 32, 16, 64, 64)), ("source", (1, 21, 3)), ("target", (1, 21, 3))],
        ["output"],
    ),
]

results = []

for onnx_file, pkg_name, input_specs, output_names in SPECS:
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
        if len(output_names) > 1:
            wrapped = MultiOutputWrapper(torch_model).eval()
        else:
            wrapped = SingleOutputWrapper(torch_model).eval()

        dummy_inputs = []
        ct_inputs = []
        for name, shape in input_specs:
            if name == "direction":
                t = torch.tensor([0.3, 0.6], dtype=torch.float32)
            else:
                t = torch.randn(*shape, dtype=torch.float32)
            dummy_inputs.append(t)
            ct_inputs.append(ct.TensorType(name=name, shape=shape, dtype=np.float32))

        ct_outputs = [ct.TensorType(name=n, dtype=np.float32) for n in output_names]

        with torch.no_grad():
            traced = torch.jit.trace(wrapped, tuple(dummy_inputs), strict=False)

        mlmodel = ct.convert(
            traced,
            inputs=ct_inputs,
            outputs=ct_outputs,
            minimum_deployment_target=ct.target.macOS14,
            compute_precision=ct.precision.FLOAT16,
            convert_to="mlprogram",
        )
        mlmodel.save(out_path)

        loaded = ct.models.MLModel(out_path, compute_units=ct.ComputeUnit.ALL)
        feed = {
            name: (np.array([0.3, 0.6], dtype=np.float32) if name == "direction" else np.random.randn(*shape).astype(np.float32))
            for name, shape in input_specs
        }
        for _ in range(2):
            loaded.predict(feed)
        iters = 5
        tb = time.time()
        for _ in range(iters):
            out = loaded.predict(feed)
        ms = (time.time() - tb) * 1000.0 / iters
        fps = 1000.0 / ms
        shapes = {k: list(v.shape) for k, v in out.items()}
        print(f"OK {pkg_name}: {ms:.1f} ms ({fps:.1f} FPS) | outs={shapes} | conv={time.time()-t0:.1f}s", flush=True)
        results.append((pkg_name, ms, fps, "OK"))
    except Exception as e:
        print(f"FAILED {pkg_name}: {e}", flush=True)
        results.append((pkg_name, 0, 0, f"FAIL: {e}"))

print("\n================ MILESTONE 2 SUMMARY ================", flush=True)
for r in results:
    print(f"{r[0]:20s} | {r[1]:6.1f} ms | {r[2]:5.1f} FPS | {r[3]}", flush=True)
