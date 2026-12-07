#!/usr/bin/env python3
"""
Convert LivePortrait Generator (LPGenerator) with coremltools `less_equal` Torch op registration.
"""
import os
import time
import numpy as np
import onnx
from onnx import numpy_helper, TensorProto
import torch
import torch.nn as nn
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op
from onnx2torch import convert as onnx_to_torch

@register_torch_op
def less_equal(context, node):
    inputs = _get_inputs(context, node, expected=2)
    res = mb.less_equal(x=inputs[0], y=inputs[1], name=node.name)
    context.add(res)

SRC = os.path.join(os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models")), "live_portrait_generator.onnx")
OUT = os.path.join(os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models")), "LPGenerator.mlpackage")

def sanitize(path):
    m = onnx.load(path)
    new_nodes = []
    existing = {i.name for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant" and len(n.output) == 1:
            arr = None
            for a in n.attribute:
                if a.name == "value": arr = numpy_helper.to_array(a.t)
                elif a.name == "value_float": arr = np.array(a.f, dtype=np.float32)
                elif a.name == "value_floats": arr = np.array(a.floats, dtype=np.float32)
                elif a.name == "value_int": arr = np.array(a.i, dtype=np.int64)
                elif a.name == "value_ints": arr = np.array(a.ints, dtype=np.int64)
            if arr is not None:
                if arr.dtype == np.float16: arr = arr.astype(np.float32)
                if n.output[0] not in existing:
                    m.graph.initializer.append(numpy_helper.from_array(arr, name=n.output[0]))
                    existing.add(n.output[0])
                continue
        new_nodes.append(n)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), name=init.name))
    for n in m.graph.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT16: a.i = TensorProto.FLOAT
    return m

t0 = time.time()
onnx_m = sanitize(SRC)
torch_m = onnx_to_torch(onnx_m).eval()
fv = torch.randn(1, 32, 16, 64, 64, dtype=torch.float32)
src_kp = torch.randn(1, 21, 3, dtype=torch.float32)
tgt_kp = torch.randn(1, 21, 3, dtype=torch.float32)

with torch.no_grad():
    traced = torch.jit.trace(torch_m, (fv, src_kp, tgt_kp), strict=False)

mlmodel = ct.convert(
    traced,
    inputs=[
        ct.TensorType(name="feature_volume", shape=(1, 32, 16, 64, 64), dtype=np.float32),
        ct.TensorType(name="source", shape=(1, 21, 3), dtype=np.float32),
        ct.TensorType(name="target", shape=(1, 21, 3), dtype=np.float32),
    ],
    outputs=[ct.TensorType(name="output", dtype=np.float32)],
    minimum_deployment_target=ct.target.macOS14,
    compute_precision=ct.precision.FLOAT16,
    convert_to="mlprogram",
)
mlmodel.save(OUT)

loaded = ct.models.MLModel(OUT, compute_units=ct.ComputeUnit.ALL)
feed = {
    "feature_volume": np.random.randn(1, 32, 16, 64, 64).astype(np.float32),
    "source": np.random.randn(1, 21, 3).astype(np.float32),
    "target": np.random.randn(1, 21, 3).astype(np.float32),
}
for _ in range(2):
    loaded.predict(feed)
tb = time.time()
for _ in range(5):
    out = loaded.predict(feed)
ms = (time.time() - tb) * 1000.0 / 5.0
print(f"OK LPGenerator: {ms:.1f} ms ({1000.0/ms:.1f} FPS) | out={list(out['output'].shape)} | conv={time.time()-t0:.1f}s", flush=True)
