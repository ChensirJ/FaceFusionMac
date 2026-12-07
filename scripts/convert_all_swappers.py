#!/usr/bin/env python3
"""
批量将所有已下载的 FaceFusion 换脸模型（及配套 CrossFace / emap）
转换为苹果原生 CoreML FP16 MLProgram (.mlpackage) 并实测本机 M5 帧率。
"""

import os
import time
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import torch
import coremltools as ct
from onnx2torch import convert as onnx2torch_convert


MODELS_SRC = os.environ.get("FACEFUSION_MODELS_SRC", os.path.expanduser("~/facefusion/.assets/models"))
MODELS_DST = os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models"))
os.makedirs(MODELS_DST, exist_ok=True)


def sanitize_onnx(onnx_path: str) -> onnx.ModelProto:
    m = onnx.load(onnx_path)
    # 1. Upcast FP16 initializers / Cast / Constant to FP32 for clean PyTorch tracing
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
    for node in m.graph.node:
        if node.op_type == 'Cast':
            for attr in node.attribute:
                if attr.name == 'to' and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
        if node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.name == 'value' and attr.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(arr))
        if node.op_type == 'Clip':
            while len(node.input) > 1 and node.input[-1] == '':
                node.input.pop()
            for idx in range(1, len(node.input)):
                if node.input[idx] == '':
                    cname = f'__clip_fill_{idx}_{id(node)}'
                    val = -1e9 if idx == 1 else 1e9
                    m.graph.initializer.append(helper.make_tensor(cname, TensorProto.FLOAT, [], [val]))
                    node.input[idx] = cname
    return m


def extract_inswapper_emap():
    onnx_path = os.path.join(MODELS_SRC, 'inswapper_128.onnx')
    out_bin = os.path.join(MODELS_DST, 'inswapper_emap.bin')
    if os.path.isfile(out_bin):
        return True
    m = onnx.load(onnx_path)
    emap = numpy_helper.to_array(m.graph.initializer[-1]).astype(np.float32)
    assert emap.shape == (512, 512), f'Unexpected emap shape: {emap.shape}'
    emap.tofile(out_bin)
    print(f'Extracted InSwapper emap {emap.shape} -> {out_bin}', flush=True)
    return True


def convert_one(out_name: str, onnx_name: str, is_crossface: bool = False, img_size: int = 256):
    onnx_path = os.path.join(MODELS_SRC, onnx_name)
    out_path = os.path.join(MODELS_DST, f'{out_name}.mlpackage')
    if not os.path.isfile(onnx_path):
        print(f'[SKIP] {onnx_name} not found', flush=True)
        return None
    if os.path.exists(out_path):
        print(f'[EXISTS] {out_name}.mlpackage', flush=True)
        return out_path

    print(f'\n=== Converting {onnx_name} -> {out_name}.mlpackage ===', flush=True)
    t0 = time.time()
    try:
        m = sanitize_onnx(onnx_path)
        ins = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
        outs = [o.name for o in m.graph.output]
        torch_model = onnx2torch_convert(m).float().eval()

        if is_crossface:
            ex = torch.zeros(1, 512, dtype=torch.float32)
            ct_inputs = [ct.TensorType(name='input', shape=(1, 512), dtype=np.float32)]
            ct_outputs = [ct.TensorType(name='output', dtype=np.float32)]
            with torch.no_grad():
                traced = torch.jit.trace(torch_model, ex)
        else:
            # Build ordered example inputs & ct_inputs matching ONNX input order
            ex_list = []
            ct_inputs = []
            for in_name, in_shape in ins:
                if len(in_shape) == 2:
                    ex_list.append(torch.zeros(1, 512, dtype=torch.float32))
                    ct_inputs.append(ct.TensorType(name='source', shape=(1, 512), dtype=np.float32))
                else:
                    ex_list.append(torch.zeros(1, 3, img_size, img_size, dtype=torch.float32))
                    ct_inputs.append(ct.TensorType(name='target', shape=(1, 3, img_size, img_size), dtype=np.float32))

            class FirstOutputWrapper(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner
                def forward(self, *args):
                    res = self.inner(*args)
                    return res[0] if isinstance(res, (tuple, list)) else res

            wrapped = FirstOutputWrapper(torch_model).eval()
            with torch.no_grad():
                traced = torch.jit.trace(wrapped, tuple(ex_list))
            ct_outputs = [ct.TensorType(name='output', dtype=np.float32)]

        mlmodel = ct.convert(
            traced,
            convert_to='mlprogram',
            inputs=ct_inputs,
            outputs=ct_outputs,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.macOS14,
        )
        mlmodel.save(out_path)

        # Quick native CoreML benchmark
        loaded = ct.models.MLModel(out_path, compute_units=ct.ComputeUnit.ALL)
        feed = {inp.name: np.zeros(inp.shape.shape, dtype=np.float32) for inp in ct_inputs}
        loaded.predict(feed)
        t1 = time.time()
        runs = 8
        for _ in range(runs):
            loaded.predict(feed)
        avg = (time.time() - t1) / runs
        print(f'  [OK] {out_name}: saved in {time.time()-t0:.1f}s | Native CoreML: {avg*1000:.1f} ms ({1/avg:.1f} FPS)', flush=True)
        return (out_name, avg * 1000)
    except Exception as exc:
        print(f'  [FAIL] {out_name}: {exc}', flush=True)
        return None


def main():
    extract_inswapper_emap()

    # CrossFace converters
    convert_one('CrossFaceHiFiFace', 'crossface_hififace.onnx', is_crossface=True)
    convert_one('CrossFaceGhost', 'crossface_ghost.onnx', is_crossface=True)

    # Swapper models
    jobs = [
        ('HyperSwap1B256', 'hyperswap_1b_256.onnx', 256),
        ('HyperSwap1C256', 'hyperswap_1c_256.onnx', 256),
        ('SimSwap512', 'simswap_unofficial_512.onnx', 512),
        ('InSwapper128', 'inswapper_128.onnx', 128),
        ('HiFiFace256', 'hififace_unofficial_256.onnx', 256),
        ('Ghost1_256', 'ghost_1_256.onnx', 256),
        ('Ghost2_256', 'ghost_2_256.onnx', 256),
        ('Ghost3_256', 'ghost_3_256.onnx', 256),
    ]
    results = []
    for out_name, onnx_name, sz in jobs:
        r = convert_one(out_name, onnx_name, is_crossface=False, img_size=sz)
        if isinstance(r, tuple):
            results.append(r)

    print('\n=== CONVERSION SUMMARY ===', flush=True)
    for name, ms in sorted(results, key=lambda x: x[1]):
        print(f'  {name:20s}: {ms:6.1f} ms ({1000/ms:5.1f} FPS)', flush=True)


if __name__ == '__main__':
    main()
