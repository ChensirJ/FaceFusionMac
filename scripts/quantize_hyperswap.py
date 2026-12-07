#!/usr/bin/env python3
"""
Apply CoreML W8A16 (8-bit symmetric linear weight quantization) to HyperSwap 1A & 1B
and benchmark FP16 vs W8A16 on Apple M5!
"""
import os
import time
import numpy as np
import coremltools as ct
import coremltools.optimize.coreml as cto

MODELS_DIR = os.environ.get("FACEFUSION_MODELS_DST", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Models"))

def bench(path: str, iters: int = 8) -> float:
    m = ct.models.MLModel(path, compute_units=ct.ComputeUnit.ALL)
    feed = {
        "target": np.random.randn(1, 3, 256, 256).astype(np.float32),
        "source": np.random.randn(1, 512).astype(np.float32),
    }
    for _ in range(3):
        m.predict(feed)
    t0 = time.time()
    for _ in range(iters):
        m.predict(feed)
    return (time.time() - t0) * 1000.0 / iters

op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
cfg = cto.OptimizationConfig(global_config=op_cfg)

for name in ["HyperSwap1A256", "HyperSwap1B256"]:
    src_path = os.path.join(MODELS_DIR, f"{name}.mlpackage")
    q_path = os.path.join(MODELS_DIR, f"{name}_INT8.mlpackage")
    print(f"\n=== Quantizing {name} -> W8A16 (INT8 weights) ===", flush=True)
    ms_fp16 = bench(src_path)
    print(f"FP16 baseline: {ms_fp16:.1f} ms ({1000.0/ms_fp16:.1f} FPS)", flush=True)

    mlmodel = ct.models.MLModel(src_path)
    q_model = cto.linear_quantize_weights(mlmodel, config=cfg)
    q_model.save(q_path)

    ms_int8 = bench(q_path)
    speedup = ms_fp16 / ms_int8
    print(f"W8A16 INT8   : {ms_int8:.1f} ms ({1000.0/ms_int8:.1f} FPS) | speedup = {speedup:.2f}x", flush=True)

    # Replace active model if faster and clear stale .mlmodelc cache
    if ms_int8 < ms_fp16:
        import shutil
        bak_path = os.path.join(MODELS_DIR, f"{name}_FP16.mlpackage.bak")
        if not os.path.exists(bak_path):
            shutil.move(src_path, bak_path)
        else:
            shutil.rmtree(src_path)
        shutil.move(q_path, src_path)
        cache_dir = os.path.join(MODELS_DIR, f"{name}.mlmodelc")
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
        print(f"ACTIVATED W8A16 for {name} (FP16 backup saved as {name}_FP16.mlpackage.bak)", flush=True)
    else:
        import shutil
        shutil.rmtree(q_path)
        print(f"KEPT FP16 for {name} (INT8 was not faster)", flush=True)
