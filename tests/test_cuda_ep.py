#!/usr/bin/env python3
"""Smoke #2 — CUDA EP actually runs a kernel on the GPU (sm_87).

This is the test that a non-sm_87 wheel fails with
`cudaErrorNoKernelImageForDevice`. `get_available_providers` is compile-time;
this one proves the kernel image for our device is present.

Model IR is pinned to 8 (what Frigate's detector models use).
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def _tiny_relu() -> bytes:
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [256, 256])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [256, 256])
    node = helper.make_node("Relu", ["X"], ["Y"])
    graph = helper.make_graph([node], "g", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


def main() -> int:
    try:
        session = ort.InferenceSession(
            _tiny_relu(), providers=["CUDAExecutionProvider"]
        )
        out = session.run(None, {"X": np.ones((256, 256), dtype=np.float32)})
    except Exception as exc:  # noqa: BLE001 — report and fail
        print(f"FAIL: {type(exc).__name__}: {str(exc)[:300]}")
        return 1

    assert out[0].shape == (256, 256)
    assert "CUDAExecutionProvider" in session.get_providers()
    print(f"OK: CUDA EP ran on GPU; active={session.get_providers()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
