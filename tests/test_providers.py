#!/usr/bin/env python3
"""Smoke #1 — the wheel exposes the execution providers we built it for.

A prebuilt wheel that was NOT compiled for sm_87 (e.g. an SBSA sm_90 or a
foreign-arch build) can still list CUDAExecutionProvider here, yet fail at
runtime with `cudaErrorNoKernelImageForDevice`. So this check alone is necessary
but not sufficient — pair it with test_cuda_ep.py for a real GPU run.

Run inside the base image after `pip install` of our wheel.
"""
import sys

import onnxruntime as ort

EXPECTED = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]


def main() -> int:
    providers = ort.get_available_providers()
    missing = [name for name in EXPECTED if name not in providers]
    if missing:
        print(f"FAIL: missing providers {missing}; got {providers}")
        return 1
    print(f"OK: ort {ort.__version__}, providers={providers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
