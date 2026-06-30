#!/usr/bin/env bash
# TensorRT proof — build a tiny engine from an ONNX model and benchmark it.
# Runs inside lab5/jp7-base:cuda13.2-trt10.16 (TensorRT installed, NVIDIA runtime).
# Proves the full TensorRT toolchain works on sm_87 end to end (not just ORT's TRT EP).
set -euo pipefail

TRTEXEC="$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)"
if [ ! -x "$TRTEXEC" ]; then
    echo "FAIL: trtexec not found (looked in PATH and /usr/src/tensorrt/bin)" >&2
    exit 1
fi

# 1. generate a tiny ONNX model (Relu 1x3x256x256, IR 8)
python3 - <<'PY'
import onnx
from onnx import helper, TensorProto

X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 256, 256])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 256, 256])
node = helper.make_node("Relu", ["X"], ["Y"])
graph = helper.make_graph([node], "g", [X], [Y])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.save(model, "/tmp/proof.onnx")
print(">> model: /tmp/proof.onnx")
PY

# 2. build engine (FP16) + benchmark
"$TRTEXEC" --onnx=/tmp/proof.onnx --fp16 \
    --shapes=X:1x3x256x256 \
    --warmUp=200 --iterations=200 --avgRuns=200 \
    2>&1 | tail -25
