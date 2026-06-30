#!/usr/bin/env bash
# Build onnxruntime-gpu (CUDA + TensorRT EP) from source inside lab5/jp7-base.
# Proven working on JetPack 7.2 / CUDA 13.2 / sm_87 (CUDA EP runs on GPU).
#
# Run INSIDE the base container (see Makefile target `ort`). Produces a wheel at
# /opt/onnxruntime/build/Linux/Release/dist/ and copies it to $WHEEL_OUT if set.
set -exo pipefail

ORT_BRANCH="${ORT_BRANCH:-v1.23.0}"
echo "=== [$(date)] ORT ${ORT_BRANCH} build start ==="

apt-get update
apt-get install -y --no-install-recommends git build-essential python3-dev python3-pip libpython3-dev
python3 -m pip install --break-system-packages --no-cache-dir packaging numpy wheel setuptools psutil "cmake>=3.28"

# Idempotent clone: a re-run in the same container reuses the compiled tree
# instead of starting from scratch.
[ -d /opt/onnxruntime/.git ] || \
  git clone --recursive --depth 1 --branch "${ORT_BRANCH}" https://github.com/microsoft/onnxruntime /opt/onnxruntime
cd /opt/onnxruntime

echo "=== [$(date)] configure+build (--parallel 3 --nvcc_threads 1) ==="
# --compile_no_warning_as_error: CUDA 13 deprecates `longlong4`; ORT 1.23 still uses
#   the old name in contrib_ops/cuda/bert and -Werror=deprecated makes it fatal.
# --parallel 3 --nvcc_threads 1: cicc uses 5-10 GB/job; nvcc_threads 1 caps inner
#   threads so ~7 GB RAM + swap holds (no thrash). --build_wheel + skip tests = wheel only.
./build.sh --config Release --update --build --parallel 3 --nvcc_threads 1 --build_wheel --skip_tests \
  --use_tensorrt \
  --cuda_home /usr/local/cuda \
  --cudnn_home /usr/lib/aarch64-linux-gnu \
  --tensorrt_home /usr/lib/aarch64-linux-gnu \
  --cmake_extra_defines CMAKE_CUDA_ARCHITECTURES=87 \
  --cmake_extra_defines onnxruntime_BUILD_UNIT_TESTS=OFF \
  --compile_no_warning_as_error \
  --allow_running_as_root
rc=$?
echo "=== [$(date)] ORT_BUILD_RC=$rc ==="

WHEEL="$(ls /opt/onnxruntime/build/Linux/Release/dist/*.whl 2>/dev/null | head -1)"
if [ -z "$WHEEL" ]; then
  echo "FAIL: no wheel produced" >&2
  exit 1
fi
ls -la "$WHEEL"

# Hand the wheel out of the container when a mount is provided (Makefile `ort`).
if [ -n "${WHEEL_OUT:-}" ]; then
  cp -f "$WHEEL" "$WHEEL_OUT/"
  echo ">> copied to $WHEEL_OUT/$(basename "$WHEEL")"
fi

echo "DONE rc=$rc"
exit $rc
