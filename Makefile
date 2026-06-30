# jetson-jp7-onnxruntime — reproducible build of onnxruntime-gpu for JetPack 7 / sm_87.
#
# Run on the Jetson host: Docker + the NVIDIA container runtime + a GPU.
# All steps are plain `docker build`/`docker run` — no agent, no orchestration.

BASE_TAG  ?= lab5/jp7-base:cuda13.2-trt10.16
ORT_VER   ?= 1.23.0
WHEEL     := onnxruntime_gpu-$(ORT_VER)-cp312-cp312-linux_aarch64.whl
DIST      ?= $(CURDIR)/dist
SCRIPTS   := $(CURDIR)/scripts
TESTS     := $(CURDIR)/tests

DOCKER    ?= docker

# Bootstrap pip + the wheel's runtime deps inside a throwaway base container.
define PIP_SETUP
wget -q https://bootstrap.pypa.io/get-pip.py -O /tmp/get-pip.py \
 && python3 /tmp/get-pip.py --break-system-packages pip \
 && python3 -m pip install --break-system-packages --quiet \
      numpy protobuf flatbuffers coloredlogs packaging sympy onnx
endef

.PHONY: all base ort smoke proof test clean help

help:
	@echo "Targets:"
	@echo "  make base    - build the base image (CUDA 13.2 + TensorRT 10.16)"
	@echo "  make ort     - build the onnxruntime-gpu wheel from source (hours, needs swap)"
	@echo "  make smoke   - install our wheel + run tests/ in a throwaway container"
	@echo "  make proof   - TensorRT engine benchmark via trtexec"
	@echo "  make all     - base + ort + smoke"
	@echo "  make clean   - remove dist/"

all: base ort smoke

# 1. base image — CUDA 13.2 + cuDNN 9 + TensorRT 10.16 from the public Jetson apt repo.
base:
	$(DOCKER) build -f docker/base/Dockerfile -t $(BASE_TAG) docker/base

# 2. onnxruntime-gpu from source (memory-bound; ~hours on Orin Nano, swap recommended).
ort:
	mkdir -p $(DIST)
	$(DOCKER) run --rm \
		-v $(DIST):/wheels \
		-v $(SCRIPTS)/build_onnxruntime.sh:/scripts/build_onnxruntime.sh:ro \
		-e WHEEL_OUT=/wheels \
		$(BASE_TAG) bash /scripts/build_onnxruntime.sh
	@test -f $(DIST)/$(WHEEL) && echo ">> wheel: $(DIST)/$(WHEEL)" \
		|| { echo ">> FAIL: $(WHEEL) not produced"; exit 1; }

# 3. smoke — install our wheel + run every tests/test_*.py on the GPU.
smoke:
	$(DOCKER) run --rm --runtime nvidia \
		-v $(DIST):/wheels:ro \
		-v $(TESTS):/tests:ro \
		$(BASE_TAG) bash -c '$(PIP_SETUP) >/dev/null 2>&1 && \
			python3 -m pip install --break-system-packages --no-deps /wheels/*.whl >/dev/null 2>&1 && \
			for t in /tests/test_*.py; do echo "--- $$t"; python3 $$t || exit 1; done'

# TensorRT engine proof (trtexec, FP16) — heavier than the ORT-EP smoke.
proof:
	$(DOCKER) run --rm --runtime nvidia \
		-v $(SCRIPTS)/trt_proof.sh:/scripts/trt_proof.sh:ro \
		$(BASE_TAG) bash /scripts/trt_proof.sh

test: smoke

clean:
	rm -rf $(DIST)
