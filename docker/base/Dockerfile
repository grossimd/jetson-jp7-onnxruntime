# Lab 5 — base GPU container for JetPack 7.2 (L4T r39.2 / CUDA 13.2 / TensorRT 10.16)
# Assembled from the PUBLIC NVIDIA Jetson apt repo (no developer login).
# Driver comes from host via `--runtime nvidia` (see E0); CUDA/cuDNN/TRT live in the image.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive

# tools + NVIDIA Jetson public apt repo key (jetson-ota-public.asc, armored — accepted in trusted.gpg.d)
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates gnupg wget \
 && rm -rf /var/lib/apt/lists/*
ADD https://repo.download.nvidia.com/jetson/jetson-ota-public.asc /etc/apt/trusted.gpg.d/jetson-ota-public.asc
RUN chmod 644 /etc/apt/trusted.gpg.d/jetson-ota-public.asc \
 && echo "deb https://repo.download.nvidia.com/jetson/common r39.2 main" > /etc/apt/sources.list.d/nvidia-jetson.list

# CUDA 13.2 toolkit + cuDNN 9 + TensorRT 10.16 (versions match host → host driver 595 compatible)
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      cuda-toolkit-13-2 \
      libcudnn9-cuda-13 libcudnn9-dev-cuda-13 \
      tensorrt \
 && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}

# Make the nvidia container runtime inject the host driver libs (libcuda, nvidia-smi).
# Without this the runtime passes /dev/nvidia* but NOT the driver -> "CUDA driver insufficient".
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
