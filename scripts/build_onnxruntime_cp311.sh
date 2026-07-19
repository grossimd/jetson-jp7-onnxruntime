#!/usr/bin/env bash
# cp311 variant: install python3.11 from deadsnakes on noble, then run the standard build.
set -exo pipefail
apt-get update
apt-get install -y --no-install-recommends software-properties-common gnupg ca-certificates
add-apt-repository -y ppa:deadsnakes/ppa
apt-get update
apt-get install -y --no-install-recommends python3.11 python3.11-dev python3.11-distutils python3.11-venv
update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 2
wget -q https://bootstrap.pypa.io/get-pip.py -O /tmp/gp.py && python3 /tmp/gp.py
python3 --version
exec bash /scripts/build_onnxruntime.sh
