#!/bin/bash
# FASHN VTON 1.5 (photo try-on, step 1 of the second method), in its own environment with PyTorch pinned.
source ~/miniconda3/etc/profile.d/conda.sh
conda env list | grep -q "^fashn " || conda create -y -q -n fashn python=3.11 >/dev/null
conda activate fashn
printf "torch==2.7.0\ntorchvision==0.22.0\n" > /home/user/projects/VTON-advanced/gen/setup/fashn_constraints.txt
pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126 &&
pip install -q -c /home/user/projects/VTON-advanced/gen/setup/fashn_constraints.txt -e /home/user/projects/VTON-advanced/third_party/fashn-vton-1.5 &&
cd /home/user/projects/VTON-advanced/third_party/fashn-vton-1.5 &&
python scripts/download_weights.py --weights-dir ./weights &&
python -c "import torch, onnxruntime as ort, fashn_vton; print('fashn OK: torch', torch.__version__, '| onnxruntime', ort.__version__, ort.get_available_providers())"
