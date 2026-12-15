#!/bin/bash
# TRELLIS (github microsoft/TRELLIS, MIT licence): one photo -> a 3D object. Its own conda env "trellis"
# (python 3.10, torch 2.4.0 + CUDA 12.1 wheels; no compiled extras: only what decoding needs).
set -eu
E=$HOME/miniconda3/envs/trellis
X=/home/user/projects/VTON-advanced/ext
say() { echo "[$(date '+%F %T')] $*"; }
if [ ! -x "$E/bin/python" ]; then
  say "conda env"
  "$HOME/miniconda3/bin/conda" create -y -p "$E" --override-channels -c conda-forge python=3.10 pip
fi
PIP="$E/bin/python -m pip install --no-cache-dir"
say "torch"
$PIP torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
$PIP xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
say "the rest"
$PIP spconv-cu120 pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy ninja rembg onnxruntime \
  trimesh xatlas pyvista pymeshfix igraph transformers huggingface_hub plyfile
$PIP "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
mkdir -p "$X"
[ -d "$X/TRELLIS" ] || git clone --depth 1 https://github.com/microsoft/TRELLIS.git "$X/TRELLIS"
"$E/bin/python" -c "import torch, xformers, spconv; print('check:', torch.__version__, torch.cuda.is_available())"
say "install done"
