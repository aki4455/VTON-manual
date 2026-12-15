#!/bin/bash
# Two environments: vtongen (Wan-Animate-2 through diffusers) and magictryon (MagicTryOn, pinned like its authors).
source ~/miniconda3/etc/profile.d/conda.sh
which=$1
if [ "$which" = vtongen ]; then
    conda activate vtongen
    pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126 &&
    # Wan-Animate-2 is only in an open diffusers pull request (#14412); its pipeline also needs decord and httpx.
    pip install -q "git+https://github.com/huggingface/diffusers.git@refs/pull/14412/head" transformers accelerate ftfy \
        sentencepiece protobuf imageio imageio-ffmpeg av opencv-python-headless einops safetensors scipy httpx &&
    pip install -q --no-deps decord==0.6.0 &&
    python -c "import torch, diffusers, transformers; from diffusers import WanAnimate2Pipeline; print('vtongen OK: torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
elif [ "$which" = magictryon ]; then
    conda env list | grep -q "^magictryon " || conda create -y -q -n magictryon python=3.12 >/dev/null
    conda activate magictryon
    pip install -q torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121 &&
    pip install -q "numpy<2" diffusers==0.32.2 transformers==4.50.1 accelerate==1.5.2 tokenizers==0.21.1 sentencepiece==0.2.0 \
        omegaconf==2.3.0 einops==0.8.1 decord==0.6.0 imageio==2.37.0 imageio-ffmpeg safetensors==0.5.3 peft==0.15.0 \
        timm==1.0.15 torchao==0.9.0 scikit-image==0.25.2 onnxruntime==1.22.0 "opencv-python-headless<4.12" ftfy matplotlib \
        huggingface_hub &&
    python -c "import torch, diffusers, transformers; print('magictryon OK: torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
fi
