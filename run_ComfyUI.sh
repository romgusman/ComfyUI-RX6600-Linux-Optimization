#!/bin/bash
source venv/bin/activate

# Identidade da Placa (Igual ao que o webui.sh detecta)
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export PYTORCH_ROCM_ARCH=gfx1030

# Estabilidade de Memória e Backend
export TORCH_BLAS_PREFER_HIPBLAS=1
export HIP_VISIBLE_DEVICES=0

# COMANDO "MODO FORGE" (Full Precision)
# Usamos --fp32-vram e --precision full para evitar o Segfault
#python3 main.py --use-split-cross-attention --disable-xformers --highvram --cpu-vae --force-fp16
python3 main.py --use-pytorch-cross-attention --preview-method auto --force-fp16
