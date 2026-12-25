# NGC PyTorch ships an aarch64 + CUDA build that supports the DGX Spark's GB10 (sm_121).
# Do not pip-install torch on top of it.
FROM nvcr.io/nvidia/pytorch:26.12-py3

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_DEACTIVATE_ASYNC_LOAD=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Inkling-2 support (and its NVFP4/MXFP8 expert dequantizer) needs transformers >= 5.24.
# These pins are the versions the bundle was smoke-tested with on 2026-12-25.
# The constraints file freezes the container's own torch/triton so pip cannot replace them.
RUN pip freeze | grep -iE '^(torch|torchvision|triton|pytorch-triton)==' > /tmp/keep-torch.txt && \
    pip install -c /tmp/keep-torch.txt "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" \
        "safetensors>=0.8,<0.9" "huggingface_hub[hf_transfer]" tokenizers tiktoken pyarrow && \
    python -c "import transformers, peft, torch; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"

WORKDIR /bundle
COPY . /bundle
