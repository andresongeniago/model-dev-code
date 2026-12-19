# syntax=docker/dockerfile:1
# Imagem GPU (linux/amd64) para fine-tuning QLoRA e exportacao GGUF no RunPod.
# Nao use esta imagem para inferencia no Mac M2 Pro (use Ollama nativo com Metal).
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

LABEL org.opencontainers.image.title="llm-finetune-kit" \
      org.opencontainers.image.description="QLoRA fine-tuning and GGUF export kit for Qwen2.5-Coder" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/workspace/.cache/huggingface \
    PIP_CACHE_DIR=/workspace/.cache/pip \
    LLAMA_CPP_DIR=/opt/llama.cpp \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    RUN_MODE=idle

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        cmake \
        build-essential \
        curl \
        tmux \
        jq \
        libcurl4-openssl-dev \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Clona llama.cpp e compila apenas llama-quantize (CPU) para conversao/quantizacao GGUF
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp \
    && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=OFF \
        -DLLAMA_CURL=OFF \
        -DBUILD_SHARED_LIBS=OFF \
    && cmake --build /opt/llama.cpp/build --config Release --target llama-quantize -j"$(nproc)"

WORKDIR /app

# Remove torchvision/torchaudio (nao usados por LLMs de texto/codigo) e instala deps preservando PyTorch CUDA
# (nao instala requirements-convert_hf_to_gguf.txt para evitar sobrescrever torch/numpy/transformers)
COPY requirements-data.txt requirements-train.txt ./
RUN pip uninstall -y torchvision torchaudio 2>/dev/null || true \
    && pip install --no-cache-dir -r requirements-train.txt

# Copia scripts do kit, metricas, helpers, Modelfile, sample e entrypoint
COPY 01_extract_github_dataset.py \
     02_generate_claude_dataset.py \
     03_validate_and_split_dataset.py \
     04_finetune_qlora.py \
     05_export_vllm_ollama.py \
     06_eval_metrics.py \
     training_metrics.py \
     run_metrics.sh \
     Modelfile \
     ./
COPY scripts/load_model_env.sh ./scripts/load_model_env.sh
COPY data/dataset_sample.jsonl ./data/dataset_sample.jsonl
COPY docker/entrypoint.sh ./docker/entrypoint.sh
RUN chmod +x /app/docker/entrypoint.sh /app/run_metrics.sh /app/scripts/load_model_env.sh

EXPOSE 22 8888 8000

ENTRYPOINT ["/app/docker/entrypoint.sh"]
