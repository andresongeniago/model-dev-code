#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/data /workspace/outputs /workspace/.cache/huggingface

# Se argumentos explicitos forem passados, executa diretamente
if [ "$#" -gt 0 ]; then
  exec "$@"
fi

RUN_MODE="${RUN_MODE:-idle}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct}"
MODEL_NAME="${NEW_MODEL_NAME:-${MODEL_NAME:-qa-arch-coder}}"
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"
NUM_CTX="${NUM_CTX:-32768}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
TRAIN_FILE="${TRAIN_FILE:-/workspace/data/processed/train.jsonl}"
VAL_FILE="${VAL_FILE:-/workspace/data/processed/val.jsonl}"
STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
RUN_ROOT="/workspace/${STORAGE_SUBDIR}/${MODEL_NAME}"
ADAPTER_DIR="${ADAPTER_DIR:-${RUN_ROOT}/lora}"
MERGED_DIR="${MERGED_DIR:-${RUN_ROOT}/merged}"
mkdir -p "${RUN_ROOT}/lora" "${RUN_ROOT}/merged" "${RUN_ROOT}/logs" "${RUN_ROOT}/dataset"

run_validate() {
  local inputs=("/app/data/dataset_sample.jsonl")
  for candidate in /workspace/data/*.jsonl; do
    if [ -f "$candidate" ]; then
      inputs+=("$candidate")
    fi
  done
  python3 /app/03_validate_and_split_dataset.py \
    --inputs "${inputs[@]}" \
    --out-dir /workspace/data/processed \
    --max-tokens "$MAX_SEQ_LEN"
}

run_train() {
  python3 /app/04_finetune_qlora.py \
    --base-model "$BASE_MODEL" \
    --train-file "$TRAIN_FILE" \
    --val-file "$VAL_FILE" \
    --output-dir "$ADAPTER_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --metrics-txt "${RUN_ROOT}/logs/training_metrics.txt" \
    --resume-from-checkpoint auto
}

run_export() {
  local extra_args=()
  if [ -n "${HF_UPLOAD_REPO:-}" ]; then
    extra_args+=(--push-to-hub "$HF_UPLOAD_REPO")
  fi
  python3 /app/05_export_vllm_ollama.py \
    --base-model "$BASE_MODEL" \
    --adapter-dir "$ADAPTER_DIR" \
    --merged-dir "$MERGED_DIR" \
    --model-name "$MODEL_NAME" \
    --num-ctx "$NUM_CTX" \
    --quant "$QUANT_TYPE" \
    --export-gguf \
    --work-dir auto \
    --cleanup-merged \
    --cleanup-f16 \
    ${extra_args[@]+"${extra_args[@]}"}
}

case "$RUN_MODE" in
  pipeline)
    echo "[entrypoint] RUN_MODE=pipeline -> validar -> treinar -> exportar GGUF"
    run_validate
    run_train
    run_export
    ;;
  train)
    echo "[entrypoint] RUN_MODE=train -> fine-tuning QLoRA"
    run_train
    ;;
  export)
    echo "[entrypoint] RUN_MODE=export -> merge + quantizacao GGUF"
    run_export
    ;;
  idle)
    cat <<EOF
==================================================================
 llm-finetune-kit pronto no RunPod (modo idle)
 BASE_MODEL : ${BASE_MODEL}
 MODEL_NAME : ${MODEL_NAME}
 QUANT_TYPE : ${QUANT_TYPE}
 NUM_CTX    : ${NUM_CTX}

 Comandos rapidos:
   1. Validar dados : python3 /app/03_validate_and_split_dataset.py --inputs /workspace/data/*.jsonl --out-dir /workspace/data/processed
   2. Treinar QLoRA : RUN_MODE=train /app/docker/entrypoint.sh
   3. Exportar GGUF : RUN_MODE=export /app/docker/entrypoint.sh
   4. Pipeline full : RUN_MODE=pipeline /app/docker/entrypoint.sh
==================================================================
EOF
    if [ -x /start.sh ]; then
      exec /start.sh
    fi
    exec sleep infinity
    ;;
  *)
    echo "[entrypoint] RUN_MODE invalido: ${RUN_MODE} (use idle, pipeline, train ou export)" >&2
    exit 1
    ;;
esac
