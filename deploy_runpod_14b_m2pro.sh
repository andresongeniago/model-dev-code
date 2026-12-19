#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# deploy_runpod_14b_m2pro.sh
# Deploy dedicado no RunPod para treinar Qwen2.5-Coder-14B-Instruct
# Alvo local: MacBook M2 Pro (32 GB Unified Memory, Apple Metal via Ollama)
#
# Configuracao de hardware:
#   - GPU      : 1x NVIDIA L40S (48 GB), Secure Cloud
#   - RAM/CPU  : >= 64 GB RAM | 8 vCPUs (seguro p/ merge BF16 em CPU)
#   - Disco    : 150 GB Volume (/workspace) | 80 GB Container Disk
#   - Modelo   : Qwen/Qwen2.5-Coder-14B-Instruct -> qa-arch-coder-14b (Q4_K_M ~9 GB)
#   - Treino   : batch=2, grad_accum=4, lr=1.5e-4, epochs=3, max_seq_len=4096
#   - Estimativa: ~2h00-2h45 total | ~$2.00-$3.20 no RunPod
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/scripts/load_model_env.sh"
load_project_env "$SCRIPT_DIR"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  cat <<EOF
Uso: $0 [opcoes extras repassadas ao runpod_deploy.sh deploy]

Exemplos:
  $0 --dry-run                       # Mostra resumo e JSON GraphQL sem gastar creditos
  $0 --wait                          # Sobe o Pod e aguarda SSH ficar pronto
  $0 --auto-start                    # Sobe o Pod, envia dataset e inicia treino em tmux
  $0 --model-name meu-coder-14b --dry-run
  $0 --quant Q5_K_M --dry-run        # Maior qualidade (~10.5 GB pesos / ~13.5 GB com 32K ctx)
  $0 --spot --dry-run                # Usa Cloud Community/Spot (mais barato)
  $0 --mode image --image ghcr.io/usuario/llm-finetune-kit:latest --auto-start

Estado salvo em: ${SCRIPT_DIR}/.runpod_state_14b_m2pro.env
EOF
  exit 0
fi

RESOLVED_MODEL_NAME="$(resolve_model_name "14b")"

exec "${SCRIPT_DIR}/runpod_deploy.sh" deploy \
  --preset fast-9am \
  --base-model "Qwen/Qwen2.5-Coder-14B-Instruct" \
  --model-name "$RESOLVED_MODEL_NAME" \
  --quant "${QUANT_TYPE:-Q4_K_M}" \
  --lr "${LR:-1.5e-4}" \
  --min-ram 48 \
  --min-vcpu 8 \
  --volume-gb 150 \
  --container-disk-gb 80 \
  --auto-fallback \
  --name "${RUNPOD_POD_NAME:-${RESOLVED_MODEL_NAME}-m2pro}" \
  --state-file "${SCRIPT_DIR}/.runpod_state_14b_m2pro.env" \
  "$@"
