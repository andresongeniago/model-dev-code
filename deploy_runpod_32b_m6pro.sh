#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# deploy_runpod_32b_m6pro.sh
# Deploy dedicado no RunPod para treinar Qwen2.5-Coder-32B-Instruct
# Alvo local: Mac mini M6 Pro (Apple Metal via Ollama)
#
# Configuracao de hardware (dimensionada p/ merge BF16 + GGUF F16 sem OOM):
#   - GPU      : 1x NVIDIA A100 80GB PCIe, Secure Cloud
#   - RAM/CPU  : >= 120 GB RAM | 16 vCPUs (merge 32B BF16 chega a ~85-95 GB RAM)
#   - Disco    : 250 GB Volume (/workspace) | 100 GB Container Disk
#   - Modelo   : Qwen/Qwen2.5-Coder-32B-Instruct -> qa-arch-coder-32b (Q4_K_M ~19.8 GB)
#   - Treino   : batch=2, grad_accum=4, lr=1e-4, epochs=3, max_seq_len=4096
#   - Estimativa: ~2h30-3h45 total | ~$5.00-$7.50 no RunPod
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
  $0 --model-name meu-coder-32b --dry-run
  $0 --quant Q5_K_M --dry-run        # Maior qualidade (~23.3 GB pesos; ideal p/ 64GB+ RAM)
  $0 --gpu "NVIDIA H100 80GB HBM3" --dry-run
  $0 --mode image --image ghcr.io/usuario/llm-finetune-kit:latest --auto-start

Estado salvo em: ${SCRIPT_DIR}/.runpod_state_32b_m6pro.env
EOF
  exit 0
fi

RESOLVED_MODEL_NAME="$(resolve_model_name "32b")"

exec "${SCRIPT_DIR}/runpod_deploy.sh" deploy \
  --preset 32b-a100 \
  --base-model "Qwen/Qwen2.5-Coder-32B-Instruct" \
  --model-name "$RESOLVED_MODEL_NAME" \
  --quant "${QUANT_TYPE:-Q4_K_M}" \
  --lr "${LR:-1e-4}" \
  --min-ram 120 \
  --min-vcpu 16 \
  --volume-gb 250 \
  --container-disk-gb 100 \
  --auto-fallback \
  --name "${RUNPOD_POD_NAME:-${RESOLVED_MODEL_NAME}-m6pro}" \
  --state-file "${SCRIPT_DIR}/.runpod_state_32b_m6pro.env" \
  "$@"
