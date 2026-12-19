#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# train_and_download_14b_m2pro.sh
# Fluxo guiado passo a passo: treinar Qwen2.5-Coder-14B no RunPod, baixar o GGUF
# e importar no Ollama nativo (Apple Metal) do MacBook M2 Pro (32 GB).
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/scripts/load_model_env.sh"
load_project_env "$SCRIPT_DIR"

TARGET_SLUG="14b-m2pro"
TARGET_LABEL="MacBook M2 Pro (32 GB) — Qwen2.5-Coder-14B-Instruct"
DEPLOY_SCRIPT="${SCRIPT_DIR}/deploy_runpod_14b_m2pro.sh"
STATE_FILE="${SCRIPT_DIR}/.runpod_state_14b_m2pro.env"
BASE_MODEL="Qwen/Qwen2.5-Coder-14B-Instruct"
MODEL_NAME="$(resolve_model_name "14b")"
CLI_MODEL_NAME=""
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"
NUM_CTX="${NUM_CTX:-32768}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
MODE="bootstrap"
GPU_ARG=""
CLOUD_TYPE_ARG=""
HF_UPLOAD="${HF_UPLOAD_REPO:-}"
SSH_KEY=""
POD_ID=""
STEP="all"
AUTO_YES=false
AUTO_TERMINATE=false
DRY_RUN=false

usage() {
  cat <<EOF
Fluxo passo a passo — ${TARGET_LABEL}

Uso: $0 [opcoes]

Opcoes:
  --step <all|1|2|3|4|5|prepare|deploy|train|download|ollama>  (padrao: all)
  --pod-id <ID>          Define/sobrescreve o POD_ID salvo em ${STATE_FILE}
  --model-name <NAME>    Nome do novo modelo (sobrescreve NEW_MODEL_NAME do .env)
  --quant <Q4_K_M|Q5_K_M>  Quantizacao GGUF (padrao: ${QUANT_TYPE})
  --hf-upload <user/repo>  Envia GGUF ao Hugging Face ao final do treino
  --ssh-key <path>       Chave privada SSH (ex.: ~/.ssh/id_ed25519)
  --mode <bootstrap|image> Modo do container no RunPod (padrao: bootstrap)
  --gpu <gpuTypeId>      Forca uma GPU especifica (desativa fallback automatico)
  --cloud-type <TYPE>    SECURE, COMMUNITY ou ALL
  --yes                  Nao pausa pedindo [Enter] entre passos
  --auto-terminate       No passo 4 (--yes), encerra o Pod automaticamente apos download
  --dry-run              Simula todos os passos sem gastar creditos nem gravar arquivos
  -h, --help             Mostra esta ajuda

Passos:
  1 / prepare   Valida .env e gera data/processed/train.jsonl (se ainda nao existir)
  2 / deploy    Sobe Pod NVIDIA L40S 48GB (64GB RAM, 150GB vol) via deploy_runpod_14b_m2pro.sh
  3 / train     Sincroniza scripts/dados e inicia QLoRA + export GGUF em tmux no RunPod
  4 / download  Baixa GGUF + Modelfile para outputs/downloaded/${TARGET_SLUG}/ e lembra de encerrar Pod
  5 / ollama    Importa no Ollama nativo (Metal) do MacBook M2 Pro e testa chat + tool calling

Exemplos:
  $0                                    # Executa os 5 passos com confirmacao entre etapas
  $0 --step 1                           # Apenas valida/prepara dataset
  $0 --step 2 --dry-run                 # Testa payload RunPod sem criar Pod
  $0 --step 4 --pod-id abc123xyz        # Baixa GGUF de um Pod especifico
  $0 --dry-run --yes                    # Visualiza o roteiro completo sem executar
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --step) STEP="$2"; shift 2 ;;
    --pod-id) POD_ID="$2"; shift 2 ;;
    --model-name) CLI_MODEL_NAME="$2"; shift 2 ;;
    --quant) QUANT_TYPE="$2"; shift 2 ;;
    --hf-upload) HF_UPLOAD="$2"; shift 2 ;;
    --ssh-key) SSH_KEY="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --gpu) GPU_ARG="$2"; shift 2 ;;
    --cloud-type) CLOUD_TYPE_ARG="$2"; shift 2 ;;
    --yes) AUTO_YES=true; shift ;;
    --auto-terminate) AUTO_TERMINATE=true; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opcao desconhecida: $1" >&2; usage; exit 1 ;;
  esac
done

# Helper compativel com Bash 3.2 do macOS (evita `source <(...)`)
read_state_var() {
  local file="$1"
  local key="$2"
  [ -f "$file" ] || return 0
  awk -F= -v k="$key" '$1 == k { v = substr($0, index($0, "=") + 1); gsub(/^"|"$/, "", v); print v; exit }' "$file"
}

# Carrega estado salvo (POD_ID) se existir e nao foi passado explicitamente
if [ -f "$STATE_FILE" ]; then
  SAVED_POD_ID="$(read_state_var "$STATE_FILE" POD_ID)"
  SAVED_MODEL_NAME="$(read_state_var "$STATE_FILE" MODEL_NAME)"
  [ -z "$POD_ID" ] && [ -n "$SAVED_POD_ID" ] && POD_ID="$SAVED_POD_ID"
  if [ -z "$CLI_MODEL_NAME" ] && [ -z "${NEW_MODEL_NAME_14B-}" ] && [ -z "${NEW_MODEL_NAME-}" ] && [ -n "$SAVED_MODEL_NAME" ]; then
    MODEL_NAME="$SAVED_MODEL_NAME"
  fi
fi

# CLI --model-name sempre tem prioridade maxima
if [ -n "$CLI_MODEL_NAME" ]; then
  MODEL_NAME="$CLI_MODEL_NAME"
fi

QUANT_LOWER="$(echo "$QUANT_TYPE" | tr '[:upper:]' '[:lower:]')"
DEST_DIR="${SCRIPT_DIR}/outputs/downloaded/${TARGET_SLUG}"
LOCAL_GGUF="${DEST_DIR}/${MODEL_NAME}-${QUANT_LOWER}.gguf"

pause_if_needed() {
  local msg="${1:-Pressione [Enter] para continuar ou Ctrl+C para sair...}"
  if [ "$AUTO_YES" = false ] && [ "$DRY_RUN" = false ]; then
    read -r -p "$msg" _
  fi
}

require_pod_id() {
  if [ "$DRY_RUN" = true ] && [ -z "$POD_ID" ]; then
    POD_ID="<POD_ID>"
    return 0
  fi
  if [ -z "$POD_ID" ]; then
    echo "Erro: POD_ID nao encontrado. Rode o passo 2 primeiro ou informe --pod-id <ID>." >&2
    exit 1
  fi
}

should_run() {
  local num="$1"
  local alias_name="$2"
  [ "$STEP" = "all" ] || [ "$STEP" = "$num" ] || [ "$STEP" = "$alias_name" ]
}

step_1_prepare() {
  echo ""
  echo "=================================================================="
  echo " [PASSO 1/5] Preparar ambiente e dataset — ${TARGET_LABEL}"
  echo "=================================================================="
  if [ ! -f "${SCRIPT_DIR}/.env" ]; then
    echo "[aviso] Arquivo .env nao encontrado. Rode 'cp .env.example .env' e preencha RUNPOD_API_KEY."
  else
    echo "[OK] Arquivo .env encontrado."
  fi

  if [ -f "${SCRIPT_DIR}/data/processed/train.jsonl" ]; then
    local n_train
    n_train="$(wc -l < "${SCRIPT_DIR}/data/processed/train.jsonl" | tr -d ' ')"
    echo "[OK] Dataset ja preparado: data/processed/train.jsonl (${n_train} exemplos)."
    return 0
  fi

  local inputs=()
  for f in "${SCRIPT_DIR}"/data/*.jsonl; do
    [ -f "$f" ] && inputs+=("$f")
  done

  if [ "$DRY_RUN" = true ]; then
    echo "[dry-run] Executaria: python3 03_validate_and_split_dataset.py --inputs ${inputs[*]} --out-dir data/processed --max-tokens ${MAX_SEQ_LEN}"
  else
    python3 "${SCRIPT_DIR}/03_validate_and_split_dataset.py" \
      --inputs "${inputs[@]}" \
      --out-dir "${SCRIPT_DIR}/data/processed" \
      --max-tokens "${MAX_SEQ_LEN}"
  fi
  echo "Dica: para mais qualidade antes do treino, rode 'make data-github && make data-claude && make data-prepare'."
}

step_2_deploy() {
  echo ""
  echo "=================================================================="
  echo " [PASSO 2/5] Subir Pod GPU no RunPod (NVIDIA L40S 48GB, 64GB RAM)"
  echo "=================================================================="
  pause_if_needed "Confirmar criacao do Pod pago (~\$0.79-\$1.09/h) no RunPod? [Enter] p/ continuar, Ctrl+C p/ abortar: "

  local args=(--wait --mode "$MODE" --model-name "$MODEL_NAME" --quant "$QUANT_TYPE")
  [ -n "$GPU_ARG" ] && args+=(--gpu "$GPU_ARG")
  [ -n "$CLOUD_TYPE_ARG" ] && args+=(--cloud-type "$CLOUD_TYPE_ARG")
  [ -n "$HF_UPLOAD" ] && args+=(--hf-upload "$HF_UPLOAD")
  [ -n "$SSH_KEY" ] && args+=(--ssh-key "$SSH_KEY")
  [ "$DRY_RUN" = true ] && args+=(--dry-run)

  "${DEPLOY_SCRIPT}" "${args[@]}"

  if [ "$DRY_RUN" = false ] && [ -f "$STATE_FILE" ]; then
    POD_ID="$(read_state_var "$STATE_FILE" POD_ID)"
    echo "[OK] POD_ID ativo: ${POD_ID}"
  fi
}

step_3_train() {
  echo ""
  echo "=================================================================="
  echo " [PASSO 3/5] Sincronizar arquivos e iniciar treino QLoRA em tmux"
  echo "=================================================================="
  require_pod_id
  local key_args=()
  [ -n "$SSH_KEY" ] && key_args=(--ssh-key "$SSH_KEY")

  if [ "$DRY_RUN" = true ]; then
    echo "[dry-run] Executaria: ./runpod_deploy.sh sync --pod-id ${POD_ID} ${key_args[*]-}"
    echo "[dry-run] Executaria: ./runpod_deploy.sh start-remote --pod-id ${POD_ID} ${key_args[*]-}"
    echo "[dry-run] Acompanhamento: ./runpod_deploy.sh logs --pod-id ${POD_ID}"
    return 0
  fi

  "${SCRIPT_DIR}/runpod_deploy.sh" sync --pod-id "$POD_ID" "${key_args[@]+"${key_args[@]}"}"
  "${SCRIPT_DIR}/runpod_deploy.sh" start-remote --pod-id "$POD_ID" "${key_args[@]+"${key_args[@]}"}"
  echo ""
  echo "Treino + exportacao GGUF iniciados em segundo plano (tmux 'finetune')."
  echo "Aguarde ~1h00-1h30 ate aparecer 'PIPELINE_CONCLUIDO' nos logs."
  echo "Comando de log: ./runpod_deploy.sh logs --pod-id ${POD_ID}"
  if [ "$AUTO_YES" = false ]; then
    read -r -p "Deseja acompanhar os logs agora? (s/N) " ans || true
    if [[ "${ans:-N}" =~ ^[sSyY]$ ]]; then
      "${SCRIPT_DIR}/runpod_deploy.sh" logs --pod-id "$POD_ID" ${key_args[@]+"${key_args[@]}"} || true
    fi
  fi
}

step_4_download() {
  echo ""
  echo "=================================================================="
  echo " [PASSO 4/5] Baixar GGUF quantizado (${QUANT_TYPE}) e encerrar Pod"
  echo "=================================================================="
  require_pod_id
  local key_args=()
  [ -n "$SSH_KEY" ] && key_args=(--ssh-key "$SSH_KEY")

  if [ "$DRY_RUN" = true ]; then
    echo "[dry-run] Executaria: ./runpod_deploy.sh download --pod-id ${POD_ID} --model-name ${MODEL_NAME} --quant ${QUANT_TYPE} --dest outputs/downloaded/${TARGET_SLUG} ${key_args[*]-}"
    echo "[dry-run] Depois encerrar Pod: ./runpod_deploy.sh terminate ${POD_ID}"
    return 0
  fi

  pause_if_needed "Certifique-se de que o log exibiu PIPELINE_CONCLUIDO. Pressione [Enter] para baixar... "
  "${SCRIPT_DIR}/runpod_deploy.sh" download \
    --pod-id "$POD_ID" \
    --model-name "$MODEL_NAME" \
    --quant "$QUANT_TYPE" \
    --dest "$DEST_DIR" \
    "${key_args[@]+"${key_args[@]}"}"

  if [ "$AUTO_TERMINATE" = true ]; then
    echo "Encerrando Pod ${POD_ID} (--auto-terminate ativo)..."
    "${SCRIPT_DIR}/runpod_deploy.sh" terminate "$POD_ID"
  elif [ "$AUTO_YES" = false ]; then
    read -r -p "Download concluido! Deseja ENCERRAR o Pod ${POD_ID} agora para parar cobranca? (S/n) " term_ans || true
    if [[ "${term_ans:-S}" =~ ^[sSyY]$ ]]; then
      "${SCRIPT_DIR}/runpod_deploy.sh" terminate "$POD_ID"
    else
      echo "[LEMBRETE] Encerre manualmente quando terminar: ./runpod_deploy.sh terminate ${POD_ID}"
    fi
  else
    echo "[LEMBRETE IMPORTANTE] Encerre o Pod para parar a cobranca: ./runpod_deploy.sh terminate ${POD_ID}"
  fi
}

step_5_ollama() {
  echo ""
  echo "=================================================================="
  echo " [PASSO 5/5] Importar no Ollama nativo (Metal) — MacBook M2 Pro"
  echo "=================================================================="
  echo "Dica de otimizacao (Apple Silicon 32 GB):"
  echo "  launchctl setenv OLLAMA_FLASH_ATTENTION 1"
  echo "  launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0"
  echo "  # (Reinicie o app Ollama apos configurar)"
  echo ""

  if [ "$DRY_RUN" = true ]; then
    echo "[dry-run] Executaria: ./scripts/setup_mac_ollama.sh --gguf ${LOCAL_GGUF} --model-name ${MODEL_NAME} --num-ctx ${NUM_CTX}"
    return 0
  fi

  pause_if_needed "Pressione [Enter] para registrar '${MODEL_NAME}' no Ollama e rodar smoke tests... "
  "${SCRIPT_DIR}/scripts/setup_mac_ollama.sh" \
    --gguf "$LOCAL_GGUF" \
    --model-name "$MODEL_NAME" \
    --num-ctx "$NUM_CTX"
}

should_run 1 prepare  && step_1_prepare
should_run 2 deploy   && step_2_deploy
should_run 3 train    && step_3_train
should_run 4 download && step_4_download
should_run 5 ollama   && step_5_ollama

echo ""
echo "Fluxo '${STEP}' finalizado para ${TARGET_LABEL}!"
