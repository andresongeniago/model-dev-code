#!/usr/bin/env bash
# Helper compartilhado (compativel com Bash 3.2 do macOS sob `set -euo pipefail`)
# para carregar .env preservando variaveis inline e resolver NEW_MODEL_NAME.

load_project_env() {
  local root_dir="$1"

  # Captura overrides inline/ambiente antes de carregar .env
  local _prev_NEW_MODEL_NAME="${NEW_MODEL_NAME-}"
  local _prev_NEW_MODEL_NAME_14B="${NEW_MODEL_NAME_14B-}"
  local _prev_NEW_MODEL_NAME_32B="${NEW_MODEL_NAME_32B-}"
  local _prev_MODEL_NAME="${MODEL_NAME-}"
  local _prev_QUANT_TYPE="${QUANT_TYPE-}"
  local _prev_NUM_CTX="${NUM_CTX-}"
  local _prev_MAX_SEQ_LEN="${MAX_SEQ_LEN-}"
  local _prev_EPOCHS="${EPOCHS-}"
  local _prev_LR="${LR-}"
  local _prev_HF_UPLOAD_REPO="${HF_UPLOAD_REPO-}"
  local _prev_RUNPOD_POD_NAME="${RUNPOD_POD_NAME-}"
  local _prev_RUNPOD_GPU_TYPE="${RUNPOD_GPU_TYPE-}"
  local _prev_RUNPOD_NETWORK_VOLUME_ID="${RUNPOD_NETWORK_VOLUME_ID-}"
  local _prev_RUNPOD_NETWORK_VOLUME_NAME="${RUNPOD_NETWORK_VOLUME_NAME-}"
  local _prev_RUNPOD_DATA_CENTER_ID="${RUNPOD_DATA_CENTER_ID-}"
  local _prev_RUNPOD_STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR-}"
  local _prev_BASE_MODEL="${BASE_MODEL-}"

  if [ -f "${root_dir}/.env" ]; then
    set -a
    # shellcheck disable=SC1090
    source "${root_dir}/.env"
    set +a
  fi

  # Restaura valores inline nao vazios (prioridade maior que .env)
  [ -n "$_prev_NEW_MODEL_NAME" ] && NEW_MODEL_NAME="$_prev_NEW_MODEL_NAME"
  [ -n "$_prev_NEW_MODEL_NAME_14B" ] && NEW_MODEL_NAME_14B="$_prev_NEW_MODEL_NAME_14B"
  [ -n "$_prev_NEW_MODEL_NAME_32B" ] && NEW_MODEL_NAME_32B="$_prev_NEW_MODEL_NAME_32B"
  [ -n "$_prev_MODEL_NAME" ] && MODEL_NAME="$_prev_MODEL_NAME"
  [ -n "$_prev_QUANT_TYPE" ] && QUANT_TYPE="$_prev_QUANT_TYPE"
  [ -n "$_prev_NUM_CTX" ] && NUM_CTX="$_prev_NUM_CTX"
  [ -n "$_prev_MAX_SEQ_LEN" ] && MAX_SEQ_LEN="$_prev_MAX_SEQ_LEN"
  [ -n "$_prev_EPOCHS" ] && EPOCHS="$_prev_EPOCHS"
  [ -n "$_prev_LR" ] && LR="$_prev_LR"
  [ -n "$_prev_HF_UPLOAD_REPO" ] && HF_UPLOAD_REPO="$_prev_HF_UPLOAD_REPO"
  [ -n "$_prev_RUNPOD_POD_NAME" ] && RUNPOD_POD_NAME="$_prev_RUNPOD_POD_NAME"
  [ -n "$_prev_RUNPOD_GPU_TYPE" ] && RUNPOD_GPU_TYPE="$_prev_RUNPOD_GPU_TYPE"
  [ -n "$_prev_RUNPOD_NETWORK_VOLUME_ID" ] && RUNPOD_NETWORK_VOLUME_ID="$_prev_RUNPOD_NETWORK_VOLUME_ID"
  [ -n "$_prev_RUNPOD_NETWORK_VOLUME_NAME" ] && RUNPOD_NETWORK_VOLUME_NAME="$_prev_RUNPOD_NETWORK_VOLUME_NAME"
  [ -n "$_prev_RUNPOD_DATA_CENTER_ID" ] && RUNPOD_DATA_CENTER_ID="$_prev_RUNPOD_DATA_CENTER_ID"
  [ -n "$_prev_RUNPOD_STORAGE_SUBDIR" ] && RUNPOD_STORAGE_SUBDIR="$_prev_RUNPOD_STORAGE_SUBDIR"
  [ -n "$_prev_BASE_MODEL" ] && BASE_MODEL="$_prev_BASE_MODEL"
  return 0
}

resolve_model_name() {
  local profile="${1:-default}"
  local resolved=""

  case "$profile" in
    14b)
      if [ -n "${NEW_MODEL_NAME_14B-}" ]; then
        resolved="$NEW_MODEL_NAME_14B"
      elif [ -n "${NEW_MODEL_NAME-}" ]; then
        case "$NEW_MODEL_NAME" in
          *-14b|*-14B) resolved="$NEW_MODEL_NAME" ;;
          *) resolved="${NEW_MODEL_NAME}-14b" ;;
        esac
      elif [ -n "${MODEL_NAME-}" ]; then
        resolved="$MODEL_NAME"
      else
        resolved="qa-arch-coder-14b"
      fi
      ;;
    32b)
      if [ -n "${NEW_MODEL_NAME_32B-}" ]; then
        resolved="$NEW_MODEL_NAME_32B"
      elif [ -n "${NEW_MODEL_NAME-}" ]; then
        case "$NEW_MODEL_NAME" in
          *-32b|*-32B) resolved="$NEW_MODEL_NAME" ;;
          *) resolved="${NEW_MODEL_NAME}-32b" ;;
        esac
      elif [ -n "${MODEL_NAME-}" ]; then
        resolved="$MODEL_NAME"
      else
        resolved="qa-arch-coder-32b"
      fi
      ;;
    default)
      if [ -n "${NEW_MODEL_NAME-}" ]; then
        resolved="$NEW_MODEL_NAME"
      elif [ -n "${MODEL_NAME-}" ]; then
        resolved="$MODEL_NAME"
      else
        resolved="qa-arch-coder"
      fi
      ;;
    *)
      echo "Erro: perfil invalido em resolve_model_name: '${profile}'." >&2
      return 1
      ;;
  esac

  if ! printf '%s' "$resolved" | grep -Eq '^[a-zA-Z0-9][a-zA-Z0-9._-]*$'; then
    echo "Erro: nome de modelo invalido ('${resolved}'). Use apenas letras, numeros, '.', '_' ou '-' (sem espacos ou '/')." >&2
    return 1
  fi

  printf '%s' "$resolved"
}
