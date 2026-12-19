#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/load_model_env.sh"
load_project_env "$REPO_ROOT"

SUBCMD="${1:-}"
if [ -z "$SUBCMD" ] || [ "$SUBCMD" = "-h" ] || [ "$SUBCMD" = "--help" ]; then
  cat <<EOF
Uso:
  $0 create-template [--dry-run] [--name NOME] [--image IMG]
  $0 deploy-pod [--dry-run] [--spot] [--gpu GPU_TYPE] [--template-id ID] [--name NOME] [--run-mode MODE]

Variaveis de ambiente relevantes (.env):
  RUNPOD_API_KEY, DOCKER_REGISTRY, DOCKER_IMAGE, IMAGE_TAG, RUNPOD_GPU_TYPE,
  HF_TOKEN, HF_UPLOAD_REPO, BASE_MODEL, MODEL_NAME, QUANT_TYPE, NUM_CTX, MAX_SEQ_LEN, RUN_MODE
EOF
  exit 0
fi
shift

DRY_RUN=false
SPOT=false
GPU_TYPE="${RUNPOD_GPU_TYPE:-NVIDIA L40S}"
REGISTRY="${DOCKER_REGISTRY:-ghcr.io/seu-usuario}"
IMAGE="${DOCKER_IMAGE:-llm-finetune-kit}"
TAG="${IMAGE_TAG:-latest}"
FULL_IMAGE="${REGISTRY}/${IMAGE}:${TAG}"
TEMPLATE_ID="${RUNPOD_TEMPLATE_ID:-}"
NAME="${RUNPOD_POD_NAME:-qa-arch-coder-trainer}"
CONTAINER_DISK_GB="${RUNPOD_CONTAINER_DISK_GB:-120}"
VOLUME_GB="${RUNPOD_VOLUME_GB:-150}"
RUN_MODE_VAL="${RUN_MODE:-idle}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --spot)
      SPOT=true
      shift
      ;;
    --gpu)
      GPU_TYPE="$2"
      shift 2
      ;;
    --image)
      FULL_IMAGE="$2"
      shift 2
      ;;
    --template-id)
      TEMPLATE_ID="$2"
      shift 2
      ;;
    --name)
      NAME="$2"
      shift 2
      ;;
    --run-mode)
      RUN_MODE_VAL="$2"
      shift 2
      ;;
    *)
      echo "Opcao desconhecida: $1" >&2
      exit 1
      ;;
  esac
done

PAYLOAD="$(
  SUBCMD="$SUBCMD" \
  NAME="$NAME" \
  FULL_IMAGE="$FULL_IMAGE" \
  TEMPLATE_ID="$TEMPLATE_ID" \
  GPU_TYPE="$GPU_TYPE" \
  SPOT="$SPOT" \
  CONTAINER_DISK_GB="$CONTAINER_DISK_GB" \
  VOLUME_GB="$VOLUME_GB" \
  RUN_MODE_VAL="$RUN_MODE_VAL" \
  BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct}" \
  MODEL_NAME="$(resolve_model_name "default")" \
  QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}" \
  NUM_CTX="${NUM_CTX:-32768}" \
  MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}" \
  HF_TOKEN="${HF_TOKEN:-}" \
  HF_UPLOAD_REPO="${HF_UPLOAD_REPO:-}" \
  NETWORK_VOLUME_ID="${RUNPOD_NETWORK_VOLUME_ID:-}" \
  NETWORK_VOLUME_NAME="${RUNPOD_NETWORK_VOLUME_NAME:-}" \
  DATA_CENTER_ID="${RUNPOD_DATA_CENTER_ID:-}" \
  STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}" \
  python3 - <<'PY'
import json
import os
import sys

subcmd = os.environ["SUBCMD"]
env_list = [
    {"key": "RUN_MODE", "value": os.environ["RUN_MODE_VAL"]},
    {"key": "BASE_MODEL", "value": os.environ["BASE_MODEL"]},
    {"key": "MODEL_NAME", "value": os.environ["MODEL_NAME"]},
    {"key": "QUANT_TYPE", "value": os.environ["QUANT_TYPE"]},
    {"key": "NUM_CTX", "value": os.environ["NUM_CTX"]},
    {"key": "MAX_SEQ_LEN", "value": os.environ["MAX_SEQ_LEN"]},
    {"key": "RUNPOD_STORAGE_SUBDIR", "value": os.environ["STORAGE_SUBDIR"]},
]
net_vol_id = os.environ.get("NETWORK_VOLUME_ID", "").strip()
net_vol_name = os.environ.get("NETWORK_VOLUME_NAME", "").strip()
dc_id = os.environ.get("DATA_CENTER_ID", "").strip()
if net_vol_id:
    env_list.append({"key": "RUNPOD_NETWORK_VOLUME_ID", "value": net_vol_id})
if net_vol_name:
    env_list.append({"key": "RUNPOD_NETWORK_VOLUME_NAME", "value": net_vol_name})
if os.environ.get("HF_TOKEN"):
    env_list.append({"key": "HF_TOKEN", "value": os.environ["HF_TOKEN"]})
if os.environ.get("HF_UPLOAD_REPO"):
    env_list.append({"key": "HF_UPLOAD_REPO", "value": os.environ["HF_UPLOAD_REPO"]})

if subcmd == "create-template":
    query = """
    mutation SaveTemplate($input: SaveTemplateInput!) {
      saveTemplate(input: $input) {
        id
        name
        imageName
      }
    }
    """
    variables = {
        "input": {
            "name": os.environ["NAME"],
            "imageName": os.environ["FULL_IMAGE"],
            "containerDiskInGb": int(os.environ["CONTAINER_DISK_GB"]),
            "volumeInGb": 0 if net_vol_id else int(os.environ["VOLUME_GB"]),
            "volumeMountPath": "/workspace",
            "ports": "22/tcp,8888/http,8000/http",
            "startJupyter": True,
            "startSsh": True,
            "env": env_list,
        }
    }
elif subcmd == "deploy-pod":
    is_spot = os.environ["SPOT"].lower() == "true"
    input_obj = {
        "name": os.environ["NAME"],
        "gpuTypeId": os.environ["GPU_TYPE"],
        "gpuCount": 1,
        "cloudType": "COMMUNITY" if is_spot else "SECURE",
        "containerDiskInGb": int(os.environ["CONTAINER_DISK_GB"]),
        "volumeInGb": 0 if net_vol_id else int(os.environ["VOLUME_GB"]),
        "volumeMountPath": "/workspace",
        "ports": "22/tcp,8888/http,8000/http",
        "env": env_list,
    }
    if net_vol_id:
        input_obj["networkVolumeId"] = net_vol_id
    if dc_id:
        input_obj["dataCenterId"] = dc_id
    if os.environ.get("TEMPLATE_ID"):
        input_obj["templateId"] = os.environ["TEMPLATE_ID"]
    else:
        input_obj["imageName"] = os.environ["FULL_IMAGE"]

    if is_spot:
        query = """
        mutation DeploySpot($input: PodRentInterruptableInput!) {
          podRentInterruptable(input: $input) {
            id
            name
            desiredStatus
          }
        }
        """
        input_obj["bidPerGpu"] = 0.5
    else:
        query = """
        mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            name
            desiredStatus
          }
        }
        """
    variables = {"input": input_obj}
else:
    sys.stderr.write(f"Subcomando invalido: {subcmd}\n")
    sys.exit(1)

print(json.dumps({"query": query.strip(), "variables": variables}, indent=2))
PY
)"

if [ "$DRY_RUN" = true ]; then
  echo "$PAYLOAD"
  exit 0
fi

if [ -z "${RUNPOD_API_KEY:-}" ]; then
  echo "Erro: defina RUNPOD_API_KEY no ambiente ou .env (ou use --dry-run)." >&2
  exit 1
fi

# Endpoint GraphQL do RunPod exige ?api_key=... na query string (Bearer e apenas na REST API v2)
RAW_OUTPUT="$(curl -sS -w $'\n%{http_code}' \
  -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD")"
HTTP_CODE="$(printf '%s\n' "$RAW_OUTPUT" | tail -n 1)"
RESPONSE_BODY="$(printf '%s\n' "$RAW_OUTPUT" | sed '$d')"

if [[ ! "$HTTP_CODE" =~ ^2[0-9][0-9]$ ]]; then
  echo "Erro HTTP ${HTTP_CODE} na API RunPod." >&2
  [ -n "$RESPONSE_BODY" ] && echo "Resposta: ${RESPONSE_BODY}" >&2
  if [ "$HTTP_CODE" = "401" ] || [ "$HTTP_CODE" = "403" ]; then
    echo "Dica: verifique se RUNPOD_API_KEY no .env esta valida e tem permissao Read/Write em RunPod -> Settings -> API Keys." >&2
  fi
  exit 1
fi
echo "$RESPONSE_BODY"
