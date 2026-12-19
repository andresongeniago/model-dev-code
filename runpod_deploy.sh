#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# runpod_deploy.sh — Deploy turnkey de fine-tuning QLoRA + export GGUF no RunPod
# ==============================================================================
# Funciona direto do macOS / Linux sem exigir Docker local (modo padrao: bootstrap)
# usando apenas curl, python3, tar, ssh e scp/rsync.
#
# Subcomandos:
#   list-gpus      Lista GPUs >= 24 GB VRAM e precos atuais via API RunPod
#   deploy         Cria um Pod GPU (on-demand ou spot) com presets otimizados
#   status         Mostra status, GPU, custo/h e comando SSH de um Pod
#   sync           Envia scripts e datasets locais para /workspace/llm-finetune-kit
#   start-remote   Instala deps/llama.cpp (idempotente) e inicia pipeline em tmux
#   logs           Acompanha os logs do treino/exportacao em tempo real
#   download       Baixa o GGUF quantizado e Modelfile para o Mac
#   stop           Pausa o Pod (mantem volume)
#   terminate      Encerra o Pod definitivamente (para toda cobranca)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/scripts/load_model_env.sh"
load_project_env "$SCRIPT_DIR"

RUNPOD_GRAPHQL_URL="https://api.runpod.io/graphql"
DEFAULT_BOOTSTRAP_IMAGE="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

usage() {
  cat <<EOF
Uso:
  $0 list-gpus
  $0 list-volumes
  $0 deploy [opcoes]
  $0 status <POD_ID>
  $0 sync (--pod-id <ID> | --ssh-host <IP> --ssh-port <PORT>) [--ssh-key <PATH>]
  $0 start-remote (--pod-id <ID> | --ssh-host <IP> --ssh-port <PORT>) [--ssh-key <PATH>]
  $0 export-remote (--pod-id <ID> | --ssh-host <IP> --ssh-port <PORT>) [--ssh-key <PATH>]
  $0 logs (--pod-id <ID> | --ssh-host <IP> --ssh-port <PORT>) [--ssh-key <PATH>]
  $0 download (--pod-id <ID> | --ssh-host <IP> --ssh-port <PORT>) [--model-name NAME] [--quant Q4_K_M] [--dest outputs/downloaded] [--ssh-key <PATH>]
  $0 stop <POD_ID> [--dry-run]
  $0 terminate <POD_ID> [--dry-run]

Presets de 'deploy' (--preset):
  fast-9am      (padrao) NVIDIA L40S 48GB, Secure, 64GB RAM, 150GB vol — 14B p/ MacBook M2 Pro
  turbo-a100    NVIDIA A100 80GB PCIe, Secure, 80GB RAM, 150GB vol — 14B mais rapido
  budget-4090   NVIDIA GeForce RTX 4090 24GB, 64GB RAM, batch=1/accum=8 — 14B menor custo
  32b-a100      NVIDIA A100 80GB PCIe, Secure, 120GB RAM, 16 vCPU, 250GB vol — 32B p/ Mac mini M6 Pro

Opcoes de 'deploy':
  --preset <fast-9am|turbo-a100|budget-4090|32b-a100>
  --mode <bootstrap|image>   bootstrap (padrao, sem Docker local) ou image (imagem propria GHCR)
  --image <ref>              Imagem Docker customizada (implica --mode image)
  --spot                     Usa Cloud Community/Interruptable (mais barato, com risco de preempcao)
  --cloud-type <TYPE>        SECURE, COMMUNITY ou ALL (padrao: SECURE ou COMMUNITY se --spot)
  --auto-fallback            Se der SUPPLY_CONSTRAINT, tenta GPUs alternativas automaticamente
  --gpu <gpuTypeId>          Sobrescreve o gpuTypeId do preset (desativa fallback automatico)
  --name <pod_name>          Nome do Pod (padrao: qa-arch-coder-trainer)
  --base-model <hf_id>       Modelo base (padrao: do preset ou Qwen/Qwen2.5-Coder-14B-Instruct)
  --model-name <name>        Nome do modelo final (padrao: do preset ou qa-arch-coder)
  --quant <Q4_K_M|Q5_K_M>    Quantizacao GGUF (padrao: Q4_K_M)
  --epochs <N>               Numero de epocas (padrao: 3)
  --max-seq-len <N>          Contexto maximo de treino (padrao: 4096)
  --lr <float>               Taxa de aprendizado (padrao: 1.5e-4 p/ 14B, 1e-4 p/ 32B)
  --batch-size <N>           Batch por GPU
  --grad-accum <N>           Acumulo de gradiente
  --min-ram <GB>             RAM minima do host no RunPod
  --min-vcpu <N>             vCPUs minimos do host no RunPod
  --volume-gb <GB>           Tamanho do volume de Pod comum (ignorado se usar Network Volume)
  --network-volume-id <ID>   ID do Network Volume persistente (padrao: RUNPOD_NETWORK_VOLUME_ID do .env)
  --data-center <DC>         dataCenterId do Network Volume (auto-detectado se vazio)
  --storage-subdir <DIR>     Subpasta dentro de /workspace (padrao: finetune-artifacts)
  --container-disk-gb <GB>   Tamanho do container disk
  --state-file <path>        Salva POD_ID e parametros apos deploy real (nao grava em --dry-run)
  --hf-upload <user/repo>    Upload automatico do GGUF ao Hugging Face ao terminar
  --wait                     Aguarda o Pod subir e SSH ficar disponivel
  --auto-start               Implica --wait, executa sync e start-remote automaticamente
  --ssh-key <path>           Caminho da chave privada SSH (ex.: ~/.ssh/id_ed25519)
  --dry-run                  Exibe resumo e payload GraphQL JSON sem chamar a API
EOF
}

require_api_key() {
  if [ -z "${RUNPOD_API_KEY:-}" ]; then
    echo "Erro: RUNPOD_API_KEY nao definida. Configure no arquivo .env ou exporte na sessao." >&2
    exit 1
  fi
}

runpod_graphql() {
  local payload="$1"
  require_api_key
  local raw_output http_code response
  # Endpoint GraphQL do RunPod exige ?api_key=... na query string (Bearer e apenas na REST API v2)
  raw_output="$(curl -sS -w $'\n%{http_code}' \
    -X POST "${RUNPOD_GRAPHQL_URL}?api_key=${RUNPOD_API_KEY}" \
    -H "Content-Type: application/json" \
    -d "${payload}")"

  http_code="$(printf '%s\n' "$raw_output" | tail -n 1)"
  response="$(printf '%s\n' "$raw_output" | sed '$d')"

  if [[ ! "$http_code" =~ ^2[0-9][0-9]$ ]]; then
    echo "Erro HTTP ${http_code} na API RunPod." >&2
    if [ -n "$response" ]; then
      echo "Resposta: ${response}" >&2
    fi
    if [ "$http_code" = "401" ] || [ "$http_code" = "403" ]; then
      echo "Dica: verifique se RUNPOD_API_KEY no .env esta valida, nao expirou e possui permissao Read/Write em RunPod -> Settings -> API Keys." >&2
    fi
    exit 1
  fi

  RESPONSE_JSON="$response" python3 - <<'PY'
import json
import os
import sys

raw = os.environ.get("RESPONSE_JSON", "").strip()
if not raw:
    sys.stderr.write("Erro: API RunPod retornou corpo vazio.\n")
    sys.exit(1)
try:
    data = json.loads(raw)
except json.JSONDecodeError as exc:
    sys.stderr.write(f"Erro: resposta invalida (nao-JSON) da API RunPod ({exc}): {raw[:200]}\n")
    sys.exit(1)
if data.get("errors"):
    sys.stderr.write("Erro da API RunPod:\n" + json.dumps(data["errors"], indent=2, ensure_ascii=False) + "\n")
    sys.exit(1)
print(json.dumps(data))
PY
}

resolve_ssh_from_pod() {
  local pod_id="$1"
  local payload
  payload="$(POD_ID="$pod_id" python3 - <<'PY'
import json, os
query = """
query PodInfo($podId: String!) {
  pod(input: { podId: $podId }) {
    id
    name
    desiredStatus
    costPerHr
    runtime {
      uptimeInSeconds
      ports {
        ip
        isIpPublic
        privatePort
        publicPort
        type
      }
    }
  }
}
"""
print(json.dumps({"query": query.strip(), "variables": {"podId": os.environ["POD_ID"]}}))
PY
)"
  local resp
  resp="$(runpod_graphql "$payload")"
  RESP_JSON="$resp" python3 - <<'PY'
import json, os, sys

pod = json.loads(os.environ["RESP_JSON"]).get("data", {}).get("pod")
if not pod:
    sys.stderr.write("Pod nao encontrado.\n")
    sys.exit(1)

runtime = pod.get("runtime") or {}
ports = runtime.get("ports") or []
ssh_ip = ""
ssh_port = ""
for p in ports:
    if p.get("privatePort") == 22 and p.get("isIpPublic"):
        ssh_ip = str(p.get("ip") or "")
        ssh_port = str(p.get("publicPort") or "")
        break

if not ssh_ip or not ssh_port:
    sys.exit(2)

print(f"{ssh_ip} {ssh_port}")
PY
}

wait_for_ssh() {
  local pod_id="$1"
  local max_attempts="${2:-40}"
  local attempt=1
  echo "Aguardando Pod ${pod_id} inicializar e expor porta SSH publica..."
  while [ "$attempt" -le "$max_attempts" ]; do
    local result=""
    if result="$(resolve_ssh_from_pod "$pod_id" 2>/dev/null)"; then
      echo "SSH disponivel: ${result} (tentativa ${attempt}/${max_attempts})"
      WAIT_SSH_RESULT="$result"
      return 0
    fi
    echo "  [${attempt}/${max_attempts}] Ainda inicializando... aguardando 10s"
    sleep 10
    attempt=$((attempt + 1))
  done
  echo "Erro: tempo limite atingido aguardando SSH do Pod ${pod_id}." >&2
  return 1
}

build_ssh_opts() {
  local ssh_key="${1:-}"
  SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
  if [ -n "$ssh_key" ]; then
    SSH_OPTS+=(-i "$ssh_key")
  fi
}

cmd_list_gpus() {
  local payload='{"query":"query { gpuTypes { id displayName memoryInGb securePrice communityPrice } }"}'
  local resp
  resp="$(runpod_graphql "$payload")"
  RESP_JSON="$resp" python3 - <<'PY'
import json, os

gpus = json.loads(os.environ["RESP_JSON"]).get("data", {}).get("gpuTypes", [])
filtered = [g for g in gpus if (g.get("memoryInGb") or 0) >= 24]
filtered.sort(key=lambda g: (g.get("memoryInGb") or 0, g.get("securePrice") or 999))

print(f"{'GPU TYPE ID':<34} {'VRAM':>6} {'SECURE $/h':>11} {'COMMUNITY $/h':>14}")
print("-" * 70)
for g in filtered:
    sp = f"${g['securePrice']:.2f}" if g.get("securePrice") else "n/d"
    cp = f"${g['communityPrice']:.2f}" if g.get("communityPrice") else "n/d"
    print(f"{g.get('id',''):<34} {str(g.get('memoryInGb',''))+'GB':>6} {sp:>11} {cp:>14}")
PY
}

cmd_list_volumes() {
  local payload='{"query":"query { myself { networkVolumes { id name size dataCenterId } } }"}'
  local resp
  resp="$(runpod_graphql "$payload")"
  RESP_JSON="$resp" python3 - <<'PY'
import json, os

vols = ((json.loads(os.environ["RESP_JSON"]).get("data") or {}).get("myself") or {}).get("networkVolumes") or []
if not vols:
    print("Nenhum Network Volume encontrado nesta conta.")
    raise SystemExit(0)
print(f"{'VOLUME ID':<28} {'NAME':<30} {'SIZE':>7} {'DATA CENTER':<14}")
print("-" * 82)
for v in vols:
    print(f"{v.get('id',''):<28} {v.get('name',''):<30} {str(v.get('size',''))+'GB':>7} {v.get('dataCenterId',''):<14}")
PY
}

resolve_network_volume_dc() {
  local vol_id="$1"
  local payload='{"query":"query { myself { networkVolumes { id name dataCenterId } } }"}'
  local resp
  resp="$(runpod_graphql "$payload")"
  RESP_JSON="$resp" VOL_ID="$vol_id" python3 - <<'PY'
import json, os
vol_id = os.environ["VOL_ID"]
vols = ((json.loads(os.environ["RESP_JSON"]).get("data") or {}).get("myself") or {}).get("networkVolumes") or []
for v in vols:
    if v.get("id") == vol_id and v.get("dataCenterId"):
        print(v["dataCenterId"])
        break
PY
}

cmd_deploy() {
  local preset="fast-9am"
  local mode="${DEPLOY_MODE:-bootstrap}"
  local custom_image=""
  local spot=false
  local cloud_type_override=""
  local auto_fallback=false
  local gpu_override=""
  local name=""
  local base_model=""
  local model_name=""
  local quant_type="${QUANT_TYPE:-Q4_K_M}"
  local num_ctx="${NUM_CTX:-32768}"
  local epochs="${EPOCHS:-3}"
  local max_seq_len="${MAX_SEQ_LEN:-4096}"
  local lr_override=""
  local batch_size_override=""
  local grad_accum_override=""
  local min_ram_override=""
  local min_vcpu_override=""
  local volume_gb_override=""
  local container_disk_gb_override=""
  local network_volume_id="${RUNPOD_NETWORK_VOLUME_ID:-}"
  local network_volume_name="${RUNPOD_NETWORK_VOLUME_NAME:-}"
  local data_center_id="${RUNPOD_DATA_CENTER_ID:-}"
  local storage_subdir="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
  local state_file=""
  local hf_upload="${HF_UPLOAD_REPO:-}"
  local wait_flag=false
  local auto_start=false
  local ssh_key=""
  local dry_run=false

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --preset) preset="$2"; shift 2 ;;
      --mode) mode="$2"; shift 2 ;;
      --image) custom_image="$2"; mode="image"; shift 2 ;;
      --spot) spot=true; shift ;;
      --cloud-type) cloud_type_override="$2"; shift 2 ;;
      --auto-fallback) auto_fallback=true; shift ;;
      --gpu) gpu_override="$2"; shift 2 ;;
      --name) name="$2"; shift 2 ;;
      --base-model) base_model="$2"; shift 2 ;;
      --model-name) model_name="$2"; shift 2 ;;
      --quant) quant_type="$2"; shift 2 ;;
      --epochs) epochs="$2"; shift 2 ;;
      --max-seq-len) max_seq_len="$2"; shift 2 ;;
      --lr) lr_override="$2"; shift 2 ;;
      --batch-size) batch_size_override="$2"; shift 2 ;;
      --grad-accum) grad_accum_override="$2"; shift 2 ;;
      --min-ram) min_ram_override="$2"; shift 2 ;;
      --min-vcpu) min_vcpu_override="$2"; shift 2 ;;
      --volume-gb) volume_gb_override="$2"; shift 2 ;;
      --network-volume-id) network_volume_id="$2"; shift 2 ;;
      --data-center) data_center_id="$2"; shift 2 ;;
      --storage-subdir) storage_subdir="$2"; shift 2 ;;
      --container-disk-gb) container_disk_gb_override="$2"; shift 2 ;;
      --state-file) state_file="$2"; shift 2 ;;
      --hf-upload) hf_upload="$2"; shift 2 ;;
      --wait) wait_flag=true; shift ;;
      --auto-start) auto_start=true; wait_flag=true; shift ;;
      --ssh-key) ssh_key="$2"; shift 2 ;;
      --dry-run) dry_run=true; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Opcao desconhecida em deploy: $1" >&2; exit 1 ;;
    esac
  done

  local gpu_type="" batch_size="" grad_accum="" lr_val="" min_ram="" min_vcpu="" volume_gb="" container_disk_gb=""
  local preset_base_model="Qwen/Qwen2.5-Coder-14B-Instruct"
  local preset_model_name="qa-arch-coder"
  case "$preset" in
    fast-9am)
      gpu_type="NVIDIA L40S"
      batch_size=2
      grad_accum=4
      lr_val="1.5e-4"
      min_ram=48
      min_vcpu=8
      volume_gb=150
      container_disk_gb=80
      ;;
    turbo-a100)
      gpu_type="NVIDIA A100 80GB PCIe"
      batch_size=4
      grad_accum=2
      lr_val="1.5e-4"
      min_ram=80
      min_vcpu=8
      volume_gb=150
      container_disk_gb=80
      ;;
    budget-4090)
      gpu_type="NVIDIA GeForce RTX 4090"
      batch_size=1
      grad_accum=8
      lr_val="1.5e-4"
      min_ram=64
      min_vcpu=8
      volume_gb=150
      container_disk_gb=80
      ;;
    32b-a100)
      gpu_type="NVIDIA A100 80GB PCIe"
      preset_base_model="Qwen/Qwen2.5-Coder-32B-Instruct"
      preset_model_name="qa-arch-coder-32b"
      batch_size=2
      grad_accum=4
      lr_val="1e-4"
      min_ram=120
      min_vcpu=16
      volume_gb=250
      container_disk_gb=100
      ;;
    *)
      echo "Erro: preset invalido '${preset}'. Use fast-9am, turbo-a100, budget-4090 ou 32b-a100." >&2
      exit 1
      ;;
  esac

  base_model="${base_model:-${BASE_MODEL:-$preset_base_model}}"
  if [ -z "$model_name" ]; then
    if [ "$preset" = "32b-a100" ]; then
      model_name="$(resolve_model_name "32b")"
    else
      model_name="$(resolve_model_name "default")"
    fi
  fi
  name="${name:-${RUNPOD_POD_NAME:-${model_name}-trainer}}"
  [ -n "$gpu_override" ] && gpu_type="$gpu_override"
  [ -n "$lr_override" ] && lr_val="$lr_override"
  [ -n "$batch_size_override" ] && batch_size="$batch_size_override"
  [ -n "$grad_accum_override" ] && grad_accum="$grad_accum_override"
  [ -n "$min_ram_override" ] && min_ram="$min_ram_override"
  [ -n "$min_vcpu_override" ] && min_vcpu="$min_vcpu_override"
  [ -n "$volume_gb_override" ] && volume_gb="$volume_gb_override"
  [ -n "$container_disk_gb_override" ] && container_disk_gb="$container_disk_gb_override"

  local image_name=""
  case "$mode" in
    bootstrap)
      image_name="$DEFAULT_BOOTSTRAP_IMAGE"
      ;;
    image)
      if [ -n "$custom_image" ]; then
        image_name="$custom_image"
      else
        image_name="${DOCKER_REGISTRY:-ghcr.io/seu-usuario}/${DOCKER_IMAGE:-llm-finetune-kit}:${IMAGE_TAG:-latest}"
      fi
      if [[ "$image_name" == *"seu-usuario"* ]]; then
        echo "Erro: imagem Docker ainda contem placeholder ('${image_name}')." >&2
        echo "Defina DOCKER_REGISTRY no .env com seu usuario real (ex.: ghcr.io/<user> ou docker.io/<user>) ou passe --image <ref>." >&2
        echo "Para subir agora sem imagem propria, use --mode bootstrap." >&2
        exit 1
      fi
      ;;
    *)
      echo "Erro: --mode invalido '${mode}'. Use bootstrap ou image." >&2
      exit 1
      ;;
  esac

  # Auto-descobre dataCenterId do Network Volume durante deploy real (exigido pelo RunPod)
  if [ "$dry_run" = false ] && [ -n "$network_volume_id" ] && [ -z "$data_center_id" ]; then
    local detected_dc
    detected_dc="$(resolve_network_volume_dc "$network_volume_id" || true)"
    if [ -n "$detected_dc" ]; then
      data_center_id="$detected_dc"
      echo "Data center detectado para Network Volume ${network_volume_id}: ${data_center_id}"
    else
      echo "[aviso] Nao foi possivel detectar dataCenterId para ${network_volume_id}. Se falhar, defina RUNPOD_DATA_CENTER_ID no .env." >&2
    fi
  fi

  local effective_cloud_type
  if [ -n "$cloud_type_override" ]; then
    effective_cloud_type="$(printf '%s' "$cloud_type_override" | tr '[:lower:]' '[:upper:]')"
  elif [ "$spot" = true ]; then
    effective_cloud_type="COMMUNITY"
  else
    effective_cloud_type="SECURE"
  fi

  local gpu_candidates=("$gpu_type")
  if [ "$auto_fallback" = true ] && [ -z "$gpu_override" ]; then
    case "$preset" in
      fast-9am|turbo-a100|budget-4090)
        gpu_candidates=("NVIDIA L40S" "NVIDIA L40" "NVIDIA RTX 6000 Ada Generation" "NVIDIA A40" "NVIDIA RTX A6000" "NVIDIA A100 80GB PCIe")
        ;;
      32b-a100)
        gpu_candidates=("NVIDIA A100 80GB PCIe" "NVIDIA A100-SXM4-80GB" "NVIDIA H100 PCIe" "NVIDIA H100 80GB HBM3")
        ;;
    esac
  fi

  build_deploy_payload() {
    local target_gpu="$1"
    NAME="$name" \
    IMAGE_NAME="$image_name" \
    GPU_TYPE="$target_gpu" \
    SPOT="$spot" \
    CLOUD_TYPE="$effective_cloud_type" \
    MIN_RAM="$min_ram" \
    MIN_VCPU="$min_vcpu" \
    VOLUME_GB="$volume_gb" \
    NETWORK_VOLUME_ID="$network_volume_id" \
    NETWORK_VOLUME_NAME="$network_volume_name" \
    DATA_CENTER_ID="$data_center_id" \
    STORAGE_SUBDIR="$storage_subdir" \
    CONTAINER_DISK_GB="$container_disk_gb" \
    BASE_MODEL="$base_model" \
    MODEL_NAME="$model_name" \
    QUANT_TYPE="$quant_type" \
    NUM_CTX="$num_ctx" \
    MAX_SEQ_LEN="$max_seq_len" \
    EPOCHS="$epochs" \
    BATCH_SIZE="$batch_size" \
    GRAD_ACCUM="$grad_accum" \
    LR_VAL="$lr_val" \
    HF_TOKEN="${HF_TOKEN:-}" \
    HF_UPLOAD_REPO="$hf_upload" \
    RUN_MODE="${RUN_MODE:-idle}" \
    python3 - <<'PY'
import json
import os

is_spot = os.environ["SPOT"].lower() == "true"
env_list = [
    {"key": "RUN_MODE", "value": os.environ["RUN_MODE"]},
    {"key": "BASE_MODEL", "value": os.environ["BASE_MODEL"]},
    {"key": "MODEL_NAME", "value": os.environ["MODEL_NAME"]},
    {"key": "QUANT_TYPE", "value": os.environ["QUANT_TYPE"]},
    {"key": "NUM_CTX", "value": os.environ["NUM_CTX"]},
    {"key": "MAX_SEQ_LEN", "value": os.environ["MAX_SEQ_LEN"]},
    {"key": "EPOCHS", "value": os.environ["EPOCHS"]},
    {"key": "BATCH_SIZE", "value": os.environ["BATCH_SIZE"]},
    {"key": "GRAD_ACCUM", "value": os.environ["GRAD_ACCUM"]},
    {"key": "LR", "value": os.environ["LR_VAL"]},
    {"key": "RUNPOD_STORAGE_SUBDIR", "value": os.environ["STORAGE_SUBDIR"]},
    {"key": "HF_HOME", "value": "/workspace/.cache/huggingface"},
    {"key": "LLAMA_CPP_DIR", "value": "/opt/llama.cpp"},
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

input_obj = {
    "name": os.environ["NAME"],
    "gpuTypeId": os.environ["GPU_TYPE"],
    "gpuCount": 1,
    "cloudType": os.environ["CLOUD_TYPE"],
    "imageName": os.environ["IMAGE_NAME"],
    "minMemoryInGb": int(os.environ["MIN_RAM"]),
    "minVcpuCount": int(os.environ["MIN_VCPU"]),
    "containerDiskInGb": int(os.environ["CONTAINER_DISK_GB"]),
    "volumeInGb": 0 if net_vol_id else int(os.environ["VOLUME_GB"]),
    "volumeMountPath": "/workspace",
    "ports": "22/tcp,8888/http,8000/http",
    "startSsh": True,
    "startJupyter": True,
    "env": env_list,
}
if net_vol_id:
    input_obj["networkVolumeId"] = net_vol_id
if dc_id:
    input_obj["dataCenterId"] = dc_id

if is_spot:
    query = """
    mutation DeploySpot($input: PodRentInterruptableInput!) {
      podRentInterruptable(input: $input) {
        id
        name
        desiredStatus
        costPerHr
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
        costPerHr
      }
    }
    """

print(json.dumps({"query": query.strip(), "variables": {"input": input_obj}}, indent=2))
PY
  }

  local payload
  payload="$(build_deploy_payload "$gpu_type")"

  if [ "$dry_run" = true ]; then
    echo "=== DRY RUN: Configuracao do Pod RunPod ==="
    echo "Preset       : ${preset} (${mode})"
    echo "GPU          : ${gpu_type} (cloud=${effective_cloud_type}, spot=${spot}, auto_fallback=${auto_fallback})"
    if [ "$auto_fallback" = true ] && [ -z "$gpu_override" ]; then
      echo "Fallback GPUs: ${gpu_candidates[*]}"
    fi
    echo "Hardware min : ${min_ram} GB RAM | ${min_vcpu} vCPUs | ${container_disk_gb} GB container disk"
    if [ -n "$network_volume_id" ]; then
      echo "Net Volume   : ${network_volume_id} (${network_volume_name:-sem nome}) montado em /workspace (dc=${data_center_id:-auto})"
    else
      echo "Pod Volume   : ${volume_gb} GB (efemero ao encerrar)"
    fi
    echo "Pasta saida  : /workspace/${storage_subdir}/${model_name}/{lora,merged,logs,dataset}"
    echo "Imagem       : ${image_name}"
    echo "Modelo       : ${base_model} -> ${model_name} (${quant_type}, ctx=${num_ctx})"
    echo "Hiperparams  : epochs=${epochs}, batch_size=${batch_size}, grad_accum=${grad_accum}, lr=${lr_val}, max_seq_len=${max_seq_len}"
    if [ -n "$state_file" ]; then
      echo "State file   : ${state_file} (nao gravado em --dry-run)"
    fi
    echo "==========================================="
    echo "$payload"
    exit 0
  fi

  local resp=""
  local selected_gpu=""
  local candidate_gpu=""
  local err_file
  err_file="$(mktemp -t runpod-err.XXXXXX)"
  for candidate_gpu in "${gpu_candidates[@]}"; do
    payload="$(build_deploy_payload "$candidate_gpu")"
    if resp="$(runpod_graphql "$payload" 2>"$err_file")"; then
      selected_gpu="$candidate_gpu"
      break
    fi
    if grep -q "SUPPLY_CONSTRAINT" "$err_file"; then
      echo "[aviso] Sem estoque para '${candidate_gpu}' (cloud=${effective_cloud_type}), tentando proxima GPU..." >&2
      continue
    fi
    cat "$err_file" >&2
    rm -f "$err_file"
    exit 1
  done
  rm -f "$err_file"

  if [ -z "$selected_gpu" ] || [ -z "$resp" ]; then
    echo "Erro: nenhuma das GPUs candidatas (${gpu_candidates[*]}) possui estoque agora em cloud=${effective_cloud_type}." >&2
    echo "Dica: tente '--cloud-type ALL' ou rode './runpod_deploy.sh list-gpus'." >&2
    exit 1
  fi
  echo "GPU alocada: ${selected_gpu} (cloud=${effective_cloud_type})"
  local pod_id
  pod_id="$(RESP_JSON="$resp" python3 - <<'PY'
import json, os, sys
data = json.loads(os.environ["RESP_JSON"]).get("data", {})
pod = data.get("podFindAndDeployOnDemand") or data.get("podRentInterruptable")
if not pod or not pod.get("id"):
    sys.stderr.write("Resposta inesperada ao criar Pod.\n")
    sys.exit(1)
print(pod["id"])
PY
)"
  if [ -n "$state_file" ]; then
    cat > "$state_file" <<EOF
POD_ID="${pod_id}"
BASE_MODEL="${base_model}"
MODEL_NAME="${model_name}"
QUANT_TYPE="${quant_type}"
EOF
    echo "Estado salvo em: ${state_file}"
  fi
  echo "Pod criado com sucesso! POD_ID=${pod_id}"
  echo "Para consultar status : $0 status ${pod_id}"
  echo "Para encerrar depois  : $0 terminate ${pod_id}"

  if [ "$wait_flag" = true ]; then
    wait_for_ssh "$pod_id"
    local ssh_host ssh_port
    read -r ssh_host ssh_port <<< "$WAIT_SSH_RESULT"
    echo "SSH pronto: ssh root@${ssh_host} -p ${ssh_port}"
    if [ "$auto_start" = true ]; then
      local key_args=()
      [ -n "$ssh_key" ] && key_args=(--ssh-key "$ssh_key")
      cmd_sync --ssh-host "$ssh_host" --ssh-port "$ssh_port" ${key_args[@]+"${key_args[@]}"}
      cmd_start_remote --ssh-host "$ssh_host" --ssh-port "$ssh_port" ${key_args[@]+"${key_args[@]}"}
    fi
  fi
}

cmd_status() {
  local pod_id="${1:-}"
  if [ -z "$pod_id" ]; then
    echo "Uso: $0 status <POD_ID>" >&2
    exit 1
  fi
  local payload
  payload="$(POD_ID="$pod_id" python3 - <<'PY'
import json, os
query = """
query PodStatus($podId: String!) {
  pod(input: { podId: $podId }) {
    id
    name
    desiredStatus
    costPerHr
    machine {
      gpuDisplayName
    }
    runtime {
      uptimeInSeconds
      ports {
        ip
        isIpPublic
        privatePort
        publicPort
      }
    }
  }
}
"""
print(json.dumps({"query": query.strip(), "variables": {"podId": os.environ["POD_ID"]}}))
PY
)"
  local resp
  resp="$(runpod_graphql "$payload")"
  RESP_JSON="$resp" python3 - <<'PY'
import json, os
pod = json.loads(os.environ["RESP_JSON"]).get("data", {}).get("pod")
if not pod:
    raise SystemExit("Pod nao encontrado.")
runtime = pod.get("runtime") or {}
gpu = (pod.get("machine") or {}).get("gpuDisplayName") or "n/d"
cost = pod.get("costPerHr")
cost_str = f"${cost:.3f}/h" if isinstance(cost, (int, float)) else "n/d"
uptime = runtime.get("uptimeInSeconds") or 0
print(f"ID     : {pod.get('id')}")
print(f"Nome   : {pod.get('name')}")
print(f"Status : {pod.get('desiredStatus')}")
print(f"GPU    : {gpu}")
print(f"Custo  : {cost_str}")
print(f"Uptime : {uptime // 60} min ({uptime}s)")
for p in runtime.get("ports") or []:
    if p.get("privatePort") == 22 and p.get("isIpPublic"):
        print(f"SSH    : ssh root@{p.get('ip')} -p {p.get('publicPort')}")
PY
}

parse_target_args() {
  TARGET_POD_ID=""
  TARGET_SSH_HOST=""
  TARGET_SSH_PORT=""
  TARGET_SSH_KEY=""
  REMAINING_ARGS=()

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --pod-id) TARGET_POD_ID="$2"; shift 2 ;;
      --ssh-host) TARGET_SSH_HOST="$2"; shift 2 ;;
      --ssh-port) TARGET_SSH_PORT="$2"; shift 2 ;;
      --ssh-key) TARGET_SSH_KEY="$2"; shift 2 ;;
      *) REMAINING_ARGS+=("$1"); shift ;;
    esac
  done

  if [ -n "$TARGET_POD_ID" ] && { [ -z "$TARGET_SSH_HOST" ] || [ -z "$TARGET_SSH_PORT" ]; }; then
    local resolved
    resolved="$(resolve_ssh_from_pod "$TARGET_POD_ID")"
    read -r TARGET_SSH_HOST TARGET_SSH_PORT <<< "$resolved"
  fi

  if [ -z "$TARGET_SSH_HOST" ] || [ -z "$TARGET_SSH_PORT" ]; then
    echo "Erro: informe --pod-id <ID> OU --ssh-host <IP> --ssh-port <PORT>." >&2
    exit 1
  fi
}

cmd_sync() {
  parse_target_args "$@"
  build_ssh_opts "$TARGET_SSH_KEY"

  local include_paths=(
    "01_extract_github_dataset.py"
    "02_generate_claude_dataset.py"
    "03_validate_and_split_dataset.py"
    "04_finetune_qlora.py"
    "05_export_vllm_ollama.py"
    "06_eval_metrics.py"
    "training_metrics.py"
    "run_metrics.sh"
    "scripts/load_model_env.sh"
    "requirements-data.txt"
    "requirements-train.txt"
    "Modelfile"
    "docker/entrypoint.sh"
  )
  for f in "${SCRIPT_DIR}"/data/*.jsonl; do
    [ -f "$f" ] && include_paths+=("data/$(basename "$f")")
  done
  if [ -d "${SCRIPT_DIR}/data/processed" ]; then
    for f in "${SCRIPT_DIR}"/data/processed/*.jsonl; do
      [ -f "$f" ] && include_paths+=("data/processed/$(basename "$f")")
    done
  fi

  echo "Sincronizando scripts e datasets para root@${TARGET_SSH_HOST}:${TARGET_SSH_PORT}:/workspace/llm-finetune-kit ..."
  COPYFILE_DISABLE=1 tar --no-xattrs -C "$SCRIPT_DIR" --exclude='.git' --exclude='.env' --exclude='outputs' --exclude='.venv' --exclude='__pycache__' --exclude='._*' -czf - "${include_paths[@]}" \
    | ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" \
      "mkdir -p /workspace/llm-finetune-kit/scripts /workspace/llm-finetune-kit/docker /workspace/outputs /workspace/logs /workspace/.cache/huggingface && rm -f /workspace/llm-finetune-kit/data/._*.jsonl /workspace/llm-finetune-kit/data/processed/._*.jsonl && tar --no-same-owner --no-same-permissions --warning=no-unknown-keyword -xzf - -C /workspace/llm-finetune-kit && chmod +x /workspace/llm-finetune-kit/docker/entrypoint.sh /workspace/llm-finetune-kit/run_metrics.sh /workspace/llm-finetune-kit/scripts/load_model_env.sh"
  echo "Sync concluido!"
}

cmd_start_remote() {
  parse_target_args "$@"
  build_ssh_opts "$TARGET_SSH_KEY"

  echo "Criando e disparando /workspace/run_pipeline.sh em sessao tmux 'finetune'..."
  ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" 'bash -s' <<'REMOTE'
set -euo pipefail
mkdir -p /workspace/logs /workspace/outputs /workspace/.cache/huggingface

cat > /workspace/run_pipeline.sh <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/opt/llama.cpp}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-${NEW_MODEL_NAME:-qa-arch-coder}}"
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"
NUM_CTX="${NUM_CTX:-32768}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-1.5e-4}"
STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
RUN_ROOT="/workspace/${STORAGE_SUBDIR}/${MODEL_NAME}"

mkdir -p "${RUN_ROOT}/lora" "${RUN_ROOT}/merged" "${RUN_ROOT}/logs" "${RUN_ROOT}/dataset"
echo "[storage] Artefatos persistentes em: ${RUN_ROOT}"

APP_DIR="/workspace/llm-finetune-kit"
if [ ! -f "${APP_DIR}/04_finetune_qlora.py" ] && [ -f "/app/04_finetune_qlora.py" ]; then
  APP_DIR="/app"
fi
cd "$APP_DIR"

echo "[1/5] Verificando dependencias Python e llama.cpp..."
if ! command -v tmux >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends git cmake build-essential curl tmux libcurl4-openssl-dev ca-certificates
fi
# Remove torchvision/torchaudio (nao usados por LLMs de texto/codigo e evitam 'operator torchvision::nms does not exist')
pip uninstall -y torchvision torchaudio 2>/dev/null || true
pip install --no-cache-dir -r requirements-train.txt

if ! python3 -c "import torch, transformers, peft, trl; from peft import LoraConfig; from trl import SFTTrainer; assert torch.cuda.is_available(), 'CUDA indisponivel'; print('ML stack OK:', torch.__version__, transformers.__version__, peft.__version__, trl.__version__)"; then
  echo "[1/5] Reparando torch==2.4.0 CUDA 12.4..."
  pip uninstall -y torchvision torchaudio 2>/dev/null || true
  pip install --no-cache-dir --force-reinstall --no-deps torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
  python3 -c "import torch, transformers, peft, trl; from peft import LoraConfig; from trl import SFTTrainer; assert torch.cuda.is_available(), 'CUDA indisponivel'; print('ML stack OK:', torch.__version__, transformers.__version__, peft.__version__, trl.__version__)"
fi

if [ ! -x "${LLAMA_CPP_DIR}/build/bin/llama-quantize" ]; then
  echo "[1/5] Compilando llama-quantize (CPU) em ${LLAMA_CPP_DIR}..."
  if [ ! -d "${LLAMA_CPP_DIR}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_DIR}"
  fi
  cmake -S "${LLAMA_CPP_DIR}" -B "${LLAMA_CPP_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=OFF \
    -DLLAMA_CURL=OFF \
    -DBUILD_SHARED_LIBS=OFF
  cmake --build "${LLAMA_CPP_DIR}/build" --config Release --target llama-quantize -j"$(nproc)"
fi

echo "[2/5] Validando dataset..."
TRAIN_FILE="/workspace/llm-finetune-kit/data/processed/train.jsonl"
VAL_FILE="/workspace/llm-finetune-kit/data/processed/val.jsonl"
if [ ! -f "$TRAIN_FILE" ]; then
  INPUTS=()
  for f in /workspace/llm-finetune-kit/data/*.jsonl; do
    [ -f "$f" ] && INPUTS+=("$f")
  done
  python3 03_validate_and_split_dataset.py \
    --inputs "${INPUTS[@]}" \
    --out-dir /workspace/llm-finetune-kit/data/processed \
    --max-tokens "$MAX_SEQ_LEN"
fi
cp -f "$TRAIN_FILE" "${RUN_ROOT}/dataset/" 2>/dev/null || true
cp -f "$VAL_FILE" "${RUN_ROOT}/dataset/" 2>/dev/null || true
cp -f /workspace/llm-finetune-kit/data/processed/dataset_report.json "${RUN_ROOT}/dataset/" 2>/dev/null || true

echo "[3/5] Iniciando fine-tuning QLoRA (${BASE_MODEL})..."
ADAPTER_DIR="${RUN_ROOT}/lora"
MERGED_DIR="${RUN_ROOT}/merged"
python3 04_finetune_qlora.py \
  --base-model "$BASE_MODEL" \
  --train-file "$TRAIN_FILE" \
  --val-file "$VAL_FILE" \
  --output-dir "$ADAPTER_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --max-seq-len "$MAX_SEQ_LEN" \
  --metrics-txt "${RUN_ROOT}/logs/training_metrics.txt" \
  --resume-from-checkpoint auto

echo "[4/5] Merge CPU + conversao GGUF (${QUANT_TYPE})..."
EXTRA_EXPORT=()
if [ -n "${HF_UPLOAD_REPO:-}" ]; then
  EXTRA_EXPORT+=(--push-to-hub "$HF_UPLOAD_REPO")
fi
python3 05_export_vllm_ollama.py \
  --base-model "$BASE_MODEL" \
  --adapter-dir "$ADAPTER_DIR" \
  --merged-dir "$MERGED_DIR" \
  --model-name "$MODEL_NAME" \
  --num-ctx "$NUM_CTX" \
  --merge-device cpu \
  --export-gguf \
  --quant "$QUANT_TYPE" \
  --llama-cpp-dir "$LLAMA_CPP_DIR" \
  --work-dir auto \
  --cleanup-merged \
  --cleanup-f16 \
  ${EXTRA_EXPORT[@]+"${EXTRA_EXPORT[@]}"}

QUANT_LOWER="$(echo "$QUANT_TYPE" | tr '[:upper:]' '[:lower:]')"
GGUF_OUT="${MERGED_DIR}/${MODEL_NAME}-${QUANT_LOWER}.gguf"
echo "[5/5] PIPELINE_CONCLUIDO"
ls -lh "$GGUF_OUT" "${MERGED_DIR}/Modelfile"
if [ -f "${RUN_ROOT}/logs/training_metrics.txt" ]; then
  ls -lh "${RUN_ROOT}/logs/training_metrics.txt"
fi
INNER
chmod +x /workspace/run_pipeline.sh

if ! command -v tmux >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends tmux
fi

STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
MODEL_NAME_EFF="${MODEL_NAME:-${NEW_MODEL_NAME:-qa-arch-coder}}"
RUN_ROOT="/workspace/${STORAGE_SUBDIR}/${MODEL_NAME_EFF}"
mkdir -p "${RUN_ROOT}/logs" /workspace/logs
touch "${RUN_ROOT}/logs/finetune.log"
ln -sfn "${RUN_ROOT}/logs/finetune.log" /workspace/logs/finetune.log

tmux kill-session -t finetune 2>/dev/null || true
tmux new-session -d -s finetune "bash /workspace/run_pipeline.sh 2>&1 | tee -a '${RUN_ROOT}/logs/finetune.log'"
echo "Sessao tmux 'finetune' iniciada. Log persistente: ${RUN_ROOT}/logs/finetune.log"
REMOTE

  echo "Para acompanhar os logs:"
  if [ -n "$TARGET_POD_ID" ]; then
    echo "  $0 logs --pod-id ${TARGET_POD_ID}"
  else
    echo "  $0 logs --ssh-host ${TARGET_SSH_HOST} --ssh-port ${TARGET_SSH_PORT}"
  fi
}

cmd_export_remote() {
  parse_target_args "$@"
  build_ssh_opts "$TARGET_SSH_KEY"

  echo "Criando e disparando /workspace/run_export_only.sh em sessao tmux 'finetune'..."
  ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" 'bash -s' <<'REMOTE'
set -euo pipefail
mkdir -p /workspace/logs /workspace/outputs /workspace/.cache/huggingface

cat > /workspace/run_export_only.sh <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/opt/llama.cpp}"
export PYTHONUNBUFFERED=1

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-${NEW_MODEL_NAME:-qa-arch-coder}}"
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"
NUM_CTX="${NUM_CTX:-32768}"
STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
RUN_ROOT="/workspace/${STORAGE_SUBDIR}/${MODEL_NAME}"
ADAPTER_DIR="${RUN_ROOT}/lora"
MERGED_DIR="${RUN_ROOT}/merged"

APP_DIR="/workspace/llm-finetune-kit"
if [ ! -f "${APP_DIR}/05_export_vllm_ollama.py" ] && [ -f "/app/05_export_vllm_ollama.py" ]; then
  APP_DIR="/app"
fi
cd "$APP_DIR"

if [ ! -f "${ADAPTER_DIR}/adapter_config.json" ]; then
  echo "Erro: adaptador LoRA nao encontrado em ${ADAPTER_DIR}/adapter_config.json." >&2
  echo "Verifique se o treino foi concluido antes de rodar export-remote." >&2
  exit 1
fi

mkdir -p "$MERGED_DIR" "${RUN_ROOT}/logs"
echo "Limpando artefatos parciais anteriores em ${MERGED_DIR}..."
rm -f "${MERGED_DIR}"/*.safetensors "${MERGED_DIR}"/*.bin "${MERGED_DIR}/model.safetensors.index.json" "${MERGED_DIR}"/*-f16.gguf

echo "Espaco em disco disponivel:"
df -h /workspace /tmp || true

echo "[4/5] Merge CPU + conversao GGUF (${QUANT_TYPE}) com staging automatico..."
EXTRA_EXPORT=()
if [ -n "${HF_UPLOAD_REPO:-}" ]; then
  EXTRA_EXPORT+=(--push-to-hub "$HF_UPLOAD_REPO")
fi
python3 05_export_vllm_ollama.py \
  --base-model "$BASE_MODEL" \
  --adapter-dir "$ADAPTER_DIR" \
  --merged-dir "$MERGED_DIR" \
  --model-name "$MODEL_NAME" \
  --num-ctx "$NUM_CTX" \
  --merge-device cpu \
  --export-gguf \
  --quant "$QUANT_TYPE" \
  --llama-cpp-dir "$LLAMA_CPP_DIR" \
  --work-dir auto \
  --cleanup-merged \
  --cleanup-f16 \
  ${EXTRA_EXPORT[@]+"${EXTRA_EXPORT[@]}"}

QUANT_LOWER="$(echo "$QUANT_TYPE" | tr '[:upper:]' '[:lower:]')"
GGUF_OUT="${MERGED_DIR}/${MODEL_NAME}-${QUANT_LOWER}.gguf"
echo "[5/5] PIPELINE_CONCLUIDO"
ls -lh "$GGUF_OUT" "${MERGED_DIR}/Modelfile"
if [ -f "${RUN_ROOT}/logs/training_metrics.txt" ]; then
  ls -lh "${RUN_ROOT}/logs/training_metrics.txt"
fi
INNER
chmod +x /workspace/run_export_only.sh

if ! command -v tmux >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends tmux
fi

STORAGE_SUBDIR="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
MODEL_NAME_EFF="${MODEL_NAME:-${NEW_MODEL_NAME:-qa-arch-coder}}"
RUN_ROOT="/workspace/${STORAGE_SUBDIR}/${MODEL_NAME_EFF}"
mkdir -p "${RUN_ROOT}/logs" /workspace/logs
touch "${RUN_ROOT}/logs/finetune.log"
ln -sfn "${RUN_ROOT}/logs/finetune.log" /workspace/logs/finetune.log

tmux kill-session -t finetune 2>/dev/null || true
tmux new-session -d -s finetune "bash /workspace/run_export_only.sh 2>&1 | tee -a '${RUN_ROOT}/logs/finetune.log'"
echo "Sessao tmux 'finetune' iniciada (somente exportacao GGUF). Log persistente: ${RUN_ROOT}/logs/finetune.log"
REMOTE

  echo "Para acompanhar os logs:"
  if [ -n "$TARGET_POD_ID" ]; then
    echo "  $0 logs --pod-id ${TARGET_POD_ID}"
  else
    echo "  $0 logs --ssh-host ${TARGET_SSH_HOST} --ssh-port ${TARGET_SSH_PORT}"
  fi
}

cmd_logs() {
  parse_target_args "$@"
  build_ssh_opts "$TARGET_SSH_KEY"
  ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" "touch /workspace/logs/finetune.log && tail -n 100 -f /workspace/logs/finetune.log"
}

cmd_download() {
  local model_name
  model_name="$(resolve_model_name "default")"
  local quant_type="${QUANT_TYPE:-Q4_K_M}"
  local dest="outputs/downloaded"

  local pass_args=()
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --model-name) model_name="$2"; shift 2 ;;
      --quant) quant_type="$2"; shift 2 ;;
      --dest) dest="$2"; shift 2 ;;
      *) pass_args+=("$1"); shift ;;
    esac
  done

  parse_target_args ${pass_args[@]+"${pass_args[@]}"}
  build_ssh_opts "$TARGET_SSH_KEY"
  mkdir -p "$dest"

  local quant_lower
  quant_lower="$(echo "$quant_type" | tr '[:upper:]' '[:lower:]')"
  local storage_subdir="${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}"
  local persistent_dir="/workspace/${storage_subdir}/${model_name}/merged"
  local legacy_dir="/workspace/outputs/merged-${model_name}"
  local remote_dir="$persistent_dir"
  local remote_gguf="${remote_dir}/${model_name}-${quant_lower}.gguf"
  local remote_mf="${remote_dir}/Modelfile"

  if ! ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" "test -f '${remote_gguf}'"; then
    if ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" "test -f '${legacy_dir}/${model_name}-${quant_lower}.gguf'"; then
      remote_dir="$legacy_dir"
      remote_gguf="${remote_dir}/${model_name}-${quant_lower}.gguf"
      remote_mf="${remote_dir}/Modelfile"
    else
      echo "Arquivo ainda nao encontrado no Pod: ${persistent_dir}/${model_name}-${quant_lower}.gguf (nem em ${legacy_dir})" >&2
      echo "O treino/exportacao pode estar em andamento. Verifique com:" >&2
      if [ -n "$TARGET_POD_ID" ]; then
        echo "  $0 logs --pod-id ${TARGET_POD_ID}" >&2
      else
        echo "  $0 logs --ssh-host ${TARGET_SSH_HOST} --ssh-port ${TARGET_SSH_PORT}" >&2
      fi
      exit 1
    fi
  fi

  echo "Baixando ${remote_gguf} e Modelfile para ${dest}/ ..."
  if command -v rsync >/dev/null 2>&1; then
    rsync -avP -e "ssh ${SSH_OPTS[*]} -p ${TARGET_SSH_PORT}" \
      "root@${TARGET_SSH_HOST}:${remote_gguf}" \
      "root@${TARGET_SSH_HOST}:${remote_mf}" \
      "${dest}/"
  else
    scp "${SSH_OPTS[@]}" -P "$TARGET_SSH_PORT" \
      "root@${TARGET_SSH_HOST}:${remote_gguf}" \
      "root@${TARGET_SSH_HOST}:${remote_mf}" \
      "${dest}/"
  fi

  local remote_metrics="/workspace/${storage_subdir}/${model_name}/logs/training_metrics.txt"
  if ssh "${SSH_OPTS[@]}" -p "$TARGET_SSH_PORT" "root@${TARGET_SSH_HOST}" "test -f '${remote_metrics}'"; then
    echo "Baixando relatorio de metricas (${remote_metrics}) para ${dest}/training_metrics.txt ..."
    scp "${SSH_OPTS[@]}" -P "$TARGET_SSH_PORT" \
      "root@${TARGET_SSH_HOST}:${remote_metrics}" \
      "${dest}/training_metrics.txt" || true
  fi

  echo ""
  echo "Download concluido em ${dest}/${model_name}-${quant_lower}.gguf"
  echo "Proximos passos:"
  echo "  1. IMPORTANTE — encerre o Pod para parar a cobranca:"
  if [ -n "$TARGET_POD_ID" ]; then
    echo "     $0 terminate ${TARGET_POD_ID}"
  else
    echo "     $0 terminate <POD_ID>"
  fi
  echo "  2. Importe no Ollama nativo (Metal) do MacBook M2 Pro:"
  echo "     ./scripts/setup_mac_ollama.sh --gguf ${dest}/${model_name}-${quant_lower}.gguf --model-name ${model_name}"
}

cmd_power() {
  local action="$1"
  shift
  local pod_id="${1:-}"
  shift || true
  local dry_run=false
  if [ "${1:-}" = "--dry-run" ]; then
    dry_run=true
  fi
  if [ -z "$pod_id" ]; then
    echo "Uso: $0 ${action} <POD_ID> [--dry-run]" >&2
    exit 1
  fi

  local payload
  payload="$(ACTION="$action" POD_ID="$pod_id" python3 - <<'PY'
import json, os
action = os.environ["ACTION"]
pod_id = os.environ["POD_ID"]
if action == "stop":
    query = "mutation StopPod($id: String!) { podStop(input: { podId: $id }) { id desiredStatus } }"
else:
    query = "mutation TermPod($id: String!) { podTerminate(input: { podId: $id }) }"
print(json.dumps({"query": query, "variables": {"id": pod_id}}, indent=2))
PY
)"

  if [ "$dry_run" = true ]; then
    echo "$payload"
    exit 0
  fi

  runpod_graphql "$payload"
  echo "Acao '${action}' enviada para Pod ${pod_id}."
}

SUBCMD="${1:-}"
if [ -z "$SUBCMD" ] || [ "$SUBCMD" = "-h" ] || [ "$SUBCMD" = "--help" ]; then
  usage
  exit 0
fi
shift

case "$SUBCMD" in
  list-gpus) cmd_list_gpus "$@" ;;
  list-volumes) cmd_list_volumes "$@" ;;
  deploy) cmd_deploy "$@" ;;
  status) cmd_status "$@" ;;
  sync) cmd_sync "$@" ;;
  start-remote) cmd_start_remote "$@" ;;
  export-remote) cmd_export_remote "$@" ;;
  logs) cmd_logs "$@" ;;
  download) cmd_download "$@" ;;
  stop) cmd_power stop "$@" ;;
  terminate) cmd_power terminate "$@" ;;
  *)
    echo "Subcomando desconhecido: ${SUBCMD}" >&2
    usage
    exit 1
    ;;
esac
