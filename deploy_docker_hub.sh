#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# deploy_docker_hub.sh — Build linux/amd64, publicacao publica no Docker Hub
# e verificacao de disponibilidade para o RunPod.
#
# Suporta 2 modos:
#   - gha   (padrao quando docker nao esta instalado): usa GitHub Actions
#           (compilacao nativa linux/amd64 rapida, sem instalar Docker no Mac).
#   - local (quando docker/OrbStack esta ativo): faz login, buildx e push local.
#
# Compatibilidade: macOS Bash 3.2+ sob `set -euo pipefail`.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/scripts/load_model_env.sh"
load_project_env "$SCRIPT_DIR"

METHOD="auto"
TARGET="train"
DOCKER_USER_ARG=""
DOCKER_IMAGE_ARG=""
DOCKER_TAG_ARG=""
CLEAN_ENV_EXAMPLE=false
INSTALL_ORBSTACK=false
VERIFY_ONLY=false
DRY_RUN=false
SKIP_SECRET_CHECK=false
SKIP_SECRETS=false
AUTO_YES=false

usage() {
  cat <<EOF
Uso: $0 [opcoes]

Opcoes:
  --method <auto|gha|local>   Metodo de build/push (padrao: auto)
  --target <train|data|serve> Imagem alvo (padrao: train)
  --user <usuario>            Usuario do Docker Hub (padrao: DOCKER_REGISTRY do .env)
  --image <nome>              Nome da imagem (padrao: DOCKER_IMAGE do .env)
  --tag <tag>                 Tag da imagem (padrao: IMAGE_TAG do .env ou latest)
  --clean-env-example         Remove chaves reais de .env.example / env.example (NAO altera .env)
  --skip-secrets              Pula 'gh secret set' (use se ja configurou os secrets na UI web)
  --install-orbstack          (local/macOS) Instala e abre OrbStack se docker estiver ausente
  --verify-only               Apenas verifica se a imagem esta publica no Docker Hub
  --dry-run                   Exibe todos os passos/comandos sem alterar git, secrets ou registry
  --skip-secret-check         Permite continuar em --dry-run mesmo se .env.example / env.example tiver chaves
  --yes                       Nao pede confirmacao interativa
  -h, --help                  Exibe esta ajuda

Exemplos:
  $0 --dry-run
  $0 --method gha --clean-env-example
  $0 --method gha --skip-secrets --clean-env-example
  $0 --method local --install-orbstack
  $0 --verify-only
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --method) METHOD="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --user) DOCKER_USER_ARG="$2"; shift 2 ;;
    --image) DOCKER_IMAGE_ARG="$2"; shift 2 ;;
    --tag) DOCKER_TAG_ARG="$2"; shift 2 ;;
    --clean-env-example) CLEAN_ENV_EXAMPLE=true; shift ;;
    --skip-secrets) SKIP_SECRETS=true; shift ;;
    --install-orbstack) INSTALL_ORBSTACK=true; shift ;;
    --verify-only) VERIFY_ONLY=true; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    --skip-secret-check) SKIP_SECRET_CHECK=true; shift ;;
    --yes) AUTO_YES=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opcao desconhecida: $1" >&2; usage; exit 1 ;;
  esac
done

case "$TARGET" in
  train) SUFFIX="" ;;
  data) SUFFIX="-data" ;;
  serve) SUFFIX="-serve" ;;
  *) echo "Erro: --target invalido '${TARGET}'. Use train, data ou serve." >&2; exit 1 ;;
esac

# Passo 1 — Resolve configuracoes Docker Hub a partir do .env / flags
RAW_USER="${DOCKER_USER_ARG:-${DOCKER_REGISTRY:-}}"
RAW_USER="${RAW_USER#docker.io/}"
RAW_USER="${RAW_USER#https://}"
DOCKER_USER="$(printf '%s' "$RAW_USER" | tr '[:upper:]' '[:lower:]')"

RAW_IMG="${DOCKER_IMAGE_ARG:-${DOCKER_IMAGE:-llmfinetunedev}}"
IMG_NAME="$(printf '%s' "$RAW_IMG" | tr '[:upper:]' '[:lower:]')"
IMG_TAG="${DOCKER_TAG_ARG:-${IMAGE_TAG:-latest}}"
DOCKER_TOKEN="${DOCKERHUB_TOKEN:-${DOCKER_KEY:-}}"

if [ -z "$DOCKER_USER" ] || [[ "$DOCKER_USER" == *"seu-usuario"* ]] || [[ "$DOCKER_USER" == *"ghcr.io"* ]]; then
  echo "Erro: usuario Docker Hub invalido ('${RAW_USER}')." >&2
  echo "Defina DOCKER_REGISTRY=<seu-usuario-dockerhub> no .env ou passe --user <usuario>." >&2
  exit 1
fi

FULL_REPO="${DOCKER_USER}/${IMG_NAME}${SUFFIX}"
FULL_IMAGE="docker.io/${FULL_REPO}:${IMG_TAG}"
MODEL_14B="$(resolve_model_name "14b")"
MODEL_32B="$(resolve_model_name "32b")"

echo "=================================================================="
echo " Deploy Publico no Docker Hub — llm-finetune-kit"
echo "=================================================================="
echo " Imagem alvo : ${FULL_IMAGE} (target=${TARGET}, linux/amd64)"
echo " Modelo 14B  : ${MODEL_14B} (MacBook M2 Pro)"
echo " Modelo 32B  : ${MODEL_32B} (Mac mini M6 Pro)"
echo "=================================================================="

verify_public_dockerhub() {
  local api_url="https://hub.docker.com/v2/repositories/${FULL_REPO}/tags/${IMG_TAG}"
  echo ""
  echo "[Passo 4/4] Verificando disponibilidade publica no Docker Hub..."
  if [ "$DRY_RUN" = true ]; then
    echo "  [dry-run] curl -fsSL ${api_url}"
    return 0
  fi

  local code
  code="$(curl -s -o /dev/null -w "%{http_code}" "$api_url" || echo "000")"
  if [ "$code" = "200" ]; then
    echo "  [OK] Imagem PUBLICA confirmada em: https://hub.docker.com/r/${FULL_REPO}/tags"
  else
    echo "  [AVISO] HTTP ${code} ao consultar ${api_url}"
    echo "  Verifique se o build terminou e se a visibilidade esta 'Public' em:"
    echo "    https://hub.docker.com/r/${FULL_REPO}/settings"
  fi
}

print_runpod_commands() {
  echo ""
  echo "=================================================================="
  echo " Proximos comandos para executar o Fine-Tuning no RunPod"
  echo "=================================================================="
  echo " 1) MacBook M2 Pro (14B — L40S 48GB, 64GB RAM, 150GB vol):"
  echo "    ./deploy_runpod_14b_m2pro.sh --mode image --image ${FULL_IMAGE} --name ${MODEL_14B}-pod --auto-start"
  echo ""
  echo " 2) Mac mini M6 Pro (32B — A100 80GB, 120GB RAM, 250GB vol):"
  echo "    ./deploy_runpod_32b_m6pro.sh --mode image --image ${FULL_IMAGE} --name ${MODEL_32B}-pod --auto-start"
  echo "=================================================================="
}

if [ "$VERIFY_ONLY" = true ]; then
  verify_public_dockerhub
  print_runpod_commands
  exit 0
fi

# Resolve metodo automaticamente se 'auto'
if [ "$METHOD" = "auto" ]; then
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    METHOD="local"
  else
    METHOD="gha"
  fi
fi

if [ "$METHOD" != "gha" ] && [ "$METHOD" != "local" ]; then
  echo "Erro: --method invalido '${METHOD}'. Use auto, gha ou local." >&2
  exit 1
fi

echo ""
echo "[Passo 1/4] Metodo selecionado: ${METHOD}"
if [ "$DRY_RUN" = false ] && [ -z "$DOCKER_TOKEN" ]; then
  echo "Erro: token do Docker Hub ausente. Defina DOCKER_KEY ou DOCKERHUB_TOKEN no .env." >&2
  exit 1
fi
[ -n "$DOCKER_TOKEN" ] && echo "  [OK] Token Docker Hub detectado (valor oculto)." || echo "  [AVISO] Token Docker Hub vazio (permitido apenas em --dry-run)."

run_gh() {
  # Ignora GITHUB_TOKEN do .env para usar sempre a sessao OAuth completa do 'gh auth login'
  env -u GITHUB_TOKEN -u GH_TOKEN gh "$@"
}

sanitize_env_example() {
  local target_file="$1"
  python3 - "$target_file" <<'PY'
import pathlib, re, sys

path = pathlib.Path(sys.argv[1])
secret_keys = {
    "DOCKER_KEY",
    "DOCKERHUB_TOKEN",
    "GITHUB_TOKEN",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
    "RUNPOD_API_KEY",
}
out_lines = []
for line in path.read_text(encoding="utf-8").splitlines():
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
    if m and m.group(1) in secret_keys:
        out_lines.append(f"{m.group(1)}=")
    else:
        out_lines.append(line)
path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
PY
  echo "  [OK] Campos secretos limpos em $(basename "$target_file") (.env nao foi alterado)."
}

run_security_checks() {
  echo ""
  echo "[Passo 2/4] Checagem de seguranca antes do push Git..."
  if git -C "$SCRIPT_DIR" ls-files --error-unmatch .env >/dev/null 2>&1; then
    echo "  [ERRO] O arquivo .env esta rastreado pelo Git!" >&2
    echo "  Execute: git rm --cached .env && git commit -m 'chore: untrack .env'" >&2
    exit 1
  fi
  echo "  [OK] .env nao esta rastreado pelo Git."

  local found_leak=false
  local candidate=""
  for fname in ".env.example" "env.example"; do
    candidate="${SCRIPT_DIR}/${fname}"
    if [ -f "$candidate" ] && grep -Eq '(github_pat_|ghp_|sk-ant-|dckr_pat_|rpa_|hf_)[A-Za-z0-9_-]{8,}' "$candidate"; then
      found_leak=true
      if [ "$CLEAN_ENV_EXAMPLE" = true ]; then
        if [ "$DRY_RUN" = true ]; then
          echo "  [dry-run] Limparia campos secretos de ${fname} (--clean-env-example)."
        else
          sanitize_env_example "$candidate"
        fi
      elif [ "$DRY_RUN" = true ] && [ "$SKIP_SECRET_CHECK" = true ]; then
        echo "  [AVISO] ${fname} contem chaves reais (ignorado apenas por --dry-run --skip-secret-check)."
      else
        echo "  [ERRO] SEGURANCA: ${fname} contem chaves/tokens reais!" >&2
        echo "  Limpe ${fname} antes de publicar no GitHub (ou rode novamente com --clean-env-example)." >&2
        echo "  Recomendado tambem rotacionar quaisquer tokens que tenham sido salvos em ${fname}." >&2
        exit 1
      fi
    fi
  done

  if [ "$found_leak" = false ]; then
    echo "  [OK] Nenhum token real detectado em .env.example / env.example."
  fi
}

deploy_via_gha() {
  run_security_checks

  echo ""
  echo "[Passo 3/4] Build & Push linux/amd64 via GitHub Actions..."
  if ! command -v gh >/dev/null 2>&1; then
    echo "Erro: gh CLI nao encontrado. Instale com 'brew install gh'." >&2
    exit 1
  fi
  if ! git -C "$SCRIPT_DIR" rev-parse --git-dir >/dev/null 2>&1; then
    echo "Erro: pasta nao e um repositorio git. Rode: git init && gh repo create --public --source=. --push" >&2
    exit 1
  fi
  local remote_url
  if ! remote_url="$(git -C "$SCRIPT_DIR" remote get-url origin 2>/dev/null)"; then
    echo "Erro: remote 'origin' nao configurado." >&2
    exit 1
  fi
  echo "  [OK] Remote origin: ${remote_url}"

  local branch
  branch="$(git -C "$SCRIPT_DIR" branch --show-current 2>/dev/null || echo "main")"
  [ -z "$branch" ] && branch="main"

  if [ "$DRY_RUN" = true ]; then
    echo "  [dry-run] env -u GITHUB_TOKEN -u GH_TOKEN gh auth status"
    if [ "$SKIP_SECRETS" = true ]; then
      echo "  [dry-run] (pulando gh secret set por --skip-secrets)"
    else
      echo "  [dry-run] env -u GITHUB_TOKEN -u GH_TOKEN gh secret set DOCKERHUB_USERNAME --body \"${DOCKER_USER}\""
      echo "  [dry-run] printf '%s' \"***DOCKER_TOKEN***\" | env -u GITHUB_TOKEN -u GH_TOKEN gh secret set DOCKERHUB_TOKEN"
    fi
    echo "  [dry-run] git add -A && git commit -m 'chore: configure public docker hub deploy' && git push -u origin ${branch}"
    echo "  [dry-run] env -u GITHUB_TOKEN -u GH_TOKEN gh workflow run docker-build-push.yml -f target=${TARGET} -f docker_image=${IMG_NAME}"
    echo "  [dry-run] env -u GITHUB_TOKEN -u GH_TOKEN gh run watch --exit-status"
    return 0
  fi

  if ! run_gh auth status >/dev/null 2>&1; then
    echo "  [ERRO] O 'gh' CLI nao esta autenticado (GITHUB_TOKEN do .env nao tem permissao de Secrets/Actions)." >&2
    echo "  Faca login interativo no GitHub uma unica vez e rode novamente:" >&2
    echo "    gh auth login -h github.com -p https -w" >&2
    echo "  (Alternativa: cadastre DOCKERHUB_USERNAME e DOCKERHUB_TOKEN na UI web e passe --skip-secrets.)" >&2
    exit 1
  fi

  local web_secrets_url
  web_secrets_url="$(printf '%s' "$remote_url" | sed -E 's#^git@github.com:#https://github.com/#; s#\.git$##')/settings/secrets/actions"

  if [ "$SKIP_SECRETS" = true ]; then
    echo "  [OK] Pulando configuracao de secrets (--skip-secrets)."
  else
    if ! run_gh secret set DOCKERHUB_USERNAME --body "$DOCKER_USER" || \
       ! printf '%s' "$DOCKER_TOKEN" | run_gh secret set DOCKERHUB_TOKEN; then
      echo "  [ERRO] Falha ao gravar secrets via API do GitHub (ex.: HTTP 403)." >&2
      echo "  Adicione manualmente em: ${web_secrets_url}" >&2
      echo "    - DOCKERHUB_USERNAME = ${DOCKER_USER}" >&2
      echo "    - DOCKERHUB_TOKEN    = <seu Docker Hub PAT>" >&2
      echo "  Depois rode novamente com: $0 --method gha --skip-secrets" >&2
      exit 1
    fi
    echo "  [OK] Secrets DOCKERHUB_USERNAME e DOCKERHUB_TOKEN atualizados no GitHub."
  fi

  if [ -n "$(git -C "$SCRIPT_DIR" status --porcelain)" ]; then
    echo "  Mudancas pendentes para push:"
    git -C "$SCRIPT_DIR" status --short
    if [ "$AUTO_YES" = false ]; then
      read -r -p "Deseja commitar e fazer push para '${branch}' agora? (S/n) " ans || true
      if [[ ! "${ans:-S}" =~ ^[sSyY]$ ]]; then
        echo "Abortado pelo usuario antes do git push."
        exit 0
      fi
    fi
    git -C "$SCRIPT_DIR" add -A
    git -C "$SCRIPT_DIR" commit -m "chore: configure public docker hub deploy"
    git -C "$SCRIPT_DIR" push -u origin "$branch"
  else
    echo "  [OK] Working tree limpo; nenhum commit adicional necessario."
  fi

  echo "  Disparando workflow docker-build-push.yml (target=${TARGET}, docker_image=${IMG_NAME})..."
  run_gh workflow run docker-build-push.yml -f "target=${TARGET}" -f "docker_image=${IMG_NAME}"
  sleep 5
  local run_id
  run_id="$(run_gh run list --workflow=docker-build-push.yml --limit 1 --json databaseId --jq '.[0].databaseId' 2>/dev/null || true)"
  if [ -n "$run_id" ]; then
    echo "  Acompanhando run #${run_id}..."
    run_gh run watch "$run_id" --exit-status
  else
    echo "  [AVISO] Nao foi possivel obter run_id automaticamente; rode 'gh run list' e 'gh run watch'."
  fi
}

deploy_via_local() {
  echo ""
  echo "[Passo 2/4] Verificando Docker/OrbStack local..."
  if ! command -v docker >/dev/null 2>&1; then
    if [ "$INSTALL_ORBSTACK" = true ] && [ "$(uname -s)" = "Darwin" ]; then
      if [ "$DRY_RUN" = true ]; then
        echo "  [dry-run] brew install --cask orbstack && open -a OrbStack"
      else
        brew install --cask orbstack
        open -a OrbStack
        echo "  Aguardando daemon do OrbStack iniciar..."
        for _ in $(seq 1 30); do
          docker info >/dev/null 2>&1 && break
          sleep 2
        done
      fi
    else
      echo "Erro: docker CLI nao encontrado neste Mac." >&2
      echo "Use --method gha (GitHub Actions, sem instalar Docker) ou --method local --install-orbstack." >&2
      exit 1
    fi
  fi

  echo ""
  echo "[Passo 3/4] Login Docker Hub + Buildx linux/amd64 + Push..."
  if [ "$DRY_RUN" = true ]; then
    echo "  [dry-run] printf '%s' \"***DOCKER_TOKEN***\" | docker login -u \"${DOCKER_USER}\" --password-stdin"
    echo "  [dry-run] docker buildx create --name llm-finetune-builder --use (ou buildx use)"
    echo "  [dry-run] ./scripts/build_and_push.sh --target ${TARGET} --public-hub ${DOCKER_USER} --image ${IMG_NAME} --tag ${IMG_TAG} --push"
    return 0
  fi

  if ! docker info >/dev/null 2>&1; then
    echo "Erro: daemon Docker nao esta rodando. Abra o OrbStack/Docker Desktop e tente novamente." >&2
    exit 1
  fi

  printf '%s' "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker buildx create --name llm-finetune-builder --use >/dev/null 2>&1 || docker buildx use llm-finetune-builder
  "${SCRIPT_DIR}/scripts/build_and_push.sh" \
    --target "$TARGET" \
    --public-hub "$DOCKER_USER" \
    --image "$IMG_NAME" \
    --tag "$IMG_TAG" \
    --push
}

if [ "$METHOD" = "gha" ]; then
  deploy_via_gha
else
  deploy_via_local
fi

verify_public_dockerhub
print_runpod_commands
