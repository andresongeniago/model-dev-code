#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/load_model_env.sh"
load_project_env "$REPO_ROOT"

TARGET="train"
PUSH=false
REGISTRY="${DOCKER_REGISTRY:-ghcr.io/seu-usuario}"
IMAGE="${DOCKER_IMAGE:-llm-finetune-kit}"
TAG="${IMAGE_TAG:-latest}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --target)
      TARGET="$2"
      shift 2
      ;;
    --push)
      PUSH=true
      shift
      ;;
    --public-hub)
      REGISTRY="docker.io/$2"
      shift 2
      ;;
    --registry)
      REGISTRY="$2"
      shift 2
      ;;
    --image)
      IMAGE="$2"
      shift 2
      ;;
    --tag)
      TAG="$2"
      shift 2
      ;;
    -h|--help)
      cat <<EOF
Uso: $0 [opcoes]

Opcoes:
  --target <train|data|serve>   Imagem alvo (padrao: train)
  --push                        Publica no registry remoto
  --public-hub <usuario>        Atalho para repositorio publico no Docker Hub (docker.io/<usuario>)
  --registry <reg>              Sobrescreve DOCKER_REGISTRY
  --image <nome>                Sobrescreve DOCKER_IMAGE
  --tag <tag>                   Sobrescreve IMAGE_TAG (padrao: latest)

Nota: no macOS sem Docker instalado, publique via GitHub Actions:
  git init && gh repo create llm-finetune-kit --public --source=. --push
EOF
      exit 0
      ;;
    *)
      echo "Opcao desconhecida: $1" >&2
      exit 1
      ;;
  esac
done

REGISTRY_LOWER="$(printf '%s' "$REGISTRY" | tr '[:upper:]' '[:lower:]')"
IMAGE_LOWER="$(printf '%s' "$IMAGE" | tr '[:upper:]' '[:lower:]')"
# Se usuario informar apenas username do Docker Hub (ex.: 'andresonthiago'), normaliza para docker.io/<user>
if [[ "$REGISTRY_LOWER" != *"/"* ]] && [[ "$REGISTRY_LOWER" != *"."* ]]; then
  REGISTRY_LOWER="docker.io/${REGISTRY_LOWER}"
fi

if [ "$PUSH" = true ] && [[ "$REGISTRY_LOWER" == *"seu-usuario"* ]]; then
  echo "Erro: DOCKER_REGISTRY ainda usa o placeholder '${REGISTRY}'." >&2
  echo "Configure DOCKER_REGISTRY no .env (ex.: ghcr.io/<seu-github-user>) ou use --public-hub <dockerhub-user>." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Erro: docker CLI nao encontrado. Instale Docker Desktop/OrbStack ou publique via GitHub Actions (publico)." >&2
  exit 1
fi

DATE_TAG="$(date +%Y%m%d)"
if git -C "$REPO_ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
  SHA_TAG="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
else
  SHA_TAG="local"
fi

case "$TARGET" in
  train)
    DOCKERFILE="Dockerfile"
    PLATFORMS="linux/amd64"
    SUFFIX=""
    ;;
  data)
    DOCKERFILE="docker/Dockerfile.data"
    PLATFORMS="linux/arm64,linux/amd64"
    SUFFIX="-data"
    ;;
  serve)
    DOCKERFILE="docker/Dockerfile.serve"
    PLATFORMS="linux/amd64"
    SUFFIX="-serve"
    ;;
  *)
    echo "Erro: --target invalido ($TARGET). Use train, data ou serve." >&2
    exit 1
    ;;
esac

FULL_IMAGE="${REGISTRY_LOWER}/${IMAGE_LOWER}${SUFFIX}"
echo "Building ${FULL_IMAGE}:${TAG} (${PLATFORMS}) usando ${DOCKERFILE}..."

LABEL_ARGS=(--label "org.opencontainers.image.licenses=Apache-2.0")
if REMOTE_URL="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null)"; then
  CLEAN_URL="$(printf '%s' "$REMOTE_URL" | sed -E 's#^git@github.com:#https://github.com/#; s#\.git$##')"
  LABEL_ARGS+=(--label "org.opencontainers.image.source=${CLEAN_URL}")
fi

BUILD_ARGS=(
  buildx build
  --platform "$PLATFORMS"
  -f "$DOCKERFILE"
  "${LABEL_ARGS[@]}"
  -t "${FULL_IMAGE}:${TAG}"
  -t "${FULL_IMAGE}:${DATE_TAG}-${SHA_TAG}"
)

if [ "$PUSH" = true ]; then
  BUILD_ARGS+=(--push)
else
  if [[ "$PLATFORMS" == *","* ]]; then
    echo "[aviso] Multi-arch sem --push nao faz load local; ajustando para plataforma host apenas."
    HOST_ARCH="$(uname -m)"
    [ "$HOST_ARCH" = "arm64" ] && LOCAL_PLATFORM="linux/arm64" || LOCAL_PLATFORM="linux/amd64"
    BUILD_ARGS=(
      buildx build
      --platform "$LOCAL_PLATFORM"
      -f "$DOCKERFILE"
      "${LABEL_ARGS[@]}"
      -t "${FULL_IMAGE}:${TAG}"
      -t "${FULL_IMAGE}:${DATE_TAG}-${SHA_TAG}"
      --load
    )
  else
    BUILD_ARGS+=(--load)
  fi
fi

(cd "$REPO_ROOT" && docker "${BUILD_ARGS[@]}" .)
echo "Concluido: ${FULL_IMAGE}:${TAG} (${DATE_TAG}-${SHA_TAG})"
if [ "$PUSH" = true ]; then
  echo ""
  echo "Verificar acesso publico:"
  echo "  docker manifest inspect ${FULL_IMAGE}:${TAG}"
  echo "Deploy direto no RunPod:"
  echo "  ./deploy_runpod_14b_m2pro.sh --mode image --image ${FULL_IMAGE}:${TAG} --auto-start"
fi
