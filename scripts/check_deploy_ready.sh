#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# scripts/check_deploy_ready.sh
# Verifica tudo o que falta para publicar o Docker publico e fazer deploy no RunPod
# (NUNCA exibe valores de chaves/segredos, apenas OK ou VAZIO).
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/load_model_env.sh"

STRICT=false
if [ "${1:-}" = "--strict" ]; then
  STRICT=true
fi

BLOCKERS=0
WARNINGS=0

ok()    { printf "  [OK]    %s\n" "$1"; }
warn()  { printf "  [AVISO] %s\n" "$1"; WARNINGS=$((WARNINGS + 1)); }
fail()  { printf "  [FALTA] %s\n" "$1"; BLOCKERS=$((BLOCKERS + 1)); }

echo "=================================================================="
echo " Checklist Pre-Deploy — llm-finetune-kit"
echo "=================================================================="

echo ""
echo "1) Configuracao .env e nomes de modelo:"
for fname in ".env.example" "env.example"; do
  if [ -f "${REPO_ROOT}/${fname}" ] && grep -Eq '(github_pat_|ghp_|sk-ant-|dckr_pat_|rpa_|hf_)[A-Za-z0-9_-]{8,}' "${REPO_ROOT}/${fname}"; then
    fail "SEGURANCA: ${fname} contem chaves/tokens reais! Mova-os para .env e limpe ${fname} ANTES de dar git commit/push publico (ou use --clean-env-example)."
  fi
done
if [ -f "${REPO_ROOT}/.env" ]; then
  load_project_env "$REPO_ROOT"
  ok ".env encontrado"
  ok "Modelo 14B (MacBook M2 Pro) : $(resolve_model_name "14b")"
  ok "Modelo 32B (Mac mini M6 Pro): $(resolve_model_name "32b")"
  ok "DEPLOY_MODE                 : ${DEPLOY_MODE:-bootstrap}"
  ok "DOCKER_VISIBILITY           : ${DOCKER_VISIBILITY:-public}"
  if [ -n "${RUNPOD_NETWORK_VOLUME_ID:-}" ]; then
    ok "Network Volume persistente  : ${RUNPOD_NETWORK_VOLUME_ID} (${RUNPOD_NETWORK_VOLUME_NAME:-sem nome})"
    ok "Pasta de saida no volume    : /workspace/${RUNPOD_STORAGE_SUBDIR:-finetune-artifacts}/<modelo>/"
  else
    warn "RUNPOD_NETWORK_VOLUME_ID vazio (usando volume efemero do Pod)"
  fi
else
  fail ".env ausente (rode: cp .env.example .env)"
fi

echo ""
echo "2) Chaves de API (valores ocultos):"
[ -n "${RUNPOD_API_KEY:-}" ]    && ok "RUNPOD_API_KEY configurada"    || fail "RUNPOD_API_KEY vazia (obrigatoria p/ RunPod API)"
[ -n "${GITHUB_TOKEN:-}" ]      && ok "GITHUB_TOKEN configurado"      || warn "GITHUB_TOKEN vazio (limite de 60 req/h no GitHub)"
[ -n "${ANTHROPIC_API_KEY:-}" ] && ok "ANTHROPIC_API_KEY configurada" || warn "ANTHROPIC_API_KEY vazia (necessaria p/ Etapa 02 Claude)"
[ -n "${HF_TOKEN:-}" ]          && ok "HF_TOKEN configurado"          || warn "HF_TOKEN vazio (opcional p/ modelos restritos / upload)"
[ -n "${HF_UPLOAD_REPO:-}" ]    && ok "HF_UPLOAD_REPO: ${HF_UPLOAD_REPO}" || warn "HF_UPLOAD_REPO vazio (download sera via SSH/rsync)"

echo ""
echo "3) Chave SSH para acesso ao Pod RunPod:"
if [ -f "${HOME}/.ssh/id_ed25519.pub" ]; then
  ok "Chave encontrada: ~/.ssh/id_ed25519.pub (confirme no painel RunPod)"
elif [ -f "${HOME}/.ssh/id_rsa.pub" ]; then
  ok "Chave encontrada: ~/.ssh/id_rsa.pub (confirme no painel RunPod)"
else
  fail "Nenhuma chave SSH publica encontrada (~/.ssh/id_ed25519.pub ou id_rsa.pub)"
fi

echo ""
echo "4) Dataset de treinamento:"
count_lines() {
  local f="$1"
  if [ -f "$f" ]; then
    wc -l < "$f" | tr -d ' '
  else
    echo "0"
  fi
}
N_SAMPLE="$(count_lines "${REPO_ROOT}/data/dataset_sample.jsonl")"
N_GH="$(count_lines "${REPO_ROOT}/data/github_raw.jsonl")"
N_CL="$(count_lines "${REPO_ROOT}/data/claude_synthetic.jsonl")"
N_TR="$(count_lines "${REPO_ROOT}/data/processed/train.jsonl")"
N_VA="$(count_lines "${REPO_ROOT}/data/processed/val.jsonl")"
echo "     sample=${N_SAMPLE} | github_raw=${N_GH} | claude_synthetic=${N_CL} | train=${N_TR} | val=${N_VA}"
if [ "$N_TR" -ge 100 ]; then
  ok "Dataset processado pronto (${N_TR} treino / ${N_VA} validacao)"
elif [ "$N_TR" -gt 0 ]; then
  warn "Dataset processado pequeno (${N_TR} exemplos; recomendado 500-800 p/ 14B, 800-1500 p/ 32B)"
else
  fail "data/processed/train.jsonl ausente (rode: make data-github && make data-claude && make data-prepare)"
fi

echo ""
echo "5) Publicacao Docker (Repositorio Publico):"
REG="${DOCKER_REGISTRY:-ghcr.io/seu-usuario}"
if [[ "$REG" == *"seu-usuario"* ]]; then
  if [ "${DEPLOY_MODE:-bootstrap}" = "image" ]; then
    fail "DOCKER_REGISTRY ainda usa placeholder ('${REG}') com DEPLOY_MODE=image"
  else
    warn "DOCKER_REGISTRY ainda usa placeholder ('${REG}') — ok em DEPLOY_MODE=bootstrap, obrigatorio trocar p/ publicar imagem"
  fi
else
  ok "DOCKER_REGISTRY: ${REG}/${DOCKER_IMAGE:-llm-finetune-kit}:${IMAGE_TAG:-latest}"
fi

if git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  if REMOTE="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null)"; then
    ok "Git remoto configurado: ${REMOTE}"
  else
    warn "Repositorio git inicializado, mas sem remote 'origin'"
  fi
else
  warn "Pasta ainda nao e um repositorio git (necessario p/ GitHub Actions publicar no GHCR publico)"
fi

if command -v gh >/dev/null 2>&1; then
  if env -u GITHUB_TOKEN -u GH_TOKEN gh auth status >/dev/null 2>&1; then
    ok "gh CLI instalado e autenticado"
  else
    warn "gh CLI instalado, mas nao autenticado (rode: gh auth login -h github.com -p https -w)"
  fi
else
  warn "gh CLI ausente"
fi
command -v docker >/dev/null 2>&1 && ok "docker CLI instalado" || warn "docker CLI ausente neste Mac (use GitHub Actions p/ build linux/amd64)"

echo ""
echo "6) Ollama nativo no Mac (Apple Metal):"
command -v ollama >/dev/null 2>&1 && ok "ollama instalado: $(command -v ollama)" || fail "ollama nao encontrado"
FA_VAL="$(launchctl getenv OLLAMA_FLASH_ATTENTION 2>/dev/null || echo "${OLLAMA_FLASH_ATTENTION-}")"
KV_VAL="$(launchctl getenv OLLAMA_KV_CACHE_TYPE 2>/dev/null || echo "${OLLAMA_KV_CACHE_TYPE-}")"
[ "$FA_VAL" = "1" ] && ok "OLLAMA_FLASH_ATTENTION=1" || warn "OLLAMA_FLASH_ATTENTION nao definido (rode: launchctl setenv OLLAMA_FLASH_ATTENTION 1)"
[ -n "$KV_VAL" ]    && ok "OLLAMA_KV_CACHE_TYPE=${KV_VAL}" || warn "OLLAMA_KV_CACHE_TYPE nao definido (rode: launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0)"

echo ""
echo "=================================================================="
echo " Resumo: ${BLOCKERS} bloqueador(es) | ${WARNINGS} aviso(s)"
echo "=================================================================="
if [ "$BLOCKERS" -gt 0 ]; then
  echo " Proximos comandos sugeridos:"
  [ -z "${RUNPOD_API_KEY:-}" ] && echo "   1. Preencha RUNPOD_API_KEY (e GITHUB_TOKEN/ANTHROPIC_API_KEY) em .env"
  [ "$N_TR" -eq 0 ] && echo "   2. Gere o dataset: make data-github && make data-claude && make data-prepare"
  if ! git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    echo "   3. (Opcional p/ imagem publica GHCR): git init && git add . && git commit -m 'init' && gh repo create llm-finetune-kit --public --source=. --push"
  fi
  echo "   4. Deploy rapido sem Docker local: ./deploy_runpod_14b_m2pro.sh --auto-start"
  if [ "$STRICT" = true ]; then
    exit 1
  fi
fi
