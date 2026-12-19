#!/usr/bin/env bash
set -euo pipefail

# Importa um GGUF treinado no RunPod para o Ollama nativo (Metal) no MacBook M2 Pro
# e executa smoke tests de chat + tool calling no endpoint OpenAI-compatible.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/load_model_env.sh"
load_project_env "$REPO_ROOT"

MODEL_NAME="$(resolve_model_name "default")"
GGUF_PATH=""
HF_REPO=""
HF_FILE=""
NUM_CTX="${NUM_CTX:-32768}"
SKIP_TEST=false
TEST_ONLY=false
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --gguf)
      GGUF_PATH="$2"
      shift 2
      ;;
    --hf-repo)
      HF_REPO="$2"
      shift 2
      ;;
    --hf-file)
      HF_FILE="$2"
      shift 2
      ;;
    --model-name)
      MODEL_NAME="$2"
      shift 2
      ;;
    --num-ctx)
      NUM_CTX="$2"
      shift 2
      ;;
    --skip-test)
      SKIP_TEST=true
      shift
      ;;
    --test-only)
      TEST_ONLY=true
      shift
      ;;
    -h|--help)
      cat <<EOF
Uso:
  $0 --gguf <caminho/modelo.gguf> [--model-name qa-arch-coder] [--num-ctx 32768] [--skip-test]
  $0 --hf-repo <user/repo> --hf-file <modelo.gguf> [--model-name qa-arch-coder] [--num-ctx 32768]
  $0 --test-only [--model-name qa-arch-coder]
EOF
      exit 0
      ;;
    *)
      echo "Opcao desconhecida: $1" >&2
      exit 1
      ;;
  esac
done

# Aviso se estiver rodando dentro de container Linux
if [ -f /.dockerenv ] || [ "$(uname -s)" != "Darwin" ]; then
  echo "[aviso] Este script foi projetado para rodar nativamente no macOS (Apple Silicon Metal)."
  echo "[aviso] Containers Docker no macOS nao acessam a GPU Metal."
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Erro: ollama nao encontrado. Instale com 'brew install ollama' ou https://ollama.com/download/mac." >&2
  exit 1
fi

run_smoke_tests() {
  echo "Executando smoke tests em ${OLLAMA_BASE_URL}/v1/chat/completions para '${MODEL_NAME}'..."
  OLLAMA_BASE_URL="$OLLAMA_BASE_URL" MODEL_NAME="$MODEL_NAME" python3 - <<'PY'
import json
import os
import urllib.error
import urllib.request

base = os.environ["OLLAMA_BASE_URL"].rstrip("/")
model = os.environ["MODEL_NAME"]
url = f"{base}/v1/chat/completions"

def post_chat(payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))

# 1. Chat basico
try:
    chat_resp = post_chat({
        "model": model,
        "messages": [{"role": "user", "content": "Responda apenas com OK."}],
        "temperature": 0.0,
        "max_tokens": 32,
    })
    content = chat_resp["choices"][0]["message"].get("content", "").strip()
    print(f"[OK] Chat basico respondeu: {content[:80]!r}")
except urllib.error.URLError as exc:
    raise SystemExit(f"[ERRO] Nao foi possivel conectar ao Ollama em {url}: {exc}")

# 2. Tool calling (OpenCode / Codex / Cline)
tool_resp = post_chat({
    "model": model,
    "messages": [{"role": "user", "content": "Leia o arquivo pubspec.yaml usando a ferramenta read_file."}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Le o conteudo de um arquivo.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ],
    "temperature": 0.0,
})
msg = tool_resp["choices"][0]["message"]
tool_calls = msg.get("tool_calls") or []
if tool_calls:
    print(f"[OK] Tool calling nativo funcionando: {tool_calls[0]['function']}")
else:
    print(f"[AVISO] Modelo respondeu sem tool_calls estruturados: {msg.get('content', '')[:160]!r}")
PY
}

if [ "$TEST_ONLY" = true ]; then
  run_smoke_tests
  exit 0
fi

# Download opcional via Hugging Face
if [ -z "$GGUF_PATH" ] && [ -n "$HF_REPO" ] && [ -n "$HF_FILE" ]; then
  mkdir -p outputs/downloaded
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_REPO" "$HF_FILE" --local-dir outputs/downloaded
    GGUF_PATH="outputs/downloaded/${HF_FILE}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$HF_REPO" "$HF_FILE" --local-dir outputs/downloaded
    GGUF_PATH="outputs/downloaded/${HF_FILE}"
  else
    AUTH_ARGS=()
    if [ -n "${HF_TOKEN:-}" ]; then
      AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    GGUF_PATH="outputs/downloaded/${HF_FILE}"
    curl -fsSL ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"} \
      "https://huggingface.co/${HF_REPO}/resolve/main/${HF_FILE}" \
      -o "$GGUF_PATH"
  fi
fi

if [ -z "$GGUF_PATH" ] || [ ! -f "$GGUF_PATH" ]; then
  echo "Erro: informe um arquivo GGUF valido via --gguf ou --hf-repo/--hf-file." >&2
  exit 1
fi

ABS_GGUF="$(cd "$(dirname "$GGUF_PATH")" && pwd)/$(basename "$GGUF_PATH")"
WORK_MODELFILE="$(mktemp -t qa-arch-modelfile.XXXXXX)"
trap 'rm -f "$WORK_MODELFILE"' EXIT

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
sed -e "s|^FROM .*|FROM ${ABS_GGUF}|" \
    -e "s|^PARAMETER num_ctx .*|PARAMETER num_ctx ${NUM_CTX}|" \
    "${REPO_ROOT}/Modelfile" > "$WORK_MODELFILE"

echo "Registrando modelo '${MODEL_NAME}' no Ollama usando ${ABS_GGUF}..."
ollama create "$MODEL_NAME" -f "$WORK_MODELFILE"

echo ""
echo "Dica de performance no MacBook M2 Pro (32 GB Unified Memory):"
echo "  export OLLAMA_FLASH_ATTENTION=1"
echo "  export OLLAMA_KV_CACHE_TYPE=q8_0"
echo "  # (Para aplicar ao app macOS Ollama: launchctl setenv OLLAMA_FLASH_ATTENTION 1 && launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0)"
echo ""

if [ "$SKIP_TEST" = false ]; then
  run_smoke_tests
fi

echo "Pronto! Endpoint OpenAI-compatible local: ${OLLAMA_BASE_URL}/v1 | model: ${MODEL_NAME}"
