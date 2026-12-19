#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# run_metrics.sh — Executor de metricas, sweep de parametros/feature flags e
# dashboard comparativo (HTML + Markdown) para llm-finetune-kit.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/scripts/load_model_env.sh"
load_project_env "$SCRIPT_DIR"

usage() {
  cat <<EOF
Uso:
  $0 dataset [--dataset data/processed/val.jsonl]
  $0 eval [opcoes]
  $0 sweep [opcoes]
  $0 compare [--dir outputs/metrics] [--files f1.json f2.json ...] [--open]
  $0 train-report --state-file <trainer_state.json> [--out-txt <path>] [--out-json <path>] [--model-name <nome>]
  $0 from-predictions --input <predictions.jsonl> [--out-txt <path>] [--out-json <path>] [--model-name <nome>]

Exemplos:
  $0 dataset
  $0 eval --model salah-gen-dev-14b --temperature 0.2 --flag flash_attn=1 --flag kv_cache=q8_0
  $0 sweep --models "qwen2.5-coder:14b,salah-gen-dev-14b" --temps "0.1,0.3" --mock --out-dir outputs/metrics_demo
  $0 compare --dir outputs/metrics --open

Opcoes comuns de 'eval' e 'sweep':
  --model <nome>           Modelo (padrao: NEW_MODEL_NAME resolvido do .env)
  --models "m1,m2"         (sweep) Lista separada por virgulas
  --temps "0.1,0.2,0.4"    (sweep) Lista de temperaturas
  --ctxs "16384,32768"     (sweep) Lista de contextos
  --dataset <path>         Dataset JSONL (padrao: val.jsonl ou dataset_sample.jsonl)
  --base-url <url>         Endpoint OpenAI-compatible (padrao: http://localhost:11434/v1)
  --temperature <float>    (eval) Temperatura
  --top-p <float>          Top-p
  --num-ctx <int>          num_ctx
  --quant <Q4_K_M|Q5_K_M>  Quantizacao registrada no relatorio
  --limit <N>              Limita numero de exemplos (0 = todos)
  --flag KEY=VAL           Feature flag registrada e comparada (repetivel)
  --run-name <nome>        (eval) Nome do run
  --out-dir <dir>          Diretorio de saida (padrao: outputs/metrics)
  --mock                   Executa offline com simulacao deterministica
  --dry-run                Apenas exibe comandos que seriam executados
EOF
}

SUBCMD="${1:-}"
if [ -z "$SUBCMD" ] || [ "$SUBCMD" = "-h" ] || [ "$SUBCMD" = "--help" ]; then
  usage
  exit 0
fi
shift

run_cmd_maybe_dry() {
  local dry="$1"
  shift
  if [ "$dry" = true ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

case "$SUBCMD" in
  dataset)
    python3 "${SCRIPT_DIR}/06_eval_metrics.py" dataset "$@"
    ;;

  eval)
    MODEL="$(resolve_model_name "default")"
    DATASET=""
    BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434/v1}"
    TEMP="0.2"
    TOP_P="0.9"
    NUM_CTX_VAL="${NUM_CTX:-32768}"
    QUANT_VAL="${QUANT_TYPE:-Q4_K_M}"
    LIMIT="0"
    RUN_NAME=""
    OUT_DIR="outputs/metrics"
    MOCK=false
    DRY_RUN=false
    FLAGS=()

    while [ "$#" -gt 0 ]; do
      case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --base-url) BASE_URL="$2"; shift 2 ;;
        --temperature) TEMP="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --num-ctx) NUM_CTX_VAL="$2"; shift 2 ;;
        --quant) QUANT_VAL="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --run-name) RUN_NAME="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --flag) FLAGS+=(--flag "$2"); shift 2 ;;
        --mock) MOCK=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        *) echo "Opcao desconhecida em eval: $1" >&2; exit 1 ;;
      esac
    done

    CMD=(python3 "${SCRIPT_DIR}/06_eval_metrics.py" eval
      --model "$MODEL"
      --base-url "$BASE_URL"
      --temperature "$TEMP"
      --top-p "$TOP_P"
      --num-ctx "$NUM_CTX_VAL"
      --quant "$QUANT_VAL"
      --limit "$LIMIT"
      --out-dir "$OUT_DIR"
    )
    [ -n "$DATASET" ] && CMD+=(--dataset "$DATASET")
    [ -n "$RUN_NAME" ] && CMD+=(--run-name "$RUN_NAME")
    [ "$MOCK" = true ] && CMD+=(--mock)
    [ "${#FLAGS[@]}" -gt 0 ] && CMD+=("${FLAGS[@]}")
    run_cmd_maybe_dry "$DRY_RUN" "${CMD[@]}"
    ;;

  sweep)
    DEFAULT_MODEL="$(resolve_model_name "default")"
    MODELS_CSV="$DEFAULT_MODEL"
    TEMPS_CSV="0.1,0.2,0.4"
    CTXS_CSV="${NUM_CTX:-32768}"
    DATASET=""
    BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434/v1}"
    QUANT_VAL="${QUANT_TYPE:-Q4_K_M}"
    LIMIT="0"
    OUT_DIR="outputs/metrics"
    MOCK=false
    DRY_RUN=false
    OPEN_HTML=false
    FLAGS=()

    while [ "$#" -gt 0 ]; do
      case "$1" in
        --models) MODELS_CSV="$2"; shift 2 ;;
        --model) MODELS_CSV="$2"; shift 2 ;;
        --temps) TEMPS_CSV="$2"; shift 2 ;;
        --ctxs) CTXS_CSV="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --base-url) BASE_URL="$2"; shift 2 ;;
        --quant) QUANT_VAL="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --flag) FLAGS+=(--flag "$2"); shift 2 ;;
        --mock) MOCK=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --open) OPEN_HTML=true; shift ;;
        *) echo "Opcao desconhecida em sweep: $1" >&2; exit 1 ;;
      esac
    done

    IFS=',' read -r -a MODELS_ARR <<< "$MODELS_CSV"
    IFS=',' read -r -a TEMPS_ARR <<< "$TEMPS_CSV"
    IFS=',' read -r -a CTXS_ARR <<< "$CTXS_CSV"

    for m in "${MODELS_ARR[@]}"; do
      for t in "${TEMPS_ARR[@]}"; do
        for c in "${CTXS_ARR[@]}"; do
          RNAME="${m}_t${t}_c${c}"
          CMD=(python3 "${SCRIPT_DIR}/06_eval_metrics.py" eval
            --model "$m"
            --base-url "$BASE_URL"
            --temperature "$t"
            --num-ctx "$c"
            --quant "$QUANT_VAL"
            --limit "$LIMIT"
            --run-name "$RNAME"
            --out-dir "$OUT_DIR"
          )
          [ -n "$DATASET" ] && CMD+=(--dataset "$DATASET")
          [ "$MOCK" = true ] && CMD+=(--mock)
          [ "${#FLAGS[@]}" -gt 0 ] && CMD+=("${FLAGS[@]}")
          run_cmd_maybe_dry "$DRY_RUN" "${CMD[@]}"
        done
      done
    done

    CMP_CMD=(python3 "${SCRIPT_DIR}/06_eval_metrics.py" compare
      --dir "$OUT_DIR"
      --out-md "${OUT_DIR}/comparison.md"
      --out-html "${OUT_DIR}/comparison.html"
    )
    run_cmd_maybe_dry "$DRY_RUN" "${CMP_CMD[@]}"
    if [ "$OPEN_HTML" = true ] && [ "$DRY_RUN" = false ] && command -v open >/dev/null 2>&1; then
      open "${OUT_DIR}/comparison.html"
    fi
    ;;

  compare)
    OUT_DIR="outputs/metrics"
    OPEN_HTML=false
    FILES=()
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --dir) OUT_DIR="$2"; shift 2 ;;
        --open) OPEN_HTML=true; shift ;;
        --files)
          shift
          while [ "$#" -gt 0 ] && [[ "$1" != --* ]]; do
            FILES+=("$1")
            shift
          done
          ;;
        *) echo "Opcao desconhecida em compare: $1" >&2; exit 1 ;;
      esac
    done

    CMD=(python3 "${SCRIPT_DIR}/06_eval_metrics.py" compare
      --out-md "${OUT_DIR}/comparison.md"
      --out-html "${OUT_DIR}/comparison.html"
    )
    if [ "${#FILES[@]}" -gt 0 ]; then
      CMD+=(--files "${FILES[@]}")
    else
      CMD+=(--dir "$OUT_DIR")
    fi
    "${CMD[@]}"
    if [ "$OPEN_HTML" = true ] && command -v open >/dev/null 2>&1; then
      open "${OUT_DIR}/comparison.html"
    fi
    ;;

  train-report)
    python3 "${SCRIPT_DIR}/training_metrics.py" from-trainer-state "$@"
    ;;

  from-predictions)
    python3 "${SCRIPT_DIR}/training_metrics.py" from-predictions "$@"
    ;;

  *)
    echo "Subcomando desconhecido: ${SUBCMD}" >&2
    usage
    exit 1
    ;;
esac
