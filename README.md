# Kit de Fine-Tuning: Agente de QA e Arquitetura (RunPod + MacBook M2 Pro)

> **Quer colocar para rodar hoje (sem precisar de Docker local)?**
> Siga o guia completo em **[GUIA_DEPLOY_E_USO.md](./GUIA_DEPLOY_E_USO.md)** usando os scripts dedicados:
> - **MacBook M2 Pro (`14B`):** [`deploy_runpod_14b_m2pro.sh`](./deploy_runpod_14b_m2pro.sh) e [`train_and_download_14b_m2pro.sh`](./train_and_download_14b_m2pro.sh)
> - **Mac mini M6 Pro (`32B`):** [`deploy_runpod_32b_m6pro.sh`](./deploy_runpod_32b_m6pro.sh) e [`train_and_download_32b_m6pro.sh`](./train_and_download_32b_m6pro.sh)

Pipeline completo para coletar dados, gerar exemplos sinteticos (incluindo **tool calling**), treinar LLMs especialistas em **QA** e **Arquitetura de Software** nas stacks **Dart/Flutter**, **Java (Spring)** e **Go (Golang)** via **Docker no RunPod (NVIDIA CUDA)**, exportar em **GGUF quantizado** e rodar **nativamente no MacBook M2 Pro (32 GB Unified Memory, Metal)** com **OpenCode, Codex CLI, Cline/Roo Code, Continue e integracoes AGY**.

## Arquitetura do Fluxo (RunPod + Mac M2 Pro)

```text
[Mac M2 Pro / CI]                        [RunPod GPU - Docker linux/amd64]              [Mac M2 Pro - Metal Nativo]
01 GitHub + 02 Claude (Tool Use)  --->   03 Validacao / 04 QLoRA 4-bit (Spot-safe)  --->  Ollama (nativo, sem Docker)
03 Validacao + Split Estratificado       05 Merge CPU + llama.cpp GGUF + HF Hub           http://localhost:11434/v1
                                                                                          OpenCode | Codex | Cline | AGY (MCP)
```

> **Importante:** O container Docker `linux/amd64` e usado **apenas para treino/exportacao no RunPod**. No MacBook M2 Pro, o Ollama roda **nativamente no macOS** para usar aceleracao GPU **Apple Metal** (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`).

## Modelo Base Recomendado (MacBook M2 Pro 32 GB)

- **Padrao (Recomendado):** `Qwen/Qwen2.5-Coder-14B-Instruct` -> `Q4_K_M` (~9 GB pesos + ~2.5 GB KV cache em 32K ctx = ~12 GB total).
- **Alta Qualidade no Mac 32 GB:** `Qwen/Qwen2.5-Coder-14B-Instruct` -> `Q5_K_M` (~13.5 GB total).
- **Alternativa Cloud (vLLM no RunPod):** `Qwen/Qwen2.5-Coder-32B-Instruct` (exige ~25.5 GB em Q4_K_M/32K no Mac, causando pressao de memoria em 32 GB).

| GPU no RunPod | Modelo | VRAM / Custo Tipico |
| :--- | :--- | :--- |
| 1x NVIDIA RTX 4090 / L4 (24 GB) | 14B QLoRA (`--batch-size 1 --grad-accum 8`) | Economico para treinar 14B |
| 1x NVIDIA L40S (48 GB) | 14B ou 32B QLoRA | Melhor custo-beneficio |
| 1x NVIDIA A100 (80 GB) | 32B QLoRA / batch maior | Maximo desempenho |

---

## Estrutura de Arquivos e Containers

- **Pipeline Python:**
  - `01_extract_github_dataset.py` — coleta do GitHub com filtro de gerados, retry/backoff, `raw.githubusercontent.com` e pareamento teste↔codigo-fonte + outline.
  - `02_generate_claude_dataset.py` — geracao sintetica com **Anthropic Tool Use** (structured output), trajetorias de tool calling (`--agent-ratio 0.25`), retries e `--resume`.
  - `03_validate_and_split_dataset.py` — scanner ampliado de segredos, validacao de schema + orcamento de tokens (`--max-tokens`), split estratificado e `dataset_report.json`.
  - `04_finetune_qlora.py` — QLoRA 4-bit com `prepare_model_for_kbit_training`, deteccao automatica `flash_attention_2`/`sdpa`, compatibilidade `trl` (`max_length`/`max_seq_length`) e retomada automatica de checkpoints Spot.
  - `05_export_vllm_ollama.py` — merge seguro em CPU (`--merge-device cpu`), `Modelfile` completo Qwen2.5 (ChatML + FIM + tool calling), quantizacao `llama.cpp` automatica (`--export-gguf --cleanup-f16`) e upload opcional (`--push-to-hub`).
- **Docker & Deploy:**
  - `Dockerfile` — imagem GPU `linux/amd64` (RunPod PyTorch 2.4 CUDA 12.4 + `llama.cpp` `llama-quantize`).
  - `docker/Dockerfile.data` — imagem leve multi-arch (`arm64`/`amd64`) para Etapas 01–03.
  - `docker/Dockerfile.serve` — imagem opcional `vllm/vllm-openai` para servir no RunPod com tool calling.
  - `docker/entrypoint.sh` — modos `idle`, `pipeline`, `train` e `export`.
  - `docker-compose.yml` — perfis `data`, `train` e `serve`.
  - `scripts/build_and_push.sh` — build `linux/amd64` com `docker buildx` (ideal a partir de Mac `arm64`).
  - `scripts/deploy_runpod.sh` — cria template e sobe Pod on-demand ou `--spot` via API GraphQL do RunPod (`--dry-run` disponivel).
  - `.github/workflows/docker-build-push.yml` — build nativo `linux/amd64` no GitHub Actions para `ghcr.io`.
- **Mac M2 Pro & Agentes:**
  - `scripts/setup_mac_ollama.sh` — importa `.gguf` local ou do Hugging Face no Ollama nativo e executa smoke test de chat + tool calling.
  - `configs/agents/opencode.json`, `configs/agents/codex-config.toml`, `configs/agents/AGENTS_GUIDE.md`.

---

## Passo a Passo Completo

### 1. Configurar variaveis de ambiente
```bash
cp .env.example .env
# Preencha GITHUB_TOKEN, ANTHROPIC_API_KEY, HF_TOKEN, RUNPOD_API_KEY e DOCKER_REGISTRY
```

### 2. Preparar o dataset (local ou via `Dockerfile.data`)
```bash
python3 -m pip install -r requirements-data.txt
export GITHUB_TOKEN="seu_token"
export ANTHROPIC_API_KEY="sk-ant-..."

make data-github
make data-claude
make data-prepare
```

### 3. Build & Push do container `linux/amd64` para o RunPod

**Opcao A — GitHub Actions (recomendada: build nativo `linux/amd64` sem emulacao no Mac):**
Faca push para `main` ou dispare o workflow `.github/workflows/docker-build-push.yml` (`target: train`). A imagem sera publicada em `ghcr.io/<usuario>/<repo>:latest`.

**Opcao B — Local via Docker Buildx (requer Docker Desktop / OrbStack):**
```bash
./scripts/build_and_push.sh --target train --push
# ou via Makefile:
make docker-push
```

### 4. Deploy e Treino no RunPod
```bash
# Testar payload GraphQL sem gastar creditos:
./scripts/deploy_runpod.sh create-template --dry-run

# Criar template reutilizavel:
make deploy-runpod-template

# Subir Pod on-demand (ou SPOT=1 para spot com recuperacao automatica de checkpoint):
make deploy-runpod-pod
# ou:
make deploy-runpod-pod SPOT=1
```

Dentro do Pod (com seus dados em `/workspace/data/`), execute:
```bash
RUN_MODE=pipeline /app/docker/entrypoint.sh
```
Se `HF_UPLOAD_REPO` estiver configurado no `.env`/Pod, o `.gguf` quantizado e o `Modelfile` serao enviados automaticamente para o Hugging Face Hub ao final.

### 5. Importar no MacBook M2 Pro (Ollama Metal nativo) e testar Tool Calling
```bash
# A partir de um arquivo local baixado:
./scripts/setup_mac_ollama.sh --gguf outputs/merged-qa-arch-coder/qa-arch-coder-q4_k_m.gguf --model-name qa-arch-coder

# Ou baixando direto do Hugging Face Hub:
./scripts/setup_mac_ollama.sh --hf-repo seu-usuario/qa-arch-coder-gguf --hf-file qa-arch-coder-q4_k_m.gguf --model-name qa-arch-coder
```

### 6. Conectar OpenCode, Codex CLI, Cline, Continue ou AGY
Consulte [configs/agents/AGENTS_GUIDE.md](configs/agents/AGENTS_GUIDE.md) para os arquivos prontos de configuracao e otimizacoes de memoria para Apple Silicon.

## Testes Locais (sem GPU)
```bash
make test
```
