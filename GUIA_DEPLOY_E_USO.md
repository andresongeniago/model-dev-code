# Guia Completo: Deploy no RunPod, Treino Passo a Passo e Uso no MacBook M2 Pro (14B) + Mac mini M6 Pro (32B)

Este guia traz os dois perfis dedicados do kit para você treinar no **RunPod** (sem precisar de Docker local), baixar os modelos quantizados (`.gguf`), rodar **nativamente com Apple Metal (Ollama)** nos seus dois Macs e conectar ao **GitHub Copilot (VS Code)**, **OpenCode**, **Antigravity (AGY)**, Codex CLI e Cline.

---

## 1. Visão Geral dos 2 Perfis

| Perfil / Máquina | Modelo Base | Nome no Ollama | GPU no RunPod | RAM mín. / vCPU / Volume | Tamanho GGUF (`Q4_K_M`) | Tempo Total | Custo RunPod est. |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **MacBook M2 Pro (32 GB)** | `Qwen2.5-Coder-14B-Instruct` | **`qa-arch-coder-14b`** | **1x NVIDIA L40S (48 GB)** *(Secure)* | **64 GB** / 8 / **150 GB** | ~9,0 GB *(~12 GB c/ 32K ctx)* | ~2h00–2h45 | ~\$2.00–\$3.20 |
| **Mac mini M6 Pro** | `Qwen2.5-Coder-32B-Instruct` | **`qa-arch-coder-32b`** | **1x NVIDIA A100 80GB PCIe** *(Secure)* | **120 GB**\*/ 16 / **250 GB**\* | ~19,8 GB *(~25 GB c/ 32K ctx)* | ~2h30–3h45 | ~\$5.00–\$7.50 |

*\*Por que o 32B exige 120 GB RAM e 250 GB de Volume? Durante o merge LoRA em BF16 na CPU + salvamento do safetensors + geração do GGUF F16 intermediário (~65 GB), o consumo de RAM chega a ~85–95 GB e o disco soma base (~65 GB) + merged (~65 GB) + F16 (~65 GB) + final (~20 GB).*

### Scripts dedicados na raiz do projeto
- **Perfil 14B — MacBook M2 Pro:**
  - Deploy direto: [`deploy_runpod_14b_m2pro.sh`](./deploy_runpod_14b_m2pro.sh)
  - Fluxo passo a passo (Passos 1→5): [`train_and_download_14b_m2pro.sh`](./train_and_download_14b_m2pro.sh)
- **Perfil 32B — Mac mini M6 Pro:**
  - Deploy direto: [`deploy_runpod_32b_m6pro.sh`](./deploy_runpod_32b_m6pro.sh)
  - Fluxo passo a passo (Passos 1→5): [`train_and_download_32b_m6pro.sh`](./train_and_download_32b_m6pro.sh)
- **Motor compartilhado:** [`runpod_deploy.sh`](./runpod_deploy.sh) (modo `bootstrap` sem Docker local, ou `--mode image` com GHCR).

### Cronograma para hoje às 09:00 (03:20 → 09:00)
- **03:20–03:25:** `.env` + chave SSH no RunPod (5 min).
- **03:25–03:55:** Gerar e validar dataset (500–800 exemplos para 14B; 800–1.500 para 32B).
- **03:55–06:15:** Treinar o **14B** (`train_and_download_14b_m2pro.sh`) → pronto com ~2h45 de folga.
- *(Opcional em paralelo ou em seguida)*: disparar o **32B** (`train_and_download_32b_m6pro.sh`) para o Mac mini M6 Pro.

---

## 2. Pré-requisitos (5 min)

1. **Configurar o arquivo `.env` (já criado na raiz do projeto):**
   Edite o arquivo [`.env`](./.env) (ou copie de [`.env.example`](./.env.example)) e defina o **nome do seu novo modelo**:
   ```dotenv
   # Nome base do seu novo modelo (usado em Pods, pastas, GGUF, Modelfile e Ollama):
   NEW_MODEL_NAME=qa-arch-coder

   # Opcional — nomes exatos diferentes para cada Mac:
   # NEW_MODEL_NAME_14B=meu-agente-m2
   # NEW_MODEL_NAME_32B=meu-agente-m6
   ```
   - Com `NEW_MODEL_NAME=meu-coder`, o script **14B** gera automaticamente **`meu-coder-14b`** e o script **32B** gera **`meu-coder-32b`** (sem duplicar sufixo caso já termine com `-14b` ou `-32b`).
   - Você também pode sobrescrever na hora via linha de comando (`NEW_MODEL_NAME=outro ./deploy_runpod_14b_m2pro.sh` ou `--model-name outro`).
   - Preencha no mesmo `.env`: `RUNPOD_API_KEY`, `GITHUB_TOKEN`, `ANTHROPIC_API_KEY` (e opcionalmente `HF_TOKEN` / `HF_UPLOAD_REPO`).
2. **Adicionar chave SSH pública no RunPod:**
   ```bash
   cat ~/.ssh/id_ed25519.pub
   ```
   Cole em *RunPod → Settings → SSH Public Keys*.
3. **Conferir GPUs e preços reais no RunPod:**
   ```bash
   ./runpod_deploy.sh list-gpus
   ```

---

## 3. Coletar e Preparar o Dataset (Compartilhado entre 14B e 32B)

```bash
python3 -m pip install -r requirements-data.txt
set -a && source .env && set +a

# 1. Repositorios recentes do GitHub (Dart/Flutter, Java/Spring, Go) com pareamento teste <-> fonte
python3 01_extract_github_dataset.py \
  --days 120 --min-stars 100 --max-repos-per-lang 10 --max-files-per-role 8 \
  --output data/github_raw.jsonl

# 2. Exemplos sinteticos + 25% de trajetorias multi-turno de tool calling
python3 02_generate_claude_dataset.py \
  --samples 150 --agent-ratio 0.25 --resume \
  --output data/claude_synthetic.jsonl

# 3. Limpar segredos, deduplicar, cortar por tokens e fazer split estratificado
python3 03_validate_and_split_dataset.py \
  --inputs data/dataset_sample.jsonl data/github_raw.jsonl data/claude_synthetic.jsonl \
  --out-dir data/processed --max-tokens 4096
```

---

## 4. Execução Passo a Passo — Perfil 14B (MacBook M2 Pro)

### Modo guiado completo (com confirmação entre passos)
```bash
# Simular primeiro sem gastar créditos:
./train_and_download_14b_m2pro.sh --dry-run --yes

# Executar de verdade (Passos 1 -> 5):
./train_and_download_14b_m2pro.sh
```

### Ou executando um passo de cada vez
O `POD_ID` fica salvo automaticamente em `.runpod_state_14b_m2pro.env`.
```bash
./train_and_download_14b_m2pro.sh --step 1   # Validar dataset
./train_and_download_14b_m2pro.sh --step 2   # Subir Pod NVIDIA L40S 48GB (64GB RAM, 150GB vol)
./train_and_download_14b_m2pro.sh --step 3   # Enviar arquivos e iniciar treino em tmux
# Acompanhe o log até aparecer PIPELINE_CONCLUIDO:
./runpod_deploy.sh logs --pod-id <POD_ID>
./train_and_download_14b_m2pro.sh --step 4   # Baixar qa-arch-coder-14b-q4_k_m.gguf + encerrar Pod
./train_and_download_14b_m2pro.sh --step 5   # Importar no Ollama Metal + smoke tests
```

### Deploy rápido em 1 comando (sem wizard)
```bash
./deploy_runpod_14b_m2pro.sh --dry-run     # Conferir payload
./deploy_runpod_14b_m2pro.sh --auto-start  # Criar Pod + sync + iniciar treino
```

---

## 5. Execução Passo a Passo — Perfil 32B (Mac mini M6 Pro)

### Modo guiado completo (com confirmação entre passos)
```bash
# Simular primeiro sem gastar créditos:
./train_and_download_32b_m6pro.sh --dry-run --yes

# Executar de verdade (Passos 1 -> 5):
./train_and_download_32b_m6pro.sh
```

### Ou executando um passo de cada vez
O `POD_ID` fica salvo automaticamente em `.runpod_state_32b_m6pro.env`.
```bash
./train_and_download_32b_m6pro.sh --step 1   # Validar dataset
./train_and_download_32b_m6pro.sh --step 2   # Subir Pod NVIDIA A100 80GB (120GB RAM, 16 vCPU, 250GB vol)
./train_and_download_32b_m6pro.sh --step 3   # Enviar arquivos e iniciar treino 32B em tmux
# Acompanhe o log até aparecer PIPELINE_CONCLUIDO:
./runpod_deploy.sh logs --pod-id <POD_ID>
./train_and_download_32b_m6pro.sh --step 4   # Baixar qa-arch-coder-32b-q4_k_m.gguf (~20 GB) + encerrar Pod
./train_and_download_32b_m6pro.sh --step 5   # Importar no Ollama Metal + smoke tests
```

### Deploy rápido em 1 comando (sem wizard)
```bash
./deploy_runpod_32b_m6pro.sh --dry-run     # Conferir payload
./deploy_runpod_32b_m6pro.sh --auto-start  # Criar Pod + sync + iniciar treino
```

> **Dica de qualidade no Mac mini M6 Pro:** se o seu Mac mini tiver **64 GB+ de RAM**, você pode usar `--quant Q5_K_M` (~23,3 GB pesos) nos scripts acima para qualidade ainda mais próxima do FP16.

---

## 6. Rodar no MacBook M2 Pro e no Mac mini M6 Pro (Apple Metal)

> **Não rode Ollama dentro do Docker no macOS** — o Docker no Mac não acessa a GPU Apple Metal. Use o Ollama nativo instalado no sistema.

Em **ambos os Macs**, ative flash attention e quantização do KV cache antes de importar:
```bash
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
# Reinicie o app Ollama após executar os comandos acima.
```

Depois verifique aceleração GPU:
```bash
ollama ps
# Coluna PROCESSOR deve exibir: 100% GPU
```

### Estratégia recomendada: usar os dois modelos juntos via rede local (LAN)
- **Em trânsito / bateria:** use `qa-arch-coder-14b` localmente no **MacBook M2 Pro** (`http://localhost:11434/v1`).
- **No escritório / mesa:** exponha o Ollama do **Mac mini M6 Pro** na sua rede local:
  ```bash
  # No Mac mini M6 Pro:
  launchctl setenv OLLAMA_HOST 0.0.0.0:11434
  # Reinicie o Ollama no Mac mini.
  ```
  Assim, os agentes do seu **MacBook M2 Pro** podem apontar para `http://<IP-DO-MAC-MINI>:11434/v1` com o modelo **`qa-arch-coder-32b`** sem consumir RAM nem bateria do notebook!

*(Atenção: exponha `OLLAMA_HOST=0.0.0.0:11434` apenas em rede local confiável / Tailscale / VPN — nunca diretamente na internet pública.)*

---

## 7. Configurar nos Agentes de Código (Copilot, OpenCode e AGY)

Modelos disponíveis: **`qa-arch-coder-14b`** (MacBook M2 Pro) ou **`qa-arch-coder-32b`** (Mac mini M6 Pro).

### GitHub Copilot (VS Code — BYOK / Ollama)
1. Pressione `Cmd + Shift + P` → **`Chat: Manage Language Models`** → **`Ollama`**.
2. Informe `http://localhost:11434` (ou `http://<IP-DO-MAC-MINI>:11434` para o 32B).
3. Marque **`qa-arch-coder-14b`** e/ou **`qa-arch-coder-32b`**.
4. Selecione o modelo no Copilot Chat (modos **Ask**, **Edit** e **Agent** — o `Modelfile` já inclui suporte a FIM e `<tool_call>`).

### OpenCode
Copie [`configs/agents/opencode.json`](./configs/agents/opencode.json) (já configurado com `qa-arch-coder-14b` como padrão e `qa-arch-coder-32b` na lista):
```bash
mkdir -p ~/.config/opencode
cp configs/agents/opencode.json ~/.config/opencode/opencode.json
opencode
```
Troque rapidamente entre os dois modelos dentro do OpenCode com `/models` (ou altere `"model"` para `"ollama/qa-arch-coder-32b"`).

### Antigravity (AGY)
O Antigravity usa seus próprios modelos gerenciados no loop principal do agente (não substitui diretamente o provedor base por um endpoint Ollama arbitrário). Para usar `qa-arch-coder-14b` / `qa-arch-coder-32b` **dentro do AGY** e economizar créditos externos em tarefas de QA/Arquitetura:
1. **Via CLI helper / workflow:**
   ```bash
   curl -s http://localhost:11434/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qa-arch-coder-14b",
       "messages": [{"role": "user", "content": "Escreva table-driven tests em Go para ParseCurrency."}],
       "temperature": 0.2
     }' | python3 -c "import sys, json; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
   ```
   *(Troque `localhost` pelo IP do Mac mini e `qa-arch-coder-14b` por `qa-arch-coder-32b` quando estiver na rede local.)*
2. **Via MCP Server local:** exponha `http://localhost:11434/v1/chat/completions` como uma tool MCP (ex.: `local-qa-arch`) registrada no config de MCP do AGY e delegue revisões Dart/Flutter, Java e Go diretamente ao modelo local.

### Bônus: Codex CLI e Cline / Roo Code
Veja os arquivos prontos em [`configs/agents/codex-config.toml`](./configs/agents/codex-config.toml) e [`configs/agents/AGENTS_GUIDE.md`](./configs/agents/AGENTS_GUIDE.md).

---

## 8. Publicar o Repositório Docker Público (Sem Docker Local no Mac)

1. **Verifique o que falta antes de publicar ou subir Pod:**
   ```bash
   ./scripts/check_deploy_ready.sh
   ```
2. **Crie um repositório público no GitHub** (o workflow [`.github/workflows/docker-build-push.yml`](./.github/workflows/docker-build-push.yml) faz build nativo `linux/amd64` e publica imagem **pública** no GHCR automaticamente — e opcionalmente espelha no **Docker Hub** se você definir os secrets `DOCKERHUB_USERNAME` e `DOCKERHUB_TOKEN` no repo):
   > **Segurança:** antes de rodar `git add .`, confira que nenhuma chave real está em `.env.example` (todas as chaves devem ficar **apenas em `.env`**, que já está no `.gitignore`).
   ```bash
   git init
   git add .
   git commit -m "feat: llm-finetune-kit"
   gh repo create llm-finetune-kit --public --source=. --push
   ```
3. **Deploy no RunPod usando a imagem pública publicada:**
   ```bash
   ./deploy_runpod_14b_m2pro.sh --mode image --image ghcr.io/<seu-usuario>/llm-finetune-kit:latest --auto-start
   # Ou espelho Docker Hub publico:
   ./deploy_runpod_14b_m2pro.sh --mode image --image docker.io/<seu-usuario>/llm-finetune-kit:latest --auto-start
   ```

---

## 9. Avaliar Métricas e Comparar Parâmetros / Feature Flags

Use [`06_eval_metrics.py`](./06_eval_metrics.py) através do runner [`run_metrics.sh`](./run_metrics.sh) para medir qualidade, aderência idiomática (Dart/Flutter, Java/Spring, Go), **tool calling**, latência **TTFT** e **tok/s**, comparando diferentes quantizações, temperaturas, contextos e feature flags (`OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, etc.):

```bash
# 1. Métricas offline do dataset (sem precisar de Ollama ligado)
./run_metrics.sh dataset

# 2. Avaliar um modelo com feature flags explícitas
./run_metrics.sh eval \
  --model salah-gen-dev-14b \
  --temperature 0.2 \
  --flag flash_attn=1 \
  --flag kv_cache=q8_0

# 3. Sweep automático comparando modelos/temperaturas e abrindo dashboard HTML
./run_metrics.sh sweep \
  --models "qwen2.5-coder:14b,salah-gen-dev-14b" \
  --temps "0.1,0.2,0.4" \
  --open

# 4. Comparar runs já salvos em outputs/metrics/
./run_metrics.sh compare --open
```

O dashboard HTML (`outputs/metrics/comparison.html`) e a tabela Markdown (`outputs/metrics/comparison.md`) mostram **deltas vs baseline**, **feature flags alteradas** e os **vencedores por dimensão** (Qualidade Geral, Tool Calling, Throughput e TTFT).

---

## 10. Troubleshooting Rápido

- **Pod criado mas esqueci o ID:** consulte `.runpod_state_14b_m2pro.env` ou `.runpod_state_32b_m6pro.env` (ou o painel web do RunPod).
- **Encerrar cobrança imediatamente:** `./runpod_deploy.sh terminate <POD_ID>`.
- **Erro `Permission denied (publickey)` no SSH:** confirme `~/.ssh/id_ed25519.pub` em *RunPod → Settings → SSH Public Keys* e passe `--ssh-key ~/.ssh/id_ed25519`.
- **OOM ou disco cheio no 32B:** nunca baixe `minMemoryInGb` abaixo de **120 GB** nem `volumeInGb` abaixo de **250 GB** ao usar `deploy_runpod_32b_m6pro.sh`.
- **Lentidão no Mac (< 10 tok/s):** rode `ollama ps`; se parte estiver em `CPU`, reduza `--num-ctx 16384` ou use `qa-arch-coder-14b`.
