# Guia de Integracao com Agentes & Dimensionamento MacBook M2 Pro (32 GB)

Este guia descreve como rodar seu modelo treinado no RunPod de forma **nativa no macOS (Apple Silicon Metal)** via Ollama e conecta-lo aos principais agentes de codigo.

> **Por que NAO rodar Ollama dentro do Docker no Mac?**
> O Docker no macOS executa em uma VM Linux sem acesso direto a GPU Apple Metal. Rodar `ollama` nativamente no macOS garante aceleracao total de GPU/Unified Memory e latencia muito menor.

## 1. Dimensionamento para MacBook M2 Pro (32 GB Unified Memory)

O macOS normalmente reserva ~6–8 GB para sistema + IDE + browser + agentes. O restante (~24 GB) fica disponivel para pesos + KV cache:

| Modelo Base | Quant | Tamanho Pesos | KV Cache (32K, `q8_0`) | RAM Total Aprox. | Velocidade Esperada (M2 Pro) | Recomendacao |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen2.5-Coder-7B | Q5_K_M | ~5.4 GB | ~0.8 GB | ~6.5 GB | ~35–45 tok/s | Ultra-rapido, ideal p/ autocomplete/FIM |
| **Qwen2.5-Coder-14B** | **Q4_K_M** | **~9.0 GB** | **~2.5 GB** | **~12 GB** | **~18–25 tok/s** | **Recomendado (padrao do kit)** |
| **Qwen2.5-Coder-14B** | **Q5_K_M** | **~10.5 GB** | **~2.5 GB** | **~13.5 GB** | **~15–22 tok/s** | Melhor qualidade se tiver folga de RAM |
| Qwen3-Coder-30B-A3B (MoE) | Q4_K_M | ~18.5 GB | ~2.0 GB | ~21 GB | ~22–35 tok/s | Bom se fechar apps pesados |
| Qwen2.5-Coder-32B | Q4_K_M | ~19.8 GB | ~5.5 GB | ~25.5 GB | ~8–12 tok/s | Pressao de memoria / swap em 32K ctx (preferir RunPod vLLM) |

### Otimizacoes obrigatorias no Ollama (Apple Silicon)

```bash
# Para o app desktop Ollama no macOS:
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
# Reinicie o Ollama apos definir as variaveis.

# Ou ao subir via CLI:
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

- `OLLAMA_FLASH_ATTENTION=1`: reduz uso de memoria em contextos longos (16K–32K).
- `OLLAMA_KV_CACHE_TYPE=q8_0`: reduz pela metade o tamanho do KV cache com perda negligivel de precisao.

---

## 2. Conectar aos Principais Agentes

Todos os agentes abaixo se conectam ao endpoint OpenAI-compatible do Ollama:
- **Base URL:** `http://localhost:11434/v1`
- **API Key:** `ollama` (qualquer string nao-vazia)
- **Model ID:** `qa-arch-coder`

### OpenCode
Copie [opencode.json](opencode.json) para a raiz do projeto (`opencode.json`) ou para `~/.config/opencode/opencode.json`:
```bash
cp configs/agents/opencode.json ./opencode.json
opencode
```

### Codex CLI
Adicione o conteudo de [codex-config.toml](codex-config.toml) em `~/.codex/config.toml` (ou passe por flags):
```bash
cat configs/agents/codex-config.toml >> ~/.codex/config.toml
codex
```

### Cline / Roo Code (VS Code)
1. Abra as configuracoes da extensao -> **API Provider**: `OpenAI Compatible` (ou `Ollama`).
2. **Base URL**: `http://localhost:11434/v1`
3. **API Key**: `ollama`
4. **Model ID**: `qa-arch-coder`
5. Ative suporte a **Native Tool Calling** / **Context Window 32768**.

### Continue (`~/.continue/config.yaml`)
```yaml
models:
  - name: QA Arch Coder 14B (Local)
    provider: ollama
    model: qa-arch-coder
    apiBase: http://localhost:11434
    roles:
      - chat
      - edit
      - apply
```

### Antigravity (AGY)
O Antigravity utiliza seus proprios modelos gerenciados para o loop principal do agente/IDE, nao substituindo diretamente o provedor base por um endpoint Ollama arbitrario. Voce pode integrar seu modelo local `qa-arch-coder` ao fluxo do AGY de duas formas:
1. **Via MCP Server local**: exponha `http://localhost:11434/v1` como uma tool MCP (ex.: `ask_local_qa_arch` ou `review_dart_go_java`) para delegar revisoes/geracao de testes ao modelo local sem gastar cota externa.
2. **Via CLI / SDK / workflows**: chame o endpoint local `http://localhost:11434/v1/chat/completions` a partir de scripts, hooks ou sub-ferramentas invocadas pelo AGY.
