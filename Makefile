SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

MODEL_NAME ?= $(or $(NEW_MODEL_NAME),qa-arch-coder)
GGUF_PATH ?= outputs/merged-$(MODEL_NAME)/$(MODEL_NAME)-q4_k_m.gguf

.PHONY: help test data-github data-claude data-prepare \
        docker-build-data docker-build-train docker-push deploy-docker-hub deploy-docker-hub-dryrun \
        deploy-runpod-template deploy-runpod-pod \
        runpod-list-gpus runpod-deploy-9am runpod-deploy-dryrun \
        runpod-status runpod-download runpod-terminate \
        deploy-14b-m2pro deploy-32b-m6pro wizard-14b-m2pro wizard-32b-m6pro \
        check-ready metrics-dataset metrics-eval metrics-sweep metrics-compare metrics-train-report \
        mac-import-ollama mac-test-agent

help: ## Lista os comandos disponiveis
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-24s %s\n", $$1, $$2}'

test: ## Executa testes unitarios (stdlib unittest)
	python3 -m unittest discover -s tests -v

data-github: ## Coleta dados reais do GitHub (Dart/Flutter, Java, Go)
	python3 01_extract_github_dataset.py --days 120 --min-stars 100 --max-repos-per-lang 8 --output data/github_raw.jsonl

data-claude: ## Gera exemplos sinteticos + tool calling com Claude
	python3 02_generate_claude_dataset.py --samples 120 --agent-ratio 0.25 --output data/claude_synthetic.jsonl

data-prepare: ## Valida, limpa segredos, deduplica e faz split estratificado
	python3 03_validate_and_split_dataset.py --inputs data/dataset_sample.jsonl data/github_raw.jsonl data/claude_synthetic.jsonl --out-dir data/processed

docker-build-data: ## Build da imagem leve de dados (multi-arch)
	./scripts/build_and_push.sh --target data

docker-build-train: ## Build da imagem GPU de treino/export (linux/amd64)
	./scripts/build_and_push.sh --target train

docker-push: ## Build e push da imagem GPU para o registry
	./scripts/build_and_push.sh --target train --push

deploy-docker-hub-dryrun: ## Simula deploy publico no Docker Hub sem alterar nada
	./deploy_docker_hub.sh --dry-run

deploy-docker-hub: ## Publica imagem linux/amd64 publica no Docker Hub (GHA ou local)
	./deploy_docker_hub.sh

deploy-runpod-template: ## Cria/atualiza template no RunPod via API GraphQL
	./scripts/deploy_runpod.sh create-template

deploy-runpod-pod: ## Sobe um Pod GPU no RunPod (use SPOT=1 para spot)
	./scripts/deploy_runpod.sh deploy-pod $(if $(SPOT),--spot,)

runpod-list-gpus: ## Lista GPUs >= 24 GB e precos atuais no RunPod
	./runpod_deploy.sh list-gpus

runpod-deploy-dryrun: ## Valida payload de deploy fast-9am sem criar Pod
	./runpod_deploy.sh deploy --preset fast-9am --dry-run

runpod-deploy-9am: ## Deploy turnkey (L40S 48GB, sem Docker local) + sync + treino em tmux
	./runpod_deploy.sh deploy --preset fast-9am --auto-start

runpod-status: ## Mostra status/SSH de um Pod (use POD_ID=...)
	./runpod_deploy.sh status "$(POD_ID)"

runpod-download: ## Baixa GGUF e Modelfile do Pod (use POD_ID=...)
	./runpod_deploy.sh download --pod-id "$(POD_ID)"

runpod-terminate: ## Encerra o Pod definitivamente (use POD_ID=...)
	./runpod_deploy.sh terminate "$(POD_ID)"

deploy-14b-m2pro: ## Deploy RunPod dedicado 14B (L40S 48GB) para MacBook M2 Pro
	./deploy_runpod_14b_m2pro.sh --auto-start

deploy-32b-m6pro: ## Deploy RunPod dedicado 32B (A100 80GB, 120GB RAM) para Mac mini M6 Pro
	./deploy_runpod_32b_m6pro.sh --auto-start

wizard-14b-m2pro: ## Fluxo guiado passo a passo (14B -> MacBook M2 Pro)
	./train_and_download_14b_m2pro.sh

wizard-32b-m6pro: ## Fluxo guiado passo a passo (32B -> Mac mini M6 Pro)
	./train_and_download_32b_m6pro.sh

check-ready: ## Verifica o que falta para publicar Docker publico e fazer deploy
	./scripts/check_deploy_ready.sh

metrics-dataset: ## Analisa offline distribuicao e cobertura do dataset
	./run_metrics.sh dataset

metrics-eval: ## Avalia o modelo local em Ollama/vLLM e gera HTML/JSON
	./run_metrics.sh eval

metrics-sweep: ## Executa sweep de temperaturas/modelos e compara resultados
	./run_metrics.sh sweep --temps "0.1,0.2,0.4" --open

metrics-compare: ## Compara runs existentes e abre dashboard HTML
	./run_metrics.sh compare --open

metrics-train-report: ## Gera training_metrics.txt a partir de STATE_FILE=trainer_state.json
	./run_metrics.sh train-report --state-file "$(STATE_FILE)" $(if $(OUT_TXT),--out-txt "$(OUT_TXT)",)

mac-import-ollama: ## Importa GGUF local para o Ollama nativo (Metal) no Mac M2 Pro
	./scripts/setup_mac_ollama.sh --gguf "$(GGUF_PATH)" --model-name "$(MODEL_NAME)"

mac-test-agent: ## Testa chat e tool calling no endpoint local Ollama
	./scripts/setup_mac_ollama.sh --test-only --model-name "$(MODEL_NAME)"
