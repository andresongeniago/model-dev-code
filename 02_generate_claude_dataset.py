"""
Etapa 2: Geracao de Dataset Sintetico com Claude (Anthropic API) para QA, Arquitetura
e Trajetorias de Agentes (Tool Calling) em Dart/Flutter, Java (Spring) e Go (Golang).

Melhorias chave:
- Usa Anthropic Tool Use (structured output) para eliminar erros de JSONDecodeError
  em blocos de codigo com aspas/barras invertidas.
- Gera tambem trajetorias multi-turno de tool calling (`read_file`, `run_command`,
  `apply_patch`) para evitar esquecimento catastrofico ao usar o modelo no OpenCode,
  Codex CLI, Cline/Roo Code e integracoes AGY.
- Retry com backoff exponencial, suporte a `--resume` e contagem de tokens consumidos.
- Importacao preguicosa de `anthropic` para permitir testes unitarios e `--help` leves.

Uso:
    export ANTHROPIC_API_KEY="sk-ant-..."
    python3 02_generate_claude_dataset.py --samples 120 --agent-ratio 0.25 --output data/claude_synthetic.jsonl
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

# Ferramentas padrao no formato OpenAI/Qwen para uso em agentes de codigo
STANDARD_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Le o conteudo de um arquivo do projeto.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Caminho relativo do arquivo."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Executa um comando no terminal do repositorio (ex.: testes, build, lint).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Comando shell a executar."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Aplica uma edicao ou criacao de arquivo no repositorio.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Caminho relativo do arquivo."},
                    "patch": {"type": "string", "description": "Diff unificado ou conteudo atualizado."},
                },
                "required": ["path", "patch"],
            },
        },
    },
]

# Combinacoes (stack, perfil) para QA e Arquitetura
SCENARIOS: list[dict[str, Any]] = [
    {
        "stack": "Dart/Flutter",
        "profile": "qa",
        "system": (
            "Voce e um engenheiro de QA senior especialista em Dart e Flutter. "
            "Escreva testes unitarios, de widget e de integracao deterministicos, cobrindo estados de erro, loading e borda."
        ),
        "topics": [
            "Teste de widget com flutter_test validando estados loading, sucesso, erro e retry em lista paginada",
            "Testes unitarios com bloc_test e mocktail para fluxo de autenticacao com refresh token expirado",
            "Teste de integracao offline-first validando fila local de sincronizacao ao perder conectividade",
            "Identificacao de race conditions e memory leaks em StreamSubscription e AnimationController",
        ],
    },
    {
        "stack": "Dart/Flutter",
        "profile": "architecture",
        "system": (
            "Voce e um arquiteto de software senior especialista em Flutter/Dart. "
            "Projete arquiteturas modulares, testaveis e desacopladas com trade-offs claros e codigo idiomatico."
        ),
        "topics": [
            "ADR comparando Riverpod e BLoC para aplicativo multi-modulo com sincronizacao offline",
            "Estruturacao de Clean Architecture (domain, data, presentation) com Result/Either sem exceptions nao tratadas",
            "Design de camada de cache hibrida (memoria + SQLite/Drift) com invalidacao por TTL",
            "Revisao arquitetural de acoplamento entre UI e SDKs de terceiros propondo Ports & Adapters em Dart",
        ],
    },
    {
        "stack": "Java/Spring",
        "profile": "qa",
        "system": (
            "Voce e um engenheiro de QA senior especialista em Java 21 e Spring Boot. "
            "Crie testes com JUnit 5, Mockito e Testcontainers cobrindo concorrencia, idempotencia e contratos REST."
        ),
        "topics": [
            "Suite de testes de integracao com Testcontainers (PostgreSQL + Kafka) validando processamento idempotente",
            "Testes unitarios com JUnit 5 e AssertJ para regra de calculo financeiro com BigDecimal e arredondamento",
            "Testes de contrato de API REST com MockMvc validando Problem Details (RFC 7807) e payloads malformados",
            "Teste de regressao reproduzindo deadlock otimista (@Version) em atualizacao concorrente de estoque",
        ],
    },
    {
        "stack": "Java/Spring",
        "profile": "architecture",
        "system": (
            "Voce e um arquiteto de software principal especialista em Java e sistemas distribuidos. "
            "Produza ADRs, contratos e revisoes com foco em resiliencia, consistencia eventual e observabilidade."
        ),
        "topics": [
            "Implementacao arquitetural do Transactional Outbox Pattern em Spring Boot com relay para Kafka/PubSub",
            "ADR definindo fronteira de microsservicos e migracao de banco compartilhado para Database-per-Service",
            "Design de resiliencia com Resilience4j (Circuit Breaker, Bulkhead, TimeLimiter) em gateway de pagamento",
            "Especificacao de arquitetura Hexagonal (Ports & Adapters) isolando dominio Spring-free",
        ],
    },
    {
        "stack": "Go (Golang)",
        "profile": "qa",
        "system": (
            "Voce e um engenheiro de QA senior especialista em Go. "
            "Escreva table-driven tests idiomaticos, testes com httptest, benchmarks e testes seguros para `go test -race`."
        ),
        "topics": [
            "Table-driven tests em Go para parser de eventos com subtests (t.Run) e casos de borda UTF-8/nil",
            "Testes de concorrencia com `-race` validando cancelamento via context.Context em worker pool",
            "Testes de cliente HTTP com httptest.NewServer simulando timeouts, HTTP 429 e backoff exponencial",
            "Fuzz test nativo (`testing.F`) para validador de payloads JSON e headers de autenticacao",
        ],
    },
    {
        "stack": "Go (Golang)",
        "profile": "architecture",
        "system": (
            "Voce e um arquiteto de software principal especialista em Go e sistemas de alta vazao. "
            "Projete servicos enxutos, concorrentes, observaveis e faceis de manter."
        ),
        "topics": [
            "Design de worker pool com backpressure, graceful shutdown e propagacao de context em Go",
            "ADR escolhendo entre gRPC e REST/JSON para comunicacao interna entre servicos Go e Java",
            "Estrutura idiomatica de projeto Go (`cmd/`, `internal/`) com injecao de dependencia explicita sem framework magico",
            "Arquitetura de rate limiter distribuido (Token Bucket com Redis) e metricas OpenTelemetry em Go",
        ],
    },
]

# Cenarios agenticos com tool calling (preserva competencia em OpenCode/Codex/Cline)
AGENT_SCENARIOS: list[dict[str, Any]] = [
    {
        "stack": "Dart/Flutter",
        "profile": "agent_tool_calling",
        "system": (
            "Voce e um agente autonomo de engenharia de software especialista em Dart/Flutter. "
            "Inspecione arquivos com `read_file`, aplique mudancas precisas com `apply_patch` e valide com `run_command`."
        ),
        "topics": [
            "Corrigir falha em widget test de checkout com duplo clique usando read_file, apply_patch e flutter test",
            "Adicionar teste unitario de refresh token expirado em AuthCubit e validar com dart test",
        ],
    },
    {
        "stack": "Java/Spring",
        "profile": "agent_tool_calling",
        "system": (
            "Voce e um agente autonomo de engenharia de software especialista em Java 21/Spring Boot. "
            "Inspecione arquivos com `read_file`, aplique mudancas precisas com `apply_patch` e valide com `run_command`."
        ),
        "topics": [
            "Corrigir bug de arredondamento BigDecimal em OrderPricingService e rodar ./mvnw test",
            "Adicionar validacao de idempotencia no PaymentController com MockMvc test e validar com gradle test",
        ],
    },
    {
        "stack": "Go (Golang)",
        "profile": "agent_tool_calling",
        "system": (
            "Voce e um agente autonomo de engenharia de software especialista em Go. "
            "Inspecione arquivos com `read_file`, aplique mudancas precisas com `apply_patch` e valide com `run_command`."
        ),
        "topics": [
            "Investigar e corrigir data race detectada por `go test -race ./...` em worker pool",
            "Implementar retry com backoff exponencial em cliente HTTP Go e validar com httptest",
        ],
    },
]

EMIT_QA_ARCH_TOOL: dict[str, Any] = {
    "name": "emit_qa_arch_example",
    "description": "Emite um unico exemplo estruturado de treinamento de QA ou Arquitetura.",
    "input_schema": {
        "type": "object",
        "properties": {
            "user": {"type": "string", "description": "Solicitacao tecnica realista de um engenheiro."},
            "assistant": {"type": "string", "description": "Resposta completa, idiomatica e pronta para producao."},
        },
        "required": ["user", "assistant"],
    },
}

EMIT_AGENT_TRAJECTORY_TOOL: dict[str, Any] = {
    "name": "emit_agent_trajectory",
    "description": "Emite uma trajetoria multi-turno de agente de codigo com tool_calls e respostas de tool.",
    "input_schema": {
        "type": "object",
        "properties": {
            "user_request": {"type": "string", "description": "Pedido inicial do usuario."},
            "steps": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {
                        "tool_name": {"type": "string", "enum": ["read_file", "run_command", "apply_patch"]},
                        "arguments": {"type": "object", "description": "Argumentos JSON passados para a ferramenta."},
                        "tool_output": {"type": "string", "description": "Saida realista retornada pela ferramenta."},
                        "assistant_thought": {"type": "string", "description": "Breve texto opcional antes da chamada."},
                    },
                    "required": ["tool_name", "arguments", "tool_output"],
                },
            },
            "final_answer": {"type": "string", "description": "Resposta final concisa apos validar com as ferramentas."},
        },
        "required": ["user_request", "steps", "final_answer"],
    },
}

GENERATOR_PROMPT = """Gere exatamente 1 exemplo realista de treinamento de alta qualidade.
Stack: {stack}
Perfil do agente: {profile}
Tema semente: {topic}
Variacao #{variation}

Use a ferramenta `emit_qa_arch_example` para entregar:
- "user": uma solicitacao tecnica realista de um engenheiro (com contexto concreto ou trecho de codigo quando util).
- "assistant": uma resposta completa, rigorosa, pronta para producao, contendo codigo idiomatico ou ADR estruturado e justificativa dos trade-offs/casos de borda.
"""

AGENT_GENERATOR_PROMPT = """Gere exatamente 1 trajetoria realista de agente autonomo de codigo usando ferramentas (`read_file`, `apply_patch`, `run_command`).
Stack: {stack}
Tema semente: {topic}
Variacao #{variation}

Use a ferramenta `emit_agent_trajectory` para entregar uma sequencia curta e verossimil (ler arquivo -> aplicar patch -> rodar teste -> resposta final objetiva).
"""


def create_client() -> Any:
    """Importa Anthropic de forma preguicosa e instancia o cliente."""
    from anthropic import Anthropic

    return Anthropic()


def _extract_payload(response_blocks: list[Any], expected_tool: str) -> dict[str, Any] | None:
    """Extrai o payload do bloco tool_use (com fallback para JSON em bloco texto)."""
    for block in response_blocks:
        block_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        block_name = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else None)
        if block_type == "tool_use" and block_name == expected_tool:
            payload = getattr(block, "input", None) if not isinstance(block, dict) else block.get("input")
            if isinstance(payload, dict):
                return payload

    for block in response_blocks:
        block_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        if block_type != "text":
            continue
        text = (getattr(block, "text", None) if not isinstance(block, dict) else block.get("text")) or ""
        raw = text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_generation_response(
    response_blocks: list[Any],
    scenario: dict[str, Any],
    topic: str,
    model: str,
    is_agent: bool = False,
) -> dict[str, Any] | None:
    """Converte blocos de resposta da API em um registro JSONL pronto para SFT."""
    expected_tool = EMIT_AGENT_TRAJECTORY_TOOL["name"] if is_agent else EMIT_QA_ARCH_TOOL["name"]
    payload = _extract_payload(response_blocks, expected_tool)
    if not payload:
        return None

    if not is_agent:
        user_text = payload.get("user")
        assistant_text = payload.get("assistant")
        if not isinstance(user_text, str) or not isinstance(assistant_text, str):
            return None
        if not user_text.strip() or not assistant_text.strip():
            return None
        return {
            "messages": [
                {"role": "system", "content": scenario["system"]},
                {"role": "user", "content": user_text.strip()},
                {"role": "assistant", "content": assistant_text.strip()},
            ],
            "metadata": {
                "source": f"synthetic:{model}",
                "language": scenario["stack"],
                "profile": scenario["profile"],
                "topic": topic,
            },
        }

    user_request = payload.get("user_request")
    steps = payload.get("steps")
    final_answer = payload.get("final_answer")
    if (
        not isinstance(user_request, str)
        or not user_request.strip()
        or not isinstance(steps, list)
        or not steps
        or not isinstance(final_answer, str)
        or not final_answer.strip()
    ):
        return None

    valid_tool_names = {t["function"]["name"] for t in STANDARD_AGENT_TOOLS}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": scenario["system"]},
        {"role": "user", "content": user_request.strip()},
    ]
    for idx, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            return None
        tool_name = step.get("tool_name")
        arguments = step.get("arguments")
        tool_output = step.get("tool_output")
        if tool_name not in valid_tool_names or not isinstance(arguments, dict) or not isinstance(tool_output, str):
            return None
        call_id = f"call_{idx}"
        thought = step.get("assistant_thought")
        messages.append(
            {
                "role": "assistant",
                "content": thought.strip() if isinstance(thought, str) else "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "content": tool_output.strip() or "(sem saida)",
            }
        )

    messages.append({"role": "assistant", "content": final_answer.strip()})

    return {
        "tools": STANDARD_AGENT_TOOLS,
        "messages": messages,
        "metadata": {
            "source": f"synthetic:{model}",
            "language": scenario["stack"],
            "profile": scenario["profile"],
            "topic": topic,
        },
    }


def _call_with_retries(client: Any, kwargs: dict[str, Any], max_retries: int = 4) -> Any:
    """Chama client.messages.create com backoff exponencial em erros transitorios."""
    backoff = 1.5
    for attempt in range(max_retries):
        try:
            return client.messages.create(**kwargs)
        except Exception as exc:  # pragma: no cover - erros de rede/SDK em runtime
            status = getattr(exc, "status_code", None)
            retryable = status in (429, 500, 502, 503, 529) or status is None
            if not retryable or attempt == max_retries - 1:
                raise
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)
    raise RuntimeError("Falha inesperada ao chamar Anthropic API.")  # pragma: no cover


def generate_sample(
    client: Any,
    model: str,
    scenario: dict[str, Any],
    topic: str,
    variation: int,
    is_agent: bool = False,
) -> tuple[dict[str, Any] | None, int, int]:
    """Chama a API do Claude usando Tool Use estruturado e retorna (exemplo, input_tokens, output_tokens)."""
    if is_agent:
        prompt = AGENT_GENERATOR_PROMPT.format(stack=scenario["stack"], topic=topic, variation=variation)
        tool = EMIT_AGENT_TRAJECTORY_TOOL
        max_tokens = 2800
    else:
        prompt = GENERATOR_PROMPT.format(
            stack=scenario["stack"],
            profile=scenario["profile"],
            topic=topic,
            variation=variation,
        )
        tool = EMIT_QA_ARCH_TOOL
        max_tokens = 2600

    resp = _call_with_retries(
        client,
        {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "system": "Voce gera datasets sinteticos de engenharia de software para fine-tuning de LLMs. Sempre responda chamando a ferramenta solicitada.",
            "tools": [tool],
            "tool_choice": {"type": "tool", "name": tool["name"]},
            "messages": [{"role": "user", "content": prompt}],
        },
    )

    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    sample = parse_generation_response(list(resp.content), scenario, topic, model, is_agent=is_agent)
    return sample, in_tok, out_tok


def count_existing_valid_lines(path: Path) -> int:
    """Conta linhas JSONL validas existentes para retomada com `--resume`."""
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
                count += 1
            except json.JSONDecodeError:
                continue
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gera dataset sintetico com Claude para QA, Arquitetura e Tool Calling.")
    parser.add_argument("--samples", type=int, default=60, help="Total de exemplos a gerar nesta execucao.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Modelo Claude gerador (ou ANTHROPIC_MODEL).")
    parser.add_argument("--agent-ratio", type=float, default=0.25, help="Fracao de exemplos agenticos/tool-calling (0.0 a 1.0).")
    parser.add_argument("--resume", action="store_true", help="Continua numeracao de variacao a partir de exemplos ja salvos.")
    parser.add_argument("--output", default="data/claude_synthetic.jsonl", help="Arquivo JSONL de saida.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not (0.0 <= args.agent_ratio <= 1.0):
        raise SystemExit("Erro: --agent-ratio deve estar entre 0.0 e 1.0.")
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("Erro: defina ANTHROPIC_API_KEY antes de executar.")

    client = create_client()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_idx = count_existing_valid_lines(out_path) if args.resume else 0
    if start_idx:
        print(f"Retomando a partir do exemplo #{start_idx + 1} em {out_path}.")

    agent_target = round(args.samples * args.agent_ratio)
    saved = 0
    total_in_tokens = 0
    total_out_tokens = 0
    agent_idx = 0
    qa_arch_idx = 0

    with out_path.open("a", encoding="utf-8") as fh:
        for i in range(args.samples):
            variation = start_idx + i + 1
            remaining_agent = agent_target - agent_idx
            remaining_total = args.samples - i
            is_agent = remaining_agent > 0 and (
                remaining_agent == remaining_total
                or (args.agent_ratio > 0 and (i + 1) * args.agent_ratio >= agent_idx + 1)
            )
            if is_agent:
                scenario = AGENT_SCENARIOS[(start_idx + agent_idx) % len(AGENT_SCENARIOS)]
                topic = scenario["topics"][((start_idx + agent_idx) // len(AGENT_SCENARIOS)) % len(scenario["topics"])]
                agent_idx += 1
            else:
                scenario = SCENARIOS[(start_idx + qa_arch_idx) % len(SCENARIOS)]
                topic = scenario["topics"][((start_idx + qa_arch_idx) // len(SCENARIOS)) % len(scenario["topics"])]
                qa_arch_idx += 1

            sample, in_tok, out_tok = generate_sample(client, args.model, scenario, topic, variation, is_agent=is_agent)
            total_in_tokens += in_tok
            total_out_tokens += out_tok
            if sample:
                fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
                fh.flush()
                saved += 1
                print(f"[{saved}/{args.samples}] {scenario['stack']} | {scenario['profile']} | {topic[:42]}...")
            else:
                print(f"[aviso] Resposta invalida na iteracao {variation}, pulando.")
            time.sleep(0.3)

    print(
        f"Concluido: {saved} exemplos sinteticos gravados em {out_path} | "
        f"Tokens consumidos: input={total_in_tokens}, output={total_out_tokens}."
    )


if __name__ == "__main__":
    main()
