
"""
Etapa 6: Avaliacao de Metricas do Modelo, Feature Flags e Comparacao entre Runs.

Implementado apenas com biblioteca padrao Python (roda no MacBook M2 Pro, Mac mini M6 Pro,
RunPod e CI sem torch/transformers/pandas).

Subcomandos:
  dataset   Analisa offline um dataset JSONL (distribuicao, tool-calling, tokens, codigo)
  eval      Avalia um modelo em endpoint OpenAI-compatible (Ollama/vLLM) ou --mock
  compare   Compara 2+ runs (JSONs), deltas vs baseline e feature flags (MD + HTML)

Exemplos:
  python3 06_eval_metrics.py dataset --dataset data/dataset_sample.jsonl
  python3 06_eval_metrics.py eval --model salah-gen-dev-14b --temperature 0.2 --flag flash_attn=1
  python3 06_eval_metrics.py compare --dir outputs/metrics
"""

import argparse
import datetime as dt
import html
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Sondas padrao de tool calling para agentes (OpenCode, Copilot Agent, Cline, AGY MCP)
AGENT_PROBES: list[dict[str, Any]] = [
    {
        "id": "probe_dart_read_file",
        "language": "Dart/Flutter",
        "profile": "agent_tool_calling",
        "expected_tool": "read_file",
        "required_args": ["path"],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Le o conteudo de um arquivo do repositorio.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Voce e um agente Flutter. Use ferramentas quando necessario."},
            {"role": "user", "content": "Leia o arquivo pubspec.yaml para verificar as dependencias de teste."},
        ],
    },
    {
        "id": "probe_java_run_command",
        "language": "Java/Spring",
        "profile": "agent_tool_calling",
        "expected_tool": "run_command",
        "required_args": ["command"],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Executa um comando no terminal.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Voce e um agente Java/Spring. Use ferramentas quando necessario."},
            {"role": "user", "content": "Execute os testes Maven do projeto usando run_command com `./mvnw test`."},
        ],
    },
    {
        "id": "probe_go_apply_patch",
        "language": "Go (Golang)",
        "profile": "agent_tool_calling",
        "expected_tool": "apply_patch",
        "required_args": ["path", "patch"],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "description": "Aplica um diff/patch em um arquivo.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "patch": {"type": "string"},
                        },
                        "required": ["path", "patch"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Voce e um agente Go. Use ferramentas quando necessario."},
            {"role": "user", "content": "Aplique um patch simples no arquivo internal/worker.go adicionando um comentario de TODO."},
        ],
    },
]

CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
IDENT_RE = re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[A-Z][a-zA-Z0-9]+|[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*)\b")
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "return", "void", "class",
    "public", "private", "static", "final", "const", "var", "let", "func", "package",
    "import", "true", "false", "null", "nil", "none", "para", "como", "uma", "que",
}

IDIOM_RUBRICS: dict[tuple[str, str], list[str]] = {
    ("dart", "qa"): ["test(", "testWidgets(", "expect(", "pumpWidget", "pump(", "mocktail", "blocTest", "verify("],
    ("java", "qa"): ["@Test", "assertThat", "assertEquals", "Mockito", "@Mock", "Testcontainers", "MockMvc", "verify("],
    ("go", "qa"): ["func Test", "t.Run(", "t.Parallel()", "t.Fatalf", "t.Errorf", "httptest", "[]struct"],
    ("dart", "architecture"): ["ADR", "Domain", "Repository", "UseCase", "BLoC", "Riverpod", "Port", "Adapter", "trade-off", "Trade-off"],
    ("java", "architecture"): ["ADR", "Outbox", "Problema", "Solucao", "Trade-off", "Resilience4j", "Port", "Adapter", "idempot"],
    ("go", "architecture"): ["context.Context", "sync.WaitGroup", "select {", "goroutine", "errCh", "graceful", "channel", "ADR", "Trade-off"],
}


def detect_stack_and_profile(record: dict[str, Any]) -> tuple[str, str]:
    """Infere stack ('dart'|'java'|'go'|'generic') e perfil ('qa'|'architecture'|'agent_tool_calling')."""
    meta = record.get("metadata") or {}
    lang_raw = str(meta.get("language", "")).lower()
    prof_raw = str(meta.get("profile", "")).lower()

    full_text = " ".join(str(m.get("content", "")) for m in record.get("messages", [])).lower()
    if "dart" in lang_raw or "flutter" in lang_raw:
        stack = "dart"
    elif "java" in lang_raw or "spring" in lang_raw:
        stack = "java"
    elif "go" in lang_raw:
        stack = "go"
    elif "flutter" in full_text or "dart" in full_text or "testwidgets" in full_text:
        stack = "dart"
    elif "spring" in full_text or "junit" in full_text or "mockmvc" in full_text or "outbox" in full_text:
        stack = "java"
    elif "golang" in full_text or "table-driven" in full_text or "context.context" in full_text or "testing.t" in full_text:
        stack = "go"
    else:
        stack = "generic"

    if prof_raw in ("qa", "architecture", "agent_tool_calling"):
        profile = prof_raw
    elif record.get("tools"):
        profile = "agent_tool_calling"
    elif any(k in full_text for k in ("teste", "test ", "junit", "table-driven", "httptest", "testwidgets")):
        profile = "qa"
    else:
        profile = "architecture"
    return stack, profile


def extract_code_blocks(text: str) -> list[tuple[str, str]]:
    """Extrai blocos ```lang ... ``` fechados."""
    return [(lang.strip().lower(), body) for lang, body in CODE_FENCE_RE.findall(text)]


def has_unclosed_code_fence(text: str) -> bool:
    return text.count("```") % 2 != 0


def check_balanced_delimiters(code: str) -> bool:
    """Verifica balanceamento basico de (), {}, [] ignorando strings simples."""
    stack: list[str] = []
    pairs = {")": "(", "}": "{", "]": "["}
    in_quote: str | None = None
    escaped = False
    for ch in code:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote:
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
            continue
        if in_quote:
            continue
        if ch in ("(", "{", "["):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not stack


def detect_repetition_loop(text: str) -> bool:
    """Detecta loops degenerados (mesma linha longa repetida >=3x ou 6-gram repetido >=4x)."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 25]
    if lines:
        most_common_line = Counter(lines).most_common(1)[0][1]
        if most_common_line >= 3:
            return True
    tokens = WORD_RE.findall(text.lower())
    if len(tokens) >= 24:
        ngrams = [tuple(tokens[i : i + 6]) for i in range(len(tokens) - 5)]
        if ngrams and Counter(ngrams).most_common(1)[0][1] >= 4:
            return True
    return False


def compute_token_f1(prediction: str, reference: str) -> float:
    pred_toks = [t for t in WORD_RE.findall(prediction.lower()) if t not in STOPWORDS]
    ref_toks = [t for t in WORD_RE.findall(reference.lower()) if t not in STOPWORDS]
    if not pred_toks or not ref_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(ref_toks)
    return 2.0 * precision * recall / (precision + recall)


def compute_code_identifier_recall(prediction: str, reference: str) -> float:
    ref_blocks = "\n".join(body for _, body in extract_code_blocks(reference)) or reference
    ref_idents = {i for i in IDENT_RE.findall(ref_blocks) if len(i) >= 4}
    if not ref_idents:
        return 1.0
    pred_idents = set(IDENT_RE.findall(prediction))
    return len(ref_idents & pred_idents) / len(ref_idents)


def compute_idiom_score(prediction: str, stack: str, profile: str) -> float:
    """Pontua (0.0-1.0) aderencia aos padroes idiomaticos da stack/perfil."""
    markers = IDIOM_RUBRICS.get((stack, profile))
    if not markers:
        return 0.7 if len(prediction.strip()) >= 80 else 0.3
    low = prediction.lower()
    hits = sum(1 for m in markers if m.lower() in low)
    target_hits = min(3, max(2, len(markers) // 3))
    return min(1.0, hits / target_hits)


def evaluate_tool_call_response(
    message: dict[str, Any],
    expected_tool: str,
    required_args: list[str],
) -> dict[str, Any]:
    """Avalia se a resposta executou tool calling estruturado (ou fallback XML <tool_call>)."""
    raw_calls = message.get("tool_calls") or []
    used_xml_fallback = False
    parsed_call: dict[str, Any] | None = None

    if isinstance(raw_calls, list) and raw_calls:
        first = raw_calls[0]
        if isinstance(first, dict):
            fn = first.get("function") or {}
            args_raw = fn.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = None
            parsed_call = {"name": fn.get("name"), "arguments": args}
    else:
        content = str(message.get("content") or "")
        match = TOOL_CALL_TAG_RE.search(content)
        if match:
            try:
                obj = json.loads(match.group(1))
                if isinstance(obj, dict) and obj.get("name"):
                    parsed_call = {"name": obj.get("name"), "arguments": obj.get("arguments")}
                    used_xml_fallback = True
            except json.JSONDecodeError:
                parsed_call = None

    if not parsed_call:
        return {
            "valid": False,
            "structured": False,
            "xml_fallback": False,
            "name_match": False,
            "args_valid": False,
        }

    name_match = parsed_call.get("name") == expected_tool
    args = parsed_call.get("arguments")
    args_valid = isinstance(args, dict) and all(k in args and args[k] not in (None, "") for k in required_args)
    return {
        "valid": name_match and args_valid,
        "structured": not used_xml_fallback,
        "xml_fallback": used_xml_fallback,
        "name_match": name_match,
        "args_valid": args_valid,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[idx]


def parse_flags(raw_flags: list[str] | None) -> dict[str, str]:
    flags: dict[str, str] = {}
    for item in raw_flags or []:
        if "=" in item:
            k, v = item.split("=", 1)
            flags[k.strip()] = v.strip()
        else:
            flags[item.strip()] = "true"
    return flags


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def call_chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    stream: bool = False,
    timeout: int = 180,
) -> tuple[dict[str, Any], float, float, int]:
    """Chama endpoint OpenAI-compatible retornando (message, ttft_ms, total_ms, completion_tokens)."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = dict(payload)
    body["stream"] = stream
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        total_ms = (time.perf_counter() - t0) * 1000.0
        choice = parsed["choices"][0]
        msg = choice.get("message") or {}
        usage = parsed.get("usage") or {}
        est_tokens = int(usage.get("completion_tokens") or max(1, len(str(msg.get("content", ""))) // 3))
        msg["_finish_reason"] = choice.get("finish_reason") or "stop"
        return msg, total_ms, total_ms, est_tokens

    ttft_ms = 0.0
    content_parts: list[str] = []
    finish_reason = "stop"
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            try:
                chunk = json.loads(chunk_str)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                content_parts.append(piece)
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]

    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms == 0.0:
        ttft_ms = total_ms
    full_content = "".join(content_parts)
    est_tokens = max(1, len(full_content) // 3)
    return {"role": "assistant", "content": full_content, "_finish_reason": finish_reason}, ttft_ms, total_ms, est_tokens


def mock_generate(
    reference: str,
    model: str,
    temperature: float,
    flags: dict[str, str],
    is_tool: bool = False,
    expected_tool: str = "",
    required_args: list[str] | None = None,
) -> tuple[dict[str, Any], float, float, int]:
    """Simulacao deterministica offline para validar pipeline de metricas e comparacao."""
    bonus = 0.0
    if flags.get("flash_attn") in ("1", "true", "on"):
        bonus += 0.05
    if flags.get("kv_cache") == "q8_0":
        bonus += 0.03
    temp_penalty = max(0.0, temperature - 0.15) * 0.4
    is_32b = "32b" in model.lower()
    if is_32b:
        bonus += 0.06

    if is_tool:
        args = {k: f"mock_{k}" for k in (required_args or ["path"])}
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_mock_1",
                    "type": "function",
                    "function": {"name": expected_tool, "arguments": json.dumps(args)},
                }
            ],
            "_finish_reason": "tool_calls",
        }
        return msg, 210.0, 420.0, 24

    words = reference.split()
    keep_ratio = max(0.55, min(1.0, 0.88 + bonus - temp_penalty))
    kept = " ".join(words[: max(8, int(len(words) * keep_ratio))])
    if kept.count("```") % 2 != 0:
        kept += "\n```"
    base_ttft = 320.0 if not is_32b else 540.0
    if flags.get("flash_attn") in ("1", "true", "on"):
        base_ttft *= 0.8
    est_tokens = max(10, len(kept) // 3)
    tps = (22.0 if not is_32b else 14.0) * (1.12 if flags.get("kv_cache") == "q8_0" else 1.0)
    total_ms = base_ttft + (est_tokens / tps) * 1000.0
    return {"role": "assistant", "content": kept, "_finish_reason": "stop"}, base_ttft, total_ms, est_tokens


def compute_overall_score(summary: dict[str, float]) -> float:
    """Score composto 0-100 ponderado para QA, Arquitetura e Tool Calling."""
    has_tools = summary.get("tool_probe_count", 0) > 0
    weights = {
        "idiom_score_avg": 25.0,
        "token_f1_avg": 20.0,
        "code_identifier_recall_avg": 15.0,
        "tool_call_valid_rate": 20.0 if has_tools else 0.0,
        "balanced_delimiters_rate": 10.0,
        "non_truncated_rate": 5.0,
        "no_repetition_loop_rate": 5.0,
    }
    total_w = sum(weights.values())
    score = sum(summary.get(k, 0.0) * w for k, w in weights.items()) / (total_w if total_w else 1.0)
    return round(score * 100.0, 2)


def run_dataset_report(dataset_path: Path) -> dict[str, Any]:
    rows = load_jsonl(dataset_path)
    by_group: Counter[str] = Counter()
    token_lens: list[int] = []
    tool_count = 0
    code_count = 0
    for rec in rows:
        stack, profile = detect_stack_and_profile(rec)
        by_group[f"{stack}/{profile}"] += 1
        serialized = json.dumps(rec.get("messages", []), ensure_ascii=False)
        token_lens.append(max(1, len(serialized) // 3))
        if rec.get("tools"):
            tool_count += 1
        assistant_texts = [str(m.get("content", "")) for m in rec.get("messages", []) if m.get("role") == "assistant"]
        if any("```" in t for t in assistant_texts):
            code_count += 1

    report = {
        "dataset": str(dataset_path),
        "total_examples": len(rows),
        "tool_calling_examples": tool_count,
        "tool_calling_ratio": round(tool_count / len(rows), 3) if rows else 0.0,
        "code_block_ratio": round(code_count / len(rows), 3) if rows else 0.0,
        "tokens_p50": int(percentile([float(x) for x in token_lens], 0.50)),
        "tokens_p95": int(percentile([float(x) for x in token_lens], 0.95)),
        "tokens_max": max(token_lens) if token_lens else 0,
        "distribution": dict(sorted(by_group.items())),
    }
    return report


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = Path(args.dataset) if args.dataset else (
        Path("data/processed/val.jsonl")
        if Path("data/processed/val.jsonl").exists() and Path("data/processed/val.jsonl").stat().st_size > 0
        else Path("data/dataset_sample.jsonl")
    )
    rows = load_jsonl(dataset_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    flags = parse_flags(args.flag)
    if os.getenv("OLLAMA_FLASH_ATTENTION") and "OLLAMA_FLASH_ATTENTION" not in flags:
        flags["OLLAMA_FLASH_ATTENTION"] = os.environ["OLLAMA_FLASH_ATTENTION"]
    if os.getenv("OLLAMA_KV_CACHE_TYPE") and "OLLAMA_KV_CACHE_TYPE" not in flags:
        flags["OLLAMA_KV_CACHE_TYPE"] = os.environ["OLLAMA_KV_CACHE_TYPE"]

    f1_scores: list[float] = []
    ident_recalls: list[float] = []
    idiom_scores: list[float] = []
    code_block_flags: list[float] = []
    balanced_flags: list[float] = []
    non_trunc_flags: list[float] = []
    no_loop_flags: list[float] = []
    ttfts: list[float] = []
    latencies: list[float] = []
    tps_list: list[float] = []
    comp_tokens: list[int] = []
    by_group: dict[str, list[dict[str, float]]] = defaultdict(list)
    tool_results: list[dict[str, Any]] = []
    sample_details: list[dict[str, Any]] = []

    for idx, rec in enumerate(rows, start=1):
        messages = rec.get("messages") or []
        if not messages:
            continue
        # Prompt = todas as mensagens antes da ultima resposta assistant
        last_assistant_idx = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
        if last_assistant_idx <= 0:
            continue
        prompt_msgs = messages[:last_assistant_idx]
        ref_msg = messages[last_assistant_idx]
        reference = str(ref_msg.get("content") or "")
        stack, profile = detect_stack_and_profile(rec)

        payload: dict[str, Any] = {
            "model": args.model,
            "messages": prompt_msgs,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        }
        if args.repeat_penalty is not None:
            payload["extra_body"] = {"repeat_penalty": args.repeat_penalty}
        if rec.get("tools"):
            payload["tools"] = rec["tools"]

        if args.mock:
            msg, ttft_ms, total_ms, n_tok = mock_generate(
                reference, args.model, args.temperature, flags, is_tool=False
            )
        else:
            msg, ttft_ms, total_ms, n_tok = call_chat_completion(
                args.base_url,
                args.api_key,
                payload,
                stream=(not args.no_stream and not rec.get("tools")),
            )

        pred = str(msg.get("content") or "")
        finish_reason = str(msg.get("_finish_reason") or "stop")
        f1 = compute_token_f1(pred, reference)
        id_rec = compute_code_identifier_recall(pred, reference)
        idiom = compute_idiom_score(pred, stack, profile)
        ref_has_code = "```" in reference
        blocks = extract_code_blocks(pred)
        has_code_ok = (len(blocks) > 0) if ref_has_code else True
        bal_ok = all(check_balanced_delimiters(body) for _, body in blocks) if blocks else (not ref_has_code)
        non_trunc = finish_reason != "length" and not has_unclosed_code_fence(pred)
        no_loop = not detect_repetition_loop(pred)
        gen_s = max(0.001, (total_ms - ttft_ms) / 1000.0) if total_ms > ttft_ms else max(0.001, total_ms / 1000.0)
        tps = n_tok / gen_s

        f1_scores.append(f1)
        ident_recalls.append(id_rec)
        idiom_scores.append(idiom)
        code_block_flags.append(1.0 if has_code_ok else 0.0)
        balanced_flags.append(1.0 if bal_ok else 0.0)
        non_trunc_flags.append(1.0 if non_trunc else 0.0)
        no_loop_flags.append(1.0 if no_loop else 0.0)
        ttfts.append(ttft_ms)
        latencies.append(total_ms)
        tps_list.append(tps)
        comp_tokens.append(n_tok)

        item_metrics = {
            "f1": f1,
            "id_recall": id_rec,
            "idiom": idiom,
            "balanced": 1.0 if bal_ok else 0.0,
        }
        by_group[f"{stack}/{profile}"].append(item_metrics)
        sample_details.append(
            {
                "index": idx,
                "stack": stack,
                "profile": profile,
                "token_f1": round(f1, 4),
                "code_id_recall": round(id_rec, 4),
                "idiom_score": round(idiom, 4),
                "balanced": bal_ok,
                "non_truncated": non_trunc,
                "no_loop": no_loop,
                "ttft_ms": round(ttft_ms, 1),
                "latency_ms": round(total_ms, 1),
                "tokens_per_sec": round(tps, 2),
            }
        )

    if not args.no_agent_probes:
        for probe in AGENT_PROBES:
            payload = {
                "model": args.model,
                "messages": probe["messages"],
                "tools": probe["tools"],
                "temperature": 0.0,
                "max_tokens": 256,
            }
            if args.mock:
                msg, ttft_ms, total_ms, n_tok = mock_generate(
                    "",
                    args.model,
                    args.temperature,
                    flags,
                    is_tool=True,
                    expected_tool=probe["expected_tool"],
                    required_args=probe["required_args"],
                )
            else:
                msg, ttft_ms, total_ms, n_tok = call_chat_completion(
                    args.base_url, args.api_key, payload, stream=False
                )
            res = evaluate_tool_call_response(msg, probe["expected_tool"], probe["required_args"])
            res["probe_id"] = probe["id"]
            res["language"] = probe["language"]
            res["latency_ms"] = round(total_ms, 1)
            tool_results.append(res)

    def avg(xs: list[float]) -> float:
        return round(statistics.mean(xs), 4) if xs else 0.0

    summary: dict[str, Any] = {
        "examples_evaluated": len(sample_details),
        "token_f1_avg": avg(f1_scores),
        "code_identifier_recall_avg": avg(ident_recalls),
        "idiom_score_avg": avg(idiom_scores),
        "code_block_rate": avg(code_block_flags),
        "balanced_delimiters_rate": avg(balanced_flags),
        "non_truncated_rate": avg(non_trunc_flags),
        "no_repetition_loop_rate": avg(no_loop_flags),
        "tool_probe_count": len(tool_results),
        "tool_call_valid_rate": avg([1.0 if r["valid"] else 0.0 for r in tool_results]),
        "tool_name_match_rate": avg([1.0 if r["name_match"] else 0.0 for r in tool_results]),
        "tool_args_json_valid_rate": avg([1.0 if r["args_valid"] else 0.0 for r in tool_results]),
        "ttft_p50_ms": round(percentile(ttfts, 0.50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 0.95), 1),
        "latency_p50_ms": round(percentile(latencies, 0.50), 1),
        "latency_p95_ms": round(percentile(latencies, 0.95), 1),
        "tokens_per_sec_avg": round(statistics.mean(tps_list), 2) if tps_list else 0.0,
        "tokens_per_sec_p50": round(percentile(tps_list, 0.50), 2),
        "avg_completion_tokens": round(statistics.mean(comp_tokens), 1) if comp_tokens else 0.0,
    }
    summary["overall_quality_score"] = compute_overall_score(summary)

    grouped_summary = {
        grp: {
            "count": len(items),
            "token_f1_avg": round(statistics.mean(x["f1"] for x in items), 4),
            "code_identifier_recall_avg": round(statistics.mean(x["id_recall"] for x in items), 4),
            "idiom_score_avg": round(statistics.mean(x["idiom"] for x in items), 4),
            "balanced_delimiters_rate": round(statistics.mean(x["balanced"] for x in items), 4),
        }
        for grp, items in sorted(by_group.items())
    }

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.model}_t{args.temperature}"
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", run_name)

    result = {
        "run_name": run_name,
        "timestamp": timestamp,
        "mode": "mock" if args.mock else "live",
        "dataset": str(dataset_path),
        "model": args.model,
        "base_url": args.base_url,
        "params": {
            "quant": args.quant,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repeat_penalty": args.repeat_penalty,
            "max_tokens": args.max_tokens,
            "num_ctx": args.num_ctx,
        },
        "feature_flags": flags,
        "summary": summary,
        "by_stack_profile": grouped_summary,
        "tool_probes": tool_results,
        "samples": sample_details,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{timestamp}_{safe_name}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    html_path = out_dir / f"{safe_name}.html"
    html_path.write_text(render_comparison_html([result], result["run_name"]), encoding="utf-8")

    print_eval_scorecard(result, json_path, html_path)
    return result


def ascii_bar(ratio: float, width: int = 20) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = round(clamped * width)
    return "#" * filled + "-" * (width - filled)


def print_eval_scorecard(result: dict[str, Any], json_path: Path, html_path: Path) -> None:
    s = result["summary"]
    print(f"\n=== METRICAS: {result['run_name']} ({result['mode']}) ===")
    print(f"Modelo  : {result['model']} | Quant: {result['params']['quant']} | Temp: {result['params']['temperature']} | Ctx: {result['params']['num_ctx']}")
    print(f"Flags   : {json.dumps(result['feature_flags'], ensure_ascii=False)}")
    print(f"Dataset : {result['dataset']} ({s['examples_evaluated']} exemplos + {s['tool_probe_count']} tool probes)")
    print("-" * 68)
    print(f"SCORE GERAL (0-100)       : {s['overall_quality_score']:6.2f}  [{ascii_bar(s['overall_quality_score']/100)}]")
    print(f"Idiom Score (stack/perfil): {s['idiom_score_avg']*100:6.1f}% [{ascii_bar(s['idiom_score_avg'])}]")
    print(f"Token F1 vs Referencia    : {s['token_f1_avg']*100:6.1f}% [{ascii_bar(s['token_f1_avg'])}]")
    print(f"Code Identifier Recall    : {s['code_identifier_recall_avg']*100:6.1f}% [{ascii_bar(s['code_identifier_recall_avg'])}]")
    print(f"Tool Calling Valido       : {s['tool_call_valid_rate']*100:6.1f}% [{ascii_bar(s['tool_call_valid_rate'])}]")
    print(f"Delimitadores Balanceados : {s['balanced_delimiters_rate']*100:6.1f}% [{ascii_bar(s['balanced_delimiters_rate'])}]")
    print(f"Nao Truncado / Sem Loop   : {s['non_truncated_rate']*100:5.1f}% / {s['no_repetition_loop_rate']*100:5.1f}%")
    print(f"TTFT p50/p95              : {s['ttft_p50_ms']:.0f} ms / {s['ttft_p95_ms']:.0f} ms")
    print(f"Throughput avg/p50        : {s['tokens_per_sec_avg']:.1f} / {s['tokens_per_sec_p50']:.1f} tok/s")
    if result["by_stack_profile"]:
        print("-" * 68)
        print("Por (stack/perfil):")
        for grp, st in result["by_stack_profile"].items():
            print(f"  {grp:<28} n={st['count']:<3} idiom={st['idiom_score_avg']*100:5.1f}% f1={st['token_f1_avg']*100:5.1f}% id_rec={st['code_identifier_recall_avg']*100:5.1f}%")
    print("-" * 68)
    print(f"JSON: {json_path}")
    print(f"HTML: {html_path}")


def _fmt_delta(val: float, base: float, unit: str = "", higher_is_better: bool = True) -> str:
    diff = val - base
    if abs(diff) < 1e-6:
        return f"{val:.1f}{unit} (=)"
    sign = "+" if diff > 0 else ""
    tag = ""
    if (diff > 0 and higher_is_better) or (diff < 0 and not higher_is_better):
        tag = " [melhor]"
    return f"{val:.1f}{unit} ({sign}{diff:.1f}{unit}){tag}"


def compute_diff_keys(runs: list[dict[str, Any]]) -> list[str]:
    """Identifica parametros e feature flags que variaram entre os runs (inclui flags ausentes em um run)."""
    all_keys: set[str] = set()
    dicts: list[dict[str, str]] = []
    for r in runs:
        combined = {**{f"param.{k}": str(v) for k, v in (r.get("params") or {}).items()}}
        combined.update({f"flag.{k}": str(v) for k, v in (r.get("feature_flags") or {}).items()})
        combined["model"] = str(r.get("model", ""))
        all_keys.update(combined.keys())
        dicts.append(combined)

    if len(runs) == 1:
        return sorted(all_keys)
    return sorted(k for k in all_keys if len({d.get(k, "-") for d in dicts}) > 1)


def render_comparison_markdown(runs: list[dict[str, Any]], baseline_name: str) -> str:
    base = next((r for r in runs if r["run_name"] == baseline_name), runs[0])
    bs = base["summary"]
    diff_keys = compute_diff_keys(runs)

    lines = [
        "# Comparacao de Metricas, Parametros e Feature Flags",
        "",
        f"**Baseline:** `{base['run_name']}` | **Runs comparados:** {len(runs)}",
        "",
        "| Run | Modelo | Overall (0-100) | Idiom (%) | Token F1 (%) | ID Recall (%) | Tool Call (%) | TTFT p50 (ms) | tok/s | Config / Flags Alteradas |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in runs:
        s = r["summary"]
        combined = {**{f"param.{k}": str(v) for k, v in (r.get("params") or {}).items()}}
        combined.update({f"flag.{k}": str(v) for k, v in (r.get("feature_flags") or {}).items()})
        combined["model"] = str(r.get("model", ""))
        flag_str = ", ".join(f"{k}={combined.get(k, '-')}" for k in diff_keys) or "identico"
        lines.append(
            f"| `{r['run_name']}` | `{r['model']}` | "
            f"{_fmt_delta(s['overall_quality_score'], bs['overall_quality_score'])} | "
            f"{_fmt_delta(s['idiom_score_avg']*100, bs['idiom_score_avg']*100, '%')} | "
            f"{_fmt_delta(s['token_f1_avg']*100, bs['token_f1_avg']*100, '%')} | "
            f"{_fmt_delta(s['code_identifier_recall_avg']*100, bs['code_identifier_recall_avg']*100, '%')} | "
            f"{_fmt_delta(s['tool_call_valid_rate']*100, bs['tool_call_valid_rate']*100, '%')} | "
            f"{_fmt_delta(s['ttft_p50_ms'], bs['ttft_p50_ms'], 'ms', higher_is_better=False)} | "
            f"{_fmt_delta(s['tokens_per_sec_avg'], bs['tokens_per_sec_avg'])} | "
            f"`{flag_str}` |"
        )

    best_quality = max(runs, key=lambda r: r["summary"]["overall_quality_score"])
    best_tool = max(runs, key=lambda r: r["summary"]["tool_call_valid_rate"])
    best_tps = max(runs, key=lambda r: r["summary"]["tokens_per_sec_avg"])
    best_ttft = min(runs, key=lambda r: r["summary"]["ttft_p50_ms"])

    lines.extend(
        [
            "",
            "## Vencedores por Dimensao",
            f"- **Maior Qualidade Geral:** `{best_quality['run_name']}` ({best_quality['summary']['overall_quality_score']:.2f}/100)",
            f"- **Melhor Tool Calling:** `{best_tool['run_name']}` ({best_tool['summary']['tool_call_valid_rate']*100:.1f}%)",
            f"- **Maior Throughput:** `{best_tps['run_name']}` ({best_tps['summary']['tokens_per_sec_avg']:.1f} tok/s)",
            f"- **Menor TTFT (p50):** `{best_ttft['run_name']}` ({best_ttft['summary']['ttft_p50_ms']:.0f} ms)",
            "",
        ]
    )
    return "\n".join(lines)


def render_comparison_html(runs: list[dict[str, Any]], baseline_name: str) -> str:
    base = next((r for r in runs if r["run_name"] == baseline_name), runs[0])
    bs = base["summary"]
    diff_keys = compute_diff_keys(runs)

    best_q = max(runs, key=lambda r: r["summary"]["overall_quality_score"])
    best_t = max(runs, key=lambda r: r["summary"]["tool_call_valid_rate"])
    best_s = max(runs, key=lambda r: r["summary"]["tokens_per_sec_avg"])
    best_l = min(runs, key=lambda r: r["summary"]["ttft_p50_ms"])

    def bar_row(label: str, val: float, max_val: float, color: str, display: str) -> str:
        pct = 0.0 if max_val <= 0 else min(100.0, (val / max_val) * 100.0)
        return (
            f'<div class="bar-row"><span class="bar-lbl">{html.escape(label)}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            f'<span class="bar-val">{html.escape(display)}</span></div>'
        )

    max_tps = max((r["summary"]["tokens_per_sec_avg"] for r in runs), default=1.0) or 1.0
    q_bars = "".join(
        bar_row(r["run_name"], r["summary"]["overall_quality_score"], 100.0, "#38bdf8", f"{r['summary']['overall_quality_score']:.1f}")
        for r in runs
    )
    tool_bars = "".join(
        bar_row(r["run_name"], r["summary"]["tool_call_valid_rate"] * 100.0, 100.0, "#34d399", f"{r['summary']['tool_call_valid_rate']*100:.1f}%")
        for r in runs
    )
    tps_bars = "".join(
        bar_row(r["run_name"], r["summary"]["tokens_per_sec_avg"], max_tps, "#a78bfa", f"{r['summary']['tokens_per_sec_avg']:.1f} tok/s")
        for r in runs
    )

    table_rows = []
    for r in runs:
        s = r["summary"]
        combined = {**{f"param.{k}": str(v) for k, v in (r.get("params") or {}).items()}}
        combined.update({f"flag.{k}": str(v) for k, v in (r.get("feature_flags") or {}).items()})
        combined["model"] = str(r.get("model", ""))
        pills = " ".join(
            f'<span class="pill">{html.escape(k)}={html.escape(combined.get(k, "-"))}</span>'
            for k in diff_keys
        )
        dq = s["overall_quality_score"] - bs["overall_quality_score"]
        dq_cls = "pos" if dq > 0 else ("neg" if dq < 0 else "neu")
        table_rows.append(
            f"<tr><td><strong>{html.escape(r['run_name'])}</strong><br><small>{html.escape(r['model'])}</small></td>"
            f'<td>{s["overall_quality_score"]:.2f} <span class="{dq_cls}">({dq:+.1f})</span></td>'
            f"<td>{s['idiom_score_avg']*100:.1f}%</td>"
            f"<td>{s['token_f1_avg']*100:.1f}%</td>"
            f"<td>{s['code_identifier_recall_avg']*100:.1f}%</td>"
            f"<td>{s['tool_call_valid_rate']*100:.1f}%</td>"
            f"<td>{s['balanced_delimiters_rate']*100:.1f}%</td>"
            f"<td>{s['ttft_p50_ms']:.0f} ms</td>"
            f"<td>{s['tokens_per_sec_avg']:.1f}</td>"
            f"<td>{pills}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>LLM Metrics & Feature Flag Comparison</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: #94a3b8; margin-bottom: 20px; font-size: 13px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .card .k {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .card .v {{ font-size: 20px; font-weight: 700; margin-top: 6px; color: #38bdf8; }}
  .card .m {{ font-size: 12px; color: #cbd5e1; margin-top: 2px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .panel {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  .panel h2 {{ font-size: 14px; margin: 0 0 12px; color: #f1f5f9; }}
  .bar-row {{ display: grid; grid-template-columns: 150px 1fr 78px; gap: 10px; align-items: center; margin: 8px 0; font-size: 12px; }}
  .bar-lbl {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .bar-track {{ background: #0f172a; border-radius: 6px; height: 12px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; }}
  .bar-val {{ text-align: right; color: #cbd5e1; font-variant-numeric: tabular-nums; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border: 1px solid #334155; border-radius: 10px; overflow: hidden; font-size: 12px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; vertical-align: top; }}
  th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
  small {{ color: #94a3b8; }}
  .pill {{ display: inline-block; background: #0f172a; border: 1px solid #475569; border-radius: 999px; padding: 2px 8px; margin: 2px; font-size: 11px; color: #e2e8f0; }}
  .pos {{ color: #34d399; font-weight: 600; }}
  .neg {{ color: #f87171; font-weight: 600; }}
  .neu {{ color: #94a3b8; }}
</style>
</head>
<body>
  <h1>Comparacao de Metricas, Parametros e Feature Flags</h1>
  <div class="sub">Baseline: <strong>{html.escape(base['run_name'])}</strong> &bull; {len(runs)} run(s) &bull; Atualizado em {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
  <div class="cards">
    <div class="card"><div class="k">Melhor Qualidade Geral</div><div class="v">{best_q['summary']['overall_quality_score']:.1f}/100</div><div class="m">{html.escape(best_q['run_name'])}</div></div>
    <div class="card"><div class="k">Melhor Tool Calling</div><div class="v" style="color:#34d399">{best_t['summary']['tool_call_valid_rate']*100:.1f}%</div><div class="m">{html.escape(best_t['run_name'])}</div></div>
    <div class="card"><div class="k">Maior Throughput</div><div class="v" style="color:#a78bfa">{best_s['summary']['tokens_per_sec_avg']:.1f} tok/s</div><div class="m">{html.escape(best_s['run_name'])}</div></div>
    <div class="card"><div class="k">Menor TTFT (p50)</div><div class="v" style="color:#fbbf24">{best_l['summary']['ttft_p50_ms']:.0f} ms</div><div class="m">{html.escape(best_l['run_name'])}</div></div>
  </div>
  <div class="grid">
    <div class="panel"><h2>Score Geral (0-100)</h2>{q_bars}</div>
    <div class="panel"><h2>Tool Calling Valido (%)</h2>{tool_bars}</div>
    <div class="panel"><h2>Throughput Medio (tok/s)</h2>{tps_bars}</div>
  </div>
  <table>
    <thead>
      <tr><th>Run / Modelo</th><th>Overall</th><th>Idiom</th><th>Token F1</th><th>ID Recall</th><th>Tool Call</th><th>Balanced</th><th>TTFT p50</th><th>tok/s</th><th>Parametros &amp; Feature Flags</th></tr>
    </thead>
    <tbody>{''.join(table_rows)}</tbody>
  </table>
</body>
</html>
"""


def run_compare(args: argparse.Namespace) -> tuple[Path, Path]:
    files: list[Path] = []
    if args.files:
        files = [Path(f) for f in args.files]
    else:
        target_dir = Path(args.dir)
        files = sorted(p for p in target_dir.glob("*.json") if p.name not in ("latest.json", "dataset_report.json"))
    if not files:
        raise SystemExit("Erro: nenhum arquivo JSON de metricas encontrado para comparar.")

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    baseline_name = args.baseline or runs[0]["run_name"]
    if baseline_name.isdigit():
        idx = int(baseline_name)
        if 0 <= idx < len(runs):
            baseline_name = runs[idx]["run_name"]

    md = render_comparison_markdown(runs, baseline_name)
    html_doc = render_comparison_html(runs, baseline_name)

    out_md = Path(args.out_md)
    out_html = Path(args.out_html)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md + "\n", encoding="utf-8")
    out_html.write_text(html_doc, encoding="utf-8")

    print(md)
    print(f"Markdown salvo em: {out_md}")
    print(f"Dashboard HTML   : {out_html}")
    return out_md, out_html


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Metricas de LLM por dataset, parametros e feature flags.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ds = sub.add_parser("dataset", help="Analise offline de distribuicao e cobertura do dataset.")
    p_ds.add_argument("--dataset", default=None, help="Arquivo JSONL (padrao: val.jsonl ou dataset_sample.jsonl).")

    p_ev = sub.add_parser("eval", help="Avalia um modelo em endpoint OpenAI-compatible ou --mock.")
    p_ev.add_argument("--dataset", default=None)
    p_ev.add_argument("--base-url", default="http://localhost:11434/v1")
    p_ev.add_argument("--api-key", default="ollama")
    p_ev.add_argument("--model", default=os.getenv("NEW_MODEL_NAME") or os.getenv("MODEL_NAME") or "qa-arch-coder")
    p_ev.add_argument("--run-name", default=None)
    p_ev.add_argument("--quant", default=os.getenv("QUANT_TYPE", "Q4_K_M"))
    p_ev.add_argument("--temperature", type=float, default=0.2)
    p_ev.add_argument("--top-p", type=float, default=0.9)
    p_ev.add_argument("--repeat-penalty", type=float, default=1.05)
    p_ev.add_argument("--max-tokens", type=int, default=1024)
    p_ev.add_argument("--num-ctx", type=int, default=int(os.getenv("NUM_CTX", "32768")))
    p_ev.add_argument("--limit", type=int, default=0)
    p_ev.add_argument("--flag", action="append", default=[], help="Feature flag KEY=VAL (repetivel).")
    p_ev.add_argument("--no-agent-probes", action="store_true")
    p_ev.add_argument("--no-stream", action="store_true")
    p_ev.add_argument("--out-dir", default="outputs/metrics")
    p_ev.add_argument("--mock", action="store_true", help="Simula respostas offline para testar o pipeline.")

    p_cmp = sub.add_parser("compare", help="Compara 2+ runs JSON e gera Markdown + HTML.")
    p_cmp.add_argument("--files", nargs="+", default=None)
    p_cmp.add_argument("--dir", default="outputs/metrics")
    p_cmp.add_argument("--baseline", default=None)
    p_cmp.add_argument("--out-md", default="outputs/metrics/comparison.md")
    p_cmp.add_argument("--out-html", default="outputs/metrics/comparison.html")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "dataset":
        path = Path(args.dataset) if args.dataset else (
            Path("data/processed/val.jsonl")
            if Path("data/processed/val.jsonl").exists() and Path("data/processed/val.jsonl").stat().st_size > 0
            else Path("data/dataset_sample.jsonl")
        )
        print(json.dumps(run_dataset_report(path), indent=2, ensure_ascii=False))
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "compare":
        run_compare(args)


if __name__ == "__main__":
    main()
