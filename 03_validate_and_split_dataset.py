"""
Etapa 3: Validacao, Limpeza, Deduplicacao, Controle de Tokens e Split Estratificado.

Combina os datasets gerados (sample + GitHub + Claude), remove duplicatas por SHA-256,
filtra segredos/credenciais, valida mensagens padrao e trajetorias com tool calling,
descarta exemplos acima do orcamento de tokens (evitando truncamento no meio do codigo),
realiza split estratificado por (stack, perfil) e gera `dataset_report.json`.

Uso:
    python3 03_validate_and_split_dataset.py \
        --inputs data/dataset_sample.jsonl data/github_raw.jsonl data/claude_synthetic.jsonl \
        --out-dir data/processed
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

VALID_ROLES = {"system", "user", "assistant", "tool"}

SECRET_PATTERNS = [
    re.compile(r"sk-[a-zA-Z0-9_-]{20,}"),
    re.compile(r"ghp_[a-zA-Z0-9]{30,}"),
    re.compile(r"github_pat_[a-zA-Z0-9_]{20,}"),
    re.compile(r"hf_[a-zA-Z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"xox[baprs]-[0-9a-zA-Z-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:\s]+:[^@\s]+@"),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def default_token_counter(record: dict[str, Any]) -> int:
    """Estimativa conservadora para codigo (~3 chars/token) quando nao ha tokenizer HF."""
    serialized = json.dumps(
        {"messages": record.get("messages", []), "tools": record.get("tools")},
        ensure_ascii=False,
    )
    return max(1, len(serialized) // 3)


def make_hf_token_counter(model_name: str) -> Callable[[dict[str, Any]], int]:
    """Cria contador de tokens real via HuggingFace AutoTokenizer (import preguicoso)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    def _count(record: dict[str, Any]) -> int:
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
        if record.get("tools"):
            kwargs["tools"] = record["tools"]
        try:
            ids = tokenizer.apply_chat_template(record["messages"], **kwargs)
            return len(ids)
        except Exception:
            text = json.dumps(record["messages"], ensure_ascii=False)
            return len(tokenizer.encode(text))

    return _count


def _extract_full_text(record: dict[str, Any]) -> str:
    parts: list[str] = []
    for msg in record.get("messages", []):
        content = msg.get("content")
        if content is not None:
            parts.append(str(content))
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            parts.append(json.dumps(tool_calls, ensure_ascii=False))
    if record.get("tools"):
        parts.append(json.dumps(record["tools"], ensure_ascii=False))
    return "\n".join(parts)


def validate_record(
    record: Any,
    min_chars: int = 100,
    max_chars: int = 24_000,
    max_tokens: int = 4096,
    token_counter: Callable[[dict[str, Any]], int] | None = None,
) -> tuple[bool, str | None, int]:
    """Valida um registro ChatML/tool-calling e retorna (ok, motivo_rejeicao, tokens)."""
    if not isinstance(record, dict):
        return False, "schema", 0
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False, "schema", 0

    roles: list[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return False, "schema", 0
        role = msg.get("role")
        if role not in VALID_ROLES:
            return False, "schema", 0
        if role == "system" and idx != 0:
            return False, "schema", 0

        content = msg.get("content")
        tool_calls = msg.get("tool_calls")
        has_content = isinstance(content, str) and bool(content.strip())
        has_tool_calls = role == "assistant" and isinstance(tool_calls, list) and len(tool_calls) > 0
        if not (has_content or has_tool_calls):
            return False, "schema", 0
        roles.append(role)

    if "user" not in roles or "assistant" not in roles:
        return False, "schema", 0

    full_text = _extract_full_text(record)
    if not (min_chars <= len(full_text) <= max_chars):
        return False, "length", 0
    if contains_secret(full_text):
        return False, "secret", 0

    counter = token_counter or default_token_counter
    tokens = counter(record)
    if tokens > max_tokens:
        return False, "over_token_budget", tokens

    return True, None, tokens


def is_valid_record(
    record: Any,
    min_chars: int = 100,
    max_chars: int = 24_000,
    max_tokens: int = 4096,
    token_counter: Callable[[dict[str, Any]], int] | None = None,
) -> bool:
    """Wrapper booleano de compatibilidade para validate_record."""
    ok, _, _ = validate_record(
        record,
        min_chars=min_chars,
        max_chars=max_chars,
        max_tokens=max_tokens,
        token_counter=token_counter,
    )
    return ok


def fingerprint(record: dict[str, Any]) -> str:
    payload: dict[str, Any] = {"messages": record["messages"]}
    if record.get("tools"):
        payload["tools"] = record["tools"]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[idx]


def stratified_split(
    items_with_keys: list[tuple[tuple[str, str], dict[str, Any]]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Divide proporcionalmente por (language, profile); datasets <10 vao inteiros para treino."""
    if len(items_with_keys) < 10 or val_ratio <= 0.0:
        rows = [item for _, item in items_with_keys]
        rng = random.Random(seed)
        rng.shuffle(rows)
        return rows, []

    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for key, row in items_with_keys:
        groups[key].append(row)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        bucket = list(groups[key])
        rng.shuffle(bucket)
        if len(bucket) == 1:
            train_rows.extend(bucket)
            continue
        n_val = max(1, round(len(bucket) * val_ratio)) if len(bucket) >= 5 else 0
        if n_val >= len(bucket):
            n_val = len(bucket) - 1
        val_rows.extend(bucket[:n_val])
        train_rows.extend(bucket[n_val:])

    # Garante ao menos 1 exemplo de validacao quando total >= 10
    if not val_rows and len(train_rows) >= 10:
        val_rows.append(train_rows.pop())

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Valida, limpa e divide datasets JSONL.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Arquivos JSONL de entrada.")
    parser.add_argument("--out-dir", default="data/processed", help="Diretorio de saida.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Fracao de validacao.")
    parser.add_argument("--seed", type=int, default=42, help="Semente para split reprodutivel.")
    parser.add_argument("--min-chars", type=int, default=100, help="Tamanho minimo em caracteres.")
    parser.add_argument("--max-chars", type=int, default=24_000, help="Tamanho maximo em caracteres.")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Limite maximo estimado de tokens por exemplo.")
    parser.add_argument("--tokenizer", default=None, help="Opcional: ID HuggingFace para contagem exata de tokens.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    token_counter = make_hf_token_counter(args.tokenizer) if args.tokenizer else default_token_counter

    seen: set[str] = set()
    cleaned_with_keys: list[tuple[tuple[str, str], dict[str, Any]]] = []
    stats: Counter[tuple[str, str]] = Counter()
    rejections: Counter[str] = Counter()
    token_counts: list[int] = []

    for input_file in args.inputs:
        path = Path(input_file)
        if not path.exists():
            print(f"[aviso] Arquivo nao encontrado, ignorando: {path}")
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    rejections["invalid_json"] += 1
                    continue

                ok, reason, tokens = validate_record(
                    record,
                    min_chars=args.min_chars,
                    max_chars=args.max_chars,
                    max_tokens=args.max_tokens,
                    token_counter=token_counter,
                )
                if not ok:
                    rejections[reason or "schema"] += 1
                    continue

                fp = fingerprint(record)
                if fp in seen:
                    rejections["duplicate"] += 1
                    continue
                seen.add(fp)

                meta = record.get("metadata") or {}
                key = (str(meta.get("language", "desconhecida")), str(meta.get("profile", "geral")))
                stats[key] += 1
                token_counts.append(tokens)

                clean_row: dict[str, Any] = {"messages": record["messages"]}
                if record.get("tools"):
                    clean_row["tools"] = record["tools"]
                cleaned_with_keys.append((key, clean_row))

    if not cleaned_with_keys:
        raise SystemExit("Erro: nenhum exemplo valido encontrado.")

    train_rows, val_rows = stratified_split(cleaned_with_keys, args.val_ratio, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    token_stats = {
        "p50": percentile(token_counts, 0.50),
        "p95": percentile(token_counts, 0.95),
        "max": max(token_counts) if token_counts else 0,
        "tokenizer": args.tokenizer or "heuristic_chars_div_3",
    }
    report = {
        "total_valid": len(cleaned_with_keys),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "total_rejected": sum(rejections.values()),
        "rejections": dict(rejections),
        "tokens": token_stats,
        "distribution": {f"{lang} / {prof}": count for (lang, prof), count in sorted(stats.items())},
    }
    (out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Total valido: {report['total_valid']} | Rejeitados/duplicados: {report['total_rejected']}")
    print(f"Treino: {report['train_count']} | Validacao: {report['val_count']}")
    print(f"Tokens ({token_stats['tokenizer']}): p50={token_stats['p50']} | p95={token_stats['p95']} | max={token_stats['max']}")
    if rejections:
        print("Motivos de rejeicao:")
        for reason, count in sorted(rejections.items()):
            print(f"  - {reason}: {count}")
    print("Distribuicao por (stack, perfil):")
    for (lang, prof), count in sorted(stats.items()):
        print(f"  - {lang} / {prof}: {count}")


if __name__ == "__main__":
    main()
