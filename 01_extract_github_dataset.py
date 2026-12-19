"""
Etapa 1: Extracao de Dataset de QA e Arquitetura a partir de Repositorios Recentes do GitHub.

Focado especificamente em Dart/Flutter, Java e Go:
- Busca repositorios atualizados recentemente com licenca permissiva (MIT, Apache-2.0, BSD).
- Filtra arquivos gerados automaticamente e evita falsos positivos na classificacao estrutural.
- Faz pareamento automatico entre arquivos de teste (QA) e codigo-fonte correspondente para
  evitar prompts que induzam alucinacao durante o fine-tuning.
- Extrai o contrato/outline (pacote, classes, interfaces, funcoes) para exemplos sem par direto
  e exemplos de Arquitetura.
- Reutiliza requests.Session com backoff exponencial respeitando Retry-After / X-RateLimit-Reset
  e baixa conteudo via raw.githubusercontent.com para economizar cota da API REST.

Uso:
    export GITHUB_TOKEN="seu_token_github"
    python3 01_extract_github_dataset.py --days 120 --min-stars 100 --max-repos-per-lang 8 --output data/github_raw.jsonl
"""

import argparse
import base64
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback opcional
    tqdm = None

GITHUB_API = "https://api.github.com"
GITHUB_RAW = "https://raw.githubusercontent.com"
ALLOWED_LICENSES = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause"}

IGNORED_DIRS = (
    "vendor/",
    "build/",
    "dist/",
    "target/",
    ".dart_tool/",
    "generated/",
    "mocks/",
    ".gradle/",
)

IGNORED_SUFFIXES = (
    ".g.dart",
    ".freezed.dart",
    ".mocks.dart",
    ".pb.go",
    "_gen.go",
    ".generated.java",
)

# Configuracao especifica para as 3 stacks alvo (sufixos e diretorios explicitos)
STACK_CONFIG: dict[str, dict[str, Any]] = {
    "Dart": {
        "display": "Dart/Flutter",
        "extensions": (".dart",),
        "test_markers": ("_test.dart", "/test/", "/integration_test/"),
        "arch_name_suffixes": (
            "_bloc.dart",
            "_cubit.dart",
            "_provider.dart",
            "_repository.dart",
            "_usecase.dart",
            "_service.dart",
            "_controller.dart",
            "_adapter.dart",
        ),
        "arch_dir_markers": ("/domain/", "/usecase/", "/usecases/", "/ports/", "/adapters/", "/bloc/", "/cubit/"),
        "system_qa": "Voce e um engenheiro de QA senior especialista em Dart e Flutter (unit, widget e integration tests).",
        "system_dev": ("Voce e um engenheiro especialista em desenvolvimento de software com foco em Flutter/Dart "
                        "(Clean Architecture, BLoC/Riverpod, modularizacao, gerenciamento de estado, performance e null-safety). "
                        "Escreva codigo limpo, idiomatico, desacoplado e pronto para producao, justificando decisoes tecnicas e trade-offs."
                        ),

        "system_arch": "Voce e um arquiteto de software senior especialista em Flutter/Dart (Clean Architecture, BLoC/Riverpod, modularizacao).",
    },
    "Java": {
        "display": "Java/Spring",
        "extensions": (".java",),
        "test_markers": ("Test.java", "Tests.java", "IT.java", "/src/test/"),
        "arch_name_suffixes": (
            "Service.java",
            "Repository.java",
            "Controller.java",
            "UseCase.java",
            "Adapter.java",
            "Config.java",
            "Port.java",
            "Handler.java",
        ),
        "arch_dir_markers": ("/domain/", "/usecase/", "/usecases/", "/ports/", "/adapters/", "/application/"),
        "system_qa": "Voce e um engenheiro de QA senior especialista em Java (JUnit 5, Mockito, Testcontainers e testes de contrato).",
        "system_dev": ("Voce e um engenheiro especialista em desenvolvimento de software com foco em Flutter/Dart "
                        "(Clean Architecture, BLoC/Riverpod, modularizacao, gerenciamento de estado, performance e null-safety). "
                        "Escreva codigo limpo, idiomatico, desacoplado e pronto para producao, justificando decisoes tecnicas e trade-offs."
                        ),        
        "system_arch": "Voce e um arquiteto de software senior especialista em Java/Spring (arquitetura hexagonal, microsservicos, mensageria e resiliencia).",
    },
    "Go": {
        "display": "Go (Golang)",
        "extensions": (".go",),
        "test_markers": ("_test.go",),
        "arch_name_suffixes": (
            "service.go",
            "repository.go",
            "handler.go",
            "server.go",
            "usecase.go",
            "adapter.go",
            "port.go",
        ),
        "arch_dir_markers": ("/internal/", "/pkg/", "/domain/", "/usecase/", "/usecases/", "/ports/", "/adapters/"),
        "system_qa": "Voce e um engenheiro de QA senior especialista em Go (table-driven tests, httptest, mocks e deteccao de race conditions).",
        "system_dev": ("Voce e um engenheiro especialista em desenvolvimento de software com foco em Flutter/Dart "
                        "(Clean Architecture, BLoC/Riverpod, modularizacao, gerenciamento de estado, performance e null-safety). "
                        "Escreva codigo limpo, idiomatico, desacoplado e pronto para producao, justificando decisoes tecnicas e trade-offs."
                        ),
        "system_arch": "Voce e um arquiteto de software senior especialista em Go (clean layout, concorrencia segura com context/channels, gRPC/REST).",
    },
}

OUTLINE_PATTERNS: dict[str, re.Pattern[str]] = {
    "Dart": re.compile(
        r"^\s*(?:library\s+\S+|(?:abstract\s+|base\s+|final\s+|sealed\s+)?(?:class|mixin|enum|extension)\s+[A-Za-z_]\w*[^\n{]*|"
        r"(?:Future<[^>]+>|Stream<[^>]+>|void|bool|int|double|String|[A-Z]\w*)\s+[a-z_]\w*\s*\([^)]*\))",
        re.MULTILINE,
    ),
    "Java": re.compile(
        r"^\s*(?:package\s+[\w.]+;|"
        r"(?:public|protected|private)?\s*(?:abstract|final|sealed)?\s*(?:class|interface|record|enum)\s+[A-Za-z_]\w*[^\n{]*|"
        r"(?:public|protected)\s+(?:static\s+)?[\w<>,?\[\]\s]+\s+[a-z_]\w*\s*\([^)]*\))",
        re.MULTILINE,
    ),
    "Go": re.compile(
        r"^\s*(?:package\s+\w+|"
        r"type\s+[A-Za-z_]\w*\s+(?:struct|interface)\b[^\n{]*|"
        r"func\s+(?:\([^)]+\)\s*)?[A-Za-z_]\w*\s*\([^)]*\)[^{\n]*)",
        re.MULTILINE,
    ),
}


def github_headers() -> dict[str, str]:
    """Usa GITHUB_TOKEN se disponivel para elevar o limite de 60 para 5.000 req/hora."""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def create_session() -> requests.Session:
    """Cria uma sessao HTTP reutilizavel com headers padrao do GitHub."""
    session = requests.Session()
    session.headers.update(github_headers())
    return session


def github_get(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    max_retries: int = 4,
) -> requests.Response:
    """Executa GET com retries e backoff exponencial respeitando rate-limits do GitHub."""
    backoff = 1.0
    for attempt in range(max_retries):
        resp = session.get(url, params=params, timeout=timeout)
        if resp.status_code < 400:
            return resp

        retryable = resp.status_code in (429, 500, 502, 503, 504)
        rate_limited = resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0"
        if not (retryable or rate_limited) or attempt == max_retries - 1:
            return resp

        wait_seconds = backoff
        retry_after = resp.headers.get("Retry-After")
        reset_at = resp.headers.get("X-RateLimit-Reset")
        if retry_after and retry_after.isdigit():
            wait_seconds = min(float(retry_after), 60.0)
        elif rate_limited and reset_at and reset_at.isdigit():
            delta = float(reset_at) - time.time() + 1.0
            wait_seconds = max(1.0, min(delta, 60.0))

        time.sleep(wait_seconds)
        backoff = min(backoff * 2.0, 30.0)

    return resp  # pragma: no cover


def search_recent_repos(
    session: requests.Session,
    language: str,
    days: int,
    min_stars: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Busca repositorios recentes, ativos e com licenca permissiva."""
    since = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    query = f"language:{language} pushed:>{since} stars:>={min_stars} archived:false"
    params = {"q": query, "sort": "stars", "order": "desc", "per_page": min(limit * 2, 30)}
    resp = github_get(session, f"{GITHUB_API}/search/repositories", params=params)
    resp.raise_for_status()

    selected = []
    for repo in resp.json().get("items", []):
        lic = (repo.get("license") or {}).get("key", "").lower()
        if lic in ALLOWED_LICENSES:
            selected.append(repo)
        if len(selected) >= limit:
            break
    return selected


def classify_file(path: str, cfg: dict[str, Any]) -> str | None:
    """Classifica o arquivo como 'qa' (testes) ou 'architecture' (camadas estruturais)."""
    normalized = path.replace("\\", "/")
    lower_path = normalized.lower()
    padded_lower = f"/{lower_path}" if not lower_path.startswith("/") else lower_path
    basename = normalized.rsplit("/", 1)[-1]
    lower_base = basename.lower()

    if any(ignored in padded_lower for ignored in IGNORED_DIRS):
        return None
    if lower_base.endswith(IGNORED_SUFFIXES):
        return None
    if not lower_base.endswith(tuple(ext.lower() for ext in cfg["extensions"])):
        return None

    if any(marker.lower() in padded_lower for marker in cfg["test_markers"]):
        return "qa"

    name_suffixes = tuple(cfg.get("arch_name_suffixes", ()))
    dir_markers = tuple(d.lower() for d in cfg.get("arch_dir_markers", ()))
    for suffix in name_suffixes:
        if basename.endswith(suffix):
            # Para sufixos iniciados por letra minuscula (ex.: Go 'port.go'), exige inicio ou separador '_' / '-'
            if suffix[:1].isalpha() and suffix[:1].islower():
                prefix = basename[: -len(suffix)]
                if prefix == "" or prefix.endswith(("_", "-")):
                    return "architecture"
            else:
                # Para sufixos PascalCase (ex.: Java 'Port.java') ou com '_' (ex.: Dart '_bloc.dart')
                return "architecture"
    if any(marker in padded_lower for marker in dir_markers):
        return "architecture"

    return None


def find_source_for_test(test_path: str, all_paths: set[str], language: str) -> str | None:
    """Encontra o arquivo de producao correspondente a um arquivo de teste."""
    norm = test_path.replace("\\", "/")

    if language == "Dart":
        if not norm.endswith("_test.dart"):
            return None
        stem_path = norm[: -len("_test.dart")] + ".dart"
        candidates = []
        if norm.startswith("test/"):
            candidates.append("lib/" + stem_path[len("test/") :])
        if "/test/" in norm:
            candidates.append(stem_path.replace("/test/", "/lib/", 1))
        if norm.startswith("integration_test/"):
            candidates.append("lib/" + stem_path[len("integration_test/") :])
        candidates.append(stem_path)
        for cand in candidates:
            if cand in all_paths:
                return cand
        target_name = Path(stem_path).name
        matches = [p for p in all_paths if p.replace("\\", "/").endswith(f"/{target_name}") and "/test/" not in f"/{p}"]
        return matches[0] if len(matches) == 1 else None

    if language == "Java":
        match = re.match(r"^(.*?)([^/]+?)(?:Tests|Test|IT)\.java$", norm)
        if not match:
            return None
        prefix, base_name = match.groups()
        stem = f"{prefix}{base_name}.java"
        candidates = [stem.replace("/src/test/", "/src/main/")]
        if stem.startswith("src/test/"):
            candidates.append("src/main/" + stem[len("src/test/") :])
        for cand in candidates:
            if cand in all_paths:
                return cand
        target_name = f"{base_name}.java"
        matches = [p for p in all_paths if p.replace("\\", "/").endswith(f"/{target_name}") and "/src/test/" not in f"/{p}"]
        return matches[0] if len(matches) == 1 else None

    if language == "Go":
        if not norm.endswith("_test.go"):
            return None
        candidate = norm[: -len("_test.go")] + ".go"
        return candidate if candidate in all_paths else None

    return None


def extract_code_outline(code: str, language: str, max_lines: int = 40) -> str:
    """Extrai pacote e assinaturas principais para fornecer contexto real nos prompts."""
    pattern = OUTLINE_PATTERNS.get(language)
    if not pattern:
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for match in pattern.finditer(code):
        sig = " ".join(match.group(0).strip().split())
        if not sig or sig in seen:
            continue
        seen.add(sig)
        lines.append(sig)
        if len(lines) >= max_lines:
            break
    return "\n".join(lines)


def list_target_files(
    session: requests.Session,
    full_name: str,
    branch: str,
    cfg: dict[str, Any],
    language: str,
    max_per_role: int = 8,
    require_pair: bool = False,
) -> list[tuple[str, str, str | None]]:
    """Lista arquivos relevantes balanceados entre QA e Arquitetura com possivel par fonte."""
    url = f"{GITHUB_API}/repos/{full_name}/git/trees/{branch}?recursive=1"
    resp = github_get(session, url)
    if resp.status_code != 200:
        return []

    blobs = [node for node in resp.json().get("tree", []) if node.get("type") == "blob"]
    all_paths = {node.get("path", "") for node in blobs if node.get("path")}
    sizes = {node.get("path", ""): node.get("size", 0) for node in blobs if node.get("path")}

    counts = {"qa": 0, "architecture": 0}
    results: list[tuple[str, str, str | None]] = []
    for node in blobs:
        size = node.get("size", 0)
        # Ignora arquivos triviais (< 400 bytes) ou gigantes (> 18 KB)
        if not (400 <= size <= 18_000):
            continue
        path = node.get("path", "")
        role = classify_file(path, cfg)
        if not role or counts[role] >= max_per_role:
            continue

        source_path: str | None = None
        if role == "qa":
            candidate = find_source_for_test(path, all_paths, language)
            if candidate and sizes.get(candidate, 0) <= 18_000:
                source_path = candidate
            if require_pair and not source_path:
                continue

        counts[role] += 1
        results.append((path, role, source_path))
        if counts["qa"] >= max_per_role and counts["architecture"] >= max_per_role:
            break
    return results


def fetch_file_content(
    session: requests.Session,
    full_name: str,
    file_path: str,
    branch: str = "main",
) -> str:
    """Baixa conteudo UTF-8 via raw.githubusercontent.com com fallback para Contents API."""
    raw_url = f"{GITHUB_RAW}/{full_name}/{branch}/{file_path}"
    raw_resp = github_get(session, raw_url, max_retries=3)
    if raw_resp.status_code == 200 and raw_resp.text:
        return raw_resp.text

    url = f"{GITHUB_API}/repos/{full_name}/contents/{file_path}"
    resp = github_get(session, url, params={"ref": branch}, max_retries=3)
    if resp.status_code != 200:
        return ""
    encoded = resp.json().get("content", "")
    return base64.b64decode(encoded).decode("utf-8", errors="ignore") if encoded else ""


def build_training_example(
    language: str,
    cfg: dict[str, Any],
    role: str,
    repo_name: str,
    file_path: str,
    code: str,
    source_code: str | None = None,
    source_path: str | None = None,
) -> dict[str, Any]:
    """Formata o codigo real do GitHub em um par instrucao/resposta no padrao ChatML."""
    fname = Path(file_path).name
    lang_tag = language.lower()

    if role == "qa":
        system_prompt = cfg["system_qa"]
        if source_code and source_path:
            user_prompt = (
                f"Dado o codigo-fonte em `{source_path}`:\n\n"
                f"```{lang_tag}\n{source_code.strip()}\n```\n\n"
                f"Escreva uma suite de testes automatizados completa e idiomatica em {cfg['display']} "
                f"(`{fname}`), cobrindo caminho feliz, validacoes e cenarios de borda."
            )
        else:
            outline = extract_code_outline(code, language)
            outline_block = f"\n\nEstrutura esperada dos testes/contratos:\n```{lang_tag}\n{outline}\n```\n" if outline else ""
            user_prompt = (
                f"Escreva uma suite de testes automatizados completa e idiomatica em {cfg['display']} "
                f"para o modulo `{fname}`, cobrindo caminho feliz, validacoes e cenarios de borda."
                f"{outline_block}"
            )
    else:
        system_prompt = cfg["system_arch"]
        outline = extract_code_outline(code, language)
        outline_block = f"\n\nContrato e assinaturas esperadas:\n```{lang_tag}\n{outline}\n```\n" if outline else ""
        user_prompt = (
            f"Implemente a estrutura arquitetural do componente `{fname}` em {cfg['display']} "
            f"seguindo boas praticas de desacoplamento, testabilidade e clareza de responsabilidades."
            f"{outline_block}"
        )

    metadata: dict[str, Any] = {
        "source": "github",
        "language": cfg["display"],
        "profile": role,
        "repo": repo_name,
        "path": file_path,
        "paired_source": bool(source_code and source_path),
    }
    if source_path:
        metadata["source_path"] = source_path

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": f"```{lang_tag}\n{code.strip()}\n```"},
        ],
        "metadata": metadata,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extrai dataset de QA e Arquitetura (Dart/Flutter, Java, Go) do GitHub.")
    parser.add_argument("--days", type=int, default=120, help="Janela de recencia em dias.")
    parser.add_argument("--min-stars", type=int, default=100, help="Estrelas minimas por repositorio.")
    parser.add_argument("--max-repos-per-lang", type=int, default=8, help="Repositorios por linguagem.")
    parser.add_argument("--max-files-per-role", type=int, default=8, help="Arquivos maximos por perfil (qa/architecture) em cada repo.")
    parser.add_argument("--require-pair", action="store_true", help="Para exemplos de QA, exige arquivo fonte pareado.")
    parser.add_argument("--output", default="data/github_raw.jsonl", help="Arquivo JSONL de saida.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    session = create_session()
    total = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for language, cfg in STACK_CONFIG.items():
            repos = search_recent_repos(session, language, args.days, args.min_stars, args.max_repos_per_lang)
            print(f"[{cfg['display']}] {len(repos)} repositorios recentes encontrados.")
            repo_iter = tqdm(repos, desc=cfg["display"], unit="repo") if tqdm else repos
            for repo in repo_iter:
                full_name = repo["full_name"]
                branch = repo.get("default_branch", "main")
                targets = list_target_files(
                    session,
                    full_name,
                    branch,
                    cfg,
                    language,
                    max_per_role=args.max_files_per_role,
                    require_pair=args.require_pair,
                )
                for file_path, role, source_path in targets:
                    code = fetch_file_content(session, full_name, file_path, branch=branch)
                    if not code.strip():
                        continue
                    source_code = (
                        fetch_file_content(session, full_name, source_path, branch=branch)
                        if source_path
                        else None
                    )
                    record = build_training_example(
                        language,
                        cfg,
                        role,
                        full_name,
                        file_path,
                        code,
                        source_code=source_code or None,
                        source_path=source_path,
                    )
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total += 1

    print(f"Extracao concluida: {total} exemplos salvos em {out_path}.")


if __name__ == "__main__":
    main()
