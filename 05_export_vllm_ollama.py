"""
Etapa 5: Merge do Adaptador LoRA, Conversao GGUF (llama.cpp), Modelfile e Upload opcional.

Projetado para rodar no RunPod (Docker linux/amd64) apos o treino QLoRA:
- Faz merge seguro na CPU por padrao (`--merge-device cpu`) evitando OOM de VRAM.
- Gera Modelfile completo com template **Qwen2.5 ChatML + FIM + Tool Calling nativo**
  compativel com OpenCode, Codex CLI, Cline/Roo Code e Continue no MacBook M2 Pro (32 GB).
- Executa automaticamente `convert_hf_to_gguf.py` e `llama-quantize` quando `--export-gguf`
  for informado, podendo limpar o arquivo F16 intermediario (`--cleanup-f16`).
- Suporta envio automatico do `.gguf` + `Modelfile` ao Hugging Face Hub (`--push-to-hub`).

Uso:
    python3 05_export_vllm_ollama.py \
        --base-model Qwen/Qwen2.5-Coder-14B-Instruct \
        --adapter-dir outputs/lora-qa-arch-coder \
        --merged-dir outputs/merged-qa-arch-coder \
        --model-name qa-arch-coder \
        --export-gguf --quant Q4_K_M --cleanup-f16
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"

DEFAULT_SYSTEM_PROMPT = (
    "Voce e um agente especialista em QA e Arquitetura de Software para Dart/Flutter, Java (Spring) e Go (Golang). "
    "Entregue codigo idiomatico, testes cobrindo casos de borda, ADRs objetivos e trade-offs claros."
)

# Template completo Qwen2.5-Coder (ChatML + FIM + Native Tool Calling para Ollama)
QWEN_MODELFILE_TEMPLATE = """FROM ./__GGUF_FILENAME__

TEMPLATE \"\"\"{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
{{- else if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{- else if eq .Role "assistant" }}<|im_start|>assistant
{{- if .Content }}{{ .Content }}
{{- else if .ToolCalls }}<tool_call>
{{- range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}{{- end }}
</tool_call>{{- end }}{{ if not $last }}<|im_end|>
{{- end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{- end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{- end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{- end }}<|im_start|>assistant
{{- end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}\"\"\"

PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.05
PARAMETER num_ctx __NUM_CTX__
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"

SYSTEM \"\"\"__SYSTEM_PROMPT__\"\"\"
"""


def render_modelfile(gguf_filename: str, system_prompt: str, num_ctx: int = 32768) -> str:
    """Renderiza o Modelfile com template Qwen2.5 ChatML + FIM + Tool Calling."""
    return (
        QWEN_MODELFILE_TEMPLATE.replace("__GGUF_FILENAME__", gguf_filename)
        .replace("__NUM_CTX__", str(num_ctx))
        .replace("__SYSTEM_PROMPT__", system_prompt)
    )


def resolve_export_work_dir(
    work_dir_arg: str,
    merged_dir: Path,
    model_name: str,
    export_gguf: bool,
) -> Path:
    """Resolve diretorio temporario de staging para shards BF16 e *-f16.gguf."""
    if not export_gguf or not work_dir_arg or not work_dir_arg.strip():
        return merged_dir
    cleaned = work_dir_arg.strip()
    if cleaned.lower() == "auto":
        merged_dir.mkdir(parents=True, exist_ok=True)
        tmp_free = shutil.disk_usage("/tmp").free
        merged_free = shutil.disk_usage(merged_dir).free
        if tmp_free > merged_free:
            return Path("/tmp") / f"export-{model_name}"
        return merged_dir
    return Path(cleaned)


def build_gguf_commands(
    merged_dir: Path | str,
    model_name: str,
    quant: str = "Q4_K_M",
    llama_cpp_dir: Path | str = "/opt/llama.cpp",
    python_executable: str | None = None,
    work_dir: Path | str | None = None,
) -> tuple[list[str], list[str], Path, Path]:
    """Monta comandos de conversao HF->GGUF F16 e quantizacao com llama-quantize."""
    out_path = Path(merged_dir)
    stage_path = Path(work_dir) if work_dir else out_path
    llama_dir = Path(llama_cpp_dir)
    py_bin = python_executable or sys.executable
    quant_lower = quant.lower()
    f16_path = stage_path / f"{model_name}-f16.gguf"
    quant_path = out_path / f"{model_name}-{quant_lower}.gguf"

    convert_cmd = [
        py_bin,
        str(llama_dir / "convert_hf_to_gguf.py"),
        str(stage_path),
        "--outfile",
        str(f16_path),
        "--outtype",
        "f16",
    ]

    quantize_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quantize_bin.exists():
        alt_bin = llama_dir / "llama-quantize"
        if alt_bin.exists():
            quantize_bin = alt_bin

    quant_cmd = [str(quantize_bin), str(f16_path), str(quant_path), quant.upper()]
    return convert_cmd, quant_cmd, f16_path, quant_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Funde adaptador LoRA, exporta GGUF e prepara Modelfile/vLLM.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Modelo base no Hugging Face.")
    parser.add_argument("--adapter-dir", default="outputs/lora-qa-arch-coder", help="Diretorio do adaptador LoRA.")
    parser.add_argument("--merged-dir", default="outputs/merged-qa-arch-coder", help="Diretorio de saida do modelo fundido.")
    parser.add_argument(
        "--model-name",
        default=os.getenv("NEW_MODEL_NAME") or os.getenv("MODEL_NAME") or "qa-arch-coder",
        help="Nome do modelo exportado (padrao: NEW_MODEL_NAME ou MODEL_NAME do ambiente).",
    )
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="System prompt padrao no Modelfile.")
    parser.add_argument("--num-ctx", type=int, default=32768, help="Contexto padrao gravado no Modelfile.")
    parser.add_argument("--merge-device", choices=("cpu", "auto"), default="cpu", help="Dispositivo do merge (cpu evita OOM de VRAM).")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto", help="Precisao do modelo fundido.")
    parser.add_argument("--export-gguf", action="store_true", help="Executa conversao HF->GGUF e quantizacao automaticamente.")
    parser.add_argument("--quant", default="Q4_K_M", help="Tipo de quantizacao llama.cpp (ex.: Q4_K_M, Q5_K_M, Q6_K, Q8_0).")
    parser.add_argument("--llama-cpp-dir", default=os.getenv("LLAMA_CPP_DIR", "/opt/llama.cpp"), help="Caminho do repositorio/build llama.cpp.")
    parser.add_argument("--cleanup-f16", action="store_true", help="Remove o arquivo *-f16.gguf intermediario apos quantizar.")
    parser.add_argument(
        "--work-dir",
        default="",
        help="Diretorio temporario para salvar shards BF16 e *-f16.gguf durante --export-gguf ('auto' usa /tmp se tiver mais espaco livre).",
    )
    parser.add_argument(
        "--cleanup-merged",
        action="store_true",
        help="Remove os shards .safetensors/.bin fundidos apos convert_hf_to_gguf.py (mantendo apenas o GGUF quantizado e Modelfile em --merged-dir).",
    )
    parser.add_argument("--push-to-hub", default=None, help="Opcional: repo Hugging Face (ex.: usuario/qa-arch-coder-gguf).")
    parser.add_argument("--public-repo", action="store_true", help="Se usado com --push-to-hub, cria repositorio publico (padrao: privado).")
    return parser


def _resolve_dtype(dtype_flag: str, torch_mod: object, merge_device: str) -> object:
    if dtype_flag == "bf16":
        return torch_mod.bfloat16
    if dtype_flag == "fp16":
        return torch_mod.float16
    if merge_device == "cpu":
        return torch_mod.bfloat16
    return torch_mod.bfloat16 if (torch_mod.cuda.is_available() and torch_mod.cuda.is_bf16_supported()) else torch_mod.float16


def _push_artifacts_to_hub(repo_id: str, files: list[Path], private: bool) -> None:
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    for file_path in files:
        if not file_path.exists():
            print(f"[aviso] Arquivo ausente para upload: {file_path}")
            continue
        print(f"Enviando {file_path.name} para huggingface.co/{repo_id}...")
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=file_path.name,
            repo_id=repo_id,
            repo_type="model",
        )
    print(f"Upload concluido em https://huggingface.co/{repo_id}")


def run_export(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.getenv("HF_TOKEN") or None
    merged_path = Path(args.merged_dir)
    merged_path.mkdir(parents=True, exist_ok=True)
    stage_path = resolve_export_work_dir(args.work_dir, merged_path, args.model_name, args.export_gguf)
    stage_path.mkdir(parents=True, exist_ok=True)

    stage_free_gb = shutil.disk_usage(stage_path).free / (1024 ** 3)
    merged_free_gb = shutil.disk_usage(merged_path).free / (1024 ** 3)
    print(f"Espaco livre: stage={stage_path} ({stage_free_gb:.1f} GB) | saida={merged_path} ({merged_free_gb:.1f} GB)")

    dtype = _resolve_dtype(args.dtype, torch, args.merge_device)
    device_map = {"": "cpu"} if args.merge_device == "cpu" else "auto"

    print(f"1/4 Carregando modelo base ({args.base_model}) em {dtype} (device={args.merge_device})...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        token=hf_token,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True, token=hf_token)

    print("2/4 Aplicando merge do adaptador LoRA...")
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = model.merge_and_unload()
    merged.save_pretrained(stage_path, safe_serialization=True)
    tokenizer.save_pretrained(stage_path)

    print("3/4 Gerando Modelfile (Qwen2.5 ChatML + FIM + Tool Calling)...")
    gguf_filename = f"{args.model_name}-{args.quant.lower()}.gguf"
    modelfile_path = merged_path / "Modelfile"
    modelfile_path.write_text(
        render_modelfile(gguf_filename, args.system_prompt, num_ctx=args.num_ctx),
        encoding="utf-8",
    )

    convert_cmd, quant_cmd, f16_path, quant_path = build_gguf_commands(
        merged_path,
        args.model_name,
        quant=args.quant,
        llama_cpp_dir=args.llama_cpp_dir,
        work_dir=stage_path,
    )

    if args.export_gguf:
        print("4/4 Convertendo para GGUF e quantizando via llama.cpp...")
        subprocess.run(convert_cmd, check=True)
        if args.cleanup_merged:
            removed_count = 0
            for pattern in ("*.safetensors", "*.bin"):
                for shard in stage_path.glob(pattern):
                    shard.unlink(missing_ok=True)
                    removed_count += 1
            idx_file = stage_path / "model.safetensors.index.json"
            if idx_file.exists():
                idx_file.unlink(missing_ok=True)
                removed_count += 1
            print(f"Shards fundidos removidos de {stage_path}: {removed_count} arquivo(s).")
        subprocess.run(quant_cmd, check=True)
        if args.cleanup_f16 and f16_path.exists():
            f16_path.unlink()
            print(f"Arquivo intermediario removido: {f16_path}")
        if args.cleanup_merged and stage_path.resolve() != merged_path.resolve():
            shutil.rmtree(stage_path, ignore_errors=True)
            print(f"Diretorio temporario de staging removido: {stage_path}")
        print(f"GGUF quantizado pronto em: {quant_path}")
        if args.push_to_hub:
            _push_artifacts_to_hub(args.push_to_hub, [quant_path, modelfile_path], private=not args.public_repo)
    else:
        print("4/4 Etapa GGUF nao executada (--export-gguf desabilitado).")
        if args.push_to_hub:
            print("[aviso] --push-to-hub requer --export-gguf para enviar o artefato quantizado.")

    print(f"\nModelo fundido salvo em: {merged_path}")
    print("\n--- Opcao A: Servir no RunPod via vLLM (OpenAI-compatible + Tool Calling) ---")
    print(
        f"  vllm serve {merged_path} --host 0.0.0.0 --port 8000 "
        f"--served-model-name {args.model_name} --max-model-len {args.num_ctx} "
        f"--enable-auto-tool-choice --tool-call-parser hermes --api-key sua-chave-interna"
    )
    print("\n--- Opcao B: Converter para GGUF (llama.cpp) e importar no Ollama (MacBook M2 Pro) ---")
    print(f"  {' '.join(convert_cmd)}")
    print(f"  {' '.join(quant_cmd)}")
    print(f"  ./scripts/setup_mac_ollama.sh --gguf {quant_path} --model-name {args.model_name}")


def main() -> None:
    args = build_parser().parse_args()
    run_export(args)


if __name__ == "__main__":
    main()
