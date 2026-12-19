"""
Etapa 4: Fine-Tuning QLoRA 4-bit em RunPod / VM Linux com GPU NVIDIA CUDA.

Configurado por padrao com `Qwen/Qwen2.5-Coder-14B-Instruct`, ideal para rodar
quantizado (Q4_K_M ~9 GB / Q5_K_M ~10.5 GB) em MacBook M2 Pro 32 GB com contexto
de 32K tokens alongside IDE e agentes (OpenCode, Codex CLI, Cline, AGY).
Modelos 32B continuam suportados via `--base-model Qwen/Qwen2.5-Coder-32B-Instruct`
para uso remoto em RunPod/vLLM.

Recursos incluidos:
- Recuperacao automatica de checkpoint (`--resume-from-checkpoint auto`) para instancias Spot.
- Compatibilidade automatica entre versoes do TRL (`max_length` vs `max_seq_length`).
- `prepare_model_for_kbit_training` com `gradient_checkpointing` nao-reentrante.
- Deteccao automatica de `flash_attention_2` (compute capability >= 8.0) com fallback para `sdpa`.
- Importacao preguicosa de bibliotecas ML para permitir `--help` e testes unitarios sem GPU.

Uso:
    python3 04_finetune_qlora.py \
        --base-model Qwen/Qwen2.5-Coder-14B-Instruct \
        --train-file data/processed/train.jsonl \
        --val-file data/processed/val.jsonl \
        --output-dir outputs/lora-qa-arch-coder
"""

import argparse
import dataclasses
import importlib.util
import inspect
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tuning QLoRA 4-bit em RunPod / VM GPU CUDA.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Modelo base no Hugging Face.")
    parser.add_argument("--train-file", default="data/processed/train.jsonl", help="Dataset JSONL de treino.")
    parser.add_argument("--val-file", default="data/processed/val.jsonl", help="Dataset JSONL de validacao.")
    parser.add_argument("--output-dir", default="outputs/lora-qa-arch-coder", help="Pasta de saida do adaptador LoRA.")
    parser.add_argument("--epochs", type=int, default=3, help="Epocas de treino (2-3 evita overfitting).")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch por GPU (use 1 em GPUs de 24 GB).")
    parser.add_argument("--grad-accum", type=int, default=4, help="Acumulo de gradiente (batch efetivo = batch * accum).")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Taxa de aprendizado calibrada para QLoRA 14B-32B.")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Contexto maximo por exemplo (tokens).")
    parser.add_argument("--lora-r", type=int, default=16, help="Rank LoRA.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="Alpha LoRA.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="Dropout LoRA.")
    parser.add_argument("--save-steps", type=int, default=50, help="Frequencia de salvamento de checkpoints (steps).")
    parser.add_argument("--save-total-limit", type=int, default=3, help="Quantidade maxima de checkpoints mantidos.")
    parser.add_argument(
        "--resume-from-checkpoint",
        default="auto",
        help="Retomada de checkpoint: 'auto', 'none' ou caminho explicito.",
    )
    parser.add_argument("--neftune-noise-alpha", type=float, default=5.0, help="Ruido NEFTune (0 desabilita).")
    parser.add_argument("--packing", action="store_true", help="Ativa sequence packing no SFTTrainer.")
    parser.add_argument(
        "--attn-impl",
        choices=("auto", "flash_attention_2", "sdpa", "eager"),
        default="auto",
        help="Implementacao de atencao.",
    )
    parser.add_argument("--report-to", default="none", help="Logger de metricas (ex.: none, tensorboard, wandb).")
    parser.add_argument(
        "--metrics-txt",
        default="",
        help="Caminho adicional para gravar o relatorio training_metrics.txt (alem de <output-dir>/training_metrics.txt).",
    )
    parser.add_argument(
        "--eval-gen-samples",
        type=int,
        default=4,
        help="Amostras do val.jsonl usadas na avaliacao de geracao pos-treino (0 desabilita).",
    )
    parser.add_argument(
        "--disable-metrics",
        action="store_true",
        help="Desabilita calculo automatico de Acuracia/Precision/Recall/F1 e geracao de training_metrics.txt.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente reprodutivel.")
    return parser


def find_latest_checkpoint(output_dir: Path | str) -> str | None:
    """Encontra o checkpoint-<step> mais recente para retomada segura (ex.: RunPod Spot)."""
    root = Path(output_dir)
    if not root.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    pattern = re.compile(r"^checkpoint-(\d+)$")
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = pattern.match(entry.name)
        if not match:
            continue
        step = int(match.group(1))
        if step > best_step:
            best_step = step
            best_path = entry
    return str(best_path) if best_path is not None else None


def _get_supported_fields(cls: type) -> set[str]:
    """Obtem nomes de campos aceitos pela classe SFTConfig (dataclass ou signature)."""
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    try:
        return set(inspect.signature(cls.__init__).parameters.keys())
    except (TypeError, ValueError):
        return set()


def build_sft_config_kwargs(
    sft_config_cls: type,
    args: argparse.Namespace,
    has_val: bool,
    use_bf16: bool,
) -> dict[str, Any]:
    """Monta kwargs compativeis com diferentes versoes do TRL (`max_length` vs `max_seq_length`)."""
    supported = _get_supported_fields(sft_config_cls)
    kwargs: dict[str, Any] = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "report_to": args.report_to,
        "seed": args.seed,
    }

    if "gradient_checkpointing_kwargs" in supported:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # Avaliacao alinhada com save_steps para load_best_model_at_end funcionar sem erro
    if "eval_strategy" in supported:
        kwargs["eval_strategy"] = "steps" if has_val else "no"
    elif "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = "steps" if has_val else "no"

    if has_val:
        kwargs["eval_steps"] = args.save_steps
        if "load_best_model_at_end" in supported:
            kwargs["load_best_model_at_end"] = True
        if "metric_for_best_model" in supported:
            kwargs["metric_for_best_model"] = "eval_loss"

    # Compatibilidade entre trl>=0.15 (max_length) e trl 0.12-0.14 (max_seq_length)
    if "max_length" in supported:
        kwargs["max_length"] = args.max_seq_len
    elif "max_seq_length" in supported:
        kwargs["max_seq_length"] = args.max_seq_len

    if args.packing and "packing" in supported:
        kwargs["packing"] = True
    if args.neftune_noise_alpha > 0 and "neftune_noise_alpha" in supported:
        kwargs["neftune_noise_alpha"] = args.neftune_noise_alpha

    return {k: v for k, v in kwargs.items() if not supported or k in supported}


def resolve_attention_impl(requested: str, torch_mod: Any) -> str:
    """Seleciona flash_attention_2 quando disponivel em GPUs Ampere+; caso contrario sdpa."""
    if requested != "auto":
        return requested
    if (
        torch_mod.cuda.is_available()
        and importlib.util.find_spec("flash_attn") is not None
        and torch_mod.cuda.get_device_capability()[0] >= 8
    ):
        return "flash_attention_2"
    return "sdpa"


def resolve_resume_checkpoint(setting: str, output_dir: str) -> str | None:
    """Interpreta `--resume-from-checkpoint` ('auto', 'none' ou path)."""
    lowered = setting.strip().lower()
    if lowered in ("", "none", "false", "no"):
        return None
    if lowered == "auto":
        return find_latest_checkpoint(output_dir)
    return setting


def run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    hf_token = os.getenv("HF_TOKEN") or None
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    attn_impl = resolve_attention_impl(args.attn_impl, torch)
    print(f"Usando compute_dtype={compute_dtype} | attn_implementation={attn_impl}")

    # 1. Quantizacao 4-bit NF4 com dupla quantizacao para reduzir VRAM em ~70%
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    # 2. Carrega tokenizer e modelo base
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        print("[aviso] pad_token_id == eos_token_id; considere validar paradas de geracao no modelo final.")

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=attn_impl,
        token=hf_token,
    )
    model.config.use_cache = False  # Obrigatorio ao usar gradient_checkpointing
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # 3. Adaptador LoRA aplicado em todas as projecoes lineares (atencao + MLP)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 4. Carrega splits JSONL no padrao {"messages": [...], "tools": [...]?}
    data_files = {"train": args.train_file}
    has_val = Path(args.val_file).exists() and Path(args.val_file).stat().st_size > 0
    if has_val:
        data_files["validation"] = args.val_file
    dataset = load_dataset("json", data_files=data_files)

    # 5. Configuracao de treinamento compativel com versoes do TRL
    sft_kwargs = build_sft_config_kwargs(SFTConfig, args, has_val=has_val, use_bf16=use_bf16)
    training_args = SFTConfig(**sft_kwargs)

    # 5.1 Metricas ao vivo em TXT/JSON (VRAM-safe via Top-5 indices em preprocess_logits_for_metrics)
    metrics_mod = None
    txt_paths: list[Path] = []
    json_path: Path | None = None
    metrics_meta: dict[str, Any] = {}
    trainer_kwargs: dict[str, Any] = {}
    if not args.disable_metrics:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import training_metrics as metrics_mod  # type: ignore[no-redef]

        out_dir = Path(args.output_dir)
        txt_paths = [out_dir / "training_metrics.txt"]
        if args.metrics_txt:
            txt_paths.append(Path(args.metrics_txt))
        json_path = out_dir / "training_metrics.json"
        metrics_meta = {
            "model_name": out_dir.name,
            "base_model": args.base_model,
            "source": "04_finetune_qlora.py (live)",
            "output_dir": str(out_dir),
        }
        callback = metrics_mod.create_metrics_callback(
            txt_paths=txt_paths,
            json_path=json_path,
            metadata=metrics_meta,
        )
        trainer_kwargs["callbacks"] = [callback]
        if has_val:
            trainer_kwargs["compute_metrics"] = metrics_mod.compute_eval_metrics
            trainer_kwargs["preprocess_logits_for_metrics"] = metrics_mod.preprocess_logits_for_metrics

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if has_val else None,
        peft_config=peft_config,
        processing_class=tokenizer,
        **trainer_kwargs,
    )

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    if resume_ckpt:
        print(f"Retomando treino a partir de checkpoint: {resume_ckpt}")

    train_start = time.monotonic()
    print(f"Iniciando fine-tuning QLoRA ({args.base_model})...")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    train_elapsed = round(time.monotonic() - train_start, 2)

    # 6. Salva o adaptador LoRA + tokenizer (leve para versionar ou baixar do RunPod)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Treino finalizado! Adaptador salvo em: {args.output_dir}")

    # 7. Avaliacao pos-treino de geracao e relatorio final consolidado (seguro contra erros)
    if metrics_mod is not None and json_path is not None:
        gen_metrics = None
        if has_val and args.eval_gen_samples > 0:
            try:
                print(
                    f"Executando avaliacao de geracao em ate {args.eval_gen_samples} amostra(s) de validacao..."
                )
                gen_metrics, _ = metrics_mod.evaluate_generation_on_model(
                    trainer.model,
                    tokenizer,
                    args.val_file,
                    max_samples=args.eval_gen_samples,
                )
            except Exception as exc:
                print(
                    f"[aviso] Avaliacao de geracao pos-treino falhou ({exc}); adaptador LoRA ja esta salvo."
                )

        try:
            final_meta = dict(metrics_meta)
            final_meta["runtime_seconds"] = train_elapsed
            final_meta["stage"] = "final"
            if torch.cuda.is_available():
                final_meta["gpu_name"] = torch.cuda.get_device_name(0)
                final_meta["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            report = metrics_mod.build_metrics_report(
                getattr(trainer.state, "log_history", []) or [],
                generation_metrics=gen_metrics,
                metadata=final_meta,
            )
            written = metrics_mod.write_metrics_report(report, txt_paths=txt_paths, json_path=json_path)
            for p in written:
                print(f"Relatorio de metricas salvo em: {p}")
            print(f"Metricas JSON salvas em: {json_path}")
        except Exception as exc:
            print(f"[aviso] Falha ao gravar relatorio final de metricas ({exc}); adaptador LoRA ja esta salvo.")


def main() -> None:
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
