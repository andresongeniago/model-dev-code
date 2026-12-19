"""
Metricas de desempenho para fine-tuning QLoRA (live e standalone).

Pode ser:
1. Importado por `04_finetune_qlora.py` para gravar `training_metrics.txt` e
   `training_metrics.json` automaticamente durante e ao final do treinamento
   (usando `preprocess_logits_for_metrics` com Top-5 indices para evitar OOM de VRAM).
2. Executado de forma independente (standalone):
   - Sem GPU/PyTorch:
       python3 training_metrics.py from-trainer-state --state-file outputs/lora/trainer_state.json
       python3 training_metrics.py from-predictions --input predictions.jsonl --out-txt metrics.txt
   - Com GPU/PyTorch (apos o treino ou em outro Pod):
       python3 training_metrics.py evaluate-model \\
           --base-model Qwen/Qwen2.5-Coder-14B-Instruct \\
           --adapter-dir outputs/lora \\
           --val-file data/processed/val.jsonl \\
           --eval-gen-samples 4
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
IDENT_RE = re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[A-Z][a-zA-Z0-9]+|[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*)\b")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "return", "void", "class",
    "public", "private", "static", "final", "const", "var", "let", "func", "package",
    "import", "true", "false", "null", "nil", "none", "para", "como", "uma", "que",
}

IDIOM_RUBRICS: dict[tuple[str, str], list[str]] = {
    ("dart", "qa"): ["test(", "testWidgets(", "expect(", "pumpWidget", "pump(", "mocktail", "blocTest", "verify("],
    ("java", "qa"): ["@Test", "assertThat", "assertEquals", "Mockito", "@Mock", "Testcontainers", "MockMvc", "verify("],
    ("go", "qa"): ["func Test", "t.Run(", "t.Parallel()", "t.Fatalf", "t.Errorf", "httptest", "[]struct"],
    ("dart", "architecture"): ["ADR", "Domain", "Repository", "UseCase", "BLoC", "Riverpod", "Port", "Adapter", "trade-off"],
    ("java", "architecture"): ["ADR", "Outbox", "Problema", "Solucao", "Trade-off", "Resilience4j", "Port", "Adapter", "idempot"],
    ("go", "architecture"): ["context.Context", "sync.WaitGroup", "select {", "goroutine", "errCh", "graceful", "channel", "ADR"],
}


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _to_list(obj: Any) -> list[Any]:
    """Converte tensores Torch / arrays NumPy / listas Python em lista recursiva."""
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return list(obj)


def _flatten(seq: Any) -> list[Any]:
    if isinstance(seq, (list, tuple)):
        out: list[Any] = []
        for item in seq:
            out.extend(_flatten(item))
        return out
    return [seq]


def _compute_perplexity(loss: float | None) -> float | None:
    if loss is None:
        return None
    return math.exp(min(loss, 20.0))


def _fmt_num(value: float | None, decimals: int = 4, suffix: str = "") -> str:
    if value is None:
        return "n/d"
    return f"{value:.{decimals}f}{suffix}"


def _fmt_pct(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "n/d"
    return f"{value * 100.0:.{decimals}f}%"


def compute_weighted_prf(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    ignore_index: int = -100,
) -> dict[str, float]:
    """Calcula Accuracy, Precision/Recall/F1 ponderados (weighted) e Macro F1.

    Ignora posicoes onde `y_true == ignore_index` (ex.: tokens de prompt/padding).
    """
    true_flat = _flatten(_to_list(y_true))
    pred_flat = _flatten(_to_list(y_pred))
    if len(true_flat) != len(pred_flat):
        raise ValueError(
            f"Tamanhos incompativeis entre y_true ({len(true_flat)}) e y_pred ({len(pred_flat)})."
        )

    tp: dict[Any, int] = defaultdict(int)
    fp: dict[Any, int] = defaultdict(int)
    fn: dict[Any, int] = defaultdict(int)
    support: dict[Any, int] = defaultdict(int)

    total = 0
    correct = 0
    for t_val, p_val in zip(true_flat, pred_flat):
        if t_val == ignore_index:
            continue
        total += 1
        support[t_val] += 1
        if p_val == t_val:
            correct += 1
            tp[t_val] += 1
        else:
            fp[p_val] += 1
            fn[t_val] += 1

    if total == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "macro_f1": 0.0,
            "evaluated_tokens": 0.0,
        }

    weighted_p = 0.0
    weighted_r = 0.0
    weighted_f1 = 0.0
    macro_f1_sum = 0.0
    classes = list(support.keys())

    for cls in classes:
        c_tp = tp[cls]
        c_fp = fp[cls]
        c_fn = fn[cls]
        c_sup = support[cls]

        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        weight = c_sup / total
        weighted_p += prec * weight
        weighted_r += rec * weight
        weighted_f1 += f1 * weight
        macro_f1_sum += f1

    return {
        "accuracy": correct / total,
        "precision": weighted_p,
        "recall": weighted_r,
        "f1_score": weighted_f1,
        "macro_f1": macro_f1_sum / len(classes) if classes else 0.0,
        "evaluated_tokens": float(total),
    }


def _flatten_topk_preds(topk_preds: Any) -> list[list[Any]]:
    """Normaliza `(N, K)` ou `(B, T, K)` em uma lista de `N` listas Top-K."""
    raw = _to_list(topk_preds)
    if not raw:
        return []
    # Caso (B, T, K): primeiro elemento e lista de listas
    if isinstance(raw[0], (list, tuple)) and raw[0] and isinstance(raw[0][0], (list, tuple)):
        out: list[list[Any]] = []
        for batch_item in raw:
            for step_item in batch_item:
                out.append(list(step_item))
        return out
    return [list(item) for item in raw]


def compute_topk_accuracy(
    y_true: Sequence[Any],
    topk_preds: Sequence[Sequence[Any]],
    ignore_index: int = -100,
) -> float:
    """Calcula acuracia Top-K ignorando `ignore_index`."""
    true_flat = _flatten(_to_list(y_true))
    pred_rows = _flatten_topk_preds(topk_preds)
    if len(true_flat) != len(pred_rows):
        raise ValueError(
            f"Tamanhos incompativeis entre y_true ({len(true_flat)}) e topk_preds ({len(pred_rows)})."
        )

    total = 0
    hits = 0
    for t_val, candidates in zip(true_flat, pred_rows):
        if t_val == ignore_index:
            continue
        total += 1
        if t_val in candidates:
            hits += 1
    return (hits / total) if total > 0 else 0.0


def _extract_code_blocks(text: str) -> list[tuple[str, str]]:
    return [(lang.strip().lower(), body) for lang, body in CODE_FENCE_RE.findall(text)]


def _check_balanced_delimiters(code: str) -> bool:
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


def _detect_repetition_loop(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 25]
    if lines and Counter(lines).most_common(1)[0][1] >= 3:
        return True
    tokens = WORD_RE.findall(text.lower())
    if len(tokens) >= 24:
        ngrams = [tuple(tokens[i : i + 6]) for i in range(len(tokens) - 5)]
        if ngrams and Counter(ngrams).most_common(1)[0][1] >= 4:
            return True
    return False


def _detect_stack_and_profile(text: str, language: str = "", profile: str = "") -> tuple[str, str]:
    lang_low = language.lower()
    prof_low = profile.lower()
    low = text.lower()

    if "dart" in lang_low or "flutter" in lang_low:
        stack = "dart"
    elif "java" in lang_low or "spring" in lang_low:
        stack = "java"
    elif "go" in lang_low:
        stack = "go"
    elif "flutter" in low or "dart" in low or "testwidgets" in low:
        stack = "dart"
    elif "spring" in low or "junit" in low or "mockmvc" in low or "outbox" in low:
        stack = "java"
    elif "golang" in low or "table-driven" in low or "context.context" in low or "testing.t" in low:
        stack = "go"
    else:
        stack = "generic"

    if prof_low in ("qa", "architecture", "agent_tool_calling"):
        prof = prof_low
    elif any(k in low for k in ("teste", "test(", "@test", "func test", "junit", "table-driven", "testwidgets")):
        prof = "qa"
    else:
        prof = "architecture"
    return stack, prof


def _compute_idiom_score(prediction: str, stack: str, profile: str) -> float:
    markers = IDIOM_RUBRICS.get((stack, profile))
    if not markers:
        return 0.7 if len(prediction.strip()) >= 80 else 0.3
    low = prediction.lower()
    hits = sum(1 for m in markers if m.lower() in low)
    target = max(2, min(4, len(markers) // 2))
    return min(1.0, hits / target)


def _compute_token_prf(prediction: str, reference: str) -> tuple[float, float, float]:
    pred_toks = [t for t in WORD_RE.findall(prediction.lower()) if t not in STOPWORDS]
    ref_toks = [t for t in WORD_RE.findall(reference.lower()) if t not in STOPWORDS]
    if not pred_toks or not ref_toks:
        return 0.0, 0.0, 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    prec = common / len(pred_toks)
    rec = common / len(ref_toks)
    f1 = 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def _compute_ident_prf(prediction: str, reference: str) -> tuple[float, float, float]:
    ref_blocks = "\n".join(body for _, body in _extract_code_blocks(reference)) or reference
    pred_blocks = "\n".join(body for _, body in _extract_code_blocks(prediction)) or prediction
    ref_idents = {i for i in IDENT_RE.findall(ref_blocks) if len(i) >= 4}
    pred_idents = {i for i in IDENT_RE.findall(pred_blocks) if len(i) >= 4}
    if not ref_idents and not pred_idents:
        return 1.0, 1.0, 1.0
    if not ref_idents or not pred_idents:
        return 0.0, 0.0, 0.0
    overlap = len(ref_idents & pred_idents)
    prec = overlap / len(pred_idents)
    rec = overlap / len(ref_idents)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_generation_metrics(pairs: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Calcula metricas de qualidade de geracao de codigo para pares referencia/predicao.

    Cada item de `pairs` deve conter `prediction` e `reference` (e opcionalmente
    `language` e `profile`).
    """
    gen_p: list[float] = []
    gen_r: list[float] = []
    gen_f1: list[float] = []
    id_p: list[float] = []
    id_r: list[float] = []
    id_f1: list[float] = []
    struct_ok: list[float] = []
    idiom_scores: list[float] = []
    rep_flags: list[float] = []

    for item in pairs:
        pred = str(item.get("prediction", item.get("pred", "")) or "")
        ref = str(item.get("reference", item.get("ref", "")) or "")
        language = str(item.get("language", "") or "")
        profile = str(item.get("profile", "") or "")

        p, r, f1 = _compute_token_prf(pred, ref)
        ip, ir, if1 = _compute_ident_prf(pred, ref)
        gen_p.append(p)
        gen_r.append(r)
        gen_f1.append(f1)
        id_p.append(ip)
        id_r.append(ir)
        id_f1.append(if1)

        # Estrutura: cercas de codigo fechadas e delimitadores balanceados
        unclosed = pred.count("```") % 2 != 0
        blocks = _extract_code_blocks(pred)
        if unclosed:
            struct_ok.append(0.0)
        elif blocks:
            struct_ok.append(1.0 if all(_check_balanced_delimiters(body) for _, body in blocks) else 0.0)
        else:
            struct_ok.append(1.0 if _check_balanced_delimiters(pred) else 0.0)

        stack, prof = _detect_stack_and_profile(ref + "\n" + pred, language=language, profile=profile)
        idiom_scores.append(_compute_idiom_score(pred, stack, prof))
        rep_flags.append(1.0 if _detect_repetition_loop(pred) else 0.0)

    count = len(gen_f1)
    if count == 0:
        return {
            "num_samples": 0.0,
            "gen_precision": 0.0,
            "gen_recall": 0.0,
            "gen_f1": 0.0,
            "code_ident_precision": 0.0,
            "code_ident_recall": 0.0,
            "code_ident_f1": 0.0,
            "code_structure_accuracy": 0.0,
            "idiom_score": 0.0,
            "repetition_rate": 0.0,
        }

    return {
        "num_samples": float(count),
        "gen_precision": statistics.mean(gen_p),
        "gen_recall": statistics.mean(gen_r),
        "gen_f1": statistics.mean(gen_f1),
        "code_ident_precision": statistics.mean(id_p),
        "code_ident_recall": statistics.mean(id_r),
        "code_ident_f1": statistics.mean(id_f1),
        "code_structure_accuracy": statistics.mean(struct_ok),
        "idiom_score": statistics.mean(idiom_scores),
        "repetition_rate": statistics.mean(rep_flags),
    }


def _pick_metric(entry: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in entry:
            val = _safe_float(entry[key])
            if val is not None:
                return val
    return None


def summarize_log_history(log_history: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Consolida o `trainer.state.log_history` em historico estruturado e diagnosticos."""
    by_step: dict[int, dict[str, Any]] = {}
    grad_norms: list[float] = []

    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        raw_step = entry.get("step")
        try:
            step = int(raw_step) if raw_step is not None else len(by_step)
        except (TypeError, ValueError):
            step = len(by_step)

        row = by_step.setdefault(
            step,
            {
                "step": step,
                "epoch": None,
                "train_loss": None,
                "eval_loss": None,
                "perplexity": None,
                "eval_accuracy": None,
                "eval_top5_accuracy": None,
                "eval_precision": None,
                "eval_recall": None,
                "eval_f1": None,
                "eval_macro_f1": None,
                "grad_norm": None,
                "learning_rate": None,
            },
        )

        epoch = _pick_metric(entry, "epoch")
        if epoch is not None:
            row["epoch"] = epoch

        train_loss = _pick_metric(entry, "loss", "train_loss")
        if train_loss is not None:
            row["train_loss"] = train_loss

        eval_loss = _pick_metric(entry, "eval_loss")
        if eval_loss is not None:
            row["eval_loss"] = eval_loss
            row["perplexity"] = _compute_perplexity(eval_loss)

        eval_acc = _pick_metric(entry, "eval_accuracy", "accuracy")
        if eval_acc is not None:
            row["eval_accuracy"] = eval_acc

        eval_top5 = _pick_metric(entry, "eval_top5_accuracy", "top5_accuracy")
        if eval_top5 is not None:
            row["eval_top5_accuracy"] = eval_top5

        eval_prec = _pick_metric(entry, "eval_precision", "precision")
        if eval_prec is not None:
            row["eval_precision"] = eval_prec

        eval_rec = _pick_metric(entry, "eval_recall", "recall")
        if eval_rec is not None:
            row["eval_recall"] = eval_rec

        eval_f1 = _pick_metric(entry, "eval_f1", "eval_f1_score", "f1", "f1_score")
        if eval_f1 is not None:
            row["eval_f1"] = eval_f1

        eval_macro_f1 = _pick_metric(entry, "eval_macro_f1", "macro_f1")
        if eval_macro_f1 is not None:
            row["eval_macro_f1"] = eval_macro_f1

        grad_norm = _pick_metric(entry, "grad_norm")
        if grad_norm is not None:
            row["grad_norm"] = grad_norm
            grad_norms.append(grad_norm)

        lr = _pick_metric(entry, "learning_rate")
        if lr is not None:
            row["learning_rate"] = lr

    history = [by_step[s] for s in sorted(by_step.keys())]

    train_rows = [r for r in history if r["train_loss"] is not None]
    eval_rows = [r for r in history if r["eval_loss"] is not None]
    cls_rows = [
        r for r in history
        if any(r[k] is not None for k in ("eval_accuracy", "eval_precision", "eval_recall", "eval_f1"))
    ]

    best_eval_row = min(eval_rows, key=lambda r: r["eval_loss"]) if eval_rows else None
    final_train_loss = train_rows[-1]["train_loss"] if train_rows else None
    final_eval_loss = eval_rows[-1]["eval_loss"] if eval_rows else None
    final_perplexity = _compute_perplexity(final_eval_loss)
    overfit_gap = (
        (final_eval_loss - final_train_loss)
        if (final_eval_loss is not None and final_train_loss is not None)
        else None
    )

    best_cls_row = None
    if cls_rows:
        best_cls_row = max(
            cls_rows,
            key=lambda r: r["eval_f1"] if r["eval_f1"] is not None else (r["eval_accuracy"] or -1.0),
        )

    max_grad_norm = max(grad_norms) if grad_norms else None
    mean_grad_norm = statistics.mean(grad_norms) if grad_norms else None

    alerts: list[str] = []
    if best_eval_row is not None and final_eval_loss is not None:
        if final_eval_loss > best_eval_row["eval_loss"] * 1.15 and len(eval_rows) >= 2:
            alerts.append(
                f"[AVISO] Possivel overfitting: eval_loss final ({final_eval_loss:.4f}) esta >15% acima do melhor checkpoint "
                f"(step {best_eval_row['step']}: {best_eval_row['eval_loss']:.4f}). Considere usar o melhor checkpoint."
            )
        else:
            alerts.append(
                f"[OK] Curva de eval_loss estavel (melhor step {best_eval_row['step']}: {best_eval_row['eval_loss']:.4f})."
            )
    else:
        alerts.append("[AVISO] Nenhum checkpoint de validacao (eval_loss) encontrado no historico.")

    if overfit_gap is not None:
        if overfit_gap > 0.6:
            alerts.append(
                f"[AVISO] Gap train/eval elevado ({overfit_gap:.4f}): modelo pode estar memorizando o dataset de treino."
            )
        elif overfit_gap < -0.2:
            alerts.append(
                f"[OK] eval_loss menor que train_loss (gap {overfit_gap:.4f}); boa generalizacao ou regularizacao forte."
            )
        else:
            alerts.append(f"[OK] Gap train/eval saudavel ({overfit_gap:.4f}).")

    if final_perplexity is not None:
        if final_perplexity > 10.0:
            alerts.append(
                f"[AVISO] Perplexity alta ({final_perplexity:.2f}): aumente exemplos/epocas ou revise a taxa de aprendizado."
            )
        elif final_perplexity <= 4.0:
            alerts.append(f"[OK] Perplexity excelente ({final_perplexity:.2f}).")
        else:
            alerts.append(f"[OK] Perplexity moderada ({final_perplexity:.2f}).")

    if max_grad_norm is not None:
        if max_grad_norm > 5.0:
            alerts.append(
                f"[AVISO] Gradiente com pico alto (max_grad_norm={max_grad_norm:.2f}): considere reduzir --lr ou ajustar warmup."
            )
        else:
            alerts.append(f"[OK] Gradientes estaveis (max_grad_norm={max_grad_norm:.2f}).")

    if best_cls_row is not None and best_cls_row["eval_f1"] is not None:
        if best_cls_row["eval_f1"] < 0.45:
            alerts.append(
                f"[AVISO] F1-Score de tokens baixo ({best_cls_row['eval_f1'] * 100:.2f}%): revise qualidade do dataset ou aumente rank LoRA."
            )
        else:
            alerts.append(
                f"[OK] F1-Score de tokens consistente ({best_cls_row['eval_f1'] * 100:.2f}% no step {best_cls_row['step']})."
            )

    return {
        "history": history,
        "best_eval_step": best_eval_row["step"] if best_eval_row else None,
        "best_eval_loss": best_eval_row["eval_loss"] if best_eval_row else None,
        "best_perplexity": best_eval_row["perplexity"] if best_eval_row else None,
        "final_train_loss": final_train_loss,
        "final_eval_loss": final_eval_loss,
        "final_perplexity": final_perplexity,
        "overfit_gap": overfit_gap,
        "max_grad_norm": max_grad_norm,
        "mean_grad_norm": mean_grad_norm,
        "eval_accuracy": best_cls_row["eval_accuracy"] if best_cls_row else None,
        "eval_top5_accuracy": best_cls_row["eval_top5_accuracy"] if best_cls_row else None,
        "eval_precision": best_cls_row["eval_precision"] if best_cls_row else None,
        "eval_recall": best_cls_row["eval_recall"] if best_cls_row else None,
        "eval_f1": best_cls_row["eval_f1"] if best_cls_row else None,
        "eval_macro_f1": best_cls_row["eval_macro_f1"] if best_cls_row else None,
        "best_cls_step": best_cls_row["step"] if best_cls_row else None,
        "alerts": alerts,
    }


def preprocess_logits_for_metrics(logits: Any, labels: Any) -> Any:
    """Reduz logits completos (vocab ~152k) para indices Top-5 na GPU.

    Evita estouro de VRAM (OOM) durante a avaliacao do SFTTrainer/Trainer.
    """
    import torch

    if isinstance(logits, tuple):
        logits = logits[0]
    k = min(5, int(logits.shape[-1]))
    return torch.topk(logits, k=k, dim=-1).indices


def compute_eval_metrics(eval_pred: Any) -> dict[str, float]:
    """Computa Accuracy, Top-5 Accuracy, Precision, Recall, F1 e Macro F1 shifted."""
    preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]

    preds_list = _to_list(preds)
    labels_list = _to_list(labels)

    if not preds_list or not labels_list:
        return {
            "accuracy": 0.0,
            "top5_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "macro_f1": 0.0,
        }

    # Shift causal LM: predicao na posicao t preve token em t+1
    shifted_labels = [row[1:] for row in labels_list]
    shifted_preds = [row[:-1] for row in preds_list]

    is_topk = (
        isinstance(shifted_preds[0], (list, tuple))
        and bool(shifted_preds[0])
        and isinstance(shifted_preds[0][0], (list, tuple))
    )

    if is_topk:
        top1_preds = [[step[0] for step in seq] for seq in shifted_preds]
        top5_acc = compute_topk_accuracy(shifted_labels, shifted_preds, ignore_index=-100)
    else:
        top1_preds = shifted_preds
        top5_acc = None

    prf = compute_weighted_prf(shifted_labels, top1_preds, ignore_index=-100)
    result: dict[str, float] = {
        "accuracy": prf["accuracy"],
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1_score"],
        "macro_f1": prf["macro_f1"],
        "evaluated_tokens": prf["evaluated_tokens"],
    }
    if top5_acc is not None:
        result["top5_accuracy"] = top5_acc
    return result


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            records.append(json.loads(raw))
    return records


def _extract_prompt_and_reference(record: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str, str] | None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    last_assistant_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "assistant" and messages[idx].get("content"):
            last_assistant_idx = idx
            break
    if last_assistant_idx is None or last_assistant_idx == 0:
        return None
    prompt_messages = messages[:last_assistant_idx]
    reference = str(messages[last_assistant_idx]["content"])
    meta = record.get("metadata") or {}
    return prompt_messages, reference, str(meta.get("language", "")), str(meta.get("profile", ""))


def evaluate_generation_on_model(
    model: Any,
    tokenizer: Any,
    val_file: str | Path,
    max_samples: int = 4,
    max_new_tokens: int = 512,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Roda geracao greedy em ate `max_samples` exemplos de validacao e pontua qualidade."""
    import torch

    val_path = Path(val_file)
    if not val_path.exists() or max_samples <= 0:
        return compute_generation_metrics([]), []

    records = _load_jsonl(val_path)
    selected: list[tuple[list[dict[str, Any]], str, str, str]] = []
    for rec in records:
        parsed = _extract_prompt_and_reference(rec)
        if parsed is not None:
            selected.append(parsed)
        if len(selected) >= max_samples:
            break

    if not selected:
        return compute_generation_metrics([]), []

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", None)
    model.eval()
    if prev_use_cache is not None:
        model.config.use_cache = True

    device = next(model.parameters()).device
    pairs: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for prompt_messages, reference, language, profile in selected:
                if hasattr(tokenizer, "apply_chat_template"):
                    prompt_text = tokenizer.apply_chat_template(
                        prompt_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                else:
                    prompt_text = "\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in prompt_messages
                    )
                inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048).to(device)
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                gen_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
                prediction = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                pairs.append(
                    {
                        "prediction": prediction,
                        "reference": reference,
                        "language": language,
                        "profile": profile,
                    }
                )
    finally:
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if was_training:
            model.train()

    return compute_generation_metrics(pairs), pairs


def _collect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    except Exception:
        pass
    return info


def build_metrics_report(
    log_history: Sequence[dict[str, Any]],
    generation_metrics: dict[str, float] | None = None,
    metadata: dict[str, Any] | None = None,
    token_metrics_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Monta o dicionario consolidado usado tanto no `.json` quanto no `.txt`."""
    summary = summarize_log_history(log_history)
    if token_metrics_override:
        for src_key, dst_key in (
            ("accuracy", "eval_accuracy"),
            ("top5_accuracy", "eval_top5_accuracy"),
            ("precision", "eval_precision"),
            ("recall", "eval_recall"),
            ("f1_score", "eval_f1"),
            ("macro_f1", "eval_macro_f1"),
        ):
            if src_key in token_metrics_override and token_metrics_override[src_key] is not None:
                summary[dst_key] = token_metrics_override[src_key]

    meta = dict(metadata or {})
    meta.setdefault("generated_at", dt.datetime.now().isoformat(timespec="seconds"))
    return {
        "metadata": meta,
        "summary": summary,
        "generation_metrics": generation_metrics,
    }


def format_metrics_txt(report: dict[str, Any]) -> str:
    """Formata o relatorio legivel `training_metrics.txt` em 5 secoes."""
    meta = report.get("metadata") or {}
    summary = report.get("summary") or {}
    gen = report.get("generation_metrics") or {}
    history = summary.get("history") or []
    alerts = summary.get("alerts") or []

    lines: list[str] = []
    sep = "=" * 78
    sub_sep = "-" * 78

    # 1. Cabecalho
    lines.append(sep)
    lines.append("RELATORIO DE METRICAS DE FINE-TUNING (QLoRA)")
    lines.append(sep)
    lines.append(f"Gerado em      : {meta.get('generated_at', 'n/d')}")
    lines.append(f"Modelo         : {meta.get('model_name', 'n/d')}")
    if meta.get("base_model"):
        lines.append(f"Modelo base    : {meta['base_model']}")
    if meta.get("source"):
        lines.append(f"Origem         : {meta['source']}")
    if meta.get("gpu_name"):
        lines.append(f"GPU            : {meta['gpu_name']}")
    if meta.get("peak_vram_gb") is not None:
        lines.append(f"VRAM pico      : {meta['peak_vram_gb']:.2f} GB")
    if meta.get("runtime_seconds") is not None:
        secs = float(meta["runtime_seconds"])
        lines.append(f"Tempo de treino: {secs / 60.0:.2f} min ({secs:.1f}s)")
    if meta.get("output_dir"):
        lines.append(f"Diretorio saida: {meta['output_dir']}")

    # 2. Resumo das Metricas Principais
    lines.append("")
    lines.append("1. RESUMO DAS METRICAS PRINCIPAIS (TOKEN / TREINO)")
    lines.append(sub_sep)
    lines.append(f"Acuracia (Top-1)      : {_fmt_pct(summary.get('eval_accuracy'))}")
    lines.append(f"Acuracia (Top-5)      : {_fmt_pct(summary.get('eval_top5_accuracy'))}")
    lines.append(f"Precision (Weighted)  : {_fmt_pct(summary.get('eval_precision'))}")
    lines.append(f"Recall (Weighted)     : {_fmt_pct(summary.get('eval_recall'))}")
    lines.append(f"F1-Score (Weighted)   : {_fmt_pct(summary.get('eval_f1'))}")
    lines.append(f"Macro F1-Score        : {_fmt_pct(summary.get('eval_macro_f1'))}")
    if summary.get("best_cls_step") is not None:
        lines.append(f"Melhor step (F1/Acc)  : {summary['best_cls_step']}")
    lines.append(f"Train Loss final      : {_fmt_num(summary.get('final_train_loss'))}")
    lines.append(f"Eval Loss final       : {_fmt_num(summary.get('final_eval_loss'))}")
    lines.append(f"Melhor Eval Loss      : {_fmt_num(summary.get('best_eval_loss'))} (step {summary.get('best_eval_step', 'n/d')})")
    lines.append(f"Perplexity final      : {_fmt_num(summary.get('final_perplexity'), 2)}")
    lines.append(f"Melhor Perplexity     : {_fmt_num(summary.get('best_perplexity'), 2)}")
    lines.append(f"Overfitting Gap       : {_fmt_num(summary.get('overfit_gap'))} (eval_loss - train_loss)")
    lines.append(f"Grad Norm medio / max : {_fmt_num(summary.get('mean_grad_norm'))} / {_fmt_num(summary.get('max_grad_norm'))}")

    # 3. Metricas de Geracao de Codigo
    lines.append("")
    lines.append("2. METRICAS DE GERACAO DE CODIGO (AMOSTRAS DE VALIDACAO)")
    lines.append(sub_sep)
    if gen and (gen.get("num_samples") or 0) > 0:
        lines.append(f"Amostras avaliadas    : {int(gen['num_samples'])}")
        lines.append(f"Precision (tokens)    : {_fmt_pct(gen.get('gen_precision'))}")
        lines.append(f"Recall (tokens)       : {_fmt_pct(gen.get('gen_recall'))}")
        lines.append(f"F1-Score (tokens)     : {_fmt_pct(gen.get('gen_f1'))}")
        lines.append(f"Identificadores Prec. : {_fmt_pct(gen.get('code_ident_precision'))}")
        lines.append(f"Identificadores Rec.  : {_fmt_pct(gen.get('code_ident_recall'))}")
        lines.append(f"Identificadores F1    : {_fmt_pct(gen.get('code_ident_f1'))}")
        lines.append(f"Estrutura/Delimitad.  : {_fmt_pct(gen.get('code_structure_accuracy'))}")
        lines.append(f"Idiom Score           : {_fmt_pct(gen.get('idiom_score'))}")
        lines.append(f"Taxa de Repeticao     : {_fmt_pct(gen.get('repetition_rate'))}")
    else:
        lines.append("Nenhuma avaliacao de geracao executada neste relatorio.")

    # 4. Historico por Checkpoint/Etapa
    lines.append("")
    lines.append("3. HISTORICO POR CHECKPOINT / ETAPA")
    lines.append(sub_sep)
    if history:
        header = (
            f"{'STEP':>6} {'EPOCH':>6} {'TR_LOSS':>8} {'EV_LOSS':>8} {'PPL':>7} "
            f"{'ACC':>7} {'TOP5':>7} {'PREC':>7} {'REC':>7} {'F1':>7} {'GRAD':>7} {'LR':>10}"
        )
        lines.append(header)
        lines.append(sub_sep)
        for row in history:
            epoch_s = _fmt_num(row["epoch"], 2)
            tr_s = _fmt_num(row["train_loss"], 4)
            ev_s = _fmt_num(row["eval_loss"], 4)
            ppl_s = _fmt_num(row["perplexity"], 2)
            acc_s = _fmt_pct(row["eval_accuracy"], 1) if row["eval_accuracy"] is not None else "n/d"
            top5_s = _fmt_pct(row["eval_top5_accuracy"], 1) if row["eval_top5_accuracy"] is not None else "n/d"
            prec_s = _fmt_pct(row["eval_precision"], 1) if row["eval_precision"] is not None else "n/d"
            rec_s = _fmt_pct(row["eval_recall"], 1) if row["eval_recall"] is not None else "n/d"
            f1_s = _fmt_pct(row["eval_f1"], 1) if row["eval_f1"] is not None else "n/d"
            grad_s = _fmt_num(row["grad_norm"], 3)
            lr_s = f"{row['learning_rate']:.2e}" if row["learning_rate"] is not None else "n/d"
            lines.append(
                f"{row['step']:>6} {epoch_s:>6} {tr_s:>8} {ev_s:>8} {ppl_s:>7} "
                f"{acc_s:>7} {top5_s:>7} {prec_s:>7} {rec_s:>7} {f1_s:>7} {grad_s:>7} {lr_s:>10}"
            )
    else:
        lines.append("Sem registros de historico disponiveis.")

    # 5. Diagnostico Automatico
    lines.append("")
    lines.append("4. DIAGNOSTICO AUTOMATICO")
    lines.append(sub_sep)
    if alerts:
        for alert in alerts:
            lines.append(f"- {alert}")
    else:
        lines.append("- Sem alertas gerados.")
    if gen and (gen.get("num_samples") or 0) > 0:
        if (gen.get("repetition_rate") or 0.0) > 0.2:
            lines.append("- [AVISO] Taxa de repeticao na geracao acima de 20%; avalie repeat_penalty ou mais epocas.")
        else:
            lines.append("- [OK] Geracao sem loops relevantes de repeticao.")
        if (gen.get("code_structure_accuracy") or 0.0) < 0.8:
            lines.append("- [AVISO] Blocos de codigo com delimitadores/cercas incompletos; verifique max_new_tokens e stop tokens.")
        else:
            lines.append("- [OK] Estrutura de blocos de codigo saudavel.")

    lines.append(sep)
    return "\n".join(lines) + "\n"


def write_metrics_report(
    report: dict[str, Any],
    txt_paths: Sequence[str | Path],
    json_path: str | Path | None = None,
) -> list[Path]:
    """Grava `training_metrics.txt` em todos os caminhos solicitados e opcionalmente o `.json`."""
    rendered = format_metrics_txt(report)
    written: list[Path] = []
    seen: set[str] = set()
    for raw_path in txt_paths:
        path = Path(raw_path)
        resolved = str(path.resolve()) if path.is_absolute() else str(path)
        if resolved in seen:
            continue
        seen.add(resolved)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
        written.append(path)

    if json_path is not None:
        jpath = Path(json_path)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return written


def create_metrics_callback(
    txt_paths: Sequence[str | Path],
    json_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Cria um `TrainerCallback` que atualiza `.txt` e `.json` em `on_evaluate` e `on_train_end`."""
    from transformers import TrainerCallback

    base_meta = dict(metadata or {})
    start_time = time.monotonic()

    class MetricsReportCallback(TrainerCallback):
        def _flush(self, state: Any, final: bool = False) -> None:
            meta = dict(base_meta)
            meta["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
            meta["runtime_seconds"] = round(time.monotonic() - start_time, 2)
            meta["stage"] = "final" if final else "checkpoint"
            meta.update(_collect_hardware_info())
            history = getattr(state, "log_history", []) or []
            report = build_metrics_report(history, metadata=meta)
            write_metrics_report(report, txt_paths=txt_paths, json_path=json_path)

        def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Any = None, **kwargs: Any) -> None:
            self._flush(state, final=False)

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self._flush(state, final=True)

    return MetricsReportCallback()


def cmd_from_trainer_state(args: argparse.Namespace) -> Path:
    state_path = Path(args.state_file)
    if not state_path.exists():
        raise FileNotFoundError(f"Arquivo trainer_state.json nao encontrado: {state_path}")
    data = json.loads(state_path.read_text(encoding="utf-8"))
    log_history = data.get("log_history") or []

    out_txt = Path(args.out_txt) if args.out_txt else state_path.parent / "training_metrics.txt"
    out_json = Path(args.out_json) if args.out_json else out_txt.with_suffix(".json")

    metadata = {
        "model_name": args.model_name or state_path.parent.name,
        "source": f"trainer_state ({state_path})",
        "output_dir": str(state_path.parent),
    }
    report = build_metrics_report(log_history, metadata=metadata)
    write_metrics_report(report, txt_paths=[out_txt], json_path=out_json)
    print(f"Relatorio salvo em: {out_txt}")
    print(f"Dados JSON salvos em: {out_json}")
    return out_txt


def cmd_from_predictions(args: argparse.Namespace) -> Path:
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo de predicoes nao encontrado: {input_path}")
    records = _load_jsonl(input_path)

    all_true: list[Any] = []
    all_pred: list[Any] = []
    all_topk: list[list[Any]] = []
    has_token_data = False
    has_topk_data = False
    gen_pairs: list[dict[str, Any]] = []

    for rec in records:
        if "y_true" in rec and "y_pred" in rec:
            has_token_data = True
            t_vals = _flatten(rec["y_true"])
            p_vals = _flatten(rec["y_pred"])
            all_true.extend(t_vals)
            all_pred.extend(p_vals)
            if "topk_preds" in rec and rec["topk_preds"] is not None:
                has_topk_data = True
                all_topk.extend(_flatten_topk_preds(rec["topk_preds"]))
        if ("prediction" in rec or "pred" in rec) and ("reference" in rec or "ref" in rec):
            gen_pairs.append(rec)

    token_override: dict[str, float] | None = None
    if has_token_data:
        token_override = compute_weighted_prf(all_true, all_pred, ignore_index=args.ignore_index)
        if has_topk_data and len(all_topk) == len(all_true):
            token_override["top5_accuracy"] = compute_topk_accuracy(
                all_true, all_topk, ignore_index=args.ignore_index
            )

    gen_metrics = compute_generation_metrics(gen_pairs) if gen_pairs else None
    out_txt = Path(args.out_txt) if args.out_txt else input_path.with_name("training_metrics.txt")
    out_json = Path(args.out_json) if args.out_json else out_txt.with_suffix(".json")

    metadata = {
        "model_name": args.model_name or input_path.stem,
        "source": f"predictions ({input_path})",
        "output_dir": str(out_txt.parent),
    }
    report = build_metrics_report(
        [],
        generation_metrics=gen_metrics,
        metadata=metadata,
        token_metrics_override=token_override,
    )
    write_metrics_report(report, txt_paths=[out_txt], json_path=out_json)
    print(f"Relatorio salvo em: {out_txt}")
    print(f"Dados JSON salvos em: {out_json}")
    return out_txt


def cmd_evaluate_model(args: argparse.Namespace) -> Path:
    import os
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hf_token = os.getenv("HF_TOKEN") or None
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        token=hf_token,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    adapter_dir = Path(args.adapter_dir)
    state_file = adapter_dir / "trainer_state.json"
    log_history: list[dict[str, Any]] = []
    if state_file.exists():
        log_history = json.loads(state_file.read_text(encoding="utf-8")).get("log_history") or []

    gen_metrics, _ = evaluate_generation_on_model(
        model,
        tokenizer,
        args.val_file,
        max_samples=args.eval_gen_samples,
        max_new_tokens=args.max_new_tokens,
    )

    out_txt = Path(args.out_txt) if args.out_txt else adapter_dir / "training_metrics.txt"
    out_json = Path(args.out_json) if args.out_json else out_txt.with_suffix(".json")

    metadata = {
        "model_name": args.model_name or adapter_dir.name,
        "base_model": args.base_model,
        "source": f"evaluate-model ({adapter_dir})",
        "output_dir": str(adapter_dir),
    }
    metadata.update(_collect_hardware_info())
    report = build_metrics_report(log_history, generation_metrics=gen_metrics, metadata=metadata)
    write_metrics_report(report, txt_paths=[out_txt], json_path=out_json)
    print(f"Relatorio salvo em: {out_txt}")
    print(f"Dados JSON salvos em: {out_json}")
    return out_txt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculo e relatorio TXT/JSON de metricas de fine-tuning (live e standalone)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_state = sub.add_parser(
        "from-trainer-state",
        help="Gera training_metrics.txt a partir de um trainer_state.json (sem GPU).",
    )
    p_state.add_argument("--state-file", required=True, help="Caminho para trainer_state.json.")
    p_state.add_argument("--out-txt", default="", help="Caminho de saida do relatorio .txt.")
    p_state.add_argument("--out-json", default="", help="Caminho de saida do relatorio .json.")
    p_state.add_argument("--model-name", default="", help="Nome do modelo exibido no cabecalho.")

    p_pred = sub.add_parser(
        "from-predictions",
        help="Calcula Accuracy/Precision/Recall/F1 a partir de predictions.jsonl (sem GPU).",
    )
    p_pred.add_argument("--input", required=True, help="Arquivo JSONL com y_true/y_pred e/ou prediction/reference.")
    p_pred.add_argument("--ignore-index", type=int, default=-100, help="Indice ignorado em y_true.")
    p_pred.add_argument("--out-txt", default="", help="Caminho de saida do relatorio .txt.")
    p_pred.add_argument("--out-json", default="", help="Caminho de saida do relatorio .json.")
    p_pred.add_argument("--model-name", default="", help="Nome do modelo exibido no cabecalho.")

    p_eval = sub.add_parser(
        "evaluate-model",
        help="Avalia adaptador LoRA com GPU sobre val.jsonl e gera training_metrics.txt.",
    )
    p_eval.add_argument("--base-model", required=True, help="Modelo base no Hugging Face.")
    p_eval.add_argument("--adapter-dir", required=True, help="Pasta do adaptador LoRA.")
    p_eval.add_argument("--val-file", required=True, help="Dataset JSONL de validacao.")
    p_eval.add_argument("--eval-gen-samples", type=int, default=4, help="Numero de amostras para geracao.")
    p_eval.add_argument("--max-new-tokens", type=int, default=512, help="Limite de tokens gerados por amostra.")
    p_eval.add_argument("--out-txt", default="", help="Caminho de saida do relatorio .txt.")
    p_eval.add_argument("--out-json", default="", help="Caminho de saida do relatorio .json.")
    p_eval.add_argument("--model-name", default="", help="Nome do modelo exibido no cabecalho.")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "from-trainer-state":
        cmd_from_trainer_state(args)
    elif args.command == "from-predictions":
        cmd_from_predictions(args)
    elif args.command == "evaluate-model":
        cmd_evaluate_model(args)
    else:
        raise ValueError(f"Subcomando desconhecido: {args.command}")


if __name__ == "__main__":
    main()
