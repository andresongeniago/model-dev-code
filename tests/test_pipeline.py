"""Testes unitarios stdlib (sem GPU/torch/anthropic) para o pipeline llm-finetune-kit."""

import argparse
import dataclasses
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_module(filename: str, alias: str):
    path = ROOT / filename
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nao foi possivel carregar {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod01 = load_module("01_extract_github_dataset.py", "extract_github")
mod02 = load_module("02_generate_claude_dataset.py", "generate_claude")
mod03 = load_module("03_validate_and_split_dataset.py", "validate_split")
mod04 = load_module("04_finetune_qlora.py", "finetune_qlora")
mod05 = load_module("05_export_vllm_ollama.py", "export_vllm_ollama")
mod06 = load_module("06_eval_metrics.py", "eval_metrics")


class TestExtractGithub(unittest.TestCase):
    def test_classify_file_ignores_generated_and_false_positives(self):
        dart_cfg = mod01.STACK_CONFIG["Dart"]
        java_cfg = mod01.STACK_CONFIG["Java"]
        go_cfg = mod01.STACK_CONFIG["Go"]

        # Arquivos gerados devem ser ignorados
        self.assertIsNone(mod01.classify_file("lib/features/auth_bloc.g.dart", dart_cfg))
        self.assertIsNone(mod01.classify_file("lib/models/user.freezed.dart", dart_cfg))
        self.assertIsNone(mod01.classify_file("api/v1/user.pb.go", go_cfg))
        self.assertIsNone(mod01.classify_file("internal/gen/repo_gen.go", go_cfg))

        # Falsos positivos de 'port' em Java nao devem virar arquitetura
        self.assertIsNone(mod01.classify_file("src/main/java/com/acme/Report.java", java_cfg))
        self.assertIsNone(mod01.classify_file("src/main/java/com/acme/ExportUtils.java", java_cfg))
        self.assertIsNone(mod01.classify_file("src/main/java/com/acme/SupportHelper.java", java_cfg))

        # Casos validos
        self.assertEqual(mod01.classify_file("src/main/java/com/acme/OrderService.java", java_cfg), "architecture")
        self.assertEqual(mod01.classify_file("src/main/java/com/acme/OrderPort.java", java_cfg), "architecture")
        self.assertEqual(mod01.classify_file("src/test/java/com/acme/OrderServiceTest.java", java_cfg), "qa")
        self.assertEqual(mod01.classify_file("test/auth/auth_cubit_test.dart", dart_cfg), "qa")
        self.assertEqual(mod01.classify_file("internal/service/payment_service.go", go_cfg), "architecture")
        self.assertEqual(mod01.classify_file("internal/service/payment_service_test.go", go_cfg), "qa")

    def test_find_source_for_test_all_languages(self):
        dart_paths = {"lib/auth/login_cubit.dart", "test/auth/login_cubit_test.dart"}
        self.assertEqual(
            mod01.find_source_for_test("test/auth/login_cubit_test.dart", dart_paths, "Dart"),
            "lib/auth/login_cubit.dart",
        )

        java_paths = {
            "src/main/java/com/acme/OrderService.java",
            "src/test/java/com/acme/OrderServiceTest.java",
            "src/test/java/com/acme/OrderServiceIT.java",
        }
        self.assertEqual(
            mod01.find_source_for_test("src/test/java/com/acme/OrderServiceTest.java", java_paths, "Java"),
            "src/main/java/com/acme/OrderService.java",
        )
        self.assertEqual(
            mod01.find_source_for_test("src/test/java/com/acme/OrderServiceIT.java", java_paths, "Java"),
            "src/main/java/com/acme/OrderService.java",
        )

        go_paths = {"internal/money/parser.go", "internal/money/parser_test.go"}
        self.assertEqual(
            mod01.find_source_for_test("internal/money/parser_test.go", go_paths, "Go"),
            "internal/money/parser.go",
        )

    def test_extract_code_outline_and_build_training_example(self):
        go_code = "package money\n\ntype Parser struct {}\nfunc Parse(s string) (int64, error) { return 0, nil }\n"
        outline = mod01.extract_code_outline(go_code, "Go")
        self.assertIn("package money", outline)
        self.assertIn("type Parser struct", outline)
        self.assertIn("func Parse(s string) (int64, error)", outline)

        cfg = mod01.STACK_CONFIG["Go"]
        paired = mod01.build_training_example(
            "Go",
            cfg,
            "qa",
            "acme/money",
            "internal/money/parser_test.go",
            "func TestParse(t *testing.T) {}",
            source_code=go_code,
            source_path="internal/money/parser.go",
        )
        self.assertTrue(paired["metadata"]["paired_source"])
        self.assertIn("internal/money/parser.go", paired["messages"][1]["content"])
        self.assertIn("func Parse(s string)", paired["messages"][1]["content"])

        arch = mod01.build_training_example(
            "Go",
            cfg,
            "architecture",
            "acme/money",
            "internal/money/parser.go",
            go_code,
        )
        self.assertFalse(arch["metadata"]["paired_source"])
        self.assertIn("type Parser struct", arch["messages"][1]["content"])


class TestGenerateClaude(unittest.TestCase):
    def test_parse_qa_arch_tool_use_and_text_fallback(self):
        scenario = mod02.SCENARIOS[0]
        tool_block = types.SimpleNamespace(
            type="tool_use",
            name="emit_qa_arch_example",
            input={"user": "Escreva um teste de widget", "assistant": "```dart\nvoid main() {}\n```"},
        )
        rec = mod02.parse_generation_response([tool_block], scenario, "widget", "claude-test", is_agent=False)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["messages"][1]["role"], "user")
        self.assertEqual(rec["metadata"]["profile"], "qa")

        text_block = types.SimpleNamespace(
            type="text",
            text='```json\n{"user": "Explique ADR", "assistant": "Use Outbox"}\n```',
        )
        rec_fb = mod02.parse_generation_response([text_block], scenario, "adr", "claude-test", is_agent=False)
        self.assertIsNotNone(rec_fb)
        self.assertEqual(rec_fb["messages"][2]["content"], "Use Outbox")

    def test_parse_agent_trajectory_schema(self):
        scenario = mod02.AGENT_SCENARIOS[2]
        block = {
            "type": "tool_use",
            "name": "emit_agent_trajectory",
            "input": {
                "user_request": "Corrija a data race em worker.go",
                "steps": [
                    {
                        "tool_name": "read_file",
                        "arguments": {"path": "internal/worker.go"},
                        "tool_output": "package worker\n// code",
                        "assistant_thought": "Vou inspecionar o arquivo.",
                    },
                    {
                        "tool_name": "apply_patch",
                        "arguments": {"path": "internal/worker.go", "patch": "@@ -1 +1 @@"},
                        "tool_output": "patch applied",
                    },
                ],
                "final_answer": "Corrigido usando sync.Mutex e validado.",
            },
        }
        rec = mod02.parse_generation_response([block], scenario, "race", "claude-test", is_agent=True)
        self.assertIsNotNone(rec)
        self.assertIn("tools", rec)
        self.assertEqual(len(rec["tools"]), 3)
        roles = [m["role"] for m in rec["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"])
        self.assertTrue(rec["messages"][2]["tool_calls"])


class TestValidateAndSplit(unittest.TestCase):
    def test_secret_detection_patterns(self):
        samples = [
            "token=sk-1234567890abcdefghij12345",
            "ghp_" + "a" * 36,
            "github_pat_" + "A1_" * 10,
            "hf_" + "x" * 24,
            "AIza" + "B" * 35,
            "postgres://admin:supersecret@db.internal:5432/app",
            "-----BEGIN RSA PRIVATE KEY-----",
        ]
        for s in samples:
            self.assertTrue(mod03.contains_secret(s), f"Deveria detectar segredo em: {s}")
        self.assertFalse(mod03.contains_secret("func ParseCurrency(input string) (int64, error)"))

    def test_validate_record_tool_calling_and_token_budget(self):
        agent_rec = {
            "tools": mod02.STANDARD_AGENT_TOOLS,
            "messages": [
                {"role": "system", "content": "Voce e um agente."},
                {"role": "user", "content": "Leia o arquivo main.go e rode os testes unitarios com race detector."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "main.go"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "package main\nfunc main() {}"},
                {"role": "assistant", "content": "Arquivo main.go inspecionado com sucesso."},
            ],
        }
        ok, reason, tokens = mod03.validate_record(agent_rec, max_tokens=4096)
        self.assertTrue(ok, f"Deveria aceitar trajetoria valida, motivo={reason}")
        self.assertGreater(tokens, 0)

        ok_over, reason_over, _ = mod03.validate_record(agent_rec, max_tokens=20)
        self.assertFalse(ok_over)
        self.assertEqual(reason_over, "over_token_budget")

        # system fora do indice 0 deve falhar
        bad_sys = {
            "messages": [
                {"role": "user", "content": "a" * 60},
                {"role": "system", "content": "b" * 60},
                {"role": "assistant", "content": "c" * 60},
            ]
        }
        ok_sys, reason_sys, _ = mod03.validate_record(bad_sys)
        self.assertFalse(ok_sys)
        self.assertEqual(reason_sys, "schema")

    def test_stratified_split_and_small_dataset(self):
        small = [(("Go", "qa"), {"messages": [{"role": "user", "content": str(i)}]}) for i in range(4)]
        tr_s, va_s = mod03.stratified_split(small, val_ratio=0.1, seed=42)
        self.assertEqual(len(tr_s), 4)
        self.assertEqual(len(va_s), 0)

        items = []
        for stack in ("Dart/Flutter", "Java/Spring", "Go (Golang)"):
            for i in range(10):
                items.append(((stack, "qa"), {"messages": [{"role": "user", "content": f"{stack}-{i}"}]}))
        tr, va = mod03.stratified_split(items, val_ratio=0.2, seed=42)
        self.assertEqual(len(tr) + len(va), 30)
        self.assertGreaterEqual(len(va), 6)
        # Cada stack deve estar representada no conjunto de validacao
        val_prefixes = {r["messages"][0]["content"].split("-")[0] for r in va}
        self.assertEqual(val_prefixes, {"Dart/Flutter", "Java/Spring", "Go (Golang)"})


class TestFinetuneQlora(unittest.TestCase):
    def test_default_base_model_is_14b(self):
        args = mod04.build_parser().parse_args([])
        self.assertEqual(args.base_model, "Qwen/Qwen2.5-Coder-14B-Instruct")
        self.assertEqual(args.resume_from_checkpoint, "auto")

    def test_find_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint-50").mkdir()
            (root / "checkpoint-150").mkdir()
            (root / "checkpoint-100").mkdir()
            (root / "not-a-checkpoint").mkdir()
            latest = mod04.find_latest_checkpoint(root)
            self.assertEqual(latest, str(root / "checkpoint-150"))

    def test_build_sft_config_kwargs_trl_compat(self):
        args = mod04.build_parser().parse_args(["--save-steps", "40", "--max-seq-len", "2048"])

        @dataclasses.dataclass
        class NewSFTConfig:
            output_dir: str = ""
            num_train_epochs: int = 3
            per_device_train_batch_size: int = 2
            gradient_accumulation_steps: int = 4
            learning_rate: float = 1e-4
            lr_scheduler_type: str = "cosine"
            warmup_ratio: float = 0.05
            logging_steps: int = 10
            save_strategy: str = "steps"
            save_steps: int = 50
            save_total_limit: int = 3
            eval_strategy: str = "no"
            eval_steps: int | None = None
            load_best_model_at_end: bool = False
            metric_for_best_model: str = "eval_loss"
            bf16: bool = True
            fp16: bool = False
            gradient_checkpointing: bool = True
            gradient_checkpointing_kwargs: dict | None = None
            optim: str = "paged_adamw_8bit"
            report_to: str = "none"
            seed: int = 42
            max_length: int = 4096
            neftune_noise_alpha: float | None = None

        @dataclasses.dataclass
        class OldSFTConfig:
            output_dir: str = ""
            evaluation_strategy: str = "no"
            eval_steps: int | None = None
            save_strategy: str = "steps"
            save_steps: int = 50
            max_seq_length: int = 4096

        kw_new = mod04.build_sft_config_kwargs(NewSFTConfig, args, has_val=True, use_bf16=True)
        self.assertEqual(kw_new["max_length"], 2048)
        self.assertNotIn("max_seq_length", kw_new)
        self.assertEqual(kw_new["eval_steps"], 40)
        self.assertEqual(kw_new["save_steps"], 40)
        self.assertTrue(kw_new["load_best_model_at_end"])
        self.assertEqual(kw_new["gradient_checkpointing_kwargs"], {"use_reentrant": False})

        kw_old = mod04.build_sft_config_kwargs(OldSFTConfig, args, has_val=True, use_bf16=False)
        self.assertEqual(kw_old["max_seq_length"], 2048)
        self.assertNotIn("max_length", kw_old)
        self.assertEqual(kw_old["evaluation_strategy"], "steps")


class TestExportVllmOllama(unittest.TestCase):
    def test_render_modelfile_contains_tool_calling_and_stops(self):
        rendered = mod05.render_modelfile("qa-arch-coder-q4_k_m.gguf", "Voce e um agente.", num_ctx=32768)
        self.assertIn("FROM ./qa-arch-coder-q4_k_m.gguf", rendered)
        self.assertIn("<tools>", rendered)
        self.assertIn("<tool_call>", rendered)
        self.assertIn("<tool_response>", rendered)
        self.assertIn("PARAMETER num_ctx 32768", rendered)
        self.assertIn('PARAMETER stop "<|im_end|>"', rendered)
        self.assertIn('PARAMETER stop "<|im_start|>"', rendered)
        self.assertIn("Voce e um agente.", rendered)

    def test_build_gguf_commands(self):
        conv, quant, f16_p, q_p = mod05.build_gguf_commands(
            "outputs/merged",
            "qa-arch-coder",
            quant="Q5_K_M",
            llama_cpp_dir="/opt/llama.cpp",
            python_executable="/usr/bin/python3",
        )
        self.assertEqual(conv[0], "/usr/bin/python3")
        self.assertIn("/opt/llama.cpp/convert_hf_to_gguf.py", conv[1])
        self.assertTrue(str(f16_p).endswith("qa-arch-coder-f16.gguf"))
        self.assertTrue(str(q_p).endswith("qa-arch-coder-q5_k_m.gguf"))
        self.assertEqual(quant[-1], "Q5_K_M")

    def test_default_args_cpu_merge_14b(self):
        args = mod05.build_parser().parse_args([])
        self.assertEqual(args.base_model, "Qwen/Qwen2.5-Coder-14B-Instruct")
        self.assertEqual(args.merge_device, "cpu")
        self.assertEqual(args.num_ctx, 32768)


class TestEvalMetrics(unittest.TestCase):
    def test_quality_helpers(self):
        ref = "```go\npackage money_test\nfunc TestParseCurrency(t *testing.T) {\n\tt.Parallel()\n\tt.Run(\"ok\", func(t *testing.T) { got, err := ParseCurrency(\"1.00\"); if err != nil { t.Fatalf(\"%v\", err) }; _ = got })\n}\n```"
        self.assertAlmostEqual(mod06.compute_token_f1(ref, ref), 1.0, places=3)
        self.assertAlmostEqual(mod06.compute_code_identifier_recall(ref, ref), 1.0, places=3)
        self.assertTrue(mod06.check_balanced_delimiters("func f() { return []int{1, 2}[0] }"))
        self.assertFalse(mod06.check_balanced_delimiters("func f() { if (true) { }"))
        self.assertGreaterEqual(mod06.compute_idiom_score(ref, "go", "qa"), 0.8)

        loop_text = "\n".join(["repeated long line number one here"] * 5)
        self.assertTrue(mod06.detect_repetition_loop(loop_text))
        self.assertFalse(mod06.detect_repetition_loop("clean answer without loops"))

    def test_tool_call_evaluation(self):
        ok_msg = {
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": '{"path": "pubspec.yaml"}'}}
            ]
        }
        res_ok = mod06.evaluate_tool_call_response(ok_msg, "read_file", ["path"])
        self.assertTrue(res_ok["valid"])
        self.assertTrue(res_ok["structured"])

        xml_msg = {"content": '<tool_call>{"name": "read_file", "arguments": {"path": "pubspec.yaml"}}</tool_call>'}
        res_xml = mod06.evaluate_tool_call_response(xml_msg, "read_file", ["path"])
        self.assertTrue(res_xml["valid"])
        self.assertTrue(res_xml["xml_fallback"])

        bad_msg = {"content": "Vou ler o arquivo manualmente."}
        res_bad = mod06.evaluate_tool_call_response(bad_msg, "read_file", ["path"])
        self.assertFalse(res_bad["valid"])

    def test_mock_eval_and_compare_generates_reports(self):
        sample_ds = ROOT / "data" / "dataset_sample.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            args1 = mod06.build_parser().parse_args(
                ["eval", "--dataset", str(sample_ds), "--model", "qa-14b", "--temperature", "0.1", "--flag", "flash_attn=0", "--mock", "--run-name", "run_base", "--out-dir", tmp]
            )
            args2 = mod06.build_parser().parse_args(
                ["eval", "--dataset", str(sample_ds), "--model", "qa-14b", "--temperature", "0.2", "--flag", "flash_attn=1", "--flag", "kv_cache=q8_0", "--mock", "--run-name", "run_fa", "--out-dir", tmp]
            )
            mod06.run_eval(args1)
            mod06.run_eval(args2)

            cmp_args = mod06.build_parser().parse_args(
                ["compare", "--dir", tmp, "--out-md", f"{tmp}/comparison.md", "--out-html", f"{tmp}/comparison.html"]
            )
            out_md, out_html = mod06.run_compare(cmp_args)
            md_text = out_md.read_text(encoding="utf-8")
            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("run_base", md_text)
            self.assertIn("run_fa", md_text)
            self.assertIn("flash_attn=1", md_text)
            self.assertIn("kv_cache=q8_0", html_text)
            self.assertIn("Score Geral", html_text)


if __name__ == "__main__":
    unittest.main()
