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
mod_tm = load_module("training_metrics.py", "training_metrics")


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
        self.assertEqual(args.work_dir, "")
        self.assertFalse(args.cleanup_merged)

        args_custom = mod05.build_parser().parse_args(["--work-dir", "auto", "--cleanup-merged"])
        self.assertEqual(args_custom.work_dir, "auto")
        self.assertTrue(args_custom.cleanup_merged)

    def test_build_gguf_commands_with_work_dir(self):
        conv, quant, f16_p, q_p = mod05.build_gguf_commands(
            "outputs/merged",
            "qa-arch-coder",
            quant="Q4_K_M",
            llama_cpp_dir="/opt/llama.cpp",
            python_executable="/usr/bin/python3",
            work_dir="/tmp/stage",
        )
        self.assertEqual(conv[2], "/tmp/stage")
        self.assertEqual(f16_p, Path("/tmp/stage/qa-arch-coder-f16.gguf"))
        self.assertEqual(q_p, Path("outputs/merged/qa-arch-coder-q4_k_m.gguf"))
        self.assertEqual(quant[1], "/tmp/stage/qa-arch-coder-f16.gguf")
        self.assertEqual(quant[2], "outputs/merged/qa-arch-coder-q4_k_m.gguf")

    def test_resolve_export_work_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            merged_dir = Path(tmp) / "merged"
            self.assertEqual(
                mod05.resolve_export_work_dir("auto", merged_dir, "demo", export_gguf=False),
                merged_dir,
            )
            self.assertEqual(
                mod05.resolve_export_work_dir("", merged_dir, "demo", export_gguf=True),
                merged_dir,
            )
            self.assertEqual(
                mod05.resolve_export_work_dir("/custom/stage", merged_dir, "demo", export_gguf=True),
                Path("/custom/stage"),
            )
            auto_dir = mod05.resolve_export_work_dir("auto", merged_dir, "demo", export_gguf=True)
            self.assertIn(auto_dir, (merged_dir, Path("/tmp/export-demo")))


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


class TestTrainingMetrics(unittest.TestCase):
    def test_compute_weighted_prf_exact_ignoring_mask(self):
        # Ignora -100; posicoes validas:
        # true = [1, 1, 2, 2], pred = [1, 2, 2, 2]
        # Classe 1: TP=1, FP=0, FN=1, sup=2 -> P=1.0, R=0.5, F1=2/3
        # Classe 2: TP=2, FP=1, FN=0, sup=2 -> P=2/3, R=1.0, F1=0.8
        # Acc = 3/4 = 0.75
        # Weighted P = (1.0 + 2/3)/2 = 5/6
        # Weighted R = (0.5 + 1.0)/2 = 0.75
        # Weighted F1 = (2/3 + 0.8)/2 = 11/15
        y_true = [-100, 1, 1, -100, 2, 2]
        y_pred = [99, 1, 2, 88, 2, 2]
        res = mod_tm.compute_weighted_prf(y_true, y_pred, ignore_index=-100)
        self.assertEqual(res["evaluated_tokens"], 4.0)
        self.assertAlmostEqual(res["accuracy"], 0.75, places=6)
        self.assertAlmostEqual(res["precision"], 5.0 / 6.0, places=6)
        self.assertAlmostEqual(res["recall"], 0.75, places=6)
        self.assertAlmostEqual(res["f1_score"], 11.0 / 15.0, places=6)
        self.assertAlmostEqual(res["macro_f1"], 11.0 / 15.0, places=6)

    def test_compute_topk_accuracy(self):
        y_true = [-100, 10, 20, 30]
        topk = [[1, 2], [9, 10], [20, 5], [1, 2]]
        # Validos: 10 (hit), 20 (hit), 30 (miss) -> 2/3
        self.assertAlmostEqual(mod_tm.compute_topk_accuracy(y_true, topk, ignore_index=-100), 2.0 / 3.0, places=6)

        # Tambem aceita 3D (B, T, K)
        y_true_3d = [[-100, 10], [20, 30]]
        topk_3d = [[[1, 2], [9, 10]], [[20, 5], [1, 2]]]
        self.assertAlmostEqual(mod_tm.compute_topk_accuracy(y_true_3d, topk_3d, ignore_index=-100), 2.0 / 3.0, places=6)

    def test_compute_generation_metrics(self):
        ref = "```go\nfunc TestSum(t *testing.T) {\n\tt.Parallel()\n\tt.Run(\"ok\", func(t *testing.T) {})\n}\n```"
        pairs = [
            {"prediction": ref, "reference": ref, "language": "Go", "profile": "qa"},
            {
                "prediction": "```go\nfunc TestSum(t *testing.T) {\n",
                "reference": ref,
                "language": "Go",
                "profile": "qa",
            },
        ]
        res = mod_tm.compute_generation_metrics(pairs)
        self.assertEqual(res["num_samples"], 2.0)
        self.assertGreater(res["gen_f1"], 0.5)
        self.assertGreater(res["code_ident_f1"], 0.5)
        self.assertAlmostEqual(res["code_structure_accuracy"], 0.5, places=6)
        self.assertEqual(res["repetition_rate"], 0.0)

    def test_from_trainer_state_and_from_predictions_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state_file = tmp_path / "trainer_state.json"
            state_data = {
                "log_history": [
                    {"step": 10, "epoch": 0.5, "loss": 1.4, "grad_norm": 1.2, "learning_rate": 1.5e-4},
                    {
                        "step": 20,
                        "epoch": 1.0,
                        "eval_loss": 1.1,
                        "eval_accuracy": 0.72,
                        "eval_top5_accuracy": 0.91,
                        "eval_precision": 0.70,
                        "eval_recall": 0.72,
                        "eval_f1": 0.71,
                        "eval_macro_f1": 0.65,
                    },
                ]
            }
            state_file.write_text(json.dumps(state_data), encoding="utf-8")

            out_txt = tmp_path / "training_metrics.txt"
            out_json = tmp_path / "training_metrics.json"
            args_state = mod_tm.build_parser().parse_args(
                [
                    "from-trainer-state",
                    "--state-file", str(state_file),
                    "--out-txt", str(out_txt),
                    "--out-json", str(out_json),
                    "--model-name", "salah-gen-dev-14b",
                ]
            )
            mod_tm.cmd_from_trainer_state(args_state)

            txt = out_txt.read_text(encoding="utf-8")
            jdata = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("Acuracia", txt)
            self.assertIn("Precision", txt)
            self.assertIn("Recall", txt)
            self.assertIn("F1-Score", txt)
            self.assertIn("Perplexity", txt)
            self.assertIn("DIAGNOSTICO AUTOMATICO", txt)
            self.assertIn("[OK]", txt)
            self.assertAlmostEqual(jdata["summary"]["eval_f1"], 0.71, places=4)

            pred_file = tmp_path / "predictions.jsonl"
            pred_rows = [
                {
                    "y_true": [-100, 1, 2, 2],
                    "y_pred": [0, 1, 2, 1],
                    "topk_preds": [[0, 1], [1, 2], [2, 3], [1, 2]],
                    "prediction": "```java\n@Test void ok() { assertEquals(1, 1); }\n```",
                    "reference": "```java\n@Test void ok() { assertEquals(1, 1); }\n```",
                    "language": "Java",
                    "profile": "qa",
                }
            ]
            pred_file.write_text("\n".join(json.dumps(r) for r in pred_rows) + "\n", encoding="utf-8")
            pred_txt = tmp_path / "pred_metrics.txt"
            pred_json = tmp_path / "pred_metrics.json"
            args_pred = mod_tm.build_parser().parse_args(
                [
                    "from-predictions",
                    "--input", str(pred_file),
                    "--out-txt", str(pred_txt),
                    "--out-json", str(pred_json),
                    "--model-name", "pred-test",
                ]
            )
            mod_tm.cmd_from_predictions(args_pred)
            ptxt = pred_txt.read_text(encoding="utf-8")
            self.assertIn("Acuracia (Top-1)", ptxt)
            self.assertIn("Acuracia (Top-5)      : 100.00%", ptxt)
            self.assertIn("F1-Score (Weighted)", ptxt)
            self.assertIn("METRICAS DE GERACAO DE CODIGO", ptxt)

    def test_finetune_parser_metrics_flags(self):
        args = mod04.build_parser().parse_args(
            ["--metrics-txt", "logs/m.txt", "--eval-gen-samples", "6", "--disable-metrics"]
        )
        self.assertEqual(args.metrics_txt, "logs/m.txt")
        self.assertEqual(args.eval_gen_samples, 6)
        self.assertTrue(args.disable_metrics)

        defaults = mod04.build_parser().parse_args([])
        self.assertEqual(defaults.metrics_txt, "")
        self.assertEqual(defaults.eval_gen_samples, 4)
        self.assertFalse(defaults.disable_metrics)


if __name__ == "__main__":
    unittest.main()
