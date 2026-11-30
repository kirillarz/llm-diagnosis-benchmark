"""Локальная приёмка этапа 1 (experiment.py) на HTTP-заглушке. Запуск: python -m unittest tests.test_experiment
Тестовые данные создаются во временном каталоге и не смешиваются с результатами исследования."""
import csv
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts import evaluate

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "experiment.py"
PROMPT = ROOT / "prompt.txt"
MODEL = "test/diagnostic-a"
QUOTE_RAW = '  {"abstained":false,"diagnoses":["A, B","He said \\"x\\""]}\n'

OK3 = '{"abstained":false,"diagnoses":["Flu","Cold","Covid"]}'
CASES = ["ok", "abstain", "markdown", "extra", "empty", "once429", "once429known", "always503", "bad400", "quote", "nocost"]


class Stub(BaseHTTPRequestHandler):
    calls: dict = {}
    bodies: list = []
    judge_verdict = "different"
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][1]["content"]
        with Stub.lock:
            Stub.calls[user] = Stub.calls.get(user, 0) + 1
            n = Stub.calls[user]
            Stub.bodies.append(body)
        if body["model"] == "openai/gpt-6.2-sol":
            return self.reply(200, {"choices": [{"message": {"content":
                json.dumps({"verdicts": [Stub.judge_verdict, None, None]})}}],
                "usage": {"cost_rub": 0.1}})
        if user == "pipeline":
            return self.reply(200, {"choices": [{"message": {"content":
                '{"abstained":false,"diagnoses":["Alias","Target"]}'}}],
                "usage": {"cost_rub": 0.1}})
        if user == "always503":
            return self.reply(503, {"error": {"message": "down"}})
        if user == "bad400":
            return self.reply(400, {"error": {"message": "bad"}})
        if user == "once429" and n == 1:
            return self.reply(429, {"error": {"message": "slow"}}, {"Retry-After": "0"})
        if user == "once429known" and n == 1:
            return self.reply(429, {"error": {"message": "slow"}, "usage": {"cost_rub": 0.2}},
                              {"Retry-After": "0"})
        content, cost = {
            "ok": (OK3, 0.0001234),
            "abstain": ('{"abstained":true,"diagnoses":[]}', 0),
            "markdown": ("```json\n" + OK3 + "\n```", 0.1),
            "extra": ("Sure! " + OK3, 0.1),
            "empty": ("", 0.1),
            "once429": (OK3, 0.1),
            "once429known": (OK3, 0.1),
            "quote": (QUOTE_RAW, 0.1),
            "nocost": (OK3, None),
        }[user]
        usage = {"prompt_tokens": 5} if cost is None else {"prompt_tokens": 5, "cost_rub": cost}
        self.reply(200, {"provider": "StubProvider", "choices": [{"message": {"content": content}}],
                         "usage": usage})

    def reply(self, status, obj, headers=None):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.env = dict(os.environ, POLZA_API_KEY="test-key",
                       POLZA_BASE_URL=f"http://127.0.0.1:{cls.server.server_port}/api/v1")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.dataset = self.tmp / "dataset.jsonl"
        rows = [{"id": f"test-{i:02d}", "input_text": c, "output_text": "Target condition"}
                for i, c in enumerate(CASES, 1)]
        self.dataset.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        self.out = self.tmp / "raw"
        Stub.calls, Stub.bodies, Stub.judge_verdict = {}, [], "different"

    def run_exp(self, *extra, paid=True, prompt=PROMPT, dataset=None):
        cmd = [sys.executable, str(SCRIPT), "--dataset", str(dataset or self.dataset), "--prompt", str(prompt),
               "--output-dir", str(self.out), "--model", MODEL, "--retry-delay", "0", *extra]
        if paid:
            cmd.append("--allow-paid")
        return subprocess.run(cmd, env=self.env, capture_output=True, text=True, encoding="utf-8")

    def path(self):
        return self.out / "test_diagnostic-a.csv"

    def test_dry_run_uses_no_network_and_writes_nothing(self):
        r = self.run_exp(paid=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(Stub.calls, {})
        self.assertFalse(self.out.exists())
        self.assertIn("--allow-paid", r.stdout)

    def test_full_run_resume_and_integrity(self):
        r = self.run_exp()
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = read_csv(self.path())
        self.assertEqual(len(rows), len(CASES))
        by = {CASES[i]: rows[f"test-{i + 1:02d}"] for i in range(len(CASES))}

        self.assertEqual((by["ok"]["status"], by["ok"]["top1"], by["ok"]["top3"]), ("ok", "Flu", "Covid"))
        self.assertEqual(by["ok"]["cost_rub"], "0.0001234")
        self.assertEqual((by["abstain"]["status"], by["abstain"]["top1"], by["abstain"]["cost_rub"]), ("abstained", "", "0"))
        for case in ("markdown", "extra", "empty"):
            self.assertEqual(by[case]["status"], "parse_error", case)
            self.assertEqual((by[case]["top1"], by[case]["top2"], by[case]["top3"]), ("", "", ""))
        self.assertEqual(by["empty"]["raw_response"], "")
        self.assertEqual(by["markdown"]["raw_response"], "```json\n" + OK3 + "\n```")
        self.assertEqual(by["quote"]["raw_response"], QUOTE_RAW)       # запятая, кавычки, пробелы, перенос
        self.assertEqual(by["quote"]["top1"], "A, B")
        self.assertEqual(by["quote"]["top2"], 'He said "x"')
        self.assertEqual(by["nocost"]["cost_rub"], "")                 # неизвестная стоимость
        self.assertEqual(by["always503"]["status"], "api_error")
        self.assertEqual(by["bad400"]["status"], "api_error")
        self.assertEqual(by["once429"]["status"], "ok")
        self.assertEqual(by["once429"]["cost_rub"], "")                # стоимость 429-попытки неизвестна
        self.assertEqual(by["once429known"]["cost_rub"], "0.3")       # стоимость каждой попытки известна

        self.assertEqual(Stub.calls["once429"], 2)
        self.assertEqual(Stub.calls["once429known"], 2)
        self.assertEqual(Stub.calls["always503"], 3)                   # три попытки суммарно
        self.assertEqual(Stub.calls["bad400"], 1)                      # остальные HTTP-ошибки сразу
        for row in rows.values():
            self.assertRegex(row["latency_ms"], r"^[0-9]+$")

        for body in Stub.bodies:                                       # изоляция запроса
            text = json.dumps(body)
            self.assertNotIn("test-0", text)
            self.assertNotIn("Target condition", text)
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            self.assertEqual(body["messages"][0]["content"], PROMPT.read_bytes().decode("utf-8"))
            self.assertNotIn("usage", body)

        meta = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["providers"][MODEL]["test-01"], "StubProvider")
        self.assertEqual(len(meta["dataset_sha256"]), 64)
        self.assertEqual(meta["model_files"], {MODEL: "test_diagnostic-a.csv"})
        self.assertEqual(meta["base_url"], self.env["POLZA_BASE_URL"])

        # повторный запуск: новых вызовов нет
        before = dict(Stub.calls)
        self.assertEqual(self.run_exp().returncode, 0)
        self.assertEqual(Stub.calls, before)

        # пропавшая строка запрашивается заново, остальные нет
        lines = self.path().read_text(encoding="utf-8").splitlines(keepends=True)
        data = self.path().read_text(encoding="utf-8")
        removed = [i for i, l in enumerate(lines) if l.startswith("test-01,")][0]
        self.path().write_text("".join(l for i, l in enumerate(lines) if i != removed), encoding="utf-8", newline="")
        self.assertEqual(self.run_exp().returncode, 0)
        self.assertEqual(Stub.calls["ok"], before["ok"] + 1)
        self.assertEqual(len(read_csv(self.path())), len(CASES))

        # обрезанный файл: остановка до отправки запросов
        before = dict(Stub.calls)
        self.path().write_text(data[:-15], encoding="utf-8", newline="")
        r = self.run_exp()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("повреждён", r.stderr)
        self.assertEqual(Stub.calls, before)

        # изменённый промпт требует нового каталога
        self.path().write_text(data, encoding="utf-8", newline="")
        other = self.tmp / "prompt2.txt"
        other.write_text(PROMPT.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        r = self.run_exp(prompt=other)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("новый --output-dir", r.stderr)

        # Другой сервис или адрес заглушки также требует нового каталога.
        changed_env = dict(self.env, POLZA_BASE_URL="https://polza.ai/api/v1")
        cmd = [sys.executable, str(SCRIPT), "--dataset", str(self.dataset), "--prompt", str(PROMPT),
               "--output-dir", str(self.out), "--model", MODEL]
        r = subprocess.run(cmd, env=changed_env, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("base_url", r.stderr)

    def test_gitkeep_does_not_block_output_dir(self):
        self.out.mkdir()
        (self.out / ".gitkeep").write_text("", encoding="utf-8")
        self.assertEqual(self.run_exp(paid=False).returncode, 0)            # режим плана
        r = self.run_exp("--limit", "3")                                    # реальный запуск
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(read_csv(self.path())), ["test-01", "test-02", "test-03"])
        (self.out.parent / "other").mkdir()
        (self.out.parent / "other" / "x.csv").write_text("", encoding="utf-8")
        self.out = self.out.parent / "other"                                # чужой файл по-прежнему блокирует
        r = self.run_exp(paid=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("x.csv", r.stderr)

    def test_limit_selects_first_n(self):
        self.assertEqual(self.run_exp("--limit", "3").returncode, 0)
        self.assertEqual(sorted(read_csv(self.path())), ["test-01", "test-02", "test-03"])

    def test_dataset_errors_report_line_numbers(self):
        for name, content, needle in [
            ("dup", '{"id":"a","input_text":"x","output_text":"y"}\n{"id":"a","input_text":"x","output_text":"y"}\n', ":2:"),
            ("blank", '{"id":"a","input_text":"x","output_text":"y"}\n\n', ":2:"),
            ("empty", '{"id":"a","input_text":"","output_text":"y"}\n', ":1:"),
            ("json", '{"id":"a",\n', ":1:"),
        ]:
            path = self.tmp / f"{name}.jsonl"
            path.write_text(content, encoding="utf-8")
            r = self.run_exp(paid=False, dataset=path)
            self.assertNotEqual(r.returncode, 0, name)
            self.assertIn(needle, r.stderr, name)
            self.assertIn(str(path), r.stderr, name)

    def test_colliding_model_names_get_distinct_files(self):
        cmd = [sys.executable, str(SCRIPT), "--dataset", str(self.dataset), "--prompt", str(PROMPT),
               "--output-dir", str(self.out), "--model", "a/b", "--model", "a:b"]
        r = subprocess.run(cmd, env=self.env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [l for l in r.stdout.splitlines() if "->" in l]
        self.assertEqual(len(lines), 2)
        self.assertNotEqual(lines[0].split("->")[1], lines[1].split("->")[1])

    def test_five_diagnostic_identifiers_are_preserved(self):
        models = ["anthropic/claude-haiku-5.5", "google/gemini-3.5-flash-lite",
                  "deepseek/deepseek-v4-flash", "qwen/qwen3.8-flash", "GigaChat/GigaChat-3-Pro"]
        cmd = [sys.executable, str(SCRIPT), "--dataset", str(self.dataset), "--prompt", str(PROMPT),
               "--output-dir", str(self.out), "--limit", "1"]
        for model in models:
            cmd.extend(("--model", model))
        result = subprocess.run(cmd, env=self.env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        for model in models:
            self.assertIn(model + " ->", result.stdout)
        self.assertEqual(Stub.calls, {})


    def test_pipeline_runs_five_models_then_judge_and_evaluation(self):
        self.dataset.write_text(json.dumps({"id": "test-pipeline", "input_text": "pipeline",
                                            "output_text": "Target"}) + "\n", encoding="utf-8")
        output_dir = self.tmp / "raw" / "pilot"
        command = [sys.executable, str(SCRIPT), "--pipeline", "--dataset", str(self.dataset),
                   "--prompt", str(PROMPT), "--output-dir", str(output_dir), "--limit", "1",
                   "--retry-delay", "0"]
        plan = subprocess.run(command, env=self.env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(plan.returncode, 0, plan.stderr)
        self.assertFalse(output_dir.exists())
        self.assertEqual(Stub.calls, {})

        result = subprocess.run([*command, "--allow-paid"], env=self.env,
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len([body for body in Stub.bodies if body["model"] != "openai/gpt-6.2-sol"]), 5)
        self.assertEqual(len([body for body in Stub.bodies if body["model"] == "openai/gpt-6.2-sol"]), 5)
        metrics = self.tmp / "pilot" / "metrics.csv"
        with metrics.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(row["n_common"] == "1" and row["top3_accuracy"] == "1.0"
                            for row in rows))

    def test_pipeline_resumes_after_manual_review_without_new_requests(self):
        Stub.judge_verdict = "equivalent"
        self.dataset.write_text(json.dumps({"id": "test-pipeline", "input_text": "pipeline",
                                            "output_text": "Target"}) + "\n", encoding="utf-8")
        output_dir = self.tmp / "raw" / "pilot"
        command = [sys.executable, str(SCRIPT), "--pipeline", "--dataset", str(self.dataset),
                   "--prompt", str(PROMPT), "--output-dir", str(output_dir), "--limit", "1",
                   "--retry-delay", "0", "--allow-paid"]
        first = subprocess.run(command, env=self.env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(first.returncode, 1, first.stderr)
        pending = self.tmp / "pilot" / "review_pending.csv"
        self.assertTrue(pending.exists())
        self.assertFalse((self.tmp / "pilot" / "metrics.csv").exists())
        calls_before_review = len(Stub.bodies)

        review = self.tmp / "review.csv"
        with review.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(("reference", "hypothesis", "decision"))
            writer.writerow(("Target", "Alias", "no_match"))
        second = subprocess.run([*command, "--review", str(review)], env=self.env,
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(Stub.bodies), calls_before_review)
        self.assertTrue((self.tmp / "pilot" / "metrics.csv").exists())


class EvaluationTest(unittest.TestCase):
    def test_judge_skips_hypotheses_after_exact_match(self):
        references = {"first": "Target", "second": "Target", "third": "Target"}
        diagnostics = {"test/model": {
            "first": {"status": "ok", "hypotheses": ("Target", "Alias", "Other")},
            "second": {"status": "ok", "hypotheses": ("Alias", "Target", "Other")},
            "third": {"status": "ok", "hypotheses": ("Alias", "Other", "Target")},
        }}
        ranks, jobs = evaluate.compare_cases(references, diagnostics, list(references), {}, True)
        self.assertEqual(list(ranks.values()), [1, 2, 3])
        self.assertNotIn(("first", "test/model"), jobs)
        self.assertEqual(jobs["second", "test/model"]["hypotheses"], ["Alias", None, None])
        self.assertEqual(jobs["third", "test/model"]["hypotheses"], ["Alias", "Other", None])

    def test_ruble_metrics_and_statuses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "synthetic.jsonl"
            cases = ["first", "second", "third", "miss", "abstain", "error"]
            dataset.write_text("".join(json.dumps({"id": name, "input_text": "Synthetic test input",
                                                    "output_text": "Target"}) + "\n" for name in cases), encoding="utf-8")
            raw = root / "synthetic.csv"
            with raw.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(evaluate.RAW_FIELDS)
                for name, tops, status, cost in [
                    ("first", ["Target"], "ok", "1.25"),
                    ("second", ["Other", "Target"], "ok", "0"),
                    ("third", ["Other", "Another", "Target"], "ok", ""),
                    ("miss", ["Other"], "ok", "2.5"),
                    ("abstain", [], "abstained", ""),
                    ("error", [], "api_error", ""),
                ]:
                    writer.writerow([name, "test/model", *(tops + [""] * 3)[:3], "response", "10", cost, status])
            metrics = root / "metrics.csv"
            result = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"),
                                     "--dataset", str(dataset), "--raw", str(raw), "--metrics", str(metrics)],
                                    capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stderr)
            with metrics.open(encoding="utf-8", newline="") as source:
                row = next(csv.DictReader(source))
            self.assertEqual((row["n_common"], row["n_api_error"], row["n_cost"], row["cost_total_rub"]),
                             ("5", "1", "3", "3.75"))
            self.assertAlmostEqual(float(row["top1_accuracy"]), 1 / 5)
            self.assertAlmostEqual(float(row["top3_accuracy"]), 3 / 5)
            self.assertAlmostEqual(float(row["mrr_at_3"]), (1 + 1 / 2 + 1 / 3) / 5)

    def test_judge_cost_and_base_url_resume(self):
        from concurrent.futures import ThreadPoolExecutor

        calls = []
        def transport(payload, api_key):
            calls.append(payload)
            self.assertEqual(api_key, "test-key")
            self.assertEqual(payload["model"], "openai/gpt-6.2-sol")
            self.assertNotIn("usage", payload)
            return 200, None, json.dumps({"choices": [{"message": {"content":
                '{"verdicts":["different","equivalent",null]}'}}], "usage": {"cost_rub": 0.75}}).encode()

        job = {"reference": "Target", "hypotheses": ["Other", "Alias", None]}
        with ThreadPoolExecutor(max_workers=1) as executor:
            row, result = asyncio.run(evaluate.judge_case("test-01", "test/model", job,
                "openai/gpt-6.2-sol", "test-key", transport, executor))
        self.assertEqual(row[-2:], ("0.75", "ok"))
        self.assertEqual(result[1], ["different", "equivalent", None])
        self.assertEqual(len(calls), 1)
        self.assertIsNone(evaluate.response_details(b'{"usage":{"cost_rub":-1}}')[1])
        self.assertIsNone(evaluate.response_details(b'{"usage":{}}')[1])
        attempts = iter([
            (429, "0", b'{"usage":{"cost_rub":0.2},"error":{"code":429}}'),
            (200, None, b'{"choices":[{"message":{"content":"{\\"verdicts\\":[\\"different\\",\\"equivalent\\",null]}"}}],"usage":{"cost_rub":0.75}}'),
        ])
        with ThreadPoolExecutor(max_workers=1) as executor, patch.object(evaluate, "retry_delay", return_value=0):
            retried, _ = asyncio.run(evaluate.judge_case("test-01", "test/model", job,
                "openai/gpt-6.2-sol", "test-key", lambda payload, key: next(attempts), executor))
        self.assertEqual(retried[-2:], ("0.95", "ok"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "judge_run.json"
            run.write_text(json.dumps({"date": "synthetic", "base_url": "https://old.example/api/v1"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incompatible judge run"):
                evaluate.read_journal(root / "judge.csv", run, {"base_url": "https://polza.ai/api/v1"}, {})


if __name__ == "__main__":
    unittest.main()
