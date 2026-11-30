"""Локальная приёмка этапа 1 (experiment.py) на HTTP-заглушке. Запуск: python -m unittest tests.test_experiment
Тестовые данные создаются во временном каталоге и не смешиваются с результатами исследования."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "experiment.py"
PROMPT = ROOT / "prompt.txt"
MODEL = "test/diagnostic-a"
QUOTE_RAW = '  {"abstained":false,"diagnoses":["A, B","He said \\"x\\""]}\n'

OK3 = '{"abstained":false,"diagnoses":["Flu","Cold","Covid"]}'
CASES = ["ok", "abstain", "markdown", "extra", "empty", "once429", "always503", "bad400", "quote", "nocost"]


class Stub(BaseHTTPRequestHandler):
    calls: dict = {}
    bodies: list = []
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
        if user == "always503":
            return self.reply(503, {"error": {"message": "down"}})
        if user == "bad400":
            return self.reply(400, {"error": {"message": "bad"}})
        if user == "once429" and n == 1:
            return self.reply(429, {"error": {"message": "slow"}}, {"Retry-After": "0"})
        content, cost = {
            "ok": (OK3, 0.0001234),
            "abstain": ('{"abstained":true,"diagnoses":[]}', 0),
            "markdown": ("```json\n" + OK3 + "\n```", 0.1),
            "extra": ("Sure! " + OK3, 0.1),
            "empty": ("", 0.1),
            "once429": (OK3, 0.1),
            "quote": (QUOTE_RAW, 0.1),
            "nocost": (OK3, None),
        }[user]
        usage = {"prompt_tokens": 5} if cost is None else {"prompt_tokens": 5, "cost": cost}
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
        cls.env = dict(os.environ, OPENROUTER_API_KEY="test-key",
                       OPENROUTER_BASE_URL=f"http://127.0.0.1:{cls.server.server_port}/api/v1")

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
        Stub.calls, Stub.bodies = {}, []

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
        self.assertEqual(by["ok"]["cost_usd"], "0.0001234")
        self.assertEqual((by["abstain"]["status"], by["abstain"]["top1"], by["abstain"]["cost_usd"]), ("abstained", "", "0"))
        for case in ("markdown", "extra", "empty"):
            self.assertEqual(by[case]["status"], "parse_error", case)
            self.assertEqual((by[case]["top1"], by[case]["top2"], by[case]["top3"]), ("", "", ""))
        self.assertEqual(by["empty"]["raw_response"], "")
        self.assertEqual(by["markdown"]["raw_response"], "```json\n" + OK3 + "\n```")
        self.assertEqual(by["quote"]["raw_response"], QUOTE_RAW)       # запятая, кавычки, пробелы, перенос
        self.assertEqual(by["quote"]["top1"], "A, B")
        self.assertEqual(by["quote"]["top2"], 'He said "x"')
        self.assertEqual(by["nocost"]["cost_usd"], "")                 # неизвестная стоимость
        self.assertEqual(by["always503"]["status"], "api_error")
        self.assertEqual(by["bad400"]["status"], "api_error")
        self.assertEqual(by["once429"]["status"], "ok")
        self.assertEqual(by["once429"]["cost_usd"], "")                # стоимость 429-попытки неизвестна

        self.assertEqual(Stub.calls["once429"], 2)
        self.assertEqual(Stub.calls["always503"], 3)                   # три попытки суммарно
        self.assertEqual(Stub.calls["bad400"], 1)                      # остальные HTTP-ошибки сразу
        for row in rows.values():
            self.assertRegex(row["latency_ms"], r"^[0-9]+$")

        for body in Stub.bodies:                                       # изоляция запроса
            text = json.dumps(body)
            self.assertNotIn("test-0", text)
            self.assertNotIn("Target condition", text)
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            self.assertEqual(body["messages"][0]["content"], PROMPT.read_text(encoding="utf-8"))

        meta = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["providers"][MODEL]["test-01"], "StubProvider")
        self.assertEqual(len(meta["dataset_sha256"]), 64)
        self.assertEqual(meta["model_files"], {MODEL: "test_diagnostic-a.csv"})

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


if __name__ == "__main__":
    unittest.main()
