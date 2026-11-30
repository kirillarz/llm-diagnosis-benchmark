#!/usr/bin/env python3
"""Этап 1 бенчмарка: получение диагностических гипотез через Polza.ai.

Только стандартная библиотека, Python 3.10+.

Пример (пилот):
    python scripts/experiment.py --dataset data/train-dataset.jsonl --prompt prompt.txt \
        --output-dir PILOT_RAW_DIR --model MODEL_A --model MODEL_B --limit 10

Без --allow-paid скрипт только проверяет вход и печатает план, сеть не используется.
Ключ берётся из POLZA_API_KEY (окружение или локальный .env).
Необязательная POLZA_BASE_URL нужна для локальной заглушки в приёмочных тестах.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path

COLUMNS = ["id", "model", "top1", "top2", "top3", "raw_response", "latency_ms", "cost_rub", "status"]
STATUSES = {"ok", "abstained", "parse_error", "api_error"}
REQUIRED_FIELDS = ("id", "input_text", "output_text")

DEFAULT_BASE_URL = "https://polza.ai/api/v1"
MAX_ATTEMPTS = 3            # суммарно, по спецификации
MAX_RETRY_AFTER_S = 120.0   # верхняя граница ожидания по Retry-After
DIAGNOSTIC_MODELS = (
    "anthropic/claude-haiku-5.5",
    "google/gemini-3.5-flash-lite",
    "deepseek/deepseek-v4-flash",
    "qwen/qwen3.8-flash",
    "GigaChat/GigaChat-3-Pro",
)
JUDGE_MODEL = "openai/gpt-6.2-sol"
LOCK_NAME = ".experiment.lock"
IGNORED_NAMES = {LOCK_NAME, ".gitkeep"}   # служебные файлы не делают каталог «занятым»
RUN_JSON = "run.json"

# Что должно совпадать при возобновлении; иначе нужен новый каталог.
COMPAT_KEYS = ("base_url", "dataset_sha256", "prompt_sha256", "prompt_text", "selected_ids",
               "models", "model_files", "generation_params")

csv.field_size_limit(2**31 - 1)


class UserError(Exception):
    """Ошибка входа или окружения: печатается без traceback, код возврата 2."""


# ---------------------------------------------------------------- вход

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_dataset(path: Path) -> tuple[list[dict], str]:
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise UserError(f"{path}: не удалось прочитать набор: {e}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise UserError(f"{path}: файл не в кодировке UTF-8: {e}")
    lines = text.split("\n")          # только \n: U+2028 и т.п. внутри JSON-строк допустимы
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise UserError(f"{path}: файл пуст")
    records: list[dict] = []
    first_line: dict[str, int] = {}
    for n, line in enumerate(lines, 1):
        line = line.removesuffix("\r")
        if not line.strip():
            raise UserError(f"{path}:{n}: пустая строка")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise UserError(f"{path}:{n}: неверный JSON: {e.msg} (позиция {e.pos})")
        if not isinstance(obj, dict):
            raise UserError(f"{path}:{n}: ожидался JSON-объект")
        for key in REQUIRED_FIELDS:
            value = obj.get(key)
            if not isinstance(value, str) or not value.strip():
                raise UserError(f"{path}:{n}: поле {key!r} должно быть непустой строкой")
        if obj["id"] in first_line:
            raise UserError(f"{path}:{n}: повторный id {obj['id']!r} (первый раз в строке {first_line[obj['id']]})")
        first_line[obj["id"]] = n
        records.append({k: obj[k] for k in REQUIRED_FIELDS})
    return records, sha256_bytes(raw)


def load_prompt(path: Path) -> tuple[str, str]:
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise UserError(f"{path}: не удалось прочитать промпт: {e}")
    if not text.strip():
        raise UserError(f"{path}: промпт пуст")
    return text, sha256_bytes(raw)


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def get_setting(name: str) -> str | None:
    """Окружение приоритетнее локального .env (в текущем каталоге, затем в корне репозитория)."""
    if os.environ.get(name):
        return os.environ[name]
    for directory in (Path.cwd(), Path(__file__).resolve().parent.parent):
        value = _parse_env_file(directory / ".env").get(name)
        if value:
            return value
    return None


# ---------------------------------------------------------------- имена файлов

_WIN_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                 *(f"LPT{i}" for i in range(1, 10))}


def _safe_stem(model: str) -> str:
    stem = _WIN_BAD.sub("_", model).rstrip(" .")
    if not stem:
        stem = "model"
    if stem.split(".")[0].upper() in _WIN_RESERVED:
        stem = "_" + stem
    return stem


def assign_filenames(models: list[str]) -> dict[str, str]:
    """Один CSV на модель. Если имена совпадают после замены символов (регистр на Windows не
    различается), ко всем совпавшим добавляется хэш точного идентификатора модели."""
    stems = {m: _safe_stem(m) for m in models}
    groups: dict[str, int] = {}
    for stem in stems.values():
        groups[stem.casefold()] = groups.get(stem.casefold(), 0) + 1
    files = {}
    for model, stem in stems.items():
        if groups[stem.casefold()] > 1:
            stem = f"{stem}__{sha256_bytes(model.encode('utf-8'))[:8]}"
        files[model] = stem + ".csv"
    if len({f.casefold() for f in files.values()}) != len(files):
        raise UserError("не удалось подобрать различные имена файлов для моделей")
    return files


# ---------------------------------------------------------------- разбор ответа модели

def _reject_constant(name: str):
    raise ValueError(f"недопустимая константа {name}")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"повторный ключ {key!r}")
        result[key] = value
    return result


def classify_response(text: str) -> tuple[str, list[str]]:
    """Возвращает (status, hypotheses) для текста сообщения модели.

    Допустимы ровно две формы JSON; внешние пробелы разрешены, Markdown-обёртка, лишний
    текст, лишние/недостающие поля и неверные типы дают parse_error.
    """
    if not isinstance(text, str) or not text.strip():
        return "parse_error", []
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "parse_error", []
    if not isinstance(obj, dict) or set(obj) != {"abstained", "diagnoses"}:
        return "parse_error", []
    abstained, diagnoses = obj["abstained"], obj["diagnoses"]
    if not isinstance(abstained, bool) or not isinstance(diagnoses, list):
        return "parse_error", []
    if abstained:
        return ("abstained", []) if not diagnoses else ("parse_error", [])
    if not 1 <= len(diagnoses) <= 3:
        return "parse_error", []
    if not all(isinstance(d, str) and d.strip() for d in diagnoses):
        return "parse_error", []
    return "ok", list(diagnoses)


# ---------------------------------------------------------------- транспорт и попытки

def urllib_transport(url: str, headers: dict, payload: bytes, timeout: float):
    """POST; возвращает (status, headers, body). Сетевые сбои выбрасываются как OSError/HTTPException."""
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


TRANSPORT = urllib_transport   # приёмочные тесты могут подменить


@dataclass
class Attempt:
    kind: str                          # "response" | "retry" | "fatal"
    content: str = ""
    provider: str | None = None
    cost: Decimal | None = None
    retry_after: float | None = None
    error: str = ""


@dataclass
class Row:
    id: str
    model: str
    status: str
    hypotheses: list[str]
    raw_response: str
    latency_ms: int | None
    cost: Decimal | None
    provider: str | None = None
    error: str = ""

    def to_csv(self) -> list[str]:
        tops = (self.hypotheses + ["", "", ""])[:3]
        return [self.id, self.model, *tops, self.raw_response,
                "" if self.latency_ms is None else str(self.latency_ms),
                "" if self.cost is None else format(self.cost, "f"),
                self.status]


@dataclass
class Context:
    url: str
    headers: dict
    prompt_text: str
    temperature: float
    max_tokens: int
    timeout: float
    retry_delay: float
    transport: object
    stop: threading.Event = field(default_factory=threading.Event)


def _snippet(raw: bytes) -> str:
    return raw[:200].decode("utf-8", "replace").replace("\n", " ")


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
        return seconds if seconds >= 0 else None
    except ValueError:
        pass
    try:
        moment = parsedate_to_datetime(value)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return max(0.0, (moment - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def _extract_cost(obj: dict) -> Decimal | None:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None
    cost = usage.get("cost_rub")
    if isinstance(cost, bool) or not isinstance(cost, (int, Decimal)):
        return None
    cost = Decimal(cost)
    if not cost.is_finite() or cost < 0:
        return None
    return Decimal(0) if cost == 0 else cost


def _is_retryable_code(code) -> bool:
    return isinstance(code, int) and not isinstance(code, bool) and (code == 429 or 500 <= code <= 599)


def _error_attempt(err, cost: Decimal | None) -> Attempt:
    code = err.get("code") if isinstance(err, dict) else None
    message = err.get("message") if isinstance(err, dict) else err
    kind = "retry" if _is_retryable_code(code) else "fatal"
    return Attempt(kind, cost=cost, error=f"ошибка API {code}: {str(message)[:200]}")


def do_attempt(ctx: Context, model: str, input_text: str) -> Attempt:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": ctx.prompt_text},   # инструкция и жалоба — отдельные сообщения
            {"role": "user", "content": input_text},          # input_text дословно
        ],
        "temperature": ctx.temperature,
        "max_tokens": ctx.max_tokens,
        "stream": False,
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    try:
        status, headers, raw = ctx.transport(ctx.url, ctx.headers, payload, ctx.timeout)
    except (OSError, http.client.HTTPException) as e:
        return Attempt("retry", error=f"сеть: {type(e).__name__}: {e}")

    lowered = {str(k).lower(): v for k, v in headers.items()}
    error_cost = None
    if not 200 <= status < 300:
        try:
            error_obj = json.loads(raw.decode("utf-8"), parse_float=Decimal)
            if isinstance(error_obj, dict):
                error_cost = _extract_cost(error_obj)
        except (UnicodeDecodeError, ValueError):
            pass
    if status == 429 or 500 <= status <= 599:
        return Attempt("retry", cost=error_cost, retry_after=parse_retry_after(lowered.get("retry-after")),
                       error=f"HTTP {status}: {_snippet(raw)}")
    if not 200 <= status < 300:
        return Attempt("fatal", cost=error_cost, error=f"HTTP {status}: {_snippet(raw)}")

    try:
        obj = json.loads(raw.decode("utf-8"), parse_float=Decimal)
    except (UnicodeDecodeError, ValueError):
        return Attempt("retry", error="ответ API не является JSON")
    if not isinstance(obj, dict):
        return Attempt("retry", error="ответ API не является JSON-объектом")
    cost = _extract_cost(obj)
    choices = obj.get("choices")
    if obj.get("error") is not None and not choices:
        return _error_attempt(obj["error"], cost)
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return Attempt("retry", cost=cost, error="в ответе API нет choices")
    choice = choices[0]
    if choice.get("error"):
        return _error_attempt(choice["error"], cost)
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    provider = obj.get("provider")
    return Attempt("response", content=content if isinstance(content, str) else "",
                   provider=provider if isinstance(provider, str) and provider else None, cost=cost)


def process(ctx: Context, model: str, record: dict) -> Row | None:
    """Один независимый запрос по жалобе. None — запись прервана остановкой и не сохраняется."""
    costs: list[Decimal | None] = []
    final: Attempt | None = None
    started = time.monotonic()      # очередь до первой попытки не входит в измерение
    for attempt_no in range(1, MAX_ATTEMPTS + 1):
        if ctx.stop.is_set():
            return None
        attempt = do_attempt(ctx, model, record["input_text"])
        costs.append(attempt.cost)
        if attempt.kind == "retry" and attempt_no < MAX_ATTEMPTS:
            backoff = ctx.retry_delay * 2 ** (attempt_no - 1)
            if attempt.retry_after is not None:
                delay = min(max(backoff, attempt.retry_after), MAX_RETRY_AFTER_S)
            else:
                delay = backoff + random.uniform(0, ctx.retry_delay * 0.25)
            if ctx.stop.wait(delay):
                return None
            continue
        final = attempt
        break
    latency_ms = int(round((time.monotonic() - started) * 1000))
    # Стоимость известна, только если её вернул ответ каждой попытки; иначе пустая ячейка.
    total_cost = None if any(c is None for c in costs) else sum(costs, Decimal(0))

    if final.kind == "response":
        status, hypotheses = classify_response(final.content)
        return Row(record["id"], model, status, hypotheses, final.content, latency_ms,
                   total_cost, provider=final.provider)
    return Row(record["id"], model, "api_error", [], "", latency_ms, total_cost, error=final.error)


# ---------------------------------------------------------------- CSV и состояние запуска

def _row_problem(row: list[str], model: str, id_set: set[str]) -> str | None:
    if len(row) != len(COLUMNS):
        return f"ожидалось {len(COLUMNS)} полей, найдено {len(row)}"
    d = dict(zip(COLUMNS, row))
    if d["id"] not in id_set:
        return f"id {d['id']!r} нет в выбранном наборе"
    if d["model"] != model:
        return f"model {d['model']!r} не совпадает с {model!r}"
    status = d["status"]
    if status not in STATUSES:
        return f"недопустимый status {status!r}"
    tops = [d["top1"].strip() != "", d["top2"].strip() != "", d["top3"].strip() != ""]
    if status == "ok":
        if not tops[0] or (tops[2] and not tops[1]):
            return "для ok гипотезы должны заполняться подряд, начиная с top1"
    elif any(tops):
        return f"для status {status} поля top1-top3 должны быть пустыми"
    if status in ("ok", "abstained") and not d["raw_response"].strip():
        return f"для status {status} нужен непустой raw_response"
    if d["latency_ms"] and not re.fullmatch(r"[0-9]+", d["latency_ms"]):
        return f"latency_ms {d['latency_ms']!r} не целое неотрицательное число"
    if d["cost_rub"] and not re.fullmatch(r"[0-9]+(\.[0-9]+)?", d["cost_rub"]):
        return f"cost_rub {d['cost_rub']!r} не неотрицательное десятичное число"
    return None


def read_model_csv(path: Path, model: str, id_set: set[str]) -> tuple[dict[str, str], bool]:
    """Читает и проверяет сохранённый CSV. Возвращает ({id: status}, есть_ли_заголовок)."""
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise UserError(f"{path}: файл повреждён или не читается: {e}")
    if not raw:
        return {}, False
    if not raw.endswith(b"\n"):
        raise UserError(f"{path}: файл повреждён: последняя строка записана не полностью")
    reader = csv.reader(io.StringIO(text, newline=""))
    seen: dict[str, str] = {}
    try:
        header = next(reader)
        if header != COLUMNS:
            raise UserError(f"{path}:1: неверный заголовок {header!r}")
        for row in reader:
            problem = _row_problem(row, model, id_set)
            if problem:
                raise UserError(f"{path}:{reader.line_num}: файл повреждён: {problem}")
            if row[0] in seen:
                raise UserError(f"{path}:{reader.line_num}: повтор ключа (id={row[0]!r}, model={model!r})")
            seen[row[0]] = row[8]
    except csv.Error as e:
        raise UserError(f"{path}: файл повреждён: {e}")
    return seen, True


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _compat_view(cfg: dict) -> dict:
    view = {k: cfg.get(k) for k in COMPAT_KEYS}
    if isinstance(view["models"], list):
        view["models"] = sorted(view["models"])
    return view


def load_state(out_dir: Path, config: dict, files: dict[str, str], id_set: set[str]):
    """Проверяет каталог результатов. Возвращает (сохранённый run.json | None, done, has_header)."""
    run_json = out_dir / RUN_JSON
    done = {m: {} for m in files}
    has_header = {m: False for m in files}
    if out_dir.exists() and not out_dir.is_dir():
        raise UserError(f"{out_dir}: это не каталог")
    if not run_json.exists():
        if out_dir.is_dir():
            extra = sorted(p.name for p in out_dir.iterdir() if p.name not in IGNORED_NAMES)
            if extra:
                raise UserError(f"{out_dir}: каталог не пуст, но run.json нет ({', '.join(extra[:5])}); "
                                "чтобы не смешать запуски, укажите новый --output-dir")
        return None, done, has_header
    try:
        stored = json.loads(run_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise UserError(f"{run_json}: файл повреждён: {e}")
    old, new = _compat_view(stored), _compat_view(config)
    changed = [k for k in COMPAT_KEYS if old[k] != new[k]]
    if changed:
        raise UserError(f"{out_dir}: запуск отличается от сохранённого ({', '.join(changed)}); "
                        "для изменённых входа, промпта, моделей или параметров используйте новый --output-dir")
    for model, name in files.items():
        path = out_dir / name
        if path.exists():
            done[model], has_header[model] = read_model_csv(path, model, id_set)
    return stored, done, has_header


class DirLock:
    """Блокировка каталога на время работы процесса (снимается ОС даже при аварийном завершении)."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def __enter__(self):
        self.fh = open(self.path, "a+b")
        try:
            self.fh.seek(0, os.SEEK_END)
            if self.fh.tell() == 0:
                self.fh.write(b"0")
                self.fh.flush()
            self.fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            raise UserError(f"{self.path.parent}: в каталоге уже работает другой процесс experiment.py")
        return self

    def __exit__(self, *exc):
        try:
            self.fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()


class ResultWriter:
    """Единственный писатель: каждая строка сразу сбрасывается на диск."""

    def __init__(self, out_dir: Path, files: dict[str, str], has_header: dict[str, bool],
                 meta: dict, meta_path: Path):
        self.meta, self.meta_path = meta, meta_path
        self.handles = {}
        for model, name in files.items():
            f = open(out_dir / name, "a", encoding="utf-8", newline="")
            writer = csv.writer(f)
            if not has_header[model]:
                writer.writerow(COLUMNS)
                self._sync(f)
            self.handles[model] = (f, writer)

    @staticmethod
    def _sync(f) -> None:
        f.flush()
        os.fsync(f.fileno())

    def write(self, row: Row) -> None:
        providers = self.meta["providers"][row.model]
        if row.provider and providers.get(row.id) != row.provider:
            providers[row.id] = row.provider          # сначала run.json, потом строка CSV
            write_json_atomic(self.meta_path, self.meta)
        f, writer = self.handles[row.model]
        writer.writerow(row.to_csv())
        self._sync(f)

    def close(self) -> None:
        for f, _ in self.handles.values():
            f.close()


# ---------------------------------------------------------------- запуск

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Получение диагностических гипотез через Polza.ai.")
    p.add_argument("--dataset", default="data/train-dataset.jsonl")
    p.add_argument("--prompt", default="prompt.txt")
    p.add_argument("--output-dir", default="results/raw")
    p.add_argument("--model", action="append", default=[], help="точный идентификатор Polza.ai; можно несколько раз")
    p.add_argument("--pipeline", action="store_true", help="пять моделей, затем судья и оценка")
    p.add_argument("--review", help="CSV с ручными решениями для спорных соответствий")
    p.add_argument("--limit", type=int, help="первые N записей набора")
    p.add_argument("--concurrency", type=int, default=20, help="общая параллельность всех запросов")
    p.add_argument("--allow-paid", action="store_true", help="разрешить реальные запросы (без него только план)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=120.0, help="тайм-аут сокета на запрос, секунды")
    p.add_argument("--retry-delay", type=float, default=2.0, help="базовая задержка между попытками, секунды")
    args = p.parse_args(argv)
    if args.pipeline and not args.model:
        args.model = list(DIAGNOSTIC_MODELS)
    if not args.model:
        p.error("укажите хотя бы один --model")
    if args.review and not args.pipeline:
        p.error("--review используется только с --pipeline")
    if args.pipeline and args.output_dir == "results/raw":
        p.error("для --pipeline укажите отдельный --output-dir, например results/raw/polza-pilot")
    return args


def validate_args(args) -> None:
    if args.pipeline and set(args.model) != set(DIAGNOSTIC_MODELS):
        raise UserError("--pipeline требует ровно пять согласованных диагностических моделей")
    if len(set(args.model)) != len(args.model):
        raise UserError("--model повторяется")
    if any(not m or m != m.strip() or any(c.isspace() for c in m) for m in args.model):
        raise UserError("идентификатор модели не может быть пустым или содержать пробелы")
    if args.limit is not None and args.limit < 1:
        raise UserError("--limit должен быть положительным")
    if args.concurrency < 1:
        raise UserError("--concurrency должен быть положительным")
    if args.max_tokens < 1 or args.timeout <= 0 or args.retry_delay < 0 or args.temperature < 0:
        raise UserError("--max-tokens, --timeout, --retry-delay и --temperature должны быть положительными")


def run(args) -> int:
    validate_args(args)
    records, dataset_hash = load_dataset(Path(args.dataset))
    if args.limit is not None:
        records = records[: args.limit]
    prompt_text, prompt_hash = load_prompt(Path(args.prompt))
    models = list(args.model)
    files = assign_filenames(models)
    out_dir = Path(args.output_dir)
    ids = [r["id"] for r in records]
    id_set = set(ids)
    base_url = (get_setting("POLZA_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    config = {
        "base_url": base_url,
        "dataset": str(args.dataset), "dataset_sha256": dataset_hash,
        "prompt": str(args.prompt), "prompt_sha256": prompt_hash, "prompt_text": prompt_text,
        "limit": args.limit, "selected_ids": ids,
        "models": models, "model_files": files,
        "generation_params": {"temperature": args.temperature, "max_tokens": args.max_tokens},
    }

    print(f"Набор: {args.dataset} (SHA-256 {dataset_hash[:12]}…), выбрано записей: {len(records)}")
    print(f"Промпт: {args.prompt} (SHA-256 {prompt_hash[:12]}…)")
    print(f"Каталог результатов: {out_dir}")
    print("Модели и файлы:")
    for model in models:
        print(f"  {model} -> {out_dir / files[model]}")
    print(f"Параметры: temperature={args.temperature}, max_tokens={args.max_tokens}, "
          f"concurrency={args.concurrency}, timeout={args.timeout}s, попыток на запрос: {MAX_ATTEMPTS}")

    total = len(records) * len(models)
    if not args.allow_paid:
        _, done, _ = load_state(out_dir, config, files, id_set)
        already = sum(len(v) for v in done.values())
        print(f"Запросов всего: {total}; уже выполнено: {already}; к отправке: {total - already}")
        print("Сеть не использовалась. Для реальных запросов добавьте --allow-paid.")
        return 0

    api_key = get_setting("POLZA_API_KEY")
    if not api_key:
        raise UserError("не задан POLZA_API_KEY (переменная окружения или .env)")
    if out_dir.exists() and not out_dir.is_dir():
        raise UserError(f"{out_dir}: это не каталог")
    out_dir.mkdir(parents=True, exist_ok=True)
    with DirLock(out_dir / LOCK_NAME):
        return execute(args, config, records, models, files, out_dir, id_set, api_key, base_url)


def execute(args, config, records, models, files, out_dir, id_set, api_key, base_url) -> int:
    stored, done, has_header = load_state(out_dir, config, files, id_set)
    meta_path = out_dir / RUN_JSON
    if stored is None:
        meta = dict(config)
        meta.update(started_at=now_iso(), resumed_at=[], completed_at=None)
    else:
        meta = stored
        meta["resumed_at"] = list(stored.get("resumed_at", [])) + [now_iso()]
        meta["completed_at"] = None
    meta["concurrency"] = args.concurrency
    providers = meta.setdefault("providers", {})
    for model in models:
        providers.setdefault(model, {})
    write_json_atomic(meta_path, meta)

    pending = [(model, rec) for rec in records for model in models if rec["id"] not in done[model]]
    total = len(records) * len(models)
    print(f"Запросов всего: {total}; уже выполнено: {total - len(pending)}; к отправке: {len(pending)}")

    writer = ResultWriter(out_dir, files, has_header, meta, meta_path)
    counts = {m: {s: 0 for s in sorted(STATUSES)} for m in models}
    for model in models:
        for status in done[model].values():
            counts[model][status] += 1

    ctx = Context(
        url=f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                 "Accept": "application/json"},
        prompt_text=config["prompt_text"], temperature=args.temperature, max_tokens=args.max_tokens,
        timeout=args.timeout, retry_delay=args.retry_delay, transport=TRANSPORT)

    written = 0
    shown_errors = 0

    def handle(row: Row | None) -> None:
        nonlocal written, shown_errors
        if row is None:
            return
        writer.write(row)
        counts[row.model][row.status] += 1
        written += 1
        if row.status == "api_error" and shown_errors < 20:
            shown_errors += 1
            print(f"  api_error: {row.model} id={row.id}: {row.error}", file=sys.stderr)
        if written % 25 == 0 or written == len(pending):
            print(f"[{written}/{len(pending)}] записано", flush=True)

    interrupted = False
    executor = ThreadPoolExecutor(max_workers=args.concurrency)
    futures = [executor.submit(process, ctx, model, rec) for model, rec in pending]
    handled = set()
    try:
        for future in as_completed(futures):
            handled.add(future)
            handle(future.result())
    except KeyboardInterrupt:
        interrupted = True
        ctx.stop.set()
        print("Остановка: дожидаюсь активных запросов, готовые строки будут сохранены…", file=sys.stderr)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        for future in futures:                       # то, что успело завершиться после прерывания
            if future not in handled and future.done() and not future.cancelled():
                if future.exception() is None:
                    handle(future.result())
        writer.close()

    print("Итоги по моделям:")
    for model in models:
        parts = ", ".join(f"{s}={counts[model][s]}" for s in sorted(STATUSES))
        print(f"  {model}: {parts}")
    if interrupted:
        print("Запуск прерван. Повторите ту же команду, чтобы запросить только недостающие пары.", file=sys.stderr)
        return 130
    meta["completed_at"] = now_iso()
    write_json_atomic(meta_path, meta)
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    try:
        args = parse_args(argv)
        status = run(args)
        if status or not args.pipeline or not args.allow_paid:
            return status

        import evaluate

        out_dir = Path(args.output_dir)
        metrics = out_dir.parent.parent / out_dir.name / "metrics.csv"
        files = assign_filenames(args.model)
        evaluation_args = ["--dataset", args.dataset, "--metrics", str(metrics),
                           "--judge-model", JUDGE_MODEL, "--allow-paid",
                           "--concurrency", str(args.concurrency)]
        if args.limit is not None:
            evaluation_args.extend(("--limit", str(args.limit)))
        if args.review:
            evaluation_args.extend(("--review", args.review))
        for model in args.model:
            evaluation_args.extend(("--raw", str(out_dir / files[model])))
        print(f"Предсказания собраны. Запускаю судью и оценку: {metrics}", flush=True)
        return evaluate.main(evaluation_args)
    except UserError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
