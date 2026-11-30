#!/usr/bin/env python3
"""Build a research PDF from saved train-run results. No API requests."""

import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import fontManager

import evaluate

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results/raw/train-full"
RESULT_DIR = ROOT / "results/train-full"
DATASET = ROOT / "data/train-dataset.jsonl"
FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")
if FONT_PATH.exists():
    fontManager.addfont(str(FONT_PATH))
    plt.rcParams["font.family"] = "Arial"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white"})

COLORS = ["#4677A5", "#2B8C78", "#8A72AA", "#C5893C", "#B35D5D"]
SHORT = ["Claude Haiku", "Gemini Flash-Lite", "DeepSeek Flash", "Qwen Flash", "GigaChat Pro"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def page(title, subtitle, number):
    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    fig.text(.055, .945, title, fontsize=19, weight="bold", color="#17324A")
    fig.text(.055, .909, subtitle, fontsize=9.2, color="#526573")
    fig.add_artist(plt.Line2D([.055, .945], [.892, .892], transform=fig.transFigure,
                              color="#C6D4DD", lw=1))
    fig.text(.055, .034, "LLM diagnosis benchmark  |  Gretel Symptom to Diagnosis  |  train run",
             fontsize=7.5, color="#667988")
    fig.text(.945, .034, str(number), ha="right", fontsize=8, color="#667988")
    return fig


def panel(fig, x, y, width, height, value, label, detail=""):
    ax = fig.add_axes([x, y, width, height])
    ax.set_facecolor("#EEF4F7")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(.05, .67, value, transform=ax.transAxes, fontsize=23, weight="bold", color="#17324A")
    ax.text(.05, .40, label, transform=ax.transAxes, fontsize=10, color="#253F51")
    if detail:
        ax.text(.05, .17, detail, transform=ax.transAxes, fontsize=8, color="#607585")


def write_lines(fig, x, y, lines, size=10, spacing=.045, color="#243D50"):
    for line in lines:
        fig.text(x, y, line, fontsize=size, color=color, va="top")
        y -= spacing
    return y


def main():
    run = json.loads((RAW_DIR / "run.json").read_text(encoding="utf-8"))
    references = evaluate.read_dataset(DATASET, None)
    models = run["models"]
    raw_paths = [RAW_DIR / run["model_files"][model] for model in models]
    diagnostics, _ = evaluate.read_diagnostics(raw_paths, references)
    decisions = evaluate.read_review(RESULT_DIR / "review.csv")
    common = evaluate.common_cases(references, diagnostics)
    ranks, _ = evaluate.compare_cases(references, diagnostics, common, decisions, False)
    metrics = {row["model"]: row for row in read_csv(RESULT_DIR / "metrics.csv")}
    judges = read_csv(RESULT_DIR / "judge.csv")
    assert len(models) == 5 and len(common) == 792 and len(decisions) == 659
    assert all(int(metrics[m]["n_common"]) == len(common) for m in models)

    class_rows = []
    for label in sorted(set(references.values())):
        ids = [case_id for case_id in common if references[case_id] == label]
        for model in models:
            values = [ranks.get((case_id, model)) for case_id in ids]
            class_rows.append((label, model, len(ids), sum(rank == 1 for rank in values),
                               sum(rank is not None for rank in values)))
    with (RESULT_DIR / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("reference", "model", "n_common", "top1_hits", "top3_hits"))
        writer.writerows(class_rows)

    statuses = [Counter(row["status"] for row in read_csv(path)) for path in raw_paths]
    costs = [sum((Decimal(row["cost_rub"]) for row in read_csv(path) if row["cost_rub"]), Decimal(0))
             for path in raw_paths]
    judge_cost = sum((Decimal(row["cost_rub"]) for row in judges if row["cost_rub"]), Decimal(0))
    known_cost = sum(costs, Decimal(0)) + judge_cost
    judge_status = Counter(row["status"] for row in judges)
    judge_known = sum(bool(row["cost_rub"]) for row in judges)
    rates1 = [float(metrics[m]["top1_accuracy"]) for m in models]
    rates3 = [float(metrics[m]["top3_accuracy"]) for m in models]
    mrr = [float(metrics[m]["mrr_at_3"]) for m in models]
    medians = [float(metrics[m]["latency_median_ms"]) / 1000 for m in models]
    p95 = [float(np.percentile([int(r["latency_ms"]) for r in read_csv(path) if r["latency_ms"]], 95)) / 1000
           for path in raw_paths]
    preview_dir = ROOT / "tmp/pdfs/train-report"
    preview_dir.mkdir(parents=True, exist_ok=True)
    report = RESULT_DIR / "analysis_report.pdf"
    pages = []

    fig = page("Полный эксперимент: результаты", "Отчёт для анализа, рукописи и презентации  |  30 ноября 2026", 1)
    panel(fig, .055, .675, .27, .17, "853", "жалобы в train-наборе", "22 эталонные метки")
    panel(fig, .365, .675, .27, .17, "792", "общих корректных случая", "92,8% от набора; отказы включены")
    panel(fig, .675, .675, .27, .17, "292,84 ₽", "подтверждённая стоимость", "нижняя граница по cost_rub")
    fig.text(.055, .615, "Главные результаты", fontsize=14, weight="bold", color="#17324A")
    write_lines(fig, .055, .572, [
        "• Gemini Flash-Lite лидирует по Top-1, Top-3 и MRR@3 на общем наборе 792 ID.",
        "• Top-1 у пяти моделей: 27,9–36,6%; Top-3: 41,8–48,4%.",
        "• Qwen дал 48 ошибок разбора; судья — 900 технических ошибок.",
        "• 659 уникальных пар названий проверены вручную: 12 match, 647 no_match.",
    ], size=10.7, spacing=.053)
    fig.text(.055, .315, "Как читать показатели", fontsize=14, weight="bold", color="#17324A")
    write_lines(fig, .055, .276, [
        "Top-1: метка совпала с первой гипотезой. Top-3: метка есть среди первых трёх.",
        "MRR@3: среднее 1/rank первого совпадения, иначе 0. Отказы дают 0.",
        "Совпадение названий с меткой датасета не является клинической валидацией.",
    ], size=9.8, spacing=.041)
    pages.append(fig)

    fig = page("Качество диагностических гипотез", "Один знаменатель для всех моделей: 792 общих ID  |  ручные решения включены", 2)
    ax = fig.add_axes([.10, .31, .78, .51])
    x = np.arange(5); width = .35
    ax.bar(x - width/2, np.array(rates1)*100, width, color=COLORS, alpha=.83, label="Top-1")
    ax.bar(x + width/2, np.array(rates3)*100, width, color=COLORS, alpha=.45, hatch="//", label="Top-3")
    ax.set_ylim(0, 58); ax.set_ylabel("Доля случаев, %")
    ax.set_xticks(x, SHORT); ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
    for i in range(5):
        ax.text(i-width/2, rates1[i]*100+1.1, f"{rates1[i]*100:.1f}", ha="center", fontsize=8)
        ax.text(i+width/2, rates3[i]*100+1.1, f"{rates3[i]*100:.1f}", ha="center", fontsize=8)
    fig.text(.10, .235, "MRR@3:  " + "   |   ".join(f"{SHORT[i]} {mrr[i]:.3f}" for i in range(5)), fontsize=8.5)
    fig.text(.10, .176, "Разница в несколько процентных пунктов описательна; доверительные интервалы и тест значимости здесь не рассчитывались.", fontsize=8.8, color="#526573")
    fig.text(.10, .139, "Метки исходного набора не подтверждены независимой клинической экспертизой.", fontsize=8.8, color="#526573")
    pages.append(fig)

    fig = page("Надёжность ответов и судейства", "Статусы диагностических моделей по 853 запросам каждой модели", 3)
    ax = fig.add_axes([.23, .39, .66, .37])
    left = np.zeros(5)
    for status, color, label in (("ok", "#2B8C78", "ok"), ("abstained", "#E0B25B", "abstained"),
                                 ("parse_error", "#C77759", "parse_error"), ("api_error", "#9D4F5A", "api_error")):
        values = np.array([s[status] for s in statuses])
        ax.barh(np.arange(5), values, left=left, color=color, label=label)
        left += values
    ax.set_yticks(np.arange(5), SHORT); ax.invert_yaxis(); ax.set_xlim(0, 900)
    ax.set_xlabel("Количество ответов"); ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False, bbox_to_anchor=(0, 1.08), loc="lower left", fontsize=8.5)
    for i, s in enumerate(statuses):
        errors = s["parse_error"] + s["api_error"]
        ax.text(860, i, f"ошибок {errors}", ha="right", va="center", fontsize=8)
    fig.text(.08, .31, f"Судья: {len(judges)} запросов; {judge_status['ok']} ok, {judge_status['api_error']} api_error.", fontsize=11, weight="bold", color="#17324A")
    fig.text(.08, .267, "Ошибки судьи: Qwen 355, GigaChat 540, остальные модели 5. Причина отказа не сохранена в CSV.", fontsize=9.3)
    fig.text(.08, .225, "2676 позиций ожидали ручного решения; это 659 уникальных пар названий.", fontsize=9.3)
    fig.text(.08, .183, "Технически ошибочные ответы исключены из общего сравнения; 9 отказов включены как несовпадения.", fontsize=9.3)
    pages.append(fig)

    fig = page("Задержка и стоимость", "Задержка: 853 измерения на модель  |  стоимость: только заполненные поля cost_rub", 4)
    ax1 = fig.add_axes([.11, .43, .35, .36]); ax2 = fig.add_axes([.58, .43, .34, .36])
    x = np.arange(5)
    ax1.bar(x-.17, medians, .34, color=COLORS, alpha=.86, label="медиана")
    ax1.bar(x+.17, p95, .34, color=COLORS, alpha=.45, label="p95")
    ax1.set_xticks(x, ["Claude", "Gemini", "DeepSeek", "Qwen", "GigaChat"], rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("Секунды"); ax1.set_title("Задержка", fontsize=11); ax1.legend(frameon=False, fontsize=8)
    ax1.grid(axis="y", alpha=.2); ax1.set_axisbelow(True)
    ax2.barh(np.arange(5), [float(c) for c in costs], color=COLORS)
    ax2.set_yticks(np.arange(5), SHORT, fontsize=8); ax2.invert_yaxis()
    ax2.set_xlim(0, 165)
    ax2.set_xlabel("Рубли, известная часть"); ax2.set_title("Диагностические модели", fontsize=11)
    ax2.grid(axis="x", alpha=.2); ax2.set_axisbelow(True)
    for i, c in enumerate(costs):ax2.text(float(c)+1, i, f"{c:.2f}", va="center", fontsize=8)
    fig.text(.08, .333, f"Сумма моделей: {sum(costs, Decimal(0)):.2f} ₽  |  судья: {judge_cost:.2f} ₽  |  всего известно: {known_cost:.2f} ₽", fontsize=11, weight="bold", color="#17324A")
    fig.text(.08, .277, "Стоимость заполнена у " + ", ".join(f"{SHORT[i]} {metrics[m]['n_cost']}/853" for i,m in enumerate(models)), fontsize=8.5)
    fig.text(.08, .237, f"Судья: {judge_known}/{len(judges)} стоимости известны; пустые ячейки не равны нулю.", fontsize=9)
    fig.text(.08, .197, "Суммы в графике и тексте — нижние границы расходов, включая возможные неизвестные оплаты повторов.", fontsize=9)
    pages.append(fig)

    fig = page("Качество по классам", "Top-1 на общем наборе 792 ID  |  в скобках число случаев класса", 5)
    labels = sorted(set(references.values()))
    counts = Counter(references[case_id] for case_id in common)
    by_class = {(label,model):(n,h1,h3) for label,model,n,h1,h3 in class_rows}
    matrix = np.array([[by_class[label,model][1]/counts[label] for model in models] for label in labels])
    ax = fig.add_axes([.28, .13, .60, .72])
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5), ["Claude", "Gemini", "DeepSeek", "Qwen", "GigaChat"], fontsize=8)
    ax.set_yticks(range(len(labels)), [f"{label} ({counts[label]})" for label in labels], fontsize=8)
    ax.tick_params(length=0)
    for i in range(len(labels)):
        for j in range(5):
            ax.text(j, i, f"{matrix[i,j]*100:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if matrix[i,j]>.58 else "#183347")
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.025)
    cb.set_label("Top-1 accuracy", fontsize=8)
    macro = [np.mean(matrix[:,j]) for j in range(5)]
    fig.text(.28, .082, "Макро Top-1 по 22 классам: " + " | ".join(f"{SHORT[i]} {macro[i]*100:.1f}%" for i in range(5)), fontsize=8)
    pages.append(fig)

    fig = page("Выводы и ограничения", "Формулировки для рукописи и защиты; без клинической интерпретации отдельных случаев", 6)
    fig.text(.06, .825, "Выводы", fontsize=15, weight="bold", color="#17324A")
    write_lines(fig, .06, .777, [
        "1. Gemini Flash-Lite: наибольшие Top-1 (36,6%), Top-3 (48,4%) и MRR@3 (0,417).",
        "2. DeepSeek Flash: Top-3 46,5% при наименьшей известной стоимости модели (6,17 ₽).",
        "3. Qwen Flash: 48 parse_error из 853 (5,6%) — проблема пригодности ответа для оценки.",
        "4. GigaChat Pro: Top-1 34,1% при известной стоимости 135,38 ₽; у Gemini 13,42 ₽.",
    ], size=10, spacing=.055)
    fig.text(.06, .515, "Ограничения", fontsize=15, weight="bold", color="#17324A")
    write_lines(fig, .06, .468, [
        "• 61 ID исключён из общего сравнения из-за parse_error или api_error одной из моделей.",
        "• 900 ошибок судьи; решения по названиям приняты вручную и сохранены отдельно.",
        "• Консервативное правило не засчитывает более узкие диагнозы и связанные состояния.",
        "• Набор содержит 4 повторные пары жалоба–метка и 1 пару, совпадающую с dataset.jsonl.",
        "• Одна выборка и один ответ на случай не измеряют устойчивость к повторному запуску.",
        "• Метка датасета не является подтверждённым диагнозом; клиническую полезность не оценивали.",
    ], size=9.7, spacing=.047)
    fig.text(.06, .133, "Данные: metrics.csv, raw/*.csv, judge.csv, review.csv; расчёт: scripts/evaluate.py.", fontsize=8.4, color="#526573")
    fig.text(.06, .099, "Отчёт строится командой python scripts/visualize.py; новые платные запросы не выполняются.", fontsize=8.4, color="#526573")
    pages.append(fig)

    fig = page("Воспроизводимость", "Параметры сохранённого запуска и правила построения отчёта", 7)
    fig.text(.06, .818, "Диагностические модели (точные идентификаторы Polza.ai)", fontsize=13, weight="bold", color="#17324A")
    write_lines(fig, .06, .775, [f"{i+1}. {model}" for i, model in enumerate(models)], size=9.5, spacing=.041)
    fig.text(.06, .525, "Данные и параметры", fontsize=13, weight="bold", color="#17324A")
    write_lines(fig, .06, .487, [
        f"Набор: data/train-dataset.jsonl; SHA-256: {run['dataset_sha256']}",
        f"Промпт: prompt.txt; SHA-256: {run['prompt_sha256']}",
        f"Генерация: temperature={run['generation_params']['temperature']}; max_tokens={run['generation_params']['max_tokens']}.",
        f"Запуск UTC: {run['started_at']} - {run['completed_at']}.",
        "Судья: openai/gpt-6.2-sol; ручное правило: results/train-full/review_method.md.",
        "Метрики: scripts/evaluate.py; топ-1/топ-3/MRR@3 на общих 792 ID.",
    ], size=8.6, spacing=.041)
    fig.text(.06, .184, "Температура 0 не гарантирует одинаковых ответов при повторном запуске.", fontsize=9.2, color="#526573")
    fig.text(.06, .145, "В отчёте не использованы вымышленные ответы, нулевые замены пропусков стоимости или клинические диагнозы.", fontsize=9.2, color="#526573")
    pages.append(fig)

    with PdfPages(report) as pdf:
        for number, fig in enumerate(pages, 1):
            fig.savefig(preview_dir / f"page-{number}.png", dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Created {report} ({len(pages)} pages); previews: {preview_dir}")


if __name__ == "__main__":
    main()
