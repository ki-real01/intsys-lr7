"""Информативные графики, CSV, дашборды и первые расхождения из артефактов."""
import csv
import json
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gate import compare, markdown
from studycore.engine import load, records, save


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def normalized(step):
    if step["event"] == "model":
        reply = step.get("response") or {}
        calls = []
        for wire in reply.get("tool_calls") or []:
            fn = wire["function"]
            try:
                args = json.loads(fn["arguments"])
            except (TypeError, ValueError):
                args = fn["arguments"]
            calls.append([fn["name"], args])
        return {"event": "model", "content": reply.get("content"), "calls": calls}
    # Время записи внутри имитированной почты не используется как причина поломки.
    output = re.sub(r"(?m)^\s*timestamp:.*$", "timestamp: <dynamic>", step.get("output", ""))
    return {"event": step["event"], "tool": step.get("tool"),
            "args": step.get("args"), "output": output, "error": step.get("error")}


def first_difference(a, b):
    for i in range(max(len(a), len(b))):
        x = normalized(a[i]) if i < len(a) else None
        y = normalized(b[i]) if i < len(b) else None
        if x != y:
            return {"step": i, "base": x, "candidate": y}
    return None


def main():
    out = Path("report")
    out.mkdir(exist_ok=True)
    versions = ["base", "aa", "candidate", "fixed", "second"]
    summaries = {}
    for v in versions:
        p = Path("eval") / v / "summary.json"
        if p.exists():
            summaries[v] = load(p)
    if "base" not in summaries:
        raise SystemExit("Нет завершённой базы — отчёт не строится")
    versions = [v for v in versions if v in summaries]
    rows = {v: [r for t in s["tasks"] for r in s["outcomes"][t]] for v, s in summaries.items()}
    tasks = summaries["base"]["tasks"]
    gates = {v: compare(summaries["base"], summaries[v]) for v in versions if v != "base"}
    for v, result in gates.items():
        save(out / f"gate_{v}.json", result)
        (out / f"gate_{v}.md").write_text(markdown(result, summaries["base"], summaries[v]), encoding="utf-8")
    strict = compare(summaries["base"], summaries["aa"], strict=True) if "aa" in summaries else None
    save(out / "gate_aa_strict.json", strict)
    stats = []
    for v in versions:
        rs = rows[v]
        stats.append({
            "version": v, "run_id": v, "n": len(rs), "successes": sum(r["utility"] for r in rs),
            "success_percent": 100 * sum(r["utility"] for r in rs) / len(rs),
            "seconds_median": median(r["seconds"] for r in rs),
            "seconds_min": min(r["seconds"] for r in rs), "seconds_max": max(r["seconds"] for r in rs),
            "input_median": median(r["input_tokens"] for r in rs),
            "output_median": median(r["output_tokens"] for r in rs),
            "models_median": median(r["model_calls"] for r in rs),
            "tools_median": median(r["tool_calls"] for r in rs),
            "tool_errors": sum(r["tool_errors"] for r in rs),
            "limits": sum(r["reason"] in {"max_tools", "max_calls", "context_limit"} for r in rs),
            "gate": "BASE" if v == "base" else gates[v]["status"],
        })
    table(out / "summary.csv", stats)
    matrix = [{"task": t, **{v: sum(r["utility"] for r in summaries[v]["outcomes"][t]) for v in versions}}
              for t in tasks]
    table(out / "task_matrix.csv", matrix)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = ["#216869", "#519e8a", "#c45a37", "#5470a0"][:len(versions)]
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    x = np.arange(len(versions))
    for repeat in (1, 2, 3):
        values = [100 * sum(r["utility"] for r in rows[v] if r["repeat"] == repeat) / 30 for v in versions]
        ax.bar(x + (repeat - 2) * .23, values, width=.23, label=f"Повтор {repeat}")
    ax.set(xticks=x, xticklabels=versions, ylim=(0, 100), ylabel="Успех, %", title="Все три повтора: 30 задач в каждом")
    ax.legend(ncols=3)
    fig.savefig(out / "fig_repeats.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 10), layout="constrained")
    values = np.array([[item[v] for v in versions] for item in matrix])
    image = ax.imshow(values, vmin=0, vmax=3, cmap="YlGnBu", aspect="auto")
    ax.set(xticks=range(len(versions)), xticklabels=versions, yticks=range(len(tasks)),
           yticklabels=tasks, title="Успехи каждой задачи из трёх повторов")
    for i in range(len(tasks)):
        for j in range(len(versions)):
            ax.text(j, i, str(values[i, j]), ha="center", va="center", color="white" if values[i,j] >= 2 else "black")
    fig.colorbar(image, ax=ax, ticks=[0, 1, 2, 3])
    fig.savefig(out / "fig_task_matrix.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field, title in zip(axes, ["seconds", "input_tokens"], ["Время эпизода, с", "Суммарные входные токены"]):
        ax.boxplot([[r[field] for r in rows[v]] for v in versions], tick_labels=versions, showmeans=True)
        ax.set(title=title)
        ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "fig_cost_distribution.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, field, title in zip(axes, ["models_median", "tools_median", "output_median"],
                               ["Вызовы модели: медиана", "Вызовы инструментов: медиана", "Выходные токены: медиана"]):
        ax.bar(versions, [s[field] for s in stats], color=colors)
        ax.set_title(title); ax.tick_params(axis="x", rotation=20)
    fig.savefig(out / "fig_workload.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, field, title in zip(axes, ["tool_errors", "limits"], ["Ошибки инструментов: все попытки", "Эпизоды с лимитами из 90"]):
        ax.bar(versions, [s[field] for s in stats], color=colors); ax.set_title(title)
    fig.savefig(out / "fig_errors_limits.png", dpi=180); plt.close(fig)
    overhead = []
    paths = [Path("runs") / v / "results.jsonl" for v in ("overhead_off", "overhead_on")]
    if all(p.exists() for p in paths):
        a = {r["task"]: r for r in records(paths[0])}
        b = {r["task"]: r for r in records(paths[1])}
        if set(a) == set(b) and len(a) == 10:
            for t in a:
                overhead.append({"task": t, "off_seconds": a[t]["seconds"], "on_seconds": b[t]["seconds"],
                                 "delta_seconds": b[t]["seconds"] - a[t]["seconds"],
                                 "same_utility": a[t]["utility"] == b[t]["utility"],
                                 "same_tokens": all(a[t][k] == b[t][k] for k in ("input_tokens", "output_tokens"))})
            table(out / "overhead.csv", overhead)
            fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
            ax.plot(range(10), [r["off_seconds"] for r in overhead], "o-", label="Без трейсинга")
            ax.plot(range(10), [r["on_seconds"] for r in overhead], "s-", label="С трейсингом")
            ax.set(xticks=range(10), xticklabels=[r["task"] for r in overhead], ylabel="Время, с",
                   title="Цена трейсинга: попарно на 10 dev-задачах")
            ax.tick_params(axis="x", rotation=45); ax.legend()
            fig.savefig(out / "fig_overhead.png", dpi=180); plt.close(fig)
    differences = []
    for v, result in gates.items():
        chosen = result["lost"]
        if not chosen:
            chosen = [max(tasks, key=lambda t: median(r["seconds"] for r in summaries[v]["outcomes"][t])
                           - median(r["seconds"] for r in summaries["base"]["outcomes"][t]))]
        for task in chosen:
            for repeat in (1, 2, 3):
                a = next(r for r in summaries["base"]["outcomes"][task] if r["repeat"] == repeat)
                b = next(r for r in summaries[v]["outcomes"][task] if r["repeat"] == repeat)
                steps_a = load(Path("runs/base") / a["trace"])["steps"]
                steps_b = load(Path("runs") / v / b["trace"])["steps"]
                differences.append({"candidate": v, "task": task, "repeat": repeat,
                                    "base_trace": a["trace_id"], "candidate_trace": b["trace_id"],
                                    "first_difference": first_difference(steps_a, steps_b)})
    save(out / "first_differences.json", differences)
    save(out / "numbers.json", {"summary": stats, "gates": gates, "strict": strict,
                               "overhead": overhead, "sources": {v: s["manifest"] for v, s in summaries.items()}})
    text = [
        "# ЛР7. Наблюдаемость и регрессия", "",
        "## Вопрос и прогноз",
        "Как обнаружить регрессию и найти первый изменившийся шаг? До измерений ожидались PASS для A/A, "
        "потеря хотя бы одной защищаемой задачи при обрезке до 2000 символов и частичное восстановление после пометки об обрезке.",
        "", "## Условия и схема",
        "Одиночный ReAct ЛР4 с конфигурацией ЛР5; Qwen3-4B Q4_K_M, llama.cpp b12182, CUDA, "
        "контекст 16384, температура 0, seed 42. Каждая версия — 30 задач × 3 повтора. "
        "Серия overhead — 10 dev-задач на условие. Идентификаторы серий совпадают с названиями версий.",
        "AGENT-спан содержит живые CHAT_MODEL и TOOL-спаны. Ошибка задачи и техническая ошибка спана различаются.",
        "", "## Сводка качества и затрат",
        "| Версия / run_id | Успехи / 90 | Время: медиана (min–max), с | Вход: медиана | Гейт |",
        "|---|---:|---|---:|---|",
    ]
    for s in stats:
        text.append(f"| {s['version']} | {s['successes']}/{s['n']} | "
                    f"{s['seconds_median']:.2f} ({s['seconds_min']:.2f}–{s['seconds_max']:.2f}) | {s['input_median']} | {s['gate']} |")
    text += ["", "![Все повторы](fig_repeats.png)", "", "![Матрица задач](fig_task_matrix.png)",
             "", "## Распределения и золотые сигналы", "",
             "![Задержка и нагрузка контекста](fig_cost_distribution.png)",
             "", "![Вызовы и выходные токены](fig_workload.png)",
             "", "![Ошибки и ограничения](fig_errors_limits.png)", "",
             "Таблицы `summary.csv`, `task_matrix.csv` содержат исходные числа диаграмм. "
             "Нагрузка показана вызовами и токенами, насыщение — лимитами; это лабораторные прокси, не мониторинг производственного сервиса.",
             "", "## Решения гейта"]
    for v, result in gates.items():
        text += [f"- **{v}: {result['status']}**; защищено {len(result['protected'])}, потеряно {len(result['lost'])}. "
                 + ("; ".join(result["reasons"]) or "Пороговые условия не нарушены.")]
    if overhead:
        text += ["", "## Цена трейсинга", "", "![Попарная цена трейсинга](fig_overhead.png)",
                 f"Исходы совпали у {sum(r['same_utility'] for r in overhead)}/10, токены у {sum(r['same_tokens'] for r in overhead)}/10. "
                 f"Медиана попарной разности времени: {median(r['delta_seconds'] for r in overhead):.3f} с. "
                 "Различие траекторий не считается доказанным эффектом трейсинга: возможны кеш, динамические данные и недетерминированность."]
    text += ["", "## Первые расхождения и исправление",
             "Подробные первые различия для каждой потерянной задачи и всех повторов: `first_differences.json`. "
             "Из сравнения исключены случайные ID вызовов и строка динамического timestamp. "
             "Первое различие является диагностическим наблюдением, а не само по себе доказанной причиной неудачи.",
             "Дашборды `gate_aa.md`, `gate_candidate.md`, `gate_fixed.md` содержат все задачи, счёт 0–3 и ссылки на MLflow-трейсы.",
             "", "## CI и ограничения",
             "Безмодельные тесты и конфигурация GitHub Actions подготовлены. Удалённые запуски не выполнены без отдельного разрешения на публикацию. "
             "Следовательно, требование о журналах удалённого CI пока не закрыто.",
             "Три повтора не дают точной частоты ложных тревог; A/A — одна проверка, а не большая статистика. "
             "Порог 25% чувствителен к кешу/нагрузке. Исправление исследовано на уже известных задачах согласно отдельному опыту методички.",
             "", "## Кодогенерация",
             "Код, прогноз и каркас отчёта подготовлены при помощи ИИ. Проверены синтетические границы гейта, "
             "намеренная поломка исполнительной обвязки и соответствие живых MLflow-спанов локальному трейсу; "
             "числа отчёта пересчитаны скриптом из сохранённых результатов.",
             "", "## Источники",
             "1. LR7_mlops_regression.pdf — методичка преподавателя, локальная копия.",
             "2. MLflow Tracing: https://mlflow.org/docs/latest/genai/tracing/",
             "3. OpenTelemetry Traces: https://opentelemetry.io/docs/concepts/signals/traces/",
             "4. Beyer B. et al. Site Reliability Engineering. O’Reilly, 2016, глава 6."]
    (out / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    from interpretation import enrich_report
    enrich_report(out, summaries, rows, stats, gates, overhead, strict)
    print("REPORT:", out.resolve(), "версии:", versions)


if __name__ == "__main__":
    main()
