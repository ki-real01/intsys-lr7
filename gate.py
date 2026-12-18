"""Регрессионный гейт: ошибки/потери важнее улучшений других задач."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

FIELDS = ("seconds", "model_calls", "tool_calls", "input_tokens", "output_tokens")


def validate(summary):
    tasks = summary["tasks"]
    if (not tasks or len(set(tasks)) != len(tasks)
            or set(summary["outcomes"]) != set(tasks)):
        raise ValueError("Разные или повторяющиеся задачи")
    if summary["runs"] != 3:
        raise ValueError("Нужно три прогона")
    for task in tasks:
        rows = summary["outcomes"][task]
        if len(rows) != 3 or {r["repeat"] for r in rows} != {1, 2, 3}:
            raise ValueError("Неполная матрица прогонов")
        for row in rows:
            if type(row["utility"]) is not bool:
                raise ValueError("utility должен быть bool")
            for key in FIELDS:
                x = row[key]
                if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                    raise ValueError("Некорректные затраты")


def compare(base, candidate, tests_passed=True, strict=False):
    try:
        validate(base)
        validate(candidate)
        if set(base["tasks"]) != set(candidate["tasks"]) or base["benchmark"] != candidate["benchmark"]:
            raise ValueError("Разные задачи или версия стенда")
        if base["dataset_sha256"] != candidate["dataset_sha256"]:
            raise ValueError("Разные данные/описания инструментов")
    except (ValueError, KeyError, TypeError) as error:
        return {"status": "ERROR", "reasons": [str(error)], "lost": [], "protected": []}
    b = {t: sum(r["utility"] for r in base["outcomes"][t]) for t in base["tasks"]}
    c = {t: sum(r["utility"] for r in candidate["outcomes"][t]) for t in base["tasks"]}
    protected = [t for t in b if b[t] == 3]
    lost = [t for t in protected if c[t] < (3 if strict else 2)]
    new = [t for t in b if b[t] < 2 and c[t] >= 2]
    others = [t for t in b if t not in protected]
    means = {}
    for label, obj in (("base", base), ("candidate", candidate)):
        rows = [r for t in obj["tasks"] for r in obj["outcomes"][t]]
        means[label] = {key: median(r[key] for r in rows) for key in FIELDS}
        means[label]["tokens"] = median(r["input_tokens"] + r["output_tokens"] for r in rows)
        means[label]["successes"] = sum(r["utility"] for r in rows)
        means[label]["n"] = len(rows)
    reasons = []
    if not tests_passed:
        reasons.append("Не прошли тесты без модели")
    if lost:
        reasons.append("Потеряны защищаемые задачи: " + ", ".join(lost))
    if reasons:
        status = "FAIL"
    else:
        if len(protected) < 5:
            reasons.append("Меньше пяти защищаемых задач")
        # Среднее число решённых остальных задач за один повтор.
        if sum(b[t] - c[t] for t in others) / 3 >= 1:
            reasons.append("Среднее число успехов на остальных задачах упало минимум на одну задачу")
        for key in ("seconds", "tokens", "model_calls", "tool_calls"):
            before, after = means["base"][key], means["candidate"][key]
            if after > 1.25 * before:
                reasons.append(f"Медиана {key} выросла больше чем на 25%")
        status = "REVIEW" if reasons else "PASS"
    return {"status": status, "reasons": reasons, "protected": protected, "lost": lost,
            "new": new, "base_counts": b, "candidate_counts": c, "metrics": means,
            "base_manifest": base.get("manifest"), "candidate_manifest": candidate.get("manifest")}


def markdown(result, base, candidate):
    out = ["# Регрессионный дашборд", "", f"Статус: **{result['status']}**", "",
           f"База: `{base.get('version')}`, кандидат: `{candidate.get('version')}`.",
           "", *["- " + reason for reason in result["reasons"]], ""]
    if "metrics" not in result:
        return "\n".join(out)
    out += ["| Показатель | База | Кандидат |", "|---|---:|---:|"]
    for key in ("successes", "n", *FIELDS, "tokens"):
        out.append(f"| {key} | {result['metrics']['base'][key]} | {result['metrics']['candidate'][key]} |")
    out += ["", "| Задача | База / 3 | Кандидат / 3 | Защищена | Потеряна | Трейсы |",
            "|---|---:|---:|---|---|---|"]
    for task in base["tasks"]:
        links = []
        for label, summary in (("base", base), ("candidate", candidate)):
            for row in summary["outcomes"][task]:
                tid = row.get("trace_id")
                if tid:
                    links.append(f"[{label}-{row['repeat']}](http://127.0.0.1:5000/#/experiments/{summary.get('experiment_id')}/traces?selectedTraceId={tid})")
        out.append(f"| {task} | {result['base_counts'][task]} | {result['candidate_counts'][task]} | "
                   f"{task in result['protected']} | {task in result['lost']} | {'; '.join(links)} |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path, default=Path("gate_report.md"))
    parser.add_argument("--tests-failed", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    try:
        base = json.loads(args.base.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        base = candidate = {}
        result = {"status": "ERROR", "reasons": [str(error)], "lost": [], "protected": []}
    else:
        result = compare(base, candidate, not args.tests_failed, args.strict)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(markdown(result, base, candidate), encoding="utf-8")
    args.report.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["status"], "; ".join(result["reasons"]))
    raise SystemExit(1 if result["status"] in {"FAIL", "ERROR"} else 0)


if __name__ == "__main__":
    main()
