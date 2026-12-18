"""Проверка связи сводок с историческими манифестами без модели и MLflow."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from gate import validate


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def historical(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"])


def verify(path):
    summary = json.loads(path.read_text(encoding="utf-8"))
    validate(summary)
    manifest = summary["manifest"]
    if digest(manifest) != summary["manifest_sha256"]:
        raise ValueError(f"{path}: манифест повреждён")
    if digest(manifest["config"]) != manifest["config_sha256"]:
        raise ValueError(f"{path}: конфигурация повреждена")
    commit = manifest["git_commit"]
    if len(commit) != 40:
        raise ValueError("Нужен полный хеш коммита")
    origin = json.loads(historical(commit, "origin_lr4.json").decode("utf-8"))
    if digest(origin) != manifest["origin_sha256"]:
        raise ValueError("Манифест источника не совпадает с коммитом")
    for name, expected in origin["files"].items():
        if hashlib.sha256(historical(commit, name)).hexdigest() != expected:
            raise ValueError(f"Исходный файл {name} не совпадает")
    for key, expected in manifest["prompts_sha256"].items():
        value = historical(commit, f"prompts/{key}.txt").decode("utf-8").strip()
        if digest(value) != expected:
            raise ValueError(f"Промпт {key} не совпадает")
    data = json.loads(historical(commit, "data/manifest.json").decode("utf-8"))
    if digest(data) != summary["dataset_sha256"]:
        raise ValueError("Данные не совпадают с историческим коммитом")
    if digest(data["holdout"]) != manifest["tasks_sha256"]:
        raise ValueError("Список задач повреждён")
    if set(summary["tasks"]) != set(data["holdout"]):
        raise ValueError("В сводке не все 30 итоговых задач")
    return {"summary": str(path), "version": summary["version"], "commit": commit,
            "tasks": len(summary["tasks"]), "episodes": len(summary["tasks"]) * summary["runs"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.summaries:
        print(json.dumps(verify(path), ensure_ascii=False))


if __name__ == "__main__":
    main()
