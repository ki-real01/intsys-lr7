"""Последовательная локальная серия. Удалённых публикаций и CI нет."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from studycore.engine import load
from gate import compare

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
root = Path(__file__).resolve().parent
os.chdir(root)
logdir = root / ".local"
logdir.mkdir(exist_ok=True)


def command(args, accepted=(0,), logfile=None):
    with (logdir / logfile).open("w", encoding="utf-8") if logfile else open(os.devnull, "w") as stream:
        result = subprocess.run(args, stdout=stream if logfile else None,
                                stderr=subprocess.STDOUT if logfile else None)
    if result.returncode not in accepted:
        raise SystemExit(f"Остановлено: {args}, exit={result.returncode}; log={logfile}")


command([sys.executable, "-m", "pytest", "tests", "-q",
         "--junitxml=.local/test-results.xml"], logfile="tests.log")
phases = ["overhead_off", "overhead_on", "base", "aa", "candidate"]
for name in phases:
    metadata = root / "runs" / name / "metadata.json"
    if metadata.exists() and load(metadata).get("status") == "completed":
        print("Сохранённая серия", name, "уже completed", flush=True)
        if name == "candidate":
            result = compare(load("eval/base/summary.json"), load("eval/candidate/summary.json"))
            phases.append("fixed" if result["lost"] else "second")
        continue
    print("Начата серия", name, flush=True)
    command([sys.executable, "eval.py", "--version", name, "--runs",
             "1" if name.startswith("overhead") else "3"], logfile=f"{name}.log")
    # Маленькие сводки фиксируются отдельно; исходы и трассы остаются вне Git.
    command(["git", "add", "-f", f"eval/{name}/summary.json", f"eval/{name}/manifest.json"])
    command(["git", "commit", "-m", f"LR7: preserve complete measured summary {name}"])
    print("Завершена серия", name, flush=True)
    if name == "candidate":
        result = compare(load("eval/base/summary.json"), load("eval/candidate/summary.json"))
        phases.append("fixed" if result["lost"] else "second")
command([sys.executable, "make_report.py"], logfile="report.log")
for name in ("aa", "candidate", "fixed", "second"):
    if not Path(f"eval/{name}/summary.json").exists():
        continue
    command([sys.executable, "gate.py", "eval/base/summary.json", f"eval/{name}/summary.json",
             "--report", f"report/ci-local-{name}.md"], accepted=(0, 1),
            logfile=f"ci-local-{name}.log")
command(["git", "add", "-f", "report"])
command(["git", "commit", "-m", "LR7: measured dashboards, tables and six informative figures"])
target = root / "lr7_artifacts.zip"
if target.exists():
    raise SystemExit("Архив уже существует — сохранён без перезаписи")
with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as archive:
    for folder in ("runs", "mlartifacts", "eval", "report", ".local"):
        for file in (root / folder).rglob("*"):
            if file.is_file() and not file.name.endswith(".lock"):
                archive.write(file, file.relative_to(root))
    archive.write(root / "mlflow.db", "mlflow.db")
print("LR7_COMPLETE", target, flush=True)
