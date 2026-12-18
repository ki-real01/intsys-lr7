"""Оценка версии на AgentDojo. Только локальный сервер, три повтора."""
import argparse
import json
import traceback
from pathlib import Path

from filelock import FileLock
from lr4.runner import read_prompts
from studycore.engine import (
    ObservedAgent, append, clean_commit, config, digest, load, local_model, perform,
    records, save, suite_and_manifest, tracking, verify_origin, version_manifest,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=["base", "aa", "candidate", "fixed", "second", "overhead_on", "overhead_off"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    verify_origin()
    suite, inputs = suite_and_manifest()
    if args.prepare:
        save("data/manifest.json", inputs)
        return
    if load("data/manifest.json") != inputs:
        raise ValueError("Данные отличаются от манифеста")
    overhead = args.version.startswith("overhead")
    if not overhead and not args.debug and args.runs != 3:
        raise ValueError("В итоговой версии нужны три повтора")
    if args.limit and not args.debug:
        raise ValueError("--limit разрешён только в отладке")
    if overhead and args.runs != 1:
        raise ValueError("Цена трейсинга: один повтор")
    commit = clean_commit(args.debug)
    cfg = config()
    transform = {"candidate": "truncate", "fixed": "marked", "second": "short"}.get(args.version, "base")
    tracing = args.version != "overhead_off"
    tasks = inputs["dev" if args.debug or overhead else "holdout"]
    if args.limit:
        tasks = tasks[:args.limit]
    scope = "dev" if args.debug or overhead else "holdout"
    directory = Path("runs_debug" if args.debug else "runs") / args.version
    directory.mkdir(parents=True, exist_ok=True)
    manifest = version_manifest(args.version, cfg, inputs, commit, transform)
    fingerprint = digest({"manifest": manifest, "tasks": tasks, "runs": args.runs, "tracing": tracing})
    with FileLock(str(directory) + ".lock", timeout=0):
        metadata_path = directory / "metadata.json"
        meta = load(metadata_path) if metadata_path.exists() else {"fingerprint": fingerprint}
        if meta["fingerprint"] != fingerprint:
            raise ValueError("Нельзя продолжить серию с изменённой версией")
        if meta.get("status") == "completed":
            print(args.version, "уже завершена")
            return
        save(directory / "version.json", manifest)
        save(directory / "config.yaml.json", cfg)
        settings = [
            {"version": args.version, "task": task, "repeat": repeat,
             "mode": "react", "temperature": 0, "seed": cfg["seed"],
             "key": f"{task}-r{repeat}", "scope": scope, "tracing": tracing}
            for repeat in range(1, args.runs + 1) for task in tasks
        ]
        completed = {r["key"] for r in records(directory / "results.jsonl")}
        if not completed <= {s["key"] for s in settings}:
            raise ValueError("Неизвестные ключи")
        meta.update(status="running", git_commit=commit, planned=len(settings), version=args.version)
        save(metadata_path, meta)
        mlflow = tracking(7)
        active = mlflow.start_run(run_id=meta["mlflow_run_id"]) if meta.get("mlflow_run_id") else mlflow.start_run(run_name=args.version)
        meta["mlflow_run_id"] = active.info.run_id
        save(metadata_path, meta)
        mlflow.set_tags({"lab": 7, "commit": commit, "version": args.version, "model": cfg["server"]["model"]})
        mlflow.log_params({"transform": transform, "runs": args.runs, "scope": scope, "tracing": tracing})
        client = None
        try:
            client = local_model(cfg)
            meta["server_props"] = client.http.get("/props").json()
            save(metadata_path, meta)
            for setting in settings:
                if setting["key"] in completed:
                    continue
                agent = ObservedAgent(client, cfg, read_prompts(), setting, tracing, transform)
                row = perform(agent, suite, setting["task"], setting, directory)
                append(directory / "results.jsonl", row)
                print(args.version, setting["key"], int(row["utility"]), row["reason"], round(row["seconds"], 2), flush=True)
            mlflow.flush_trace_async_logging()
            rows = records(directory / "results.jsonl")
            if len(rows) != len(settings) or len({r["key"] for r in rows}) != len(rows):
                raise ValueError("Неполная или дублированная серия")
            summary = {
                "version": args.version, "benchmark": inputs["benchmark"], "scope": scope,
                "dataset_sha256": digest(inputs), "tasks": tasks, "runs": args.runs,
                "manifest": manifest, "manifest_sha256": digest(manifest),
                "experiment_id": active.info.experiment_id,
                "outcomes": {t: [r for r in rows if r["task"] == t] for t in tasks},
            }
            save(directory / "summary.json", summary)
            if not args.debug:
                save(Path("eval") / args.version / "summary.json", summary)
                save(Path("eval") / args.version / "manifest.json", manifest)
            mlflow.log_metrics({"successes": sum(r["utility"] for r in rows), "n": len(rows)})
            mlflow.log_artifacts(str(directory))
            meta["status"] = "completed"
        except BaseException:
            meta.update(status="failed", traceback=traceback.format_exc())
            raise
        finally:
            save(metadata_path, meta)
            if client:
                client.http.close()
            mlflow.end_run(status="FINISHED" if meta["status"] == "completed" else "FAILED")


if __name__ == "__main__":
    main()
