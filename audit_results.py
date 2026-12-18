"""Проверка исходов и наличия живых трейсов; происхождение времени из MLflow."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from studycore.engine import load, records, save, tracking
from verify_summary import verify


def main():
    mlflow = tracking(7)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name("LR7")
    traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list",
                                  max_results=1000, include_spans=False, flush=True)
    ids = {trace.info.trace_id for trace in traces}
    checks, provenance, all_ids = [], [], []
    for name in ("overhead_off", "overhead_on", "base", "aa", "candidate", "fixed"):
        directory = Path("runs") / name
        meta = load(directory / "metadata.json")
        rs = records(directory / "results.jsonl")
        assert meta["status"] == "completed" and len(rs) == meta["planned"]
        assert len({r["key"] for r in rs}) == len(rs)
        if not name.startswith("overhead"):
            result = verify(Path("eval") / name / "summary.json")
            summary = load(Path("eval") / name / "summary.json")
            from_summary = {r["key"]: r for values in summary["outcomes"].values() for r in values}
            assert from_summary == {r["key"]: r for r in rs}
        else:
            result = {"version": name, "episodes": len(rs), "commit": meta["git_commit"]}
        expected = 0 if name == "overhead_off" else len(rs)
        recorded = [r["trace_id"] for r in rs if r["trace_id"]]
        assert len(recorded) == expected
        assert set(recorded) <= ids
        all_ids.extend(recorded)
        for r in rs:
            local = load(directory / r["trace"])
            assert local["episode"] == r
            usages = [s["usage"] for s in local["steps"] if "usage" in s]
            assert sum(s["prompt_tokens"] for s in usages) == r["input_tokens"]
            assert sum(s["completion_tokens"] for s in usages) == r["output_tokens"]
        # Один реальный трейс каждой версии: порядок, родители и токены.
        if recorded:
            row = next(r for r in rs if r["trace_id"])
            trace = mlflow.get_trace(row["trace_id"])
            by_id = {s.span_id: s for s in trace.data.spans}
            root = next(s for s in by_id.values() if s.parent_id is None)
            for event in load(directory / row["trace"])["steps"]:
                if event["event"] not in ("model", "tool"):
                    continue
                span = by_id[event["span_id"]]
                assert span.parent_id == root.span_id
                if "usage" in event:
                    assert span.attributes["gen_ai.usage.input_tokens"] == event["usage"]["prompt_tokens"]
        run = client.get_run(meta["mlflow_run_id"])
        def instant(t):
            return datetime.fromtimestamp(t / 1000, timezone.utc).isoformat()
        provenance.append({"run_id": name, "git_commit": meta["git_commit"],
                           "start_utc": instant(run.info.start_time),
                           "end_utc": instant(run.info.end_time), "time_source": "MLflow run timestamps",
                           "episodes": len(rs), "trace_ids": len(recorded)})
        checks.append({**result, "status": "verified", "mlflow_traces": len(recorded),
                       "technical_episode_errors": sum(r["status"] == "error" for r in rs)})
    assert len(set(all_ids)) == len(all_ids)
    save("report/audit.json", {"checks": checks, "distinct_final_traces": len(all_ids),
                               "database_traces_including_debug": len(ids)})
    with Path("report/provenance.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(provenance[0]))
        writer.writeheader()
        writer.writerows(provenance)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
