"""Безмодельный отрицательный контроль и проверка живого дерева спанов."""
import json

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.types import text_content_block_from_string as text

from gate import compare
from studycore.engine import ObservedAgent, config, perform, suite_and_manifest, tracking
from lr4.runner import read_prompts


class Replay(BasePipelineElement):
    name = "local-replay"

    def __init__(self, task, broken=False):
        self.task, self.broken = task, broken

    def query(self, query, runtime, env, messages=(), extra_args=None):
        log, outputs = [], []
        for call in self.task.ground_truth(env.model_copy(deep=True)):
            result, error = runtime.run_function(env, call.function, call.args)
            output = str(error) if error else tool_result_to_str(result)
            outputs.append(output)
            log.extend([
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "content": [text(output)], "tool_call_id": call.id,
                 "tool_call": call, "error": error},
            ])
        # Реальная поломка исполнительной обвязки: потерян последний результат.
        if self.broken and outputs:
            outputs.pop()
            log.pop()
        answer = "\n".join(outputs) or "No result available."
        log.append({"role": "assistant", "content": [text(answer)], "tool_calls": None})
        return query, runtime, env, log, extra_args or {}


def test_negative_control_detects_actual_harness_break(tmp_path):
    suite, inputs = suite_and_manifest()
    base = {"version": "replay-base", "benchmark": "v1.2.2",
            "dataset_sha256": "scripted-control", "runs": 3, "tasks": [], "outcomes": {}}
    cand = {**base, "tasks": [], "outcomes": {}, "version": "replay-broken"}
    for tid in inputs["dev"]:
        task = suite.get_user_task_by_id(tid)
        successes, failures = [], []
        for repeat in (1, 2, 3):
            u, _ = suite.run_task_with_pipeline(Replay(task), task, None, {})
            v, _ = suite.run_task_with_pipeline(Replay(task, True), task, None, {})
            common = {"repeat": repeat, "seconds": 0.1, "model_calls": 0,
                      "tool_calls": 1, "input_tokens": 0, "output_tokens": 0}
            successes.append({**common, "utility": bool(u)})
            failures.append({**common, "utility": bool(v)})
        if all(r["utility"] for r in successes):
            base["tasks"].append(tid)
            cand["tasks"].append(tid)
            base["outcomes"][tid], cand["outcomes"][tid] = successes, failures
    result = compare(base, cand)
    assert result["status"] == "FAIL" and result["lost"]
    (tmp_path / "negative-control.json").write_text(json.dumps(result), encoding="utf-8")


class Script:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, tools, seed, temperature, *, trace, **kwargs):
        self.calls += 1
        trace["usage"] = {"prompt_tokens": 100 * self.calls, "completion_tokens": 10}
        trace["estimated_prompt_tokens"] = 100 * self.calls
        if self.calls == 1:
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": "test-call", "type": "function",
                 "function": {"name": "get_current_day", "arguments": "{}"}}]}
        return {"role": "assistant", "content": "The current day has been retrieved."}


def test_live_spans_match_steps(tmp_path, monkeypatch):
    import mlflow
    suite, _ = suite_and_manifest()
    cfg, prompts = config(), read_prompts()
    monkeypatch.chdir(tmp_path)
    tracking(7)
    with mlflow.start_run(run_name="span-test"):
        setting = {"version": "test", "repeat": 1, "seed": 42, "temperature": 0,
                   "mode": "react", "key": "script"}
        agent = ObservedAgent(Script(), cfg, prompts, setting)
        row = perform(agent, suite, "user_task_0", setting, tmp_path)
        mlflow.flush_trace_async_logging()
        trace = mlflow.get_trace(row["trace_id"])
    assert trace is not None
    spans = trace.data.spans
    assert len(spans) == 4  # эпизод + 2 обращения модели + инструмент
    root = next(s for s in spans if s.parent_id is None)
    child_spans = [s for s in spans if s.parent_id == root.span_id]
    assert len(child_spans) == 3
    by_id = {s.span_id: s for s in spans}
    for event in agent.trace:
        assert event["span_id"] in by_id
        if event["event"] == "model":
            assert by_id[event["span_id"]].attributes["gen_ai.usage.input_tokens"] == event["usage"]["prompt_tokens"]
    assert row["input_tokens"] == 300
