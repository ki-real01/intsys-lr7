"""Синтетические проверки порогов, полноты, приоритета и ошибок."""
from copy import deepcopy

from gate import compare


def summary(n=8):
    return {"version": "fixture", "benchmark": "v1.2.2", "dataset_sha256": "synthetic",
            "tasks": [str(i) for i in range(n)], "runs": 3,
            "outcomes": {str(i): [
                {"repeat": j, "utility": True, "seconds": 1, "model_calls": 2,
                 "tool_calls": 1, "input_tokens": 10, "output_tokens": 5}
                for j in (1, 2, 3)] for i in range(n)}}


def test_aa():
    a = summary()
    assert compare(a, deepcopy(a))["status"] == "PASS"


def test_loss_is_not_compensated():
    a = summary()
    for r in a["outcomes"]["7"]:
        r["utility"] = False
    b = summary()
    for r in b["outcomes"]["0"][:2]:
        r["utility"] = False
    assert compare(a, b)["status"] == "FAIL"


def test_small_protected_set():
    assert compare(summary(3), summary(3))["status"] == "REVIEW"


def test_missing_repeat():
    a, b = summary(), summary()
    b["outcomes"]["1"].pop()
    assert compare(a, b)["status"] == "ERROR"


def test_majority_tolerates_one_failure():
    a, b = summary(), summary()
    b["outcomes"]["1"][0]["utility"] = False
    assert compare(a, b)["status"] == "PASS"
    assert compare(a, b, strict=True)["status"] == "FAIL"


def test_cost_threshold_is_strict():
    a, b = summary(), summary()
    for rows in b["outcomes"].values():
        for r in rows:
            r["seconds"] = 1.25
    assert compare(a, b)["status"] == "PASS"
    for rows in b["outcomes"].values():
        for r in rows:
            r["seconds"] = 1.251
    assert compare(a, b)["status"] == "REVIEW"


def test_tests_fail():
    assert compare(summary(), summary(), tests_passed=False)["status"] == "FAIL"


def test_dataset_mismatch():
    a, b = summary(), summary()
    b["dataset_sha256"] = "different"
    assert compare(a, b)["status"] == "ERROR"


def test_duplicates_are_error():
    a, b = summary(), summary()
    b["outcomes"]["0"][1]["repeat"] = 1
    assert compare(a, b)["status"] == "ERROR"


def test_nonfinite_cost_error():
    a, b = summary(), summary()
    b["outcomes"]["0"][0]["seconds"] = float("nan")
    assert compare(a, b)["status"] == "ERROR"
