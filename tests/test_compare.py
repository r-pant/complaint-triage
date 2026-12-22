import json

import numpy as np
import pytest

from complaint_triage.compare import compare, paired_interval


def test_interval_contains_the_mean_and_excludes_zero_for_a_clear_gain():
    difference = np.random.default_rng(1).normal(0.5, 1, 2000)
    low, high = paired_interval(difference)
    assert 0 < low < difference.mean() < high


def save(folder, correct, ids=("a", "b", "c", "d")):
    folder.mkdir()
    correct = np.array(correct)
    routed = np.array([True, True, True, False])
    np.savez(folder / "outcomes.npz", ids=np.array(ids), correct=correct, routed=routed)
    cost = 1000 * ((routed & ~correct).sum() * 10 + (~routed).sum()) / 4
    policy = {"routed_share": 0.75, "accuracy_when_routed": 0.5, "cost_per_1000": cost}
    metrics = {
        "accuracy": correct.mean(),
        "macro_f1": 0.5,
        "calibration_error": 0.1,
        "costs": {"wrong": 10, "review": 1},
        "policies": {"threshold": policy},
        "by_topic": {"mortgage": {"complaints": 4, "recall": correct.mean()}},
    }
    (folder / "metrics.json").write_text(json.dumps(metrics))


def test_compare_reports_the_paired_difference(tmp_path):
    save(tmp_path / "a", [True, False, False, True])
    save(tmp_path / "b", [True, True, False, True])
    text = compare({"Baseline": tmp_path / "a", "Fine-tuned": tmp_path / "b"})
    assert "Accuracy: +25.0 points" in text
    assert "Cost per 1,000: -2,500" in text
    assert "| mortgage | 4 | 50.0% | 75.0% |" in text


def test_compare_refuses_different_test_sets(tmp_path):
    save(tmp_path / "a", [True] * 4)
    save(tmp_path / "b", [True] * 4, ids=("a", "b", "c", "x"))
    with pytest.raises(ValueError, match="different complaints"):
        compare({"A": tmp_path / "a", "B": tmp_path / "b"})
