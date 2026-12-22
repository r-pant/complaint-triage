import csv
import json

import numpy as np
import pytest

from complaint_triage import dataset, demo
from complaint_triage.evaluate import calibration_error, evaluate, report
from complaint_triage.model import Costs, LinearModel, choose_threshold
from complaint_triage.queue import review, route_file

CLEAR = "My mortgage servicer lost my escrow payment and says I am late."
VAGUE = "They took money and refuse to explain the charge to me."


@pytest.fixture(scope="module")
def parts():
    months = ["2025-09", "2025-10", "2025-11", "2025-12", *(f"2026-0{m}" for m in range(1, 6))]
    complaints, _ = dataset.prepare(demo.rows(months), per_month=1000)
    return dataset.Windows().split(complaints)


@pytest.fixture(scope="module")
def model(parts):
    model = LinearModel(min_df=2).fit(parts["train"], parts["calibrate"])
    model.set_threshold(parts["threshold"], Costs())
    return model


def brute_force(confidence, correct, costs):
    def cost(t):
        routed = confidence >= t
        return (routed & ~correct).sum() * costs.wrong + (~routed).sum() * costs.review

    return min(cost(t) for t in [*confidence, 1.01]), cost


@pytest.mark.parametrize("seed", range(20))
def test_threshold_has_the_lowest_cost(seed):
    rng = np.random.default_rng(seed)
    confidence = rng.integers(1, 20, 60) / 20  # many ties
    correct = rng.random(60) < confidence
    costs = Costs(wrong=rng.integers(1, 20), review=1)
    lowest, cost = brute_force(confidence, correct, costs)
    assert cost(choose_threshold(confidence, correct, costs)) == lowest


def test_threshold_extremes():
    confidence = np.array([0.9, 0.6])
    assert choose_threshold(confidence, np.array([False, False]), Costs()) > 1
    assert choose_threshold(confidence, np.array([True, True]), Costs()) == 0.6


def test_untrained_model_routes_nothing():
    assert LinearModel().threshold > 1


def test_clear_complaint_is_routed_and_vague_one_goes_to_a_person(model):
    clear = model.decide(CLEAR)
    assert clear.routed_to == "mortgage"
    assert any("mortgage" in word or "escrow" in word for word in clear.evidence)
    vague = model.decide(VAGUE)
    assert vague.routed_to is None
    assert len(vague.suggestions) == 3


def test_short_text_goes_to_a_person_even_with_a_strong_word(model):
    assert model.decide("Mortgage!!").routed_to is None


def test_calibration_error():
    assert calibration_error(np.array([0.95, 0.95]), np.array([True, True])) == pytest.approx(0.05)


def test_evaluation_adds_up(model, parts):
    result = evaluate(model, parts["train"], parts["test"], Costs())
    n = result["test_complaints"]
    assert n == len(parts["test"])
    assert sum(t["complaints"] for t in result["by_topic"].values()) == n
    assert sum(m["complaints"] for m in result["by_month"].values()) == n
    policies = result["policies"]
    assert policies["review_everything"]["cost_per_1000"] == 1000
    assert policies["route_everything"]["accuracy_when_routed"] == result["accuracy"]
    assert policies["threshold"]["accuracy_when_routed"] > result["accuracy"]
    assert "Cost of each policy" in report(result, "t")


def test_route_then_review(model, tmp_path):
    source = tmp_path / "in.csv"
    with source.open("w", newline="") as out:
        csv.writer(out).writerows([["id", "text"], ["1", CLEAR], ["2", VAGUE], ["3", "Help"]])
    assert route_file(model, source, tmp_path) == (1, 2)

    decisions = tmp_path / "decisions.jsonl"
    answers = iter(["99", "1", "q"])
    assert (
        review(tmp_path / "review.jsonl", decisions, lambda _: next(answers), lambda _: None) == 1
    )
    saved = [json.loads(line) for line in decisions.read_text().splitlines()]
    assert [(d["id"], d["agreed_with_model"]) for d in saved] == [("2", True)]

    # Starting again offers only what is still waiting.
    shown = []
    review(tmp_path / "review.jsonl", decisions, lambda _: "q", shown.append)
    assert "1 of 1" in shown[0] and "Help" in shown[0]


def test_route_needs_the_right_columns(model, tmp_path):
    source = tmp_path / "in.csv"
    source.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="id and text"):
        route_file(model, source, tmp_path)


def test_mix_correction_helps_when_topics_become_rare(parts):
    """Train on a mix where one topic dominates, then test where it is rare."""

    def thin(complaints, topic, keep_one_in):
        seen = 0
        for c in complaints:
            seen += c.topic == topic
            if c.topic != topic or seen % keep_one_in == 0:
                yield c

    train = [c for c in parts["train"] if c.topic == "mortgage"] * 10 + list(
        thin(parts["train"], "mortgage", 1000)
    )
    recent = list(thin(parts["calibrate"], "mortgage", 10))
    later = list(thin(parts["test"], "mortgage", 10))
    model = LinearModel(min_df=2).fit(train, recent)
    corrected = evaluate(model, train, later, Costs())["accuracy"]
    model.calibrate(recent, correct_mix=False)
    assert corrected > evaluate(model, train, later, Costs())["accuracy"]
