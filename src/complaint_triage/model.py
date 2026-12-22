"""Routing with calibrated confidence, and the baseline classifier."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .dataset import Complaint
from .text import clean, too_short


@dataclass(frozen=True)
class Costs:
    """Relative costs. The defaults are assumptions; see docs/design.md."""

    wrong: float = 10.0
    review: float = 1.0


@dataclass(frozen=True)
class Decision:
    routed_to: str | None  # None means a person decides
    reason: str
    suggestions: list[tuple[str, float]]
    evidence: list[str] = field(default_factory=list)


def choose_threshold(confidence: np.ndarray, correct: np.ndarray, costs: Costs) -> float:
    """The confidence at which routing alone starts, chosen for the lowest total cost.

    A complaint is routed when its confidence is at or above the result. A result above 1
    means every complaint goes to a person. Ties go to the higher, more careful threshold.
    """
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    wrong = np.cumsum(~correct[order])
    routed = np.arange(1, len(ranked) + 1)
    cost = wrong * costs.wrong + (len(ranked) - routed) * costs.review
    # Equal confidences cannot be separated, so only the last of each run is a real choice.
    is_last = np.append(ranked[1:] != ranked[:-1], True)
    best_cost, best = len(ranked) * costs.review, 1.01
    for c, value in zip(cost[is_last], ranked[is_last], strict=True):
        if c < best_cost:
            best_cost, best = c, float(value)
    return best


class TriageModel(ABC):
    """Everything around a classifier: calibration, the threshold and the decision.

    A subclass supplies the classifier, so different models are compared on equal terms.
    """

    topics: np.ndarray  # sorted

    def __init__(self) -> None:
        self.train_topics: np.ndarray | None = None
        self.mix_shift: np.ndarray | None = None
        self.scale = 1.0
        self.threshold = 1.01  # until one is chosen, everything goes to a person

    @abstractmethod
    def learn(self, train: list[Complaint]) -> None:
        """Train the classifier and set `topics`."""

    @abstractmethod
    def raw_scores(self, cleaned: list[str]) -> np.ndarray:
        """Uncalibrated scores (logits), one column per entry in `topics`."""

    def evidence(self, cleaned: str, topic: str, count: int = 5) -> list[str]:
        """Words behind a topic, or nothing if the model cannot say."""
        return []

    def fit(self, train: list[Complaint], calibrate: list[Complaint]) -> "TriageModel":
        self.learn(train)
        unseen = {c.topic for c in calibrate} - set(self.topics)
        if unseen:
            raise ValueError(f"topics missing from training: {sorted(unseen)}")
        self.train_topics = self._count(train)
        self.calibrate(calibrate)
        return self

    def _count(self, complaints: list[Complaint]) -> np.ndarray:
        """Complaints per topic, plus one so that no topic is ever impossible."""
        found = np.array([c.topic for c in complaints])
        return np.array([(found == topic).sum() + 1.0 for topic in self.topics])

    def calibrate(self, recent: list[Complaint], correct_mix: bool = True) -> None:
        """Fit confidence to recent complaints without retraining the classifier.

        First correct for topics that became more or less common since training, then find
        the single scale (temperature) that makes the stated confidence most accurate.
        """
        now = self._count(recent)
        shift = np.log(now / now.sum()) - np.log(self.train_topics / self.train_topics.sum())
        self.mix_shift = shift if correct_mix else np.zeros_like(shift)
        scores = self._scores([c.text for c in recent])
        actual = np.searchsorted(self.topics, [c.topic for c in recent])
        rows = np.arange(len(recent))

        def loss(log_scale: float) -> float:
            return -log_softmax(scores * np.exp(log_scale), axis=1)[rows, actual].mean()

        self.scale = float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))

    def _scores(self, cleaned: list[str]) -> np.ndarray:
        return log_softmax(self.raw_scores(cleaned), axis=1) + self.mix_shift

    def set_threshold(self, held_out: list[Complaint], costs: Costs) -> float:
        probabilities = self.probabilities([c.text for c in held_out])
        predicted = self.topics[probabilities.argmax(axis=1)]
        correct = predicted == np.array([c.topic for c in held_out])
        self.threshold = choose_threshold(probabilities.max(axis=1), correct, costs)
        return self.threshold

    def probabilities(self, cleaned: list[str]) -> np.ndarray:
        """Calibrated probabilities, one column per entry in `topics`."""
        if self.mix_shift is None:
            raise RuntimeError("the model is not trained")
        return np.exp(log_softmax(self._scores(cleaned) * self.scale, axis=1))

    def decide(self, text: str) -> Decision:
        cleaned = clean(text)
        if too_short(cleaned):
            return Decision(None, "too little text", [])
        row = self.probabilities([cleaned])[0]
        top = np.argsort(-row)[:3]
        suggestions = [(str(self.topics[i]), round(float(row[i]), 4)) for i in top]
        best = suggestions[0][0]
        confident = row[top[0]] >= self.threshold
        return Decision(
            routed_to=best if confident else None,
            reason="confident" if confident else "below threshold",
            suggestions=suggestions,
            evidence=self.evidence(cleaned, best),
        )


class LinearModel(TriageModel):
    """The baseline: TF-IDF and logistic regression."""

    def __init__(self, min_df: int = 5, max_features: int = 200_000, alpha: float = 0.3):
        super().__init__()
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=min_df, max_features=max_features, sublinear_tf=True
        )
        self.classifier = LogisticRegression(alpha=alpha, max_iter=500, tol=1e-3)

    def learn(self, train: list[Complaint]) -> None:
        self.classifier.fit(
            self.vectorizer.fit_transform([c.text for c in train]), [c.topic for c in train]
        )
        self.topics = self.classifier.classes_

    def raw_scores(self, cleaned: list[str]) -> np.ndarray:
        return self.classifier.decision_function(self.vectorizer.transform(cleaned))

    @cached_property
    def _words(self) -> np.ndarray:
        return self.vectorizer.get_feature_names_out()

    def evidence(self, cleaned: str, topic: str, count: int = 5) -> list[str]:
        """Words that raised this topic's score most, relative to the average topic."""
        row = self.vectorizer.transform([cleaned])
        column = list(self.topics).index(topic)
        weights = self.classifier.coef_[:, row.indices]
        pull = row.data * (weights[column] - weights.mean(axis=0))
        return [str(self._words[row.indices[i]]) for i in np.argsort(-pull)[:count] if pull[i] > 0]
