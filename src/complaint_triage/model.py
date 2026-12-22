"""The baseline: TF-IDF and logistic regression, calibrated on later months."""

from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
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


class TriageModel:
    def __init__(self, min_df: int = 5, max_features: int = 200_000, alpha: float = 0.3):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=min_df, max_features=max_features, sublinear_tf=True
        )
        self.classifier = LogisticRegression(alpha=alpha, max_iter=500)
        self.calibrated: CalibratedClassifierCV | None = None
        self.threshold = 1.01  # until one is chosen, everything goes to a person

    @property
    def topics(self) -> np.ndarray:
        return self.classifier.classes_

    def fit(self, train: list[Complaint], calibrate: list[Complaint]) -> "TriageModel":
        self.classifier.fit(
            self.vectorizer.fit_transform([c.text for c in train]), [c.topic for c in train]
        )
        unseen = {c.topic for c in calibrate} - set(self.topics)
        if unseen:
            raise ValueError(f"topics missing from training: {sorted(unseen)}")
        self.calibrated = CalibratedClassifierCV(
            FrozenEstimator(self.classifier), method="temperature"
        )
        self.calibrated.fit(
            self.vectorizer.transform([c.text for c in calibrate]), [c.topic for c in calibrate]
        )
        return self

    def set_threshold(self, held_out: list[Complaint], costs: Costs) -> float:
        probabilities = self.probabilities([c.text for c in held_out])
        predicted = self.topics[probabilities.argmax(axis=1)]
        correct = predicted == np.array([c.topic for c in held_out])
        self.threshold = choose_threshold(probabilities.max(axis=1), correct, costs)
        return self.threshold

    def probabilities(self, cleaned: list[str]) -> np.ndarray:
        """Calibrated probabilities, one column per entry in `topics`."""
        if self.calibrated is None:
            raise RuntimeError("the model is not trained")
        return self.calibrated.predict_proba(self.vectorizer.transform(cleaned))

    def evidence(self, cleaned: str, topic: str, count: int = 5) -> list[str]:
        """Words that raised this topic's score most, relative to the average topic."""
        row = self.vectorizer.transform([cleaned])
        column = list(self.topics).index(topic)
        weights = self.classifier.coef_[:, row.indices]
        pull = row.data * (weights[column] - weights.mean(axis=0))
        names = self.vectorizer.get_feature_names_out()
        return [str(names[row.indices[i]]) for i in np.argsort(-pull)[:count] if pull[i] > 0]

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
