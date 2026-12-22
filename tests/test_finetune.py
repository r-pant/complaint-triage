import joblib
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors  # noqa: E402
from transformers import (  # noqa: E402
    BertConfig,
    BertModel,
    PreTrainedTokenizerFast,
)

from complaint_triage import dataset, demo  # noqa: E402
from complaint_triage.finetune import LanguageModel  # noqa: E402
from complaint_triage.model import Costs  # noqa: E402

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]


@pytest.fixture(scope="module")
def parts():
    months = ["2025-10", "2025-11", "2025-12", "2026-01", "2026-03", "2026-04"]
    complaints, _ = dataset.prepare(demo.rows(months, per_month=150), per_month=1000)
    return dataset.Windows().split(complaints)


@pytest.fixture(scope="module")
def tiny(parts, tmp_path_factory):
    """An untrained toy model, so the tests need no download."""
    folder = tmp_path_factory.mktemp("tiny")
    words = sorted({w for part in parts.values() for c in part for w in c.text.split()})
    vocab = {w: i for i, w in enumerate(SPECIAL + words)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.normalizer = normalizers.Lowercase()
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    ).save_pretrained(folder)
    torch.manual_seed(0)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
    ).save_pretrained(folder)
    return str(folder)


def test_learns_and_survives_saving(parts, tiny, tmp_path):
    model = LanguageModel(tiny, epochs=12, batch_size=16, learning_rate=5e-3)
    model.fit(parts["train"], parts["calibrate"])
    model.set_threshold(parts["threshold"], Costs())
    texts = [c.text for c in parts["test"]]
    probabilities = model.probabilities(texts)
    predicted = model.topics[probabilities.argmax(axis=1)]
    assert np.mean(predicted == [c.topic for c in parts["test"]]) > 0.6

    joblib.dump(model, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    assert loaded._cache == {}
    np.testing.assert_allclose(loaded.probabilities(texts), probabilities, atol=1e-6)


def test_a_resumed_run_ends_the_same(parts, tiny, tmp_path, monkeypatch):
    def model(name):
        return LanguageModel(tiny, batch_size=16, checkpoint=tmp_path / name, save_every=5)

    whole = model("whole.pt")
    whole.learn(parts["train"])

    stopped = model("stopped.pt")
    save = stopped._save

    def save_then_stop(step, *rest):
        save(step, *rest)
        if step == 10:
            raise KeyboardInterrupt

    monkeypatch.setattr(stopped, "_save", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        stopped.learn(parts["train"])
    resumed = model("stopped.pt")
    resumed.learn(parts["train"])
    texts = [c.text for c in parts["test"]]
    np.testing.assert_allclose(resumed.raw_scores(texts), whole.raw_scores(texts), atol=1e-6)


def test_checkpoint_from_other_settings_is_refused(parts, tiny, tmp_path):
    path = tmp_path / "c.pt"
    LanguageModel(tiny, batch_size=16, checkpoint=path).learn(parts["train"])
    with pytest.raises(ValueError, match="different run"):
        LanguageModel(tiny, batch_size=8, checkpoint=path).learn(parts["train"])


def test_batches_cover_every_example_once_per_epoch(tiny):
    model = LanguageModel(tiny, batch_size=8, epochs=2)
    seen = [i for batch in model._batches([5] * 100) for i in batch]
    assert sorted(seen) == sorted([*range(100)] * 2)
