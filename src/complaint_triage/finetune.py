"""Fine-tune a small pretrained language model for the same task."""

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .dataset import Complaint
from .model import TriageModel

# Google's original upload is only in a format that can run code when loaded. This commit is
# Hugging Face's automatic conversion of the same weights to safetensors.
BASE = "google/bert_uncased_L-4_H-512_A-8"
REVISION = "c506ed879334e32a2df629e5bf3d3da186e2fe58"


class LanguageModel(TriageModel):
    """Trains in resumable steps, so an interrupted run continues where it stopped."""

    def __init__(
        self,
        base: str = BASE,
        revision: str | None = None,
        max_tokens: int = 256,
        epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        checkpoint: Path | None = None,
        save_every: int = 250,
        seed: int = 0,
    ):
        super().__init__()
        self.base = base
        self.revision = revision or (REVISION if base == BASE else None)
        self.max_tokens = max_tokens
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.checkpoint = checkpoint
        self.save_every = save_every
        self.seed = seed
        self._cache: dict[str, np.ndarray] = {}

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_cache": {}}

    def _encode(self, texts: list[str]) -> list[list[int]]:
        return self.tokenizer(texts, truncation=True, max_length=self.max_tokens)["input_ids"]

    def _forward(self, batch: list[list[int]]) -> torch.Tensor:
        width = max(map(len, batch))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([row + [pad] * (width - len(row)) for row in batch])
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in batch])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return self.network(input_ids=ids, attention_mask=mask).logits.float()

    def _batches(self, lengths: list[int]) -> list[list[int]]:
        """Every example once per epoch, in random order but beside others of similar length."""
        rng = random.Random(self.seed)
        batches = []
        for _ in range(self.epochs):
            order = list(range(len(lengths)))
            rng.shuffle(order)
            epoch = []
            span = self.batch_size * 50
            for start in range(0, len(order), span):
                block = sorted(order[start : start + span], key=lengths.__getitem__)
                epoch += [
                    block[i : i + self.batch_size] for i in range(0, len(block), self.batch_size)
                ]
            rng.shuffle(epoch)
            batches += epoch
        return batches

    def learn(self, train: list[Complaint]) -> None:
        torch.manual_seed(self.seed)
        self._cache.clear()
        self.topics = np.unique([c.topic for c in train])
        self.tokenizer = AutoTokenizer.from_pretrained(self.base, revision=self.revision)
        self.network = AutoModelForSequenceClassification.from_pretrained(
            self.base,
            revision=self.revision,
            num_labels=len(self.topics),
            dtype=torch.float32,
            use_safetensors=True,
        )
        encoded = self._encode([c.text for c in train])
        labels = torch.tensor(np.searchsorted(self.topics, [c.topic for c in train]))
        batches = self._batches([len(row) for row in encoded])

        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.learning_rate, weight_decay=0.01
        )
        warmup = max(1, len(batches) // 20)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: min((step + 1) / warmup, (len(batches) - step) / len(batches)),
        )
        # A checkpoint only fits the run that wrote it.
        run = [
            self.base,
            self.revision,
            self.max_tokens,
            self.epochs,
            self.batch_size,
            self.learning_rate,
        ]
        run += [self.seed, len(train), len(batches)]
        start = 0
        if self.checkpoint and self.checkpoint.exists():
            saved = torch.load(self.checkpoint, weights_only=True)
            if saved["run"] != run:
                raise ValueError(f"{self.checkpoint} is from a different run; delete it first")
            self.network.load_state_dict(saved["network"])
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["schedule"])
            start = saved["step"]

        self.network.train()
        began, recent = time.monotonic(), []
        for step in range(start, len(batches)):
            torch.manual_seed(self.seed * 1_000_003 + step)  # same dropout after a resume
            batch = batches[step]
            loss = torch.nn.functional.cross_entropy(
                self._forward([encoded[i] for i in batch]), labels[batch]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            recent.append(loss.item())
            done = step + 1
            if done % self.save_every == 0 or done == len(batches):
                left = (time.monotonic() - began) / (done - start) * (len(batches) - done)
                print(
                    f"step {done}/{len(batches)} loss {np.mean(recent):.3f} "
                    f"about {left / 60:.0f} min left",
                    file=sys.stderr,
                    flush=True,
                )
                recent = []
                if self.checkpoint:
                    self._save(done, run, optimizer, schedule)
        self.network.eval()

    def _save(self, step: int, run: list, optimizer, schedule) -> None:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        partial = self.checkpoint.with_suffix(".part")
        torch.save(
            {
                "step": step,
                "run": run,
                "network": self.network.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
            },
            partial,
        )
        partial.replace(self.checkpoint)

    def raw_scores(self, cleaned: list[str]) -> np.ndarray:
        """Scores are remembered, because calibration and evaluation reuse the same texts."""
        new = list(dict.fromkeys(t for t in cleaned if t not in self._cache))
        encoded = self._encode(new) if new else []
        order = sorted(range(len(new)), key=lambda i: len(encoded[i]))
        with torch.inference_mode():
            for start in range(0, len(order), 64):
                batch = order[start : start + 64]
                for i, row in zip(
                    batch, self._forward([encoded[i] for i in batch]).numpy(), strict=True
                ):
                    self._cache[new[i]] = row
        return np.array([self._cache[t] for t in cleaned], dtype=np.float64)
