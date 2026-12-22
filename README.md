# Complaint triage

Sorts consumer complaints by topic, and sends the ones it is not sure about to a person.

*An independent project built from scratch on public or synthetic data. It is not the system I built professionally.*

**Problem.** A complaint has to reach the group that handles its topic. A model that routes everything sends some complaints to the wrong place without warning. This one routes only when its confidence is high enough to be worth the risk, and shows a person its three best guesses for the rest.

## Results

Measured on 24,000 real complaints from April to July 2026, all received after the training data:

| Policy | Routed without a person | Accuracy when routed | Cost per 1,000 |
| --- | --- | --- | --- |
| Baseline routes everything | 100% | 80.4% | 1,962 |
| A person reviews everything | 0% | n/a | 1,000 |
| Route only when confident: simple baseline | 47.0% | 95.7% | 733 |
| **Route only when confident: small language model** | **52.1%** | **96.3%** | **669** |

Cost counts 10 for a wrong route and 1 for a review. Those two numbers are assumptions, and the ranking depends on them.

**Is the language model worth it?** It costs 64 less per 1,000 complaints (95% interval 46 to 81). It is a modest gain for a model that takes about 100 minutes to train instead of 3 and cannot show the words behind a decision. It is also a single training run with untuned settings.

**What went wrong first.** Until December 2025, about half or more of each month's sample was about credit reporting. From January 2026 the regulator published far fewer of those narratives, and they fell to 2% of the test months. A baseline that still expected the old mix was barely worth using: it cost 994 per 1,000, against 1,000 for reviewing everything. Correcting for the new mix, without retraining, brought that to 733.

**Where both are still weak.** Rare topics. Of the 222 debt management complaints, the baseline recognised 15% and the language model 2%. Every debt management or credit reporting complaint the language model routed alone went to the wrong place (74 in all). The overall 96.3% hides this.

All tables: [comparison](docs/comparison.md), [baseline](docs/results.md), [language model](docs/results-finetuned.md).

## Run it

With [uv](https://docs.astral.sh/uv/) installed, this runs every step on invented complaints in a few seconds, with no download and no API key:

```sh
uv run complaint-triage demo
```

On the real data (an 890 MB download; preparing took about 4 minutes and training 3 on a 4-core machine):

```sh
uv run complaint-triage download   # fetch the archive into data/
uv run complaint-triage prepare    # clean, remove repeated letters, sample each month
uv run complaint-triage train      # train, set the threshold, write artifacts/report.md
```

To train the language model as well (a large install, about 100 minutes on the same machine):

```sh
uv sync --extra finetune
uv run --extra finetune complaint-triage finetune   # resumes if interrupted
uv run complaint-triage compare
```

It used nearly all of 16 GB of memory. The measured run stopped at 95% when memory ran out, and was resumed from its last checkpoint.

Then route your own CSV with `id` and `text` columns, and decide the uncertain ones:

```sh
uv run complaint-triage route complaints.csv
uv run complaint-triage review
```

## How it works

```mermaid
flowchart LR
    N[New complaint] --> M[Classifier with calibrated confidence]
    M --> T{Above threshold?}
    T -- yes --> R[Routed to topic]
    T -- no --> P[A person decides, with 3 suggestions and the words behind them]
```

- The baseline classifier is TF-IDF and logistic regression: quick to train on a CPU, and each decision traces back to words. The alternative is Google's BERT-small, fine-tuned on the same complaints.
- The threshold is the one with the lowest total cost on held-out months, given a cost for a wrong route and a cost for a review. The defaults, 10 and 1, are assumptions. Change them with `train --wrong-cost` and `--review-cost`.
- Confidence is corrected for topics that have become more or less common since training.
- The model is tested on months later than anything it was trained on, with repeated template letters removed.

The reasons behind these choices are in [docs/design.md](docs/design.md). Intended use and limits are in the [model card](docs/model-card.md).

## Data

Complaint narratives come from the US Consumer Financial Protection Bureau's [public archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). The bureau stopped publishing new narratives in August 2026. This repository holds a download script, not the complaints.

## Limits

- The label is the product the consumer picked, which is sometimes wrong.
- The cost comparison assumes the reviewer is always right.
- Published narratives do not represent all complaints. Most complaints have no published text, and the share that does varies widely by topic.
- Model files are loaded with `joblib`, which can run code. Only load a model you trained yourself.
- Topics are the 11 on the regulator's form. A complaint about anything else will still be given one of them, or sent to a person.

## Next

Improve the rare topics, then compare an LLM on the same split.

## Tests

```sh
uv run pytest
```
