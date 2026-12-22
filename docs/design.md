# Design

## Problem

A team receives complaints as free text. Each one has to reach the group that handles its topic. Sorting by hand is slow; sorting automatically sends some complaints to the wrong group, where they wait and are sent back. The useful question is therefore not only "how accurate is the model?" but "which complaints should the model be allowed to route alone?"

## Scope

A baseline classifier, a small fine-tuned language model to compare with it, a confidence threshold, a review queue for a person, and an evaluation on later months. It runs without an API key.

Not in this version: an LLM, which will be measured on the same split.

## Flow

```mermaid
flowchart LR
    A[Archive ZIPs] --> B[Prepare: clean, deduplicate, sample by month]
    B --> C[Train on early months]
    C --> D[Calibrate, then set threshold on the next months]
    D --> E[Evaluate on the latest months]
    N[New complaint] --> M{Confident enough?}
    D --> M
    M -- yes --> R[Routed to topic]
    M -- no --> Q[Review queue: top 3 topics and the words behind them]
    Q --> P[Person decides]
```

## Decisions

**Only complaints received from September 2023.** The regulator changed its list of products on 24 August 2023, splitting and moving several. From September 2023 the label is one of the same 11 products, so no old label has to be guessed into a new one. An unknown label is counted and reported, never silently dropped.

**The consumer's own product choice is the label.** It is the only label available. Consumers sometimes choose the wrong product, so a share of the "errors" are label noise and no model can reach 100%.

**Split by time, not at random.** A deployed model always sees complaints written after its training data. A random split would hide drift.

**Remove repeated letters.** Many complaints are copies of a template with different names and amounts. Copies are matched after removing redactions, numbers and punctuation, and only the earliest is kept across all months. Otherwise the test set would contain letters the model had already seen.

**Sample evenly by month.** Each month contributes up to a fixed number of complaints, chosen at random with a fixed seed. Within a month the topic mix is left as it is after deduplication.

**TF-IDF and logistic regression as the baseline.** It trains in minutes on a CPU, and each decision can be traced to words. A larger model has to beat it by enough to justify its cost.

**Calibrate before using a threshold.** A threshold on confidence only means something if 90% confidence is right about 90% of the time. Temperature scaling is fitted on months the classifier has not seen.

**Correct for a changed topic mix.** Credit reporting was 45% to 63% of each month's sample until December 2025, and about 2% of the test months. The complaints did not stop: in the files checked, the share published with their text fell from 10.7% (November and December 2025) to 0.15% (January and February 2026). Before calibration, each topic's score is shifted by how much more or less common the topic is in the calibration months than in training. This needs recent labelled complaints but no retraining.

**Choose the threshold by cost.** A wrong route costs `wrong_cost` and a review costs `review_cost`. The defaults are 10 and 1. These are assumptions, not measurements: change them to match a real team. The threshold is the one with the lowest cost on a second set of held-out months, and it is then fixed before the test months are opened.

**Very short text always goes to a person.** Fewer than five usable words is not enough evidence, whatever the model says.

**One small language model, one set of settings.** The comparison model is Google's BERT-small (4 layers, 29 million weights), chosen because it trains on a 4-core CPU. It gets the same training complaints, topic-mix correction, calibration and threshold rule as the baseline. Its settings were fixed before training and not tuned: one pass over the data, the first 256 tokens of each complaint, batches of 32, and a learning rate of 0.0001. Tuning could improve it, so a small gap in the baseline's favour would not settle the question.

## Data windows

| Use | Months received |
| --- | --- |
| Train | September 2023 to December 2025 |
| Calibrate | January to February 2026 |
| Choose threshold | March 2026 |
| Test | April to July 2026 |

August 2026 is left out: only one usable complaint from that month was published.

## What the test months influenced

The first version had no mix correction. It was scored on the test months once, and that result is what revealed the problem. The correction was then chosen by comparing both versions on March 2026 only (cost per 1,000: 975 without, 736 with), and the test months were scored again. The optimiser's stopping tolerance was loosened at the same time to train faster. No other choice about the baseline was made after seeing test results. The language model was added later, with its settings committed before training, and was scored on the test months once.

## Known limits

- The cost comparison assumes the reviewer is always right.
- Published narratives are not a random sample of complaints. The topic mix here is the mix of published text, not of all complaints received.
- Copies with reworded sentences are not caught, so some near-copies may appear in both training and test months.
- The archive ended in August 2026. Later drift cannot be measured with it.
