# Model card

**Model.** TF-IDF over words and word pairs, with logistic regression over 11 topics. Corrected for topic mix, then temperature-scaled.

**Intended use.** A demonstration of routing with a person in the loop. It suggests a topic for an English consumer finance complaint and routes only when confident.

**Not for.** Deciding whether a complaint is valid, how urgent it is, or how to treat a customer. Not for unattended use on real customers.

**Training data.** 168,000 complaints received September 2023 to December 2025, from the US Consumer Financial Protection Bureau's public archive of narratives: 6,000 a month after repeated letters were removed. Personal details are redacted by the bureau. The label is the product the consumer picked.

**Evaluation.** 24,000 complaints received April to July 2026. Figures are in [results.md](results.md).

**Known weaknesses.**

- Rare topics are routed badly even when the model is confident, credit reporting and debt management above all.
- Confidence depends on the recent topic mix. If the mix changes again, recalibrate on recent labelled complaints.
- Performance by consumer group was not measured.

**Watch in use.** The share sent to a person, how often reviewers disagree with the first suggestion, and the topic mix. A sudden change in any of them means the model needs recalibrating.
