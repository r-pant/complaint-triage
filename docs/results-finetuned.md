# Results: fine-tuned google/bert_uncased_L-4_H-512_A-8

24,000 complaints received 2026-04 to 2026-07, all later than the training data.

| Measure | Result |
| --- | --- |
| Accuracy, no threshold | 81.5% |
| Macro F1 | 0.686 |
| Accuracy of always picking the most common training topic | 2.4% |
| Calibration error | 1.6% |
| Confidence threshold | 0.907 |

## Effect of correcting for the topic mix

The same classifier, with and without the correction. Each has its own threshold, chosen on the same month.

| | Without | With |
| --- | --- | --- |
| Accuracy, no threshold | 75.4% | 81.5% |
| Macro F1 | 0.645 | 0.686 |
| Routed alone | 31.8% | 52.1% |
| Accuracy when routed | 91.9% | 96.3% |
| Cost per 1,000 | 940 | 669 |

## Cost of each policy

Assumes a wrong route costs 10 and a review costs 1, and that the reviewer is right.

| Policy | Routed alone | Accuracy when routed | Cost per 1,000 |
| --- | --- | --- | --- |
| Route everything | 100.0% | 81.5% | 1,850 |
| Review everything | 0.0% | n/a | 1,000 |
| Threshold | 52.1% | 96.3% | 669 |

## By topic

| Topic | Complaints | Precision | Recall | Routed alone | Accuracy when routed |
| --- | --- | --- | --- | --- | --- |
| bank_account | 4,989 | 78.4% | 82.2% | 43.7% | 97.0% |
| credit_card | 4,627 | 83.6% | 82.3% | 57.1% | 96.9% |
| credit_reporting | 573 | 60.9% | 38.9% | 4.7% | 0.0% |
| debt_collection | 6,117 | 84.3% | 92.3% | 72.0% | 98.8% |
| debt_management | 222 | 100.0% | 2.3% | 21.2% | 0.0% |
| money_transfer | 2,190 | 70.6% | 67.2% | 13.7% | 70.7% |
| mortgage | 1,789 | 91.3% | 94.2% | 81.9% | 99.5% |
| personal_loan | 1,014 | 68.0% | 56.9% | 7.6% | 41.6% |
| prepaid_card | 299 | 63.7% | 41.1% | 21.4% | 75.0% |
| student_loan | 891 | 93.7% | 90.1% | 63.1% | 98.2% |
| vehicle_loan | 1,289 | 84.6% | 86.9% | 56.6% | 98.1% |

## By month

| Month | Complaints | Accuracy | Routed alone | Accuracy when routed |
| --- | --- | --- | --- | --- |
| 2026-04 | 6,000 | 80.9% | 51.5% | 96.2% |
| 2026-05 | 6,000 | 81.6% | 52.4% | 96.3% |
| 2026-06 | 6,000 | 82.0% | 52.2% | 96.9% |
| 2026-07 | 6,000 | 81.5% | 52.2% | 96.0% |

## Most common mistakes

- money_transfer predicted as bank_account: 574
- bank_account predicted as money_transfer: 444
- credit_card predicted as bank_account: 323
- credit_reporting predicted as debt_collection: 292
- credit_card predicted as debt_collection: 281
