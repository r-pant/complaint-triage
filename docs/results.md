# Results: TF-IDF and logistic regression

24,000 complaints received 2026-04 to 2026-07, all later than the training data.

| Measure | Result |
| --- | --- |
| Accuracy, no threshold | 80.4% |
| Macro F1 | 0.682 |
| Accuracy of always picking the most common training topic | 2.4% |
| Calibration error | 1.6% |
| Confidence threshold | 0.908 |

## Effect of correcting for the topic mix

The same classifier, with and without the correction. Each has its own threshold, chosen on the same month.

| | Without | With |
| --- | --- | --- |
| Accuracy, no threshold | 73.1% | 80.4% |
| Macro F1 | 0.642 | 0.682 |
| Routed alone | 18.0% | 47.0% |
| Accuracy when routed | 90.3% | 95.7% |
| Cost per 1,000 | 994 | 733 |

## Cost of each policy

Assumes a wrong route costs 10 and a review costs 1, and that the reviewer is right.

| Policy | Routed alone | Accuracy when routed | Cost per 1,000 |
| --- | --- | --- | --- |
| Route everything | 100.0% | 80.4% | 1,962 |
| Review everything | 0.0% | n/a | 1,000 |
| Threshold | 47.0% | 95.7% | 733 |

## By topic

| Topic | Complaints | Precision | Recall | Routed alone | Accuracy when routed |
| --- | --- | --- | --- | --- | --- |
| bank_account | 4,989 | 76.6% | 82.6% | 39.8% | 95.0% |
| credit_card | 4,627 | 82.3% | 82.0% | 47.6% | 96.7% |
| credit_reporting | 573 | 52.8% | 35.6% | 11.7% | 50.7% |
| debt_collection | 6,117 | 81.4% | 92.6% | 65.7% | 98.5% |
| debt_management | 222 | 91.7% | 14.9% | 22.5% | 4.0% |
| money_transfer | 2,190 | 70.5% | 66.3% | 26.5% | 85.5% |
| mortgage | 1,789 | 93.5% | 92.4% | 69.3% | 99.5% |
| personal_loan | 1,014 | 72.1% | 51.5% | 12.4% | 73.0% |
| prepaid_card | 299 | 61.1% | 30.4% | 21.7% | 66.2% |
| student_loan | 891 | 95.8% | 84.8% | 56.8% | 97.8% |
| vehicle_loan | 1,289 | 87.4% | 77.5% | 34.9% | 95.8% |

## By month

| Month | Complaints | Accuracy | Routed alone | Accuracy when routed |
| --- | --- | --- | --- | --- |
| 2026-04 | 6,000 | 80.1% | 45.8% | 95.9% |
| 2026-05 | 6,000 | 80.5% | 46.8% | 95.9% |
| 2026-06 | 6,000 | 80.6% | 47.6% | 95.6% |
| 2026-07 | 6,000 | 80.3% | 48.0% | 95.3% |

## Most common mistakes

- money_transfer predicted as bank_account: 597
- bank_account predicted as money_transfer: 450
- credit_card predicted as bank_account: 335
- credit_card predicted as debt_collection: 323
- credit_reporting predicted as debt_collection: 301
