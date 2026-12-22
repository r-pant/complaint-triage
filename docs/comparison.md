# Baseline and fine-tuned on the same 24,000 complaints

| Measure | Baseline | Fine-tuned |
| --- | --- | --- |
| Accuracy, no threshold | 80.4% | 81.5% |
| Macro F1 | 0.682 | 0.686 |
| Calibration error | 1.6% | 1.6% |
| Routed alone | 47.0% | 52.1% |
| Accuracy when routed | 95.7% | 96.3% |
| Cost per 1,000 | 733 | 669 |

Fine-tuned minus baseline, with 95% intervals from resampling the test complaints. They do not cover the luck of a single training run.

- Accuracy: +1.1 points (+0.7 to +1.5)
- Cost per 1,000: -64 (-81 to -46)

## Recall by topic

| Topic | Complaints | Baseline | Fine-tuned |
| --- | --- | --- | --- |
| bank_account | 4,989 | 82.6% | 82.2% |
| credit_card | 4,627 | 82.0% | 82.3% |
| credit_reporting | 573 | 35.6% | 38.9% |
| debt_collection | 6,117 | 92.6% | 92.3% |
| debt_management | 222 | 14.9% | 2.3% |
| money_transfer | 2,190 | 66.3% | 67.2% |
| mortgage | 1,789 | 92.4% | 94.2% |
| personal_loan | 1,014 | 51.5% | 56.9% |
| prepaid_card | 299 | 30.4% | 41.1% |
| student_loan | 891 | 84.8% | 90.1% |
| vehicle_loan | 1,289 | 77.5% | 86.9% |
