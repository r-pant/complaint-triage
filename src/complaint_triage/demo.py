"""Invented complaints for the demo and tests. They say nothing about real performance."""

import random
from collections.abc import Iterator

from .topics import TOPIC_BY_PRODUCT

_PROBLEMS = {
    "Checking or savings account": [
        "the bank closed my checking account without notice",
        "overdraft fees were taken from my savings account",
        "a deposit is missing from my checking account",
    ],
    "Credit card": [
        "my credit card issuer refused to reverse a purchase",
        "the annual fee on my credit card doubled",
        "the card rewards I earned were cancelled",
    ],
    "Credit reporting or other personal consumer reports": [
        "my credit report lists an account I never opened",
        "the bureau did not investigate the errors in my file",
        "an inquiry I did not authorize lowered my score",
    ],
    "Debt collection": [
        "a collector keeps calling about a debt I do not owe",
        "the collection agency will not validate the debt",
        "a collector threatened to sue me at work",
    ],
    "Debt or credit management": [
        "the debt settlement company took fees and settled nothing",
        "the credit repair company never did the work",
        "the debt relief program stopped answering",
    ],
    "Money transfer, virtual currency, or money service": [
        "my wire transfer never arrived",
        "the payment app sent my transfer to a scammer",
        "my crypto wallet was locked by the exchange",
    ],
    "Mortgage": [
        "my mortgage servicer lost my escrow payment",
        "the lender started foreclosure during my modification",
        "my refinance closing was delayed by the lender",
    ],
    "Payday loan, title loan, personal loan, or advance loan": [
        "the payday lender charged interest far above the terms",
        "my installment loan was renewed without consent",
        "the title loan company added hidden charges",
    ],
    "Prepaid card": [
        "my gift card had no balance when I used it",
        "the prepaid card was blocked after I loaded money",
        "my payroll card was drained and support did nothing",
    ],
    "Student loan": [
        "my student loan servicer miscounted my forgiveness payments",
        "the servicer put my student loan in forbearance",
        "my income driven repayment application was lost",
    ],
    "Vehicle loan or lease": [
        "my car was repossessed while my auto loan was current",
        "the lease return charges on my vehicle are wrong",
        "the auto lender will not release my car title",
    ],
}
_OPENINGS = ["I am writing because", "For several weeks", "Please help,", "To whom it may concern,"]
_ENDINGS = [
    "I called many times and nobody helped.",
    "I want this fixed in writing.",
    "This has caused real stress for my family.",
    "They keep sending the same letter.",
]
_VAGUE = [
    "the company made a mistake and will not correct my balance",
    "they took money and refuse to explain the charge",
    "I was promised a refund that never came",
]
_FILLER = (
    "again late online branch letter manager phone email monthly statement office agent".split()
)

assert _PROBLEMS.keys() == TOPIC_BY_PRODUCT.keys()


def rows(months: list[str], per_month: int = 220, seed: int = 0) -> Iterator[dict[str, str]]:
    """Rows shaped like the archive's. About one in six is too vague to classify."""
    rng = random.Random(seed)
    number = 0
    for month in months:
        for _ in range(per_month):
            number += 1
            product = rng.choice(list(_PROBLEMS))
            problem = rng.choice(_VAGUE if rng.random() < 1 / 6 else _PROBLEMS[product])
            filler = " ".join(rng.choices(_FILLER, k=4))
            yield {
                "id": f"demo-{number}",
                "received": f"{month}-{rng.randint(1, 28):02d}",
                "product": product,
                "text": f"{rng.choice(_OPENINGS)} {problem}. {filler}. {rng.choice(_ENDINGS)}",
            }
