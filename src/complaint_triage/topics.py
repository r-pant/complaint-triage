"""The 11 products on the regulator's complaint form since 24 August 2023."""

from datetime import date

FIRST_DAY = date(2023, 9, 1)

TOPIC_BY_PRODUCT = {
    "Checking or savings account": "bank_account",
    "Credit card": "credit_card",
    "Credit reporting or other personal consumer reports": "credit_reporting",
    "Debt collection": "debt_collection",
    "Debt or credit management": "debt_management",
    "Money transfer, virtual currency, or money service": "money_transfer",
    "Mortgage": "mortgage",
    "Payday loan, title loan, personal loan, or advance loan": "personal_loan",
    "Prepaid card": "prepaid_card",
    "Student loan": "student_loan",
    "Vehicle loan or lease": "vehicle_loan",
}

TOPICS = sorted(TOPIC_BY_PRODUCT.values())
