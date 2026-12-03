"""Study-wide constants with no data loading or model behavior."""

TASK_CATEGORIES = (
    "classification-abnorm",
    "classification-increase",
    "regression",
)

SOURCES = ("calcium", "sodium", "BUN", "potassium")
LARGE_LABS = SOURCES
SMALL_LABS = ("BNP", "troponin - T")

LABEL_COLUMN = {
    "classification-abnorm": "abnorm",
    "classification-increase": "increased",
    "regression": "labresult",
}

