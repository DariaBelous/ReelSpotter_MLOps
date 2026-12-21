"""Проверка двух версий на одном наборе реплик."""

from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from intents import LABELS, predict

MIN_F1 = 0.75


def passes_gate(metrics):
    return (
        metrics["micro_f1"] >= MIN_F1
        and metrics["invalid_count"] >= 2
        and metrics["rejected"] == metrics["invalid_count"]
    )


def evaluate(model, cases):
    expected, actual = [], []
    invalid = 0
    rejected = 0
    predictions = []
    for case in cases:
        text = case["text"]
        labels = case["labels"]
        result = predict(model, text)
        status = 200 if result is not None else 422
        predictions.append({"labels": result, "status": status})
        if case["category"] == "invalid":
            invalid += 1
            rejected += status == case["expected_status"] == 422
        else:
            expected.append(labels)
            actual.append(result or [])

    encoder = MultiLabelBinarizer(classes=LABELS)
    y_true = encoder.fit_transform(expected)
    y_pred = encoder.transform(actual)
    exact = (y_true == y_pred).all(axis=1)
    multiple = y_true.sum(axis=1) > 1
    score = f1_score(y_true, y_pred, average="micro", zero_division=0)
    metrics = {
        "micro_f1": float(score),
        "correct_labels": int((y_true & y_pred).sum()),
        "extra_labels": int((y_pred > y_true).sum()),
        "missed_labels": int((y_pred < y_true).sum()),
        "exact_match": float(exact.mean()),
        "exact_count": int(exact.sum()),
        "valid_count": len(expected),
        "multi_exact_count": int(exact[multiple].sum()),
        "multi_count": int(multiple.sum()),
        "rejected": rejected,
        "invalid_count": invalid,
    }
    metrics["passed"] = passes_gate(metrics)
    return metrics, predictions
