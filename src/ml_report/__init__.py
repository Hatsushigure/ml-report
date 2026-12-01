from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a reproducible logistic-regression experiment."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for metrics, predictions, and figures (default: outputs).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer()
    features = dataset.data
    # In scikit-learn's dataset, target 0 means malignant and target 1 means benign.
    # Define malignant as the positive class so recall has a clear interpretation.
    labels = (dataset.target == 0).astype(int)
    feature_names = dataset.feature_names

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, random_state=42),
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    malignant_probability = model.predict_proba(x_test)[:, 1]

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(x_train, y_train)
    baseline_predicted = baseline.predict(x_test)

    metrics = {
        "dataset": "scikit-learn Breast Cancer Wisconsin (Diagnostic)",
        "samples": int(features.shape[0]),
        "features": int(features.shape[1]),
        "class_counts": {
            "malignant_positive": int(labels.sum()),
            "benign_negative": int((labels == 0).sum()),
        },
        "split": {
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
        },
        "positive_class": "malignant",
        "logistic_regression": {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision_malignant": float(precision_score(y_test, predicted, zero_division=0)),
            "recall_malignant": float(recall_score(y_test, predicted, zero_division=0)),
            "f1_malignant": float(f1_score(y_test, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, malignant_probability)),
            "confusion_matrix_labels_malignant_benign": confusion_matrix(
                y_test, predicted, labels=[1, 0]
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                predicted,
                labels=[1, 0],
                target_names=["malignant", "benign"],
                output_dict=True,
                zero_division=0,
            ),
        },
        "majority_class_baseline": {
            "accuracy": float(accuracy_score(y_test, baseline_predicted)),
            "precision_malignant": float(
                precision_score(y_test, baseline_predicted, zero_division=0)
            ),
            "recall_malignant": float(
                recall_score(y_test, baseline_predicted, zero_division=0)
            ),
            "f1_malignant": float(f1_score(y_test, baseline_predicted, zero_division=0)),
        },
        "note": (
            "Educational experiment only. The held-out test set is a single split, "
            "and results do not establish clinical suitability."
        ),
    }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (args.output_dir / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            ["sample_index_in_test_split", "actual", "predicted", "malignant_probability"]
        )
        for index, (actual, prediction, probability) in enumerate(
            zip(y_test, predicted, malignant_probability, strict=True), start=1
        ):
            writer.writerow(
                [index, "malignant" if actual else "benign", "malignant" if prediction else "benign", f"{probability:.6f}"]
            )

    coefficients = model[-1].coef_[0]
    top_indices = np.argsort(np.abs(coefficients))[::-1][:10]
    with (args.output_dir / "top_coefficients.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["feature", "standardized_coefficient", "absolute_value"])
        for index in top_indices:
            writer.writerow(
                [feature_names[index], f"{coefficients[index]:.6f}", f"{abs(coefficients[index]):.6f}"]
            )

    matrix = confusion_matrix(y_test, predicted, labels=[1, 0])
    figure, axis = plt.subplots(figsize=(6.5, 5.2))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1],
        xticklabels=["Malignant", "Benign"],
        yticks=[0, 1],
        yticklabels=["Malignant", "Benign"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title="Logistic Regression Confusion Matrix",
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(args.output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, malignant_probability)
    figure, axis = plt.subplots(figsize=(6.5, 5.2))
    axis.plot(false_positive_rate, true_positive_rate, label=f"Logistic regression (AUC = {metrics['logistic_regression']['roc_auc']:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random ranking")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC Curve for Malignant Class",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output_dir / "roc_curve.png", dpi=180)
    plt.close(figure)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nArtifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
