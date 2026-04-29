import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    ConfusionMatrixDisplay,
)

from train_model import load_training_dataset
from emotion_classifier import predict_emotion
from dl_emotion_classifier import predict_emotion_dl


def _build_output_dir():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(base_dir, "reports", "phase2")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _load_validation_dataset():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    val_path = os.path.abspath(os.path.join(base_dir, "..", "val.txt"))

    if not os.path.exists(val_path):
        raise FileNotFoundError(
            f"Validation dataset not found at {val_path}. Place val.txt in the workspace root."
        )

    data = pd.read_csv(
        val_path,
        sep=";",
        header=None,
        names=["text", "emotion"],
        encoding="utf-8",
    )
    data = data.dropna(subset=["text", "emotion"])
    data["text"] = data["text"].astype(str).str.strip()
    data["emotion"] = data["emotion"].astype(str).str.strip().str.lower()
    data = data[(data["text"] != "") & (data["emotion"] != "")]

    return data


def run_phase2_visual_generation():
    data = load_training_dataset()

    vectorizer = TfidfVectorizer()
    x = vectorizer.fit_transform(data["text"])
    y = data["emotion"]

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42
        )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "SVM": SVC(class_weight="balanced"),
        "Random Forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
    }

    rows = []
    best_model_name = None
    best_y_pred = None
    best_accuracy = -1.0

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        accuracy = accuracy_score(y_test, y_pred)

        rows.append(
            {
                "Model": model_name,
                "Accuracy": float(accuracy),
                "Macro Precision": float(precision),
                "Macro Recall": float(recall),
                "Macro F1": float(f1),
            }
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = model_name
            best_y_pred = y_pred

    out_dir = _build_output_dir()
    metrics_df = pd.DataFrame(rows).sort_values(by="Accuracy", ascending=False)

    csv_path = os.path.join(out_dir, "model_comparison.csv")
    metrics_df.to_csv(csv_path, index=False)

    json_path = os.path.join(out_dir, "model_comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    # Plot baseline metric comparison.
    fig, ax = plt.subplots(figsize=(10, 5))
    x_axis = list(range(len(metrics_df)))
    bar_width = 0.2

    ax.bar(
        [i - 1.5 * bar_width for i in x_axis],
        metrics_df["Accuracy"],
        width=bar_width,
        label="Accuracy",
    )
    ax.bar(
        [i - 0.5 * bar_width for i in x_axis],
        metrics_df["Macro Precision"],
        width=bar_width,
        label="Macro Precision",
    )
    ax.bar(
        [i + 0.5 * bar_width for i in x_axis],
        metrics_df["Macro Recall"],
        width=bar_width,
        label="Macro Recall",
    )
    ax.bar(
        [i + 1.5 * bar_width for i in x_axis],
        metrics_df["Macro F1"],
        width=bar_width,
        label="Macro F1",
    )

    ax.set_xticks(x_axis)
    ax.set_xticklabels(metrics_df["Model"], rotation=10)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Phase 2 Baseline Model Performance")
    ax.legend(loc="lower right")
    fig.tight_layout()

    perf_plot_path = os.path.join(out_dir, "model_performance_bar_chart.png")
    fig.savefig(perf_plot_path, dpi=140)
    plt.close(fig)

    # Plot confusion matrix for the best model.
    cm = confusion_matrix(y_test, best_y_pred, labels=sorted(y_test.unique()))
    cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y_test.unique()))
    fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
    cm_display.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
    ax_cm.set_title(f"Confusion Matrix ({best_model_name})")
    fig_cm.tight_layout()

    cm_path = os.path.join(out_dir, "best_model_confusion_matrix.png")
    fig_cm.savefig(cm_path, dpi=140)
    plt.close(fig_cm)

    print("Saved artifacts:")
    print(csv_path)
    print(json_path)
    print(perf_plot_path)
    print(cm_path)

    # DL vs ML comparison on validation set.
    val_df = _load_validation_dataset()
    y_true = val_df["emotion"].tolist()

    y_pred_dl = []
    y_pred_ml = []

    for text in val_df["text"].tolist():
        dl_label, _ = predict_emotion_dl(text)
        y_pred_dl.append(dl_label)
        y_pred_ml.append(predict_emotion(text))

    dl_precision, dl_recall, dl_f1, _ = precision_recall_fscore_support(
        y_true, y_pred_dl, average="macro", zero_division=0
    )
    dl_accuracy = accuracy_score(y_true, y_pred_dl)

    ml_precision, ml_recall, ml_f1, _ = precision_recall_fscore_support(
        y_true, y_pred_ml, average="macro", zero_division=0
    )
    ml_accuracy = accuracy_score(y_true, y_pred_ml)

    backend_metrics = pd.DataFrame(
        [
            {
                "Backend": "DL (DistilRoBERTa)",
                "Accuracy": float(dl_accuracy),
                "Macro Precision": float(dl_precision),
                "Macro Recall": float(dl_recall),
                "Macro F1": float(dl_f1),
            },
            {
                "Backend": "ML (Saved Best Model)",
                "Accuracy": float(ml_accuracy),
                "Macro Precision": float(ml_precision),
                "Macro Recall": float(ml_recall),
                "Macro F1": float(ml_f1),
            },
        ]
    )

    dl_json_path = os.path.join(out_dir, "dl_vs_ml_metrics.json")
    with open(dl_json_path, "w", encoding="utf-8") as f:
        json.dump(backend_metrics.to_dict(orient="records"), f, indent=2)

    fig_backend, ax_backend = plt.subplots(figsize=(10, 5))
    x_axis_backend = list(range(len(backend_metrics)))
    bar_width_backend = 0.2

    ax_backend.bar(
        [i - 1.5 * bar_width_backend for i in x_axis_backend],
        backend_metrics["Accuracy"],
        width=bar_width_backend,
        label="Accuracy",
    )
    ax_backend.bar(
        [i - 0.5 * bar_width_backend for i in x_axis_backend],
        backend_metrics["Macro Precision"],
        width=bar_width_backend,
        label="Macro Precision",
    )
    ax_backend.bar(
        [i + 0.5 * bar_width_backend for i in x_axis_backend],
        backend_metrics["Macro Recall"],
        width=bar_width_backend,
        label="Macro Recall",
    )
    ax_backend.bar(
        [i + 1.5 * bar_width_backend for i in x_axis_backend],
        backend_metrics["Macro F1"],
        width=bar_width_backend,
        label="Macro F1",
    )

    ax_backend.set_xticks(x_axis_backend)
    ax_backend.set_xticklabels(backend_metrics["Backend"], rotation=10)
    ax_backend.set_ylim(0.0, 1.0)
    ax_backend.set_ylabel("Score")
    ax_backend.set_title("Neural Network (DL) vs ML Performance on Validation Set")
    ax_backend.legend(loc="lower right")
    fig_backend.tight_layout()

    backend_plot_path = os.path.join(out_dir, "dl_vs_ml_performance_bar_chart.png")
    fig_backend.savefig(backend_plot_path, dpi=140)
    plt.close(fig_backend)

    label_order = sorted(set(y_true + y_pred_dl))
    dl_cm = confusion_matrix(y_true, y_pred_dl, labels=label_order)
    dl_cm_display = ConfusionMatrixDisplay(confusion_matrix=dl_cm, display_labels=label_order)
    fig_dl_cm, ax_dl_cm = plt.subplots(figsize=(7, 6))
    dl_cm_display.plot(ax=ax_dl_cm, cmap="Oranges", colorbar=False, values_format="d")
    ax_dl_cm.set_title("Confusion Matrix (DL Emotion Model)")
    fig_dl_cm.tight_layout()

    dl_cm_path = os.path.join(out_dir, "dl_model_confusion_matrix.png")
    fig_dl_cm.savefig(dl_cm_path, dpi=140)
    plt.close(fig_dl_cm)

    print(dl_json_path)
    print(backend_plot_path)
    print(dl_cm_path)


if __name__ == "__main__":
    run_phase2_visual_generation()