import json
import os
import random
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset


SEED = 42
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _workspace_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _reports_dir():
    out_dir = os.path.join(_project_root(), "reports", "phase2")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _models_dir():
    out_dir = os.path.join(_project_root(), "models")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _load_split(filename):
    path = os.path.join(_workspace_root(), filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")

    data = pd.read_csv(path, sep=";", header=None, names=["text", "emotion"], encoding="utf-8")
    data = data.dropna(subset=["text", "emotion"])
    data["text"] = data["text"].astype(str).str.strip()
    data["emotion"] = data["emotion"].astype(str).str.strip().str.lower()
    data = data[(data["text"] != "") & (data["emotion"] != "")]
    return data


def tokenize(text):
    return re.findall(r"[A-Za-z']+", text.lower())


def build_vocab(texts, min_freq=2):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in counter.items():
        if freq >= min_freq:
            vocab[token] = len(vocab)
    return vocab


def encode_text(text, vocab, max_len):
    ids = [vocab.get(tok, vocab[UNK_TOKEN]) for tok in tokenize(text)]
    if not ids:
        ids = [vocab[UNK_TOKEN]]
    ids = ids[:max_len]
    length = len(ids)
    if len(ids) < max_len:
        ids = ids + [vocab[PAD_TOKEN]] * (max_len - len(ids))
    return ids, length


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, vocab, label_to_id, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.label_to_id = label_to_id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        token_ids, length = encode_text(self.texts[idx], self.vocab, self.max_len)
        label_id = self.label_to_id[self.labels[idx]]
        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(label_id, dtype=torch.long),
        )


class MeanPoolDNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=128, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, token_ids, lengths):
        emb = self.embedding(token_ids)
        mask = (token_ids != 0).unsqueeze(-1)
        masked_emb = emb * mask
        pooled = masked_emb.sum(dim=1) / lengths.unsqueeze(1).clamp(min=1)
        x = torch.relu(self.fc1(pooled))
        x = self.dropout(x)
        return self.fc2(x)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=128, num_filters=64, kernels=(3, 4, 5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernels]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernels), num_classes)

    def forward(self, token_ids, lengths):
        del lengths
        emb = self.embedding(token_ids).transpose(1, 2)
        conv_outputs = [torch.relu(conv(emb)) for conv in self.convs]
        pooled = [torch.max(c, dim=2).values for c in conv_outputs]
        x = torch.cat(pooled, dim=1)
        x = self.dropout(x)
        return self.fc(x)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=128, hidden_dim=96, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, token_ids, lengths):
        emb = self.embedding(token_ids)
        lstm_out, _ = self.lstm(emb)
        mask = (token_ids != 0).unsqueeze(-1)
        masked = lstm_out * mask
        pooled = masked.sum(dim=1) / lengths.unsqueeze(1).clamp(min=1)
        x = self.dropout(pooled)
        return self.fc(x)


def evaluate(model, dataloader, device, id_to_label):
    model.eval()
    y_true = []
    y_pred = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for token_ids, lengths, labels in dataloader:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item() * token_ids.size(0)

            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    y_true_labels = [id_to_label[i] for i in y_true]
    y_pred_labels = [id_to_label[i] for i in y_pred]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_labels, y_pred_labels, average="macro", zero_division=0
    )
    accuracy = accuracy_score(y_true_labels, y_pred_labels)

    avg_loss = total_loss / max(1, len(dataloader.dataset))

    return {
        "loss": float(avg_loss),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "y_true": y_true_labels,
        "y_pred": y_pred_labels,
    }


def train_one_model(model_name, model, train_loader, val_loader, device, id_to_label, epochs=5, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
    }

    best_state = None
    best_val_f1 = -1.0
    best_eval = None

    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for token_ids, lengths, labels in train_loader:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * token_ids.size(0)

        avg_train_loss = total_loss / max(1, len(train_loader.dataset))
        eval_stats = evaluate(model, val_loader, device, id_to_label)

        history["train_loss"].append(float(avg_train_loss))
        history["val_loss"].append(eval_stats["loss"])
        history["val_accuracy"].append(eval_stats["accuracy"])
        history["val_macro_f1"].append(eval_stats["macro_f1"])

        if eval_stats["macro_f1"] > best_val_f1:
            best_val_f1 = eval_stats["macro_f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_eval = eval_stats

        print(
            f"[{model_name}] Epoch {epoch}/{epochs} "
            f"TrainLoss={avg_train_loss:.4f} ValLoss={eval_stats['loss']:.4f} "
            f"ValAcc={eval_stats['accuracy']:.4f} ValF1={eval_stats['macro_f1']:.4f}"
        )

    return history, best_state, best_eval


def plot_metric_bars(metrics_df, output_path):
    fig, ax = plt.subplots(figsize=(11, 5))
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
    ax.set_title("Deep Learning Model Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_training_curves(histories, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for model_name, history in histories.items():
        epochs_axis = list(range(1, len(history["train_loss"]) + 1))
        axes[0].plot(epochs_axis, history["train_loss"], marker="o", label=f"{model_name} Train")
        axes[0].plot(epochs_axis, history["val_loss"], marker="x", label=f"{model_name} Val")
        axes[1].plot(epochs_axis, history["val_macro_f1"], marker="o", label=model_name)

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.2)

    axes[1].set_title("Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, output_path, title):
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def main():
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df = _load_split("train.txt")
    val_df = _load_split("val.txt")

    label_names = sorted(set(train_df["emotion"]).union(set(val_df["emotion"])))
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    vocab = build_vocab(train_df["text"].tolist(), min_freq=2)
    max_len = 64

    train_dataset = EmotionDataset(
        train_df["text"].tolist(),
        train_df["emotion"].tolist(),
        vocab,
        label_to_id,
        max_len,
    )
    val_dataset = EmotionDataset(
        val_df["text"].tolist(),
        val_df["emotion"].tolist(),
        vocab,
        label_to_id,
        max_len,
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    num_classes = len(label_names)
    vocab_size = len(vocab)

    model_builders = {
        "MeanPool DNN": lambda: MeanPoolDNN(vocab_size=vocab_size, num_classes=num_classes),
        "TextCNN": lambda: TextCNN(vocab_size=vocab_size, num_classes=num_classes),
        "BiLSTM": lambda: BiLSTM(vocab_size=vocab_size, num_classes=num_classes),
    }

    histories = {}
    rows = []
    detailed_reports = {}
    best_model_name = None
    best_macro_f1 = -1.0
    best_state = None
    best_y_true = None
    best_y_pred = None

    for model_name, builder in model_builders.items():
        model = builder()
        history, state_dict, best_eval = train_one_model(
            model_name,
            model,
            train_loader,
            val_loader,
            device,
            id_to_label,
            epochs=5,
            lr=1e-3,
        )

        histories[model_name] = history
        rows.append(
            {
                "Model": model_name,
                "Accuracy": best_eval["accuracy"],
                "Macro Precision": best_eval["macro_precision"],
                "Macro Recall": best_eval["macro_recall"],
                "Macro F1": best_eval["macro_f1"],
            }
        )

        detailed_reports[model_name] = classification_report(
            best_eval["y_true"],
            best_eval["y_pred"],
            zero_division=0,
            output_dict=True,
        )

        if best_eval["macro_f1"] > best_macro_f1:
            best_macro_f1 = best_eval["macro_f1"]
            best_model_name = model_name
            best_state = state_dict
            best_y_true = best_eval["y_true"]
            best_y_pred = best_eval["y_pred"]

    out_dir = _reports_dir()
    models_dir = _models_dir()

    metrics_df = pd.DataFrame(rows).sort_values(by="Macro F1", ascending=False)
    csv_path = os.path.join(out_dir, "dl_model_comparison.csv")
    json_path = os.path.join(out_dir, "dl_model_comparison.json")
    report_path = os.path.join(out_dir, "dl_classification_reports.json")

    metrics_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_df.to_dict(orient="records"), f, indent=2)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(detailed_reports, f, indent=2)

    perf_plot_path = os.path.join(out_dir, "dl_model_performance_bar_chart.png")
    curves_plot_path = os.path.join(out_dir, "dl_training_curves.png")
    cm_path = os.path.join(out_dir, "dl_best_model_confusion_matrix.png")

    plot_metric_bars(metrics_df, perf_plot_path)
    plot_training_curves(histories, curves_plot_path)
    plot_confusion(best_y_true, best_y_pred, cm_path, f"Best DL Model Confusion Matrix ({best_model_name})")

    best_checkpoint_path = os.path.join(models_dir, "best_dl_model.pt")
    torch.save(
        {
            "model_name": best_model_name,
            "model_state_dict": best_state,
            "label_to_id": label_to_id,
            "id_to_label": id_to_label,
            "vocab": vocab,
            "max_len": max_len,
            "seed": SEED,
        },
        best_checkpoint_path,
    )

    print("\nDL comparison completed.")
    print(f"Best model: {best_model_name} (Macro F1={best_macro_f1:.4f})")
    print("Saved artifacts:")
    print(csv_path)
    print(json_path)
    print(report_path)
    print(perf_plot_path)
    print(curves_plot_path)
    print(cm_path)
    print(best_checkpoint_path)


if __name__ == "__main__":
    main()
