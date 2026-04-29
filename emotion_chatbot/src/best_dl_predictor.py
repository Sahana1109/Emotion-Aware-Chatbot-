import os
import torch
import torch.nn as nn

# Minimal model class definitions matching training script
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
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernels])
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
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True, dropout=0.0)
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


_CHECKPOINT = None


def _checkpoint_path():
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.join(base, "models", "best_dl_model.pt")


def available():
    return os.path.exists(_checkpoint_path())


def _build_model_from_ckpt(ckpt):
    model_name = ckpt.get("model_name", "TextCNN")
    vocab = ckpt.get("vocab")
    id_to_label = ckpt.get("id_to_label")
    max_len = ckpt.get("max_len", 64)
    num_classes = len(id_to_label)
    vocab_size = len(vocab)

    if model_name == "TextCNN":
        model = TextCNN(vocab_size=vocab_size, num_classes=num_classes)
    elif model_name == "BiLSTM":
        model = BiLSTM(vocab_size=vocab_size, num_classes=num_classes)
    else:
        model = MeanPoolDNN(vocab_size=vocab_size, num_classes=num_classes)

    model.load_state_dict(ckpt.get("model_state_dict"))
    model.eval()
    return model, vocab, id_to_label, max_len


def _load_checkpoint():
    global _CHECKPOINT
    if _CHECKPOINT is not None:
        return _CHECKPOINT

    path = _checkpoint_path()
    if not os.path.exists(path):
        return None

    device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device)
    model, vocab, id_to_label, max_len = _build_model_from_ckpt(ckpt)
    _CHECKPOINT = {
        "model": model,
        "vocab": vocab,
        "id_to_label": id_to_label,
        "max_len": max_len,
    }
    return _CHECKPOINT


def predict(text):
    info = _load_checkpoint()
    if info is None:
        raise RuntimeError("No best DL checkpoint available.")

    model = info["model"]
    vocab = info["vocab"]
    id_to_label = info["id_to_label"]
    max_len = info["max_len"]

    # simple tokenization consistent with training
    import re
    toks = re.findall(r"[A-Za-z']+", text.lower())
    ids = [vocab.get(t, vocab.get("<unk>", 1)) for t in toks]
    if not ids:
        ids = [vocab.get("<unk>", 1)]
    length = min(len(ids), max_len)
    ids = ids[:max_len] + [vocab.get("<pad>", 0)] * max(0, max_len - len(ids))

    import torch
    token_tensor = torch.tensor([ids], dtype=torch.long)
    length_tensor = torch.tensor([length], dtype=torch.long)

    with torch.no_grad():
        logits = model(token_tensor, length_tensor)
        pred = int(torch.argmax(logits, dim=1).item())

    label = id_to_label.get(pred)
    # no confidence returned; caller can set None
    return label, None
