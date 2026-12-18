import copy
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


class SentimentMLP(nn.Module):
    def __init__(self, in_features, hidden_dim=128, dropout=0.45):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def iter_batches(X_csr, y, batch_size, shuffle, rng):
    n = X_csr.shape[0]
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start : start + batch_size]
        xb = torch.from_numpy(X_csr[b].toarray().astype(np.float32))
        yb = torch.from_numpy(y[b].astype(np.float32))
        yield xb, yb


def train_mlp(X_tr, y_tr, X_va, y_va, hidden_dim=128, dropout=0.45, batch_size=256, epochs=8, lr=0.001, weight_decay=0.0005, seed=42):
    rng = np.random.default_rng(seed)
    model = SentimentMLP(X_tr.shape[1], hidden_dim=hidden_dim, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        tr_losses = []
        for xb, yb in iter_batches(X_tr, y_tr, batch_size, True, rng):
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses, va_probs = [], []
        with torch.no_grad():
            for xb, yb in iter_batches(X_va, y_va, 512, False, rng):
                logits = model(xb)
                va_losses.append(loss_fn(logits, yb).item())
                va_probs.append(torch.sigmoid(logits).numpy())

        probs = np.concatenate(va_probs)
        val_f1 = float(f1_score(y_va, (probs >= 0.5).astype(int), average="macro"))
        history["train_loss"].append(float(np.mean(tr_losses)))
        history["val_loss"].append(float(np.mean(va_losses)))
        history["val_f1"].append(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, history, elapsed


def predict_mlp(model, X_csr, batch_size=512):
    model.eval()
    probs = []
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for xb, _ in iter_batches(X_csr, np.zeros(X_csr.shape[0]), batch_size, False, rng):
            probs.append(torch.sigmoid(model(xb)).numpy())
    probs = np.concatenate(probs)
    return (probs >= 0.5).astype(int), probs
