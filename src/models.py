"""
models.py
---------
sklearn MLP and PyTorch MLP for link prediction.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.neural_network import MLPClassifier
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


# ──────────────────────────────────────────────
# sklearn MLP
# ──────────────────────────────────────────────

def build_sklearn_mlp(seed: int = SEED) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=seed,
    )


# ──────────────────────────────────────────────
# PyTorch MLP
# ──────────────────────────────────────────────

def build_pytorch_mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(64, 32),        nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(32, 2),
    )


def train_pytorch_mlp(
    model: nn.Sequential,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 60,
    patience: int = 7,
    batch_size: int = 256,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
    best_path: str = "/tmp/best_pt_model.pt",
):
    """Train the PyTorch MLP with early stopping and LR scheduling."""
    def to_tensors(X, y):
        return (torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.long))

    Xtr, ytr = to_tensors(X_train, y_train)
    Xva, yva = to_tensors(X_val, y_val)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size, shuffle=False)

    loss_fn   = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_loss    = float("inf")
    patience_counter = 0
    history          = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # --- validate ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += loss_fn(model(xb), yb).item()
        val_loss /= len(val_loader)

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(best_path))
    model.eval()
    print("Best model restored.")
    return history
