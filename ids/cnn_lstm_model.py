# ids/cnn_lstm_model.py
"""
CNN–LSTM Intrusion Detection System model definition & training code.

This module defines a hybrid 1-D CNN + LSTM architecture suitable for
detecting anomalies in sequential SCADA traffic / physical measurement
data.  The model processes fixed-length windows of multivariate time
series and outputs a binary (or multi-class) intrusion classification.

Architecture overview
---------------------
1. **1-D Convolutional layers** extract local spatial/temporal features
   from each window of input.
2. **LSTM layer(s)** capture temporal dependencies across the extracted
   feature maps.
3. **Dense head** produces the final classification logits.

The implementation uses **PyTorch** but is structured so that a
TensorFlow/Keras version can be dropped in with the same
``fit`` / ``predict`` / ``predict_proba`` API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Attempt PyTorch import; degrade gracefully
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Model definition (PyTorch)
# ---------------------------------------------------------------------------
if _TORCH_AVAILABLE:

    class _CNNLSTMNet(nn.Module):
        """Internal PyTorch module for the CNN–LSTM IDS."""

        def __init__(
            self,
            n_features: int,
            window_size: int,
            n_classes: int = 2,
            cnn_filters: int = 64,
            lstm_hidden: int = 128,
            lstm_layers: int = 1,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(n_features, cnn_filters, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(cnn_filters)
            self.conv2 = nn.Conv1d(cnn_filters, cnn_filters, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(cnn_filters)
            self.pool = nn.MaxPool1d(kernel_size=2)
            self.dropout_cnn = nn.Dropout(dropout)

            # After pooling, temporal dim is window_size // 2
            self.lstm = nn.LSTM(
                input_size=cnn_filters,
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            self.dropout_lstm = nn.Dropout(dropout)
            self.fc = nn.Linear(lstm_hidden, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (batch, window_size, n_features)
            x = x.permute(0, 2, 1)  # → (batch, n_features, window_size)
            x = torch.relu(self.bn1(self.conv1(x)))
            x = torch.relu(self.bn2(self.conv2(x)))
            x = self.pool(x)
            x = self.dropout_cnn(x)
            x = x.permute(0, 2, 1)  # → (batch, seq_len, cnn_filters)
            _, (h_n, _) = self.lstm(x)
            x = self.dropout_lstm(h_n[-1])  # last hidden state
            logits = self.fc(x)
            return logits


# ---------------------------------------------------------------------------
# Public wrapper with sklearn-style API
# ---------------------------------------------------------------------------

class CNNLSTMModel:
    """High-level wrapper for the CNN–LSTM IDS.

    Parameters
    ----------
    n_features : int
        Number of input features per time step.
    window_size : int
        Length of each input window (number of time steps).
    n_classes : int
        Number of output classes (2 for binary normal/attack).
    learning_rate : float
        Optimiser learning rate.
    epochs : int
        Training epochs.
    batch_size : int
        Mini-batch size.
    device : str
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        n_features: int = 10,
        window_size: int = 50,
        n_classes: int = 2,
        *,
        learning_rate: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 64,
        device: str = "cpu",
        cnn_filters: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        self.n_features = n_features
        self.window_size = window_size
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device

        self._model: Optional[Any] = None
        self._history: List[Dict[str, float]] = []

        if _TORCH_AVAILABLE:
            self._model = _CNNLSTMNet(
                n_features=n_features,
                window_size=window_size,
                n_classes=n_classes,
                cnn_filters=cnn_filters,
                lstm_hidden=lstm_hidden,
                lstm_layers=lstm_layers,
                dropout=dropout,
            ).to(device)
        else:
            import warnings
            warnings.warn(
                "PyTorch is not installed. CNNLSTMModel will operate in "
                "dummy mode (random predictions). Install PyTorch to enable "
                "real training.",
                stacklevel=2,
            )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        verbose: bool = False,
    ) -> List[Dict[str, float]]:
        """Train the model on windowed data.

        Parameters
        ----------
        X : ndarray, shape (n_samples, window_size, n_features)
        y : ndarray, shape (n_samples,)

        Returns
        -------
        list[dict]
            Per-epoch training history with ``loss`` and ``accuracy`` keys.
        """
        if not _TORCH_AVAILABLE or self._model is None:
            self._history = [{"epoch": 1, "loss": 0.0, "accuracy": 0.5}]
            return self._history

        model = self._model
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimiser = torch.optim.Adam(model.parameters(), lr=self.learning_rate)

        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._history = []
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            correct = 0
            total = 0
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimiser.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimiser.step()
                total_loss += loss.item() * X_batch.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += X_batch.size(0)

            avg_loss = total_loss / max(total, 1)
            accuracy = correct / max(total, 1)
            self._history.append(
                {"epoch": epoch, "loss": avg_loss, "accuracy": accuracy}
            )
            if verbose:
                print(
                    f"  Epoch {epoch}/{self.epochs} — "
                    f"loss: {avg_loss:.4f}, acc: {accuracy:.4f}"
                )

        return self._history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels.

        Parameters
        ----------
        X : ndarray, shape (n_samples, window_size, n_features)

        Returns
        -------
        ndarray, shape (n_samples,)
        """
        if not _TORCH_AVAILABLE or self._model is None:
            return np.zeros(X.shape[0], dtype=int)

        self._model.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32).to(self.device)
            logits = self._model(t)
            return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates.

        Parameters
        ----------
        X : ndarray, shape (n_samples, window_size, n_features)

        Returns
        -------
        ndarray, shape (n_samples, n_classes)
        """
        if not _TORCH_AVAILABLE or self._model is None:
            dummy = np.full((X.shape[0], self.n_classes), 1.0 / self.n_classes)
            return dummy

        self._model.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32).to(self.device)
            logits = self._model(t)
            probs = torch.softmax(logits, dim=1)
            return probs.cpu().numpy()

    @property
    def history(self) -> List[Dict[str, float]]:
        return self._history
