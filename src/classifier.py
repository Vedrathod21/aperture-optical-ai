"""
Simple digital backend classifier for Aperture optical measurements.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional


class LinearClassifier:
    """
    Multi-class logistic regression trained with gradient descent.
    Intentionally simple so the optical front-end carries most of the work.
    """

    def __init__(self, n_features: int, n_classes: int = 10, lr: float = 0.05, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.01, size=(n_features, n_classes)).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)
        self.lr = lr
        self.n_classes = n_classes

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / (exp.sum(axis=1, keepdims=True) + 1e-8)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X).argmax(axis=1)

    def loss_and_grad(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        probs = self.forward(X)
        n = X.shape[0]
        # one-hot
        Y = np.zeros_like(probs)
        Y[np.arange(n), y] = 1.0
        loss = -np.mean(np.log(probs[np.arange(n), y] + 1e-8))
        dlogits = (probs - Y) / n
        dW = X.T @ dlogits
        db = dlogits.sum(axis=0)
        return float(loss), dW, db

    def step(self, dW: np.ndarray, db: np.ndarray) -> None:
        self.W -= self.lr * dW
        self.b -= self.lr * db

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 40,
        batch_size: int = 64,
        verbose: bool = True,
    ) -> list:
        history = []
        n = X.shape[0]
        for ep in range(epochs):
            idx = np.random.permutation(n)
            total_loss = 0.0
            for start in range(0, n, batch_size):
                batch_idx = idx[start : start + batch_size]
                loss, dW, db = self.loss_and_grad(X[batch_idx], y[batch_idx])
                self.step(dW, db)
                total_loss += loss * len(batch_idx)
            avg = total_loss / n
            history.append(avg)
            if verbose and (ep + 1) % 10 == 0:
                acc = (self.predict(X) == y).mean()
                print(f"  Epoch {ep+1:3d}  loss={avg:.4f}  train_acc={acc*100:.1f}%")
        return history


def train_optical_classifier(
    encoder,
    images: np.ndarray,
    labels: np.ndarray,
    epochs: int = 50,
    test_split: float = 0.2,
    seed: int = 123,
    verbose: bool = True,
) -> dict:
    """
    End-to-end training pipeline:
    1. Encode all images through the optical front-end
    2. Train a linear classifier on the sensor measurements
    3. Report train / test accuracy
    """
    rng = np.random.default_rng(seed)
    n = images.shape[0]
    idx = rng.permutation(n)
    n_test = int(n * test_split)
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    if verbose:
        print("Encoding training set through optical front-end...")
    X_train = encoder.encode(images[train_idx], add_noise=True)
    y_train = labels[train_idx]
    X_test = encoder.encode(images[test_idx], add_noise=True)
    y_test = labels[test_idx]

    if verbose:
        print(f"  Measurement dim: {X_train.shape[1]}")
    if verbose:
        print(f"  Train samples: {len(y_train)}  Test samples: {len(y_test)}")

    clf = LinearClassifier(n_features=X_train.shape[1], n_classes=10, lr=0.08, seed=seed)
    history = clf.fit(X_train, y_train, epochs=epochs, verbose=verbose)

    train_acc = (clf.predict(X_train) == y_train).mean()
    test_acc = (clf.predict(X_test) == y_test).mean()

    print(f"\nFinal  train_acc={train_acc*100:.2f}%  test_acc={test_acc*100:.2f}%")
    return {
        "classifier": clf,
        "history": history,
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "X_test": X_test,
        "y_test": y_test,
    }
