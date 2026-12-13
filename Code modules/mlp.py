"""
SECTION A - Mathematical model of the MLP decision block

Architecture: input (d = 6) -> hidden (h = 32, ReLU) -> output (k = 4, softmax)

Forward pass (batch X with B rows):
    z1 = X W1 + b1                 shape (B, h)
    a1 = ReLU(z1) = max(0, z1)
    z2 = a1 W2 + b2                shape (B, k)
    p  = softmax(z2),  p_ic = exp(z2_ic) / sum_c exp(z2_ic)

Loss (categorical cross-entropy, y_i = true class of sample i):
    L = -(1/B) * sum_i log(p_i,y_i)

Backpropagation:
    dz2 = (p - onehot(y)) / B
    dW2 = a1^T dz2          db2 = sum_rows(dz2)
    da1 = dz2 W2^T
    dz1 = da1 * 1[z1 > 0]   (ReLU derivative)
    dW1 = X^T dz1           db1 = sum_rows(dz1)

Weights use He initialisation: W ~ Normal(0, sqrt(2 / fan_in)), biases = 0.
"""
import numpy as np


class MLPClassifier:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, output_dim))
        self.b2 = np.zeros((1, output_dim), dtype=np.float64)

    def clone_weights(self):
        return (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())

    def set_weights(self, weights):
        self.W1, self.b1, self.W2, self.b2 = [w.copy() for w in weights]

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    def forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.W2 + self.b2
        probs = self.softmax(logits)
        cache = (X, z1, a1, probs)
        return probs, cache

    @staticmethod
    def cross_entropy_loss(probs: np.ndarray, y: np.ndarray) -> float:
        m = y.shape[0]
        clipped = np.clip(probs[np.arange(m), y], 1e-12, 1.0)
        return float(-np.mean(np.log(clipped)))

    def backward(self, cache, y: np.ndarray):
        X, z1, a1, probs = cache
        m = y.shape[0]

        dlogits = probs.copy()
        dlogits[np.arange(m), y] -= 1.0
        dlogits /= m

        dW2 = a1.T @ dlogits
        db2 = np.sum(dlogits, axis=0, keepdims=True)

        da1 = dlogits @ self.W2.T
        dz1 = da1 * (z1 > 0.0).astype(np.float64)

        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == y) * 100.0)
