# SECTION B - Training loop (records loss, accuracy and time per epoch)
import time
import numpy as np
from mlp import MLPClassifier
from optimizers import create_optimizer_state, apply_optimizer_step


def train_with_optimizer(
    opt_name: str,
    init_weights,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 0.01,
    seed: int = 42,
):
    hidden_dim = init_weights[0].shape[1]   # W1 is (input, hidden)
    output_dim = init_weights[2].shape[1]   # W2 is (hidden, classes)
    model = MLPClassifier(input_dim=X_train.shape[1], hidden_dim=hidden_dim, output_dim=output_dim, seed=seed)
    model.set_weights(init_weights)

    state = {}
    if opt_name in ("Momentum", "NAG"):
        state["v"] = create_optimizer_state({"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2})
    elif opt_name in ("AdaGrad", "RMSprop"):
        state["cache"] = create_optimizer_state({"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2})
    elif opt_name == "Adam":
        state["m"] = create_optimizer_state({"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2})
        state["v"] = create_optimizer_state({"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2})

    rng = np.random.default_rng(seed)
    n_samples = X_train.shape[0]
    step_count = 0

    loss_history = []
    val_acc_history = []
    epoch_times = []

    for _ in range(epochs):
        t0 = time.perf_counter()
        indices = rng.permutation(n_samples)
        X_shuf = X_train[indices]
        y_shuf = y_train[indices]

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            xb = X_shuf[start:end]
            yb = y_shuf[start:end]

            probs, cache = model.forward(xb)
            grads = model.backward(cache, yb)
            step_count += 1

            params = {"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2}
            apply_optimizer_step(opt_name, params, grads, state, step_count, lr=lr)
            model.W1, model.b1, model.W2, model.b2 = params["W1"], params["b1"], params["W2"], params["b2"]

        t1 = time.perf_counter()
        epoch_times.append(t1 - t0)

        train_probs, _ = model.forward(X_train)
        loss_history.append(model.cross_entropy_loss(train_probs, y_train))
        val_acc_history.append(model.accuracy(X_val, y_val))

    return {
        "loss": loss_history,
        "val_acc": val_acc_history,
        "test_acc": model.accuracy(X_test, y_test),
        "test_pred": model.predict(X_test),
        "avg_epoch_ms": float(np.mean(epoch_times) * 1000.0),
        "final_val_acc": val_acc_history[-1],
        "final_loss": loss_history[-1],
    }
