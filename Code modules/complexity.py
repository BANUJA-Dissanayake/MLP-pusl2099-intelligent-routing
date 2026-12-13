# SECTION C - Algorithmic and time complexity analysis
#   B = batch size, d = input features, h = hidden units, k = output classes,
#   P = number of parameters = d*h + h + h*k + k,  N = training samples,
#   n = number of cities,  S = number of start cities in the route search
import time
import numpy as np
from mlp import MLPClassifier
from optimizers import apply_optimizer_step, create_optimizer_state

OPTIMIZERS = ["SGD", "Momentum", "NAG", "AdaGrad", "RMSprop", "Adam"]


def print_complexity():
    items = [
        ("Forward pass (one batch)", "O(B(dh + hk))", "-",
         "X@W1 costs B*d*h, ReLU costs B*h, a1@W2 costs B*h*k, softmax costs B*k."),
        ("Backpropagation (one batch)", "O(B(dh + hk))", "-",
         "dW2 = a1^T dz2 (B*h*k), da1 = dz2 W2^T (B*h*k), dW1 = X^T dz1 (B*d*h): about 2x the forward pass."),
        ("SGD update", "O(P)", "O(1) extra",
         "2 operations per weight (multiply, subtract); nothing stored."),
        ("Momentum update", "O(P)", "O(P) extra",
         "4 operations per weight (scale v, add g, scale by lr, subtract); stores velocity v."),
        ("NAG update", "O(P)", "O(P) extra",
         "6 operations per weight (as Momentum, plus scale beta*v and add g); stores velocity v."),
        ("AdaGrad update", "O(P)", "O(P) extra",
         "7 operations per weight (g^2, accumulate, sqrt, +eps, lr/(.), times g, subtract); stores the running sum c."),
        ("RMSprop update", "O(P)", "O(P) extra",
         "9 operations per weight (as AdaGrad, plus rho*c, (1-rho)*g^2 and combining them); stores c."),
        ("Adam update", "O(P)", "O(2P) extra",
         "14 operations per weight (m: 3, v: 4, bias correction: 2, sqrt, +eps, lr*m_hat, divide, subtract); stores m and v."),
        ("One training epoch", "O(N(dh + hk))", "O(P)",
         "N/B steps, each costing B(dh+hk) for forward+backward plus O(P) for the update."),
        ("Nearest Neighbour route", "O(n^2)", "O(n)",
         "n steps, each scanning up to n cities."),
        ("2-opt (one pass)", "O(n^2)", "O(n)",
         "tries every pair (i, j) of edges; a full run repeats passes until no improvement."),
        ("Multi-start route search", "O(S * n^2 * passes)", "O(n)",
         "runs Nearest Neighbour + 2-opt from S different start cities."),
    ]
    print("\n--- Section C: Big-O complexity (B=batch, d=inputs, h=hidden, k=classes, "
          "P=parameters, N=samples, n=cities) ---")
    print("Operation counts = element-wise array operations per weight in apply_optimizer_step.")
    print("Per-parameter cost: every optimizer does a constant number of operations per weight,")
    print("so one weight update is O(1) and a full step over all weights is O(P), P = dh + h + hk + k.\n")
    print(f"{'Operation':30s} | {'Time':20s} | Extra memory")
    print("-" * 78)
    for name, t, m, why in items:
        print(f"{name:30s} | {t:20s} | {m}")
        print(f"    why: {why}")


def _avg_time(fn, reps):
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def empirical_scaling(reps=50, d=6, k=4, batch=64):
    """Measure real run time while the network grows: it should grow roughly linearly with P."""
    print("\n--- Section C: Measured time per operation (microseconds) as the network grows ---")
    print(f"{'h':>5s} | {'P':>7s} | {'fwd+bwd':>8s} | " + " | ".join(f"{o:>8s}" for o in OPTIMIZERS))
    print("-" * (30 + 11 * len(OPTIMIZERS)))
    rng = np.random.default_rng(0)
    last = None
    for h in (64, 256, 1024, 4096):
        model = MLPClassifier(d, h, k, seed=1)
        X = rng.normal(size=(batch, d))
        y = rng.integers(0, k, size=batch)
        P = d * h + h + h * k + k

        def fb():
            _, cache = model.forward(X)
            return model.backward(cache, y)

        t_fb = _avg_time(fb, reps)
        grads = fb()
        row = []
        for opt in OPTIMIZERS:
            params = {"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2}
            state = {}
            if opt in ("Momentum", "NAG"):
                state["v"] = create_optimizer_state(params)
            elif opt in ("AdaGrad", "RMSprop"):
                state["cache"] = create_optimizer_state(params)
            elif opt == "Adam":
                state["m"] = create_optimizer_state(params)
                state["v"] = create_optimizer_state(params)
            row.append(_avg_time(lambda: apply_optimizer_step(opt, params, grads, state, 1), reps))
        print(f"{h:5d} | {P:7d} | {t_fb * 1e6:8.1f} | " + " | ".join(f"{t * 1e6:8.1f}" for t in row))
        last = (P, row)

    P, row = last
    print("\nNanoseconds per parameter at the largest size (close to constant => O(P) per step):")
    print("  " + ", ".join(f"{o} {t * 1e9 / P:.1f}" for o, t in zip(OPTIMIZERS, row)))
