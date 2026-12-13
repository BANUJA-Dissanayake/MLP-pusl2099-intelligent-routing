# Main file - run:  python main.py                (uses tsp_data_100_distance_matrix.csv)
#                   python main.py my_file.csv
#
# Console output is organised like the coursework:
#   Route finding (primary task) -> Section A -> Section B -> Section C
# The 7 code modules are in the 'Code modules' folder.
import os
import sys
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# The code modules live in the 'Code modules' folder next to this file
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "Code modules"))

from data_loader import load_tsp_dataset
from tsp_route import nearest_neighbor_tsp, best_route_tsp
from mlp import MLPClassifier
from trainer import train_with_optimizer
from analysis import convergence_summary, per_class_report
from complexity import print_complexity, empirical_scaling


HIDDEN_DIM = 32   # hidden units
N_CLASSES = 4    # output classes


def main():
    t_start_all = time.perf_counter()
    csv_name = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "tsp_data_100_distance_matrix.csv")
    dist, X, y = load_tsp_dataset(csv_name)
    n = dist.shape[0]

    # ================= ROUTE FINDING (primary task) =================
    _, nn_len = nearest_neighbor_tsp(dist, start_city=0)
    t0 = time.perf_counter()
    route, best_len = best_route_tsp(dist, start_city=0)
    route_time = time.perf_counter() - t0
    assert sorted(route[:-1]) == list(range(n)), "route must visit every city once"

    print("=== ROUTE FINDING ===")
    print(f"TSP Matrix: {n}x{n}")
    print(f"Nearest Neighbour distance: {nn_len:.2f}")
    print(f"Best route distance (NN + 2-opt): {best_len:.2f} "
          f"({100 * (nn_len - best_len) / nn_len:.1f}% shorter) | Time: {route_time:.2f} s")
    print(f"TSP Route (n={n}): " + " -> ".join(f"City_{c}" for c in route))

    # ================= SECTION A =================
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    counts = np.bincount(y, minlength=4)
    print("\n=== SECTION A: System formulation & MLP architecture ===")
    print(f"Samples: {X.shape[0]} (one per ordered city pair) | Features: {X.shape[1]} | MLP: {X.shape[1]} -> {HIDDEN_DIM} (ReLU) -> {N_CLASSES} (softmax)")
    print("Class distribution: " + " | ".join(f"class {c}: {counts[c]} ({100 * counts[c] / len(y):.1f}%)" for c in range(4)))
    print(f"Split (stratified): train {len(y_train)} | validation {len(y_val)} | test {len(y_test)} | scaler fitted on train only")

    base_model = MLPClassifier(input_dim=X_train.shape[1], hidden_dim=HIDDEN_DIM, output_dim=N_CLASSES, seed=42)
    init_weights = base_model.clone_weights()

    # ================= SECTION B =================
    optimizers = ["SGD", "Momentum", "NAG", "AdaGrad", "RMSprop", "Adam"]
    epochs = 30
    results = {}

    print("\n=== SECTION B: Optimizer comparative evaluation ===")
    print(f"{'Optimizer':10s} | {'Val Acc':8s} | {'Test Acc':8s} | {'Train Loss':10s} | {'Avg Epoch':12s}")
    print("-" * 64)
    for opt in optimizers:
        res = train_with_optimizer(
            opt_name=opt, init_weights=init_weights,
            X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
            epochs=epochs, batch_size=64, lr=0.01, seed=42,
        )
        results[opt] = res
        print(f"{opt:10s} | {res['final_val_acc']:7.2f}% | {res['test_acc']:7.2f}% | "
              f"{res['final_loss']:10.4f} | {res['avg_epoch_ms']:9.2f} ms")

    with open(os.path.join(BASE, "results_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Optimizer", "Val Acc %", "Test Acc %", "Final Train Loss", "Avg Epoch ms"])
        for opt in optimizers:
            r = results[opt]
            w.writerow([opt, round(r["final_val_acc"], 2), round(r["test_acc"], 2),
                        round(r["final_loss"], 4), round(r["avg_epoch_ms"], 2)])

    convergence_summary(results, optimizers, out_file=os.path.join(BASE, "convergence_table.csv"))
    per_class_report(results, optimizers, y_test)

    styles = {
        "SGD": ("-", "o"), "Momentum": ("--", "s"), "NAG": (":", "^"),
        "AdaGrad": ("-.", "D"), "RMSprop": ("-", "x"), "Adam": ("--", "v"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    epoch_axis = np.arange(1, epochs + 1)
    for opt in optimizers:
        ls, mk = styles[opt]
        axes[0].plot(epoch_axis, results[opt]["loss"], ls, marker=mk, markersize=4, markevery=3, label=opt)
        axes[1].plot(epoch_axis, results[opt]["val_acc"], ls, marker=mk, markersize=4, markevery=3, label=opt)
    axes[0].set_title("Training Loss vs. Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[1].set_title("Validation Accuracy vs. Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "optimizer_comparison.png"), dpi=150)

    # ================= SECTION C =================
    print("\n=== SECTION C: Algorithmic & time complexity analysis ===")
    print_complexity()
    empirical_scaling()

    elapsed_total = time.perf_counter() - t_start_all
    print(f"\nSaved optimizer_comparison.png, results_table.csv, convergence_table.csv | "
          f"Total Elapsed Time: {elapsed_total:.3f} s")


if __name__ == "__main__":
    main()
