# SECTION B - Convergence analysis and per-class evaluation
import csv
import numpy as np


def convergence_summary(results, optimizers, target_loss=0.15, out_file="convergence_table.csv"):
    """How fast and how smoothly does each optimizer converge?"""
    print(f"\n--- Section B: Convergence analysis (target train loss = {target_loss}) ---")
    head = ["Optimizer", "Loss ep1", "Loss ep10", "Loss ep30",
            f"Epochs to <={target_loss}", "Val-acc std (last 10)", "Best val acc (epoch)"]
    print(f"{head[0]:10s} | {head[1]:8s} | {head[2]:9s} | {head[3]:9s} | {head[4]:15s} | {head[5]:21s} | {head[6]}")
    print("-" * 105)

    rows = []
    for opt in optimizers:
        loss = results[opt]["loss"]
        acc = results[opt]["val_acc"]
        reached = next((i + 1 for i, v in enumerate(loss) if v <= target_loss), None)
        reached_txt = str(reached) if reached else "not reached"
        stability = float(np.std(acc[-10:]))
        best_epoch = int(np.argmax(acc)) + 1
        rows.append([opt, round(loss[0], 4), round(loss[min(9, len(loss) - 1)], 4), round(loss[-1], 4),
                     reached_txt, round(stability, 3), f"{max(acc):.2f} ({best_epoch})"])
        print(f"{opt:10s} | {loss[0]:8.4f} | {loss[min(9, len(loss) - 1)]:9.4f} | {loss[-1]:9.4f} | "
              f"{reached_txt:15s} | {stability:21.3f} | {max(acc):.2f} ({best_epoch})")

    with open(out_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def per_class_report(results, optimizers, y_test):
    """Accuracy can be misleading because ~85% of samples are class 3."""
    print("\n--- Section B: Per-class recall on the test set (%) ---")
    print(f"{'Optimizer':14s} | {'Class 0':8s} | {'Class 1':8s} | {'Class 2':8s} | {'Class 3':8s} | Macro avg")
    print("-" * 74)
    for opt in optimizers:
        pred = results[opt]["test_pred"]
        rec = [100.0 * np.mean(pred[y_test == c] == c) for c in range(4)]
        print(f"{opt:14s} | " + " | ".join(f"{r:8.2f}" for r in rec) + f" | {np.mean(rec):8.2f}")

    base_acc = 100.0 * np.mean(y_test == 3)
    print(f"{'Always class 3':14s} | {0:8.2f} | {0:8.2f} | {0:8.2f} | {100:8.2f} | {25:8.2f}")
    print(f"Baseline: always predicting class 3 already gives {base_acc:.2f}% accuracy, "
          f"so compare optimizers with macro-average recall as well.")
