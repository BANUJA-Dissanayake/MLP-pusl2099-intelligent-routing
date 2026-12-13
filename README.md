# MLP Optimizer Benchmark & TSP Routing

Repository: https://github.com/BANUJA-Dissanayake/MLP-pusl2099-intelligent-routing

A Multilayer Perceptron (MLP) built **from scratch with NumPy** (no deep-learning framework) used to compare **6 optimizers** on a 100-city Travelling Salesman (TSP) distance matrix. The project also finds a short round-trip route through all cities using Nearest Neighbour + 2-opt.

Built for the module **PUSL2099 - Algorithms for Machine Learning** (NSBM / University of Plymouth), coursework C1.

## Features

- MLP with one ReLU hidden layer, softmax output, cross-entropy loss and hand-written backpropagation
- 6 optimizers implemented by hand: **SGD, Momentum, NAG, AdaGrad, RMSprop, Adam**
- Fair comparison: identical initial weights, epochs, batch size, learning rate and data shuffling
- Records training loss, validation accuracy and time per epoch, and final test accuracy
- Route finding: Nearest Neighbour baseline improved with 2-opt (multi-start)
- Big-O complexity table printed at the end of each run (Section C)

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Entry point: runs route finding, optimizer benchmark, charts and complexity table |
| `Code modules/data_loader.py` | Loads the distance-matrix CSV, builds features and labels (Section A) |
| `Code modules/mlp.py` | MLP model: forward pass, loss, backpropagation (Section A) |
| `Code modules/optimizers.py` | The 6 optimizer update rules (Section B) |
| `Code modules/trainer.py` | Training loop that records loss, accuracy and time per epoch (Section B) |
| `Code modules/analysis.py` | Convergence analysis and per-class recall (Section B) |
| `Code modules/tsp_route.py` | Nearest Neighbour and 2-opt route finding |
| `Code modules/complexity.py` | Big-O table with reasoning, plus measured run times (Section C) |
| `tsp_data_100_distance_matrix.csv` | 100-city distance matrix (input data) |
| `requirements.txt` | Python libraries needed |
| `.gitignore` | Files git should ignore |

## Coursework sections map

| Coursework section | Where it is in the code | Console heading |
|---|---|---|
| **Section A** - System formulation & MLP architecture (maths model, loss, feature preprocessing) | `Code modules/mlp.py` (equations in the docstring), `Code modules/data_loader.py` (features and labels in the docstring) | `=== SECTION A ===` |
| **Section B** - Optimizer comparative evaluation (charts, accuracy tables, convergence analysis) | `Code modules/optimizers.py`, `Code modules/trainer.py`, `Code modules/analysis.py`, `main.py` | `=== SECTION B ===` |
| **Section C** - Algorithmic & time complexity (forward pass, backpropagation, per-parameter updates) | `Code modules/complexity.py` | `=== SECTION C ===` |
| Primary task - best round-trip route | `Code modules/tsp_route.py` | `=== ROUTE FINDING ===` |

## Requirements

- Python 3.9 or newer
- Libraries: `numpy`, `pandas`, `matplotlib`, `scikit-learn`

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/BANUJA-Dissanayake/MLP-pusl2099-intelligent-routing.git
cd MLP-pusl2099-intelligent-routing
```

### 2. (Recommended) Create a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```bat
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install the libraries

Install everything at once:

```bash
pip install -r requirements.txt
```

or install each library separately:

```bash
pip install numpy
pip install pandas
pip install matplotlib
pip install scikit-learn
```

or in a single command:

```bash
pip install numpy pandas matplotlib scikit-learn
```

> If `pip` is not recognised, use `python -m pip install ...` (or `py -m pip install ...` on Windows).

## Usage

Run with the included dataset:

```bash
python main.py
```

Run with your own distance-matrix CSV:

```bash
python main.py your_file.csv
```

If the CSV file does not exist, a random 100-city dataset is generated automatically.

### CSV format

A square distance matrix with city names in the first row and first column:

```
,City_0,City_1,City_2,...
City_0,0.0,34.5,12.8,...
City_1,34.5,0.0,56.1,...
```

### Output files

| File | Content |
|---|---|
| `optimizer_comparison.png` | Training loss vs epochs and validation accuracy vs epochs for all optimizers |
| `results_table.csv` | Final accuracy, loss and time per epoch for each optimizer |
| `convergence_table.csv` | Loss at epochs 1/10/30, epochs to reach the loss target, stability of validation accuracy |

## Results (100 cities, 30 epochs, batch size 64, learning rate 0.01)

### Route

| Method | Total distance |
|---|---|
| Nearest Neighbour | 991.46 |
| Nearest Neighbour + 2-opt | **815.66** (17.7% shorter) |

The route starts and ends at `City_0` and visits every city exactly once. It is a heuristic result: very good, but not proven to be the optimal tour.

### Optimizer benchmark

| Optimizer | Val Acc | Test Acc | Final Train Loss | Avg time / epoch |
|---|---|---|---|---|
| SGD | 91.79% | 91.82% | 0.2270 | ~4.6 ms |
| Momentum | 96.53% | 96.67% | 0.0933 | ~4.8 ms |
| NAG | 96.53% | 96.67% | 0.0925 | ~5.0 ms |
| AdaGrad | 92.74% | 92.73% | 0.1951 | ~5.2 ms |
| RMSprop | 96.72% | 96.72% | 0.0693 | ~5.5 ms |
| Adam | 96.28% | 96.46% | 0.0744 | ~6.7 ms |

Times depend on your computer and change slightly on every run. Accuracies and losses are reproducible (fixed random seeds).

![Optimizer comparison](optimizer_comparison.png)

### Per-class recall (test set, %)

Accuracy alone hides a problem: about 85% of the samples are class 3 ("far"), so always guessing class 3 scores 84.85%.

| Optimizer | Class 0 (nearest) | Class 1 | Class 2 | Class 3 | Macro avg |
|---|---|---|---|---|---|
| SGD | 0.00 | 0.00 | 74.00 | 99.40 | 43.35 |
| Momentum | 0.00 | 83.75 | 86.00 | 99.70 | 67.36 |
| NAG | 0.00 | 82.50 | 87.00 | 99.64 | 67.29 |
| AdaGrad | 0.00 | 8.75 | 80.50 | 99.29 | 47.13 |
| RMSprop | 75.00 | 82.50 | 90.00 | 98.45 | 86.49 |
| Adam | 80.00 | 86.25 | 82.00 | 98.87 | **86.78** |
| Always class 3 | 0.00 | 0.00 | 0.00 | 100.00 | 25.00 |

RMSprop and Adam are the only optimizers that learn the rare "nearest city" class in 30 epochs, although Momentum, NAG, RMSprop and Adam all reach almost the same plain accuracy (within about 0.3%).

### Convergence (target train loss = 0.15)

| Optimizer | Loss ep 1 | Loss ep 10 | Loss ep 30 | Epochs to reach 0.15 | Val-acc std (last 10 epochs) |
|---|---|---|---|---|---|
| SGD | 0.5743 | 0.316 | 0.227 | not reached | 0.196 |
| Momentum | 0.32 | 0.1454 | 0.0933 | 10 | 0.192 |
| NAG | 0.3196 | 0.1452 | 0.0925 | 10 | 0.171 |
| AdaGrad | 0.4544 | 0.2598 | 0.1951 | not reached | 0.241 |
| RMSprop | 0.2028 | 0.0826 | 0.0693 | 2 | 0.396 |
| Adam | 0.2452 | 0.0842 | 0.0744 | 3 | 0.571 |

RMSprop and Adam converge fastest but their validation accuracy fluctuates the most (a higher learning rate would make this worse).

## How it works

1. **Data:** for every ordered pair of cities (i, j) the code builds 6 features from the distance matrix (the distance, row mean/std, column minimum, and two ratios). The label is a class from 0 to 3 based on how close city j is to city i (nearest, very close, medium, far).
2. **Model:** a 6 -> 32 -> 4 MLP (ReLU hidden layer, softmax output).
3. **Training:** mini-batch gradient descent with each of the 6 optimizers, always starting from the same initial weights.
4. **Route:** Nearest Neighbour from several start cities, each improved by 2-opt; the shortest result is kept.

### Optimizer update rules

| Optimizer | Update |
|---|---|
| SGD | `w = w - lr * g` |
| Momentum | `v = b*v + g;  w = w - lr * v` |
| NAG | `v = b*v + g;  w = w - lr * (g + b*v)` |
| AdaGrad | `c = c + g^2;  w = w - lr * g / (sqrt(c) + eps)` |
| RMSprop | `c = r*c + (1-r)*g^2;  w = w - lr * g / (sqrt(c) + eps)` |
| Adam | `m, v` moving averages of `g, g^2` with bias correction; `w = w - lr * m_hat / (sqrt(v_hat) + eps)` |

## Complexity (Section C)

`python main.py` also measures real run times while the network grows (hidden size 64 to 4096) to check that every optimizer step scales linearly with the number of parameters.

`B` = batch size, `d` = inputs, `h` = hidden units, `k` = classes, `P` = parameters, `n` = cities.

| Operation | Time | Extra memory |
|---|---|---|
| Forward pass (one batch) | O(B(dh + hk)) | - |
| Backpropagation (one batch) | O(B(dh + hk)) | - |
| SGD update | O(P) | O(1) |
| Momentum / NAG update | O(P) | O(P) |
| AdaGrad / RMSprop update | O(P) | O(P) |
| Adam update | O(P) | O(2P) |
| Nearest Neighbour | O(n^2) | O(n) |
| 2-opt (one pass) | O(n^2) | O(n) |

## Notes and limitations

- Feature 4 (closest other city to j) ignores the zero diagonal of the distance matrix; an earlier version included it, which made that feature always 0.
- The MLP classifies city pairs by distance class; the route itself is found by Nearest Neighbour + 2-opt, not by the MLP.
- About 85% of the pairs belong to class 3 ("far"), so a model that always predicts class 3 would already score about 85% accuracy. Accuracy alone should therefore be read with care.
- All optimizers use the same learning rate (0.01) and no hyperparameter tuning, to keep the comparison fair.
- A 100,000-city distance matrix would need about 80 GB of memory, so this project is intended for small and medium n.
