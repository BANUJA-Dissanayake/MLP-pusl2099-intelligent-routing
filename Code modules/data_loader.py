"""
SECTION A - Data loading and feature preprocessing

Input : n x n distance matrix D (CSV, city names in first row/column).
Samples: one sample for every ordered pair of different cities (i, j)
         -> n*(n-1) = 9,900 samples for n = 100.

Features (6 per pair, in this order):
    1. d_ij                    distance from city i to city j
    2. mean(D[i, :])           average distance from city i (includes the 0 to itself)
    3. std(D[i, :])            spread of distances from city i (includes the 0 to itself)
    4. min(D[k, j], k != j)    distance from city j to its closest OTHER city
                               (diagonal ignored, so it is not always 0)
    5. d_ij / mean(D[i, :])    distance relative to city i's average
    6. d_ij - feature 4        extra distance compared with j's closest other city

Label (4 classes) = rank of city j when all cities are sorted by distance
from city i (rank 0 is city i itself, so the nearest other city has rank 1):
    class 0 : rank 1        nearest city          (1 per row)
    class 1 : rank 2 - 5    very close            (4 per row)
    class 2 : rank 6 - 15   medium distance       (10 per row)
    class 3 : rank 16+      far away              (84 per row, ~85% of data)

Preprocessing done in main.py:
    - stratified split: 64% train / 16% validation / 20% test
    - StandardScaler fitted on the TRAINING set only (no data leakage)
"""
import os
import numpy as np
import pandas as pd


def ensure_tsp_csv(csv_path: str, n_cities: int = 100, seed: int = 42):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, index_col=0)
        return df.values.astype(np.float64)

    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, size=(n_cities, 2))
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.round(np.sqrt(np.sum(diff ** 2, axis=-1)), 2)
    np.fill_diagonal(dist, 0.0)

    cities = [f"City_{i}" for i in range(n_cities)]
    df = pd.DataFrame(dist, index=cities, columns=cities)
    df.to_csv(csv_path)
    return dist


def load_tsp_dataset(csv_path: str):
    dist = ensure_tsp_csv(csv_path, n_cities=100, seed=42)
    n = dist.shape[0]

    row_means = dist.mean(axis=1, keepdims=True)
    row_stds = dist.std(axis=1, keepdims=True) + 1e-8
    # Column minimum must ignore the zero diagonal (a city's distance to itself),
    # otherwise every column minimum is 0 and feature 6 just repeats feature 1.
    col_mins = np.where(np.eye(n, dtype=bool), np.inf, dist).min(axis=0, keepdims=True)

    features, labels = [], []
    for i in range(n):
        order = np.argsort(dist[i])
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n)

        for j in range(n):
            if i == j:
                continue
            d_ij = dist[i, j]
            feat = [
                d_ij,
                row_means[i, 0],
                row_stds[i, 0],
                col_mins[0, j],
                d_ij / (row_means[i, 0] + 1e-8),
                d_ij - col_mins[0, j],
            ]
            if ranks[j] <= 1:
                cls = 0
            elif ranks[j] <= 5:
                cls = 1
            elif ranks[j] <= 15:
                cls = 2
            else:
                cls = 3

            features.append(feat)
            labels.append(cls)

    return dist, np.array(features, dtype=np.float64), np.array(labels, dtype=np.int64)
