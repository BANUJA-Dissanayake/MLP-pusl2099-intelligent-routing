# ROUTE FINDING (primary task): Nearest Neighbour baseline + 2-opt improvement
import numpy as np


def route_length(route, dist):
    return float(sum(dist[route[i]][route[i + 1]] for i in range(len(route) - 1)))


def nearest_neighbor_tsp(dist: np.ndarray, start_city: int = 0):
    """Baseline: always go to the closest unvisited city."""
    n = dist.shape[0]
    visited = [False] * n
    curr = start_city
    visited[curr] = True
    route = [curr]

    for _ in range(n - 1):
        best_next = None
        best_d = np.inf
        for nxt in range(n):
            if not visited[nxt] and dist[curr, nxt] < best_d:
                best_d = dist[curr, nxt]
                best_next = nxt
        curr = best_next
        visited[curr] = True
        route.append(curr)

    route.append(start_city)
    return route, route_length(route, dist)


def two_opt(route, d):
    """Reverse a part of the route whenever that makes it shorter."""
    route = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route) - 1):
                old = d[route[i - 1]][route[i]] + d[route[j]][route[j + 1]]
                new = d[route[i - 1]][route[j]] + d[route[i]][route[j + 1]]
                if new < old - 1e-9:
                    route[i:j + 1] = reversed(route[i:j + 1])
                    improved = True
    return route


def best_route_tsp(dist: np.ndarray, start_city: int = 0, n_starts: int = 20):
    """Nearest Neighbour from several start cities, each improved by 2-opt.
    The shortest result is kept and rotated to begin/end at start_city."""
    n = dist.shape[0]
    d = dist.tolist()                                   # plain lists = faster loops
    starts = [start_city] + [c for c in range(n) if c != start_city][:n_starts - 1]

    best, best_len = None, float("inf")
    for s in starts:
        route, _ = nearest_neighbor_tsp(dist, start_city=s)
        route = two_opt(route, d)
        length = route_length(route, d)
        if length < best_len:
            best, best_len = route, length

    cycle = best[:-1]                                   # open cycle
    k = cycle.index(start_city)
    cycle = cycle[k:] + cycle[:k]
    final = cycle + [start_city]
    return final, route_length(final, d)
