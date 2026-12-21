from collections import deque
import math
import numpy as np

def dbscan(X: list, eps: float = 0.5, min_samples: int = 5) -> list:
    X = np.asarray(X, dtype=np.float64)
    points = X.tolist()
    n = len(points)

    def neighbors(index):
        found = []
        for other in range(n):
            total = 0.0
            for a, b in zip(points[index], points[other]):
                total += (a - b) * (a - b)
            if math.sqrt(total) <= eps:
                found.append(other)
        return found

    labels = [-1] * n
    visited = [False] * n
    cluster = 0
    for point in range(n):
        if visited[point]:
            continue
        visited[point] = True
        seed = neighbors(point)
        if len(seed) < min_samples:
            continue
        labels[point] = cluster
        queue = deque(seed)
        queued = set(seed)
        while queue:
            neighbor = queue.popleft()
            if not visited[neighbor]:
                visited[neighbor] = True
                reached = neighbors(neighbor)
                if len(reached) >= min_samples:
                    for candidate in reached:
                        if candidate not in queued:
                            queue.append(candidate)
                            queued.add(candidate)
            if labels[neighbor] == -1:
                labels[neighbor] = cluster
        cluster += 1
    return labels