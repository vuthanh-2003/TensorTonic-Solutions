import math
import numpy as np

def gmm(X: list, k: int, max_iters: int = 100, seed: int = 42) -> tuple:
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.RandomState(seed)
    points = X.tolist()
    n, d = len(points), len(points[0])
    means = X[rng.choice(n, size=k, replace=False)].tolist()
    variances = [[1.0] * d for _ in range(k)]
    weights = [1.0 / k] * k

    def responsibilities():
        rows = []
        for point in points:
            log_values = []
            for j in range(k):
                total = 0.0
                for value, mean, variance in zip(point, means[j], variances[j]):
                    total += math.log(2.0 * math.pi * variance) + (value - mean) ** 2 / variance
                log_values.append(math.log(weights[j]) - 0.5 * total)
            top = max(log_values)
            values = [math.exp(value - top) for value in log_values]
            norm = sum(values)
            rows.append([value / norm for value in values])
        return rows

    for _ in range(max_iters):
        response = responsibilities()
        for j in range(k):
            mass = sum(row[j] for row in response)
            weights[j] = mass / n
            for c in range(d):
                means[j][c] = sum(row[j] * point[c] for row, point in zip(response, points)) / mass
                spread = sum(row[j] * (point[c] - means[j][c]) ** 2 for row, point in zip(response, points))
                variances[j][c] = spread / mass + 1e-6
    response = responsibilities()
    labels = [max(range(k), key=lambda j: row[j]) for row in response]
    return labels, [[round(value, 4) for value in row] for row in means], [round(value, 4) for value in weights]