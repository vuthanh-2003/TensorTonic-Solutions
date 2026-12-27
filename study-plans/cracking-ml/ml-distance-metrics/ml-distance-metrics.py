import math


def distance_metric(x: list, y: list, metric: str, p: float = 2) -> float:
    differences = [abs(float(a) - float(b)) for a, b in zip(x, y)]
    if metric == "euclidean":
        value = math.hypot(*differences)
    elif metric == "manhattan":
        value = math.fsum(differences)
    elif metric == "chebyshev":
        value = max(differences)
    elif metric == "minkowski":
        scale = max(differences)
        if scale == 0:
            return 0.0
        total = math.fsum((delta / scale) ** p for delta in differences)
        value = scale * total ** (1.0 / p)
    else:
        scale_x = max(map(abs, x))
        scale_y = max(map(abs, y))
        if scale_x == 0 or scale_y == 0:
            return 0.0
        u = [a / scale_x for a in x]
        v = [b / scale_y for b in y]
        dot = math.fsum(a * b for a, b in zip(u, v))
        value = 1.0 - dot / (math.hypot(*u) * math.hypot(*v))
    return round(value, 4)