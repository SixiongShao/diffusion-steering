"""Full balanced quadratic transport for the two-dimensional replay experiments."""

import numpy as np
from scipy.spatial.distance import cdist


def squared_distances(points_a, points_b):
    """Pairwise squared Euclidean costs on the supplied spatial coordinates."""
    return cdist(points_a, points_b, metric="sqeuclidean")


def exact_w2_cost(weights_a, weights_b, squared_cost):
    """Return W2 in distance units. Verify the unregularized LP solution."""
    from ot import emd

    a = np.asarray(weights_a, dtype=np.float64)
    b = np.asarray(weights_b, dtype=np.float64)
    cost = np.ascontiguousarray(squared_cost, dtype=np.float64)
    if (
        a.ndim != 1
        or b.ndim != 1
        or cost.shape != (a.size, b.size)
        or not np.isfinite(cost).all()
        or np.any(cost < 0)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(a < 0)
        or np.any(b < 0)
        or a.sum() <= 0
        or b.sum() <= 0
    ):
        raise ValueError("Expected finite nonnegative masses and squared costs.")
    a, b = a / a.sum(), b / b.sum()
    plan, info = emd(a, b, cost, log=True, numItermax=1_000_000, numThreads=1)
    marginal_error = max(np.max(np.abs(plan.sum(axis=1) - a)), np.max(np.abs(plan.sum(axis=0) - b)))
    primal = float(np.einsum("ij,ij->", plan, cost))
    dual = float(a @ info["u"] + b @ info["v"])
    tol = 1e-9 * max(1.0, cost.max())
    if (
        info["warning"] is not None
        or marginal_error > 1e-10
        or plan.min() < -1e-12
        or not np.isfinite([primal, dual]).all()
        or abs(primal - dual) > tol
        or np.max(info["u"][:, None] + info["v"] - cost) > tol
    ):
        raise RuntimeError(
            f"Balanced transport failed verification: {info['warning']}, "
            f"marginal residual {marginal_error:g}, duality gap {primal - dual:g}"
        )
    return float(np.sqrt(max(0.0, primal)))


def exact_w2(points_a, weights_a, points_b, weights_b):
    return exact_w2_cost(weights_a, weights_b, squared_distances(points_a, points_b))
