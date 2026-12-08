"""Weighted particle dynamics and analytic expert actions for the three benchmarks."""

from dataclasses import dataclass

import numpy as np


FEATURE_NAMES = {
    "affine": ("t", "m", "V"),
    "ridge": ("t", "q"),
    "clusters": ("t", "z1", "z2"),
}
ACTION_NAMES = {
    "affine": ("g", "b"),
    "ridge": ("g", "b"),
    "clusters": ("u1", "u2"),
}
DIFFUSIONS = {
    "affine": np.array([1.0]),
    "ridge": np.array([0.25, 0.35]),
    "clusters": np.array([0.75, 0.75]),
}
TARGET_MASS = np.array([0.20, 0.50, 0.30])
INITIAL_MASS = np.array([0.14, 0.36, 0.50])
TARGET_LOG_RATIO = np.log(TARGET_MASS[:2] / TARGET_MASS[2])
JOINT_TILT_LOG_RATIO = TARGET_LOG_RATIO + np.array([0.90, -0.90])
GROUP_ANGLES = np.pi / 2 + np.arange(3) * (2 * np.pi / 3)


@dataclass(frozen=True)
class State:
    """Particle positions, unnormalized log weights, and fixed zero-based labels."""

    points: np.ndarray
    log_weights: np.ndarray
    labels: np.ndarray


def normalized_weights(log_weights):
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()


def anchors(time):
    speed = 2 * np.pi / 3
    angle = GROUP_ANGLES + speed * time
    radial = np.column_stack([np.cos(angle), np.sin(angle)])
    tangent = np.column_stack([-radial[:, 1], radial[:, 0]])
    radius = 0.30 + 0.90 * np.cos(np.pi * time) ** 2
    radial_speed = -0.90 * np.pi * np.sin(2 * np.pi * time)
    return radius * radial, radial_speed * radial + speed * radius * tangent, radial


def initialize(case, n, rng, cluster_masses=None):
    """Sample a nominal cloud, optionally changing its initial cluster masses."""
    if case not in FEATURE_NAMES:
        raise ValueError(f"Unknown case: {case}")
    if n < 1 or (case == "clusters" and n < 3):
        raise ValueError("Use at least one particle, or three particles for clusters.")
    if cluster_masses is not None and case != "clusters":
        raise ValueError("Initial cluster masses require the clusters case.")
    labels = np.arange(n) % 3
    if case == "affine":
        return State(rng.normal(size=(n, 1)), np.zeros(n), labels)
    if case == "ridge":
        return State(rng.normal(size=(n, 2)) * [1.3, 0.20], np.zeros(n), labels)

    masses = INITIAL_MASS if cluster_masses is None else np.asarray(cluster_masses, dtype=float)
    if masses.shape != (3,) or np.any(masses <= 0) or not np.isclose(masses.sum(), 1.0):
        raise ValueError("Initial cluster masses must be three positive values summing to one.")
    centers, _, _ = anchors(0)
    points = centers[labels] + 0.46 * rng.normal(size=(n, 2))
    per_particle_mass = masses / np.bincount(labels, minlength=3)
    return State(points, np.log(per_particle_mass[labels]), labels)


def ridge_features(points):
    x, y = points.T
    template = np.tanh(1.5 * (x * x - 0.7))
    return template, template * np.tanh(y / 0.7)


def component_masses(state):
    return np.bincount(state.labels, normalized_weights(state.log_weights), minlength=3)


def cluster_log_ratios(masses):
    if np.any(masses <= 0):
        raise ValueError("A cluster mass underflowed. Reduce the tilt magnitude.")
    return np.log(masses[:2]) - np.log(masses[2])


def observe(case, time, state):
    """Return only the weighted summary required by the policy."""
    if case == "clusters":
        return np.r_[time, cluster_log_ratios(component_masses(state))]
    weights = normalized_weights(state.log_weights)
    if case == "affine":
        x = state.points[:, 0]
        mean = weights @ x
        return np.array([time, mean, weights @ (x - mean) ** 2])
    if case == "ridge":
        _, feature = ridge_features(state.points)
        return np.array([time, weights @ feature])
    raise ValueError(f"Unknown case: {case}")


def cluster_action(z):
    h, k = np.tanh(TARGET_LOG_RATIO - z)
    return np.array([(1 + 0.5 * k) * h, (1 - 0.5 * h) * k])


def expert_action(case, features):
    """Evaluate the teacher's two action coefficients on a pre-update summary."""
    if case == "affine":
        time, mean, variance = features
        return np.array([0.5 * time * (1 - mean), (1 - mean) / (1 + time * variance)])
    if case == "ridge":
        _, alignment = features
        error = 0.48 - alignment
        return np.array([2.4 * np.tanh(2 * error), 0.7 * np.tanh(3.4 * error)])
    if case == "clusters":
        return cluster_action(np.asarray(features[1:]))
    raise ValueError(f"Unknown case: {case}")


def cluster_interaction(state):
    """Return the drift from attraction to each group's cyclic neighbor."""
    labels = state.labels
    weights = normalized_weights(state.log_weights)
    masses = np.bincount(labels, weights, minlength=3)
    centroids = np.stack(
        [
            np.average(state.points[labels == j], axis=0, weights=weights[labels == j])
            for j in range(3)
        ]
    )
    displacement = np.roll(centroids, -1, axis=0) - centroids
    distance_squared = np.sum(displacement**2, axis=1)
    pull = 4.5 * np.roll(masses, -1) * np.exp(-distance_squared / (2 * 0.8**2))
    return pull[:, None] * displacement


def drift_and_rate(case, time, state, action):
    """Translate teacher or student coefficients into spatial drifts and log-weight rates."""
    points, labels = state.points, state.labels
    if case == "affine":
        push, slope = action
        return -0.5 * points + push, slope * points[:, 0]
    if case == "ridge":
        push, slope = action
        template, feature = ridge_features(points)
        drift = -0.25 * points
        drift[:, 1] += push * template
        return drift, slope * feature
    if case == "clusters":
        rates = np.r_[action, 0.0]
        rates -= rates.mean()
        centers, velocity, radial = anchors(time)
        interaction = cluster_interaction(state)
        drift = (
            velocity[labels]
            - 2 * (points - centers[labels])
            + 0.25 * rates[labels, None] * radial[labels]
            + interaction[labels]
        )
        return drift, rates[labels]
    raise ValueError(f"Unknown case: {case}")


def advance(case, time, state, action, standard_noise, dt):
    """Step from the current population using standard-normal inputs of shape points.shape."""
    drift, rate = drift_and_rate(case, time, state, action)
    noise = standard_noise * (np.sqrt(dt) * DIFFUSIONS[case])
    return State(state.points + dt * drift + noise, state.log_weights + dt * rate, state.labels)


def joint_tilt(state, strength):
    """Move the cluster log mass ratios toward the held-out joint target."""
    ratios = cluster_log_ratios(component_masses(state))
    shift = strength * (JOINT_TILT_LOG_RATIO - ratios)
    log_weights = state.log_weights + np.r_[shift, 0.0][state.labels]
    return State(state.points, log_weights, state.labels)
