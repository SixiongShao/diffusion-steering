"""Random population events and ordinary-anchored residual policy training."""

from types import SimpleNamespace
import numpy as np
from generate_dataset import CASES, make_root
from steering import State, observe, advance, expert_action, normalized_weights
from event_metrics import exact_w2_batch
from train_student import load_student


FAMILIES = ("resource", "displacement", "combined")
BANDS = ((0.03, 0.06), (0.10, 0.15), (0.22, 0.30))
BUDGETS = (1, 8, 16, 32)
STEPS = 160
ROOTS = 30
REPEATS = 10
MASTER = 805194


def rng_for(case, *indices):
    return np.random.default_rng([MASTER, CASES.index(case), *indices])


def root_for(case, split, repeat, index, step=0):
    return make_root(
        SimpleNamespace(seed=MASTER, particles=256, steps=STEPS),
        case,
        "ordinary",
        split,
        repeat,
        index,
        step,
    )


def distance(a, b):
    return float(
        exact_w2_batch(
            a.points, normalized_weights(a.log_weights), b.points, normalized_weights(b.log_weights)
        )
    )


def apply_event(state, family, pars):
    center, width, direction, sign, mix, amplitude = pars
    profile = np.exp(-0.5 * np.sum((state.points - center) ** 2, axis=1) / width**2)
    points, logw = state.points, state.log_weights
    if family != "resource":
        points = points + amplitude * profile[:, None] * direction
    if family != "displacement":
        logw = logw + sign * amplitude * mix * profile
    return State(points, logw, state.labels)


def draw_event(state, family, level, rng):
    """Target exact teacher-law distance; redraw infeasible bounded event maps."""
    lo, hi = BANDS[level]
    target = rng.uniform(lo + 0.002, hi - 0.002)
    weights = normalized_weights(state.log_weights)
    scale = np.sqrt(weights @ np.sum((state.points - weights @ state.points) ** 2, axis=1))
    for _ in range(100):
        center = state.points[rng.choice(len(weights), p=weights)]
        width = scale * rng.uniform(0.35, 0.85)
        direction = rng.normal(size=state.points.shape[1])
        direction /= np.linalg.norm(direction)
        sign = rng.choice([-1, 1])
        mix = rng.uniform(0.7, 1.5) if family == "combined" else 1.0

        def sample(a):
            pars = (center, width, direction, sign, mix, a)
            changed = apply_event(state, family, pars)
            return distance(state, changed), changed, pars

        left, right = 0.0, 0.5
        while right <= 8:
            measured, changed, pars = sample(right)
            if measured >= target:
                break
            left, right = right, 2 * right
        else:
            continue
        for _ in range(22):
            if abs(measured - target) <= 0.001:
                assert lo <= measured <= hi
                return changed, pars, measured
            if measured < target:
                left = pars[-1]
            else:
                right = pars[-1]
            measured, changed, pars = sample((left + right) / 2)
    raise RuntimeError("No feasible event map")


class Default:
    def __init__(self, project, case):
        model, _ = load_student(
            project / "checkpoints" / case / "ordinary/nominal/repeat-00/best.pt"
        )
        self.mean = model.feature_mean.numpy()
        self.scale = model.feature_scale.numpy()
        self.layers = [
            (l.weight.numpy().T, l.bias.numpy()) for l in model.network if hasattr(l, "weight")
        ]

    def __call__(self, x):
        x = (np.asarray(x, np.float32) - self.mean) / self.scale
        for w, b in self.layers[:-1]:
            x = x @ w + b
            x = x / (1 + np.exp(-np.clip(x, -80, 80)))
        return x @ self.layers[-1][0] + self.layers[-1][1]


class Correction:
    """Radial basis output head on the original unannounced state features."""

    def __init__(self, center, scale, coef, blend):
        self.center, self.scale, self.coef, self.blend = center, scale, coef, float(blend)

    def basis(self, x):
        diff = (np.asarray(x)[..., None, :] - self.center) / self.scale
        return np.exp(-0.5 * np.sum(diff**2, axis=-1))

    def __call__(self, x):
        return self.blend * (self.basis(x) @ self.coef)

    def save(self, path):
        np.savez(path, center=self.center, scale=self.scale, coef=self.coef, blend=self.blend)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**dict(z))


def fit_head(x, y, ordinary, base):
    # Fit the residual to event labels and anchor it to zero on ordinary inputs.
    count = min(64, len(x))
    centers = x[np.linspace(0, len(x) - 1, count, dtype=int)]
    scale = np.maximum(np.std(np.vstack([x, ordinary[::8]]), axis=0) * 0.7, 0.02)
    scale[0] = 0.20
    head = Correction(centers, scale, np.zeros((count, 2)), 1.0)
    a, b = head.basis(x), head.basis(ordinary)
    lhs = a.T @ a / len(a) + 4 * b.T @ b / len(b) + 0.0001 * np.eye(count)
    head.coef = np.linalg.solve(lhs, a.T @ (y - base(x)) / len(a))
    return head


def collect_demos(case, repeat):
    rng = rng_for(case, 10, repeat)
    cells = [(f, s) for f in FAMILIES for s in range(3)]
    # Balance the first demonstration across draws, then permute in blocks of nine.
    first = repeat % len(cells)
    order = [first, *rng.permutation([j for j in range(9) if j != first])]
    for _ in range(3):
        order.extend(rng.permutation(9))
    xs, ys, meta = [], [], []
    for j, ci in enumerate(order[:32]):
        fam, level = cells[ci]
        k = int(rng.integers(16, 145))
        root = root_for(case, "train", repeat, j, k)
        state, _, delta = draw_event(root.source, fam, level, rng)
        meta.append((str(root.root_id), fam, level, k, delta))
        picks = set(np.rint(np.linspace(k, 159, 16)).astype(int))
        for t in range(k, 160):
            x = observe(case, t / 160, state)
            y = expert_action(case, x)
            if t in picks:
                xs.append(x)
                ys.append(y)
            state = advance(case, t / 160, state, y, root.noise[t - k], 1 / 160)
    return np.asarray(xs), np.asarray(ys), meta
