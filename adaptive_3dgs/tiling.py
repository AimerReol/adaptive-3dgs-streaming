"""Spatial partitioning, saliency estimation, motion grouping and quality tiers."""
from dataclasses import dataclass
import numpy as np


def minmax(values):
    values = np.asarray(values, dtype=float)
    return (values-values.min())/(np.ptp(values)+1e-12)


def saliency_labels(coverage):
    """Normalize tile coverage over a Boolean [users, samples, tiles] tensor."""
    coverage = np.asarray(coverage)
    if coverage.ndim != 3 or min(coverage.shape) == 0 or not np.isfinite(coverage).all() or np.any(coverage < 0):
        raise ValueError("Expected nonempty [users, samples, tiles] coverage")
    return minmax((coverage > 0).mean(axis=(0, 1)))


def weighted_order(weights, rng):
    """Weighted sampling without replacement; zeros follow positive weights."""
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Invalid sampling weights")
    # Exponential race: one reproducible ranking yields nested quality levels.
    keys = np.full(len(weights), np.inf)
    positive = weights > 0
    keys[positive] = -np.log(np.maximum(rng.random(positive.sum()), 1e-15))/weights[positive]
    zeros = np.flatnonzero(~positive)
    rng.shuffle(zeros)
    return np.concatenate([np.flatnonzero(positive)[np.argsort(keys[positive], kind="stable")], zeros])


@dataclass
class Tile:
    id: int
    cells: frozenset
    indices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    saliency: float = 0.0

    @property
    def center(self):
        return (self.lower+self.upper)/2


def uniform_tiles(scene, grid=(4, 4, 2), bounds=None):
    grid = np.asarray(grid, dtype=int)
    if grid.shape != (3,) or np.any(grid <= 0) or len(scene) == 0:
        raise ValueError("Nonempty scene and positive 3D grid required")
    lo, hi = (scene.xyz.min(0)-1e-6, scene.xyz.max(0)+1e-6) if bounds is None else bounds
    lo, hi = np.asarray(lo), np.asarray(hi)
    if np.any(hi <= lo) or np.any(scene.xyz < lo) or np.any(scene.xyz > hi):
        raise ValueError("Invalid or non-enclosing tiling bounds")
    cell = np.minimum(((scene.xyz-lo)/(hi-lo)*grid).astype(int), grid-1)
    tiles = []
    for cell_id in np.unique(cell, axis=0):
        indices = np.flatnonzero(np.all(cell == cell_id, axis=1))
        tiles.append(Tile(len(tiles), frozenset([tuple(cell_id)]), indices,
                          lo+cell_id*(hi-lo)/grid, lo+(cell_id+1)*(hi-lo)/grid))
    return tiles


def adjacent(a, b):
    return any(sum(abs(x-y) for x, y in zip(c, d)) == 1 for c in a.cells for d in b.cells)


def adaptive_merge(tiles, target_count=8, spatial_weight=0.15, salient_priority=0.1):
    """Merge face-adjacent tiles by saliency similarity and spatial distance.

    Cluster saliency is the mean over the constituent fine cells. Disconnected
    components can leave more tiles than the requested target.
    """
    if target_count < 1:
        raise ValueError("target_count must be positive")
    result = list(tiles)
    scale = np.linalg.norm(np.max([t.upper for t in tiles], 0)-np.min([t.lower for t in tiles], 0))+1e-12
    while len(result) > target_count:
        candidates = []
        for i, a in enumerate(result):
            for j in range(i+1, len(result)):
                b = result[j]
                if adjacent(a, b):
                    cost = abs(a.saliency-b.saliency)+spatial_weight*np.linalg.norm(a.center-b.center)/scale
                    cost -= salient_priority*(a.saliency+b.saliency)/2
                    candidates.append((cost, i, j))
        if not candidates:
            break
        _, i, j = min(candidates)
        a, b = result[i], result[j]
        score = (a.saliency*len(a.cells)+b.saliency*len(b.cells))/(len(a.cells)+len(b.cells))
        merged = Tile(a.id, a.cells | b.cells, np.concatenate([a.indices, b.indices]),
                      np.minimum(a.lower, b.lower), np.maximum(a.upper, b.upper), score)
        result = [t for k, t in enumerate(result) if k not in (i, j)] + [merged]
    return [Tile(i, t.cells, t.indices, t.lower, t.upper, t.saliency) for i, t in enumerate(result)]


def quality_levels(weights, saliency, rng, levels=5, base=0.15, minimum=0.08, alpha=7/15):
    """L1 highest; prune each previous level; at least 50% of L1 survives L5."""
    if levels < 1 or not 0 <= saliency <= 1 or not 0 <= minimum <= base <= 1 or not 0 <= alpha <= 1:
        raise ValueError("Invalid quality configuration")
    n = len(weights)
    order = weighted_order(weights, rng)
    rate = max(minimum, base*(1-alpha*saliency))
    sizes = [n]
    for _ in range(levels-1):
        sizes.append(max(int(np.ceil(n*0.5)), int(np.ceil(sizes[-1]*(1-rate)))))
    return [order[:size] for size in sizes]


def boundary_blend(a, b, distance, alpha=10.0):
    """Blend by Euclidean distance using b as the owner contribution."""
    w = 1/(1+np.exp(-np.clip(alpha*np.abs(np.asarray(distance)), -60, 60)))
    if np.ndim(w) and np.ndim(a) > np.ndim(w):
        w = w[..., None]
    return (1-w)*a+w*b


def saliency_blend(low, high, saliency):
    low, high, weight = np.asarray(low), np.asarray(high), np.asarray(saliency)
    if weight.ndim and low.ndim > weight.ndim:
        weight = weight[..., None]
    return low+weight*(high-low)


def saliency_gradient(tiles):
    """Estimate each spatial saliency gradient by least squares over face neighbors."""
    result = np.zeros((len(tiles), 3))
    for i, tile in enumerate(tiles):
        neighbors = [t for t in tiles if t.id != tile.id and adjacent(tile, t)]
        if neighbors:
            dx = np.stack([t.center-tile.center for t in neighbors])
            ds = np.array([t.saliency-tile.saliency for t in neighbors])
            result[i] = np.linalg.lstsq(dx, ds, rcond=None)[0]
    return result


def motion_groups(current, following, scene, next_scene, static=1e-4, high=0.05, cosine=0.9):
    """Match tiles by saliency and break ties with center distance."""
    if not current or not following or not 0 <= static < high or not -1 <= cosine <= 1:
        raise ValueError("Invalid motion grouping inputs")
    displacement = []
    for t in current:
        match = min(following, key=lambda u: (abs(u.saliency-t.saliency), np.linalg.norm(u.center-t.center)))
        displacement.append(next_scene.xyz[match.indices].mean(0)-scene.xyz[t.indices].mean(0))
    displacement = np.array(displacement)
    speed = np.linalg.norm(displacement, axis=1)
    classes = np.where(speed <= static, "static", np.where(speed <= high, "low", "high"))
    gradient = saliency_gradient(current)
    parent = list(range(len(current)))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(current)):
        for j in range(i):
            den = np.linalg.norm(gradient[i])*np.linalg.norm(gradient[j])
            if classes[i] == classes[j] == "low" and adjacent(current[i], current[j]) and den > 1e-12:
                if np.dot(gradient[i], gradient[j])/den >= cosine:
                    parent[root(i)] = root(j)
    groups = {}
    for i, kind in enumerate(classes):
        if kind != "static":
            groups.setdefault(root(i), []).append(i)
    return classes, list(groups.values()), displacement
