"""Boundary blending and saliency-guided viewport correction."""
import numpy as np
from .tiling import adjacent, boundary_blend, saliency_blend


def correct_viewport(tiles, predicted, costs, budget=None):
    """Swap adjacent tiles along the predicted viewport boundary.

    Each swap increases saliency and preserves tile count. The incoming
    tile costs at most as many bytes as the outgoing tile at their planned tiers.
    """
    inside = np.asarray(predicted, dtype=bool)
    costs = np.asarray(costs, dtype=float)
    if inside.shape != (len(tiles),) or costs.shape != inside.shape or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("Provide one finite non-negative byte cost and indicator per tile")
    result = inside.copy()
    candidates = []
    for i in np.flatnonzero(inside):
        for j in np.flatnonzero(~inside):
            gain = tiles[j].saliency-tiles[i].saliency
            if gain > 0 and adjacent(tiles[i], tiles[j]) and costs[j] <= costs[i]:
                candidates.append((-gain, costs[j]-costs[i], i, j))
    for _, _, i, j in sorted(candidates):
        if result[i] and not result[j]:
            result[i], result[j] = False, True
    if budget is not None and (not np.isfinite(budget) or costs[result].sum() > budget):
        raise ValueError("Corrected viewport still exceeds budget; reallocate quality")
    return result


def shared_faces(tiles):
    """Yield rectangular shared fine-cell faces, including non-cuboid merged tiles."""
    owners = {tuple(cell): i for i, t in enumerate(tiles) for cell in t.cells}
    for cell, i in owners.items():
        tile = tiles[i]
        extent = np.ptp(np.asarray(list(tile.cells)), axis=0)+1
        size = (tile.upper-tile.lower)/extent
        origin = tile.lower-np.min(list(tile.cells), axis=0)*size
        for axis in range(3):
            neighbor = list(cell)
            neighbor[axis] += 1
            j = owners.get(tuple(neighbor))
            if j is None or j == i:
                continue
            lo = origin+np.asarray(cell)*size
            hi = lo+size
            lo[axis] = hi[axis]
            yield i, j, lo, hi


def blended_contributions(scene, tiles, tiers, levels, visible, sigma=3.0, alpha=10.0):
    """Compute one opacity multiplier per Gaussian near a shared tile face.

    Nested tiers share the same colors for common primitives. Missing primitives
    have zero weight. The grid and tier ranks identify extra primitives in the
    higher-detail tile. For splats spanning several faces, use the closest face.
    """
    levels = np.asarray(levels)
    weights = np.zeros(len(scene))
    for i, selections in enumerate(tiers):
        if visible[i]:
            weights[selections[levels[i]]] = 1.
    nearest = np.full(len(scene), np.inf)
    covariance = scene.covariance
    for i, j, lo, hi in shared_faces(tiles):
        if not (visible[i] and visible[j]) or levels[i] == levels[j]:
            continue
        owner, other = (i, j) if levels[i] < levels[j] else (j, i)
        # Compare the same primitive IDs in the two nested versions of its owner.
        ix = np.setdiff1d(tiers[owner][levels[owner]], tiers[owner][levels[other]])
        if not len(ix):
            continue
        delta = scene.xyz[ix]-np.clip(scene.xyz[ix], lo, hi)
        distance = np.linalg.norm(delta, axis=1)
        # Approximate finite-face support by the Mahalanobis distance of the
        # closest Euclidean point on the face.
        projected = np.linalg.solve(covariance[ix].astype(float), delta[..., None])[..., 0]
        hit = (np.einsum("ij,ij->i", delta, projected) <= sigma**2) & (distance < nearest[ix])
        ids = ix[hit]
        nearest[ids] = distance[hit]
        boundary = saliency_blend(0., 1., tiles[owner].saliency)
        weights[ids] = boundary_blend(boundary, 1., distance[hit], alpha)
    return weights
