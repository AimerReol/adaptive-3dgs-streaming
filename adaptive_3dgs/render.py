"""CPU Gaussian rasterizer with perspective projection and alpha compositing.

The rasterizer uses SH degree zero for color. Scene I/O retains all coefficients.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Camera:
    width: int = 96
    height: int = 96
    focal: float = 85.0
    world_to_camera: np.ndarray = field(default_factory=lambda: np.eye(4))
    near: float = 0.05

    @property
    def center(self):
        return np.linalg.inv(self.world_to_camera)[:3, 3]


def render(scene, camera, background=(0.05, 0.05, 0.08)):
    h, w = camera.height, camera.width
    pixels_y, pixels_x = np.mgrid[:h, :w]
    image = np.zeros((h, w, 3), dtype=np.float64)
    transmittance = np.ones((h, w), dtype=np.float64)
    rotation = camera.world_to_camera[:3, :3]
    xyz = scene.xyz @ rotation.T + camera.world_to_camera[:3, 3]
    covariance = rotation[None] @ scene.covariance @ rotation.T[None]
    colors = scene.rgb
    for i in np.lexsort((scene.ids, xyz[:, 2])):
        x, y, z = xyz[i]
        if z <= camera.near:
            continue
        u, v = camera.focal*x/z+w/2, camera.focal*y/z+h/2
        jacobian = np.array([[camera.focal/z, 0, -camera.focal*x/z**2],
                             [0, camera.focal/z, -camera.focal*y/z**2]])
        cov2 = jacobian@covariance[i]@jacobian.T+np.eye(2)*0.3
        inv = np.linalg.inv(cov2)
        dx, dy = pixels_x-u, pixels_y-v
        exponent = inv[0, 0]*dx*dx+2*inv[0, 1]*dx*dy+inv[1, 1]*dy*dy
        alpha = np.where(exponent <= 18, scene.opacity[i]*np.exp(-0.5*exponent), 0)
        alpha = np.minimum(alpha, 0.99)
        image += (transmittance*alpha)[..., None]*colors[i]
        transmittance *= 1-alpha
    return np.clip(image+transmittance[..., None]*background, 0, 1).astype(np.float32)


def psnr(reference, image, cap=60.0):
    mse = np.mean((np.asarray(reference, float)-image)**2)
    return float(min(cap, -10*np.log10(max(mse, 1e-12))))


def ssim(reference, image, window=7):
    """Local-window RGB SSIM, population covariance, uniform window, range 1."""
    a, b = np.asarray(reference, float), np.asarray(image, float)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("SSIM needs equally shaped HWC images")
    window = min(window, a.shape[0], a.shape[1])
    if window < 1:
        raise ValueError("Empty image")
    def average(x):
        return np.lib.stride_tricks.sliding_window_view(x, (window, window), axis=(0, 1)).mean((-1, -2))
    ma, mb = average(a), average(b)
    va, vb, cov = average(a*a)-ma*ma, average(b*b)-mb*mb, average(a*b)-ma*mb
    score = ((2*ma*mb+0.01**2)*(2*cov+0.03**2))/((ma*ma+mb*mb+0.01**2)*(va+vb+0.03**2))
    return float(np.mean(score))


def tile_visibility(tile, camera):
    """Estimate visibility from the fraction of the projected bounding box in view.

    Boxes crossing the near plane count as fully visible.
    """
    corners = np.array([[x, y, z] for x in [tile.lower[0], tile.upper[0]]
                        for y in [tile.lower[1], tile.upper[1]] for z in [tile.lower[2], tile.upper[2]]])
    p = corners@camera.world_to_camera[:3, :3].T+camera.world_to_camera[:3, 3]
    if np.all(p[:, 2] <= camera.near):
        return 0.0
    if np.any(p[:, 2] <= camera.near):
        return 1.0
    xy = p[:, :2]/p[:, 2:]*camera.focal+[camera.width/2, camera.height/2]
    lo, hi = xy.min(0), xy.max(0)
    area = np.prod(np.maximum(hi-lo, 1e-8))
    intersection = np.maximum(np.minimum(hi, [camera.width, camera.height])-np.maximum(lo, 0), 0)
    return float(np.prod(intersection)/area)
