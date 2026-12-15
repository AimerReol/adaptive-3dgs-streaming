"""Canonical Gaussian data and Graphdeco PLY/NPZ import. Quaternions are wxyz."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

SH_C0 = 0.28209479177387814


def normalize(x, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def quaternion_multiply(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


def rotation_matrix(q):
    w, x, y, z = np.moveaxis(normalize(q), -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)


@dataclass
class Gaussians:
    xyz: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacity: np.ndarray
    sh: np.ndarray  # [N, coefficients, RGB] with the SH DC coefficient first
    ids: np.ndarray | None = None

    def __post_init__(self):
        self.xyz, self.scales, self.rotations, self.opacity, self.sh = [
            np.asarray(x, dtype=np.float32) for x in
            (self.xyz, self.scales, self.rotations, self.opacity, self.sh)]
        n = len(self.xyz)
        if (self.xyz.shape != (n, 3) or self.scales.shape != (n, 3)
                or self.rotations.shape != (n, 4) or self.opacity.shape != (n,)
                or self.sh.ndim != 3 or self.sh.shape[0] != n
                or self.sh.shape[1] < 1 or self.sh.shape[2] != 3):
            raise ValueError("Invalid Gaussian attribute shapes")
        if not all(np.isfinite(x).all() for x in
                   (self.xyz, self.scales, self.rotations, self.opacity, self.sh)):
            raise ValueError("Non-finite Gaussian attribute")
        if np.any(self.scales <= 0) or np.any((self.opacity < 0) | (self.opacity > 1)):
            raise ValueError("Scales must be positive and opacity must lie in [0,1]")
        if np.any(np.linalg.norm(self.rotations, axis=-1) < 1e-12):
            raise ValueError("Zero quaternion")
        self.rotations = normalize(self.rotations)
        self.ids = np.arange(n, dtype=np.int64) if self.ids is None else np.asarray(self.ids, dtype=np.int64)
        if self.ids.shape != (n,) or len(np.unique(self.ids)) != n:
            raise ValueError("Gaussian IDs must be unique")

    def __len__(self):
        return len(self.xyz)

    @property
    def rgb(self):
        return np.clip(0.5 + SH_C0*self.sh[:, 0], 0, 1)

    @property
    def covariance(self):
        r = rotation_matrix(self.rotations)
        return (r*self.scales[:, None, :]**2) @ r.transpose(0, 2, 1)

    @property
    def weights(self):
        # sqrt(det(R diag(s^2) R^T)) = prod(s).
        return self.opacity.astype(np.float64)*np.prod(self.scales.astype(np.float64), axis=-1)

    def subset(self, indices):
        return Gaussians(*(getattr(self, name)[indices] for name in
                           ("xyz", "scales", "rotations", "opacity", "sh", "ids")))

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in
                                   ("xyz", "scales", "rotations", "opacity", "sh", "ids")})

    @classmethod
    def load(cls, path):
        if Path(path).suffix.lower() == ".ply":
            return load_ply(path)
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: data[k] for k in data.files})


def concatenate(parts):
    if not parts:
        raise ValueError("At least one Gaussian set is required")
    return Gaussians(*(np.concatenate([getattr(p, k) for p in parts]) for k in
                       ("xyz", "scales", "rotations", "opacity", "sh", "ids")))


def load_ply(path):
    """ASCII / binary little-endian Graphdeco vertex PLY, including higher SH.

    PLY opacity is a logit, scale_* is logarithmic, rot_* uses wxyz.
    """
    types = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
             "uchar": "u1", "uint8": "u1", "int": "i4", "uint": "u4",
             "short": "i2", "ushort": "u2", "char": "i1"}
    with open(path, "rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Not a PLY file")
        props, n, fmt, element = [], None, None, None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("Truncated PLY header")
            tok = line.decode("ascii").split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                element = tok[1]
                if n is None and element != "vertex":
                    raise ValueError("Vertex must be the first PLY element")
                if element == "vertex":
                    n = int(tok[2])
            elif tok[0] == "property" and element == "vertex":
                if tok[1] not in types:
                    raise ValueError("Unsupported vertex property type")
                props.append((tok[2], "<"+types[tok[1]]))
            elif tok[0] == "end_header":
                break
        if n is None or n == 0:
            raise ValueError("Empty PLY")
        if fmt == "binary_little_endian":
            vertices = np.fromfile(stream, dtype=np.dtype(props), count=n)
            if len(vertices) != n:
                raise ValueError("Truncated PLY vertices")
            data = {name: vertices[name] for name, _ in props}
        elif fmt == "ascii":
            values = np.array([[float(v) for v in stream.readline().split()] for _ in range(n)])
            if values.shape != (n, len(props)):
                raise ValueError("Invalid ASCII PLY vertices")
            data = {name: values[:, i] for i, (name, _) in enumerate(props)}
        else:
            raise ValueError("Only ASCII and binary little-endian PLY supported")
    def stack(names):
        try:
            return np.stack([data[name] for name in names], -1)
        except KeyError as error:
            raise ValueError(f"Missing Graphdeco Gaussian property: {error}") from error
    dc = stack([f"f_dc_{i}" for i in range(3)])[:, None, :]
    rest = sorted((k for k in data if k.startswith("f_rest_")), key=lambda k: int(k[7:]))
    if len(rest) % 3:
        raise ValueError("Invalid SH coefficient count")
    sh = dc if not rest else np.concatenate([dc, stack(rest).reshape(n, 3, -1).transpose(0, 2, 1)], 1)
    logit = stack(["opacity"])[:, 0]
    return Gaussians(stack(["x", "y", "z"]), np.exp(stack([f"scale_{i}" for i in range(3)])),
                     stack([f"rot_{i}" for i in range(4)]),
                     1/(1+np.exp(-np.clip(logit, -80, 80))), sh)
