"""Read and write rate-quality catalogs and their network traces."""
from pathlib import Path
import json
import numpy as np
from .streaming import Catalog
from .validation import generate_bandwidth_trace


def save_catalogs(catalogs, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = ("encoded_bytes", "reconstructed_bytes", "decode_seconds", "psnr_db", "ssim_proxy", "counts",
             "saliency", "visibility", "opacity", "distance", "motion", "viewport")
    for i, c in enumerate(catalogs):
        extra = {name: getattr(c, name) for name in ("viewport_history", "smoothness_fraction")
                 if getattr(c, name) is not None}
        np.savez_compressed(directory/f"gof_{i:03d}.npz", **{name: getattr(c, name) for name in names},
                            duration=c.duration, **extra)
    # Index the GoFs generated in this run.
    (directory/"catalog_index.json").write_text(json.dumps({"count": len(catalogs)}), encoding="utf-8")


def load_catalogs(directory):
    catalogs = []
    directory = Path(directory)
    index = directory/"catalog_index.json"
    if index.exists():
        paths = [directory/f"gof_{i:03d}.npz" for i in range(json.loads(index.read_text())["count"])]
    else:
        paths = sorted(directory.glob("gof_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
            values["duration"] = float(values["duration"])
            if "smoothness_fraction" in values:
                values["smoothness_fraction"] = float(values["smoothness_fraction"])
            catalogs.append(Catalog(**values))
    if not catalogs:
        raise ValueError("No gof_*.npz catalogs found")
    manifest_path = directory.parent/"manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("codec") != "hash_grid_tile_npz":
            raise ValueError("Unsupported catalog codec")
        from .pipeline import attach_renderers
        attach_renderers(catalogs, directory.parent, manifest)
    return catalogs


def prepare_trace(root, catalogs, seed):
    """Save a bandwidth trace alongside the encoded GoFs for policy evaluation."""
    duration = max(2, int(np.ceil(sum(c.duration for c in catalogs))))
    trace = generate_bandwidth_trace("Std4G", duration_seconds=duration, seed=seed, split="test")
    trace.save_csv(root/"bandwidth.csv")
    return {"gofs": len(catalogs), "synthetic_bandwidth": True,
            "manifest": str(root/"manifest.json"), "catalogs": str(root/"catalogs"),
            "trace": str(root/"bandwidth.csv")}
