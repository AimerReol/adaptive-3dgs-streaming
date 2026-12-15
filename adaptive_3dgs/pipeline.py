"""Encode Gaussian sequences into multi-quality tiles with neural deformation fields."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from .scene import Gaussians, concatenate
from .catalog import save_catalogs, prepare_trace
from .codec import (train_neural_bundle, pack_field_tile, unpack_field_tile,
                    pack_reconstructed, unpack_reconstructed)
from .render import Camera, render, psnr, ssim, tile_visibility
from .streaming import Catalog
from .tiling import Tile, uniform_tiles, adaptive_merge, quality_levels, minmax, motion_groups
from .viewport import blended_contributions


def load_sequence(directory, frames_per_gof):
    """Read consecutive NPZ frames with stable, explicitly stored Gaussian IDs."""
    if frames_per_gof < 2:
        raise ValueError("A GoF needs at least two frames")
    if not directory or not Path(directory).is_dir():
        raise ValueError("Provide a directory of frame_*.npz files with --sequence")
    paths = list(Path(directory).glob("frame_*.npz"))
    if not paths:
        raise ValueError("No frame_*.npz files found in the sequence directory")
    if any(not p.stem[6:].isdecimal() for p in paths):
        raise ValueError("Frame names must use a numeric suffix, e.g. frame_000.npz")
    paths.sort(key=lambda p: int(p.stem[6:]))
    if len(paths) % frames_per_gof:
        raise ValueError("Frame count must be a multiple of --frames")
    first = int(paths[0].stem[6:])
    if any(int(p.stem[6:]) != first+i for i, p in enumerate(paths)):
        raise ValueError("Frame numbers must be consecutive and unique")
    frames = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if "ids" not in data:
                raise ValueError(f"{path.name} requires explicit Gaussian IDs")
            ids = data["ids"]
            if not np.issubdtype(ids.dtype, np.integer) or np.any(ids > np.iinfo(np.int64).max):
                raise ValueError(f"{path.name} requires integer IDs representable as int64")
            fields = ("xyz", "scales", "rotations", "opacity", "sh")
            missing = set(fields).difference(data.files)
            if missing:
                raise ValueError(f"{path.name} is missing {', '.join(sorted(missing))}")
            frame = Gaussians(**{k: data[k] for k in fields}, ids=ids)
        if not len(frame):
            raise ValueError(f"{path.name} contains no Gaussians")
        if frames and not np.array_equal(frame.ids, frames[0].ids):
            raise ValueError(f"{path.name} has different Gaussian IDs or row order")
        frames.append(frame)
    return frames


def sample_features(scene, indices, rng, count=32):
    weights = scene.weights[indices]
    probability = weights/weights.sum() if weights.sum() > 0 else None
    # Fixed-size samples permit batching; replacement is only needed for small tiles.
    replace = len(indices) < count or np.count_nonzero(weights) < count
    selection = rng.choice(indices, count, replace=replace, p=probability)
    return np.concatenate([scene.xyz[selection], scene.sh[selection, 0]], -1)


def partition(keys, args, rng):
    """Fixed spatial cells for TC. Match only after independently merging each GoF."""
    import torch
    model = None
    if args.saliency_checkpoint:
        from .models import SaliencyNet
        checkpoint = torch.load(args.saliency_checkpoint, weights_only=True, map_location="cpu")
        model = SaliencyNet(**checkpoint["config"]).eval()
        model.load_state_dict(checkpoint["state_dict"])
    bounds = (np.min([s.xyz.min(0) for s in keys], 0)-1e-5, np.max([s.xyz.max(0) for s in keys], 0)+1e-5)
    prior, partitions = {}, []
    for key in keys:
        fine = uniform_tiles(key, args.grid, bounds)
        if model is not None:
            samples = np.stack([sample_features(key, tile.indices, rng) for tile in fine])
            old = np.stack([prior.get(tile.cells, row) for tile, row in zip(fine, samples)])
            prior = {tile.cells: row for tile, row in zip(fine, samples)}
            with torch.no_grad():
                scores = model(torch.from_numpy(samples), torch.from_numpy(old)).clamp(0, 1).numpy()
            for tile, score in zip(fine, scores):
                tile.saliency = float(score)
        partitions.append(adaptive_merge(fine, args.tiles))
    return partitions


def tile_metadata(tile, tiers):
    return {"cells": [[int(x) for x in cell] for cell in sorted(tile.cells)],
            "lower": tile.lower.tolist(), "upper": tile.upper.tolist(), "saliency": tile.saliency,
            "counts": [len(tier) for tier in tiers]}


def compose(parts, levels, layout, smoothing=True):
    """Client-side blend. Nested tiers use prefix order, so only counts are needed."""
    merged = concatenate(parts)
    if not smoothing or len(set(levels)) == 1:
        return merged
    tiles, tiers, start = [], [], 0
    for i, (part, region, level) in enumerate(zip(parts, layout, levels)):
        if len(part) != region["counts"][level]:
            raise ValueError("Payload does not match tier layout")
        ix = np.arange(start, start+len(part))
        tiles.append(Tile(i, frozenset(tuple(v) for v in region["cells"]), ix,
                          np.array(region["lower"]), np.array(region["upper"]), region["saliency"]))
        tiers.append([ix[:n] for n in region["counts"]])
        start += len(part)
    factors = blended_contributions(merged, tiles, tiers, levels, np.ones(len(parts), bool))
    merged.opacity *= factors.astype(np.float32)
    return merged


def quality_callback(frames, variants, layout, camera, visible, smoothing):
    """Render the union of selected tiles and compare with the full reference FoV."""
    references = [render(frame, camera) for frame in frames]
    cache = {}
    def quality(actions, delivered=None):
        indices = np.flatnonzero(visible if delivered is None else visible & delivered)
        selected_layout = [layout[i] for i in indices]
        levels = tuple(int(actions[i]) % 5 for i in indices)
        key = (tuple(indices), levels)
        if key not in cache:
            scores = []
            for f, reference in enumerate(references):
                parts = [variants[i][r][f] for i, r in zip(indices, levels)]
                selected = (compose(parts, levels, selected_layout, smoothing) if parts
                            else frames[f].subset(np.array([], dtype=int)))
                scores.append(ssim(reference, render(selected, camera)))
            cache[key] = float(np.mean(scores))
        return cache[key]
    return quality


def encode_gof(root, gi, frames, tiles, groups, args, rng, camera):
    key = frames[0]
    directory = root/"fields"/f"gof_{gi:03d}"
    fields = train_neural_bundle(key, frames[1:], [t.indices for t in tiles], groups, directory,
                                 steps=args.steps, levels=3, features=2, table_size=64, hidden=16)
    sizes_e, sizes_r, times, quality, similarity, counts = [np.zeros((len(tiles), 5)) for _ in range(6)]
    variants, layout, payloads, motion = [], [], [], []
    saliency = np.array([t.saliency for t in tiles])
    normalized = minmax(saliency)
    for i, tile in enumerate(tiles):
        tiers = [tile.indices[ix] for ix in quality_levels(key.weights[tile.indices], normalized[i], rng)]
        layout.append(tile_metadata(tile, tiers))
        references = [render(frame.subset(tile.indices), camera) for frame in frames]
        versions = []
        for r, ix in enumerate(tiers):
            encoded = pack_field_tile(key.subset(ix), directory, fields, i)
            begin = time.perf_counter()
            decoded = unpack_field_tile(encoded)
            times[i, r] = time.perf_counter()-begin
            reconstructed = pack_reconstructed(decoded)
            sizes_e[i, r], sizes_r[i, r], counts[i, r] = len(encoded), len(reconstructed), len(ix)
            for mode, payload in (("encoded", encoded), ("reconstructed", reconstructed)):
                relative = f"payloads/gof_{gi:03d}_tile_{i:03d}_level_{r+1}_{mode}.npz"
                (root/relative).write_bytes(payload)
                payloads.append({"tile": i, "level": r+1, "mode": mode, "path": relative,
                                 "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
            pictures = [render(frame, camera) for frame in decoded]
            quality[i, r] = np.mean([psnr(a, b) for a, b in zip(references, pictures)])
            similarity[i, r] = np.mean([ssim(a, b) for a, b in zip(references, pictures)])
            versions.append(decoded)
        variants.append(versions)
        full = versions[0]
        motion.append(np.linalg.norm(full[-1].xyz.mean(0)-full[0].xyz.mean(0)))
    visibility = np.array([tile_visibility(t, camera) for t in tiles])
    callback = quality_callback(frames, variants, layout, camera, visibility > 0, not args.no_smoothing)
    # Increase the geometry weight as centroid displacement approaches 0.05.
    delta = 0.5 + 0.5*min(float(np.mean(motion))/0.05, 1.)
    catalog = Catalog(sizes_e, sizes_r, times, quality, similarity, counts, saliency, visibility,
                      [key.opacity[t.indices].mean() for t in tiles],
                      [np.linalg.norm(t.center-camera.center) for t in tiles], motion, camera.center,
                      duration=len(frames)/30, render_quality=callback, render_delivery=callback,
                      viewport_history=np.tile(camera.center, (5, 1)), smoothness_fraction=delta)
    return catalog, {"gof": gi, "tiles": len(tiles), "frames": len(frames), "duration_s": catalog.duration,
                     "groups": groups, "layout": layout, "payloads": payloads}


def encode_sequence(args):
    if args.steps < 1:
        raise ValueError("At least one training step required")
    frames = load_sequence(args.sequence, args.frames)
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    root = Path(args.output)
    keys = frames[::args.frames]
    partitions = partition(keys, args, rng)
    (root/"payloads").mkdir(parents=True, exist_ok=True)
    (root/"reference").mkdir(exist_ok=True)
    catalogs, manifest = [], []
    camera = Camera(width=48, height=48, focal=42.5)
    for gi, tiles in enumerate(partitions):
        clip = frames[gi*args.frames:(gi+1)*args.frames]
        last = gi == len(keys)-1
        next_key = clip[-1] if last else keys[gi+1]
        following = tiles if last else partitions[gi+1]
        classes, groups, displacement = motion_groups(tiles, following, clip[0], next_key)
        catalog, record = encode_gof(root, gi, clip, tiles, groups, args, rng, camera)
        record.update(motion_classes=classes.tolist(), displacement=displacement.tolist(),
                      motion_pair="last_frame_same_ids" if last else "next_gof_closest_saliency")
        (root/"reference"/f"gof_{gi:03d}.npz").write_bytes(pack_reconstructed(clip))
        catalogs.append(catalog)
        manifest.append(record)
    save_catalogs(catalogs, root/"catalogs")
    info = {"codec": "hash_grid_tile_npz", "fps": 30,
            "saliency": "learned" if args.saliency_checkpoint else "uniform",
            "smoothing": not args.no_smoothing, "gofs": manifest, "camera": {"width": 48, "height": 48, "focal": 42.5},
            "cost_scope": "actual independent NPZ bytes per tile, shared fields repeated, manifest excluded",
            "decode_latency": "one CPU wall-time sample per tile, including NPZ load"}
    (root/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return prepare_trace(root, catalogs, args.seed)


def attach_renderers(catalogs, root, manifest):
    """Rebuild exact joint SSIM callbacks for training/evaluation from saved assets."""
    if len(catalogs) != len(manifest["gofs"]):
        raise ValueError("Catalog/manifest GoF count mismatch")
    camera = Camera(**manifest["camera"])
    for c, gof in zip(catalogs, manifest["gofs"]):
        frames = unpack_reconstructed((root/"reference"/("gof_%03d.npz" % gof["gof"])).read_bytes())
        variants = [[None]*5 for _ in range(gof["tiles"])]
        for row in gof["payloads"]:
            if row["mode"] == "reconstructed":
                path = (root/row["path"]).resolve()
                if not path.is_relative_to((root/"payloads").resolve()):
                    raise ValueError("Unexpected payload path")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Incorrect payload digest")
                variants[row["tile"]][row["level"]-1] = unpack_reconstructed(data)
        c.render_delivery = c.render_quality = quality_callback(frames, variants, gof["layout"], camera, c.visibility > 0, manifest["smoothing"])
