"""Tile codecs for neural deformation fields and reconstructed frames."""
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from .scene import Gaussians


def pack_reconstructed(frames):
    stream = BytesIO()
    np.savez_compressed(stream, **{key: np.stack([getattr(frame, key) for frame in frames])
                                  for key in ("xyz", "scales", "rotations", "opacity", "sh", "ids")})
    return stream.getvalue()


def unpack_reconstructed(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return [Gaussians(**{key: value[i] for key, value in arrays.items()}) for i in range(len(arrays["xyz"]))]


def train_neural_bundle(keyframe, target_frames, tile_indices, groups, destination, steps=100, **field_options):
    """Fit one field per motion group and target frame using aligned Gaussian IDs.

    Tiles outside the motion groups retain their keyframe attributes.
    """
    import torch
    from .models import DeformationField, fit_deformation
    if steps < 1 or not target_frames:
        raise ValueError("Need positive fitting steps and at least one target frame")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if not tile_indices or any(len(ix) == 0 or np.asarray(ix).ndim != 1 or np.asarray(ix).dtype.kind not in "iu" for ix in tile_indices):
        raise ValueError("Nonempty integer tile indices required")
    if any(not group for group in groups):
        raise ValueError("Motion groups must not be empty")
    all_indices = np.concatenate(tile_indices)
    if len(all_indices) != len(keyframe) or len(np.unique(all_indices)) != len(keyframe) or not np.array_equal(np.sort(all_indices), np.arange(len(keyframe))):
        raise ValueError("Tile indices must partition the keyframe")
    members = [tile for group in groups for tile in group]
    if len(set(members)) != len(members) or any(i < 0 or i >= len(tile_indices) for i in members):
        raise ValueError("Invalid or overlapping motion groups")
    for frame in target_frames:
        if not np.array_equal(frame.ids, keyframe.ids):
            raise ValueError("Reference and target IDs/order differ")
    keyframe.save(destination/"keyframe.npz")
    metadata = {"codec": "hash_grid_per_target", "frames": len(target_frames)+1,
                "tiles": [np.asarray(index).tolist() for index in tile_indices], "groups": groups,
                "field_options": field_options, "fields": []}
    for group_id, group in enumerate(groups):
        indices = np.concatenate([tile_indices[i] for i in group])
        source = keyframe.subset(indices)
        lower, upper = source.xyz.min(0)-0.01, source.xyz.max(0)+0.01
        xyz, quaternion = torch.from_numpy(source.xyz), torch.from_numpy(source.rotations)
        for target_id, target in enumerate(target_frames, 1):
            field = DeformationField(lower, upper, **field_options)
            loss = fit_deformation(field, xyz, quaternion, torch.from_numpy(target.xyz[indices]),
                                   torch.from_numpy(target.rotations[indices]), steps=steps)
            filename = f"group_{group_id:03d}_frame_{target_id:03d}.pt"
            torch.save(field.state_dict(), destination/filename)
            metadata["fields"].append({"group": group_id, "frame": target_id, "path": filename,
                                        "lower": lower.tolist(), "upper": upper.tolist(), "final_loss": loss[-1]})
    (destination/"manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def decode_neural_bundle(directory):
    import torch
    from .models import DeformationField
    directory = Path(directory)
    metadata = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    key = Gaussians.load(directory/"keyframe.npz")
    output = [key]
    for frame_id in range(1, metadata["frames"]):
        xyz, quaternion = key.xyz.copy(), key.rotations.copy()
        for item in metadata["fields"]:
            if item["frame"] != frame_id:
                continue
            indices = np.concatenate([metadata["tiles"][i] for i in metadata["groups"][item["group"]]])
            field = DeformationField(item["lower"], item["upper"], **metadata["field_options"])
            field.load_state_dict(torch.load(directory/item["path"], map_location="cpu", weights_only=True))
            with torch.no_grad():
                position, rotation = field(torch.from_numpy(key.xyz[indices]), torch.from_numpy(key.rotations[indices]))
            xyz[indices], quaternion[indices] = position.numpy(), rotation.numpy()
        output.append(Gaussians(xyz, key.scales, quaternion, key.opacity, key.sh, key.ids))
    return output

def pack_field_tile(key, directory, metadata, tile):
    """Self-contained keyframe and the shared or dedicated fields needed by one tile.

    A shared model is trained once. This wire format duplicates its bytes across
    separately requested tiles. The transfer cost is the sum of their sizes.
    """
    import torch
    group = next((i for i, members in enumerate(metadata["groups"]) if tile in members), None)
    if not 0 <= tile < len(metadata["tiles"]):
        raise ValueError("Invalid tile")
    states = []
    if group is not None:
        items = sorted((v for v in metadata["fields"] if v["group"] == group), key=lambda v: v["frame"])
        if [item["frame"] for item in items] != list(range(1, metadata["frames"])):
            raise ValueError("Incomplete target-frame field set")
        for item in items:
            states.append(torch.load(Path(directory)/item["path"], weights_only=True, map_location="cpu"))
    arrays = {name: getattr(key, name) for name in ("xyz", "scales", "rotations", "opacity", "sh", "ids")}
    if states:
        arrays.update({"field_"+name: np.stack([s[name].numpy() for s in states]) for name in states[0]})
    stream = BytesIO()
    np.savez_compressed(stream, **arrays, frames=metadata["frames"], dynamic=group is not None,
                        options=json.dumps(metadata["field_options"]))
    return stream.getvalue()


def unpack_field_tile(payload):
    """Decode the selected Gaussian rows from the keyframe and deformation fields."""
    import torch
    from .models import DeformationField
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        key = Gaussians(**{k: data[k] for k in ("xyz", "scales", "rotations", "opacity", "sh", "ids")})
        frames = int(data["frames"])
        if frames < 1:
            raise ValueError("Invalid frame count")
        if not bool(data["dynamic"]):
            return [key]*frames
        options = json.loads(str(data["options"]))
        states = {name[6:]: torch.from_numpy(data[name]) for name in data.files if name.startswith("field_")}
    if not states or any(len(x) != frames-1 for x in states.values()):
        raise ValueError("Missing or extra target fields")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        field = DeformationField([0]*3, [1]*3, **options).eval()
        result = [key]
        for frame in range(frames-1):
            field.load_state_dict({k: v[frame] for k, v in states.items()})
            position, rotation = field(torch.from_numpy(key.xyz), torch.from_numpy(key.rotations))
            result.append(Gaussians(position.numpy(), key.scales, rotation.numpy(), key.opacity, key.sh, key.ids))
    return result
