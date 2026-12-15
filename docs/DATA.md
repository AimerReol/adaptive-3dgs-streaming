# Data formats

[Home](../README.md) · [Method](METHOD.md) · [Training and evaluation](../README.md#training-and-evaluation)

## Gaussian sequences

Place consecutive frames in one directory and use a numeric suffix such as `frame_000.npz`, `frame_001.npz`, and `frame_002.npz`. Each file stores the following arrays. Use the same coordinate system and row order across frames.

| Array | Shape | Values |
| --- | --- | --- |
| `xyz` | N × 3 | World coordinates |
| `scales` | N × 3 | Positive standard deviations on the local axes |
| `rotations` | N × 4 | Unit quaternions in w, x, y, z order |
| `opacity` | N | Opacity in [0, 1] |
| `sh` | N × C × 3 | Spherical harmonic coefficients with the DC term first |
| `ids` | N | Unique int64 identifiers, stable across frames |

```bash
python -m adaptive_3dgs encode --sequence data/frames --frames 30 --saliency-checkpoint runs/saliency.pt --output runs/video
```

The number of frames must be a positive multiple of `--frames`, with at least two frames per GoF. The loader checks explicit IDs and their order. When the set of Gaussians changes, split the sequence into separate clips with stable IDs.

### Import a static scene

The Graphdeco PLY loader converts log scales and opacity logits to their activated values. It reads ASCII and little-endian binary files. For a single scene, the loader assigns row IDs when the input has none.

```python
from adaptive_3dgs.scene import Gaussians

scene = Gaussians.load("data/scene.ply")
scene.save("data/scene.npz")
```

For video, export each frame with persistent IDs from the reconstruction pipeline. Row indices represent identities only when the reconstruction preserves row correspondence.

### Camera

The CPU renderer uses a world-to-camera transform with positive Z pointing forward and image Y increasing downward. The principal point lies at the image center. The encoder uses a 48 × 48 image, a focal length of 42.5 pixels and the identity transform. For a calibrated camera, update the camera used for encoding and the corresponding manifest entry together.

The renderer projects anisotropic Gaussian covariances and composites colors from the SH DC term. All SH coefficients are preserved in the payload. Visibility is the fraction of a tile’s projected bounding box inside the image. Boxes crossing the near plane are treated as visible.

## Saliency training pairs

The training file `data/saliency.npz` contains one example per occupied grid cell. Keep a common coordinate system for the paired samples.

| Array | Shape | Values |
| --- | --- | --- |
| `current` | B × N × 6 | Positions and SH DC coefficients in the current GoF |
| `previous` | B × M × 6 | Samples from the same spatial cell in the preceding GoF |
| `labels` | B | Normalized viewport coverage |

Build `coverage` with shape `[viewers, time_samples, cells]`. An entry is true when the viewer’s field of view intersects the cell. Compute labels separately for each GoF.

```python
from adaptive_3dgs.tiling import saliency_labels

labels = saliency_labels(coverage)
```

For the first GoF, copy the current samples into `previous`. Use fixed sample counts within each batch. Equal coverage across all cells maps to zero.

## Deformation fields

`tile_indices` partitions the rows of the keyframe. In this example, tiles 0 and 1 share a field, tile 2 has a dedicated field and the remaining tiles are static.

```python
from adaptive_3dgs.codec import train_neural_bundle, decode_neural_bundle

metadata = train_neural_bundle(
    keyframe, target_frames, tile_indices, [[0, 1], [2]],
    "runs/fields", steps=1000,
    levels=16, features=4, table_size=32768, hidden=64,
)
frames = decode_neural_bundle("runs/fields")
```

## Streaming catalogs

Each GoF has a `Catalog` with K tiles and R quality levels. K can vary across GoFs. R defaults to five.

| Field | Shape | Description |
| --- | --- | --- |
| `encoded_bytes`, `reconstructed_bytes` | K × R | Serialized payload sizes in bytes |
| `decode_seconds` | K × R | Decode time for one encoded tile |
| `psnr_db`, `ssim_proxy` | K × R | Rendered tile PSNR and per-tile SSIM |
| `counts` | K × R | Keyframe Gaussian counts |
| `saliency`, `visibility`, `opacity` | K | Saliency score, visible fraction and mean opacity |
| `distance`, `motion` | K | Viewing distance and centroid displacement |
| `viewport` | 3 | Current viewport center |
| `viewport_history` | 5 × 3 | Optional five-frame history ending at the current center |
| `duration` | Scalar | Playback duration in seconds |
| `smoothness_fraction` | Scalar | Optional geometry weight for the smoothness penalty |
| `render_quality` | Callback | Joint viewport SSIM for an action vector |
| `render_delivery` | Callback | True-viewport SSIM for an action vector and delivery mask |

The `adaptive_3dgs.catalog` module provides `save_catalogs` and `load_catalogs`. Keep `catalogs/`, `manifest.json`, `reference/` and `payloads/` together so the loader can restore the rendering callbacks. Catalogs without a renderer use a visibility-weighted SSIM estimate.

### Viewport prediction

Call `correct_viewport(tiles, predicted, costs, budget)` with a Boolean prediction and the planned payload size of each candidate. The function can exchange a boundary tile for a more salient neighbor while preserving tile count and keeping total bytes at or below the initial cost.

Select actions using the prediction. Call `env.step(actions, delivery_mask=corrected)` to charge the delivered bytes and score the true view. Missing tiles contribute zero to the geometry score and remain absent in the rendered viewport.

## Bandwidth traces

CSV files start at zero and use equally spaced timestamps. Rates are in decimal megabits per second. A zero rate pauses transfer until capacity returns.

```csv
time_s,mbps
0,35.0
1,0.0
2,90.0
```

The simulator holds the last rate after the final timestamp. Use `--repeat-trace` to loop the trace. For adaptation, provide a separate CSV with `--support-trace`.

To generate synthetic traces for Std4G, Ext4G, Std5G, Ext5G and WiFi, run the following in Python. Each split has its own random stream.

```python
from adaptive_3dgs.validation import generate_bandwidth_dataset

generate_bandwidth_dataset("runs/traces", duration_seconds=40, splits=("train", "test"))
```
