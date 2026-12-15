# Adaptive 3DGS Video Streaming

**Saliency-Aware Tiling and Meta-Learning-Based Bitrate Adaptation**

Accepted for publication in *ACM Transactions on Multimedia Computing, Communications, and Applications* (ACM TOMM), October 2026.

[Quick start](#quick-start) · [Method](docs/METHOD.md) · [Data formats](docs/DATA.md) · [Training and evaluation](#training-and-evaluation) · [Citation](#citation) · [中文指南](docs/README.zh-CN.md)

This repository contains the code for our work on adaptive 3D Gaussian Splatting (3DGS) video streaming. Our system decides **which regions to preserve in detail** and **where to decode each tile** as bandwidth and scene motion change.

## How it works

The server partitions each group of frames (GoF) into tiles using spatial features and changes in saliency over time. It prepares five quality levels per tile. At playback, the bitrate controller selects a quality level and a transmission mode for each visible tile.

```mermaid
flowchart LR
    A[Gaussian sequence] --> B[Saliency-aware tiling]
    B --> C[Deformation fields and quality tiers]
    C --> D[Adaptive bitrate policy]
    N[Bandwidth and buffer] --> D
    D -->|Encoded| E[Client decoding]
    D -->|Reconstructed| F[Viewport rendering]
    E --> F
```

- **Tile encoding.** Static tiles reuse their keyframe. Neighboring tiles with similar low motion can share a deformation field. High-motion tiles use dedicated fields.
- **Quality assessment.** We combine per-tile PSNR with SSIM over the jointly rendered viewport. Saliency, visibility, opacity and viewing distance determine each tile’s contribution.
- **Bitrate adaptation.** A FiLM-conditioned actor–critic uses scene motion and network statistics to allocate the byte budget. MAML trains the policy to adapt to a new bandwidth profile using a short support trace.

## Quick start

Install the package in a Python 3.11 or 3.12 environment.

```bash
git clone https://github.com/AimerReol/adaptive-3dgs-streaming.git
cd adaptive-3dgs-streaming
python -m pip install -e ".[train]"
```

Place your [Gaussian frames](docs/DATA.md#gaussian-sequences) in `data/frames/` as consecutive `frame_*.npz` files. Keep Gaussian IDs and row order consistent across frames. The encoder groups 30 frames per GoF by default.

```bash
python -m adaptive_3dgs encode --sequence data/frames --output runs/video
```

This command gives all grid cells equal priority. For saliency-aware tiling, supply the trained checkpoint described below. The encoder writes the manifest, tile payloads and rate–quality catalogs to the output directory.

## Training and evaluation

### 1. Train the saliency network

Prepare [paired spatial samples and viewport labels](docs/DATA.md#saliency-training-pairs) in `data/saliency.npz`. If you already have a checkpoint, proceed to encoding.

```bash
python -m adaptive_3dgs train-saliency --data data/saliency.npz --output runs/saliency.pt
```

### 2. Encode the video

Use the trained saliency model to partition each GoF, fit the deformation fields and measure the payload sizes for both transmission modes.

```bash
python -m adaptive_3dgs encode --sequence data/frames --saliency-checkpoint runs/saliency.pt --output runs/video
```

### 3. Train and evaluate the bitrate policy

`train-meta` draws separate support and query traces from four synthetic network profiles (Std4G, Ext4G, Std5G and Ext5G). The checkpoint stores the policy and its QoE settings.

```bash
python -m adaptive_3dgs train-meta --catalogs runs/video/catalogs --raw-qoe --output runs/policy.pt
python -m adaptive_3dgs evaluate-meta --catalogs runs/video/catalogs --checkpoint runs/policy.pt --trace runs/video/bandwidth.csv --repeat-trace --output runs/eval.json
```

Use `--trace` to select a [bandwidth trace](docs/DATA.md#bandwidth-traces). The encoder provides a synthetic trace at `runs/video/bandwidth.csv`. For adaptation, add `--adapt-steps 1 --support-trace data/support.csv` with a separate trace. The evaluation saves tile actions, viewport quality and playback buffer occupancy for each GoF in `runs/eval.json`.

## Stream a GoF over HTTP

Start the local server in one terminal.

```bash
python -m adaptive_3dgs serve --directory runs/video
```

In a second terminal, request the first GoF at level 3. To apply a policy decision, pass its comma-separated [action indices](docs/METHOD.md#quality-levels-and-delivery) with `--actions`.

```bash
python -m adaptive_3dgs fetch --gof 0 --mode encoded --level 3 --output runs/client
```

The client verifies each payload, decodes the selected tiles and saves `preview.png` and `frame_*.npz` under `runs/client/`.

## Tests

Run unit tests with `python -m unittest discover -s tests -v`. For an end-to-end check, provide a sequence and optionally a checkpoint or a saliency training file.

```bash
python scripts/validate.py --sequence data/frames --frames 30 --saliency-checkpoint runs/saliency.pt
```

Use `--saliency-data data/saliency.npz` in place of the checkpoint to include saliency training. The suite checks encoding, bitrate adaptation and frame consistency across delivery modes. Each run writes its own directory under `runs/`.

## Citation

If you use this work in your research, please cite our paper.

```bibtex
@article{gong2026adaptive3dgs,
  title   = {Adaptive {3DGS} Video Streaming: Saliency-Aware Tiling and Meta-Learning-Based Bitrate Adaptation},
  author  = {Han Gong and Qiyue Li and Jie Li and Zhu Li and
             Takuya Fujihashi and Shunsuke Saruwatari and Zhi Liu},
  journal = {ACM Transactions on Multimedia Computing, Communications, and Applications},
  year    = {2026},
  note    = {Accepted for publication}
}
```
