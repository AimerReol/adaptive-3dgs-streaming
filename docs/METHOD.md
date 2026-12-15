# Streaming pipeline

[Home](../README.md) · [Data formats](DATA.md) · [Training and evaluation](../README.md#training-and-evaluation)

The server prepares tile variants offline. During playback the client selects one variant per visible tile, downloads the selected payloads and renders the viewport.

## Saliency and partitioning

We first partition each input keyframe into occupied cells on a shared 3D grid. With `--saliency-checkpoint`, we sample Gaussians from each cell using the product of opacity and the three scale components as the sampling weight. A fixed-size sample contains 32 positions and their three SH DC coefficients. Small cells use sampling with replacement. Without a checkpoint, the encoder assigns equal priority to all cells.

The spatial branch aggregates differences in position and luminance over local neighborhoods. The temporal branch compares the current cell with the same region in the preceding GoF. New cells and the first GoF use their current features for both inputs. A learned attention weight combines the two branches at each point. Mean pooling and a regression head produce the cell score.

Training targets come from the fraction of viewer samples whose field of view intersects a cell. We normalize coverage within each GoF and train with Smooth L1 loss. At inference we clamp saliency to the interval [0, 1].

We merge face-adjacent cells. The merge cost combines the saliency gap, normalized center distance and mean saliency. The default distance and saliency coefficients are 0.15 and 0.1. A merged tile takes the mean saliency of its constituent cells. Disconnected components remain separate.

## Motion and deformation

For each tile, we find the closest saliency score in the next GoF and break ties using spatial distance. The displacement of the Gaussian centroids determines the motion class. The last GoF uses the final frame and matching Gaussian IDs.

| Centroid displacement in scene units | Tile representation |
| --- | --- |
| Up to 0.0001 | Reuse the keyframe |
| Above 0.0001 and up to 0.05 | Share fields across adjacent tiles when their saliency gradients have cosine similarity of at least 0.9 |
| Above 0.05 | Fit a dedicated field |

Each motion group has a multiresolution hash grid and MLP per target frame. The network predicts a position offset and a relative quaternion. Training minimizes position MSE and a sign-invariant rotation loss. The decoder applies the predicted rotation to the keyframe orientation and retains keyframe scales, opacity and SH coefficients.

## Quality levels and delivery

A single weighted ordering per tile defines five nested subsets. Level 1 contains all Gaussians. The pruning rate decreases from 15% to 8% as normalized saliency increases. We round each retained count up and keep at least half the Level 1 points. Small tiles can therefore have the same count at adjacent levels.

| Action | Quality | Payload | Client work |
| --- | --- | --- | --- |
| 0–4 | L1–L5 | Reconstructed Gaussian frames | Load and render |
| 5–9 | L1–L5 | Keyframe and deformation fields | Decode and render |

The server fits a shared field once. Each encoded payload includes all the parameters needed to decode that tile, so the byte budget includes repeated parameters across requests. The client checks the byte count and SHA-256 recorded in the manifest.

At boundaries between different levels, the client adjusts the opacity of additional high-detail Gaussians. It uses the nearest shared cell face, a three-standard-deviation overlap threshold, tile saliency and distance to the face. Use `--no-smoothing` to disable this step.

## Adaptive bitrate selection

The policy observes five viewport centers, the latest measured throughput, its recent mean and variance, buffer occupancy, previous decoding load and per-tile features. A task embedding combines bandwidth statistics with centroid displacements. FiLM scales and shifts the tile features before the actor selects an action.

For each choice, the controller reserves the cost of the cheapest valid representation of every remaining visible tile. When even the minimum total exceeds the budget, it selects the cheapest available variants and reports `budget_feasible=false`.

MAML adapts the policy on support episodes and updates the initialization on separate query episodes. The inner loop uses SGD with a discounted policy gradient and a KL penalty. The outer loop uses Adam. Use `--first-order` to skip second derivatives.

## Quality and playback

The geometry score combines rendered tile PSNR with saliency and viewport coverage. The rendering score uses the SSIM of the assembled viewport, with tile contributions weighted by mean opacity and viewing distance. The neural pipeline averages frame scores across each GoF. PSNR is capped at 60 dB.

| Logged value | Meaning |
| --- | --- |
| `qoe` | Weighted visual quality minus penalties for stall duration and stall events |
| `reward` | QoE minus the inter-GoF smoothness penalty |
| `policy_reward` | The same four reward components with task-dependent weights |
| `quality_source` | Joint viewport rendering, viewport rendering with a delivery mask, or a tile SSIM estimate |

The default quality mix is 30% geometry and 70% rendering. Fixed evaluation weights for visual quality, stall time, stall events and smoothness are 18, 1, 1 and 1. The learned reward head scales each weight by a factor between 0.5 and 1.5. The neural pipeline increases the geometry share of the smoothness penalty with motion, from 0.5 at rest to 1 at a mean displacement of 0.05.

Encoded payloads transfer first. Client decoding overlaps the transfer of reconstructed frames. Total latency is the encoded transfer time plus the longer of those two concurrent operations.

- **Normalized QoE** divides PSNR by 60, normalizes spatial weights and counts stalls when latency exceeds the current buffer.
- **Raw QoE** sums the spatially weighted scores and counts stalls when latency exceeds the current buffer plus one GoF duration. Pass `--raw-qoe` to `train-meta` to select it.

The environment starts with one second of buffered playback and caps the buffer at five seconds. Evaluation loads the scoring and buffer settings saved during training.
