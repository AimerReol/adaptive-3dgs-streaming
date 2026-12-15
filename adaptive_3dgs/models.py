"""Spatial and temporal saliency networks and multiresolution hash-grid deformation fields."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def mlp(input_dim, hidden, output_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, output_dim))


def gather(points, indices):
    batch = torch.arange(points.shape[0], device=points.device)
    return points[batch.view(-1, *([1]*(indices.ndim-1))), indices]


def neighbors(xyz, k, dilation=1):
    n = xyz.shape[1]
    if n == 1:
        return torch.zeros((*xyz.shape[:2], 1), dtype=torch.long, device=xyz.device)
    distance = torch.cdist(xyz, xyz)
    distance = distance + torch.eye(n, device=xyz.device)[None]*1e9
    return distance.topk(min(k*dilation, n-1), largest=False).indices[:, :, ::dilation][:, :, :k]


def fps(xyz, count):
    """Deterministic farthest point downsampling; indices are nondifferentiable."""
    b, n, _ = xyz.shape
    distance = torch.full((b, n), float("inf"), device=xyz.device)
    farthest = torch.zeros(b, dtype=torch.long, device=xyz.device)
    selected = []
    for _ in range(max(1, min(count, n))):
        selected.append(farthest)
        center = gather(xyz, farthest[:, None])
        distance = torch.minimum(distance, ((xyz-center)**2).sum(-1))
        farthest = distance.argmax(-1)
    return torch.stack(selected, 1)


class LDC(nn.Module):
    def __init__(self, channels, k=8):
        super().__init__()
        self.k = k
        self.discrepancy = mlp(14, channels, channels)
        self.attention = mlp(2*channels, channels, 1)
        self.project = nn.Linear(2*channels, channels)

    def forward(self, xyz, dc, features, dilation=1):
        index = neighbors(xyz, self.k, dilation)
        p = xyz[:, :, None].expand(-1, -1, index.shape[-1], -1)
        q = gather(xyz, index)
        gray = (dc*dc.new_tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True)
        a = gray[:, :, None].expand(-1, -1, index.shape[-1], -1)
        b = gather(gray, index)
        # Position, displacement, distance and luminance features total 14 channels.
        geometry = torch.cat([p, q, p-q, (p-q).norm(dim=-1, keepdim=True), a, b, a-b, (a-b).abs()], -1)
        enhanced = torch.cat([self.discrepancy(geometry), gather(features, index)], -1)
        weights = self.attention(enhanced).softmax(-2)
        return self.project((enhanced*weights).sum(-2))


class ResidualLDC(nn.Module):
    def __init__(self, channels, k):
        super().__init__()
        self.first, self.second = LDC(channels, k), LDC(channels, k)

    def forward(self, xyz, dc, x):
        h = F.relu(self.first(xyz, dc, x))
        return F.relu(x+self.second(xyz, dc, h, dilation=2))


class SaliencyNet(nn.Module):
    def __init__(self, channels=32, k=8, levels=3):
        super().__init__()
        if min(channels, k, levels) < 1:
            raise ValueError("Positive channels, neighborhood size and levels required")
        self.input = nn.Linear(6, channels)
        self.blocks = nn.ModuleList([ResidualLDC(channels, k) for _ in range(levels)])
        self.temporal = nn.ModuleList([ResidualLDC(channels, k) for _ in range(levels)])
        self.contrast = nn.ModuleList([mlp(2*channels, channels, 1) for _ in range(levels)])
        self.spatial_decoder = mlp(channels, channels, channels)
        self.temporal_decoder = mlp(channels, channels, channels)
        self.spatial_attention = mlp(channels, channels, channels)
        self.temporal_attention = mlp(channels, channels, channels)
        self.head = mlp(channels, channels, 1)

    def forward(self, current, previous):
        """[batch, sampled primitives, xyz+SH_DC]; previous may have a different N.

        Sample a fixed number of points per tile, using replacement for small tiles.
        The regression head produces a scalar. Pruning clamps it to [0, 1].
        """
        xyz, dc = current[..., :3], current[..., 3:]
        pxyz, pdc = previous[..., :3], previous[..., 3:]
        original = xyz
        spatial, old = F.relu(self.input(current)), F.relu(self.input(previous))
        temporal = spatial
        for i, block in enumerate(self.blocks):
            spatial = block(xyz, dc, spatial)
            if i == 0:
                temporal = spatial
                old = block(pxyz, pdc, old)
            similarity = self.contrast[i](torch.cat([temporal.amax(1), old.amax(1)], -1))
            intensity = 1+torch.sigmoid(-similarity)  # Temporal modulation lies in (1, 2).
            temporal = self.temporal[i](xyz, dc, temporal*intensity[:, None])
            if i+1 < len(self.blocks):
                # The previous frame shares the temporal LDC with the modulated current frame.
                old = self.temporal[i](pxyz, pdc, old)
                indices = fps(xyz, xyz.shape[1]//2)
                previous_indices = fps(pxyz, pxyz.shape[1]//2)
                xyz, dc, spatial, temporal = [gather(v, indices) for v in (xyz, dc, spatial, temporal)]
                pxyz, pdc, old = [gather(v, previous_indices) for v in (pxyz, pdc, old)]
        # Nearest-neighbor upsample to the original sampled primitives.
        indices = torch.cdist(original, xyz).argmin(-1)
        spatial = self.spatial_decoder(gather(spatial, indices))
        temporal = self.temporal_decoder(gather(temporal, indices))
        # Normalize the spatial and temporal weights across the two branches.
        attention = torch.stack([self.spatial_attention(spatial), self.temporal_attention(temporal)], -2).softmax(-2)
        fused = attention[..., 0, :]*spatial+attention[..., 1, :]*temporal
        return self.head(fused.mean(1)).squeeze(-1)


class HashGrid(nn.Module):
    def __init__(self, levels=8, features=2, table_size=4096, base=8, maximum=128):
        super().__init__()
        self.levels, self.features, self.table_size = levels, features, table_size
        resolutions = [round(base*math.exp(i*math.log(maximum/base)/max(levels-1, 1))) for i in range(levels)]
        self.register_buffer("resolutions", torch.tensor(resolutions))
        self.register_buffer("corners", torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]))
        self.tables = nn.Parameter(torch.empty(levels, table_size, features).uniform_(-1e-4, 1e-4))

    def forward(self, xyz):
        outputs = []
        for level, resolution in enumerate(self.resolutions):
            scaled = xyz.clamp(0, 1)*resolution
            low = torch.floor(scaled).long()
            fraction = scaled-low
            vertices = low[:, None]+self.corners[None]
            hashed = ((vertices[..., 0]*1) ^ (vertices[..., 1]*2654435761) ^ (vertices[..., 2]*805459861)) % self.table_size
            weights = torch.where(self.corners[None].bool(), fraction[:, None], 1-fraction[:, None]).prod(-1)
            outputs.append((self.tables[level, hashed]*weights[..., None]).sum(1))
        return torch.cat(outputs, -1)


def quaternion_multiply(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


class DeformationField(nn.Module):
    """Predict position and rotation updates for one motion group at one target frame."""
    def __init__(self, lower, upper, levels=8, features=2, table_size=4096, hidden=64):
        super().__init__()
        self.register_buffer("lower", torch.as_tensor(lower, dtype=torch.float32))
        self.register_buffer("extent", (torch.as_tensor(upper, dtype=torch.float32)-self.lower).clamp_min(1e-6))
        self.grid = HashGrid(levels, features, table_size)
        self.mlp = nn.Sequential(nn.Linear(levels*features, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 7))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, xyz, quaternion):
        output = self.mlp(self.grid((xyz-self.lower)/self.extent))
        dq = F.normalize(output[:, 3:]+output.new_tensor([1, 0, 0, 0]), dim=-1)
        return xyz+output[:, :3], F.normalize(quaternion_multiply(F.normalize(quaternion, dim=-1), dq), dim=-1)


def fit_deformation(field, xyz, q, target_xyz, target_q, steps=100, lr=0.002):
    """Fit a deformation field to corresponding source and target Gaussians.

    Source and target rows share the same Gaussian IDs.
    Quaternion loss is sign-invariant, since q and -q represent the same rotation.
    """
    optimizer = torch.optim.Adam(field.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        predicted, rotation = field(xyz, q)
        loss = F.mse_loss(predicted, target_xyz)+(1-(rotation*F.normalize(target_q, dim=-1)).sum(-1).square()).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses
