"""QoE, time-aware network trace, buffer dynamics and a variable-tile ABR environment."""
from dataclasses import dataclass, replace
import csv
import numpy as np


@dataclass
class QoEConfig:
    quality: float = 18.0
    stall_time: float = 1.0
    stall_event: float = 1.0
    smoothness: float = 1.0  # Weight of the temporal smoothness penalty
    geometry_fraction: float = 0.3
    smoothness_fraction: float = 0.5
    salience_scale: float = 1.0
    distance_attenuation: float = 1.0
    normalization: str = "normalized"
    psnr_cap: float = 60.0

    def __post_init__(self):
        weights = [self.quality, self.stall_time, self.stall_event, self.smoothness,
                   self.salience_scale, self.distance_attenuation, self.psnr_cap]
        if not np.isfinite(weights).all() or min(weights) < 0 or self.psnr_cap == 0:
            raise ValueError("Invalid QoE weights or PSNR cap")
        if not 0 <= self.geometry_fraction <= 1 or not 0 <= self.smoothness_fraction <= 1:
            raise ValueError("Quality and smoothness fractions must be in [0,1]")
        if self.normalization not in ("paper", "normalized"):
            raise ValueError("Unknown quality normalization")


def quality_terms(psnr_db, viewport_ssim, saliency, visibility, mean_opacity, distance, config):
    phi = 1/(1+np.exp(-config.salience_scale*np.asarray(saliency)))*visibility
    visible = np.asarray(visibility) > 0
    dmax = max(float(np.max(np.asarray(distance)[visible])) if visible.any() else 0, 1e-12)
    psi = mean_opacity*np.exp(-config.distance_attenuation*np.asarray(distance)/dmax)
    if config.normalization == "normalized":
        phi = phi/max(float(phi.sum()), 1e-12)
        psnr_db = np.minimum(psnr_db, config.psnr_cap)/config.psnr_cap
    elif config.normalization != "paper":
        raise ValueError("Unknown quality normalization")
    return float(np.sum(psnr_db*phi)), float(viewport_ssim*np.sum(phi*psi))


def reward_components(geo, rendered, stall, previous, config):
    smoothness = 0.0 if previous is None else (
        config.smoothness_fraction*abs(geo-previous[0])+
        (1-config.smoothness_fraction)*abs(rendered-previous[1]))  # scalar L2 norm
    quality = config.geometry_fraction*geo+(1-config.geometry_fraction)*rendered
    return np.array([quality, -stall, -float(stall > 0), -smoothness], dtype=np.float64)


@dataclass
class Catalog:
    """Payload sizes in bytes and decode times in seconds by tile and quality level."""
    encoded_bytes: np.ndarray
    reconstructed_bytes: np.ndarray
    decode_seconds: np.ndarray
    psnr_db: np.ndarray
    ssim_proxy: np.ndarray
    counts: np.ndarray
    saliency: np.ndarray
    visibility: np.ndarray
    opacity: np.ndarray
    distance: np.ndarray
    motion: np.ndarray
    viewport: np.ndarray
    duration: float = 1.0
    render_quality: object = None  # Optional exact global SSIM callback(actions)->scalar
    viewport_history: np.ndarray | None = None  # [5,3], chronological, ending at decision time
    smoothness_fraction: float | None = None  # per-GoF delta
    render_delivery: object = None  # (actions, received_mask) -> SSIM in the true viewport

    def __post_init__(self):
        matrix_names = ("encoded_bytes", "reconstructed_bytes", "decode_seconds", "psnr_db", "ssim_proxy", "counts")
        for key in matrix_names:
            setattr(self, key, np.asarray(getattr(self, key), dtype=float))
        shape = self.encoded_bytes.shape
        if len(shape) != 2 or min(shape) == 0:
            raise ValueError("Catalog matrices need nonempty [tiles, levels] shape")
        for key in matrix_names:
            values = getattr(self, key)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid catalog matrix {key}")
            if key != "ssim_proxy" and np.any(values < 0):
                raise ValueError(f"Negative catalog value {key}")
        for key in ("saliency", "visibility", "opacity", "distance", "motion"):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (shape[0],) or not np.isfinite(value).all():
                raise ValueError(f"Invalid catalog vector {key}")
            if np.any(value < 0) or (key in ("saliency", "visibility", "opacity") and np.any(value > 1)):
                raise ValueError(f"Out-of-range catalog vector {key}")
            setattr(self, key, value)
        self.viewport = np.asarray(self.viewport, dtype=float)
        if self.viewport.shape != (3,) or not np.isfinite(self.viewport).all() or not np.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Invalid viewport or duration")
        self.duration = float(self.duration)
        if self.viewport_history is not None:
            self.viewport_history = np.asarray(self.viewport_history, dtype=float)
            if self.viewport_history.shape != (5, 3) or not np.isfinite(self.viewport_history).all():
                raise ValueError("Expected five consecutive finite viewport centers")
            if not np.allclose(self.viewport_history[-1], self.viewport):
                raise ValueError("Viewport history must end at the decision center")
        if self.smoothness_fraction is not None and not 0 <= self.smoothness_fraction <= 1:
            raise ValueError("Per-GoF smoothness fraction must be in [0,1]")

    @property
    def levels(self):
        return self.encoded_bytes.shape[1]

    @property
    def option_sizes(self):
        # 0..R-1 reconstructed, R..2R-1 encoded. Invisible tiles cost no bytes.
        return np.concatenate([self.reconstructed_bytes, self.encoded_bytes], 1)*(self.visibility > 0)[:, None]


class BandwidthTrace:
    def __init__(self, mbps, interval=1.0, repeat=False):
        self.mbps = np.asarray(mbps, dtype=float)
        if self.mbps.ndim != 1 or len(self.mbps) == 0 or np.any(self.mbps < 0) or not np.isfinite(self.mbps).all() or not np.isfinite(interval) or interval <= 0:
            raise ValueError("Invalid bandwidth trace")
        self.interval, self.repeat = float(interval), repeat

    @classmethod
    def from_csv(cls, path, repeat=False):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        times = np.array([float(row["time_s"]) for row in rows])
        if len(times) < 2 or times[0] != 0 or not np.allclose(np.diff(times), times[1]):
            raise ValueError("CSV needs uniform time_s starting at 0, at least two rows")
        return cls([float(row["mbps"]) for row in rows], times[1], repeat)

    def bandwidth(self, time):
        index = max(0, int(np.floor(time/self.interval)))
        return self.mbps[index % len(self.mbps)] if self.repeat else self.mbps[min(index, len(self.mbps)-1)]

    def download(self, size_bytes, start):
        if size_bytes < 0 or start < 0 or not np.isfinite(size_bytes+start):
            raise ValueError("Invalid transfer request")
        if size_bytes == 0:
            return 0.0
        if not np.any(self.mbps > 0):
            raise RuntimeError("Trace has no future capacity")
        remaining, now = float(size_bytes), float(start)
        while remaining > 1e-7:
            index = int(np.floor((now+1e-10)/self.interval))
            if not self.repeat and index >= len(self.mbps):
                rate = self.mbps[-1]*1e6/8
                if rate == 0:
                    raise RuntimeError("Trace ended in a permanent outage")
                now += remaining/rate
                break
            rate = self.bandwidth(now+1e-10)*1e6/8
            available = max((index+1)*self.interval-now, 1e-10)
            if rate > 0 and remaining <= rate*available:
                now += remaining/rate
                break
            remaining -= rate*available
            now += available
        return now-start


def _option_mask(sizes, option_mask=None):
    """Validate an optional per-tile hard constraint on selectable options."""
    allowed = np.ones(sizes.shape, dtype=bool) if option_mask is None else np.asarray(option_mask, dtype=bool)
    if allowed.shape != sizes.shape or not allowed.any(axis=1).all():
        raise ValueError("option_mask must match sizes and allow at least one option per tile")
    return allowed


def feasible_mask(sizes, index, remaining, option_mask=None):
    """Reserve the minimum cost of all remaining tiles before testing each option.

    If the budget is insufficient, enable the cheapest valid option for this tile.
    """
    enabled = _option_mask(sizes, option_mask)
    enabled_sizes = np.where(enabled, sizes, np.inf)
    reserve = enabled_sizes[index+1:].min(1).sum()
    allowed = enabled[index] & (sizes[index] <= remaining-reserve+1e-8)
    if not allowed.any():
        allowed[np.argmin(enabled_sizes[index])] = True
    return allowed


class StreamingEnv:
    def __init__(self, catalogs, trace, config=None, parallel_decode=2, max_buffer=5.0,
                 initial_buffer=1.0, buffer_model="physical", allowed_modes=None):
        """Restrict the action space to one or both transmission modes.

        Pass a mode name or a tuple of allowed modes. The option mask keeps
        action indices and network dimensions fixed across configurations.
        """
        if not catalogs or not np.isfinite([parallel_decode, max_buffer, initial_buffer]).all() or parallel_decode <= 0 or max_buffer <= 0 or not 0 <= initial_buffer <= max_buffer:
            raise ValueError("Invalid streaming configuration")
        if any(c.duration > max_buffer for c in catalogs):
            raise ValueError("Buffer must fit at least one GoF")
        if buffer_model not in ("physical", "paper"):
            raise ValueError("Unknown buffer model")
        if allowed_modes is None:
            allowed_modes = ("reconstructed", "encoded")
        if isinstance(allowed_modes, str):
            allowed_modes = (allowed_modes,)
        allowed_modes = tuple(allowed_modes)
        if not allowed_modes or any(mode not in ("reconstructed", "encoded") for mode in allowed_modes):
            raise ValueError("allowed_modes must contain reconstructed and/or encoded")
        self.allowed_modes = frozenset(allowed_modes)
        self.catalogs, self.trace, self.config = catalogs, trace, config or QoEConfig()
        self.parallel_decode, self.max_buffer = parallel_decode, max_buffer
        self.initial_buffer, self.buffer_model = initial_buffer, buffer_model
        self.reset()

    def reset(self):
        self.index, self.time, self.buffer, self.previous, self.last_load = 0, 0.0, self.initial_buffer, None, 0.0
        self.bandwidth_history = [self.trace.bandwidth(0)]
        return self.observe()

    def observe(self):
        c = self.catalogs[self.index]
        recent = self.bandwidth_history[-5:]
        estimate = float(np.mean(recent))
        # A single viewpoint denotes a stationary camera within this GoF.
        history = c.viewport_history if c.viewport_history is not None else np.tile(c.viewport, (5, 1))
        network = np.array([recent[-1]/100, estimate/100, np.var(np.asarray(recent)/100)])
        state = np.r_[history.ravel(), network,
                      self.buffer/self.max_buffer, self.last_load/1e5, self.previous or (0, 0)].astype(np.float32)
        context = np.array([c.motion.mean(), c.motion.max(), c.motion.std(), *network], dtype=np.float32)
        tiles = np.column_stack([c.saliency, c.visibility, c.opacity, c.distance/10, c.motion,
                                 c.counts[:, 0]/1e5, c.encoded_bytes/1e6, c.reconstructed_bytes/1e6,
                                 c.decode_seconds, c.psnr_db/60, c.ssim_proxy]).astype(np.float32)
        return {"global": state, "context": context, "tiles": tiles,
                "sizes": c.option_sizes, "budget": estimate*1e6/8*c.duration,
                "option_mask": np.broadcast_to(
                    np.repeat(["reconstructed" in self.allowed_modes, "encoded" in self.allowed_modes], c.levels),
                    (len(c.saliency), 2*c.levels)).copy()}

    def step(self, actions, *, delivery_mask=None):
        """Account for delivered tiles and measure quality in the actual viewport.

        For viewport prediction, select actions from the predicted view and
        supply a Boolean delivery mask describing the transmitted tiles.
        """
        c = self.catalogs[self.index]
        actions = np.asarray(actions)
        if actions.shape != (len(c.saliency),) or not np.issubdtype(actions.dtype, np.integer) or np.any((actions < 0) | (actions >= 2*c.levels)):
            raise ValueError("One integer transmission-mode/quality action required per tile")
        observation = self.observe()
        if not observation["option_mask"][np.arange(len(actions)), actions].all():
            raise ValueError("Action selects a disabled transmission mode")
        estimate_budget = observation["budget"]
        k, quality, encoded = np.arange(len(actions)), actions % c.levels, actions >= c.levels
        visible = c.visibility > 0
        if delivery_mask is not None:
            delivered = np.asarray(delivery_mask)
            if delivered.shape != visible.shape or delivered.dtype.kind != "b":
                raise ValueError("Provide one Boolean delivery indicator per tile")
            if c.render_delivery is None:
                raise ValueError("Delivery masks require a viewport renderer that handles missing tiles")
        else:
            delivered = visible
        missing = visible & ~delivered
        ebytes = float(np.sum(c.encoded_bytes[k, quality]*encoded*delivered))
        rbytes = float(np.sum(c.reconstructed_bytes[k, quality]*(~encoded)*delivered))
        decoding = float(np.sum(c.decode_seconds[k, quality]*encoded*delivered)/self.parallel_decode)
        wait = max(0.0, self.buffer+c.duration-self.max_buffer)
        self.time += wait
        self.buffer -= wait
        encoded_time = self.trace.download(ebytes, self.time)
        reconstructed_time = self.trace.download(rbytes, self.time+encoded_time)
        latency = encoded_time+max(reconstructed_time, decoding)  # Reconstruction transfer overlaps decoding.
        if self.buffer_model == "paper":
            stall = max(0.0, latency-c.duration-self.buffer)
            self.buffer = max(0.0, self.buffer+c.duration-latency)
        else:
            stall = max(0.0, latency-self.buffer)
            self.buffer = max(0.0, self.buffer-latency)+c.duration
        self.time += latency
        self.last_load = float(np.sum(c.counts[k, quality]*encoded*delivered))
        transmission_time = encoded_time+reconstructed_time
        if transmission_time > 0:
            self.bandwidth_history.append((ebytes+rbytes)*8/1e6/transmission_time)
        if delivery_mask is not None:
            viewport_ssim = float(c.render_delivery(actions, delivered))
            quality_source = "rendered_true_viewport_ssim"
        elif c.render_quality is not None:
            viewport_ssim = float(c.render_quality(actions))
            quality_source = "rendered_global_ssim"
        else:
            viewport_ssim = float(np.average(c.ssim_proxy[k, quality], weights=c.visibility)) if visible.any() else 0.0
            quality_source = "catalog_ssim_proxy"
        if not np.isfinite(viewport_ssim) or not -1.00001 <= viewport_ssim <= 1.00001:
            raise ValueError("Invalid viewport SSIM")
        geo, rendered = quality_terms(np.where(missing, 0., c.psnr_db[k, quality]), viewport_ssim, c.saliency,
                                      c.visibility, c.opacity, c.distance, self.config)
        cfg = self.config if c.smoothness_fraction is None else replace(self.config, smoothness_fraction=c.smoothness_fraction)
        components = reward_components(geo, rendered, stall, self.previous, cfg)
        weights = np.array([self.config.quality, self.config.stall_time, self.config.stall_event, self.config.smoothness])
        reward = float(components@weights)
        info = {"gof": self.index, "qoe": float(components[:3]@weights[:3]), "reward": reward,
                "smoothness": float(-components[3]), "delta": cfg.smoothness_fraction,
                "q_geo": geo, "q_render": rendered, "normalization": cfg.normalization, "buffer_model": self.buffer_model,
                "ssim": viewport_ssim, "stall_s": stall, "stall_event": int(stall > 0),
                "latency_s": latency, "decode_s": decoding, "encoded_s": encoded_time,
                "reconstructed_s": reconstructed_time, "buffer_s": self.buffer,
                "wait_s": wait, "elapsed_s": self.time, "bytes": ebytes+rbytes,
                "budget_bytes": estimate_budget, "budget_feasible": bool(ebytes+rbytes <= estimate_budget+1e-8),
                "quality_source": quality_source, "missing_tiles": int(missing.sum()),
                "mean_level": float(np.mean(quality[delivered]+1)) if delivered.any() else 0.0,
                "encoded_fraction": float(encoded[delivered].mean()) if delivered.any() else 0.0,
                "reward_weights": weights.tolist(), "components": components.tolist()}
        self.previous = geo, rendered
        self.index += 1
        done = self.index == len(self.catalogs)
        return (None if done else self.observe()), reward, done, info


# Extra scaling for multi-megabyte catalog experiments. Keep bytes and budget intact.
REAL_SCALING = {"global_xyz_divisor": 10, "global_bandwidth_divisor": 30,
                "context_bandwidth_divisor": 30, "bandwidth_variance_divisor": 900,
                "tile_bytes_divisor": 100}


class RealEnv(StreamingEnv):
    def observe(self):
        obs = super().observe()
        obs["global"][:15] /= REAL_SCALING["global_xyz_divisor"]
        obs["global"][15:17] /= REAL_SCALING["global_bandwidth_divisor"]
        obs["context"][3:5] /= REAL_SCALING["context_bandwidth_divisor"]
        obs["global"][17] /= REAL_SCALING["bandwidth_variance_divisor"]
        obs["context"][5] /= REAL_SCALING["bandwidth_variance_divisor"]
        obs["tiles"][:, 6:6+2*self.catalogs[self.index].levels] /= REAL_SCALING["tile_bytes_divisor"]
        return obs
