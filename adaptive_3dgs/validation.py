"""Synthetic bandwidth traces for adaptive streaming.

Bandwidth is in decimal Mbps, payload sizes in bytes and time in seconds.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import numpy as np


SCENARIOS = ("Std4G", "Ext4G", "Std5G", "Ext5G", "WiFi")
_SPLITS = {"train": 101, "validation": 211, "test": 307}
_PROFILES = {
    "Std4G": (62.5, 35.0, 90.0, 9.0, False),
    "Ext4G": (65.0, 0.0, 150.0, 32.0, True),
    "Std5G": (625.0, 450.0, 800.0, 62.0, False),
    "Ext5G": (600.0, 0.0, 1200.0, 290.0, True),
    # High-capacity LAN profile.
    "WiFi": (3000.0, 2000.0, 4000.0, 250.0, False),
}


def _finite_nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class SyntheticBandwidthTrace:
    """Piecewise-constant rates on [time_s[i], time_s[i+1]).

    time_s has N+1 boundaries and mbps has N rates. The last interval may be
    shorter than interval_seconds; duration_seconds is preserved.
    At the final boundary, bandwidth_at() holds the final sample. This explicit
    extension models long downloads and terminal outages.
    """
    time_s: np.ndarray
    mbps: np.ndarray
    interval_seconds: float
    metadata: dict

    def __post_init__(self):
        times = np.array(self.time_s, dtype=np.float64, copy=True)
        rates = np.array(self.mbps, dtype=np.float64, copy=True)
        if (times.ndim != 1 or rates.ndim != 1 or len(rates) == 0
                or len(times) != len(rates)+1 or times[0] != 0
                or not np.isfinite(times).all() or not np.isfinite(rates).all()
                or np.any(np.diff(times) <= 0) or np.any(rates < 0)):
            raise ValueError("Trace requires increasing N+1 boundaries from zero and N nonnegative finite rates")
        interval = _finite_nonnegative(self.interval_seconds, "interval_seconds")
        if interval == 0:
            raise ValueError("interval_seconds must be positive")
        if not np.allclose(np.diff(times)[:-1], interval) or times[-1]-times[-2] > interval+1e-9:
            raise ValueError("Trace intervals must match interval_seconds except a shorter final interval")
        metadata = dict(self.metadata)
        if metadata.get("synthetic") is not True:
            raise ValueError("SyntheticBandwidthTrace metadata must explicitly declare synthetic=True")
        times.setflags(write=False)
        rates.setflags(write=False)
        object.__setattr__(self, "time_s", times)
        object.__setattr__(self, "mbps", rates)
        object.__setattr__(self, "interval_seconds", interval)
        object.__setattr__(self, "metadata", metadata)

    @property
    def sample_times_s(self):
        return self.time_s[:-1]

    @property
    def duration_seconds(self):
        return float(self.time_s[-1])

    def bandwidth_at(self, time_seconds):
        time_seconds = _finite_nonnegative(time_seconds, "time_seconds")
        index = min(int(np.searchsorted(self.time_s, time_seconds, side="right")-1), len(self.mbps)-1)
        return float(self.mbps[index])

    def transfer_seconds(self, payload_bytes, start_seconds=0.0):
        """Integrate transfer time over the bandwidth intervals.

        Returns infinity when the remaining capacity is insufficient.
        """
        remaining = _finite_nonnegative(payload_bytes, "payload_bytes")
        start = now = _finite_nonnegative(start_seconds, "start_seconds")
        if remaining == 0:
            return 0.0
        while remaining > 0:
            index = int(np.searchsorted(self.time_s, now, side="right")-1)
            if index >= len(self.mbps):
                rate = float(self.mbps[-1])*1e6/8
                return math.inf if rate == 0 else now-start+remaining/rate
            rate = float(self.mbps[index])*1e6/8
            available_time = float(self.time_s[index+1]-now)
            capacity = available_time*rate
            if rate > 0 and remaining <= capacity:
                return now-start+remaining/rate
            remaining -= capacity
            now = float(self.time_s[index+1])
        return now-start

    def save_csv(self, path):
        """Write a streaming-compatible CSV and a JSON metadata sidecar.

        Existing BandwidthTrace.from_csv reads time_s and mbps and ignores the
        additional interval_duration_s column. For a partial last interval use
        this object's transfer_seconds() to retain the exact final boundary.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", "mbps", "interval_duration_s"])
            writer.writerows(zip(self.sample_times_s, self.mbps, np.diff(self.time_s)))
        metadata = {**self.metadata, "duration_seconds": self.duration_seconds,
                    "interval_seconds": self.interval_seconds, "sample_count": len(self.mbps),
                    "units": {"time": "seconds", "bandwidth": "decimal Mbps"},
                    "after_trace": "hold_final_sample", "csv": path.name}
        path.with_suffix(path.suffix+".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return path


def generate_bandwidth_trace(scenario, duration_seconds=120.0, interval_seconds=1.0,
                             seed=7, split="test", trace_index=0):
    """Generate a correlated bandwidth trace for one network profile.

    Scenario, split and trace index define independent random streams. Extreme
    profiles with at least four samples contain an outage and a final recovery.
    WiFi models a 2–4 Gbps local network.
    """
    if scenario not in SCENARIOS or split not in _SPLITS:
        raise ValueError(f"Use scenario in {SCENARIOS} and split in {tuple(_SPLITS)}")
    duration = _finite_nonnegative(duration_seconds, "duration_seconds")
    interval = _finite_nonnegative(interval_seconds, "interval_seconds")
    if duration == 0 or interval == 0:
        raise ValueError("Duration and interval must be positive")
    if not isinstance(seed, (int, np.integer)) or seed < 0 or not isinstance(trace_index, (int, np.integer)) or trace_index < 0:
        raise ValueError("seed and trace_index must be nonnegative integers")
    entropy = [int(seed), SCENARIOS.index(scenario)+1, _SPLITS[split], int(trace_index)]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    count = int(math.ceil(duration/interval))
    # Avoid a spurious tiny last bin from floating-point integer ratios.
    starts = np.arange(count, dtype=np.float64)*interval
    starts = starts[starts < duration]
    count = len(starts)
    times = np.r_[starts, duration]
    mean, lower, upper, deviation, extreme = _PROFILES[scenario]
    correlation = math.exp(-interval/(1.5 if extreme else 6.0))
    innovations = rng.normal(size=count)
    process = np.empty(count)
    process[0] = innovations[0]
    for index in range(1, count):
        process[index] = correlation*process[index-1]+math.sqrt(1-correlation**2)*innovations[index]
    rates = np.clip(mean+deviation*process, max(lower, 0.01), upper)
    if extreme:
        bursts = rng.random(count) < 1-math.exp(-0.1*interval)
        rates[bursts] = rng.uniform(0.8*upper, upper, bursts.sum())
        outage_starts = np.flatnonzero(rng.random(count) < 1-math.exp(-0.06*interval))
        maximum_outage_samples = max(1, int(math.ceil(3.0/interval)))
        for start in outage_starts:
            length = int(rng.integers(1, maximum_outage_samples+1))
            rates[start:min(count, start+length)] = 0.0
        if count >= 4 and not np.any(rates[:-1] == 0):
            rates[int(rng.integers(1, count-1))] = 0.0
        if count >= 2:
            # Finite generated experiments explicitly recover before held-tail use.
            rates[-1] = float(np.clip(mean+deviation*process[-1], max(1.0, lower), upper))
    return SyntheticBandwidthTrace(times, rates, interval, {
        "synthetic": True, "scenario": scenario, "seed": int(seed), "split": split,
        "trace_index": int(trace_index), "seed_namespace": entropy,
        "generator": "correlated_gaussian_with_seeded_bursts_and_outages_v1",
        "mean_parameter_mbps": mean, "range_mbps": [lower, upper],
        "stationary_std_parameter_mbps": deviation, "ar_correlation": correlation,
        "note": "Synthetic bandwidth profile",
    })


def generate_bandwidth_dataset(directory, seeds=(7, 19, 41), duration_seconds=120.0,
                               interval_seconds=1.0, scenarios=SCENARIOS,
                               splits=("train", "test"), traces_per_seed=1):
    """Save disjoint, reproducible train/test trace files and return their paths."""
    seeds, scenarios, splits = tuple(seeds), tuple(scenarios), tuple(splits)
    if not seeds or not scenarios or not splits or not isinstance(traces_per_seed, int) or traces_per_seed < 1:
        raise ValueError("Need nonempty seeds/scenarios/splits and positive traces_per_seed")
    if len(set(seeds)) != len(seeds) or len(set(scenarios)) != len(scenarios) or len(set(splits)) != len(splits):
        raise ValueError("Duplicate seeds/scenarios/splits would overwrite independent traces")
    files = []
    for split in splits:
        for scenario in scenarios:
            for seed in seeds:
                for index in range(traces_per_seed):
                    trace = generate_bandwidth_trace(scenario, duration_seconds, interval_seconds, seed, split, index)
                    files.append(trace.save_csv(Path(directory)/split/f"{scenario}_seed{seed}_trace{index}.csv"))
    return files
