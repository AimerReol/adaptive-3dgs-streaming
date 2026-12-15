"""Train, stream and evaluate 3D Gaussian video."""
from pathlib import Path
import argparse
import functools
import hashlib
import http.server
import json
import urllib.parse
import urllib.request
import numpy as np


def train_saliency(args):
    import torch
    from .models import SaliencyNet
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    with np.load(args.data, allow_pickle=False) as data:
        current = torch.as_tensor(data["current"], dtype=torch.float32, device=args.device)
        previous = torch.as_tensor(data["previous"], dtype=torch.float32, device=args.device)
        labels = torch.as_tensor(data["labels"], dtype=torch.float32, device=args.device)
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0 or current.ndim != 3 or min(current.shape) < 1 or min(previous.shape, default=0) < 1 or current.shape[-1] != 6 or previous.ndim != 3 or previous.shape[-1] != 6 or len(current) != len(previous) or labels.shape != (len(current),):
        raise ValueError("Training NPZ needs current[B,N,6], previous[B,M,6], labels[B]")
    if not all(torch.isfinite(x).all() for x in (current, previous, labels)) or (labels < 0).any() or (labels > 1).any():
        raise ValueError("Invalid features or labels outside [0,1]")
    config = {"channels": args.channels, "k": 8, "levels": 3}
    model = SaliencyNet(**config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = []
    for step in range(args.steps):
        indices = torch.randint(len(current), (min(args.batch_size, len(current)),), device=args.device)
        prediction = model(current[indices], previous[indices])
        loss = torch.nn.functional.smooth_l1_loss(prediction, labels[indices])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        log.append({"step": step, "loss": float(loss.detach())})
        if step % 10 == 0 or step == args.steps-1:
            print(json.dumps(log[-1]), flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": model.cpu().state_dict(), "seed": args.seed}, path)
    path.with_suffix(".training.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


def train_meta(args):
    import torch
    from .catalog import load_catalogs
    from .meta import FiLMPolicy, meta_train
    from .validation import generate_bandwidth_trace
    from .streaming import StreamingEnv, BandwidthTrace, QoEConfig
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    catalogs = load_catalogs(args.catalogs)
    profiles = ("Std4G", "Ext4G", "Std5G", "Ext5G")
    duration = max(40, int(np.ceil(sum(c.duration for c in catalogs))))

    def task(profile):
        def factory(episode):
            trace = generate_bandwidth_trace(profile, duration_seconds=duration, seed=args.seed,
                                             split="train", trace_index=episode)
            return StreamingEnv(catalogs, BandwidthTrace(trace.mbps, trace.interval_seconds, repeat=True),
                                config=QoEConfig(normalization="paper" if args.paper else "normalized"),
                                buffer_model="paper" if args.paper else "physical")
        return factory

    factories = [task(profile) for profile in profiles]
    policy = FiLMPolicy(catalogs[0].levels, args.hidden).to(args.device)
    log = meta_train(policy, factories, args.iterations, inner_steps=args.inner_steps,
                     first_order=args.first_order, callback=lambda row: print(json.dumps(row), flush=True))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"levels": policy.levels, "hidden": args.hidden, "state_dict": policy.cpu().state_dict(),
                "seed": args.seed, "first_order": args.first_order, "paper": args.paper, "observation_version": 2}, path)
    report = {"synthetic_bandwidth": True, "profiles": profiles, "training": log}
    path.with_suffix(".training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def evaluate_meta(args):
    import torch
    from .catalog import load_catalogs
    from .meta import FiLMPolicy, rollout, adapt
    from .streaming import RealEnv, REAL_SCALING
    from .streaming import StreamingEnv, BandwidthTrace, QoEConfig
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    catalogs = load_catalogs(args.catalogs)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("observation_version") != 2:
        raise ValueError("Observation layout changed in 0.2.0; retrain the policy with train-meta")
    scaling = checkpoint.get("observation_scaling")
    if scaling is not None and scaling != REAL_SCALING:
        raise ValueError("Unrecognized observation scaling. Retrain legacy policies with version 0.2.0.")
    if args.adapt_steps < 0:
        raise ValueError("Negative adaptation step count")
    policy = FiLMPolicy(checkpoint["levels"], checkpoint["hidden"])
    policy.load_state_dict(checkpoint["state_dict"])
    trace = BandwidthTrace.from_csv(args.trace, repeat=args.repeat_trace)
    if any(c.levels != policy.levels for c in catalogs):
        raise ValueError("Policy and catalogs use different level counts")
    paper = checkpoint["paper"]
    def environment(network):
        env_type = RealEnv if scaling is not None else StreamingEnv
        return env_type(catalogs, network, allowed_modes=checkpoint.get("allowed_modes"),
                        config=QoEConfig(normalization="paper" if paper else "normalized"),
                        buffer_model="paper" if paper else "physical")
    parameters = dict(policy.named_parameters())
    if args.adapt_steps:
        if not args.support_trace:
            raise ValueError("Adaptation needs a separate --support-trace distinct from the evaluation trace")
        support = BandwidthTrace.from_csv(args.support_trace, repeat=args.repeat_trace)
        if np.isclose(support.interval, trace.interval) and np.array_equal(support.mbps, trace.mbps):
            raise ValueError("Identical support and evaluation trace")
        parameters = adapt(policy, lambda _: environment(support), args.adapt_steps,
                           inner_lr=checkpoint.get("inner_lr", 0.001), first_order=True)
    rows = [row[3] for row in rollout(policy, parameters, environment(trace), deterministic=True)]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"mean_qoe": float(np.mean([r["qoe"] for r in rows])), "mean_reward": float(np.mean([r["reward"] for r in rows])), "gofs": len(rows)}))


def fetch(args):
    """Fetch one manifest-listed GoF, check hashes and decode real payloads."""
    from .codec import unpack_reconstructed, unpack_field_tile
    from .pipeline import compose
    from .render import render, Camera
    from PIL import Image
    base = args.url.rstrip("/")+"/"
    with urllib.request.urlopen(base+"manifest.json", timeout=30) as response:
        manifest = json.load(response)
    if manifest.get("codec") != "hash_grid_tile_npz" or not 0 <= args.gof < len(manifest["gofs"]):
        raise ValueError("Unknown codec or GoF")
    gof = manifest["gofs"][args.gof]
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    parts, received, tile_order = [], set(), []
    choices = ([int(x) for x in args.actions.split(",")] if args.actions else
               [args.level-1+5*(args.mode == "encoded")]*gof["tiles"])
    if len(choices) != gof["tiles"] or any(x < 0 or x >= 10 for x in choices):
        raise ValueError("Need one action in 0..9 per tile")
    for entry in gof["payloads"]:
        tile = entry["tile"]
        if not 0 <= tile < len(choices):
            raise ValueError("Invalid manifest tile")
        action = choices[tile]
        mode = "encoded" if action >= 5 else "reconstructed"
        if entry["mode"] != mode or entry["level"] != action%5+1:
            continue
        relative = urllib.parse.urlsplit(entry["path"])
        if relative.scheme or relative.netloc or ".." in Path(relative.path).parts or relative.path.startswith(("/", "\\")):
            raise ValueError("Manifest payload must be a relative local path")
        with urllib.request.urlopen(urllib.parse.urljoin(base, entry["path"]), timeout=30) as response:
            payload = response.read()
        if len(payload) != entry["bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError("Payload checksum/size mismatch")
        frames = unpack_field_tile(payload) if mode == "encoded" else unpack_reconstructed(payload)
        if tile in received or len(frames) != gof["frames"]:
            raise ValueError("Duplicate tile or incorrect frame count")
        received.add(tile)
        tile_order.append(tile)
        parts.append(frames)
    if len(parts) != gof["tiles"]:
        raise ValueError("Missing tile variants")
    ordered = [part for _, part in sorted(zip(tile_order, parts))]
    for f in range(gof["frames"]):
        scene = compose([part[f] for part in ordered], [a%5 for a in choices], gof["layout"], manifest["smoothing"])
        if f == 0:
            image = render(scene, Camera(**manifest.get("camera", {})))
        scene.save(destination/f"frame_{f:03d}.npz")
    Image.fromarray((image*255).astype(np.uint8)).save(destination/"preview.png")
    print(json.dumps({"frames_decoded": gof["frames"], "tiles": len(parts)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    encode = sub.add_parser("encode", help="Encode a directory of aligned Gaussian frames")
    encode.add_argument("--sequence", required=True, help="Directory of frame_*.npz files with stable Gaussian IDs")
    encode.add_argument("--output", default="runs/video")
    encode.add_argument("--frames", type=int, default=30, help="Frames per GoF")
    encode.add_argument("--steps", type=int, default=12)
    encode.add_argument("--seed", type=int, default=7)
    encode.add_argument("--saliency-checkpoint", help="Trained saliency model. Omit for equal cell priority.")
    encode.add_argument("--no-smoothing", action="store_true")
    encode.add_argument("--grid", nargs=3, type=int, default=(6, 1, 1))
    encode.add_argument("--tiles", type=int, default=3)
    sal = sub.add_parser("train-saliency")
    sal.add_argument("--data", required=True)
    sal.add_argument("--output", default="runs/saliency.pt")
    sal.add_argument("--steps", type=int, default=100)
    sal.add_argument("--channels", type=int, default=32)
    sal.add_argument("--batch-size", type=int, default=8)
    sal.add_argument("--lr", type=float, default=0.001)
    meta = sub.add_parser("train-meta")
    meta.add_argument("--catalogs", required=True)
    meta.add_argument("--output", default="runs/meta.pt")
    meta.add_argument("--iterations", type=int, default=10)
    meta.add_argument("--inner-steps", type=int, default=1)
    meta.add_argument("--hidden", type=int, default=64)
    meta.add_argument("--paper", action="store_true", help=argparse.SUPPRESS)
    meta.add_argument("--raw-qoe", dest="paper", action="store_true",
                      help="Use unnormalized quality scores and the GoF-adjusted stall threshold")
    meta.add_argument("--first-order", action="store_true")
    for command in (sal, meta):
        command.add_argument("--seed", type=int, default=7)
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--device", default="cpu")
    evaluate = sub.add_parser("evaluate-meta")
    evaluate.add_argument("--catalogs", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--trace", required=True)
    evaluate.add_argument("--output", default="runs/evaluation.json")
    evaluate.add_argument("--support-trace", help="Separate adaptation bandwidth CSV")
    evaluate.add_argument("--adapt-steps", type=int, default=0)
    evaluate.add_argument("--repeat-trace", action="store_true")
    evaluate.add_argument("--seed", type=int, default=7)
    serve = sub.add_parser("serve")
    serve.add_argument("--directory", required=True)
    serve.add_argument("--port", type=int, default=8765)
    download = sub.add_parser("fetch")
    download.add_argument("--url", default="http://127.0.0.1:8765")
    download.add_argument("--gof", type=int, default=0)
    download.add_argument("--level", type=int, choices=range(1, 6), default=3)
    download.add_argument("--mode", choices=["encoded", "reconstructed"], default="encoded")
    download.add_argument("--actions", help="Comma-separated actions 0..9 in tile order; overrides --mode/--level")
    download.add_argument("--output", default="runs/client")
    args = parser.parse_args()
    if args.command == "encode":
        from .pipeline import encode_sequence
        try:
            result = encode_sequence(args)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
    elif args.command == "train-saliency":
        train_saliency(args)
    elif args.command == "train-meta":
        train_meta(args)
    elif args.command == "evaluate-meta":
        evaluate_meta(args)
    elif args.command == "serve":
        directory = str(Path(args.directory).resolve(strict=True))
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Serving {directory} at http://127.0.0.1:{args.port}", flush=True)
            server.serve_forever()
    elif args.command == "fetch":
        fetch(args)


if __name__ == "__main__":
    main()
