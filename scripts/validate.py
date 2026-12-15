"""Validate encoding, bitrate adaptation and HTTP delivery on an input sequence."""
import argparse
from pathlib import Path
import functools
import http.server
import json
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=30, help="Frames per GoF")
    parser.add_argument("--steps", type=int, default=12, help="Training steps per field")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--saliency-checkpoint", type=Path)
    source.add_argument("--saliency-data", type=Path, help="Train the saliency network from paired samples")
    args = parser.parse_args()
    base = ROOT/"runs"
    base.mkdir(exist_ok=True)
    runs = Path(tempfile.mkdtemp(prefix="validation-", dir=base))
    print("Output directory", runs, flush=True)
    video = runs/"video"
    checks = []
    def run(name, arguments):
        start = time.perf_counter()
        result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True)
        (runs/f"validation_{name}.log").write_text(result.stdout+result.stderr, encoding="utf-8")
        checks.append({"name": name, "passed": result.returncode == 0, "seconds": time.perf_counter()-start})
        print(name, "PASS" if result.returncode == 0 else "FAIL", flush=True)
        if result.returncode:
            print(result.stdout, result.stderr)
            raise RuntimeError(name)
    try:
        run("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"])
        encode = ["-m", "adaptive_3dgs", "encode", "--sequence", args.sequence.resolve(),
                  "--frames", str(args.frames), "--steps", str(args.steps), "--output", video]
        if args.saliency_data:
            checkpoint = runs/"saliency.pt"
            run("saliency", ["-m", "adaptive_3dgs", "train-saliency", "--data", args.saliency_data.resolve(),
                             "--output", checkpoint])
            encode.extend(["--saliency-checkpoint", checkpoint])
        elif args.saliency_checkpoint:
            encode.extend(["--saliency-checkpoint", args.saliency_checkpoint.resolve()])
        run("encode", encode)
        manifest = json.loads((video/"manifest.json").read_text(encoding="utf-8"))
        gofs = manifest["gofs"]
        if sum(g["frames"] for g in gofs) != len(list(args.sequence.glob("frame_*.npz"))):
            raise AssertionError("Encoded frame count differs from the source sequence")
        checks.append({"name": "frame_count", "passed": True, "gofs": len(gofs)})
        run("meta", ["-m", "adaptive_3dgs", "train-meta", "--raw-qoe", "--catalogs", video/"catalogs",
                     "--iterations", "1", "--hidden", "16", "--output", runs/"policy.pt"])
        evaluate = ["-m", "adaptive_3dgs", "evaluate-meta", "--catalogs", video/"catalogs",
                    "--trace", video/"bandwidth.csv", "--repeat-trace", "--checkpoint", runs/"policy.pt"]
        run("evaluate", [*evaluate, "--output", runs/"evaluation.json"])
        from adaptive_3dgs.validation import generate_bandwidth_trace
        support = generate_bandwidth_trace("Std5G", split="validation", duration_seconds=max(2, len(gofs)))
        support.save_csv(runs/"support.csv")
        run("adapt", [*evaluate, "--support-trace", runs/"support.csv", "--adapt-steps", "1",
                      "--output", runs/"adapted.json"])
        for name in ("evaluation", "adapted"):
            rows = json.loads((runs/(name+".json")).read_text(encoding="utf-8"))
            if len(rows) != len(gofs) or any(r["quality_source"] != "rendered_global_ssim" or
                               r["normalization"] != "paper" or r["buffer_model"] != "paper" or
                               abs(r["qoe"]-r["smoothness"]-r["reward"]) > 1e-6 for r in rows):
                raise AssertionError("Unexpected quality source or evaluation protocol")
        checks.append({"name": "raw_qoe_evaluation", "passed": True})
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(video))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            import numpy as np
            gof = gofs[0]
            levels = [(2*i) % 5 for i in range(gof["tiles"])]
            choices = {"encoded": [5+r for r in levels], "reconstructed": levels}
            if len(levels) > 1:
                choices["mixed"] = [r if i % 2 else 5+r for i, r in enumerate(levels)]
            for mode, actions in choices.items():
                run("http_"+mode, ["-m", "adaptive_3dgs", "fetch",
                    "--url", f"http://127.0.0.1:{server.server_port}",
                    "--actions", ",".join(map(str, actions)), "--output", runs/mode])
            for i in range(gof["frames"]):
                name = f"frame_{i:03d}.npz"
                with np.load(runs/"encoded"/name, allow_pickle=False) as expected:
                    for mode in choices:
                        if mode == "encoded":
                            continue
                        with np.load(runs/mode/name, allow_pickle=False) as actual:
                            for key in expected.files:
                                np.testing.assert_allclose(actual[key], expected[key], atol=1e-6)
            checks.append({"name": "http_frame_equivalence", "passed": True,
                           "frames": gof["frames"], "modes": list(choices)})
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
    finally:
        (runs/"validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
