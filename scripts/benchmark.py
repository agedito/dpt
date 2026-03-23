"""
Benchmark DPT models — lib mode (direct) and endpoint mode (HTTP).

Lib mode:      runs inside the container, imports DPTDepthEstimator directly.
Endpoint mode: calls the running service via HTTP — runs from anywhere.

Usage
-----
    # Inside container — lib only:
    python scripts/benchmark.py --mode lib --models-dir /models

    # From host — endpoint only (service must be running):
    python scripts/benchmark.py --mode endpoint --host http://localhost:9003

    # Both (inside container):
    python scripts/benchmark.py --mode both --host http://localhost:8000

Options
-------
    --mode        lib | endpoint | both  (default: both)
    --models-dir  path to models dir     (default: /models)
    --host        service base URL       (default: http://localhost:8000)
    --runs        inference runs         (default: 10)
    --warmup      warmup runs            (default: 2)
    --image       path to test image     (default: dummy 640x480)
    --device      auto | cpu | cuda      (default: auto)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np


# ── Table helpers ──────────────────────────────────────────────────────────────

def _header(title: str) -> None:
    print(f"\n{'━' * 72}")
    print(f"  {title}")
    print('━' * 72)


def _col_header() -> None:
    print(f"  {'model':<32} {'load':>6}  {'mean':>9}  {'min':>9}  {'max':>9}  {'fps':>7}")
    print(f"  {'-'*32} {'-'*6}  {'-'*9}  {'-'*9}  {'-'*9}  {'-'*7}")


def _row(name: str, load_s: float | None, mean_ms: float, min_ms: float, max_ms: float, fps: float) -> None:
    load = f"{load_s:.1f}s" if load_s is not None else "    —"
    print(f"  {name:<32} {load:>6}  {mean_ms:>8.1f}ms  {min_ms:>8.1f}ms  {max_ms:>8.1f}ms  {fps:>6.1f}")


def _bench_stats(times_ms: list[float]) -> tuple[float, float, float, float]:
    mean = sum(times_ms) / len(times_ms)
    return mean, min(times_ms), max(times_ms), 1000.0 / mean


# ── Image helpers ──────────────────────────────────────────────────────────────

def load_image(path: str | None) -> np.ndarray:
    if path:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return img
    return np.zeros((480, 640, 3), dtype=np.uint8)


def encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return buf.tobytes()


# ── HTTP helpers ───────────────────────────────────────────────────────────────

def _multipart(data: bytes) -> tuple[bytes, str]:
    boundary = "DPTBenchBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="frame.jpg"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def http_get(url: str) -> object:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def http_post_json(url: str, payload: dict) -> object:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def http_post_multipart(url: str, image_bytes: bytes) -> object:
    body, ct = _multipart(image_bytes)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def http_post_empty(url: str) -> None:
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=30):
        pass


# ── Lib benchmark ──────────────────────────────────────────────────────────────

def bench_lib(models_dir: Path, image: np.ndarray, runs: int, warmup: int, device: str) -> None:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    try:
        from lib import DPTDepthEstimator
        from lib.config import DepthEstimatorConfig
    except ImportError as e:
        print(f"\n  ERROR: cannot import lib — {e}")
        print("  Run this script inside the container (docker exec).")
        return

    _header(f"LIB  |  {image.shape[1]}×{image.shape[0]}  |  runs={runs}  warmup={warmup}  device={device}")
    _col_header()

    for onnx_path in sorted(models_dir.glob("*.onnx")):
        model_id = "Intel/dpt-large"
        sidecar = onnx_path.with_suffix(".json")
        if sidecar.exists():
            try:
                model_id = json.loads(sidecar.read_text()).get("model_id", model_id)
            except Exception:
                pass

        config = DepthEstimatorConfig(model_id=model_id, onnx_path=str(onnx_path), device=device)

        t0 = time.perf_counter()
        try:
            est = DPTDepthEstimator(config)
            est.warmup()
            for _ in range(warmup):
                est.estimate(image)
        except Exception as e:
            print(f"  {onnx_path.name:<32}  ERROR: {e}")
            continue
        load_s = time.perf_counter() - t0

        times: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            est.estimate(image)
            times.append((time.perf_counter() - t0) * 1000)

        _row(onnx_path.name, load_s, *_bench_stats(times))


# ── Endpoint benchmark ─────────────────────────────────────────────────────────

def bench_endpoint(host: str, image_bytes: bytes, runs: int, warmup: int) -> None:
    _header(f"ENDPOINT  |  {host}  |  runs={runs}  warmup={warmup}")

    try:
        models = http_get(f"{host}/models")
    except Exception as e:
        print(f"\n  ERROR: cannot reach {host}/models — {e}")
        return

    if not models:
        print("  No models found at /models.")
        return

    _col_header()

    for m in models:
        name     = m["name"]
        model_id = m.get("model_id")

        payload = {"onnx_path": name}
        if model_id:
            payload["model_id"] = model_id

        t0 = time.perf_counter()
        try:
            http_post_json(f"{host}/model/load", payload)
        except Exception as e:
            print(f"  {name:<32}  ERROR loading: {e}")
            continue
        load_s = time.perf_counter() - t0

        for _ in range(warmup):
            try:
                http_post_multipart(f"{host}/depth/raw", image_bytes)
            except Exception:
                pass

        times: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            try:
                http_post_multipart(f"{host}/depth/raw", image_bytes)
                times.append((time.perf_counter() - t0) * 1000)
            except Exception as e:
                print(f"  {name:<32}  ERROR: {e}")
                break

        if times:
            _row(name, load_s, *_bench_stats(times))

        try:
            http_post_empty(f"{host}/model/unload")
        except Exception:
            pass


# ── Batch lib benchmark ────────────────────────────────────────────────────────

BATCH_SIZES = [1, 2, 4, 8]


def bench_batch_lib(models_dir: Path, image: np.ndarray, runs: int, warmup: int, device: str) -> None:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    try:
        from lib import DPTDepthEstimator
        from lib.config import DepthEstimatorConfig
    except ImportError as e:
        print(f"\n  ERROR: cannot import lib — {e}")
        return

    _header(f"BATCH LIB  |  {image.shape[1]}×{image.shape[0]}  |  runs={runs}  device={device}")
    print(f"  {'model':<32} {'batch':>5}  {'mean/img':>9}  {'throughput':>10}")
    print(f"  {'-'*32} {'-'*5}  {'-'*9}  {'-'*10}")

    for onnx_path in sorted(models_dir.glob("*.onnx")):
        model_id = "Intel/dpt-large"
        sidecar = onnx_path.with_suffix(".json")
        if sidecar.exists():
            try:
                model_id = json.loads(sidecar.read_text()).get("model_id", model_id)
            except Exception:
                pass

        config = DepthEstimatorConfig(model_id=model_id, onnx_path=str(onnx_path), device=device)
        try:
            est = DPTDepthEstimator(config)
            est.warmup()
        except Exception as e:
            print(f"  {onnx_path.name:<32}  ERROR loading: {e}")
            continue

        for bs in BATCH_SIZES:
            batch = [image] * bs
            for _ in range(warmup):
                try:
                    est.estimate_batch(batch)
                except Exception:
                    break

            times: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                try:
                    est.estimate_batch(batch)
                    times.append((time.perf_counter() - t0) * 1000)
                except Exception as e:
                    print(f"  {onnx_path.name:<32} bs={bs}  ERROR: {e}")
                    break

            if times:
                mean_total = sum(times) / len(times)
                mean_per_img = mean_total / bs
                throughput = 1000.0 / mean_per_img
                print(f"  {onnx_path.name:<32} {bs:>5}  {mean_per_img:>8.1f}ms  {throughput:>9.1f} fps")


# ── Batch endpoint benchmark ───────────────────────────────────────────────────

def _multipart_batch(image_bytes: bytes, n: int) -> tuple[bytes, str]:
    boundary = "DPTBatchBenchBoundary"
    parts = b""
    for i in range(n):
        parts += (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="frame_{i:04d}.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode() + image_bytes + b"\r\n"
    parts += f"--{boundary}--\r\n".encode()
    return parts, f"multipart/form-data; boundary={boundary}"


def bench_batch_endpoint(host: str, image_bytes: bytes, runs: int, warmup: int) -> None:
    _header(f"BATCH ENDPOINT  |  {host}  |  runs={runs}  warmup={warmup}")
    print(f"  {'model':<32} {'batch':>5}  {'mean/img':>9}  {'throughput':>10}")
    print(f"  {'-'*32} {'-'*5}  {'-'*9}  {'-'*10}")

    try:
        models = http_get(f"{host}/models")
    except Exception as e:
        print(f"\n  ERROR: cannot reach {host}/models — {e}")
        return

    for m in models:
        name     = m["name"]
        model_id = m.get("model_id")
        payload  = {"onnx_path": name}
        if model_id:
            payload["model_id"] = model_id

        try:
            http_post_json(f"{host}/model/load", payload)
        except Exception as e:
            print(f"  {name:<32}  ERROR loading: {e}")
            continue

        for bs in BATCH_SIZES:
            body, ct = _multipart_batch(image_bytes, bs)
            url = f"{host}/depth/batch/raw?batch_size={bs}"

            for _ in range(warmup):
                try:
                    req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
                    with urllib.request.urlopen(req, timeout=120):
                        pass
                except Exception:
                    pass

            times: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                try:
                    req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
                    with urllib.request.urlopen(req, timeout=120):
                        pass
                    times.append((time.perf_counter() - t0) * 1000)
                except Exception as e:
                    print(f"  {name:<32} bs={bs}  ERROR: {e}")
                    break

            if times:
                mean_total = sum(times) / len(times)
                mean_per_img = mean_total / bs
                throughput = 1000.0 / mean_per_img
                print(f"  {name:<32} {bs:>5}  {mean_per_img:>8.1f}ms  {throughput:>9.1f} fps")

        try:
            http_post_empty(f"{host}/model/unload")
        except Exception:
            pass


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark DPT models")
    ap.add_argument("--mode",       choices=["lib", "endpoint", "batch-lib", "batch-endpoint", "all"], default="both")
    ap.add_argument("--models-dir", default="/models")
    ap.add_argument("--host",       default="http://localhost:8000")
    ap.add_argument("--runs",       type=int, default=10)
    ap.add_argument("--warmup",     type=int, default=2)
    ap.add_argument("--image",      default=None, help="Test image path (default: dummy 640×480)")
    ap.add_argument("--device",     default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    models_dir  = Path(args.models_dir)
    image       = load_image(args.image)
    image_bytes = encode_jpeg(image)

    print(f"\nDPT Benchmark — image {image.shape[1]}×{image.shape[0]} | runs={args.runs} | warmup={args.warmup}")

    mode = args.mode
    if mode in ("lib", "all"):
        bench_lib(models_dir, image, args.runs, args.warmup, args.device)
    if mode in ("endpoint", "all"):
        bench_endpoint(args.host, image_bytes, args.runs, args.warmup)
    if mode in ("batch-lib", "all"):
        bench_batch_lib(models_dir, image, args.runs, args.warmup, args.device)
    if mode in ("batch-endpoint", "all"):
        bench_batch_endpoint(args.host, image_bytes, args.runs, args.warmup)

    print()


if __name__ == "__main__":
    main()
