"""
Export Intel DPT depth model (HuggingFace) to ONNX.

Usage
-----
    python scripts/export_onnx.py \
        --model-id  Intel/dpt-large \
        --output    /models/dpt_large.onnx \
        [--opset 17] [--no-simplify]

The script downloads the model from HuggingFace on first run.
Requires: torch, transformers, onnx, onnxsim, onnxruntime
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort
from transformers import DPTForDepthEstimation, DPTImageProcessor


def log(msg: str) -> None:
    print(msg, flush=True)


def export(model_id: str, output: Path, opset: int) -> tuple:
    """Returns (processor, pixel_values_np) for reuse in verify and sidecar."""
    log(f"Loading {model_id} from HuggingFace ...")
    processor = DPTImageProcessor.from_pretrained(model_id)
    model = DPTForDepthEstimation.from_pretrained(model_id)
    model.eval()
    log("Model loaded OK.")

    # Build a dummy input via the processor (gets correct H/W for the model)
    dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    inputs = processor(images=dummy_rgb, return_tensors="pt")
    px = inputs["pixel_values"]           # [1, 3, H, W]
    log(f"Dummy input shape: {tuple(px.shape)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"Exporting to {output} (opset {opset}) ...")
    with torch.no_grad():
        torch.onnx.export(
            model,
            {"pixel_values": px},
            str(output),
            opset_version=opset,
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            dynamic_axes={
                "pixel_values":    {0: "batch", 2: "height", 3: "width"},
                "predicted_depth": {0: "batch", 1: "height", 2: "width"},
            },
        )
    log("Export done.")

    size_mb = output.stat().st_size / 1024 / 1024
    log(f"File size: {size_mb:.1f} MB")

    return processor, px.numpy()


def simplify(output: Path) -> None:
    try:
        import onnxsim
        log("Simplifying with onnxsim ...")
        m = onnx.load(str(output))
        m_sim, ok = onnxsim.simplify(m)
        if ok:
            onnx.save(m_sim, str(output))
            log("Simplification OK.")
        else:
            log("Simplification: no changes.")
    except ImportError:
        log("WARNING: onnxsim not installed, skipping.")


def verify(output: Path, feed: dict) -> None:
    log("Verifying with onnxruntime ...")
    sess = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    outs = sess.run(None, feed)
    shapes = [o.shape for o in outs]
    log(f"OK  output shapes: {shapes}")


def write_sidecar(model_id: str, output: Path, px_np: np.ndarray) -> None:
    import json
    h, w = px_np.shape[2], px_np.shape[3]
    sidecar = output.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "model_id":    model_id,
        "description": "",
        "input_size":  [h, w],
    }))
    log(f"Sidecar written: {sidecar.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DPT (HuggingFace) to ONNX")
    parser.add_argument("--model-id",    default="Intel/dpt-large",
                        help="HuggingFace model repo (default: Intel/dpt-large)")
    parser.add_argument("--output",      default="/models/dpt_large.onnx",
                        help="Output .onnx path")
    parser.add_argument("--opset",       type=int, default=17)
    parser.add_argument("--no-simplify", action="store_true",
                        help="Skip onnxsim simplification")
    args = parser.parse_args()

    output = Path(args.output)

    # ── Export ────────────────────────────────────────────────────────────────
    processor, px_np = export(args.model_id, output, args.opset)

    # ── Simplify ──────────────────────────────────────────────────────────────
    if not args.no_simplify:
        simplify(output)

    # ── Verify ────────────────────────────────────────────────────────────────
    verify(output, {"pixel_values": px_np.astype(np.float32)})

    # ── Sidecar ───────────────────────────────────────────────────────────────
    write_sidecar(args.model_id, output, px_np)

    log(f"\nDone. ONNX model saved to: {output}")


if __name__ == "__main__":
    main()
