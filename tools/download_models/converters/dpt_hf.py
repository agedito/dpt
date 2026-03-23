from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .base import BaseConverter, LogFn, ParamDef

_MODEL_DESCRIPTIONS: dict[str, str] = {
    "Intel/dpt-large":            "ViT-Large backbone · 384×384",
    "Intel/dpt-hybrid-midas":     "ViT-Hybrid + MiDaS head · 384×384",
    "Intel/dpt-beit-large-512":   "BEiT-Large backbone · 512×512",
    "Intel/dpt-beit-large-384":   "BEiT-Large backbone · 384×384",
    "Intel/dpt-beit-base-384":    "BEiT-Base backbone · 384×384",
    "Intel/dpt-swinv2-base-384":  "SwinV2-Base backbone · 384×384",
    "Intel/dpt-swinv2-tiny-256":  "SwinV2-Tiny backbone · 256×256",
    "Intel/dpt-swinv2-large-384": "SwinV2-Large backbone · 384×384",
}


class DPTHuggingFaceConverter(BaseConverter):
    id = "dpt_hf"
    name = "DPT (HuggingFace)"
    description = (
        "Export Intel DPT depth models from HuggingFace Hub to ONNX. "
        "Downloads automatically on first use. No local .pt file needed."
    )
    params = [
        ParamDef("model_id",    "string", "HuggingFace model ID", "Intel/dpt-large", required=True,
                 description="HuggingFace repo ID, e.g. Intel/dpt-large or Intel/dpt-hybrid-midas"),
        ParamDef("output_name", "string", "Output filename",       "dpt_large.onnx", required=True,
                 description="Name for the output .onnx file (saved in /models)"),
        ParamDef("opset",       "int",    "ONNX opset",            17),
        ParamDef("simplify",    "bool",   "Simplify (onnxsim)",    True),
    ]

    def convert(self, params: dict, log: LogFn) -> list[str]:
        from transformers import DPTForDepthEstimation, DPTImageProcessor

        model_id    = params["model_id"]
        output      = Path("/models") / params["output_name"]
        opset       = int(params["opset"])
        do_sim      = bool(params["simplify"])

        log(f"Downloading / loading {model_id} from HuggingFace ...")
        processor = DPTImageProcessor.from_pretrained(model_id)
        model     = DPTForDepthEstimation.from_pretrained(model_id)
        model.eval()
        log("Model loaded OK.")

        dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        inputs     = processor(images=dummy_rgb, return_tensors="pt")
        px         = inputs["pixel_values"]

        log(f"Exporting to {output.name} (opset {opset}, input {tuple(px.shape)}) ...")
        with torch.no_grad():
            torch.onnx.export(
                model,
                {"pixel_values": px},
                str(output),
                opset_version=opset,
                input_names=["pixel_values"],
                output_names=["predicted_depth"],
                dynamic_axes={
                    "pixel_values":     {0: "batch", 2: "height", 3: "width"},
                    "predicted_depth":  {0: "batch", 1: "height", 2: "width"},
                },
            )
        log("Export done.")

        if do_sim:
            self.simplify(str(output), log)

        self.verify(str(output), {"pixel_values": px.numpy()}, log)

        import json
        h, w = px.shape[2], px.shape[3]
        sidecar = output.with_suffix(".json")
        sidecar.write_text(json.dumps({
            "model_id":    model_id,
            "description": _MODEL_DESCRIPTIONS.get(model_id, ""),
            "input_size":  [h, w],
        }))
        log(f"OK  saved to /models/{output.name}")
        return [str(output)]
