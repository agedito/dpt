from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from .base import BaseConverter, LogFn, ParamDef

_MIDAS_REPO = "/opt/MiDaS"


class MiDaSConverter(BaseConverter):
    id = "midas"
    name = "MiDaS Depth"
    description = (
        "Export MiDaS DPT depth estimation models (.pt) to ONNX. "
        "Supports DPT_Hybrid (384 px), DPT_Large (384 px) and MiDaS_small (256 px)."
    )
    params = [
        ParamDef("weights_path", "file",   "Weights file (.pt)",  "",          required=True,
                 description="Select the .pt weights file from /models"),
        ParamDef("output_name",  "string", "Output filename",      "depth.onnx", required=True,
                 description="Name for the output .onnx file (saved in /models)"),
        ParamDef("model_variant","select", "Model variant",        "DPT_Hybrid",
                 options=["DPT_Hybrid", "DPT_Large", "MiDaS_small"],
                 description="Must match the architecture of the selected weights"),
        ParamDef("input_size",   "int",    "Input size (px)",      384,
                 description="384 for DPT_Hybrid/Large, 256 for MiDaS_small"),
        ParamDef("opset",        "int",    "ONNX opset",           17),
        ParamDef("simplify",     "bool",   "Simplify (onnxsim)",   True),
    ]

    def convert(self, params: dict, log: LogFn) -> list[str]:
        weights = Path("/models") / params["weights_path"]
        output  = Path("/models") / params["output_name"]
        variant = params["model_variant"]
        size    = int(params["input_size"])
        opset   = int(params["opset"])
        do_sim  = bool(params["simplify"])

        if not weights.exists():
            raise FileNotFoundError(f"Weights not found: {weights}")

        self._patch_midas(log)

        log(f"Loading {variant} from {weights.name} ...")
        model = torch.hub.load(_MIDAS_REPO, variant, source="local", pretrained=False)
        ckpt = torch.load(str(weights), map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        model.load_state_dict(ckpt, strict=False)
        model.eval()

        dummy = torch.randn(1, 3, size, size)
        log(f"Exporting to {output.name} (opset {opset}, input {size}x{size}) ...")
        with torch.no_grad():
            torch.onnx.export(
                model, dummy, str(output),
                opset_version=opset,
                input_names=["input"],
                output_names=["depth"],
                dynamic_axes={"input": {0: "batch"}, "depth": {0: "batch"}},
            )
        log("Export done.")

        if do_sim:
            self.simplify(str(output), log)

        self.verify(str(output), {"input": dummy.numpy()}, log)
        log(f"OK  saved to /models/{output.name}")
        return [str(output)]

    @staticmethod
    def _patch_midas(log: LogFn) -> None:
        utils = Path(_MIDAS_REPO) / "midas" / "backbones" / "utils.py"
        text = utils.read_text(encoding="utf-8")
        patched = re.sub(
            r"(b, c, h, w = x\.shape)(?!; h, w)",
            r"\1; h, w = int(h), int(w)",
            text,
        )
        if patched != text:
            utils.write_text(patched, encoding="utf-8")
            log("Patched MiDaS utils.py for ONNX tracing (int cast on h,w).")
