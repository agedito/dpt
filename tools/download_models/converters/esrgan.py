from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch

from .base import BaseConverter, LogFn, ParamDef

_MODELS: dict[str, dict] = {
    "general_x4": {
        "url":      "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "filename": "RealESRGAN_x4plus.pth",
        "onnx":     "RealESRGAN_x4plus.onnx",
        "scale": 4, "arch": "rrdb", "num_block": 23,
        "label": "General x4 (RealESRGAN_x4plus)",
    },
    "general_x2": {
        "url":      "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "filename": "RealESRGAN_x2plus.pth",
        "onnx":     "RealESRGAN_x2plus.onnx",
        "scale": 2, "arch": "rrdb", "num_block": 23,
        "label": "General x2 (RealESRGAN_x2plus)",
    },
    "anime_x4": {
        "url":      "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "onnx":     "RealESRGAN_x4plus_anime_6B.onnx",
        "scale": 4, "arch": "rrdb", "num_block": 6,
        "label": "Anime x4 (RealESRGAN_x4plus_anime_6B)",
    },
    "anime_video_x4": {
        "url":      "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        "filename": "realesr-animevideov3.pth",
        "onnx":     "realesr-animevideov3.onnx",
        "scale": 4, "arch": "srvgg", "num_feat": 64, "num_conv": 16,
        "label": "Anime Video x4 (realesr-animevideov3)",
    },
    "general_video_x4": {
        "url":      "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "filename": "realesr-general-x4v3.pth",
        "onnx":     "realesr-general-x4v3.onnx",
        "scale": 4, "arch": "srvgg", "num_feat": 64, "num_conv": 32,
        "label": "General Video x4 (realesr-general-x4v3)",
    },
}


def _build_net(cfg: dict) -> torch.nn.Module:
    if cfg["arch"] == "rrdb":
        from basicsr.archs.rrdbnet_arch import RRDBNet
        return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                       num_block=cfg["num_block"], num_grow_ch=32, scale=cfg["scale"])
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact
    return SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=cfg["num_feat"],
                           num_conv=cfg["num_conv"], upscale=cfg["scale"], act_type="prelu")


class ESRGANConverter(BaseConverter):
    id = "esrgan"
    name = "Real-ESRGAN"
    description = (
        "Export Real-ESRGAN super-resolution models to ONNX. "
        "Downloads weights automatically if not present in /models."
    )
    params = [
        ParamDef("model_name",   "select", "Model variant", "general_x4",
                 options=list(_MODELS.keys()),
                 description="Which Real-ESRGAN model to export"),
        ParamDef("weights_path", "file",   "Weights file (.pth, optional)", "",
                 description="Leave empty to auto-download, or select existing .pth from /models"),
        ParamDef("output_name",  "string", "Output filename", "",
                 description="Leave empty to use default name from model variant"),
        ParamDef("tile_size",    "int",    "Dummy tile size for tracing", 64,
                 description="Small fixed tile used during export — dynamic axes allow any size at runtime"),
        ParamDef("opset",        "int",    "ONNX opset",      17),
        ParamDef("simplify",     "bool",   "Simplify (onnxsim)", True),
    ]

    def convert(self, params: dict, log: LogFn) -> list[str]:
        model_key   = params["model_name"]
        cfg         = _MODELS[model_key]
        tile        = int(params["tile_size"])
        opset       = int(params["opset"])
        do_sim      = bool(params["simplify"])

        # Resolve weights path
        weights_path = params.get("weights_path", "").strip()
        if weights_path:
            pth = Path("/models") / weights_path
        else:
            pth = Path("/models") / cfg["filename"]

        if not pth.exists():
            log(f"Downloading {cfg['label']} ...")
            pth.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(cfg["url"], str(pth))
            log(f"Downloaded to {pth.name}")

        # Resolve output path
        out_name = params.get("output_name", "").strip() or cfg["onnx"]
        output   = Path("/models") / out_name

        log(f"Loading {cfg['arch'].upper()} from {pth.name} ...")
        net = _build_net(cfg)
        loadnet = torch.load(str(pth), map_location="cpu")
        if "params_ema" in loadnet:
            loadnet = loadnet["params_ema"]
        elif "params" in loadnet:
            loadnet = loadnet["params"]
        net.load_state_dict(loadnet, strict=True)
        net.eval()

        dummy = torch.randn(1, 3, tile, tile)
        log(f"Exporting to {output.name} (opset {opset}, tile {tile}x{tile}) ...")
        with torch.no_grad():
            torch.onnx.export(
                net, dummy, str(output),
                opset_version=opset,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input":  {0: "batch", 2: "height",     3: "width"},
                    "output": {0: "batch", 2: "out_height", 3: "out_width"},
                },
            )
        log("Export done.")

        if do_sim:
            self.simplify(str(output), log)

        self.verify(str(output), {"input": dummy.numpy()}, log)
        log(f"OK  saved to /models/{output.name}")
        return [str(output)]
