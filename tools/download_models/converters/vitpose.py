from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .base import BaseConverter, LogFn, ParamDef


class VitPoseConverter(BaseConverter):
    id = "vitpose"
    name = "VitPose + DETR"
    description = (
        "Export VitPose (pose estimation) and DETR (person detection) from HuggingFace to ONNX. "
        "Both models are downloaded automatically. Produces two .onnx files."
    )
    params = [
        ParamDef("vitpose_model_id",  "string", "VitPose model ID",
                 "usyd-community/vitpose-base-simple", required=True,
                 description="HuggingFace model ID for VitPose"),
        ParamDef("detr_model_id",     "string", "DETR model ID",
                 "facebook/detr-resnet-50", required=True,
                 description="HuggingFace model ID for person detector"),
        ParamDef("vitpose_out",       "string", "VitPose output filename",
                 "vitpose_base_simple.onnx", required=True),
        ParamDef("detr_out",          "string", "DETR output filename",
                 "detr_resnet50.onnx", required=True),
        ParamDef("skip_vitpose",      "bool",   "Skip VitPose export",  False),
        ParamDef("skip_detr",         "bool",   "Skip DETR export",     False),
        ParamDef("opset",             "int",    "ONNX opset",           17),
        ParamDef("simplify",          "bool",   "Simplify (onnxsim)",   True),
    ]

    def convert(self, params: dict, log: LogFn) -> list[str]:
        opset    = int(params["opset"])
        do_sim   = bool(params["simplify"])
        outputs  = []

        if not params.get("skip_detr"):
            path = self._export_detr(
                params["detr_model_id"],
                Path("/models") / params["detr_out"],
                opset, do_sim, log,
            )
            outputs.append(path)

        if not params.get("skip_vitpose"):
            path = self._export_vitpose(
                params["vitpose_model_id"],
                params["detr_model_id"],
                Path("/models") / params["vitpose_out"],
                opset, do_sim, log,
            )
            outputs.append(path)

        return outputs

    def _export_detr(self, model_id: str, output: Path, opset: int, do_sim: bool, log: LogFn) -> str:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        log(f"[DETR] Loading {model_id} ...")
        processor = AutoImageProcessor.from_pretrained(model_id)
        model     = AutoModelForObjectDetection.from_pretrained(model_id)
        model.eval()

        dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        inputs    = processor(images=[Image.fromarray(dummy_rgb)], return_tensors="pt")
        px        = inputs["pixel_values"]

        log(f"[DETR] Exporting to {output.name} (opset {opset}) ...")
        with torch.no_grad():
            torch.onnx.export(
                model, {"pixel_values": px}, str(output),
                opset_version=opset,
                input_names=["pixel_values"],
                output_names=["logits", "pred_boxes"],
                dynamic_axes={
                    "pixel_values": {0: "batch"},
                    "logits":       {0: "batch"},
                    "pred_boxes":   {0: "batch"},
                },
            )
        log("[DETR] Export done.")
        if do_sim:
            self.simplify(str(output), log)
        self.verify(str(output), {"pixel_values": px.numpy()}, log)
        log(f"[DETR] OK  saved to /models/{output.name}")
        return str(output)

    def _export_vitpose(
        self,
        vitpose_id: str,
        detr_id: str,
        output: Path,
        opset: int,
        do_sim: bool,
        log: LogFn,
    ) -> str:
        from transformers import (
            AutoImageProcessor, AutoModelForObjectDetection,
            AutoProcessor, VitPoseForPoseEstimation,
        )

        log(f"[VitPose] Loading {vitpose_id} ...")
        pose_processor = AutoProcessor.from_pretrained(vitpose_id)
        pose_model     = VitPoseForPoseEstimation.from_pretrained(vitpose_id)
        pose_model.eval()

        # Build dummy boxes from DETR for a representative processor call
        log("[VitPose] Building dummy input ...")
        dummy_rgb  = np.zeros((480, 640, 3), dtype=np.uint8)
        pil_img    = Image.fromarray(dummy_rgb)
        dummy_boxes = [[[0.0, 0.0, 640.0, 480.0]]]

        pose_inputs   = pose_processor(images=[pil_img], boxes=dummy_boxes, return_tensors="pt")
        px            = pose_inputs["pixel_values"]
        dataset_index = pose_inputs.get("dataset_index", torch.zeros(1, dtype=torch.long))

        log(f"[VitPose] Exporting to {output.name} (opset {opset}, input {tuple(px.shape)}) ...")
        with torch.no_grad():
            torch.onnx.export(
                pose_model,
                {"pixel_values": px, "dataset_index": dataset_index},
                str(output),
                opset_version=opset,
                input_names=["pixel_values", "dataset_index"],
                output_names=["heatmaps"],
                dynamic_axes={
                    "pixel_values":  {0: "batch"},
                    "dataset_index": {0: "batch"},
                    "heatmaps":      {0: "batch"},
                },
            )
        log("[VitPose] Export done.")
        if do_sim:
            self.simplify(str(output), log)
        self.verify(str(output), {
            "pixel_values":  px.numpy(),
            "dataset_index": dataset_index.numpy(),
        }, log)
        log(f"[VitPose] OK  saved to /models/{output.name}")
        return str(output)
