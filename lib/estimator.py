from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort
from transformers import DPTImageProcessor

from .config import DepthEstimatorConfig


@dataclass
class DepthResult:
    depth_map: np.ndarray

    @property
    def min_depth(self) -> float:
        return float(self.depth_map.min())

    @property
    def max_depth(self) -> float:
        return float(self.depth_map.max())

    @property
    def mean_depth(self) -> float:
        return float(self.depth_map.mean())


class DPTDepthEstimator:
    def __init__(self, config: DepthEstimatorConfig) -> None:
        self._config = config
        self._processor = DPTImageProcessor.from_pretrained(config.model_id)

        providers = (
            ["CPUExecutionProvider"]
            if config.resolved_device() == "cpu"
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # ERROR only — suppresses ORT warnings
        self._session = ort.InferenceSession(config.onnx_path, providers=providers, sess_options=opts)
        self._input_name = self._session.get_inputs()[0].name
        active = self._session.get_providers()
        self._active_device = "cuda" if "CUDAExecutionProvider" in active else "cpu"

    @property
    def device(self) -> str:
        return self._active_device

    def warmup(self) -> None:
        # Use a real-sized input so the CUDA kernel is compiled at the model's native resolution
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        inputs = self._processor(images=dummy, return_tensors="np")
        pixel_values = inputs["pixel_values"].astype(np.float32)
        self._session.run(None, {self._input_name: pixel_values})

    @property
    def model_id(self) -> str:
        return self._config.model_id

    def estimate_batch(self, bgr_images: list[np.ndarray]) -> list[DepthResult]:
        if not bgr_images:
            return []
        orig_sizes = [img.shape[:2] for img in bgr_images]
        rgb_images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in bgr_images]
        inputs = self._processor(images=rgb_images, return_tensors="np")
        pixel_values = inputs["pixel_values"].astype(np.float32)  # [N, 3, H, W]
        outputs = self._session.run(None, {self._input_name: pixel_values})
        predicted_depths = outputs[0]  # [N, H, W]
        results = []
        for i, (orig_h, orig_w) in enumerate(orig_sizes):
            depth_map = cv2.resize(predicted_depths[i], (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            results.append(DepthResult(depth_map=depth_map))
        return results

    def estimate(self, bgr_image: np.ndarray) -> DepthResult:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = bgr_image.shape[:2]

        inputs = self._processor(images=rgb, return_tensors="np")
        pixel_values = inputs["pixel_values"].astype(np.float32)  # [1, 3, H, W]

        outputs = self._session.run(None, {self._input_name: pixel_values})
        predicted_depth = outputs[0]  # [1, H, W] or [H, W]
        if predicted_depth.ndim == 3:
            predicted_depth = predicted_depth[0]

        depth_map = cv2.resize(predicted_depth, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        return DepthResult(depth_map=depth_map)

    @staticmethod
    def depth_to_colormap(depth_map: np.ndarray) -> np.ndarray:
        normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
        uint8_map = normalized.astype(np.uint8)
        return cv2.applyColorMap(uint8_map, cv2.COLORMAP_INFERNO)
