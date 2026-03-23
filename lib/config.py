from dataclasses import dataclass


@dataclass
class DepthEstimatorConfig:
    model_id: str = "Intel/dpt-large"
    onnx_path: str = "/models/dpt_large.onnx"
    device: str = "auto"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import onnxruntime as ort
            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "cuda"
        except Exception:
            pass
        return "cpu"
