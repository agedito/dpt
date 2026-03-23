from pydantic import ConfigDict
from pydantic_settings import BaseSettings

from lib import DepthEstimatorConfig


class Settings(BaseSettings):
    model_config = ConfigDict(env_prefix="", protected_namespaces=("settings_",))

    model_id: str = "Intel/dpt-large"
    onnx_path: str = "/models/dpt_large.onnx"
    device: str = "auto"
    data_dir: str = "/data"
    output_dir: str = "/output"

    def to_estimator_config(self) -> DepthEstimatorConfig:
        return DepthEstimatorConfig(
            model_id=self.model_id,
            onnx_path=self.onnx_path,
            device=self.device,
        )


settings = Settings()
