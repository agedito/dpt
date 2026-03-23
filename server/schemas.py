from pydantic import BaseModel, Field


class DepthRequest(BaseModel):
    image_path: str = Field(..., description="Path to image inside /data")
    save_visualization: bool = Field(default=True)


class BatchDepthRequest(BaseModel):
    folder: str = Field(..., description="Folder path inside /data")
    save_visualization: bool = Field(default=True)
    batch_size: int = Field(default=4, ge=1, le=32)


class DepthResponse(BaseModel):
    image_path: str
    width: int
    height: int
    min_depth: float
    max_depth: float
    mean_depth: float
    visualization_path: str | None = None
    depth_map_path: str | None = None


class BatchDepthResponse(BaseModel):
    frames: list[DepthResponse]
    total: int
    elapsed_s: float


class EvaluateRequest(BaseModel):
    nyu_dir:    str       = Field(default="/data/nyu_test", description="Path to NYU test split (rgb/ + depth/ subdirs)")
    onnx_path:  str | None = Field(default=None, description="ONNX filename (looked up in /models)")
    model_id:   str | None = Field(default=None, description="HuggingFace model id for the processor")
    limit:      int | None = Field(default=None, ge=1, description="Max images to evaluate (None = all 654)")
    sample_idx: int        = Field(default=0, ge=0, description="Index of the image to use for the depth sample visualization")


class SampleRequest(BaseModel):
    nyu_dir:    str       = Field(default="/data/nyu_test")
    onnx_path:  str | None = Field(default=None)
    model_id:   str | None = Field(default=None)
    sample_idx: int        = Field(default=0, ge=0)


class QualityMetrics(BaseModel):
    abs_rel:  float
    rmse:     float
    delta_1:  float
    delta_2:  float
    delta_3:  float
    n_images: int
    elapsed_s: float
    sample_depth_path: str | None = None
