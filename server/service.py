from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import cv2

from lib import DPTDepthEstimator
from schemas import BatchDepthResponse, DepthResponse, QualityMetrics
from settings import settings

log = logging.getLogger(__name__)

_MODELS_DIR = Path("/models")

_estimator: DPTDepthEstimator | None = None


def is_loaded() -> bool:
    return _estimator is not None


def load_model(onnx_path: str | None = None, model_id: str | None = None) -> DPTDepthEstimator:
    global _estimator
    if _estimator is None:
        config = settings.to_estimator_config()
        if onnx_path is not None:
            config.onnx_path = onnx_path
        if model_id is not None:
            config.model_id = model_id

        if not Path(config.onnx_path).exists():
            available = sorted(_MODELS_DIR.glob("*.onnx")) if _MODELS_DIR.exists() else []
            if not available:
                raise FileNotFoundError(
                    f"Configured model not found ({config.onnx_path}) and no .onnx files in {_MODELS_DIR}"
                )
            first = available[0]
            log.warning(
                "Configured model %s not found — falling back to %s", config.onnx_path, first.name
            )
            config.onnx_path = str(first)
            sidecar = first.with_suffix(".json")
            if sidecar.exists():
                try:
                    config.model_id = json.loads(sidecar.read_text()).get("model_id") or config.model_id
                except Exception:
                    pass

        _estimator = DPTDepthEstimator(config)
        _estimator.warmup()
    return _estimator


def unload_model() -> None:
    global _estimator
    _estimator = None
    gc.collect()


def get_estimator() -> DPTDepthEstimator:
    return load_model()


def _resolve_data_path(relative_path: str) -> Path:
    root = Path(settings.data_dir).resolve()
    target = (root / relative_path).resolve()
    if root not in target.parents and target != root:
        raise ValueError("image_path must stay inside /data")
    return target


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _build_response(
    frame: cv2.Mat,
    depth,
    stem: str,
    label: str,
    save_visualization: bool,
    estimator,
) -> DepthResponse:
    import numpy as np

    visual_path: str | None = None
    gray_path: str | None = None
    if save_visualization:
        output_root = Path(settings.output_dir)
        output_root.mkdir(parents=True, exist_ok=True)

        colormap = estimator.depth_to_colormap(depth.depth_map)
        cv2.imwrite(str(output_root / f"{stem}_depth.png"), colormap)
        visual_path = str(output_root / f"{stem}_depth.png")

        normalized = cv2.normalize(depth.depth_map, None, 0, 255, cv2.NORM_MINMAX)
        cv2.imwrite(str(output_root / f"{stem}_depth_gray.png"), normalized.astype(np.uint8))
        gray_path = str(output_root / f"{stem}_depth_gray.png")

    h, w = frame.shape[:2]
    return DepthResponse(
        image_path=label,
        width=w,
        height=h,
        min_depth=depth.min_depth,
        max_depth=depth.max_depth,
        mean_depth=depth.mean_depth,
        visualization_path=visual_path,
        depth_map_path=gray_path,
    )


def _run_estimation(frame: cv2.Mat, stem: str, label: str, save_visualization: bool) -> DepthResponse:
    estimator = get_estimator()
    depth = estimator.estimate(frame)
    return _build_response(frame, depth, stem, label, save_visualization, estimator)


def estimate_depth(image_path: str, save_visualization: bool = True) -> DepthResponse:
    full_path = _resolve_data_path(image_path)
    if not full_path.exists():
        raise FileNotFoundError(f"Not found: {image_path}")
    frame = cv2.imread(str(full_path))
    if frame is None:
        raise ValueError(f"Could not read image: {image_path}")
    return _run_estimation(frame, Path(image_path).stem, image_path, save_visualization)


def estimate_depth_folder(
    folder: str, save_visualization: bool = True, batch_size: int = 4
) -> BatchDepthResponse:
    import time
    folder_path = _resolve_data_path(folder)
    if not folder_path.is_dir():
        raise ValueError(f"Not a directory: {folder}")

    data_root = Path(settings.data_dir).resolve()
    paths = sorted(p for p in folder_path.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    if not paths:
        raise ValueError(f"No images found in: {folder}")

    estimator = get_estimator()
    responses: list[DepthResponse] = []
    t0 = time.perf_counter()

    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        frames, labels, stems = [], [], []
        for p in chunk:
            frame = cv2.imread(str(p))
            if frame is not None:
                frames.append(frame)
                labels.append(str(p.relative_to(data_root)))
                stems.append(p.stem)

        depths = estimator.estimate_batch(frames)
        for frame, depth, stem, label in zip(frames, depths, stems, labels):
            responses.append(_build_response(frame, depth, stem, label, save_visualization, estimator))

    return BatchDepthResponse(
        frames=responses,
        total=len(responses),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def estimate_depth_batch_raw(
    items: list[tuple[bytes, str]], save_visualization: bool = True, batch_size: int = 4
) -> BatchDepthResponse:
    import numpy as np
    import time

    estimator = get_estimator()
    responses: list[DepthResponse] = []
    t0 = time.perf_counter()

    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        frames, stems = [], []
        for data, filename in chunk:
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
                stems.append(Path(filename).stem or f"upload_{i}")

        depths = estimator.estimate_batch(frames)
        for frame, depth, stem in zip(frames, depths, stems):
            responses.append(_build_response(frame, depth, stem, stem, save_visualization, estimator))

    return BatchDepthResponse(
        frames=responses,
        total=len(responses),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def evaluate_quality(
    nyu_dir: str,
    onnx_path: str | None = None,
    model_id: str | None = None,
    limit: int | None = None,
    sample_idx: int = 0,
) -> QualityMetrics:
    import time
    import numpy as np
    from lib.evaluator import compute_metrics

    rgb_dir   = Path(nyu_dir) / "rgb"
    depth_dir = Path(nyu_dir) / "depth"
    if not rgb_dir.exists() or not depth_dir.exists():
        raise FileNotFoundError(
            f"NYU test split not found in {nyu_dir}. "
            "Run the nyu-dataset tool (tools/nyu_depth_dataset) to prepare it."
        )

    all_rgb_paths = sorted(rgb_dir.glob("*.png"))
    if not all_rgb_paths:
        raise ValueError(f"No PNG files in {rgb_dir}")
    rgb_paths = all_rgb_paths[:limit] if limit else all_rgb_paths

    target_path = Path(onnx_path) if onnx_path else Path(settings.to_estimator_config().onnx_path)
    if _estimator is not None and Path(_estimator._config.onnx_path) != target_path:
        unload_model()
    estimator = load_model(onnx_path, model_id)

    all_metrics: list[dict] = []
    t0 = time.perf_counter()
    for rgb_path in rgb_paths:
        depth_path = depth_dir / (rgb_path.stem + ".npy")
        if not depth_path.exists():
            continue
        frame = cv2.imread(str(rgb_path))
        if frame is None:
            continue
        gt_depth = np.load(str(depth_path))   # (H, W) float32 metres
        result   = estimator.estimate(frame)
        m = compute_metrics(result.depth_map, gt_depth)
        if m:
            all_metrics.append(m)

    if not all_metrics:
        raise ValueError("No valid image/depth pairs processed")

    # Save grayscale depth (rotated 90° CW) for the requested sample image
    sample_depth_path: str | None = None
    sample_rgb = all_rgb_paths[min(sample_idx, len(all_rgb_paths) - 1)]
    sample_frame = cv2.imread(str(sample_rgb))
    if sample_frame is not None:
        output_root = Path(settings.output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        stem_name = Path(onnx_path or "model").stem
        save_path = output_root / f"nyu_sample_{stem_name}.png"
        result_s = estimator.estimate(sample_frame)
        gray = cv2.normalize(result_s.depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(str(save_path), cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE))
        sample_depth_path = str(save_path)

    n = len(all_metrics)
    return QualityMetrics(
        abs_rel  = round(sum(m["abs_rel"] for m in all_metrics) / n, 4),
        rmse     = round(sum(m["rmse"]    for m in all_metrics) / n, 4),
        delta_1  = round(sum(m["delta_1"] for m in all_metrics) / n, 4),
        delta_2  = round(sum(m["delta_2"] for m in all_metrics) / n, 4),
        delta_3  = round(sum(m["delta_3"] for m in all_metrics) / n, 4),
        n_images = n,
        elapsed_s = round(time.perf_counter() - t0, 2),
        sample_depth_path = sample_depth_path,
    )


def generate_sample(
    nyu_dir: str,
    onnx_path: str | None = None,
    model_id: str | None = None,
    sample_idx: int = 0,
) -> str | None:
    import numpy as np
    rgb_dir = Path(nyu_dir) / "rgb"
    rgb_paths = sorted(rgb_dir.glob("*.png"))
    if not rgb_paths:
        raise ValueError(f"No PNG files in {rgb_dir}")
    unload_model()
    estimator = load_model(onnx_path, model_id)
    sample_rgb = rgb_paths[min(sample_idx, len(rgb_paths) - 1)]
    frame = cv2.imread(str(sample_rgb))
    if frame is None:
        return None
    result = estimator.estimate(frame)
    output_root = Path(settings.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    stem = Path(onnx_path or "model").stem
    save_path = output_root / f"nyu_sample_{stem}.png"
    gray = cv2.normalize(result.depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(str(save_path), cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE))
    return str(save_path)


def estimate_depth_raw(data: bytes, filename: str, save_visualization: bool = True) -> DepthResponse:
    import numpy as np
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    stem = Path(filename).stem or "upload"
    return _run_estimation(frame, stem, filename, save_visualization)
