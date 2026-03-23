import json
import time
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware

import service
from schemas import BatchDepthRequest, BatchDepthResponse, DepthRequest, DepthResponse, EvaluateRequest, SampleRequest
from settings import settings

_VISUALIZE_HTML   = Path(__file__).parent / "visualize.html"
_BENCHMARK_HTML   = Path(__file__).parent / "benchmark.html"
_DATA_DIR   = Path(settings.data_dir)
_OUTPUT_DIR = Path(settings.output_dir)

_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


class _UploadSizeLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method == "POST":
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > _MAX_UPLOAD_BYTES:
                return Response(status_code=413, content="Upload too large (max 100 MB)")
        return await call_next(request)


app = FastAPI(
    title="DPT Depth Estimation API",
    description="Monocular depth estimation using Dense Prediction Transformer (DPT).",
    version="1.0.0",
)
app.add_middleware(_UploadSizeLimitMiddleware)


@app.get("/visualize", response_class=HTMLResponse, include_in_schema=False)
def visualize():
    return _VISUALIZE_HTML.read_text(encoding="utf-8")


@app.get("/benchmark", response_class=HTMLResponse, include_in_schema=False)
def benchmark():
    return _BENCHMARK_HTML.read_text(encoding="utf-8")


@app.get("/image", include_in_schema=False)
def serve_image(path: str = Query(...)):
    target = (_DATA_DIR / path).resolve()
    if not str(target).startswith(str(_DATA_DIR.resolve())):
        raise HTTPException(400, "Path outside /data")
    if not target.is_file():
        raise HTTPException(404, f"Not found: {path}")
    return FileResponse(target)


@app.get("/data-file", include_in_schema=False)
def serve_data_file(path: str = Query(...), rotate: bool = False):
    import cv2
    target = Path(path).resolve()
    if not str(target).startswith(str(_DATA_DIR.resolve())):
        raise HTTPException(400, "Path outside /data")
    if not target.is_file():
        raise HTTPException(404, f"Not found: {path}")
    if rotate:
        img = cv2.imread(str(target))
        if img is not None:
            rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            _, buf = cv2.imencode(".png", rotated)
            return Response(content=bytes(buf), media_type="image/png")
    return FileResponse(target)


@app.get("/output-image", include_in_schema=False)
def serve_output(path: str = Query(...)):
    target = Path(path).resolve()
    if not str(target).startswith(str(_OUTPUT_DIR.resolve())):
        raise HTTPException(400, "Path outside /output")
    if not target.is_file():
        raise HTTPException(404, f"Not found: {path}")
    return FileResponse(target)


@app.post("/depth/raw", response_model=DepthResponse, tags=["depth"])
async def depth_raw(file: UploadFile = File(...), save_visualization: bool = True):
    try:
        data = await file.read()
        return service.estimate_depth_raw(data, file.filename or "upload", save_visualization)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/depth", response_model=DepthResponse, tags=["depth"])
async def depth(request: DepthRequest):
    try:
        return service.estimate_depth(request.image_path, request.save_visualization)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/depth/batch", response_model=BatchDepthResponse, tags=["depth"])
async def depth_batch(request: BatchDepthRequest):
    try:
        return service.estimate_depth_folder(
            request.folder, request.save_visualization, request.batch_size
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/depth/batch/raw", response_model=BatchDepthResponse, tags=["depth"])
async def depth_batch_raw(
    files: list[UploadFile] = File(...),
    save_visualization: bool = True,
    batch_size: int = 4,
):
    items = [(await f.read(), f.filename or "upload") for f in files]
    try:
        return service.estimate_depth_batch_raw(items, save_visualization, batch_size)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


_MODELS_DIR = Path("/models")


@app.get("/models", tags=["helpers"])
def list_models():
    if not _MODELS_DIR.exists():
        return []
    result = []
    for p in sorted(p for p in _MODELS_DIR.iterdir() if p.suffix == ".onnx"):
        meta = {}
        sidecar = p.with_suffix(".json")
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text())
            except Exception:
                pass
        result.append({
            "name":        p.name,
            "model_id":    meta.get("model_id"),
            "description": meta.get("description"),
            "input_size":  meta.get("input_size"),
            "size_mb":     round(p.stat().st_size / 1_048_576, 1),
        })
    return result


@app.get("/health", tags=["helpers"])
async def health():
    loaded = service.is_loaded()
    return {
        "status": "ok",
        "model_loaded": loaded,
        "model_id": service._estimator._config.model_id if loaded else settings.model_id,
        "onnx_name": Path(service._estimator._config.onnx_path).name if loaded else None,
        "configured_device": settings.device,
        "device": service._estimator.device if loaded else None,
    }


class LoadRequest(BaseModel):
    onnx_path: str | None = None
    model_id: str | None = None


@app.post("/model/load", tags=["helpers"])
async def model_load(req: LoadRequest = Body(default=LoadRequest())):
    requested_name = Path(req.onnx_path).name if req.onnx_path else None

    if service.is_loaded():
        loaded_name = Path(service._estimator._config.onnx_path).name
        if requested_name is None or requested_name == loaded_name:
            return {"loaded": False, "reason": "already loaded", "device": service._estimator.device}
        service.unload_model()

    onnx_path = str(_MODELS_DIR / requested_name) if requested_name else None
    t0 = time.time()
    estimator = service.load_model(onnx_path, req.model_id)
    elapsed = time.time() - t0
    return {"loaded": True, "device": estimator.device, "elapsed_s": round(elapsed, 1)}


@app.post("/depth/evaluate", tags=["quality"])
async def depth_evaluate(req: EvaluateRequest):
    onnx_path = str(_MODELS_DIR / Path(req.onnx_path).name) if req.onnx_path else None
    try:
        return service.evaluate_quality(req.nyu_dir, onnx_path, req.model_id, req.limit, req.sample_idx)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/depth/sample", tags=["quality"])
async def depth_sample(req: SampleRequest):
    onnx_path = str(_MODELS_DIR / Path(req.onnx_path).name) if req.onnx_path else None
    try:
        path = service.generate_sample(req.nyu_dir, onnx_path, req.model_id, req.sample_idx)
        return {"sample_depth_path": path}
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/model/unload", tags=["helpers"])
async def model_unload():
    if not service.is_loaded():
        return {"unloaded": False, "reason": "not loaded"}
    service.unload_model()
    return {"unloaded": True}
