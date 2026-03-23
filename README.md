# DPT Depth Estimation Service

Monocular depth estimation using [Dense Prediction Transformer (DPT)](https://huggingface.co/Intel/dpt-large).
Runs inference with ONNX Runtime — no PyTorch required at runtime.

- **Port**: 8023 (host) → 8000 (container)
- **Model**: `Intel/dpt-large` (ONNX export in `/models/dpt_large.onnx`)
- **Input**: image path relative to `/data`
- **Output**: normalized depth map + optional visualizations in `/output`

---

## Quickstart

```bash
# Build and start
docker compose build --no-cache
docker compose up

# Estimate depth on an image
curl -X POST http://localhost:8023/depth \
     -H "Content-Type: application/json" \
     -d '{"image_path": "frame.jpg"}'

# Health check (shows active device)
curl http://localhost:8023/health

# Visual UI
open http://localhost:8023/visualize
```

---

## Device selection

Controlled by the `DEVICE` environment variable. Three modes:

| `DEVICE` | Behaviour |
|---|---|
| `auto` *(default)* | Tries CUDA first; falls back to CPU if unavailable |
| `cuda` | Forces CUDA — fails at startup if GPU is not available |
| `cpu` | Forces CPU always |

The `/health` endpoint always reports the **device actually in use**, not the configured value:

```json
{ "status": "ok", "model_id": "Intel/dpt-large", "device": "cuda" }
```

### Override via docker-compose

```yaml
environment:
  - DEVICE=auto   # auto | cuda | cpu
```

### Override at runtime (without rebuild)

```bash
DEVICE=cpu docker compose up
```

---

## Requirements

| Requirement | Value |
|---|---|
| CUDA (GPU mode) | 12.x |
| cuDNN (GPU mode) | 9.x |
| ONNX Runtime | 1.19.2 |
| Base image | `nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04` |

GPU mode requires a machine with a compatible NVIDIA driver. CPU mode has no GPU requirements.

---

## Volumes

| Volume | Mount | Access |
|---|---|---|
| `./models` | `/models` | rw — ONNX model file |
| `./data` | `/data` | ro — input images |
| `./output` | `/output` | rw — depth visualizations |

---

## Model lifecycle

The model is **not loaded at startup**. This lets you control when it occupies VRAM,
which is useful when running multiple models on the same GPU.

Typical flow:

```bash
# 1. Check state — model_loaded: false
curl http://localhost:8023/health

# 2. Load explicitly (takes ~6s, all subsequent requests are fast)
curl -X POST http://localhost:8023/model/load

# 3. Use normally
curl -X POST http://localhost:8023/depth -H "Content-Type: application/json" \
     -d '{"image_path": "frame.jpg"}'

# 4. Free VRAM when done
curl -X POST http://localhost:8023/model/unload
```

If you call `/depth` without loading first, the model loads automatically on that request
(lazy load) and stays loaded for all subsequent requests.

### `POST /model/load`

Loads the model explicitly. Returns immediately if already loaded.

```json
{ "loaded": true, "device": "cuda", "elapsed_s": 6.3 }
{ "loaded": false, "reason": "already loaded", "device": "cuda" }
```

### `POST /model/unload`

Releases the model and frees VRAM. The next `/depth` call will reload it automatically.

```json
{ "unloaded": true }
{ "unloaded": false, "reason": "not loaded" }
```

---

## API

### `POST /depth`

```json
{ "image_path": "frame.jpg", "save_visualization": true }
```

Response:

```json
{
  "image_path": "frame.jpg",
  "width": 1920,
  "height": 1080,
  "min_depth": 0.12,
  "max_depth": 9.87,
  "mean_depth": 3.45,
  "visualization_path": "/output/frame_depth.png",
  "depth_map_path": "/output/frame_depth_gray.png"
}
```

`visualization_path` — false-color depth map (INFERNO colormap).
`depth_map_path` — grayscale depth map (uint8, suitable for further processing).
Both are `null` when `save_visualization` is `false`.

### `GET /health`

Returns service status and whether the model is currently loaded.

```json
{ "status": "ok", "model_loaded": true,  "model_id": "Intel/dpt-large", "device": "cuda" }
{ "status": "ok", "model_loaded": false, "model_id": "Intel/dpt-large", "device": null  }
```

---

## Export model to ONNX

If you need to regenerate the ONNX file:

```bash
python scripts/export_onnx.py --output models/dpt_large.onnx
```
