from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from pydantic import BaseModel

from converters import REGISTRY
from converters.base import ParamDef
from server import tasks
from server.tasks import Status

MODELS_DIR = Path("/models")
TEMPLATES  = Jinja2Templates(directory=Path(__file__).parent / "templates")

app = FastAPI(title="pt2onnx", docs_url="/docs")


# ── UI ────────────────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    return TEMPLATES.TemplateResponse("index.html", {"request": request})


# ── Converters ────────────────────────────────────────────────────────────────

@app.get("/api/converters")
async def list_converters():
    result = []
    for cls in REGISTRY.values():
        inst = cls()
        result.append({
            "id":          inst.id,
            "name":        inst.name,
            "description": inst.description,
            "params":      [_param_dict(p) for p in inst.params],
        })
    return result


def _param_dict(p: ParamDef) -> dict:
    return {
        "name":        p.name,
        "type":        p.type,
        "label":       p.label,
        "default":     p.default,
        "description": p.description,
        "options":     p.options,
        "required":    p.required,
    }


# ── Files ─────────────────────────────────────────────────────────────────────

@app.get("/api/files")
async def list_files(ext: str = ".pt,.pth"):
    """List model files in /models matching the given extensions."""
    extensions = {e.strip().lower() for e in ext.split(",")}
    if not MODELS_DIR.exists():
        return []
    files = sorted(
        p.name for p in MODELS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
    return files


# ── Jobs ──────────────────────────────────────────────────────────────────────

class JobRequest(BaseModel):
    converter_id: str
    params:       dict


@app.post("/api/jobs", status_code=201)
async def create_job(req: JobRequest):
    cls = REGISTRY.get(req.converter_id)
    if cls is None:
        raise HTTPException(404, f"Unknown converter: {req.converter_id}")

    inst = cls()
    job  = tasks.create(req.converter_id, req.params)
    tasks.run(job, inst.convert)
    return {"job_id": job.id}


@app.get("/api/jobs")
async def list_jobs():
    return [_job_dict(j) for j in tasks.all_jobs()]


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = tasks.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job not found: {job_id}")
    return _job_dict(job)


def _job_dict(j: tasks.Job) -> dict:
    return {
        "id":           j.id,
        "converter_id": j.converter_id,
        "status":       j.status,
        "logs":         j.logs,
        "output_files": [Path(f).name for f in j.output_files],
        "error":        j.error,
    }


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    """Server-Sent Events stream for live log output."""
    job = tasks.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job not found: {job_id}")

    async def generator():
        last = 0
        while True:
            if last < len(job.logs):
                for line in job.logs[last:]:
                    yield f"data: {line}\n\n"
                last = len(job.logs)
            if job.status in (Status.DONE, Status.FAILED):
                yield f"event: done\ndata: {job.status}\n\n"
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/download/{filename}")
async def download_file(job_id: str, filename: str):
    job = tasks.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    match = next((f for f in job.output_files if Path(f).name == filename), None)
    if match is None or not Path(match).exists():
        raise HTTPException(404, "File not found")
    return FileResponse(match, filename=filename)
