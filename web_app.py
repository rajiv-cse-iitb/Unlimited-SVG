"""Small local web front-end for the existing infer_hf_cpu core."""

import asyncio
import json
import os
import queue
import threading
import uuid
from pathlib import Path
from tempfile import mkdtemp

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from infer_hf_cpu import MODEL_PATH, infer_image


ROOT = Path(__file__).parent
JOB_ROOT = Path(os.environ.get("UNLIMITED_SVG_WEB_JOBS") or mkdtemp(prefix="unlimited-svg-web-"))
app = FastAPI(title="Unlimited SVG · CPU")
jobs = {}
inference_lock = threading.Lock()


def emit(job, event):
    jobs[job]["events"].put(event)


def run_job(job, input_path, output_prefix, input_size, max_new_tokens):
    with inference_lock:
        emit(job, {"type": "status", "message": "Queued — waiting for the CPU worker."})
        try:
            svg, raw = infer_image(
                input_path,
                output_prefix,
                max_new_tokens=max_new_tokens,
                input_size=input_size,
                model_path=MODEL_PATH,
                on_event=lambda event: emit(job, event),
            )
            jobs[job]["svg"] = output_prefix.with_suffix(".svg")
            jobs[job]["raw"] = output_prefix.with_suffix(".txt")
            emit(job, {"type": "done", "download": f"/api/jobs/{job}/download"})
        except Exception as exc:  # surfaced in the browser, with traceback in the server log
            jobs[job]["error"] = str(exc)
            partial = output_prefix.with_suffix(".partial.svg")
            jobs[job]["partial"] = partial if partial.is_file() else None
            error_event = {"type": "error", "message": str(exc)}
            if jobs[job]["partial"]:
                error_event["partial_download"] = f"/api/jobs/{job}/partial"
                next_tokens = min(50000, max_new_tokens * 2)
                if next_tokens > max_new_tokens:
                    error_event["suggested_tokens"] = next_tokens
            emit(job, error_event)
            print(f"[job {job}] inference failed: {exc}", flush=True)
        finally:
            jobs[job]["events"].put(None)


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.post("/api/generate")
async def generate(
    image: UploadFile = File(...),
    input_size: int = Form(512),
    max_new_tokens: int = Form(30000),
):
    if input_size not in (512, 640, 1024, 2048):
        raise HTTPException(400, "input_size must be 512, 640, 1024, or 2048")
    if max_new_tokens not in (10000, 20000, 30000, 40000, 50000):
        raise HTTPException(400, "max_new_tokens must be 10000, 20000, 30000, 40000, or 50000")
    content = await image.read()
    if not content or len(content) > 25 * 1024 * 1024:
        raise HTTPException(400, "Upload a non-empty image smaller than 25 MB")

    job = uuid.uuid4().hex[:12]
    job_dir = JOB_ROOT / job
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / ("input" + Path(image.filename or "image.png").suffix)
    input_path.write_bytes(content)
    output_prefix = job_dir / "unlimited-svg"
    jobs[job] = {"events": queue.Queue(), "svg": None, "raw": None, "partial": None, "error": None}
    threading.Thread(
        target=run_job,
        args=(job, input_path, output_prefix, input_size, max_new_tokens),
        daemon=True,
    ).start()
    return {"job_id": job}


@app.get("/api/jobs/{job}/events")
async def events(job: str):
    if job not in jobs:
        raise HTTPException(404, "Unknown job")

    async def stream():
        while True:
            try:
                event = await asyncio.to_thread(jobs[job]["events"].get, True, 30)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/jobs/{job}/download")
def download(job: str):
    record = jobs.get(job)
    if not record or not record["svg"] or not record["svg"].is_file():
        raise HTTPException(404, "SVG is not ready")
    return FileResponse(record["svg"], filename="unlimited-svg.svg", media_type="image/svg+xml")


@app.get("/api/jobs/{job}/partial")
def partial_download(job: str):
    record = jobs.get(job)
    if not record or not record.get("partial") or not record["partial"].is_file():
        raise HTTPException(404, "No partial SVG is available")
    return FileResponse(record["partial"], filename="unlimited-svg.partial.svg", media_type="image/svg+xml")

