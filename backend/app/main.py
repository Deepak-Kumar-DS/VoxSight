from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
from uuid import uuid4
from threading import Lock
import base64, json, shutil, tempfile, time
import cv2
import numpy as np

from .config import CORS_ORIGINS, UPLOAD_DIR, MAX_UPLOAD_MB, MAX_VIDEO_SECONDS, MODEL_PATH
from .recognition import reader, ModelUnavailable

app = FastAPI(title="VoxSight API", version="1.0.0", description="Visual-only lip-reading workspace API")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
JOBS = {}
JOBS_LOCK = Lock()

class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    source_language: str = "auto"
    target_language: str = "hi"

@app.get("/")
def root():
    return {"name": "VoxSight API", "status": "running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "service": "VoxSight API", "recognition_model_loaded": reader.available,
            "recognition_model_files_present": MODEL_PATH.exists(),
            "visual_recognition_language": "English", "translation": "Argos Translate (if language packs installed)"}

@app.get("/api/v1/speakers")
def speakers():
    return {"selection": "left-to-right face index", "available": True, "note": "Face count is determined per frame; keep the selected person visible."}

def _video_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Could not open this video. Try MP4 (H.264) or WEBM.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = total / fps if fps else 0
    if duration > MAX_VIDEO_SECONDS:
        cap.release()
        raise RuntimeError(f"Video is {duration:.0f}s; configured limit is {MAX_VIDEO_SECONDS}s.")
    frames, i, last_slot = [], 0, -1
    while len(frames) < 500:
        ok, frame = cap.read()
        if not ok: break
        slot = int(round(i * 25.0 / fps))
        if slot != last_slot:
            last_slot = slot
            # Keep decode memory bounded and face detector practical.
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / max(h, w))
            if scale < 1: frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
            frames.append(frame)
        i += 1
    cap.release()
    if not frames: raise RuntimeError("No readable frames were found in the video.")
    return frames

def _run_job(job_id, path, speaker):
    try:
        with JOBS_LOCK: JOBS[job_id].update(status="processing", progress=15, message="Preparing video frames")
        frames = _video_frames(Path(path))
        with JOBS_LOCK: JOBS[job_id].update(progress=45, message="Detecting face and mouth movement")
        result = reader.predict_frames(frames, speaker=speaker)
        with JOBS_LOCK: JOBS[job_id].update(status="completed", progress=100, message="Analysis complete", **result)
    except Exception as exc:
        with JOBS_LOCK: JOBS[job_id].update(status="failed", progress=100, message=str(exc))
    finally:
        try: Path(path).unlink(missing_ok=True)
        except Exception: pass

@app.post("/api/v1/video/analyze")
async def analyze_video(background_tasks: BackgroundTasks, file: UploadFile = File(...), language: str = Form("en"), speaker_selection: str = Form("auto"), multiple_people: str = Form("false")):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".webm", ".mkv"}:
        raise HTTPException(400, "Unsupported video extension. Use MP4, MOV, AVI or WEBM.")
    if language not in {"en", "auto"}:
        raise HTTPException(400, "The bundled visual lip-reading checkpoint is English-only. Translate the English transcript to Hindi after recognition.")
    job_id = str(uuid4())
    target = UPLOAD_DIR / f"{job_id}{suffix}"
    size = 0
    try:
        with target.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024: raise HTTPException(413, f"Upload exceeds {MAX_UPLOAD_MB} MB.")
                out.write(chunk)
    finally:
        await file.close()
    speaker = 0
    if speaker_selection.isdigit(): speaker = int(speaker_selection)
    with JOBS_LOCK: JOBS[job_id] = {"job_id": job_id, "status": "queued", "progress": 0, "message": "Job queued"}
    background_tasks.add_task(_run_job, job_id, str(target), speaker)
    return {"job_id": job_id, "status": "queued"}

@app.get("/api/v1/video/status/{job_id}")
def video_status(job_id: str):
    with JOBS_LOCK: job = JOBS.get(job_id)
    if not job: raise HTTPException(404, "Analysis job not found or server restarted.")
    return job

@app.post("/api/v1/translation/translate")
def translate(req: TranslationRequest):
    src = req.source_language if req.source_language != "auto" else "en"
    if src == req.target_language: return {"translated_text": req.text, "source_language": src, "target_language": req.target_language}
    try:
        import argostranslate.translate
        translated = argostranslate.translate.translate(req.text, src, req.target_language)
        if translated and translated != req.text:
            return {"translated_text": translated, "source_language": src, "target_language": req.target_language, "engine": "Argos Translate (offline)"}
    except Exception:
        pass
    raise HTTPException(503, "No offline translation package is installed for this language pair. Install Argos language packs; see docs/SETUP.md. Translation is not silently sent to a third-party service.")

@app.websocket("/ws/lip-reading")
async def live_lip_reading(ws: WebSocket):
    await ws.accept()
    language = ws.query_params.get("language", "en")
    speaker = ws.query_params.get("speaker", "auto")
    if language not in {"en", "auto"}:
        await ws.send_json({"error": "Bundled lip-reading model supports English only. Translate the transcript to Hindi afterward."})
        await ws.close(); return
    frames = []
    try:
        await ws.send_json({"status": "connected", "message": "Send JPEG frames as base64 JSON: {frame: ...}. Recognition runs on batches of 100 frames."})
        while True:
            payload = await ws.receive_json()
            if payload.get("action") == "stop": break
            encoded = payload.get("frame")
            if not encoded: continue
            try:
                raw = base64.b64decode(encoded.split(",")[-1])
                arr = np.frombuffer(raw, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None: frames.append(frame)
            except Exception: continue
            if len(frames) >= 100:
                batch, frames = frames[:100], frames[100:]
                try:
                    result = await __import__('asyncio').to_thread(reader.predict_frames, batch, int(speaker) if speaker.isdigit() else 0)
                    await ws.send_json(result)
                except Exception as exc:
                    await ws.send_json({"error": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        if frames:
            try:
                result = await __import__('asyncio').to_thread(reader.predict_frames, frames, int(speaker) if speaker.isdigit() else 0)
                await ws.send_json(result)
            except Exception as exc:
                try: await ws.send_json({"error": str(exc)})
                except Exception: pass
        try: await ws.close()
        except Exception: pass
