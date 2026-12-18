# VoxSight — Visual Speech Workspace

**Developed by Deepak Kumar**

VoxSight is a local-first web application for experimenting with visual-only speech recognition (lip reading). It includes a browser interface, a FastAPI backend, video upload processing, a live webcam WebSocket, offline translation hooks, and browser text-to-speech.

> **Important capability boundary:** the bundled integration is a research-grade **English-only** visual lip-reading model adapter. Hindi lip-reading is not included because a dependable, openly licensed Hindi visual-speech checkpoint is not bundled here. The intended workflow is English lip-reading followed by optional English↔Hindi translation. Lip-reading is inherently ambiguous and output must be checked by a human. This is not a surveillance tool; only process people who have knowingly consented.

## Features

- Live webcam streaming to the local FastAPI service over WebSocket.
- Upload MP4, MOV, AVI, WEBM, or MKV video for background analysis.
- Face/mouth landmark extraction with MediaPipe; speaker selection by left-to-right face index.
- ONNX Runtime CPU inference with an English visual-only Auto-AVSR/LRS3-derived checkpoint.
- CTC decoding to transcript text.
- Optional offline translation using Argos Translate language packs.
- Text-to-speech through the browser's installed speech synthesis voices.
- Session history saved locally in the browser; video files are deleted by the backend after processing.
- API health endpoint and interactive API docs.

## Model setup (required for lip reading)

The ONNX model is approximately 203 MB and is **not included in the ZIP**. Download it separately after reviewing its model card and license:

```bash
python scripts/download_model.py
```

The script verifies SHA-256 checksums. The checkpoint is derived from LRS3 training data and is licensed for **research/non-commercial use only**. Do not use it in a commercial product. See the model card: <https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx>.

## Run on Windows (PowerShell)

Use Python 3.11 (recommended; MediaPipe wheels may not be available for every newer Python version).

```powershell
cd path\to\VoxSight_Project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts\download_model.py
python scripts\install_translation.py
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal, serve the frontend:

```powershell
cd path\to\VoxSight_Project
py -3.11 -m http.server 5500 --directory frontend
```

Open <http://127.0.0.1:5500>. Open **Settings & connection**, keep API `http://127.0.0.1:8000` and WebSocket `ws://127.0.0.1:8000/ws/lip-reading`, then click **Test API**.

## Run on Ubuntu / WSL

```bash
cd /path/to/VoxSight_Project
sudo apt update && sudo apt install -y python3.11 python3.11-venv ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts/download_model.py
python scripts/install_translation.py
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd /path/to/VoxSight_Project
python3.11 -m http.server 5500 --directory frontend
```

Open <http://127.0.0.1:5500> in the host browser. For WSL, localhost forwarding normally makes the service available from Windows.

## Docker (optional)

The Dockerfile builds the backend. Download model files to `backend/models/` on the host first, then:

```bash
docker compose up --build
```

Serve the frontend separately with a static HTTP server at port 5500. For production, replace permissive CORS with your exact frontend origin and add authentication, TLS, rate limits, and storage controls.

## API

- `GET /health` — service/model status.
- `GET /api/v1/speakers` — speaker selection notes.
- `POST /api/v1/video/analyze` — multipart upload; returns a job ID.
- `GET /api/v1/video/status/{job_id}` — job status and transcript.
- `POST /api/v1/translation/translate` — offline Argos translation.
- `WS /ws/lip-reading?language=en&speaker=0` — send JSON `{ "frame": "data:image/jpeg;base64,..." }`; send `{ "action": "stop" }` to finish.

Interactive docs: <http://127.0.0.1:8000/docs>.

## Translation setup

`python scripts/install_translation.py` attempts to install Argos English↔Hindi packages. If a package is unavailable in the Argos index at the time of setup, the translation endpoint returns a clear `503` rather than silently sending text to a third party.

## Known limitations

1. Lip reading only supports English with the optional model checkpoint. Hindi is available as a translation target/source only if Argos packages are installed.
2. The current face cropper uses MediaPipe mouth landmarks and a padded crop. It is a practical integration baseline, not a claim of reproducing the checkpoint authors' full canonical face-alignment pipeline. Accuracy can be lower than published benchmark results.
3. The model expects a steady 25 fps and clips up to 20 seconds (500 frames). Longer videos are limited to the first 500 sampled frames.
4. Live capture sends batches of about four seconds; results are not word-by-word streaming.
5. Multiple-person selection uses the face's left-to-right order per frame. It is not persistent identity tracking; if people cross or leave the frame, the selected index may change.
6. The pretrained checkpoint is English-only, research/non-commercial use. Do not use commercially without obtaining appropriate rights.
7. Browser speech output uses installed system voices. It synthesizes the recognized/translated text; it does not recover or clone the original speaker's voice.
8. A face may not be detected under poor lighting, occlusion, profile angles, low resolution, or low frame rate.

## Privacy and consent

Video is uploaded only to the backend URL configured by the user. The backend processes it locally and removes the uploaded file when the job finishes. Do not expose this development server publicly. Obtain informed consent before recording or analyzing anyone. No identity recognition is implemented.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Attribution

The visual recognition adapter uses an ONNX export derived from Auto-AVSR / LRS3 visual-only weights. Read the model card and upstream citations before redistribution or deployment. The model weights are intentionally not redistributed inside this project archive.
