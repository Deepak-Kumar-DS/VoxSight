"""English visual-only lip reading inference adapter.

The model is optional and downloaded separately because its LRS3-derived weights
are licensed for research/non-commercial use only. No audio track is read.
"""
import json
from pathlib import Path
from typing import Iterable
import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception:  # startup remains usable without optional CV runtime
    mp = None

from .config import MODEL_PATH, TOKENS_PATH

class ModelUnavailable(RuntimeError):
    pass

class VisualLipReader:
    def __init__(self):
        self.session = None
        self.tokens = None
        self._load_error = None

    @property
    def available(self):
        return self.session is not None

    def load(self):
        if self.session is not None:
            return
        if not MODEL_PATH.exists() or not TOKENS_PATH.exists():
            raise ModelUnavailable(
                "Lip-reading model files are missing. Run scripts/download_model.py first. "
                "The included pretrained checkpoint supports English only and is non-commercial/research-use licensed."
            )
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
            self.tokens = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            self._load_error = str(exc)
            self.session = None
            raise ModelUnavailable(f"Could not load lip-reading model: {exc}") from exc

    @staticmethod
    def _faces_to_crops(frames: Iterable[np.ndarray], speaker: int = 0):
        if mp is None:
            raise RuntimeError("MediaPipe is not installed. Install backend requirements.")
        crops = []
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=5, refine_landmarks=True,
            min_detection_confidence=0.45
        )
        try:
            for frame in frames:
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                faces = list(result.multi_face_landmarks or [])
                faces.sort(key=lambda face: face.landmark[1].x)
                if not faces:
                    continue
                idx = min(max(int(speaker), 0), len(faces)-1)
                lm = faces[idx].landmark
                # Outer lip contour landmarks; padded box keeps mouth articulation visible.
                ids = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 78, 13, 14]
                xs = [lm[i].x * w for i in ids]
                ys = [lm[i].y * h for i in ids]
                cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
                bw, bh = max(max(xs)-min(xs), 1), max(max(ys)-min(ys), 1)
                # A wider crop gives the model useful lower-face context.
                half_w, half_h = bw * 1.35, bh * 2.0
                x1, x2 = max(0, int(cx-half_w)), min(w, int(cx+half_w))
                y1, y2 = max(0, int(cy-half_h)), min(h, int(cy+half_h))
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                crop = cv2.resize(gray, (88, 88), interpolation=cv2.INTER_AREA)
                crops.append(crop)
        finally:
            face_mesh.close()
        if len(crops) < 8:
            raise RuntimeError("Not enough clear face/mouth frames. Face the camera, improve lighting and record longer.")
        # Model input is 25 fps. Frames are sampled to the nearest 25fps sequence by caller.
        return np.stack(crops[:500]).astype(np.uint8)

    @staticmethod
    def decode_ctc(log_probs, tokens):
        ids, previous = [], None
        for raw in np.asarray(log_probs).argmax(axis=-1):
            idx = int(raw)
            if idx != previous and idx not in (0, len(tokens)-1):
                ids.append(idx)
            previous = idx
        return "".join(tokens[i] for i in ids).replace("▁", " ").strip().lower()

    def predict_frames(self, frames, speaker=0):
        self.load()
        crops = self._faces_to_crops(frames, speaker=speaker)
        x = (crops.astype(np.float32) / 255.0 - 0.421) / 0.165
        output = self.session.run(["log_probs"], {"video": x[None, None]})[0]
        text = self.decode_ctc(output, self.tokens)
        return {"transcript": text, "frames_used": int(len(crops)), "language": "en",
                "face_detected": True, "lip_landmarks": True,
                "notice": "Visual-only English model. Lip-reading is probabilistic; verify the transcript."}

reader = VisualLipReader()
