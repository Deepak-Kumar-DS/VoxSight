"""Download the optional English visual-only ONNX checkpoint and tokenizer."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "backend" / "models"
REPO = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main"
FILES = {
    "lipread_ctc.int8.onnx": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
    "tokens.json": "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
}

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    print("VoxSight English lip-reading model download")
    print("The ONNX checkpoint is about 203 MB and is licensed for research/non-commercial use only.")
    print("Do not use it commercially. Review the model card and dataset terms before use.")
    for name, expected in FILES.items():
        path = DEST / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"Already verified: {name}")
            continue
        url = f"{REPO}/{name}?download=true"
        print(f"Downloading {name}...")
        request = urllib.request.Request(url, headers={"User-Agent": "VoxSight/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0"))
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                out.write(chunk); downloaded += len(chunk)
                if total: print(f"\\r{downloaded/total*100:5.1f}%", end="", flush=True)
        print()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            path.unlink(missing_ok=True)
            raise SystemExit(f"Checksum mismatch for {name}; file removed.")
        print(f"Verified {name}")
    print("Model files are ready in backend/models/")

if __name__ == "__main__": main()
