# Setup notes

See the project root `README.md` for complete Windows PowerShell and Ubuntu/WSL commands.

The backend can start without model weights so that `/health` and `/docs` remain available. Lip-reading endpoints require both files downloaded by `python scripts/download_model.py`.

The model is English visual-only. Install optional Argos English/Hindi language packages with `python scripts/install_translation.py` to enable offline translation. The translation route intentionally returns HTTP 503 when a requested language pair is not installed.
