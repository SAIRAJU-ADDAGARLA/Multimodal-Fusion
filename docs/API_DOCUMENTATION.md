# API Documentation

Base URL (local): `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Root status message and doc links |
| `GET` | `/api/health` | Health check (SQLite, storage dirs, Python, PyTorch, CUDA) |
| `POST` | `/api/upload` | Multipart upload of `he_file` and/or `ihc_file` + metadata |
| `POST` | `/api/preprocess` | Quality checks, stain normalization, alignment check, patch extraction |
| `POST` | `/api/analyze` | Runs inference + XAI pipeline (sync or background task) |
| `GET` | `/api/results/{analysis_id}` | Full analysis metadata, preprocessing, predictions, artifact URLs |
| `GET` | `/api/history` | Dashboard statistics + chronological analysis history |
| `DELETE` | `/api/analysis/{analysis_id}` | Removes analysis record and stored artifacts |
| `GET` | `/api/metrics` | Verified held-out evaluation metrics & baseline comparison |
| `GET` | `/api/models` | Discovered checkpoints, runtime libraries, capabilities, dataset catalog |
| `GET` | `/api/report/{analysis_id}` | Generates and downloads PDF research report |
| `GET` | `/api/files/{analysis_id}/{subdir}/{filename}` | Safely serves stored images, patches, and XAI PNGs |

## Security Controls
- Extension whitelist & 150 MB max upload size.
- Filename sanitization & strict directory traversal validation.
- Explicit CORS origin allowlist via `.env`.
