# Beyond the Smile: backend (UBS Fin AI Bootcamp)

FastAPI service for the vol-forecast, SHAP, sentiment and alert store, plus the
grounded DeepSeek chat. API shapes are defined in `docs/API_CONTRACT.md`.

## Run

```bash
cd /path/to/UBS_FinAI_BeyondTheSmile
~/.venvs/beyond-the-smile/bin/python3 -m uvicorn backend.main:app --port 8000
```

Interactive docs at http://localhost:8000/docs.

## Requirements

- `finai/store/*.parquet` must exist. Create them first with
  `python -m finai.pipeline.run_pipeline`.
- `DEEPSEEK_API_KEY` in the environment (or a `.env` at repo root) for
  written chat answers. Without it the stream endpoint answers from retrieval alone
  and `POST /api/chat` returns 503; every other endpoint works.
