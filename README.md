<div align="center">

# Beyond the Smile

### Explainable volatility intelligence for USD/CNY and USD/CNH

UBS Fin AI Bootcamp project

[![CI](https://github.com/nl2992/UBS_FinAI_BeyondTheSmile/actions/workflows/ci.yml/badge.svg)](https://github.com/nl2992/UBS_FinAI_BeyondTheSmile/actions)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![React](https://img.shields.io/badge/react-19-61dafb)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-009688)
![Tests](https://img.shields.io/badge/tests-42%20backend%20%2B%2019%20frontend-success)

<a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="Demo of the Beyond the Smile terminal" width="900"></a>

<sub>Click the animation for the full-quality <a href="docs/media/demo.mp4">MP4</a>.</sub>

</div>

---

## The question

FX desks quote implied volatility as a surface: dozens of points across tenors, strikes and deltas. Most day-to-day analysis collapses that surface to a single at-the-money number, which throws away the skew, the curvature and the tails.

Beyond the Smile keeps the whole surface. It compresses USD/CNY and USD/CNH implied vols into a handful of factors (level, skew, curvature, tails), forecasts how volatile each factor will be tomorrow, and explains every forecast in terms of the macro variables that pushed it up or down. An analyst can then ask a plain-English question and get an answer backed by the numbers.

> "What drove CNH ATM vol on 2025-12-16?"

For that date the terminal reports realized RV of 0.488 against a HAR-X forecast of 0.538. Prior-week volatility is the largest SHAP driver (+1.08), and the GBM view also picks up China onshore repo-rate changes and CSI 300 moves. Every figure comes from the model store through a tool call, so the language model has no way to invent a number.

## How it works

```mermaid
flowchart LR
    A[("datasets/FINAL_Data.csv<br/>5,929 days × 145 columns")] --> B["finai/pipeline<br/>PCA → AR(1) → HAR-X · GBM<br/>SHAP · FinBERT"]
    B --> C[("finai/store<br/>parquet")]
    C --> D["backend/<br/>FastAPI · REST + SSE chat"]
    D --> E["frontend/<br/>React terminal"]
    D -.tool calls.-> F["DeepSeek LLM"]
    F -.grounded answers.-> D
    D --> H["Open WebUI<br/>via /v1"]
```

1. **Factors.** PCA splits each surface block (ATM, 25Δ risk reversal, 25Δ butterfly, 10Δ wings) into orthogonal factors. Loadings are fit on the in-sample window only.
2. **Forecasts.** Each factor's realized volatility is forecast one day ahead with a HAR-X regression (daily, weekly and monthly RV plus about 40 macro drivers) and a LightGBM model. Both are refit on a rolling window with no look-ahead. GARCH(1,1), MIDAS-GARCH and simple baselines are the benchmarks.
3. **Attribution.** SHAP values are computed on every refit window, so each forecast comes with a signed contribution per driver.
4. **News.** FinBERT scores curated CNY/CNH news, and an LLM writes UBS-style daily risk alerts strictly from the structured model output.
5. **Interface.** A React terminal, a streaming chat that calls typed tools against the store, and an OpenAI-compatible endpoint for other clients.

The in-sample/out-of-sample split is at 2019-12-31. PCA loadings, AR(1) de-meaning, scaling constants and every rolling fit use only information available at forecast time.

## What the models show

The figures below are for the ATM level factor of USD/CNH (`CNH_ATM_PC1`) and are regenerated from the store by `python -m scripts.make_figures`.

### Forecasts track the regimes

<img src="docs/figures/forecast.png" alt="Out-of-sample realized vs HAR-X and GBM forecast RV for CNH_ATM_PC1" width="900">

Both models follow the calm periods closely and pick up the 2022 volatility regime and the 2025 pickup. They underpredict the largest spikes, which is typical of one-day-ahead forecasts built from lagged volatility.

### Where HAR-X and GBM stand against the baselines

<img src="docs/figures/league_table.png" alt="Out-of-sample league table for CNH_ATM_PC1" width="900">

HAR-X has the highest weekly correlation with realized RV (0.80, GBM 0.78). On daily QLIKE loss the picture is different: HAR-X and GBM score worse than the simple baselines on this factor. The value of the macro-augmented models lies in tracking weekly volatility and in explaining it, not in winning every loss function. The terminal shows the full table for all six factors.

### Why the forecast moved

<img src="docs/figures/shap_drivers.png" alt="SHAP drivers for CNH_ATM_PC1 on 2025-12-16, HAR-X and GBM side by side" width="900">

The two models agree on the main story for 2025-12-16: prior-week volatility pushes the forecast up and the daily volatility term pulls it down. They differ on the secondary drivers, which is the reason the terminal lets you switch between them.

### What macro drivers did over time

<img src="docs/figures/attribution.png" alt="Monthly mean SHAP contribution of macro drivers for CNH_ATM_PC1" width="900">

Monthly mean SHAP contributions of the top macro drivers, with the rest grouped as "Other". China onshore repo-rate changes and regional FX returns (SGD, KRW) are among the largest contributors.

## The terminal

<img src="docs/screenshots/terminal.png" alt="Terminal page with forecast chart, league table, SHAP drivers and attribution" width="900">

| Page | What you get |
|---|---|
| Overview | Methodology walk-through and live out-of-sample metrics |
| Terminal | Realized vs HAR-X vs GBM volatility, the OOS league table, per-date SHAP drivers, monthly attribution and a PDF tear-sheet export |
| Risk Alerts | FinBERT sentiment strip and generated daily reports |
| Chat | Streaming Q&A that shows each tool call as it consults the store |

<img src="docs/screenshots/alerts.png" alt="Risk Alerts page with a generated daily report" width="900">

The same grounded analyst is exposed at `/v1/chat/completions` as the model `beyond-the-smile`, so Open WebUI or any OpenAI client can use it.

## Run it

### GitHub Codespaces

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/nl2992/UBS_FinAI_BeyondTheSmile)

The full stack runs in a Codespace and takes about 3 minutes to start.

1. Add `DEEPSEEK_API_KEY` as a Codespaces secret (GitHub → Settings → Secrets and variables → Codespaces) before creating the Codespace. Without it everything works except the streaming chat.
2. Create the Codespace and wait for `postCreate` to finish. It builds the model store for three CNH factors.
3. In the integrated terminal, run `bash scripts/codespace_start.sh`.
4. Open the forwarded port 5173 and try the chat. The API and Swagger UI are on port 8000 (`/docs`).

### Local

```bash
python3 -m venv ~/.venvs/beyond-the-smile
~/.venvs/beyond-the-smile/bin/pip install -r requirements.txt

cp .env.example .env          # add your DEEPSEEK_API_KEY
./scripts/dev.sh              # add --with-openwebui for the chat client
```

The terminal is at http://localhost:5173 and the API docs are at http://localhost:8000/docs. The first run builds the model store, which takes a few minutes.

### Docker

```bash
echo "DEEPSEEK_API_KEY=sk-..." > .env
docker compose up --build     # terminal at http://localhost:8080
```

The backend image builds the model store at image build time, so containers start quickly. nginx proxies `/api` with SSE-safe streaming, and the compose stack also starts Open WebUI at http://localhost:3000, pre-wired to the `beyond-the-smile` model. No keys are baked into images.

## Engineering

- 61 automated tests: 42 backend (every endpoint, SSE frames, streaming generators) and 19 frontend (SSE chunk-boundary parsing, typed error contract). GitHub Actions runs them on every push, after rebuilding the model store from raw data.
- [docs/API_CONTRACT.md](docs/API_CONTRACT.md) is the reference that the backend and frontend both build against.
- CI dependencies are pinned ([requirements-ci.txt](requirements-ci.txt)), the runtime is containerized, and the pipeline is deterministic (`python -m finai.pipeline.run_pipeline`).

## Repository layout

```
finai/pipeline/   ingestion, PCA factors, vol models, SHAP, sentiment, alerts, CLI
finai/app/        data access and the chat tool layer
finai/store/      parquet output store (rebuilt by the pipeline, gitignored)
backend/          FastAPI service: REST, SSE chat, /v1 OpenAI facade, PDF tear sheets
frontend/         React terminal (Vite, TypeScript, Tailwind, recharts)
datasets/         FINAL_Data.csv (model input) and the news corpus
outputs/          generated risk-alert reports
notebooks/        the original research notebooks the pipeline was ported from
docs/             API contract, README figures, screenshots and demo
tests/            backend pytest suite
scripts/          dev.sh, codespace_start.sh, make_figures.py
docker/           backend Dockerfile
```

## Methodology notes

- Surface blocks: ATM (level, 2 PCs), 25Δ risk reversal (skew), 25Δ butterfly (curvature) and 10Δ RR/BF (tails), per market. ATM is log-differenced and the wings are level-differenced.
- HAR-X forecasts log RV(t+1) from daily, weekly and monthly RV terms plus about 40 macro drivers (repo rates, yields, DXY, VIX, equity and FX proxies). It is refit every 21 days on a 1,260-day window.
- SHAP uses one explainer per refit window, so attribution always reflects the coefficients used for that forecast. Results are stored in long format for the API and chat tools.
- Both the alert generator and the chat assistant run under "write only from this data" prompts, and the chat is also forced through typed tool calls.

---

<div align="center">
<sub>Built for the UBS Fin AI Bootcamp · Author: <a href="https://github.com/nl2992">Nigel Li</a></sub>
</div>
