<div align="center">

# Beyond the Smile

### Explainable volatility intelligence for USD/CNY and USD/CNH

UBS Fin AI Bootcamp project

[![CI](https://github.com/nl2992/UBS_FinAI_BeyondTheSmile/actions/workflows/ci.yml/badge.svg)](https://github.com/nl2992/UBS_FinAI_BeyondTheSmile/actions)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![React](https://img.shields.io/badge/react-19-61dafb)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-009688)
![Tests](https://img.shields.io/badge/tests-47%20backend%20%2B%2019%20frontend-success)

<a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="Demo of the Beyond the Smile research assistant" width="900"></a>

<sub>Click the animation for the full-quality <a href="docs/media/demo.mp4">MP4</a>.</sub>

</div>

---

## The question

FX desks quote implied volatility as a surface: dozens of points across tenors, strikes and deltas. Most day-to-day analysis collapses that surface to a single at-the-money number, which throws away the skew, the curvature and the tails.

Beyond the Smile keeps the whole surface. It compresses USD/CNY and USD/CNH implied vols into a handful of factors (level, skew, curvature, tails), forecasts how volatile each factor will be tomorrow, and explains every forecast in terms of the macro variables that pushed it up or down. The centrepiece is a research assistant: an analyst asks a plain-English question and gets an answer that cites the news, risk alerts and model results it came from. The dashboards are there to check the work.

> "What drove CNH ATM vol on 2025-12-16?"

For that date the terminal reports realized RV of 0.488 against a HAR-X forecast of 0.538. Prior-week volatility is the largest SHAP driver (+1.08), and the GBM view also picks up China onshore repo-rate changes and CSI 300 moves. Every figure comes from the model store through a tool call, and every qualitative claim cites a retrieved passage, so the language model has no way to invent a number.

## Ask the data

<img src="docs/screenshots/assistant.png" alt="The research assistant answering a question about the PBOC fixing, with numbered citations and a sources panel" width="900">

Each question goes through retrieval before the model sees it:

1. **Retrieve.** A BM25 index over 59 passages finds the ones that matter: the cleaned news articles, the generated risk alerts, per-factor out-of-sample results from the model store and short method notes. A date in the question boosts that day's alert.
2. **Ground.** The top passages are numbered S1, S2, and so on, and handed to the model with an instruction to cite them. The model can search again, or call typed tools for exact forecasts, SHAP drivers, sentiment and alert text.
3. **Cite.** Answers carry numbered citations. Click one and the Sources panel jumps to the passage behind it.

Without a `DEEPSEEK_API_KEY`, the assistant runs in retrieval mode: the same index, the same sources panel and the model snapshot for any date in the question, but a list of evidence rather than a written answer. The demo above uses written answers from the model: tables, bullets and citations render in the chat, and the Sources panel follows the latest reply. If the model call fails, the reply falls back to retrieval mode instead of an error.

## How it works

```mermaid
flowchart LR
    A[("datasets/FINAL_Data.csv<br/>5,929 days × 145 columns")] --> B["finai/pipeline<br/>PCA → AR(1) → HAR-X · GBM<br/>SHAP · FinBERT"]
    B --> C[("finai/store<br/>parquet")]
    C --> D["backend/<br/>FastAPI · REST + SSE chat"]
    D --> E["frontend/<br/>assistant · dashboards"]
    G[("news · risk alerts<br/>model results · notes")] --> R["BM25 retrieval"]
    R --> D
    D -.passages + tool calls.-> F["DeepSeek LLM"]
    F -.cited answers.-> D
    D --> H["Open WebUI<br/>via /v1"]
```

1. **Factors.** PCA splits each surface block (ATM, 25Δ risk reversal, 25Δ butterfly, 10Δ wings) into orthogonal factors. Loadings are fit on the in-sample window only.
2. **Forecasts.** Each factor's realized volatility is forecast one day ahead with a HAR-X regression (daily, weekly and monthly RV plus about 40 macro drivers) and a LightGBM model. Both are refit on a rolling window with no look-ahead. GARCH(1,1), MIDAS-GARCH and simple baselines are the benchmarks.
3. **Attribution.** SHAP values are computed on every refit window, so each forecast comes with a signed contribution per driver.
4. **News.** FinBERT scores curated CNY/CNH news, and an LLM writes UBS-style daily risk alerts strictly from the structured model output.
5. **Interface.** A streaming research assistant with citations, supporting dashboards, and an OpenAI-compatible endpoint for other clients.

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

## The dashboards

<img src="docs/screenshots/terminal.png" alt="Terminal page with forecast chart, league table, SHAP drivers and attribution" width="900">

| Page | What you get |
|---|---|
| Assistant | The home page: cited answers, a sources panel, suggested questions and the tool calls behind each reply |
| Terminal | Realized vs HAR-X vs GBM volatility, the OOS league table, per-date SHAP drivers, monthly attribution and a PDF tear-sheet export |
| Risk alerts | FinBERT sentiment strip and generated daily reports |

<img src="docs/screenshots/alerts.png" alt="Risk Alerts page with a generated daily report" width="900">

The same grounded analyst is exposed at `/v1/chat/completions` as the model `beyond-the-smile`, so Open WebUI or any OpenAI client can use it.

## Run it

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

- 66 automated tests: 47 backend (every endpoint, SSE frames, retrieval, streaming generators, model-failure fallback) and 19 frontend (SSE chunk-boundary parsing, typed error contract). GitHub Actions runs them on every push, after rebuilding the model store from raw data.
- [docs/API_CONTRACT.md](docs/API_CONTRACT.md) is the reference that the backend and frontend both build against.
- CI dependencies are pinned ([requirements-ci.txt](requirements-ci.txt)), the runtime is containerized, and the pipeline is deterministic (`python -m finai.pipeline.run_pipeline`).

## Repository layout

```
finai/pipeline/   ingestion, PCA factors, vol models, SHAP, sentiment, alerts, CLI
finai/app/        data access, retrieval and the chat tool layer
finai/store/      parquet output store (rebuilt by the pipeline, gitignored)
backend/          FastAPI service: REST, SSE chat, /v1 OpenAI facade, PDF tear sheets
frontend/         React terminal (Vite, TypeScript, Tailwind, recharts)
datasets/         FINAL_Data.csv (model input) and the news corpus
outputs/          generated risk-alert reports
docs/             API contract, README figures, screenshots and demo
tests/            backend pytest suite
scripts/          dev.sh and make_figures.py
docker/           backend Dockerfile
```

## Methodology notes

- Surface blocks: ATM (level, 2 PCs), 25Δ risk reversal (skew), 25Δ butterfly (curvature) and 10Δ RR/BF (tails), per market. ATM is log-differenced and the wings are level-differenced.
- HAR-X forecasts log RV(t+1) from daily, weekly and monthly RV terms plus about 40 macro drivers (repo rates, yields, DXY, VIX, equity and FX proxies). It is refit every 21 days on a 1,260-day window.
- SHAP uses one explainer per refit window, so attribution always reflects the coefficients used for that forecast. Results are stored in long format for the API and chat tools.
- Both the alert generator and the chat assistant run under "write only from this data" prompts. The assistant also has to cite retrieved passages, and exact figures come only through typed tool calls.
- Retrieval is lexical (BM25) over a small corpus. That keeps it dependency-free and easy to inspect, and it is the first thing to swap for embeddings if the corpus grows.

---

<div align="center">
<sub>Built for the UBS Fin AI Bootcamp · Author: <a href="https://github.com/nl2992">Nigel Li</a></sub>
</div>
