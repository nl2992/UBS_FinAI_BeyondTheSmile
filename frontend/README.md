# Beyond the Smile: frontend

USD/CNY and USD/CNH FX volatility research terminal for the UBS Fin AI Bootcamp.

Vite + React + TypeScript + Tailwind CSS + Recharts.

## Run

```bash
npm install
npm run dev
```

The dev server runs on http://localhost:5173 and proxies `/api` to the backend
at http://localhost:8000 (see `docs/API_CONTRACT.md` in the repo root).

## Build

```bash
npm run build   # type-checks then bundles to dist/
```

## Pages

- `/` - research assistant: retrieval-grounded chat with citations and a sources
  panel. Works without a language-model key, in retrieval mode.
- `/terminal` - factor picker, realized vs HAR-X vs GBM volatility chart,
  model evaluation table (QLIKE / Corr), SHAP driver bar chart with model
  toggle and date picker.
- `/alerts` - NLP risk alert list with monospace reader pane.
