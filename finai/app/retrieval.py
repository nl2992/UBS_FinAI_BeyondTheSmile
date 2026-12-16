"""Retrieval over the project's own documents (the "R" in the chat's RAG).

The corpus is built from four sources, all local:

* news: the cleaned news articles in datasets/news/cleaned
* alert: the generated risk alerts in outputs/risk_alerts
* model: per-factor out-of-sample results from the model store
* method: short definitions of the models and metrics

Ranking is BM25 with a small boost for passages whose date matches a date in
the query. It is pure Python, so the corpus needs no embedding model or index
service, and the whole thing loads in a few milliseconds.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from . import data_access as da

ROOT = Path(__file__).resolve().parents[2]
NEWS_CLEAN = ROOT / "datasets" / "news" / "cleaned"
NEWS_RAW = ROOT / "datasets" / "news" / "raw"

TOKEN = re.compile(r"\d{4}-\d{2}-\d{2}|[a-z0-9_]+")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
STOP = frozenset(
    "a an and are as at be by for from has have how in is it of on or that the this to was "
    "were what when which why with did does do me my about tell".split()
)

METHOD_TEXT = [
    (
        "HAR-X forecaster",
        "HAR-X is a heterogeneous autoregressive model of realized volatility with macro "
        "regressors. It is refit on a rolling window with no look-ahead, so each forecast uses "
        "only information available on the forecast date. Its SHAP attributions are exact for a "
        "linear model.",
    ),
    (
        "GBM forecaster",
        "The GBM is a LightGBM regressor trained on the same design matrix as HAR-X, also on a "
        "rolling window. Its SHAP values come from TreeExplainer, which lets the two models be "
        "compared driver by driver.",
    ),
    (
        "PCA volatility factors",
        "The implied-volatility surface is compressed into principal-component factors such as "
        "CNH_ATM_PC1, one set per block (ATM, 25-delta and 10-delta risk reversals and "
        "butterflies). The PCA is fit on the in-sample window only.",
    ),
    (
        "QLIKE and correlation",
        "QLIKE is the loss used to rank volatility forecasts, and lower is better. The "
        "evaluation also reports the correlation between forecast and realized volatility, at "
        "daily and weekly horizons. A model can have a worse daily QLIKE than simple baselines "
        "and still track weekly moves more closely.",
    ),
    (
        "SHAP attribution",
        "SHAP values split each forecast into contributions from individual drivers, such as "
        "the previous week's realized volatility, Brent returns, the VIX change or the China-US "
        "yield differential. A positive value pushes the forecast up, a negative value pushes "
        "it down.",
    ),
]


@dataclass
class Passage:
    pid: str
    kind: str  # news | alert | model | method
    title: str
    date: str | None
    text: str

    def public(self) -> dict:
        d = asdict(self)
        d["id"] = d.pop("pid")
        return d


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


_ALERT_HEADER = re.compile(
    r"^(UBS Professional Risk Alerts? - Panel Date:|DOC:|Professional Risk Alert|UBS Professional Risk Alert|Date:).*$",
    flags=re.M,
)


def _clean(text: str) -> str:
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"^[=\-]{5,}$", "", text, flags=re.M)
    return _ALERT_HEADER.sub("", text).strip()


def _chunks(text: str, limit: int = 650) -> list[str]:
    """Pack paragraphs into chunks of roughly `limit` characters."""
    out: list[str] = []
    cur = ""
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if cur and len(cur) + len(para) > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur} {para}".strip()
    if cur:
        out.append(cur)
    return out


def _news_dates() -> dict[str, str]:
    dates: dict[str, str] = {}
    for p in NEWS_RAW.glob("news*_*.txt"):
        m = re.match(r"(news\d+)_(\d{4}-\d{2}-\d{2})", p.name)
        if m:
            dates[m.group(1)] = m.group(2)
    return dates


def _build() -> list[Passage]:
    passages: list[Passage] = []

    dates = _news_dates()
    for p in sorted(NEWS_CLEAN.glob("news*.txt")):
        key = p.stem.split("_")[0]
        text = p.read_text(encoding="utf-8", errors="ignore")
        headline = " ".join(text.split())[:90].rsplit(" ", 1)[0]
        for i, chunk in enumerate(_chunks(text), 1):
            passages.append(Passage(f"{p.stem}:{i}", "news", f"News: {headline}…", dates.get(key), chunk))

    for p in da.list_alert_files():
        date = p.stem.replace("risk_alert_", "")
        body = _clean(p.read_text(encoding="utf-8", errors="ignore"))
        for i, chunk in enumerate(_chunks(body), 1):
            passages.append(Passage(f"{p.stem}:{i}", "alert", f"Risk alert {date}", date, chunk))

    ev = da.model_eval()
    if not ev.empty:
        for factor, g in ev.groupby("factor"):
            g = g.sort_values("QLIKE_daily")
            parts = [
                f"{r.model}: daily QLIKE {r.QLIKE_daily:.3f}, weekly QLIKE {r.QLIKE_week:.3f}, "
                f"daily corr {r.Corr_daily:.3f}, weekly corr {r.Corr_week:.3f}"
                for r in g.itertuples()
            ]
            n = int(g["n_oos"].iloc[0])
            text = f"Out-of-sample results for {factor} over {n} days. " + "; ".join(parts) + "."
            passages.append(Passage(f"eval:{factor}", "model", f"Model results: {factor}", None, text))

    for i, (title, text) in enumerate(METHOD_TEXT, 1):
        passages.append(Passage(f"method:{i}", "method", title, None, text))
    return passages


class Index:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.tf = [Counter(_tokens(f"{p.title} {p.text} {p.date or ''}")) for p in passages]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(passages)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 4) -> list[Passage]:
        q = _tokens(query)
        want_dates = set(DATE.findall(query))
        scored: list[tuple[float, int]] = []
        for i, p in enumerate(self.passages):
            score = 0.0
            for t in q:
                f = self.tf[i].get(t, 0)
                if f:
                    score += self.idf.get(t, 0.0) * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * self.len[i] / self.avg))
            if p.date in want_dates:
                score += 2.0
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: -s[0])
        top = [self.passages[i] for _, i in scored[:k]]
        return self._with_all_factors(top, query)

    def _with_all_factors(self, top: list[Passage], query: str) -> list[Passage]:
        """Model results are one passage per factor. A general model question needs all of
        them, otherwise the answer silently covers whichever factors happened to rank."""
        if not any(p.pid.startswith("eval:") for p in top):
            return top
        low = query.lower()
        evals = [p for p in self.passages if p.pid.startswith("eval:")]
        named = {p.pid for p in evals if p.pid.split(":", 1)[1].lower() in low}
        if named:  # the question names a factor: keep only that factor's results
            return [p for p in top if not p.pid.startswith("eval:") or p.pid in named]
        have = {p.pid for p in top}
        return top + [p for p in evals if p.pid not in have]


@lru_cache(maxsize=1)
def get_index() -> Index:
    return Index(_build())


def search(query: str, k: int = 4) -> list[Passage]:
    return get_index().search(query, k)


def corpus_summary() -> dict:
    kinds = Counter(p.kind for p in get_index().passages)
    return {"passages": sum(kinds.values()), **{k: v for k, v in sorted(kinds.items())}}
