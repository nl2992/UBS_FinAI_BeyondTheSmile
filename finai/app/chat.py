"""Grounded chat: retrieval over the project documents plus tool calls into the model store.

Every turn starts with retrieval: the passages most relevant to the question are
numbered S1, S2, ... and handed to the model, which must cite them. Exact numbers
(forecasts, SHAP values, sentiment) come only from tool calls into
finai/app/data_access.py, mirroring the "write only from this data" discipline
used for the risk-alert generation in finai/pipeline/alerts.py.

Without a DEEPSEEK_API_KEY the same retrieval runs on its own and the reply lists
the evidence it found instead of a written answer.
"""
from __future__ import annotations

import json
import re
import time

from ..pipeline.llm_client import DEFAULT_MODEL, get_client
from . import data_access as da
from . import retrieval

SYSTEM_PROMPT = (
    "You are FinAI, a USD/CNY & USD/CNH FX volatility research assistant. "
    "You are given numbered source passages (S1, S2, ...) retrieved from the "
    "project's news articles, generated risk alerts, model results and method "
    "notes. Base every qualitative claim on those passages and cite them inline "
    "as [S1]. If you need other evidence, call search_documents. Always call a "
    "data tool to fetch numbers -- never state a figure you have not just "
    "retrieved from a passage or a tool call. If the sources do not cover the "
    "question, say so plainly instead of guessing. Keep answers concise and "
    "quote the exact dates, factors and numbers you were given."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Get realized RV and HAR-X/GBM forecasted RV for a given date and factor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "factor": {"type": "string", "description": "e.g. CNH_ATM_PC1"},
                },
                "required": ["date", "factor"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shap_drivers",
            "description": "Get the top SHAP feature attributions for a given date/factor/model (HAR-X or GBM).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "factor": {"type": "string"},
                    "model": {"type": "string", "enum": ["HAR-X", "GBM"]},
                },
                "required": ["date", "factor"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sentiment",
            "description": "Get FinBERT news sentiment (label, score, confidence) for a given date.",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string"}},
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_alert_text",
            "description": "Get the full generated UBS-style risk alert text for a given panel date.",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string"}},
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the news articles, risk alerts, model results and method notes for passages relevant to a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

TOOL_IMPL = {
    "get_forecast": lambda date, factor: da.get_forecast(date, factor),
    "get_shap_drivers": lambda date, factor, model="HAR-X": da.get_shap_drivers(date, factor, model),
    "get_sentiment": lambda date: da.get_sentiment(date),
    "get_alert_text": lambda date: da.get_alert_text(date),
}

BUDGET_MSG = "I couldn't resolve this within the tool-call budget -- try narrowing the date/factor."


class Sources:
    """Numbers the passages of one turn S1, S2, ... in the order they are first used."""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self._seen: dict[str, str] = {}

    def add(self, passages: list[retrieval.Passage]) -> list[dict]:
        """Register passages; return only the ones not seen before this call."""
        fresh = []
        for p in passages:
            if p.pid in self._seen:
                continue
            ref = f"S{len(self.items) + 1}"
            self._seen[p.pid] = ref
            item = {**p.public(), "ref": ref}
            self.items.append(item)
            fresh.append(item)
        return fresh

    def ref(self, pid: str) -> str:
        return self._seen[pid]


def _context_message(items: list[dict]) -> str:
    if not items:
        return "No passages matched this question. Say what you can from tool calls, or that the sources do not cover it."
    lines = ["Retrieved passages:"]
    for it in items:
        when = f", {it['date']}" if it["date"] else ""
        lines.append(f"[{it['ref']}] ({it['kind']}{when}) {it['title']}: {it['text']}")
    return "\n".join(lines)


def _search_tool(sources: Sources):
    def run(query: str) -> dict:
        fresh = sources.add(retrieval.search(query, 4))
        hits = [sources.items[int(f['ref'][1:]) - 1] for f in fresh] or sources.items[-4:]
        return {"passages": [{"ref": h["ref"], "kind": h["kind"], "date": h["date"], "text": h["text"]} for h in hits]}

    return run


def _turn(history: list[dict], user_message: str, max_tool_hops: int):
    """Shared generator: yields ("sources", list), ("tool", name), ("delta", text), ("done", None)."""
    client = get_client()
    sources = Sources()
    fresh = sources.add(retrieval.search(user_message, 4))
    if fresh:
        yield ("sources", fresh)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history
    messages.append({"role": "user", "content": f"{_context_message(sources.items)}\n\nQuestion: {user_message}"})
    impl = {**TOOL_IMPL, "search_documents": _search_tool(sources)}

    for _ in range(max_tool_hops):
        resp = client.chat.completions.create(
            model=DEFAULT_MODEL, messages=messages, tools=TOOLS, temperature=0.1
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            yield ("delta", msg.content or "")
            yield ("done", None)
            return

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })

        for tc in msg.tool_calls:
            name = tc.function.name
            yield ("tool", name)
            before = len(sources.items)
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = impl[name](**args)
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            if len(sources.items) > before:
                yield ("sources", sources.items[before:])
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    yield ("delta", BUDGET_MSG)
    yield ("done", None)


def run_chat_turn(history: list[dict], user_message: str, max_tool_hops: int = 4) -> str:
    """history: list of {"role": "user"|"assistant", "content": str} (no tool
    messages persisted across turns -- each turn resolves its own tool calls)."""
    return "".join(
        payload for kind, payload in _turn(history, user_message, max_tool_hops) if kind == "delta"
    )


def run_chat_turn_stream(history: list[dict], user_message: str, max_tool_hops: int = 4):
    """Generator variant of run_chat_turn for streaming SSE responses.

    Yields:
        ("sources", [dict])   - numbered passages the answer may cite
        ("tool", name)        - for each tool call resolved during the hop loop
        ("delta", text_chunk) - the answer text
        ("done", None)        - terminal signal
    """
    yield from _turn(history, user_message, max_tool_hops)


# --- Retrieval-only mode (no language-model key) -----------------------------

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DEFAULT_FACTOR = "CNH_ATM_PC1"


def _snippet(text: str, n: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def _snapshot(question: str) -> str | None:
    """If the question names a date, report that day's forecasts and HAR-X drivers."""
    dates = _DATE.findall(question)
    if not dates:
        return None
    date = dates[-1]
    factors = da.available_factors()
    low = question.lower()
    factor = next((f for f in factors if f.lower() in low), None) or (
        DEFAULT_FACTOR if DEFAULT_FACTOR in factors else (factors[0] if factors else None)
    )
    if not factor:
        return None
    fc = da.get_forecast(date, factor)
    if "error" in fc:
        return None
    line = (
        f"**Model snapshot: {factor} on {date}.** Realized volatility {fc['rv_realized']:.3f}, "
        f"HAR-X forecast {fc['rv_forecast_harx']:.3f}, GBM forecast {fc['rv_forecast_gbm']:.3f}."
    )
    sh = da.get_shap_drivers(date, factor, "HAR-X")
    if "drivers" in sh:
        drivers = ", ".join(f"{d['feature']} {d['shap_value']:+.2f}" for d in sh["drivers"][:4])
        line += f" Largest HAR-X drivers: {drivers}."
    return line


def run_offline_turn_stream(history: list[dict], user_message: str):
    """Same events as run_chat_turn_stream, with no LLM: lists the retrieved evidence."""
    sources = Sources()
    fresh = sources.add(retrieval.search(user_message, 4))
    yield ("mode", "retrieval")
    if fresh:
        yield ("sources", fresh)

    parts = [
        "No language-model key is configured, so this is the evidence retrieved for your "
        "question rather than a written answer."
    ]
    snap = _snapshot(user_message)
    if snap:
        parts.append(snap)
    if sources.items:
        bullets = [f"- {_snippet(it['text'])} [{it['ref']}]" for it in sources.items]
        parts.append("**Most relevant passages**\n" + "\n".join(bullets))
    elif not snap:
        parts.append("Nothing in the news, alerts or model results matched that question.")

    text = "\n\n".join(parts)
    for i in range(0, len(text), 48):
        yield ("delta", text[i : i + 48])
        time.sleep(0.012)
    yield ("done", None)
