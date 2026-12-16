import { useEffect, useRef, useState } from 'react'
import {
  ApiError,
  getChatInfo,
  postChat,
  streamChat,
  type ChatInfo,
  type ChatMessage,
  type Passage,
} from '../api'
import Answer from '../components/Answer'
import { Spinner } from '../components/ui'

interface UiMessage extends ChatMessage {
  sources?: Passage[]
  tools?: string[]
}

const SUGGESTIONS = [
  'What drove CNH ATM volatility on 2025-12-16?',
  'Summarise the 2025-12-22 risk alert',
  'What did the PBOC fixing signal in late October?',
  'Why does HAR-X have a worse daily QLIKE than GARCH?',
  'How do the HAR-X and GBM forecasts differ?',
  'What does SHAP attribution tell us?',
]

const TOOL_LABEL: Record<string, string> = {
  get_forecast: 'Forecast',
  get_shap_drivers: 'SHAP drivers',
  get_sentiment: 'Sentiment',
  get_alert_text: 'Risk alert',
  search_documents: 'Document search',
}

const KIND_LABEL: Record<Passage['kind'], string> = {
  news: 'News',
  alert: 'Risk alert',
  model: 'Model results',
  method: 'Method',
}

function SourceCard({ p, active }: { p: Passage; active: boolean }) {
  return (
    <article
      id={`src-${p.ref}`}
      className={`rounded-xl border p-3 transition-colors ${
        active ? 'border-accent/60 bg-white/[0.06]' : 'border-edge bg-panel'
      }`}
    >
      <header className="mb-1.5 flex items-center gap-2 text-xs">
        <span className="inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-full bg-white/10 px-1 text-[10px] font-semibold text-ink">
          {p.ref.slice(1)}
        </span>
        <span className="font-medium text-ink">{KIND_LABEL[p.kind]}</span>
        {p.date && <span className="text-muted">{p.date}</span>}
      </header>
      <p className="mb-1 text-xs font-medium text-ink/90">{p.title}</p>
      <p className="line-clamp-5 text-xs leading-relaxed text-muted">{p.text}</p>
    </article>
  )
}

export default function Chat() {
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [input, setInput] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [info, setInfo] = useState<ChatInfo | null>(null)
  const [live, setLive] = useState<UiMessage | null>(null)
  const [activeRef, setActiveRef] = useState<string | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    getChatInfo()
      .then(setInfo)
      .catch(() => setInfo(null))
  }, [])

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, live])

  // The sources panel follows the newest answer.
  const latest = live ?? [...messages].reverse().find((m) => m.role === 'assistant') ?? null
  const sources = latest?.sources ?? []

  function cite(ref: string) {
    setActiveRef(ref)
    document.getElementById(`src-${ref}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }

  async function send(text?: string) {
    const content = (text ?? input).trim()
    if (!content || pending) return
    const next: UiMessage[] = [...messages, { role: 'user', content }]
    setMessages(next)
    setInput('')
    setPending(true)
    setError('')
    setActiveRef(null)

    const draft: UiMessage = { role: 'assistant', content: '', sources: [], tools: [] }
    setLive(draft)
    const wire: ChatMessage[] = next.map(({ role, content: c }) => ({ role, content: c }))

    let streamed = false
    try {
      await streamChat(wire, {
        onSources: (ps) => {
          draft.sources = [...(draft.sources ?? []), ...ps]
          setLive({ ...draft })
        },
        onTool: (name) => {
          draft.tools = [...(draft.tools ?? []), name]
          setLive({ ...draft })
        },
        onDelta: (t) => {
          draft.content += t
          setLive({ ...draft })
        },
        onDone: () => {
          setMessages([...next, { ...draft }])
          setLive(null)
        },
        onError: (detail) => {
          setLive(null)
          setError(detail)
        },
      })
      streamed = true
    } catch {
      setLive(null)
    }

    if (!streamed) {
      try {
        const reply = await postChat(wire)
        setMessages([...next, { role: 'assistant', content: reply }])
      } catch (e) {
        setError(
          e instanceof ApiError && e.status === 503
            ? 'The language model is not configured. Set DEEPSEEK_API_KEY.'
            : e instanceof Error
              ? e.message
              : String(e),
        )
      }
    }
    setPending(false)
  }

  const empty = messages.length === 0 && !live

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto px-6 py-6">
          {empty && (
            <div className="mx-auto mt-10 max-w-3xl">
              <h1 className="text-3xl font-semibold tracking-tight">
                Ask about CNY and CNH volatility
              </h1>
              <p className="mt-3 max-w-xl text-sm leading-relaxed text-muted">
                Answers are grounded in the news articles, the daily risk alerts, the
                out-of-sample model results and the method notes, and cite the passages they
                use. Exact figures come from the model store.
              </p>
              {info && (
                <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted">
                  <span className="rounded-full border border-edge px-2.5 py-1">
                    {info.corpus.passages} passages indexed
                  </span>
                  <span className="rounded-full border border-edge px-2.5 py-1">
                    {info.corpus.news ?? 0} news · {info.corpus.alert ?? 0} alerts ·{' '}
                    {info.corpus.model ?? 0} model results
                  </span>
                  {!info.llm && (
                    <span
                      className="rounded-full border border-accent/40 bg-accent/10 px-2.5 py-1 text-accent-ink"
                      title="Set DEEPSEEK_API_KEY to have answers written by the language model."
                    >
                      Retrieval mode: no language-model key
                    </span>
                  )}
                </div>
              )}
              <div className="mt-8 grid gap-3 sm:grid-cols-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => send(s)}
                    className="rounded-2xl border border-edge bg-panel px-4 py-3.5 text-left text-sm leading-snug text-ink transition hover:-translate-y-0.5 hover:border-accent/50 hover:bg-white/[0.04]"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="mx-auto max-w-3xl space-y-5">
            {[...messages, ...(live ? [live] : [])].map((m, i) => (
              <div key={i} className={m.role === 'user' ? 'flex justify-end' : ''}>
                {m.role === 'user' ? (
                  <div className="max-w-[80%] rounded-2xl bg-accent px-4 py-2.5 text-sm leading-relaxed text-white">
                    {m.content}
                  </div>
                ) : (
                  <div className="max-w-full text-sm leading-relaxed text-ink">
                    {(m.tools?.length ?? 0) > 0 && (
                      <div className="mb-2 flex flex-wrap gap-1.5">
                        {m.tools!.map((t, j) => (
                          <span
                            key={j}
                            className="rounded-full border border-edge px-2 py-0.5 text-[11px] text-muted"
                          >
                            Fetched: {TOOL_LABEL[t] ?? t}
                          </span>
                        ))}
                      </div>
                    )}
                    {m.content ? (
                      <Answer text={m.content} onCite={cite} active={activeRef} />
                    ) : (
                      <Spinner label="Searching the documents…" />
                    )}
                    {m === live && m.content && (
                      <span className="ml-0.5 inline-block h-3.5 w-px animate-pulse bg-ink align-middle" />
                    )}
                  </div>
                )}
              </div>
            ))}

            {error && (
              <div className="rounded-xl border border-edge bg-panel px-3.5 py-2.5 text-xs text-muted">
                <span className="mr-2 font-semibold text-ubs">Error</span>
                {error}
              </div>
            )}
          </div>
        </div>

        <div className="shrink-0 px-6 pb-5 pt-2">
          <div className="mx-auto flex max-w-3xl items-center gap-2 rounded-full border border-edge bg-panel py-1.5 pl-5 pr-1.5 focus-within:border-accent/60">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') send()
              }}
              placeholder="Ask about forecasts, drivers, news or alerts…"
              className="min-w-0 flex-1 bg-transparent text-sm text-ink outline-none placeholder:text-muted focus-visible:outline-none"
              aria-label="Message"
            />
            <button
              onClick={() => send()}
              disabled={pending || !input.trim()}
              className="rounded-full bg-accent px-5 py-2 text-sm font-semibold text-white transition active:scale-[0.98] disabled:opacity-40"
            >
              Ask
            </button>
          </div>
        </div>
      </div>

      {/* Sources panel */}
      <aside className="hidden w-80 shrink-0 flex-col border-l border-edge bg-panel/40 lg:flex">
        <h2 className="px-4 py-3.5 text-xs font-medium text-muted">
          Sources{sources.length > 0 ? ` (${sources.length})` : ''}
        </h2>
        <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto px-3 pb-4">
          {sources.length === 0 ? (
            <p className="px-1 text-xs leading-relaxed text-muted">
              The passages behind each answer appear here. Click a numbered citation to jump to
              its source.
            </p>
          ) : (
            sources.map((p) => <SourceCard key={p.ref} p={p} active={activeRef === p.ref} />)
          )}
        </div>
      </aside>
    </div>
  )
}
