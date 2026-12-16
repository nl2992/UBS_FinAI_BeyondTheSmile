import type { ReactNode } from 'react'

/** Inline markup: **bold** and [S1] citation chips. */
function inline(text: string, onCite: (ref: string) => void, active: string | null): ReactNode[] {
  const out: ReactNode[] = []
  const re = /\*\*(.+?)\*\*|`([^`]+)`|\[(S\d+)\]/g
  let last = 0
  let m: RegExpExecArray | null
  let k = 0
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index))
    if (m[1]) {
      out.push(
        <strong key={k++} className="font-semibold text-ink">
          {m[1]}
        </strong>,
      )
    } else if (m[2]) {
      out.push(
        <code key={k++} className="rounded bg-white/10 px-1 py-px font-mono text-[12px]">
          {m[2]}
        </code>,
      )
    } else {
      const ref = m[3]
      out.push(
        <button
          key={k++}
          onClick={() => onCite(ref)}
          className={`mx-0.5 inline-flex h-[18px] min-w-[18px] -translate-y-px items-center justify-center rounded-full px-1 text-[10px] font-semibold transition-colors ${
            active === ref
              ? 'bg-accent text-white'
              : 'bg-white/10 text-muted hover:bg-accent/30 hover:text-ink'
          }`}
          aria-label={`Source ${ref}`}
        >
          {ref.slice(1)}
        </button>,
      )
    }
    last = m.index + m[0].length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

/** Renders the small markdown subset the assistant uses: paragraphs, bullets, bold. */
function Table({
  lines,
  onCite,
  active,
}: {
  lines: string[]
  onCite: (ref: string) => void
  active: string | null
}) {
  const rows = lines
    .map((l) =>
      l
        .trim()
        .replace(/^\||\|$/g, '')
        .split('|')
        .map((c) => c.trim()),
    )
    .filter((r) => !r.every((c) => /^:?-{2,}:?$/.test(c)))
  const [head, ...body] = rows
  return (
    <div className="overflow-x-auto rounded-xl border border-edge">
      <table className="w-full text-left text-[13px]">
        <thead className="bg-white/[0.04] text-muted">
          <tr>
            {head.map((c, j) => (
              <th key={j} className="px-3 py-1.5 font-medium">
                {inline(c, onCite, active)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((r, j) => (
            <tr key={j} className="border-t border-edge">
              {r.map((c, n) => (
                <td key={n} className="px-3 py-1.5 font-mono">
                  {inline(c, onCite, active)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Renders the small markdown subset the assistant uses: paragraphs, bullets, tables, bold, code. */
export default function Answer({
  text,
  onCite,
  active,
}: {
  text: string
  onCite: (ref: string) => void
  active: string | null
}) {
  const blocks = text.split(/\n{2,}/).filter((b) => b.trim())
  return (
    <div className="space-y-3">
      {blocks.map((block, i) => {
        // Group consecutive lines by kind: table rows, bullets, plain text.
        const groups: { kind: 'table' | 'bullet' | 'text'; lines: string[] }[] = []
        for (const line of block.split('\n')) {
          const kind = line.trim().startsWith('|') ? 'table' : line.startsWith('- ') ? 'bullet' : 'text'
          const last = groups[groups.length - 1]
          if (last && last.kind === kind) last.lines.push(line)
          else groups.push({ kind, lines: [line] })
        }
        return (
          <div key={i} className="space-y-1.5">
            {groups.map((g, j) =>
              g.kind === 'table' ? (
                <Table key={j} lines={g.lines} onCite={onCite} active={active} />
              ) : g.kind === 'bullet' ? (
                <ul key={j} className="space-y-1.5">
                  {g.lines.map((b, n) => (
                    <li key={n} className="flex gap-2">
                      <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-muted" />
                      <span>{inline(b.slice(2), onCite, active)}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p key={j}>{inline(g.lines.join(' '), onCite, active)}</p>
              ),
            )}
          </div>
        )
      })}
    </div>
  )
}
