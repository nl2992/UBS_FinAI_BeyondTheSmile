import type { ReactNode } from 'react'

/** Inline markup: **bold** and [S1] citation chips. */
function inline(text: string, onCite: (ref: string) => void, active: string | null): ReactNode[] {
  const out: ReactNode[] = []
  const re = /\*\*(.+?)\*\*|\[(S\d+)\]/g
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
    } else {
      const ref = m[2]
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
        const lines = block.split('\n')
        const bullets = lines.filter((l) => l.startsWith('- '))
        const head = lines.filter((l) => !l.startsWith('- '))
        return (
          <div key={i} className="space-y-1.5">
            {head.length > 0 && <p>{inline(head.join(' '), onCite, active)}</p>}
            {bullets.length > 0 && (
              <ul className="space-y-1.5">
                {bullets.map((b, j) => (
                  <li key={j} className="flex gap-2">
                    <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-muted" />
                    <span>{inline(b.slice(2), onCite, active)}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )
      })}
    </div>
  )
}
