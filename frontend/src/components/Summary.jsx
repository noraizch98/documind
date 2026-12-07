import { useState } from 'react'
import { getDownloadUrl } from '../services/api'

function toSummaryPoints(summary) {
  if (Array.isArray(summary?.points) && summary.points.length) {
    return summary.points.map((point) => String(point).trim()).filter(Boolean)
  }
  const text = summary?.summary
  if (!text) return []
  return text
    .split(/\n+|(?<=[.!?])\s+/)
    .map((line) => line.replace(/^[-•*]\s+/, '').trim())
    .filter(Boolean)
}

export default function Summary({ summary, summarizing, sessionId, onSummarize }) {
  const [method, setMethod] = useState('extractive')
  const [length, setLength] = useState('medium')
  const points = toSummaryPoints(summary)

  return (
    <section className="panel slide-up" style={{ animationDelay: '140ms' }}>
      <h3>AI summary</h3>
      <p className="panel-sub">
        Key sentences taken straight from your document. The AI rewrite is optional and slower.
      </p>

      <div className="controls">
        <label>
          Method
          <select value={method} onChange={(e) => setMethod(e.target.value)}>
            <option value="extractive">From the document (fast)</option>
            <option value="abstractive">AI rewrite (slower)</option>
          </select>
        </label>
        <label>
          Length
          <select value={length} onChange={(e) => setLength(e.target.value)}>
            <option value="short">Short</option>
            <option value="medium">Medium</option>
            <option value="detailed">Detailed</option>
          </select>
        </label>
        <button
          type="button"
          className="primary-btn"
          disabled={summarizing}
          onClick={() => onSummarize(method, length)}
        >
          {summarizing ? 'Generating…' : 'Generate Summary'}
        </button>
      </div>

      {points.length > 0 && (
        <div className="summary-box fade-in">
          <div className="summary-meta">
            <span>Method: {summary.method}</span>
            <span>
              {summary.summary_word_count} / {summary.original_word_count} words
            </span>
          </div>
          <ul className="summary-points">
            {points.map((point, index) => (
              <li key={`${index}-${point.slice(0, 32)}`}>{point}</li>
            ))}
          </ul>
          <a
            className="secondary-btn"
            href={getDownloadUrl(sessionId)}
            download
          >
            Download summary (.txt)
          </a>
        </div>
      )}
    </section>
  )
}
