import { useState } from 'react'

export default function QuestionAnswer({ qa, asking, onAsk }) {
  const [question, setQuestion] = useState('')

  function submit(e) {
    e.preventDefault()
    if (!question.trim()) return
    onAsk(question.trim())
  }

  return (
    <section className="panel slide-up" style={{ animationDelay: '200ms' }}>
      <h3>Ask questions</h3>
      <p className="panel-sub">
        Answers use semantic similarity to find relevant passages, then DistilBERT QA.
      </p>

      <form className="qa-form" onSubmit={submit}>
        <input
          type="text"
          placeholder='e.g. "What is the main objective of this research?"'
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={asking}
        />
        <button type="submit" className="primary-btn" disabled={asking || !question.trim()}>
          {asking ? 'Finding answer…' : 'Get Answer'}
        </button>
      </form>

      {qa && (
        <div className="answer-box fade-in">
          <p className="answer-label">Answer</p>
          <p className="answer-text">{qa.answer}</p>
          <div className="summary-meta">
            <span>Confidence: {(qa.confidence * 100).toFixed(1)}%</span>
            <span>Method: {qa.method}</span>
          </div>
          {qa.relevant_sentences?.length > 0 && (
            <details className="context-details">
              <summary>Relevant passages</summary>
              <ul>
                {qa.relevant_sentences.map((item) => (
                  <li key={item.sentence}>
                    <span className="sim-score">
                      {(item.similarity * 100).toFixed(0)}%
                    </span>
                    {item.sentence}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </section>
  )
}
