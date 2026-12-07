export default function DocumentStats({ statistics }) {
  if (!statistics) return null

  const items = [
    { label: 'Words', value: statistics.total_words },
    { label: 'Sentences', value: statistics.total_sentences },
    { label: 'Characters', value: statistics.characters },
    { label: 'Unique words', value: statistics.unique_words },
    { label: 'Paragraphs', value: statistics.paragraphs },
    { label: 'Avg. sentence', value: statistics.average_sentence_length },
  ]

  return (
    <section className="panel slide-up">
      <h3>Document statistics</h3>
      <p className="panel-sub">A quick snapshot of length and structure.</p>
      <div className="stats-row">
        {items.map((item) => (
          <div key={item.label} className="stat">
            <span className="stat-value">
              {typeof item.value === 'number'
                ? item.value.toLocaleString()
                : item.value}
            </span>
            <span className="stat-label">{item.label}</span>
          </div>
        ))}
      </div>
    </section>
  )
}
