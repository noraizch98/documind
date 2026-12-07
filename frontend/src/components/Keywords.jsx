export default function Keywords({ keywords = [], frequent = [] }) {
  return (
    <section className="panel slide-up" style={{ animationDelay: '80ms' }}>
      <h3>Keywords</h3>
      <p className="panel-sub">Important terms ranked with TF-IDF.</p>
      <div className="keyword-list">
        {keywords.length === 0 && <p className="muted">No keywords extracted.</p>}
        {keywords.map((word) => (
          <span key={word} className="keyword">
            {word}
          </span>
        ))}
      </div>

      {frequent.length > 0 && (
        <>
          <h4 className="subhead">Most frequent words</h4>
          <ul className="freq-list">
            {frequent.map((item) => (
              <li key={item.word}>
                <span>{item.word}</span>
                <span className="freq-count">{item.count}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}
