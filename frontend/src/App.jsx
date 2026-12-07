import FileUpload from './components/FileUpload'
import DocumentStats from './components/DocumentStats'
import Keywords from './components/Keywords'
import Summary from './components/Summary'
import QuestionAnswer from './components/QuestionAnswer'
import DocumentScene from './components/DocumentScene'
import './index.css'

export default function App({
  session,
  loading,
  error,
  summary,
  summarizing,
  qa,
  asking,
  onUpload,
  onSummarize,
  onAsk,
  onReset,
}) {
  const hasDoc = Boolean(session?.session_id)

  return (
    <div className={`app ${hasDoc ? '' : 'app-home'}`}>
      <div className="bg-grid" aria-hidden="true">
        <span className="orb orb-a" />
        <span className="orb orb-b" />
        <span className="orb orb-c" />
      </div>

      <header className="topbar">
        <div className="brand-mark" onClick={onReset} role="button" tabIndex={0}>
          <span className="brand-logo" aria-hidden="true">
            <span className="logo-ring" />
            <span className="logo-spark" />
            <span className="logo-spin">
              <svg viewBox="0 0 64 64">
                <defs>
                  <linearGradient id="documind-logo" x1="16" y1="8" x2="52" y2="58" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor="#ff8a62" />
                    <stop offset="46%" stopColor="#7c5cff" />
                    <stop offset="100%" stopColor="#14b8a6" />
                  </linearGradient>
                  <linearGradient id="documind-fold" x1="40" y1="8" x2="54" y2="22" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor="#fff" />
                    <stop offset="100%" stopColor="#ffe08a" />
                  </linearGradient>
                </defs>
                <rect x="12" y="14" width="30" height="38" rx="7" fill="#ffe08a" transform="rotate(-12 27 33)" />
                <rect x="18" y="8" width="32" height="44" rx="8" fill="url(#documind-logo)" />
                <path d="M38 8h6a6 6 0 0 1 6 6v6H42a4 4 0 0 1-4-4V8z" fill="url(#documind-fold)" />
                <rect x="25" y="22" width="17" height="2.6" rx="1.3" fill="#fff" />
                <rect x="25" y="28.5" width="14" height="2.6" rx="1.3" fill="#fff" opacity="0.9" />
                <rect x="25" y="35" width="11" height="2.6" rx="1.3" fill="#fff" opacity="0.75" />
                <circle cx="33.5" cy="43.5" r="4.2" fill="#fff" />
                <path d="M33.5 40.2l.7 1.7 1.8.2-1.4 1.2.4 1.8-1.5-.9-1.5.9.4-1.8-1.4-1.2 1.8-.2z" fill="#7c5cff" />
              </svg>
            </span>
          </span>
          <span className="brand-name">DocuMind</span>
        </div>
        {hasDoc && (
          <button type="button" className="ghost-btn" onClick={onReset}>
            New document
          </button>
        )}
      </header>

      <main>
        <div className={`stage ${hasDoc ? 'is-workspace' : ''}`}>
        {!hasDoc ? (
          <section className="hero">
            <p className="brand-hero">DocuMind</p>
            <h1>Understand long documents in minutes, not hours.</h1>
            <p className="lede">
              Upload a PDF, DOCX, or TXT file. Get keywords, an AI summary, and answers
              grounded in your document.
            </p>
            <ul className="color-pills">
              <li>Keywords</li>
              <li>AI summary</li>
              <li>Ask questions</li>
            </ul>
            <FileUpload onUpload={onUpload} loading={loading} />
            {error && <p className="error-banner">{error}</p>}
          </section>
        ) : (
          <div className="workspace fade-in">
            <section className="doc-banner">
              <div>
                <p className="eyebrow">Analyzed document</p>
                <h2>{session.filename}</h2>
              </div>
              {error && <p className="error-banner">{error}</p>}
            </section>

            <DocumentStats statistics={session.statistics} />
            <Keywords
              keywords={session.keywords}
              frequent={session.most_frequent_words}
            />
            <Summary
              summary={summary}
              summarizing={summarizing}
              sessionId={session.session_id}
              onSummarize={onSummarize}
            />
            <QuestionAnswer
              qa={qa}
              asking={asking}
              onAsk={onAsk}
            />
          </div>
        )}
        <DocumentScene merging={loading} />
        </div>
      </main>

      <footer className="site-footer">
        <span>NLP · Text Mining · Transformers</span>
        <span>Extract · Summarize · Ask</span>
      </footer>
    </div>
  )
}
