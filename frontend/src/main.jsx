import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import {
  uploadDocument,
  summarizeDocument,
  askQuestion,
  getErrorMessage,
} from './services/api'

function Root() {
  const [session, setSession] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [summary, setSummary] = useState(null)
  const [summarizing, setSummarizing] = useState(false)
  const [qa, setQa] = useState(null)
  const [asking, setAsking] = useState(false)

  async function handleUpload(file) {
    setError('')
    setLoading(true)
    setSummary(null)
    setQa(null)
    try {
      const data = await uploadDocument(file)
      setSession(data)
    } catch (err) {
      setError(getErrorMessage(err))
      setSession(null)
    } finally {
      setLoading(false)
    }
  }

  async function handleSummarize(method, summaryLength) {
    if (!session?.session_id) return
    setError('')
    setSummarizing(true)
    try {
      const data = await summarizeDocument(session.session_id, method, summaryLength)
      setSummary(data)
    } catch (err) {
      setError(getErrorMessage(err))
    } finally {
      setSummarizing(false)
    }
  }

  async function handleAsk(question) {
    if (!session?.session_id) return
    setError('')
    setAsking(true)
    try {
      const data = await askQuestion(session.session_id, question)
      setQa(data)
    } catch (err) {
      setError(getErrorMessage(err))
    } finally {
      setAsking(false)
    }
  }

  function handleReset() {
    setSession(null)
    setSummary(null)
    setQa(null)
    setError('')
  }

  return (
    <App
      session={session}
      loading={loading}
      error={error}
      summary={summary}
      summarizing={summarizing}
      qa={qa}
      asking={asking}
      onUpload={handleUpload}
      onSummarize={handleSummarize}
      onAsk={handleAsk}
      onReset={handleReset}
    />
  )
}

createRoot(document.getElementById('root')).render(<Root />)
