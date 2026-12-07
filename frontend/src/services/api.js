import axios from 'axios'

// Same origin when the API serves the app (phone / QR). Set VITE_API_URL to override.
const API_BASE = import.meta.env.VITE_API_URL || ''

const api = axios.create({
  baseURL: API_BASE,
  timeout: 600000, // large uploads and first model load
})

export async function uploadDocument(file) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post('/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function summarizeDocument(sessionId, method = 'auto', summaryLength = 'medium') {
  const { data } = await api.post('/summarize', {
    session_id: sessionId,
    method,
    summary_length: summaryLength,
  })
  return data
}

export async function askQuestion(sessionId, question) {
  const { data } = await api.post('/ask', {
    session_id: sessionId,
    question,
  })
  return data
}

export function getDownloadUrl(sessionId) {
  return `${API_BASE}/download/${sessionId}`
}

export function getErrorMessage(error) {
  if (error?.response?.data?.detail) {
    const detail = error.response.data.detail
    return typeof detail === 'string' ? detail : JSON.stringify(detail)
  }
  if (error?.message === 'Network Error') {
    return 'Cannot reach the backend. Make sure FastAPI is running on port 8000.'
  }
  return error?.message || 'Something went wrong.'
}
