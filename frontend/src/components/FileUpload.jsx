import { useRef, useState } from 'react'

const ALLOWED = ['.pdf', '.docx', '.txt']

export default function FileUpload({ onUpload, loading }) {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const [localError, setLocalError] = useState('')

  function validate(selected) {
    if (!selected) return false
    const name = selected.name.toLowerCase()
    const ok = ALLOWED.some((ext) => name.endsWith(ext))
    if (!ok) {
      setLocalError('Please choose a PDF, DOCX, or TXT file.')
      return false
    }
    if (selected.size > 200 * 1024 * 1024) {
      setLocalError('File must be 200 MB or smaller.')
      return false
    }
    setLocalError('')
    return true
  }

  function pick(selected) {
    if (validate(selected)) setFile(selected)
    else setFile(null)
  }

  function onDrop(e) {
    e.preventDefault()
    setDragOver(false)
    const dropped = e.dataTransfer.files?.[0]
    pick(dropped)
  }

  function submit(e) {
    e.preventDefault()
    if (!file) {
      setLocalError('Select a document first.')
      return
    }
    onUpload(file)
  }

  return (
    <form className="upload-panel" onSubmit={submit}>
      <div
        className={`dropzone ${dragOver ? 'is-over' : ''} ${file ? 'has-file' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click()
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.docx,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain"
          hidden
          onChange={(e) => pick(e.target.files?.[0])}
        />
        <p className="drop-title">{file ? file.name : 'Drop your document here'}</p>
        <p className="drop-hint">
          {file
            ? `${file.size >= 1024 * 1024
                ? `${(file.size / (1024 * 1024)).toFixed(1)} MB`
                : `${(file.size / 1024).toFixed(1)} KB`} · click to change`
            : 'PDF, DOCX, or TXT · up to 200 MB'}
        </p>
      </div>

      {localError && <p className="error-banner">{localError}</p>}

      <button type="submit" className="primary-btn" disabled={loading || !file}>
        {loading ? 'Analyzing document…' : 'Analyze Document'}
      </button>
    </form>
  )
}
