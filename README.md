# AI-Powered Document Summarization and Question Answering System

**DocuMind** — upload PDF / DOCX / TXT files, extract keywords and statistics, generate AI summaries, and ask natural-language questions grounded in the document.

The phone-friendly online app is `streamlit_app.py`. Streamlit Community Cloud runs that file from this repository. On the free cloud app, summaries and answers use the extractive NLP path (NLTK and TF-IDF), which does not download the large BART model.

## Full documentation (proposal, research, modules, testing)

See the **[`docs/`](docs/)** folder:

| Document | Contents |
|----------|----------|
| [docs/01_PROJECT_PROPOSAL.md](docs/01_PROJECT_PROPOSAL.md) | Formal project proposal |
| [docs/02_TECHNICAL_DOCUMENTATION.md](docs/02_TECHNICAL_DOCUMENTATION.md) | How it was built + every file |
| [docs/03_RESEARCH_AND_LITERATURE.md](docs/03_RESEARCH_AND_LITERATURE.md) | Research & citations |
| [docs/04_SYSTEM_MODULES_AND_TECHNIQUES.md](docs/04_SYSTEM_MODULES_AND_TECHNIQUES.md) | Modules, techniques, strategies |
| [docs/05_TESTING_REPORT.md](docs/05_TESTING_REPORT.md) | Testing report |
| [docs/README.md](docs/README.md) | Documentation index |

## Stack

| Layer | Tech |
|-------|------|
| Frontend | React + Vite + Axios |
| Backend | Python FastAPI |
| NLP | NLTK, scikit-learn (TF-IDF) |
| Summarization | Extractive scoring + BART (`facebook/bart-large-cnn`) |
| Q&A | Sentence Transformers + DistilBERT SQuAD |

## Project structure

```
backend/
  main.py              # FastAPI endpoints
  document_reader.py   # PDF / DOCX / TXT extraction
  text_processor.py    # Cleaning, tokenization, stop-words
  analyzer.py          # Stats + TF-IDF keywords
  summarizer.py        # Extractive + abstractive summarization
  qa_system.py         # Semantic similarity + QA
  requirements.txt
frontend/
  src/
    App.jsx
    components/
    services/api.js
```

## Setup

### 1. Backend

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

First run downloads NLTK data and (on first summarize/ask) Hugging Face models. That can take several minutes and needs disk space / RAM. If BART or DistilBERT cannot load, the API automatically falls back to extractive summarization and TF-IDF / embedding-based answers.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173**

The frontend calls the API on the same address. Set `VITE_API_URL` only if the API is hosted somewhere else.

## API

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Health / endpoint list |
| `POST` | `/upload` | Upload file → extract + analyze |
| `POST` | `/summarize` | `{ session_id, method, summary_length }` |
| `POST` | `/ask` | `{ session_id, question }` |
| `GET` | `/download/{session_id}` | Download summary as `.txt` |

**Summarize methods:** `auto` | `extractive` | `abstractive`  
**Lengths:** `short` | `medium` | `detailed`

## Usage flow

1. Upload a PDF, DOCX, or TXT (max 200 MB).
2. Review statistics and TF-IDF keywords.
3. Generate a summary (try Extractive first for a fast result).
4. Ask questions such as *“What is the main objective?”*
5. Download the summary when ready.

## Notes

- No database in v1 — sessions live in memory on the server.
- Scanned/image-only PDFs need OCR (not included).
- Transformer models are memory-heavy; use extractive mode on low-RAM machines.
- Temporary uploads are processed in memory and not written to disk permanently.

## Security (v1)

- File type whitelist: `.pdf`, `.docx`, `.txt`
- 200 MB size limit
- Empty / corrupt files rejected with clear errors
