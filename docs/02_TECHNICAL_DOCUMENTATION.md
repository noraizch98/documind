# Technical Documentation — How DocuMind Was Built

This document explains **how the system was developed**, **what each file does**, **which libraries/modules were used**, and **which techniques and strategies** power the application.

---

## 1. Development Approach

The project was built in layers, matching a staged academic workflow:

| Phase | What was built | Why |
|-------|----------------|-----|
| 1 | FastAPI skeleton + CORS | Prove API server works (`GET /`) |
| 2 | `document_reader.py` | Extract text independently of AI |
| 3 | `text_processor.py` + `analyzer.py` | Classical NLP / text mining first |
| 4 | Extractive summarizer | Fast baseline without GPU/models |
| 5 | Abstractive BART path | Upgrade when Transformers available |
| 6 | Semantic Q&A + DistilBERT | Intelligent answers beyond keyword search |
| 7 | React frontend | Upload → stats → summary → Q&A UX |
| 8 | Integration + fallbacks | System remains usable if models fail |

### Design strategies used

1. **Modular architecture** — each concern is a separate Python file (reader, processor, analyzer, summarizer, QA).  
2. **Pretrained models, not training from scratch** — BART, DistilBERT, MiniLM are loaded via Hugging Face.  
3. **Lazy loading** — heavy models load only on first summarize/ask request.  
4. **Graceful degradation** — if Transformers are missing, extractive summary + TF-IDF similarity still work.  
5. **Session-based API** — upload once, reuse `session_id` for summarize/ask (no database in v1).  
6. **Chunking for long text** — documents are split into word-bounded chunks before BART.  
7. **Security basics** — extension whitelist, 10 MB size limit, reject empty/corrupt files.  
8. **Client–server separation** — React never runs NLP; all AI stays on the Python backend.

---

## 2. Complete Project Structure

```
New folder/
├── README.md                          # Quick start guide
├── sample_document.txt                # Test document for demos
├── .gitignore
├── docs/                              # Full documentation (this folder)
│   ├── 01_PROJECT_PROPOSAL.md
│   ├── 02_TECHNICAL_DOCUMENTATION.md  # ← you are here
│   ├── 03_RESEARCH_AND_LITERATURE.md
│   ├── 04_SYSTEM_MODULES_AND_TECHNIQUES.md
│   └── 05_TESTING_REPORT.md
├── backend/
│   ├── main.py                        # FastAPI app + endpoints
│   ├── document_reader.py             # PDF / DOCX / TXT extraction
│   ├── text_processor.py              # Cleaning, tokenize, stop words
│   ├── analyzer.py                    # Stats + TF-IDF keywords
│   ├── summarizer.py                  # Extractive + BART summary
│   ├── qa_system.py                   # Embeddings + DistilBERT QA
│   ├── requirements.txt
│   └── venv/                          # Python virtual environment
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── main.jsx                   # React entry + state wiring
        ├── App.jsx                    # Layout / page composition
        ├── index.css                  # Visual design system
        ├── services/api.js            # Axios API client
        └── components/
            ├── FileUpload.jsx
            ├── DocumentStats.jsx
            ├── Keywords.jsx
            ├── Summary.jsx
            └── QuestionAnswer.jsx
```

---

## 3. Backend File-by-File Explanation

### 3.1 `backend/main.py` — API Gateway

**Role:** Application entry point. Creates the FastAPI app, enables CORS for the React frontend, defines request models, and exposes REST endpoints.

**What it does:**

| Endpoint | Method | Behavior |
|----------|--------|----------|
| `/` | GET | Health / API description |
| `/health` | GET | Simple health check |
| `/upload` | POST | Accept file → extract → analyze → create session |
| `/analyze-text` | POST | Optional paste-text analysis |
| `/summarize` | POST | Summarize text for a session |
| `/ask` | POST | Answer a question for a session |
| `/download/{session_id}` | GET | Download summary as `.txt` |
| `/session/{session_id}` | DELETE | Clear session memory |

**Key strategy — in-memory sessions**

```text
upload → session_id → { filename, text, analysis, summary }
```

No MongoDB/SQL in v1. The frontend keeps `session_id` and sends it with later requests.

**Modules imported:** FastAPI, CORSMiddleware, Pydantic, plus local modules `document_reader`, `analyzer`, `summarizer`, `qa_system`, `text_processor`.

---

### 3.2 `backend/document_reader.py` — Document Extraction

**Role:** Convert uploaded binary files into plain text.

**Flow:**

```text
Uploaded bytes
   ├─ .pdf  → PyPDF2.PdfReader → page.extract_text() → join pages
   ├─ .docx → python-docx Document → paragraph texts
   └─ .txt  → decode utf-8 / utf-16 / latin-1
```

**Techniques / strategies:**

- Extension validation (whitelist)  
- Max size 10 MB  
- Empty-text rejection (e.g. scanned PDFs with no text layer)  
- Safe error type: `DocumentExtractionError` mapped to HTTP 400  

**Libraries:** `PyPDF2`, `python-docx`, Python `io` / `pathlib`

---

### 3.3 `backend/text_processor.py` — NLP Preprocessing

**Role:** Clean and structure raw text for mining and scoring.

**Pipeline:**

```text
Raw text
  → clean whitespace / null bytes
  → lowercase
  → remove noisy special characters
  → word tokenization (NLTK)
  → sentence tokenization (NLTK)
  → stop-word removal
  → filtered token list
```

**Techniques:**

- Tokenization (word + sentence)  
- Stop-word filtering (English NLTK stopwords)  
- Normalization (lowercase, punctuation handling)  
- Lazy NLTK data download (`punkt`, `punkt_tab`, `stopwords`)  

**Libraries:** `nltk` (`word_tokenize`, `sent_tokenize`, `stopwords`)

---

### 3.4 `backend/analyzer.py` — Text Mining & Statistics

**Role:** Produce document statistics, frequent words, and top keywords.

**Statistics computed:**

- Total words, sentences, characters  
- Unique words, paragraph count  
- Average sentence length  
- Most frequent content words  

**Keyword technique — TF-IDF**

TF-IDF (Term Frequency–Inverse Document Frequency) ranks terms that are important in this document relative to a collection of “pseudo-documents” (here: individual sentences).

```text
Sentences as documents
        ↓
TfidfVectorizer (unigrams + bigrams, English stop words)
        ↓
Sum TF-IDF scores across sentences
        ↓
Top-N keywords
```

If vocabulary is too small, the system falls back to raw word frequency.

**Libraries:** `scikit-learn` (`TfidfVectorizer`), `collections.Counter`

---

### 3.5 `backend/summarizer.py` — Summarization Engine

**Role:** Generate shorter versions of the document.

#### A) Extractive summarization (always available)

**Technique:** Frequency-based sentence scoring (classic extractive IR approach).

```text
1. Tokenize sentences
2. Build word-frequency map (after stop-word removal)
3. Score each sentence by normalized frequency of its words
4. Mild boost for early sentences (common in abstracts/papers)
5. Select top-N sentences, restore original order
```

**Advantages:** Fast, no GPU, faithful to original wording.

#### B) Abstractive summarization (BART)

**Model:** `facebook/bart-large-cnn` via Hugging Face `pipeline("summarization")`

**Technique:** Sequence-to-sequence Transformer generates new wording that captures meaning.

**Strategy — chunking:**

```text
Long document
  → split into ~450-word sentence-aware chunks
  → summarize each chunk (cap number of chunks)
  → optionally summarize the combined partial summaries again
```

This avoids exceeding BART’s input length limit.

**Length presets:** short / medium / detailed map to sentence counts and max/min generation lengths.

**Fallback:** If BART cannot load → use extractive automatically (`method: auto`).

---

### 3.6 `backend/qa_system.py` — Question Answering

**Role:** Answer natural-language questions using only the uploaded document.

**Two-stage pipeline (retrieve → read):**

```text
Question
   ↓
Stage 1: Retrieve relevant sentences
   - Preferred: SentenceTransformer embeddings + cosine similarity
   - Fallback: TF-IDF vectors + cosine similarity
   ↓
Expand with neighboring sentences (richer context)
   ↓
Stage 2: Read / extract answer
   - Preferred: DistilBERT SQuAD QA pipeline
   - Fallback: return best-matching sentence
```

**Models:**

| Model | Purpose |
|-------|---------|
| `all-MiniLM-L6-v2` | Fast sentence embeddings |
| `distilbert-base-cased-distilled-squad` | Span extraction QA |

**Why semantic similarity?**  
A user may ask “What is the purpose?” while the document says “The objective of this study…”. Embeddings capture meaning even when words differ.

---

## 4. Frontend File-by-File Explanation

### 4.1 `frontend/src/main.jsx`

React root. Holds application state:

- `session` — upload/analysis result + `session_id`  
- `summary` — summarization response  
- `qa` — answer response  
- loading / error flags  

Wires handlers that call `services/api.js`.

### 4.2 `frontend/src/App.jsx`

Page composition:

- Hero + upload when no document  
- Workspace panels when a document is analyzed  
- Brand: **DocuMind**

### 4.3 Components

| File | Responsibility |
|------|----------------|
| `FileUpload.jsx` | Drag-and-drop / file picker, type & size validation, Analyze button |
| `DocumentStats.jsx` | Displays word/sentence/character stats |
| `Keywords.jsx` | TF-IDF keywords + frequent words |
| `Summary.jsx` | Method/length controls, generate, download link |
| `QuestionAnswer.jsx` | Question input, answer, confidence, relevant passages |

### 4.4 `frontend/src/services/api.js`

Axios client pointing to `http://127.0.0.1:8000` (or `VITE_API_URL`).

Functions: `uploadDocument`, `summarizeDocument`, `askQuestion`, `getDownloadUrl`, `getErrorMessage`.

Timeout is long (5 minutes) because first model load can be slow.

### 4.5 `frontend/src/index.css`

Custom visual design (ink/teal palette, Fraunces + DM Sans fonts, grid atmosphere, fade/slide motion). Not a generic purple AI template.

### 4.6 `frontend/vite.config.js`

Vite + `@vitejs/plugin-react`, optional proxy to backend during development.

---

## 5. End-to-End Runtime Flow

```text
1. User drops sample_document.txt in UI
2. React POST multipart /upload
3. FastAPI → document_reader.extract_text_from_bytes()
4. analyzer.analyze_document(text)
5. Store session; return stats + keywords + session_id
6. UI shows statistics and keywords
7. User clicks Generate Summary
8. POST /summarize { session_id, method, summary_length }
9. summarizer.summarize() → extractive and/or BART
10. UI shows summary; user may download .txt
11. User asks: "What is the main objective?"
12. POST /ask { session_id, question }
13. qa_system.answer_question() → relevant context + answer
14. UI shows answer, confidence, passages
```

---

## 6. Modules / Libraries Summary

| Module / Library | Used in | Technique supported |
|------------------|---------|---------------------|
| FastAPI | `main.py` | REST API |
| Uvicorn | runtime | ASGI server |
| PyPDF2 | `document_reader.py` | PDF text extraction |
| python-docx | `document_reader.py` | DOCX extraction |
| NLTK | `text_processor.py` | Tokenization, stop words |
| scikit-learn | `analyzer.py`, `qa_system.py` | TF-IDF, cosine similarity |
| NumPy | `qa_system.py` | Ranking similarity scores |
| transformers | `summarizer.py`, `qa_system.py` | BART, DistilBERT pipelines |
| sentence-transformers | `qa_system.py` | Dense sentence embeddings |
| torch | dependency of Transformers | Model inference |
| React | frontend | UI components |
| Axios | `api.js` | HTTP client |
| Vite | frontend tooling | Dev server / build |

---

## 7. Techniques & Algorithms Checklist (Academic Mapping)

| Requirement from proposal | Implementation technique |
|---------------------------|--------------------------|
| Text extraction | PyPDF2 / python-docx / file decode |
| Lowercasing & cleaning | Regex + character filtering |
| Tokenization | NLTK word/sentence tokenize |
| Stop-word removal | NLTK English stopwords |
| Word frequency | Counter |
| Keyword extraction | TF-IDF (unigram + bigram) |
| Document statistics | Lexical counts |
| Extractive summarization | Frequency sentence scoring + position boost |
| Abstractive summarization | BART CNN seq2seq |
| Long-document handling | Sentence-aware chunking |
| Semantic similarity | Cosine similarity on embeddings or TF-IDF |
| Question answering | Retrieve-then-read (MiniLM + DistilBERT) |
| Frontend presentation | React component composition |
| API design | REST JSON + multipart upload |

---

## 8. Security & Performance Strategies

**Security**

- Allowed extensions only: `.pdf`, `.docx`, `.txt`  
- 10 MB upload cap  
- No execution of uploaded files  
- Text held in memory; no permanent document store in v1  

**Performance**

- Lazy model load  
- Chunked summarization  
- Cap on number of BART chunks  
- Extractive mode for quick demos on low-RAM machines  
- Embedding model is MiniLM (lightweight)  

---

## 9. How to Cite This Implementation in Your Report

You can write:

> The system was implemented as a client–server web application. The React frontend handles document upload and visualization. The FastAPI backend performs document parsing, NLTK-based preprocessing, TF-IDF keyword extraction, extractive and BART-based abstractive summarization, and a retrieve-then-read Q&A pipeline using Sentence Transformers and DistilBERT. Long documents are processed via chunking. When Transformer models are unavailable, the system falls back to extractive summarization and TF-IDF similarity.
