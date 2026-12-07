# System Modules, Techniques, and Strategies

A concise reference mapping **every module** to the **technique** it uses. Useful for viva / presentation slides.

---

## 1. Module Map

```text
┌─────────────────────────────────────────────────────────────┐
│                     React Frontend                          │
│  FileUpload · DocumentStats · Keywords · Summary · QA       │
└──────────────────────────┬──────────────────────────────────┘
                           │ Axios REST
┌──────────────────────────▼──────────────────────────────────┐
│                    FastAPI (main.py)                        │
│         /upload  /summarize  /ask  /download                │
└──────┬─────────────┬──────────────┬─────────────┬───────────┘
       │             │              │             │
       ▼             ▼              ▼             ▼
 document_reader  text_processor  analyzer   summarizer / qa_system
```

---

## 2. Backend Modules

### Module A — Document Upload & Extraction  
**Files:** `main.py` (`/upload`), `document_reader.py`

| Item | Detail |
|------|--------|
| Strategy | Format detection by file extension |
| Techniques | Binary stream parsing, page aggregation, encoding fallback |
| Libraries | FastAPI `UploadFile`, PyPDF2, python-docx |
| Output | Plain UTF-8 text string |

**Algorithm (simplified):**

```text
IF extension == pdf  THEN extract all pages
IF extension == docx THEN join paragraphs
IF extension == txt  THEN decode bytes
IF text empty        THEN reject (possible scan/OCR needed)
```

---

### Module B — Text Preprocessing  
**File:** `text_processor.py`

| Technique | Description |
|-----------|-------------|
| Cleaning | Normalize whitespace, strip nulls |
| Case folding | Lowercase for frequency analysis |
| Character filtering | Keep letters/digits/basic punctuation |
| Word tokenization | NLTK `word_tokenize` |
| Sentence segmentation | NLTK `sent_tokenize` |
| Stop-word removal | NLTK English stopword list |

**Example:**

```text
Input:  "Machine Learning is a powerful technology."
Tokens: ["Machine", "Learning", "is", "a", "powerful", "technology", "."]
Filtered: ["Machine", "Learning", "powerful", "technology"]
```

---

### Module C — Document Analysis (Text Mining)  
**File:** `analyzer.py`

| Feature | Technique |
|---------|-----------|
| Word / sentence / character counts | Lexical statistics |
| Unique words | Set cardinality |
| Average sentence length | words / sentences |
| Most frequent words | Counter |
| Keywords | TF-IDF with unigrams + bigrams |

**TF-IDF idea:**

```text
TF-IDF(t, d) = TF(t, d) × IDF(t)
IDF(t) ≈ log(N / df(t))
```

In DocuMind, each **sentence** acts as a mini-document so IDF can be estimated from one uploaded file.

---

### Module D — Summarization  
**File:** `summarizer.py`

#### Strategy 1 — Extractive

| Step | Action |
|------|--------|
| 1 | Build word frequencies from filtered tokens |
| 2 | Score sentences by average normalized word scores |
| 3 | Boost early sentences slightly |
| 4 | Pick top N; sort by original order |

#### Strategy 2 — Abstractive (BART)

| Step | Action |
|------|--------|
| 1 | Chunk document into ~450-word pieces |
| 2 | Run `facebook/bart-large-cnn` on each chunk |
| 3 | Merge partial summaries |
| 4 | Optionally re-summarize the merge |

#### Strategy 3 — Auto mode

Try abstractive; if model unavailable → extractive.

**Length strategy:** `short` / `medium` / `detailed` change sentence count or generation max/min length.

---

### Module E — Semantic Similarity  
**File:** `qa_system.py` (`find_relevant_context`)

| Mode | Technique | When used |
|------|-----------|-----------|
| Dense | SentenceTransformer embeddings + cosine | Preferred |
| Sparse | TF-IDF vectors + cosine | Fallback |

**Neighbor expansion strategy:**  
After ranking top sentences, include adjacent sentences to form a richer context window for the QA model.

---

### Module F — Question Answering  
**File:** `qa_system.py` (`answer_question`)

| Stage | Name | Model / method |
|-------|------|----------------|
| Retrieve | Find relevant passages | MiniLM or TF-IDF |
| Read | Extract answer span | DistilBERT-SQuAD |
| Fallback | Return best sentence | If QA model missing/low confidence |

**Example:**

```text
Q: What does the system detect?
Context: "...uses machine learning to detect fraudulent transactions..."
A: fraudulent transactions
```

---

### Module G — API & Session Management  
**File:** `main.py`

| Strategy | Detail |
|----------|--------|
| Stateless HTTP + server session dict | `session_id` key |
| Pydantic validation | Method/length enums |
| CORS | Allow React origin |
| Download | `PlainTextResponse` attachment |

---

## 3. Frontend Modules

| Component | User goal | Data shown |
|-----------|-----------|------------|
| FileUpload | Start analysis | File name/size |
| DocumentStats | Understand size/structure | Counts |
| Keywords | See topics | TF-IDF terms |
| Summary | Get condensed text | Summary + method |
| QuestionAnswer | Ask NL questions | Answer + confidence |

**Frontend strategy:** progressive disclosure — upload first, then unlock analysis panels only after a successful session.

---

## 4. Technique Catalog (Exam-Friendly List)

1. Client–server architecture  
2. REST API design  
3. Multipart file upload  
4. PDF/DOCX/TXT parsing  
5. Text normalization  
6. Tokenization  
7. Stop-word removal  
8. Word frequency analysis  
9. TF-IDF keyword extraction  
10. Cosine similarity  
11. Extractive summarization  
12. Abstractive summarization (BART)  
13. Text chunking for long inputs  
14. Sentence embeddings  
15. Semantic retrieval  
16. Extractive QA (DistilBERT)  
17. Retrieve-then-read pipeline  
18. Lazy model loading  
19. Graceful fallback / degradation  
20. React component-based UI  

---

## 5. Decision Rationale (Why These Choices?)

| Decision | Alternative considered | Why chosen |
|----------|------------------------|------------|
| FastAPI | Flask/Django | Fast to build, native async, automatic OpenAPI docs |
| React + Vite | Plain HTML | Component structure matches proposal; Vite is fast |
| In-memory sessions | MongoDB | Matches “no DB in v1”; simpler demo |
| BART for summary | T5 / PEGASUS | Strong CNN summarization checkpoint, widely documented |
| DistilBERT for QA | Full BERT / generative LLM | Lighter, SQuAD-ready, runs on CPU more easily |
| MiniLM embeddings | Large SBERT models | Speed/memory for student machines |
| Extractive fallback | Fail hard | Project still demos without GPU/download |

---

## 6. Data Flow Diagram (Detailed)

```text
[Browser]
   |  multipart file
   v
[POST /upload]
   |-- validate type/size
   |-- extract_text_from_bytes()
   |-- analyze_document()
   |     |-- preprocess_pipeline()
   |     |-- Counter frequencies
   |     |-- TfidfVectorizer keywords
   |-- SESSIONS[id] = {text, analysis}
   |-- return stats + keywords + session_id
   v
[UI workspace]

[POST /summarize]
   |-- load session text
   |-- summarize(method, length)
   |     |-- extractive_summary() and/or abstractive_summary(BART)
   |-- store summary in session
   |-- return summary JSON

[POST /ask]
   |-- load session text
   |-- find_relevant_context(question)
   |-- DistilBERT QA(question, context) or sentence fallback
   |-- return answer + confidence + passages

[GET /download/{id}]
   |-- return summary as text/plain attachment
```

---

## 7. Presentation Talking Points (2 minutes)

1. “Users upload PDF/DOCX/TXT; we extract text safely.”  
2. “We apply classical NLP: tokenize, remove stop words, TF-IDF keywords.”  
3. “Summaries: extractive scoring for speed; BART for abstractive AI summaries.”  
4. “Questions use semantic similarity to find relevant sentences, then DistilBERT extracts the answer.”  
5. “React UI makes the whole pipeline interactive.”  
6. “If heavy models are unavailable, fallbacks keep the demo working.”
