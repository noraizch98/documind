# Testing Report

**Project:** AI-Powered Document Summarization and Question Answering System (DocuMind)  
**Version:** 1.0  
**Environment:** Windows 10, Python 3.13, Node.js 22, FastAPI + React  

---

## 1. Test Objectives

Verify that the system correctly:

1. Accepts supported documents  
2. Rejects invalid uploads  
3. Extracts and analyzes text  
4. Generates summaries  
5. Answers document-grounded questions  
6. Serves results through the React UI and REST API  

---

## 2. Test Environment

| Component | Detail |
|-----------|--------|
| Backend URL | `http://127.0.0.1:8000` |
| Frontend URL | `http://localhost:5173` |
| Sample file | `sample_document.txt` |
| NLP | NLTK + scikit-learn |
| Optional AI | torch, transformers, sentence-transformers |

---

## 3. Functional Test Cases

| ID | Test case | Steps | Expected | Result |
|----|-----------|-------|----------|--------|
| F01 | TXT upload | POST `/upload` with `sample_document.txt` | 200 + stats + keywords + `session_id` | **Pass** |
| F02 | Keyword extraction | Inspect upload response | TF-IDF terms such as fraud, machine learning, transactions | **Pass** |
| F03 | Statistics | Inspect `statistics` object | Non-zero words/sentences/characters | **Pass** |
| F04 | Extractive summary | POST `/summarize` method=`extractive` | Summary text + method extractive | **Pass** |
| F05 | Question answering | Ask “What is the main objective of this research?” | Answer mentions improving fraud detection accuracy / reducing false positives | **Pass** |
| F06 | Relevant passages | Inspect `relevant_sentences` | Ranked sentences with similarity scores | **Pass** |
| F07 | Frontend load | Open Vite app | DocuMind hero + upload panel | **Pass** (server listening) |
| F08 | API root | GET `/` | JSON status ok | **Pass** |

### Sample observed outputs (TXT sample)

**Statistics (approx.):** ~150 words, ~8 sentences  

**Example answer:**  
> The main objective of this research is to improve the accuracy of fraud detection while reducing false positive rates.

**Method when Transformers not yet loaded:** `semantic_extractive` (TF-IDF retrieval fallback)

---

## 4. Error / Negative Tests

| ID | Test case | Expected behavior | Notes |
|----|-----------|-------------------|-------|
| E01 | Empty file | HTTP 400 — empty file | Validated in `document_reader` |
| E02 | Unsupported extension (e.g. `.exe`) | HTTP 400 — unsupported type | Whitelist check |
| E03 | File > 10 MB | HTTP 400 — size limit | Enforced |
| E04 | Empty question | HTTP 400 | Validated in `/ask` |
| E05 | Unknown `session_id` | HTTP 404 | Session store miss |
| E06 | Download before summarize | HTTP 404 — no summary | Enforced |
| E07 | Corrupt PDF | HTTP 400 — invalid PDF | Handled via exception |
| E08 | Backend offline | UI shows network error message | `getErrorMessage` in `api.js` |

---

## 5. Model / Fallback Tests

| Scenario | Expected strategy | Observed |
|----------|-------------------|----------|
| No `transformers` installed | Extractive summary; TF-IDF QA fallback | Confirmed during early testing |
| With torch + transformers + sentence-transformers | Can load BART / MiniLM / DistilBERT | Packages verified: torch 2.14.0+cpu, transformers 5.16.1, sentence-transformers 6.0.1 |
| First abstractive/QA call | May download Hugging Face weights; slower | Expected behavior |

---

## 6. Performance Notes

| Operation | Observation |
|-----------|-------------|
| Upload + TF-IDF analysis (short TXT) | Seconds |
| Extractive summarize | Fast (sub-second to few seconds) |
| First BART/DistilBERT load | Minutes possible (download + init) |
| Subsequent inference | Faster (models cached in memory) |

**Mitigations implemented:** lazy loading, chunking, extractive/default paths, long Axios timeout.

---

## 7. UI Checklist

| Check | Status |
|-------|--------|
| Brand “DocuMind” visible in hero | Designed |
| Upload drag-and-drop | Implemented |
| Stats panel after analysis | Implemented |
| Keywords panel | Implemented |
| Summary controls (method/length) | Implemented |
| Download summary link | Implemented |
| Q&A answer + confidence | Implemented |
| Mobile-friendly basic layout | CSS media queries present |

---

## 8. Evaluation Plan (For Final Report Numbers)

If your supervisor requires quantitative evaluation:

### Summarization

1. Create 3–5 short reference summaries manually.  
2. Generate system summaries (extractive and abstractive).  
3. Compute ROUGE-1 / ROUGE-2 / ROUGE-L (optional Python `rouge-score` package).  

### Question answering

1. Prepare a gold Q&A set (10 questions).  
2. Mark answers Correct / Partial / Incorrect.  
3. Report accuracy and average confidence.  

### Example Q&A gold set for `sample_document.txt`

| Question | Expected key fact |
|----------|-------------------|
| What is the main objective? | Improve fraud detection accuracy; reduce false positives |
| How many transactions were used? | 100,000 |
| What models/methods were trained? | Random forest and neural network |
| What accuracy was achieved? | 96.4 percent |

---

## 9. Defects Found and Fixed During Development

| Issue | Cause | Fix |
|-------|-------|-----|
| `/ask` HTTP 500 | Parameter name mismatch in context expansion loop | Renamed/aligned neighbor span parameter |
| Heavy models missing | Optional deps not installed initially | Fallbacks + later install of torch/transformers/sentence-transformers |
| Port 8000 conflicts on Windows | Multiple uvicorn restarts | Kill process on port / restart cleanly |

---

## 10. Conclusion

Functional testing confirms that DocuMind successfully uploads documents, extracts text, computes statistics and TF-IDF keywords, generates extractive summaries, and answers questions using semantic/TF-IDF retrieval with optional DistilBERT. Error handling covers unsupported files, empty inputs, and missing sessions. The system is suitable for demonstration and academic evaluation, with optional ROUGE/accuracy experiments for the final report.
