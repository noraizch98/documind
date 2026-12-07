# Research Background and Literature Notes

This document provides **research context** suitable for the Related Work / Literature Review / Methodology sections of an academic report for DocuMind.

---

## 1. Research Problem

Information overload makes exhaustive reading of long documents impractical. Automatic **summarization** and **question answering (QA)** are core NLP tasks that reduce reading time while preserving access to key facts.

DocuMind combines:

1. Classical **text mining** (frequency, TF-IDF)  
2. **Extractive** summarization  
3. **Abstractive** Transformer summarization  
4. **Semantic retrieval** + **extractive QA**

---

## 2. Key Research Areas

### 2.1 Text Mining and Information Retrieval

Text mining converts unstructured text into structured signals (tokens, frequencies, keywords, topics).

**Relevant concepts used in this project:**

| Concept | Meaning | Use in DocuMind |
|---------|---------|-----------------|
| Tokenization | Split text into words/sentences | NLTK preprocessing |
| Stop words | High-frequency low-content words | Removed before frequency/TF-IDF |
| Term Frequency (TF) | How often a term appears | Keyword & extractive scoring |
| Inverse Document Frequency (IDF) | Down-weights common terms | TF-IDF keyword ranking |
| Cosine similarity | Angle between vectors | Sentence relevance for QA |

**Classic reference ideas:**

- Salton & Buckley — vector space model / TF-IDF weighting  
- Manning, Raghavan, Schütze — *Introduction to Information Retrieval* (tokenization, ranking, cosine similarity)

---

### 2.2 Automatic Text Summarization

Summarization produces a shorter text that preserves important content.

#### Extractive summarization

Selects important **existing sentences**.

Research lineage includes:

- Frequency-based methods (Luhn, 1958 — early word-frequency ideas for significance)  
- Graph-based methods (e.g., TextRank — Mihalcea & Tarau)  
- Centroid / TF-IDF sentence ranking  

**DocuMind extractive method:** sentence scoring by normalized word frequency + mild position bias (inspired by classical frequency/position heuristics used in educational NLP systems).

**Pros:** factual fidelity, speed  
**Cons:** less fluent “rewriting,” may include redundancy

#### Abstractive summarization

Generates **new sentences** that paraphrase meaning.

Modern approach: sequence-to-sequence Transformers.

**BART** (Lewis et al., 2020) — Bidirectional and Auto-Regressive Transformer:

- Denoising autoencoder pretrained on text  
- Fine-tuned models such as `facebook/bart-large-cnn` excel at news/document summarization  
- Used in DocuMind via Hugging Face `pipeline("summarization")`

**Pros:** fluent, concise paraphrases  
**Cons:** possible hallucination; input length limits → requires **chunking**

**Related models often discussed in literature:** PEGASUS, T5, LED (Longformer Encoder-Decoder) for longer inputs.

---

### 2.3 Transformer Architecture

Vaswani et al. (2017), *Attention Is All You Need*, introduced Transformers with self-attention, enabling strong contextual representations without recurrence.

Impact on this project:

- BART uses Transformer encoder–decoder for summarization  
- DistilBERT uses a distilled Transformer encoder for QA  
- Sentence Transformers encode sentences into dense vectors

---

### 2.4 Semantic Similarity and Dense Retrieval

Keyword search fails when question wording differs from document wording.

**Dense embeddings** map sentences to vectors so that similar meanings are close in vector space.

**Sentence-BERT / Sentence Transformers** (Reimers & Gurevych, 2019):

- Fine-tuned BERT-like models for semantic similarity  
- DocuMind uses `all-MiniLM-L6-v2` — compact and fast for CPU demos  

**Similarity metric:** cosine similarity  

```text
sim(q, s) = (q · s) / (||q|| ||s||)
```

Highest-scoring sentences become the **retrieved context** for QA.

This is a simplified form of **retrieve-then-read** (also used in open-domain QA systems such as DPR + reader models).

---

### 2.5 Question Answering

Two major QA styles:

| Style | Behavior | Example |
|-------|----------|---------|
| Extractive QA | Selects an answer span from context | SQuAD-style DistilBERT |
| Generative QA | Writes a free-form answer | Larger LLMs (GPT-style) |

**DocuMind uses extractive QA** with:

- Model: `distilbert-base-cased-distilled-squad`  
- DistilBERT (Sanh et al., 2019) — smaller, faster student model distilled from BERT  
- Fine-tuned on SQuAD (Rajpurkar et al.) span-prediction dataset  

**Pipeline in research terms:**

```text
Question + Document
      ↓
Passage retrieval (semantic / TF-IDF)
      ↓
Reader model (DistilBERT)
      ↓
Answer span + confidence score
```

---

### 2.6 Document Parsing

Before NLP, text must be extracted:

| Format | Challenge | Library / approach |
|--------|-----------|--------------------|
| PDF | Layout, multi-page, scanned images | PyPDF2 text layer extraction |
| DOCX | Structured paragraphs/runs | python-docx |
| TXT | Encoding variants | utf-8 / utf-16 / latin-1 fallback |

Scanned PDFs without a text layer require **OCR** (e.g., Tesseract) — noted as future work.

---

## 3. Evaluation Research (For Your Report)

### Summarization metrics

| Metric | Measures |
|--------|----------|
| ROUGE-1 | Unigram overlap with reference summary |
| ROUGE-2 | Bigram overlap |
| ROUGE-L | Longest common subsequence |

These compare a system summary to a human reference summary (Lin, ROUGE).

### QA metrics

| Metric | Meaning |
|--------|---------|
| Exact Match (EM) | Answer string equals gold answer |
| F1 (token overlap) | Partial credit for overlapping tokens |
| Latency | Response time |
| Confidence | Model score (used in UI) |

**Practical evaluation for student projects:**

1. Upload 5–10 documents of different types  
2. Compare extractive vs abstractive summaries qualitatively  
3. Ask 10 questions with known answers; record correct/incorrect  
4. Measure response time  

---

## 4. Related Systems (Positioning)

| System type | Typical capability | How DocuMind differs |
|-------------|--------------------|----------------------|
| PDF readers | Display only | Adds NLP analysis |
| Keyword search | Exact terms | Adds semantic similarity |
| ChatGPT-style chat | General knowledge | Answers grounded in **uploaded document** via retrieve-then-read |
| Single-purpose summarizers | Summary only | Combines mining + summary + QA in one app |

---

## 5. Suggested Citations (APA-style placeholders)

You should verify exact bibliographic details in your university library / Google Scholar:

1. Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.  
2. Lewis, M., et al. (2020). BART: Denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. *ACL*.  
3. Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.  
4. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.  
5. Rajpurkar, P., et al. (2016). SQuAD: 100,000+ questions for machine comprehension of text. *EMNLP*.  
6. Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries.  
7. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.  
8. Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing order into texts. *EMNLP*.  

---

## 6. Research → Implementation Mapping

| Research idea | Paper / concept | DocuMind module |
|---------------|-----------------|-----------------|
| TF-IDF keyword ranking | Vector space IR | `analyzer.py` |
| Frequency extractive summary | Classical summarization | `summarizer.py` |
| Abstractive seq2seq | BART | `summarizer.py` |
| Sentence embeddings | Sentence-BERT | `qa_system.py` |
| Cosine similarity retrieval | Dense / sparse IR | `qa_system.py` |
| Extractive QA | DistilBERT + SQuAD | `qa_system.py` |
| Chunking long inputs | Practical Transformer constraint | `summarizer.py` |
| Web NLP demo system | Software engineering practice | FastAPI + React |

---

## 7. Short Paragraph You Can Paste into a Report

> Automatic document understanding is a long-standing problem in Natural Language Processing. Classical text mining techniques such as tokenization, stop-word removal, and TF-IDF provide interpretable keyword and frequency signals, while extractive summarization selects salient sentences without rewriting. Recent Transformer models such as BART enable fluent abstractive summarization, and DistilBERT fine-tuned on SQuAD supports extractive question answering. Semantic similarity with Sentence Transformers improves passage retrieval when user questions paraphrase document wording. DocuMind integrates these methods into a practical web system: documents are parsed, analyzed with TF-IDF, summarized with extractive scoring and optional BART generation, and queried through a retrieve-then-read pipeline. This combination demonstrates both foundational NLP techniques and modern pretrained language models in an end-to-end application.
