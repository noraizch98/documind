"""DocuMind on Streamlit Cloud: upload a document, summarize it, and ask questions."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BACKEND = Path(__file__).resolve().parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

st.set_page_config(
    page_title="DocuMind",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def get_backend() -> dict:
    """Import the language tools after the page is already on screen."""
    from analyzer import analyze_document
    from document_reader import DocumentExtractionError, extract_text_from_bytes
    from qa_system import answer_question
    from summarizer import summarize
    from text_processor import ensure_nltk_data

    ensure_nltk_data()
    return {
        "analyze_document": analyze_document,
        "extract_text_from_bytes": extract_text_from_bytes,
        "DocumentExtractionError": DocumentExtractionError,
        "answer_question": answer_question,
        "summarize": summarize,
    }


@st.cache_data(show_spinner=False)
def load_file(name: str, content: bytes) -> tuple[str, dict]:
    api = get_backend()
    text = api["extract_text_from_bytes"](name, content)
    return text, api["analyze_document"](text)


@st.cache_data(show_spinner=False)
def load_pasted(text: str) -> dict:
    return get_backend()["analyze_document"](text)


def _summary_download(filename: str, result: dict) -> str:
    points = result.get("points") or []
    bullets = "\n\n".join(f"• {point}" for point in points) or result.get("summary", "")
    return (
        f"Document: {filename}\n"
        f"Method: {result.get('method')}\n"
        f"{'=' * 60}\n\n"
        f"{bullets}\n"
    )


SAMPLE_TEXT = """Machine Learning for Fraud Detection in Financial Transactions

The proposed system uses machine learning to detect fraudulent transactions in online banking. The main objective of this research is to improve the accuracy of fraud detection while reducing false positive rates. The methodology involved training a random forest classifier and a neural network on a dataset containing 100,000 transactions collected from a European banking partner.

Feature engineering included transaction amount, time of day, merchant category, and historical customer behavior. The system was evaluated using precision, recall, and F1-score. Major findings show that the ensemble model achieved 96.4 percent accuracy and reduced false positives by 18 percent compared to a rule-based baseline.

The study concludes that machine learning enables computers to learn patterns from data and make predictions without being explicitly programmed for every fraud scenario. Future work will explore real-time streaming inference and multilingual customer alerts."""

SAMPLE_QUESTIONS = [
    "What is the main objective?",
    "What method was used?",
    "What accuracy did the model achieve?",
]

if "pasted_text" not in st.session_state:
    st.session_state.pasted_text = SAMPLE_TEXT

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 760px; }
      .documind-kicker {
        letter-spacing: 0.14em;
        text-transform: uppercase;
        font-size: 0.75rem;
        color: #7c5cff;
        font-weight: 700;
        margin-bottom: 0.25rem;
      }
      .documind-title {
        font-size: 2.4rem;
        line-height: 1.05;
        margin: 0 0 0.4rem 0;
        background: linear-gradient(100deg, #ff6b4a, #7c5cff 55%, #0f9f8a);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
      }
      @media (max-width: 640px) {
        .documind-title { font-size: 2rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="documind-kicker">NLP · Text mining</p>', unsafe_allow_html=True)
st.markdown('<h1 class="documind-title">DocuMind</h1>', unsafe_allow_html=True)
st.write(
    "A sample paragraph is already in the box. Summarize it, tap a sample question, "
    "or replace it with your own PDF, DOCX, or TXT."
)

uploaded = st.file_uploader(
    "Document",
    type=["pdf", "docx", "txt"],
    help="PDF, DOCX, or TXT, up to 200 MB. Scanned PDFs without text are not supported.",
)
st.button("Put the sample paragraph back", on_click=lambda: st.session_state.update(pasted_text=SAMPLE_TEXT))
pasted = st.text_area(
    "Or paste text",
    height=240,
    key="pasted_text",
    placeholder="Paste a paragraph or a whole document here.",
)

text = ""
filename = "pasted.txt"
error = ""

if uploaded is not None:
    with st.spinner("Reading the file…"):
        try:
            filename = uploaded.name
            text, analysis = load_file(filename, uploaded.getvalue())
            st.session_state.analysis = analysis
            st.session_state.analysis_for = text
        except get_backend()["DocumentExtractionError"] as exc:
            error = str(exc)
        except Exception as exc:  # noqa: BLE001
            error = f"Could not read that document: {exc}"
elif pasted.strip():
    text = pasted.strip()
    filename = "sample.txt" if text == SAMPLE_TEXT.strip() else "pasted.txt"

if error:
    st.error(error)

if not text:
    st.info("Add a document to see keywords, a summary, and answers.")
    st.stop()

source_key = f"{filename}:{len(text)}"
if st.session_state.get("source_key") != source_key:
    st.session_state.source_key = source_key
    st.session_state.summary = None
    st.session_state.qa = None
    st.session_state.analysis = None
    st.session_state.analysis_for = ""

def _store_analysis(document: str) -> None:
    if st.session_state.get("analysis_for") == document and st.session_state.get("analysis"):
        return
    st.session_state.analysis = load_pasted(document)
    st.session_state.analysis_for = document

st.divider()
st.subheader("Summary")
length = st.selectbox(
    "Summary length",
    options=["short", "medium", "detailed"],
    index=1,
    format_func=lambda value: value.capitalize(),
)

if st.button("Summarize", type="primary", use_container_width=True):
    with st.spinner("Writing the summary…"):
        _store_analysis(text)
        st.session_state.summary = get_backend()["summarize"](
            text, method="extractive", summary_length=length
        )

summary = st.session_state.get("summary")
if summary and summary.get("points"):
    for point in summary["points"]:
        st.markdown(f"- {point}")
    st.caption(
        f"{summary['method']} · {summary['summary_word_count']} words "
        f"from {summary['original_word_count']} words"
    )
    st.download_button(
        "Download summary",
        data=_summary_download(filename, summary),
        file_name=f"{Path(filename).stem}_summary.txt",
        mime="text/plain",
        use_container_width=True,
    )

st.divider()
st.subheader("Ask a question")
question = st.text_input(
    "Question",
    placeholder="What is this document about?",
    label_visibility="collapsed",
)
st.caption("Sample questions")
for sample_question in SAMPLE_QUESTIONS:
    if st.button(sample_question, key=f"sample-{sample_question}", use_container_width=True):
        with st.spinner("Looking through the document…"):
            _store_analysis(text)
            st.session_state.qa = get_backend()["answer_question"](sample_question, text)
            st.session_state.qa_question = sample_question
if st.button("Get answer", use_container_width=True, disabled=not question.strip()):
    with st.spinner("Looking through the document…"):
        _store_analysis(text)
        st.session_state.qa = get_backend()["answer_question"](question.strip(), text)
        st.session_state.qa_question = question.strip()

analysis = st.session_state.get("analysis")
if analysis and st.session_state.get("analysis_for") == text:
    stats = analysis["statistics"]
    st.divider()
    st.subheader(filename)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", f"{stats['total_words']:,}")
    c2.metric("Sentences", f"{stats['total_sentences']:,}")
    c3.metric("Unique words", f"{stats['unique_words']:,}")
    c4.metric("Avg. sentence", stats["average_sentence_length"])
    if analysis["keywords"]:
        st.markdown("**Keywords**")
        st.write(" · ".join(analysis["keywords"]))
    frequent = analysis["most_frequent_words"]
    if frequent:
        st.markdown("**Most frequent words**")
        st.bar_chart(
            {item["word"]: item["count"] for item in frequent},
            horizontal=True,
            height=280,
        )

qa = st.session_state.get("qa")
if qa:
    if qa.get("error"):
        st.error(qa["error"])
    elif qa.get("found") is False:
        st.info(qa.get("answer") or "The document does not answer that question.")
    else:
        st.markdown(f"**{st.session_state.get('qa_question', 'Answer')}**")
        st.write(qa.get("answer") or "The document does not answer that question.")
        if qa.get("confidence"):
            st.caption(f"From the document · {qa['confidence']:.0%} match")
        shown = (qa.get("answer") or "").strip()
        extra = []
        for item in qa.get("relevant_sentences") or []:
            sentence = item["sentence"] if isinstance(item, dict) else str(item)
            if sentence.strip() and sentence.strip() != shown:
                extra.append(sentence)
        if extra:
            with st.expander("Other matching sentences"):
                for sentence in extra[:3]:
                    st.write(sentence)
