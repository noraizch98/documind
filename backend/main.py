"""
AI-Powered Document Summarization and Question Answering System
FastAPI backend entry point.
"""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analyzer import analyze_document
from document_reader import (
    MAX_FILE_SIZE_BYTES,
    DocumentExtractionError,
    extract_text_from_bytes,
)
from qa_system import answer_question
from summarizer import summarize
from sentence_quality import ensure_tagger
from text_processor import ensure_nltk_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from starlette.formparsers import MultiPartParser

    MultiPartParser.max_file_size = MAX_FILE_SIZE_BYTES
    MultiPartParser.spool_max_size = MAX_FILE_SIZE_BYTES
    if hasattr(MultiPartParser, "max_part_size"):
        MultiPartParser.max_part_size = MAX_FILE_SIZE_BYTES
except Exception:  # noqa: BLE001
    pass

app = FastAPI(
    title="AI Document Summarizer & QA",
    description="Upload documents, extract insights, summarize, and ask questions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (no database in v1)
SESSIONS: dict[str, dict] = {}

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


class SummarizeRequest(BaseModel):
    session_id: str
    method: str = Field(default="auto", pattern="^(auto|extractive|abstractive)$")
    summary_length: str = Field(default="medium", pattern="^(short|medium|detailed)$")


class AskRequest(BaseModel):
    session_id: str
    question: str


class TextPayload(BaseModel):
    text: str
    filename: str = "pasted.txt"


@app.on_event("startup")
def startup() -> None:
    try:
        ensure_nltk_data()
        ensure_tagger()
        logger.info("NLTK data ready.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("NLTK setup warning: %s", exc)


@app.get("/")
def root():
    index = FRONTEND_DIST / "index.html"
    if index.is_file():
        return FileResponse(index)
    return {
        "status": "ok",
        "message": "AI Document Summarization & QA API",
        "endpoints": ["/upload", "/summarize", "/ask", "/download/{session_id}"],
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


async def _read_upload(file: UploadFile) -> tuple[str, bytes]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")
    content = await file.read()
    return file.filename, content


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document, extract text, and return analysis (stats + keywords)."""
    filename, content = await _read_upload(file)

    try:
        text = extract_text_from_bytes(filename, content)
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    analysis = analyze_document(text)
    session_id = _new_session_id()

    SESSIONS[session_id] = {
        "filename": filename,
        "text": text,
        "analysis": analysis,
        "summary": None,
    }

    return {
        "session_id": session_id,
        "filename": filename,
        "statistics": analysis["statistics"],
        "keywords": analysis["keywords"],
        "most_frequent_words": analysis["most_frequent_words"],
        "preview": analysis["preview"],
    }


@app.post("/analyze-text")
def analyze_pasted_text(payload: TextPayload):
    """Optional helper: analyze pasted plain text without a file upload."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    analysis = analyze_document(text)
    session_id = _new_session_id()
    SESSIONS[session_id] = {
        "filename": payload.filename,
        "text": text,
        "analysis": analysis,
        "summary": None,
    }
    return {
        "session_id": session_id,
        "filename": payload.filename,
        "statistics": analysis["statistics"],
        "keywords": analysis["keywords"],
        "most_frequent_words": analysis["most_frequent_words"],
        "preview": analysis["preview"],
    }


@app.post("/summarize")
def summarize_document(req: SummarizeRequest):
    session = _get_session(req.session_id)
    result = summarize(
        session["text"],
        method=req.method,
        summary_length=req.summary_length,
    )
    session["summary"] = result
    return {
        "session_id": req.session_id,
        "filename": session["filename"],
        **result,
    }


@app.post("/ask")
def ask_question(req: AskRequest):
    session = _get_session(req.session_id)
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = answer_question(req.question.strip(), session["text"])
    if result.get("error"):
        raise HTTPException(status_code=400, detail=result["error"])

    return {
        "session_id": req.session_id,
        "question": req.question.strip(),
        "answer": result["answer"],
        "confidence": result["confidence"],
        "method": result["method"],
        "context": result["context"],
        "relevant_sentences": result["relevant_sentences"],
    }


@app.get("/download/{session_id}")
def download_summary(session_id: str):
    session = _get_session(session_id)
    summary_data = session.get("summary")
    if not summary_data or not summary_data.get("summary"):
        raise HTTPException(
            status_code=404,
            detail="No summary available. Generate a summary first.",
        )

    filename = Path(session["filename"]).stem
    points = summary_data.get("points") or [
        line.strip(" •")
        for line in re.split(r"\n+", summary_data["summary"])
        if line.strip()
    ]
    bullet_block = "\n\n".join(f"• {p}" for p in points) if points else summary_data["summary"]
    body = (
        f"Document: {session['filename']}\n"
        f"Method: {summary_data.get('method')}\n"
        f"{'=' * 60}\n\n"
        f"{bullet_block}\n"
    )
    return PlainTextResponse(
        content=body,
        media_type="text/plain",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}_summary.txt"'
        },
    )


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    if session_id in SESSIONS:
        del SESSIONS[session_id]
    return {"status": "cleared", "session_id": session_id}


def _get_session(session_id: str) -> dict:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload a document first.",
        )
    return session


def _new_session_id() -> str:
    return Path(tempfile.mktemp()).name


def _mount_frontend() -> None:
    """Serve the built React app from the same origin as the API."""
    if not FRONTEND_DIST.is_dir():
        logger.info("Frontend build not found at %s", FRONTEND_DIST)
        return

    assets = FRONTEND_DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend_file(full_path: str):
        root = FRONTEND_DIST.resolve()
        candidate = (FRONTEND_DIST / full_path).resolve()
        if root == candidate or root in candidate.parents:
            if candidate.is_file():
                return FileResponse(candidate)
        index = FRONTEND_DIST / "index.html"
        if index.is_file():
            return FileResponse(index)
        raise HTTPException(status_code=404, detail="Not found.")


_mount_frontend()
