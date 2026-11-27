"""FastAPI service exposing /ingest and /ask."""
from __future__ import annotations

import os
import re

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config, rag

app = FastAPI(
    title="PDF Question-Answering (RAG)",
    description="Ingest a PDF and ask grounded questions answered by a SQuAD-tuned BERT reader.",
    version="1.0.0",
)


HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PDF = os.path.join(os.path.dirname(HERE), "samples", "sample.pdf")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _safe_index(name: str) -> str:
    """Index names become folder names, so only allow a safe character set."""
    if not _NAME.match(name or ""):
        raise HTTPException(400, "index must be 1-64 chars: letters, digits, '-' or '_'.")
    return name


class AskRequest(BaseModel):
    index: str
    question: str
    top_k: int | None = None


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...), index: str = Form(...)):
    index = _safe_index(index)
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a .pdf file.")
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    dest = os.path.join(config.UPLOAD_DIR, f"{index}.pdf")
    written = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                f.close()
                os.remove(dest)
                raise HTTPException(413, f"PDF too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
            f.write(chunk)
    try:
        n = rag.build_index(dest, index)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:  # corrupt / encrypted / non-PDF bytes
        raise HTTPException(422, f"Could not read this PDF: {type(e).__name__}")
    return {"index": index, "chunks": n, "message": "Index built successfully."}


@app.post("/ingest-sample")
def ingest_sample():
    """Index the bundled sample PDF so the demo works without an upload."""
    n = rag.build_index(SAMPLE_PDF, "sample")
    return {"index": "sample", "chunks": n, "message": "Sample PDF indexed."}


@app.post("/ask")
def ask(req: AskRequest):
    _safe_index(req.index)
    if not req.question.strip():
        raise HTTPException(400, "question must not be empty.")
    try:
        result = rag.answer_question(req.index, req.question, req.top_k)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    return result.as_dict()
