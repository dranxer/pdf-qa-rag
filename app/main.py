"""FastAPI service exposing /ingest and /ask."""
from __future__ import annotations

import os
import shutil

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from . import config, rag

app = FastAPI(
    title="PDF Question-Answering (RAG)",
    description="Ingest a PDF and ask grounded questions answered by a SQuAD-tuned BERT reader.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    index: str
    question: str
    top_k: int | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...), index: str = Form(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a .pdf file.")
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    dest = os.path.join(config.UPLOAD_DIR, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        n = rag.build_index(dest, index)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"index": index, "chunks": n, "message": "Index built successfully."}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        result = rag.answer_question(req.index, req.question, req.top_k)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    return result.as_dict()
