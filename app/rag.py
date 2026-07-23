"""
Core RAG pipeline: PDF -> chunks -> FAISS index, and question -> retrieve -> BERT reader.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass

from pypdf import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


# --------------------------------------------------------------------------- #
# Lazy singletons (loading these is expensive; do it once)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=1)
def _embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)


@functools.lru_cache(maxsize=1)
def _reader():
    # Imported here so the API can boot even before torch/transformers warm up.
    from transformers import pipeline
    return pipeline("question-answering", model=config.READER_MODEL,
                    tokenizer=config.READER_MODEL)


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def extract_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(pages).strip()


def build_index(pdf_path: str, index_name: str) -> int:
    """Extract, chunk, embed and persist a FAISS index. Returns the chunk count."""
    text = extract_text(pdf_path)
    if not text:
        raise ValueError("No extractable text found in PDF (is it a scanned image?).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)

    store = FAISS.from_texts(chunks, _embeddings())
    out_dir = os.path.join(config.STORE_DIR, index_name)
    os.makedirs(config.STORE_DIR, exist_ok=True)
    store.save_local(out_dir)
    return len(chunks)


# --------------------------------------------------------------------------- #
# Query
# --------------------------------------------------------------------------- #
@dataclass
class Answer:
    answer: str
    confidence: float
    source: str

    def as_dict(self):
        return {"answer": self.answer, "confidence": round(self.confidence, 4),
                "source": self.source}


def _load_index(index_name: str) -> FAISS:
    path = os.path.join(config.STORE_DIR, index_name)
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"No index '{index_name}'. Ingest a PDF first (POST /ingest or app.ingest)."
        )
    return FAISS.load_local(path, _embeddings(), allow_dangerous_deserialization=True)


def answer_question(index_name: str, question: str, top_k: int | None = None) -> Answer:
    top_k = top_k or config.TOP_K
    store = _load_index(index_name)
    docs = store.similarity_search(question, k=top_k)
    if not docs:
        return Answer("No relevant context found.", 0.0, "")

    reader = _reader()
    best: Answer | None = None
    for doc in docs:
        result = reader(question=question, context=doc.page_content)
        cand = Answer(result["answer"], float(result["score"]), doc.page_content.strip())
        if best is None or cand.confidence > best.confidence:
            best = cand
    return best
