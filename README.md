# PDF Question-Answering System (RAG)

Ask natural-language questions about any PDF and get grounded, citation-backed answers.

The pipeline pairs a **Retrieval-Augmented Generation** front end (LangChain + FAISS) with a
**BERT extractive reader** fine-tuned on SQuAD. Retrieval narrows a large document down to the
handful of passages that matter; the reader then pulls the exact answer span out of those
passages — so answers stay anchored to the source text instead of being hallucinated.

```
PDF ─► extract ─► chunk ─► embed ─► FAISS index
                                        │
question ─────────────► embed ─► top-k retrieve ─► BERT reader ─► answer (+ source chunk)
```

## Live demo

**https://yash-tewari.netlify.app/rag/** — upload a PDF (or use the bundled sample) and chat with it.

The demo is a browser edition of this pipeline ([`web/`](web/)): pdf.js extraction, passages split
along the document's own sections, hybrid retrieval (all-MiniLM-L6-v2 embeddings blended with
BM25), a RoBERTa SQuAD 2.0 reader via Transformers.js, and replies phrased as full sentences
around the exact span, with the source line quoted and a "How this answer was found" walkthrough.
Nothing is uploaded; the models run in the tab.

Run the server UI locally with `uvicorn app.main:app` and open http://localhost:8000.

## Highlights

- **Extractive + grounded** — every answer is a verbatim span from the PDF, returned with the
  passage it came from and a confidence score.
- **RAG retrieval** — `sentence-transformers` embeddings in a FAISS vector store; only the most
  relevant chunks reach the reader, cutting latency and drift on long documents.
- **Two interfaces** — a FastAPI service (`/ingest`, `/ask`) and a one-shot CLI.
- **Swappable models** — reader and embedding models are set in [`app/config.py`](app/config.py).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

First run downloads the embedding model (~90 MB) and the SQuAD-tuned BERT reader (~430 MB).

## Quick start — CLI

```bash
# 1. Build a vector index from a PDF
python -m app.ingest --pdf paper.pdf --index paper

# 2. Ask questions against it
python -m app.ask --index paper --question "What dataset was used for evaluation?"
```

Example output:

```
Answer     : the SQuAD v1.1 development set
Confidence : 0.87
Source     : "...we evaluate on the SQuAD v1.1 development set, reporting exact match and F1..."
```

## Quick start — API

```bash
uvicorn app.main:app --reload
```

```bash
# ingest
curl -F "file=@paper.pdf" -F "index=paper" http://localhost:8000/ingest

# ask
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"index": "paper", "question": "What dataset was used for evaluation?"}'
```

Interactive docs at `http://localhost:8000/docs`.

## How it works

| Stage | Component | File |
|-------|-----------|------|
| Text extraction | `pypdf` | `app/rag.py` |
| Chunking | `RecursiveCharacterTextSplitter` | `app/rag.py` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | `app/config.py` |
| Vector store | FAISS (`langchain_community`) | `app/rag.py` |
| Reader | BERT fine-tuned on SQuAD (`deepset/bert-base-cased-squad2`) | `app/rag.py` |
| Serving | FastAPI | `app/main.py` |

## License

MIT — see [LICENSE](LICENSE).

## Deploy

The repo ships a `Dockerfile` (CPU-only torch, models baked into the image) and a GitHub
Action that deploys it to a Hugging Face Docker Space on every push to `main`. One-time setup:
create a Hugging Face **write** token and add it to this repo as the Actions secret `HF_TOKEN`.

```bash
docker build -t pdf-qa-rag . && docker run -p 7860:7860 pdf-qa-rag   # http://localhost:7860
```
