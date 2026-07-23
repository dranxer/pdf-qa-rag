"""Central configuration for models and retrieval parameters."""
import os

# Embedding model used to build the FAISS index (small + fast, good recall).
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Extractive reader: BERT fine-tuned on SQuAD 2.0.
READER_MODEL = os.getenv("READER_MODEL", "deepset/bert-base-cased-squad2")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "4"))

# Where FAISS indices and uploads live
STORE_DIR = os.getenv("STORE_DIR", "store")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
