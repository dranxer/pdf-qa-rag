"""CLI: build a FAISS index from a PDF."""
import argparse

from . import rag


def main():
    p = argparse.ArgumentParser(description="Ingest a PDF into a FAISS index")
    p.add_argument("--pdf", required=True, help="Path to the PDF file")
    p.add_argument("--index", required=True, help="Name for the index (folder under store/)")
    args = p.parse_args()

    n = rag.build_index(args.pdf, args.index)
    print(f"Indexed {n} chunks -> store/{args.index}")


if __name__ == "__main__":
    main()
