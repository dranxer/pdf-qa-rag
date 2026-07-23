"""CLI: ask a question against a previously built index."""
import argparse

from . import rag


def main():
    p = argparse.ArgumentParser(description="Ask a question against an index")
    p.add_argument("--index", required=True, help="Index name (folder under store/)")
    p.add_argument("--question", required=True)
    p.add_argument("--top-k", type=int, default=None)
    args = p.parse_args()

    ans = rag.answer_question(args.index, args.question, args.top_k)
    print(f"Answer     : {ans.answer}")
    print(f"Confidence : {ans.confidence:.2f}")
    snippet = ans.source[:280] + ("..." if len(ans.source) > 280 else "")
    print(f"Source     : \"{snippet}\"")


if __name__ == "__main__":
    main()
