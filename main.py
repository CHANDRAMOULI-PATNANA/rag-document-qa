"""
RAG Document Q&A Bot — Main Entry Point
Usage:
    python main.py index          # Index documents
    python main.py query          # Start interactive Q&A
    python main.py query --k 3    # Q&A with top-3 retrieval
    python main.py                # Full pipeline (index + query)
"""

import sys
import os
from dotenv import load_dotenv


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════╗
║         RAG Document Q&A Bot — Powered by OpenAI         ║
║              Built with LangChain + FAISS                ║
╚══════════════════════════════════════════════════════════╝
"""
    print(banner)


def check_env():
    """Verify required environment variables."""
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ ERROR: OPENAI_API_KEY not found.")
        print("   Create a .env file with: OPENAI_API_KEY=your-key-here")
        print("   Or set it: export OPENAI_API_KEY=your-key-here")
        sys.exit(1)


def main():
    load_dotenv()
    print_banner()
    check_env()

    args = sys.argv[1:]
    mode = args[0] if args else "full"

    if mode in ("index", "ingest"):
        from src.ingest import run_indexing
        run_indexing()

    elif mode == "query":
        from src.query import run_query_loop
        k = 5
        if "--k" in args:
            idx = args.index("--k")
            try:
                k = int(args[idx + 1])
            except (IndexError, ValueError):
                pass
        run_query_loop(k=k)

    else:  # full pipeline
        from src.ingest import run_indexing
        from src.query import run_query_loop
        run_indexing()
        print("\n" + "─" * 60 + "\n")
        run_query_loop()


if __name__ == "__main__":
    main()
