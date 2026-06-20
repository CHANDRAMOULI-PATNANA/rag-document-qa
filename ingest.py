"""
Document Ingestion and Indexing Module
Loads documents, chunks text, creates embeddings, and stores in FAISS vector store.
"""

import os
import json
import pickle
import time
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document


# ─── Configuration ────────────────────────────────────────────────────────────

CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 150       # overlap between chunks to preserve context
EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_STORE_PATH = "vector_store/faiss_index"
METADATA_PATH = "vector_store/doc_metadata.json"


def load_documents(data_dir: str = "data") -> List[Document]:
    """Load all supported documents from a directory."""
    docs: List[Document] = []
    data_path = Path(data_dir)

    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".docx": Docx2txtLoader,
    }

    found_files = []
    for ext, loader_cls in loaders.items():
        found_files.extend(data_path.glob(f"*{ext}"))

    if not found_files:
        raise FileNotFoundError(f"No supported documents found in '{data_dir}'")

    print(f"\n📂 Found {len(found_files)} documents:")
    for f in sorted(found_files):
        print(f"   → {f.name}")

    for file_path in sorted(found_files):
        ext = file_path.suffix.lower()
        try:
            loader = loaders[ext](str(file_path))
            loaded = loader.load()
            # Attach source filename metadata
            for doc in loaded:
                doc.metadata["source_file"] = file_path.name
            docs.extend(loaded)
            print(f"   ✅ Loaded: {file_path.name} ({len(loaded)} page(s))")
        except Exception as e:
            print(f"   ❌ Failed to load {file_path.name}: {e}")

    print(f"\n📄 Total pages/sections loaded: {len(docs)}")
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Chunk documents using RecursiveCharacterTextSplitter.
    
    Strategy: Recursive character splitting with overlap.
    - Tries to split on paragraphs, then sentences, then words
    - CHUNK_SIZE=800 chars balances context richness vs. retrieval precision
    - CHUNK_OVERLAP=150 prevents context loss at boundaries
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    print(f"\n✂️  Chunking with size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}...")
    chunks = splitter.split_documents(docs)

    # Enrich metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        if "page" not in chunk.metadata:
            chunk.metadata["page"] = "N/A"

    print(f"   📦 Created {len(chunks)} chunks from {len(docs)} document page(s)")
    return chunks


def build_vector_store(chunks: List[Document]) -> FAISS:
    """Embed chunks in batches and store in FAISS."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set. Please set it in your .env file.")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=api_key,
    )

    print(f"\n🔢 Embedding {len(chunks)} chunks using '{EMBEDDING_MODEL}'...")
    print("   (Batching all chunks — this may take a moment...)")

    # FAISS.from_documents handles batching internally
    start = time.time()
    vector_store = FAISS.from_documents(chunks, embeddings)
    elapsed = time.time() - start

    print(f"   ✅ Embeddings created in {elapsed:.1f}s")
    return vector_store


def save_vector_store(vector_store: FAISS, chunks: List[Document]) -> None:
    """Persist vector store and metadata to disk."""
    os.makedirs("vector_store", exist_ok=True)

    # Save FAISS index
    vector_store.save_local(VECTOR_STORE_PATH)
    print(f"\n💾 Vector store saved to '{VECTOR_STORE_PATH}/'")

    # Save metadata for display
    metadata = [
        {
            "chunk_id": c.metadata.get("chunk_id"),
            "source_file": c.metadata.get("source_file", "unknown"),
            "page": c.metadata.get("page", "N/A"),
            "preview": c.page_content[:120].replace("\n", " "),
        }
        for c in chunks
    ]
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"💾 Metadata saved to '{METADATA_PATH}'")


def run_indexing(data_dir: str = "data") -> None:
    """Full indexing pipeline: load → chunk → embed → store."""
    print("=" * 60)
    print("  RAG PIPELINE — INDEXING STEP")
    print("=" * 60)

    docs = load_documents(data_dir)
    chunks = chunk_documents(docs)
    vector_store = build_vector_store(chunks)
    save_vector_store(vector_store, chunks)

    print("\n🎉 Indexing complete! Run query.py to start asking questions.\n")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_indexing()
