"""
Retrieval and Answer Generation Module
Loads the FAISS index, retrieves relevant chunks, and generates grounded answers.
"""

import os
import sys
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import Document
from langchain.prompts import PromptTemplate


# ─── Configuration ────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-3.5-turbo"
VECTOR_STORE_PATH = "vector_store/faiss_index"
TOP_K = 5  # Number of chunks to retrieve (configurable)

# ─── Prompt Template ──────────────────────────────────────────────────────────

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
- Answer ONLY using information from the context below.
- If the answer is not in the context, say: "I'm sorry, I couldn't find information about that in the provided documents."
- Do NOT use your own training knowledge to answer.
- Always cite the source document(s) at the end of your answer.
- Be clear, concise, and accurate.

Context:
{context}

Question: {question}

Answer (with source citations):""",
)


def load_vector_store() -> FAISS:
    """Load the persisted FAISS vector store from disk."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set. Please set it in your .env file.")

    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError(
            f"Vector store not found at '{VECTOR_STORE_PATH}'.\n"
            "Please run the indexing step first:\n"
            "  python src/ingest.py"
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=api_key,
    )
    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vector_store


def retrieve_chunks(
    vector_store: FAISS,
    query: str,
    k: int = TOP_K,
) -> List[Tuple[Document, float]]:
    """Embed query and retrieve top-k most relevant chunks with similarity scores."""
    results = vector_store.similarity_search_with_score(query, k=k)
    return results


def format_context(results: List[Tuple[Document, float]]) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    context_parts = []
    for doc, score in results:
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "N/A")
        context_parts.append(
            f"[Source: {source}, Page: {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(context_parts)


def generate_answer(llm: ChatOpenAI, context: str, question: str) -> str:
    """Generate a grounded answer using the LLM and retrieved context."""
    prompt = RAG_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)
    return response.content


def display_sources(results: List[Tuple[Document, float]]) -> None:
    """Print source chunks and similarity scores."""
    print("\n" + "─" * 60)
    print("📎 SOURCE CHUNKS RETRIEVED:")
    print("─" * 60)
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "N/A")
        preview = doc.page_content[:200].replace("\n", " ")
        print(f"\n[{i}] 📄 {source}  |  Page: {page}  |  Score: {score:.4f}")
        print(f"    {preview}...")


def run_query_loop(k: int = TOP_K) -> None:
    """Interactive query loop."""
    print("=" * 60)
    print("  RAG PIPELINE — QUERY STEP")
    print("=" * 60)
    print(f"⚙️  Settings: model={LLM_MODEL}, top_k={k}")
    print("\nLoading vector store...")

    vector_store = load_vector_store()
    api_key = os.getenv("OPENAI_API_KEY")
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        openai_api_key=api_key,
    )

    print("✅ Ready! Type your question (or 'exit' to quit).\n")

    while True:
        try:
            question = input("❓ Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Goodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break

        print("\n🔍 Retrieving relevant chunks...")
        results = retrieve_chunks(vector_store, question, k=k)
        context = format_context(results)

        print("🤖 Generating answer...\n")
        answer = generate_answer(llm, context, question)

        print("─" * 60)
        print("💬 ANSWER:")
        print("─" * 60)
        print(answer)

        display_sources(results)
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    # Allow overriding top_k via CLI: python src/query.py --k 3
    k = TOP_K
    if "--k" in sys.argv:
        idx = sys.argv.index("--k")
        try:
            k = int(sys.argv[idx + 1])
        except (IndexError, ValueError):
            pass

    run_query_loop(k=k)
