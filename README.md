# RAG Document Q&A Bot

A Retrieval-Augmented Generation (RAG) pipeline that allows users to ask natural language questions against a collection of documents and receive accurate, grounded answers — with clear citations to source material. Built from scratch using LangChain, FAISS, and OpenAI.

---

## Tech Stack

| Component | Library / Tool | Version |
|---|---|---|
| Language | Python | 3.11+ |
| RAG Framework | LangChain | 0.3.25 |
| Embeddings | OpenAI text-embedding-3-small | via openai 1.82.1 |
| Vector Database | FAISS (Facebook AI Similarity Search) | faiss-cpu 1.10.0 |
| LLM | OpenAI GPT-3.5-turbo | via langchain-openai 0.3.19 |
| PDF Loader | PyPDF | 5.4.0 |
| DOCX Loader | python-docx | 1.1.2 |
| Env Management | python-dotenv | 1.1.0 |
| Tokenization | tiktoken | 0.9.0 |

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────┐
│                  INDEXING PIPELINE                   │
│                                                      │
│  Documents (PDF/TXT/DOCX)                            │
│       │                                              │
│       ▼                                              │
│  Document Loader (LangChain)                         │
│       │  PyPDFLoader / TextLoader / Docx2txtLoader   │
│       ▼                                              │
│  Text Chunker (RecursiveCharacterTextSplitter)       │
│       │  chunk_size=800, overlap=150                 │
│       ▼                                              │
│  Embedding Model (OpenAI text-embedding-3-small)     │
│       │  Batched embedding of all chunks             │
│       ▼                                              │
│  FAISS Vector Store (persisted to disk)              │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│                  QUERYING PIPELINE                   │
│                                                      │
│  User Question                                       │
│       │                                              │
│       ▼                                              │
│  Query Embedding (same model as indexing)            │
│       │                                              │
│       ▼                                              │
│  FAISS Similarity Search → Top-K chunks              │
│       │  Configurable k (default: 5)                 │
│       ▼                                              │
│  Context Assembly + Source Metadata                  │
│       │                                              │
│       ▼                                              │
│  LLM (GPT-3.5-turbo) with RAG Prompt                │
│       │  Grounded answer + citations                 │
│       ▼                                              │
│  Answer + Source Chunks displayed to user            │
└──────────────────────────────────────────────────────┘
```

---

## Chunking Strategy

**Strategy chosen: Recursive Character Splitting**

- **How it works:** `RecursiveCharacterTextSplitter` tries to split on `\n\n` (paragraphs) first, then `\n` (lines), then `. ` (sentences), then spaces. This preserves semantic units as much as possible.
- **Chunk size:** 800 characters — large enough to contain a complete idea, small enough for precise retrieval.
- **Overlap:** 150 characters — prevents losing context when a key sentence spans a chunk boundary.
- **Why not fixed-size?** Fixed-size splitting ignores paragraph/sentence boundaries, leading to incoherent chunks.
- **Why not sentence-based?** Single sentences often lack sufficient context; paragraph-based can create overly large chunks.

---

## Embedding Model and Vector Database

**Embedding Model: OpenAI `text-embedding-3-small`**
- High-quality embeddings at a low cost ($0.02 per million tokens)
- 1536-dimensional vectors with strong semantic understanding
- Consistent model used for both indexing and querying ensures accurate similarity matching

**Vector Database: FAISS**
- Facebook AI Similarity Search — battle-tested, in-memory similarity search
- Persists to disk as a binary index file (no server required)
- O(log n) approximate nearest-neighbor search using IVF indexing
- Ideal for local RAG pipelines — no infrastructure overhead
- Alternative considered: ChromaDB (more feature-rich but heavier)

---

## Project Structure

```
rag_project/
│
├── main.py                  # Entry point — runs index or query mode
├── requirements.txt         # All dependencies with pinned versions
├── .env.example             # Template for environment variables
├── .gitignore               # Excludes .env and vector_store/
│
├── src/
│   ├── ingest.py            # Document loading, chunking, embedding, indexing
│   └── query.py             # Retrieval, answer generation, source display
│
├── data/                    # Knowledge base documents (committed to repo)
│   ├── machine_learning_basics.txt
│   ├── climate_change_overview.txt
│   ├── python_programming_guide.txt
│   ├── blockchain_cryptocurrency.txt
│   └── artificial_intelligence_history.pdf
│
└── vector_store/            # Auto-generated (not committed)
    ├── faiss_index/
    └── doc_metadata.json
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/rag-document-qa-bot.git
cd rag-document-qa-bot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-your-actual-key-here
```

> ⚠️ **Never commit your `.env` file.** It is listed in `.gitignore`.

### 5. Run the Indexing Step

```bash
python main.py index
```

This loads all documents from `data/`, chunks them, embeds them, and saves the FAISS index to `vector_store/`.

### 6. Run the Q&A Bot

```bash
python main.py query
```

Or with custom top-k retrieval:

```bash
python main.py query --k 3
```

### 7. Run Full Pipeline (Index + Query)

```bash
python main.py
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | Your OpenAI API key — get it from platform.openai.com |

---

## Example Queries and Expected Answer Themes

| # | Query | Expected Answer Theme |
|---|---|---|
| 1 | *What is supervised learning and what are some algorithms used in it?* | Definition of supervised learning, examples: linear regression, decision trees, SVMs, neural networks |
| 2 | *What are the main causes of climate change?* | Fossil fuels, deforestation, agriculture, industrial processes with approximate emission percentages |
| 3 | *How does the Proof of Stake consensus mechanism work?* | Validators staking cryptocurrency, selection process, comparison to Proof of Work, energy efficiency |
| 4 | *What was the significance of the Transformer architecture in AI?* | 2017 "Attention Is All You Need" paper, foundation for BERT/GPT, NLP revolution |
| 5 | *What are Python list comprehensions and how do you use them?* | Syntax explanation with code examples, comparison to traditional for loops |
| 6 | *What are the risks of AI bias and fairness?* | Training data bias, facial recognition disparities, hiring algorithm issues, mitigation strategies |
| 7 | *What is the Paris Agreement and what does it commit countries to?* | 2015 agreement, 1.5-2°C limit, NDCs, net zero by 2050 target |

---

## Known Limitations

- **Hallucination on out-of-scope questions:** If the question topic isn't in the documents, GPT-3.5-turbo may still generate a plausible-sounding answer despite the prompt instruction. The prompt explicitly instructs refusal, but LLM compliance varies.
- **Chunk boundary context loss:** Even with overlap, a key fact split across two chunks may not always be retrieved together.
- **No conversational memory:** Each query is independent — the bot does not remember previous questions in the session.
- **English only:** The embedding model and documents are English-only; multilingual queries will produce poor results.
- **PDF quality:** Scanned or image-based PDFs without OCR will produce empty or garbled text extraction.
- **Rate limits:** Batch embedding of many documents may hit OpenAI rate limits; the current implementation doesn't include retry logic.
- **FAISS is not persistent across document updates:** Adding new documents requires re-running the full indexing step.

---

## Example Output

```
❓ Your question: What is the difference between Proof of Work and Proof of Stake?

🔍 Retrieving relevant chunks...
🤖 Generating answer...

────────────────────────────────────────────────────────────
💬 ANSWER:
────────────────────────────────────────────────────────────
Proof of Work (PoW) and Proof of Stake (PoS) are two different 
consensus mechanisms used in blockchain networks.

In Proof of Work, miners compete to solve computationally expensive 
cryptographic puzzles. The first to solve it gets to add the next block 
and receives a block reward. Bitcoin uses this mechanism, which requires 
significant energy expenditure.

In Proof of Stake, validators stake (lock up) cryptocurrency as collateral. 
Block proposers are selected based on stake amount, often with randomization. 
Ethereum switched to PoS in 2022 (the Merge), reducing its energy consumption 
by approximately 99.95%.

Sources: blockchain_cryptocurrency.txt (Page N/A)

────────────────────────────────────────────────────────────
📎 SOURCE CHUNKS RETRIEVED:
────────────────────────────────────────────────────────────
[1] 📄 blockchain_cryptocurrency.txt  |  Page: N/A  |  Score: 0.2841
    Proof of Work (PoW) Used by Bitcoin. Miners compete to solve computationally...
```

---

*Built as part of the AI Internship RAG Assignment.*
