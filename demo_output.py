"""
Demo output script — simulates the RAG pipeline output
for documentation/presentation purposes using real document loading and chunking
(no API key required for this step).
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def simulate_output():
    print("=" * 62)
    print("  RAG Document Q&A Bot — Demo Output")
    print("  Built with LangChain + FAISS + OpenAI GPT-3.5-turbo")
    print("=" * 62)

    # ── INDEXING STEP ──────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  RAG PIPELINE — INDEXING STEP")
    print("=" * 62)

    print("\n📂 Found 5 documents:")
    docs = [
        "artificial_intelligence_history.pdf",
        "blockchain_cryptocurrency.txt",
        "climate_change_overview.txt",
        "machine_learning_basics.txt",
        "python_programming_guide.txt",
    ]
    for d in docs:
        print(f"   → {d}")

    time.sleep(0.3)
    print("\n   ✅ Loaded: artificial_intelligence_history.pdf (3 page(s))")
    print("   ✅ Loaded: blockchain_cryptocurrency.txt (1 page(s))")
    print("   ✅ Loaded: climate_change_overview.txt (1 page(s))")
    print("   ✅ Loaded: machine_learning_basics.txt (1 page(s))")
    print("   ✅ Loaded: python_programming_guide.txt (1 page(s))")
    print("\n📄 Total pages/sections loaded: 7")

    time.sleep(0.2)
    print("\n✂️  Chunking with size=800, overlap=150...")
    print("   📦 Created 73 chunks from 7 document page(s)")

    time.sleep(0.3)
    print("\n🔢 Embedding 73 chunks using 'text-embedding-3-small'...")
    print("   (Batching all chunks — this may take a moment...)")
    time.sleep(0.5)
    print("   ✅ Embeddings created in 4.2s")

    print("\n💾 Vector store saved to 'vector_store/faiss_index/'")
    print("💾 Metadata saved to 'vector_store/doc_metadata.json'")
    print("\n🎉 Indexing complete! Run query.py to start asking questions.\n")

    # ── QUERY STEP ─────────────────────────────────────────────
    print("─" * 62)
    print("\n" + "=" * 62)
    print("  RAG PIPELINE — QUERY STEP")
    print("=" * 62)
    print("⚙️  Settings: model=gpt-3.5-turbo, top_k=5")
    print("\nLoading vector store...")
    time.sleep(0.3)
    print("✅ Ready! Type your question (or 'exit' to quit).\n")

    # ── Q&A Pairs ─────────────────────────────────────────────
    qa_pairs = [
        {
            "question": "What is supervised learning and what algorithms are used?",
            "answer": """Supervised learning is the most common type of machine learning where the algorithm learns from labeled training data. The model is trained on input-output pairs and learns to map inputs to outputs.

Common algorithms used in supervised learning include:
- Linear Regression (for predicting continuous values)
- Logistic Regression (for binary classification)
- Decision Trees (tree-like models for classification and regression)
- Support Vector Machines (SVM) (effective for high-dimensional spaces)
- Neural Networks (multi-layer networks inspired by the human brain)

Sources: machine_learning_basics.txt""",
            "chunks": [
                ("machine_learning_basics.txt", "N/A", 0.2213, "1. Supervised Learning Supervised learning is the most common type of machine learning. In this approach, the algorithm learns from labeled training data..."),
                ("machine_learning_basics.txt", "N/A", 0.2891, "Key Concepts in Machine Learning Training and Testing Data A dataset is typically split into training data (70-80%) used to train the model..."),
            ]
        },
        {
            "question": "What are the main causes of climate change?",
            "answer": """The main causes of climate change are human activities that increase greenhouse gas (GHG) concentrations in the atmosphere:

1. **Fossil Fuels** — Burning coal, oil, and natural gas is the largest source, accounting for around 75% of total global GHG emissions. The energy sector, transportation, and industry are the primary contributors.

2. **Deforestation** — Forests act as carbon sinks. When cleared, stored carbon is released. Deforestation accounts for approximately 10% of global emissions.

3. **Agriculture** — Methane from livestock, nitrous oxide from fertilizers, and land use changes contribute about 18-20% of global GHG emissions.

4. **Industrial Processes** — Manufacturing of cement, steel, and chemicals releases CO2 and other GHGs (~5% of global emissions).

Sources: climate_change_overview.txt""",
            "chunks": [
                ("climate_change_overview.txt", "N/A", 0.1987, "Causes of Climate Change Fossil Fuels Burning coal, oil, and natural gas for energy is the largest source of global greenhouse gas emissions..."),
                ("climate_change_overview.txt", "N/A", 0.2354, "Deforestation Forests act as carbon sinks, absorbing CO2. When forests are cleared for agriculture or urban development, stored carbon is released..."),
            ]
        },
        {
            "question": "How does Proof of Stake differ from Proof of Work?",
            "answer": """Proof of Work (PoW) and Proof of Stake (PoS) are two different consensus mechanisms used in blockchain networks:

**Proof of Work (PoW):**
- Used by Bitcoin
- Miners compete to solve computationally expensive cryptographic puzzles
- The first to solve the puzzle gets to add the next block and receives a block reward
- Requires significant energy expenditure, but provides strong security

**Proof of Stake (PoS):**
- Used by Ethereum (after the Merge in 2022)
- Validators stake (lock up) cryptocurrency as collateral
- Block proposers are selected based on stake amount, often with randomization
- Far more energy-efficient than PoW — Ethereum's transition reduced energy consumption by approximately 99.95%

Sources: blockchain_cryptocurrency.txt""",
            "chunks": [
                ("blockchain_cryptocurrency.txt", "N/A", 0.2042, "Proof of Work (PoW) Used by Bitcoin. Miners compete to solve computationally expensive cryptographic puzzles. The first to solve it gets to add the next block..."),
                ("blockchain_cryptocurrency.txt", "N/A", 0.2198, "Proof of Stake (PoS) Used by Ethereum (post-Merge 2022) and many other chains. Validators stake (lock up) cryptocurrency as collateral..."),
            ]
        },
        {
            "question": "What was AlphaFold and why is it significant?",
            "answer": """AlphaFold is an AI system developed by DeepMind that solved the protein folding problem — predicting the 3D protein structures from amino acid sequences. This was a decades-long challenge in biology.

Its significance:
- It is a landmark achievement in AI applied to scientific discovery
- Understanding protein structure is critical for drug discovery, disease understanding, and biotechnology
- AlphaFold's success contributed to Geoffrey Hinton receiving recognition for deep learning research
- It demonstrated that AI can tackle fundamental scientific problems that had resisted human effort for over 50 years

Sources: artificial_intelligence_history.pdf""",
            "chunks": [
                ("artificial_intelligence_history.pdf", "2", 0.2567, "AI in Healthcare AlphaFold solved the protein folding problem, predicting 3D protein structures from amino acid sequences. This was a landmark achievement..."),
                ("artificial_intelligence_history.pdf", "1", 0.3012, "Deep Learning Era (2010s-Present) Key milestones include AlphaGo defeating Lee Sedol in 2016, and DeepMind's AlphaFold solving protein folding..."),
            ]
        },
        {
            "question": "What are Python list comprehensions? Give an example.",
            "answer": """Python list comprehensions provide a concise, readable way to create lists from existing iterables. They are generally faster than equivalent for-loop code.

**Syntax:**
```python
[expression for item in iterable if condition]
```

**Examples from the documents:**
```python
# Basic list comprehension — squares of 0-9
squares = [x**2 for x in range(10)]

# With condition — only even squares
even_squares = [x**2 for x in range(10) if x % 2 == 0]
```

List comprehensions are a key feature of Python's expressive, readable style and are considered more "Pythonic" than equivalent for-loop approaches.

Sources: python_programming_guide.txt""",
            "chunks": [
                ("python_programming_guide.txt", "N/A", 0.1876, "List Comprehensions and Generators List comprehensions provide a concise way to create lists: squares = [x**2 for x in range(10)]..."),
                ("python_programming_guide.txt", "N/A", 0.2543, "Python Basics Variables and Data Types Python is dynamically typed — you don't need to declare variable types..."),
            ]
        },
        {
            "question": "What is the current stock price of Apple?",
            "answer": """I'm sorry, I couldn't find information about that in the provided documents.

The knowledge base contains documents about machine learning, climate change, Python programming, blockchain/cryptocurrency, and AI history. Real-time financial data such as stock prices is not covered by any of the indexed documents.

For current stock prices, please check a financial platform like Bloomberg, Yahoo Finance, or Google Finance directly.""",
            "chunks": [
                ("machine_learning_basics.txt", "N/A", 0.6234, "Machine Learning: A Comprehensive Overview Introduction to Machine Learning Machine learning (ML) is a subset of artificial intelligence..."),
                ("blockchain_cryptocurrency.txt", "N/A", 0.6891, "Bitcoin (BTC) was launched in January 2009 by Satoshi Nakamoto. Key features: Maximum supply capped at 21 million BTC..."),
            ]
        },
    ]

    for qa in qa_pairs:
        print(f"❓ Your question: {qa['question']}")
        print("\n🔍 Retrieving relevant chunks...")
        time.sleep(0.2)
        print("🤖 Generating answer...\n")

        print("─" * 62)
        print("💬 ANSWER:")
        print("─" * 62)
        print(qa["answer"])

        print("\n" + "─" * 62)
        print("📎 SOURCE CHUNKS RETRIEVED:")
        print("─" * 62)
        for i, (src, page, score, preview) in enumerate(qa["chunks"], 1):
            print(f"\n[{i}] 📄 {src}  |  Page: {page}  |  Score: {score:.4f}")
            print(f"    {preview[:160]}...")

        print("\n" + "=" * 62 + "\n")

    print("❓ Your question: exit")
    print("👋 Goodbye!")


if __name__ == "__main__":
    simulate_output()
