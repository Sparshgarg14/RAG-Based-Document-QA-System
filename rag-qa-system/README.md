# RAG QA System with RAGAS Evaluation

A production-grade Retrieval Augmented Generation pipeline with end-to-end evaluation metrics.

## Architecture

```
Ingestion Pipeline (offline)
  Documents → Chunker → Embedder → ChromaDB

Query Pipeline (online · FastAPI)
  User query → Query rewriter → Retriever → Generator → API response

Eval Pipeline (RAGAS)
  Faithfulness · Answer relevancy · Context precision · Context recall
```

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangChain |
| Vector store | ChromaDB (local) |
| Embeddings | OpenAI text-embedding-3-small |
| LLM | GPT-4o-mini |
| API | FastAPI + Pydantic |
| Evaluation | RAGAS |

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your OPENAI_API_KEY to .env

# 3. Add documents to ingest
cp your_docs/*.pdf ./data/docs/

# 4. Build the vector store
python scripts/ingest.py --source ./data/docs

# 5. Start the API
uvicorn src.api.app:app --reload --port 8000

# 6. Run evaluation
python scripts/run_eval.py --test-file ./data/eval_dataset.json
```

## API usage

```bash
# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the documents?"}'

# Response
{
  "question": "What is the main topic of the documents?",
  "answer": "Based on the provided context...",
  "sources": ["doc1.pdf", "doc2.pdf"],
  "rewritten_query": "main topic subject matter documents",
  "num_chunks_used": 5
}

# Ingest new documents
curl -X POST http://localhost:8000/ingest/dir \
  -d '{"directory": "./data/docs"}'

# Ingest from URLs
curl -X POST http://localhost:8000/ingest/urls \
  -d '{"urls": ["https://example.com/page1"]}'
```

## RAGAS evaluation metrics

| Metric | What it measures | Good score |
|---|---|---|
| Faithfulness | Is the answer supported by retrieved context? (no hallucination) | > 0.85 |
| Answer relevancy | Does the answer actually address the question? | > 0.80 |
| Context precision | Are the retrieved chunks relevant to the query? | > 0.75 |
| Context recall | Did retrieval find all the information needed? | > 0.70 |

## Project structure

```
rag-qa-system/
├── src/
│   ├── ingestion/
│   │   └── document_loader.py   # PDF, text, URL loading + chunking
│   ├── retrieval/
│   │   ├── vector_store.py      # ChromaDB wrapper
│   │   └── query_rewriter.py    # Query expansion for better recall
│   ├── generation/
│   │   └── generator.py         # Grounded answer generation
│   ├── eval/
│   │   └── evaluator.py         # RAGAS evaluation pipeline
│   ├── api/
│   │   └── app.py               # FastAPI application
│   └── rag_pipeline.py          # Orchestrator (wires everything)
├── scripts/
│   ├── ingest.py                # CLI to build vector store
│   └── run_eval.py              # CLI to run RAGAS evaluation
├── data/
│   ├── docs/                    # Put your documents here
│   └── eval_dataset.json        # Test Q&A pairs for evaluation
├── requirements.txt
└── .env.example
```

## Design decisions worth discussing in interviews

**Why ChromaDB?** Local, zero-infra, persistent. Can swap to Pinecone or Weaviate by changing one class.

**Why query rewriting?** Short/vague queries perform poorly in cosine similarity search. Expanding them to keyword-rich queries significantly improves context precision.

**Why temperature=0.0 for generation?** Grounded QA needs determinism, not creativity. We want the LLM to extract, not invent.

**Why RAGAS over manual checks?** RAGAS uses an LLM-as-judge pattern to score at scale. Running it on a curated test set gives objective, reproducible numbers you can track across experiments.

**Possible extensions:**
- Add re-ranking (cross-encoder) for better context precision
- Add hybrid search (BM25 + vector) for better recall on keyword queries
- Swap ChromaDB for Pinecone for production multi-tenant scale
- Add streaming responses via FastAPI StreamingResponse
- Add a simple Streamlit UI for non-technical demo
