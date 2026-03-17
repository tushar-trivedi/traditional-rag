# RAG Pipeline

**Retrieval-Augmented Generation** pipeline built with LangChain, ChromaDB, and Ollama. Drop documents into the `data/` folder, ingest them into a vector store, and ask questions — the LLM answers using your documents as context.

## Architecture

```
data/                      Documents (PDF, TXT, MD)
  │
  ▼
DocumentLoader             Load all files from a directory
  │
  ▼
TextSplitter               Chunk documents (1000 chars, 200 overlap)
  │
  ▼
EmbeddingModel             Generate embeddings (HuggingFace)
  │
  ▼
VectorStore                Store & retrieve embeddings (ChromaDB)
  │
  ▼
RAGPipeline.query()        Retrieve context → Augment prompt → LLM → Answer
```

## Project Structure

```
rag/
├── main.py                 # Entry point (ingest / query)
├── config.py               # All configurable values
├── src/
│   ├── __init__.py
│   ├── document_loader.py  # DocumentLoader — loads files from data/
│   ├── text_splitter.py    # TextSplitter — chunks documents
│   ├── embedding.py        # EmbeddingModel — HuggingFace embeddings
│   ├── vector_store.py     # VectorStore — ChromaDB wrapper
│   └── rag_pipeline.py     # RAGPipeline — orchestrates the full flow
├── data/                   # Place your documents here
│   └── Metamorphosis.pdf
├── notebooks/
│   └── traditional_minimal.py  # Minimal procedural reference script
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Design Principles

- **Separation of concerns** — each class handles one responsibility
- **Swappable components** — change the embedding model, vector DB, or LLM without rewriting the pipeline
- **Persistent vector store** — embeddings survive restarts, no re-embedding needed
- **Directory-based loading** — drop any PDF, TXT, or MD file into `data/` and ingest

## Prerequisites

- **Python 3.13+**
- **Ollama** installed, running, and a model pulled:
  ```bash
  # Download Ollama: https://ollama.com/download

  # Start the Ollama server (keep this running in a separate terminal)
  ollama serve

  # Pull the LLM model
  ollama pull llama3.1:8b
  ```
  > **Note:** `ollama serve` must be running before you use the pipeline. If you get a `Connection refused` error, it means Ollama is not running.

## Setup

```bash
# Clone the repository
git clone https://github.com/tushar-trivedi/traditional-rag.git

cd rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Add Documents

Place your PDF, TXT, or Markdown files in the `data/` directory.

### 2. Run

```bash
python main.py
```

On first run, it automatically ingests documents from `data/` (loads, chunks, embeds, stores in ChromaDB), then starts an interactive Q&A loop.

```
Question: What is Metamorphosis about?

Thinking...

Answer:
Metamorphosis by Franz Kafka tells the story of Gregor Samsa, a traveling
salesman who wakes up one morning to find himself transformed into a giant
insect...
```

Type `exit` to quit.

### Re-ingest Documents

If you add new files to `data/`, force a re-ingest:

```bash
python main.py ingest
```

## Components

| Class | File | Responsibility |
|---|---|---|
| `DocumentLoader` | `src/document_loader.py` | Loads PDF, TXT, MD files from a directory |
| `TextSplitter` | `src/text_splitter.py` | Chunks documents using recursive character splitting |
| `EmbeddingModel` | `src/embedding.py` | Generates embeddings via HuggingFace models |
| `VectorStore` | `src/vector_store.py` | Stores and retrieves vectors using ChromaDB |
| `RAGPipeline` | `src/rag_pipeline.py` | Orchestrates ingest and query workflows |

## Configuration

All settings are centralized in `config.py`:

```python
# config.py
DATA_DIR = "./data"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
COLLECTION_NAME = "rag_collection"
PERSIST_DIR = "./chroma_db"
LLM_MODEL = "llama3.1:8b"
LLM_TEMPERATURE = 0.7
```

Edit `config.py` to change the embedding model, LLM, chunk size, or any other parameter. No need to touch the pipeline code.

## Tech Stack

- **LangChain** — document loading, text splitting, LLM integration
- **ChromaDB** — persistent vector database
- **HuggingFace** — embedding model (`mixedbread-ai/mxbai-embed-large-v1`)
- **Ollama** — local LLM inference (`llama3.1:8b`)

## Notes

- On first run, the HuggingFace embedding model (~1.3 GB) will be downloaded automatically. You may see a warning:
  ```
  Warning: You are sending unauthenticated requests to the HF Hub.
  ```
  This is harmless. To suppress it, set a [HuggingFace token](https://huggingface.co/settings/tokens):
  ```bash
  export HF_TOKEN=your_token_here
  ```

## Design Choices

| Decision | Why |
|---|---|
| **Class-based architecture** | Each component (loader, splitter, embedder, store) is a separate class with one responsibility. This makes it easy to swap any part — replace ChromaDB with FAISS, or Ollama with OpenAI — without rewriting the pipeline. |
| **ChromaDB** | Lightweight, persistent, and requires no server setup. Ideal for local development. In production, can be swapped for Pinecone, Weaviate, or FAISS. |
| **Ollama (local LLM)** | Runs fully offline with no API keys. Data stays private on your machine. Can be swapped for OpenAI or Groq by changing one parameter. |
| **HuggingFace embeddings (local)** | Free, no API dependency, runs offline. Trade-off: first run downloads the model, but after that it's cached locally. |
| **DirectoryLoader** | Automatically detects file types (PDF, TXT, MD) in `data/`. Drop any supported file in and ingest — no code changes needed. Extensible to new formats. |
| **Persistent vector store** | Embedding is computationally expensive. Persist once, query many times. Only re-ingest when documents change. |
| **Chunking with overlap** | Documents are split into 1000-char chunks with 200-char overlap. Overlap preserves context at chunk boundaries so meaning isn't lost mid-sentence. |
