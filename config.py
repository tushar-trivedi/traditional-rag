# ===== Configuration =====
# All configurable values in one place.
# Edit these to customize the pipeline.

# Data
DATA_DIR = "./data"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embedding
EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"

# Vector Store (ChromaDB)
COLLECTION_NAME = "rag_collection"
PERSIST_DIR = "./chroma_db"

# LLM (Ollama)
LLM_MODEL = "llama3.1:8b"
LLM_TEMPERATURE = 0.7