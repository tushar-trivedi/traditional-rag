from langchain_ollama import ChatOllama
from config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    PERSIST_DIR,
    LLM_MODEL,
    LLM_TEMPERATURE,
)
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore

class RAGPipeline:
    """Orchestrates the full RAG pipeline: ingest documents and answer queries."""

    def __init__(
        self,
        data_dir: str = DATA_DIR,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        embedding_model: str = EMBEDDING_MODEL,
        collection_name: str = COLLECTION_NAME,
        persist_dir: str = PERSIST_DIR,
        llm_model: str = LLM_MODEL,
        llm_temperature: float = LLM_TEMPERATURE,
    ):
        self.loader = DocumentLoader(data_dir=data_dir)
        self.splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = EmbeddingModel(model_name=embedding_model)
        self.store = VectorStore(collection_name=collection_name, persist_dir=persist_dir)
        self.llm = ChatOllama(model=llm_model, temperature=llm_temperature)

    def ingest(self) -> None:
        """Load documents, chunk, embed, and store in the vector database."""
        documents = self.loader.load()
        chunks = self.splitter.split(documents)
        texts = [chunk.page_content for chunk in chunks]

        print("Creating embeddings...")
        embeddings = self.embedder.embed_documents(texts)
        self.store.add(texts, embeddings)
        print(f"Ingestion complete. {self.store.count()} documents in vector store.")

    def query(self, question: str, k: int = 3) -> str:
        """Retrieve relevant context and generate an answer using the LLM."""
        query_embedding = self.embedder.embed_query(question)
        results = self.store.search(query_embedding, k=k)
        context = "\n\n".join(results["documents"][0])

        prompt = f"""Use the following context to answer the question. If the context does not contain enough information, say so.

Context:
{context}

Question:
{question}"""

        response = self.llm.invoke(prompt)
        return response.content