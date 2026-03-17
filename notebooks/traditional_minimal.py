# 0. neccessary imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
import uuid

# 1. Load Document
loader = PyPDFLoader("src/Metamorphosis.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} documents.")

# 2. Chunk Documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks.")

# 3. Create Embeddings
# embed_model = SentenceTransformer("all-MiniLM-L6-v2")
embed_model = HuggingFaceEmbeddings(model_name="mixedbread-ai/mxbai-embed-large-v1")
texts = [doc.page_content for doc in chunks]
print("Creating embeddings...")
embeddings = embed_model.embed_documents(texts)
print("Embeddings created.")


# 4. Store in ChromaDB
print("Storing in ChromaDB...")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("rag_collection")
print("Adding documents to ChromaDB...")

ids = [str(uuid.uuid4()) for _ in texts]

collection.add(
    ids=ids,
    embeddings=embeddings,
    documents=texts
)
print("Documents added to ChromaDB.")
# 5. Query

query = "What did Kafka Said in Metamorphisis what is this book about?"
query_embedding = embed_model.embed_query(query)

print("Querying ChromaDB for creating Augment Prompt...")
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

context = "\n\n".join(results["documents"][0])

# 6. Send to LLM
llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0.7
)

prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question:
{query}
"""
print("Sending to LLM...")
response = llm.invoke(prompt)
print("\nUser Query: \n", query)
print("\nAI Response: \n",response.content)



# =============================Interactive Way========================================

# user_input = input("\nAsk another question (or 'exit' to quit): ")
# while user_input.lower() != "exit":
    
#     query_embedding = embed_model.embed_query(user_input)

#     print("Querying ChromaDB for creating Augment Prompt...")
#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=3
#     )

#     context = "\n\n".join(results["documents"][0])

#     prompt = f"""
#     Use the context below to answer the question.

#     Context:
#     {context}

#     Question:
#     {user_input}
#     """
#     print("Sending to LLM...")
#     response = llm.invoke(prompt)
#     print("\nUser Query: \n", user_input)
#     print("\nAI Response: \n",response.content)
#     user_input = input("\nEnter: ")