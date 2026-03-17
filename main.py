import sys
from src.rag_pipeline import RAGPipeline

def main():
    rag = RAGPipeline()

    # Explicit ingest command: python main.py ingest
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        rag.ingest()
        return

    # Auto-ingest if vector store is empty
    if rag.store.count() == 0:
        print("Vector store is empty. Ingesting documents from data/ ...")
        rag.ingest()

    print(f"\nVector store has {rag.store.count()} documents.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if question.lower() == "exit":
            break
        if not question:
            continue

        print("\nThinking...\n")
        answer = rag.query(question)
        print(f"Answer:\n{answer}\n")

if __name__ == "__main__":
    main()