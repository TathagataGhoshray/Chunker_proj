import os
import time

from config import PDF_DIR
from parser import PDFParser
from chunker import DocumentChunker
from embedder import DocumentEmbedder
from search import SemanticSearcher
from llm import LocalLLM


def main():

    pdf_name = "TVS_data.pdf"

    pdf_path = os.path.join(PDF_DIR, pdf_name)

    # -----------------------------------------------------
    # STEP 1
    # Parse PDF
    # -----------------------------------------------------

    parser = PDFParser()
    parser.parse_pdf(pdf_path)

    # -----------------------------------------------------
    # STEP 2
    # Chunk & Embed
    # -----------------------------------------------------

    chunker = DocumentChunker()
    chunker.chunk_document(source_name=pdf_name)

    embedder = DocumentEmbedder()
    embedder.create_embeddings()

    print("\nInitializing RAG Components...\n")

    searcher = SemanticSearcher()

    llm = LocalLLM()

    print("=" * 80)
    print("Interactive Document Chat")
    print("=" * 80)

    print("Type your question.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("Ask a question > ").strip()

        if not question:
            print("Please enter a question.\n")
            continue

        if question.lower() in ["exit", "quit", "q"]:
            print("\nGoodbye!")
            break

        total_start = time.perf_counter()

        search_query = llm.rewrite_question(question)

        results = searcher.search(search_query)

        searcher.display_results(results)

        context = searcher.build_context(results)

        if not context:

            print("\nNo relevant context found.\n")
            continue

        answer = llm.generate_response(
            question,
            context
        )

        total_end = time.perf_counter()

        print("\n")
        print("=" * 80)
        print("ANSWER")
        print("=" * 80)

        print(answer)

        print("\n")
        print("=" * 80)
        print(f"Total Time : {(total_end-total_start):.3f} sec")
        print("=" * 80)
        print()


if __name__ == "__main__":
    main()