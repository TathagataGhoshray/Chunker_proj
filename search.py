import chromadb
import time
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    TOP_K_RESULTS,
    MAX_DISTANCE,
    MAX_CONTEXT_WORDS
)

class SemanticSearcher:

    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Embedding model loaded.")

        print("\nConnecting to ChromaDB...")

        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        print("Connected successfully.")

        self.print_collection_info()

        print("\nSearcher is ready.\n")

    def print_collection_info(self):

        print("\n========== COLLECTION INFO ==========\n")

        print(f"Collection Name : {COLLECTION_NAME}")
        print(f"Total Chunks    : {self.collection.count()}")
        print(f"Embedding Size  : {self.model.get_embedding_dimension()}")

    def search(self, query):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        print("\n========================================")
        print("Semantic Search")
        print("========================================")

        print(f"\nQuery : {query}")

        print("\nGenerating query embedding...")

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        print(f"Embedding Dimension : {len(query_embedding)}")

        print("\nSearching ChromaDB...")
        start = time.perf_counter()

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=TOP_K_RESULTS,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )
        end = time.perf_counter()
        print(f"Search Time : {(end - start):.3f} sec")

        if not results["ids"] or not results["ids"][0]:
            print("No matching documents found.")
            return []

        print("Search completed.")
        print(f"Retrieved {len(results['ids'][0])} matching chunks.")

        return self.normalize_results(results)

    def normalize_results(self, results):
        normalized_results = []

        ids = results["ids"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        combined = zip(ids, metadatas, distances)

        sorted_results = sorted(
            combined,
            key=lambda x: x[2]
        )


        for rank, (chunk_id, metadata, distance) in enumerate(sorted_results, start=1):
            normalized_results.append({

                "rank": rank,

                "chunk_id": chunk_id,

                "distance": round(distance, 4),

                "document": metadata.get("document", ""),

                "source": metadata.get("source", ""),

                "heading": metadata.get("heading", ""),

                "page": metadata.get("page", 0),

                "type": metadata.get("type", ""),

                "word_count": metadata.get("word_count", 0),

                "content": metadata.get("content", "")

            })

        return normalized_results

    def display_results(self, results):
        """
        Display semantic search results in a readable format.
        """

        if not results:
            print("\nNo results to display.")
            return

        print("\n")
        print("=" * 80)
        print("SEARCH RESULTS")
        print("=" * 80)

        for result in results:
            print("\n" + "=" * 60)
            print(f"Rank #{result['rank']}")
            print("=" * 60)

            print(f"Distance : {result['distance']}")
            print(f"Document : {result['document']}")
            print(f"Source   : {result['source']}")
            print(f"Heading  : {result['heading']}")
            print(f"Page     : {result['page']}")
            print(f"Type     : {result['type']}")
            print(f"Words    : {result['word_count']}")

            print("\nContent")
            print("-" * 60)
            print(result["content"])

        print("\n" + "=" * 80)
        print(f"Total Results : {len(results)}")
        print("=" * 80)

    def build_context(self, results):
        print(">>> NEW build_context() is running")
        """
            Build an optimized context string from semantic search results.

            Steps:
            1. Remove low-quality chunks.
            2. Remove duplicates.
            3. Limit total context size.
            4. Return the formatted context.
            """

        if not results:
            return ""

        context_parts = []

        seen_chunks = set()

        total_words = 0

        filtered_count = 0

        duplicate_count = 0

        for result in results:

            if result["distance"] > MAX_DISTANCE:
                filtered_count += 1
                continue

            chunk_id = result["chunk_id"]

            if chunk_id in seen_chunks:
                duplicate_count += 1
                continue

            seen_chunks.add(chunk_id)

            words = result["word_count"]

            if total_words + words > MAX_CONTEXT_WORDS:
                break

            total_words += words

            chunk = (
                "============================================================\n"
                f"Document : {result['document']}\n"
                f"Heading  : {result['heading']}\n"
                f"Page     : {result['page']}\n"
                f"Type     : {result['type']}\n"
                "------------------------------------------------------------\n"
                f"{result['content']}\n"
            )

            context_parts.append(chunk)

        print("\n========================================")
        print("Retrieval Statistics")
        print("========================================")
        print(f"Original Chunks : {len(results)}")
        print(f"Rejected Chunks : {filtered_count}")
        print(f"Duplicate Chunks : {duplicate_count}")
        print(f"Context Chunks  : {len(context_parts)}")
        print(f"Total Words     : {total_words}")

        if not context_parts:
            print("\nNo chunks satisfied the similarity threshold.")
            return ""

        separator = "\n\n" + ("-" * 80) + "\n\n"

        context = separator.join(context_parts)

        print(f"Context Size : {len(context)} characters")

        return context