import chromadb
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

    def search(self, query, top_k=None):

        if top_k is None:
            top_k = 5

        embedding = self.model.encode(query).tolist()

        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k
        )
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

        for rank, (
                chunk_id,
                metadata,
                distance
        ) in enumerate(
            sorted_results,
            start=1
        ):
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

                "content": metadata.get("content", ""),

                # -------------------------
                # Audio Metadata
                # -------------------------

                "start_time": metadata.get("start_time", ""),

                "end_time": metadata.get("end_time", ""),

                "duration": metadata.get("duration", 0),

                "segment_start": metadata.get("segment_start", 0),

                "segment_end": metadata.get("segment_end", 0),

                "language": metadata.get("language", "")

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
            print(f"Type     : {result['type']}")
            if result["type"].lower() == "audio":

                print(
                    f"Time     : "
                    f"{result['start_time']} -> "
                    f"{result['end_time']}"
                )

                print(
                    f"Duration : "
                    f"{result['duration']:.2f} sec"
                )

                print(
                    f"Segments : "
                    f"{result['segment_start']} -> "
                    f"{result['segment_end']}"
                )

                print(
                    f"Language : "
                    f"{result['language']}"
                )
            else:
                print(f"Heading  : {result['heading']}")
                print(f"Page     : {result['page']}")
            print(f"Words    : {result['word_count']}")

            print("\nContent")
            print("-" * 60)
            print(result["content"])

        print("\n" + "=" * 80)
        print(f"Total Results : {len(results)}")
        print("=" * 80)

    def build_context(self, results):
        """
            Build an optimized context string from semantic search results.

            Steps:
            1. Remove low-quality chunks.
            2. Remove duplicates.
            3. Limit total context size.
            4. Return the formatted context.
            """
        accepted_audio = []
        context_parts = []
        seen_chunks = set()

        total_words = 0
        filtered_count = 0
        duplicate_count = 0

        if not results:
            return ""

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

            if result["type"].lower() == "audio":

                chunk = (
                    "=====================================================\n"
                    f"Document : {result['document']}\n"
                    f"Source   : {result['source']}\n"
                    f"Type     : Audio\n"
                    f"Timestamp: {result['start_time']} - "
                    f"{result['end_time']}\n"
                    f"Duration : {result['duration']:.2f} sec\n"
                    "-----------------------------------------------------\n"
                    f"{result['content']}\n"
                )
            else:
                chunk = (
                    "=====================================================\n"
                    f"Document : {result['document']}\n"
                    f"Heading  : {result['heading']}\n"
                    f"Page     : {result['page']}\n"
                    f"Type     : {result['type']}\n"
                    "-----------------------------------------------------\n"
                    f"{result['content']}\n"
                )

            context_parts.append(chunk)
            if result["type"].lower() == "audio":
                accepted_audio.append(
                    (
                        result["start_time"],
                        result["end_time"]
                    )
                )

        audio_chunks = len(accepted_audio)
        print("\n========================================")
        print("Retrieval Statistics")
        print("========================================")
        print(f"Original Chunks  : {len(results)}")
        print(f"Rejected Chunks  : {filtered_count}")
        print(f"Duplicate Chunks : {duplicate_count}")
        print(f"Context Chunks   : {len(context_parts)}")
        print(f"Total Words      : {total_words}")
        print(f"Audio Chunks     : {audio_chunks}")

        if not context_parts:
            print("\nNo chunks satisfied the similarity threshold.")
            return ""

        separator = "\n\n" + ("-" * 80) + "\n\n"

        context = separator.join(context_parts)

        print(f"Context Size : {len(context)} characters")


        if accepted_audio:
            print("\nRetrieved Audio Timeline")
            print("------------------------")
            for start, end in accepted_audio:
                print(f"{start} -> {end}")

        return context