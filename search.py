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

        print(
            "Loading embedding model..."
        )

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print(
            "Embedding model loaded."
        )

        print(
            "\nConnecting to ChromaDB..."
        )

        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR
        )

        self.collection = (
            self.client.get_collection(
                name=COLLECTION_NAME
            )
        )

        print(
            "Connected successfully."
        )

        self.print_collection_info()

        print(
            "\nSearcher is ready.\n"
        )

    # =========================================================
    # COLLECTION INFORMATION
    # =========================================================

    def print_collection_info(self):

        print(
            "\n========== COLLECTION INFO ==========\n"
        )

        print(
            f"Collection Name : "
            f"{COLLECTION_NAME}"
        )

        print(
            f"Total Chunks    : "
            f"{self.collection.count()}"
        )

        print(
            f"Embedding Size  : "
            f"{self.model.get_embedding_dimension()}"
        )

    # =========================================================
    # SEMANTIC SEARCH
    # =========================================================

    def search(
            self,
            query,
            top_k=None,
            source=None
    ):

        if top_k is None:

            top_k = TOP_K_RESULTS

        print(
            "\nExecuting semantic search..."
        )

        print(
            f"Query  : {query}"
        )

        print(
            f"Top-K  : {top_k}"
        )

        if source:

            print(
                f"Source : {source}"
            )

        else:

            print(
                "Source : ALL"
            )

        # -----------------------------------------------------
        # Create query embedding
        # -----------------------------------------------------

        embedding = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        # -----------------------------------------------------
        # Build ChromaDB query
        # -----------------------------------------------------

        query_params = {

            "query_embeddings": [
                embedding
            ],

            "n_results": top_k
        }

        # -----------------------------------------------------
        # Restrict retrieval to selected source
        # -----------------------------------------------------

        if source:

            query_params["where"] = {

                "source": source
            }

        # -----------------------------------------------------
        # Execute search
        # -----------------------------------------------------

        results = self.collection.query(
            **query_params
        )

        # -----------------------------------------------------
        # Normalize results
        # -----------------------------------------------------

        return self.normalize_results(
            results
        )

    # =========================================================
    # NORMALIZE RESULTS
    # =========================================================

    def normalize_results(
            self,
            results
    ):

        normalized_results = []

        if not results:

            return normalized_results

        if not results.get("ids"):

            return normalized_results

        if not results["ids"]:

            return normalized_results

        ids = results["ids"][0]

        metadatas = results["metadatas"][0]

        distances = results["distances"][0]

        combined = zip(
            ids,
            metadatas,
            distances
        )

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

                "rank":
                    rank,

                "chunk_id":
                    chunk_id,

                "distance":
                    round(
                        distance,
                        4
                    ),

                "document":
                    metadata.get(
                        "document",
                        ""
                    ),

                "source":
                    metadata.get(
                        "source",
                        ""
                    ),

                "heading":
                    metadata.get(
                        "heading",
                        ""
                    ),

                "page":
                    metadata.get(
                        "page",
                        0
                    ),

                "type":
                    metadata.get(
                        "type",
                        ""
                    ),

                "word_count":
                    metadata.get(
                        "word_count",
                        0
                    ),

                "content":
                    metadata.get(
                        "content",
                        ""
                    ),

                # -------------------------------------------------
                # Audio / Video Transcript Metadata
                # -------------------------------------------------

                "start_time":
                    metadata.get(
                        "start_time",
                        ""
                    ),

                "end_time":
                    metadata.get(
                        "end_time",
                        ""
                    ),

                "duration":
                    metadata.get(
                        "duration",
                        0
                    ),

                "segment_start":
                    metadata.get(
                        "segment_start",
                        0
                    ),

                "segment_end":
                    metadata.get(
                        "segment_end",
                        0
                    ),

                "language":
                    metadata.get(
                        "language",
                        ""
                    ),

                # -------------------------------------------------
                # Video Frame Metadata
                # -------------------------------------------------

                "frame_number":
                    metadata.get(
                        "frame_number",
                        0
                    ),

                "timestamp":
                    metadata.get(
                        "timestamp",
                        ""
                    ),

                "timestamp_seconds":
                    metadata.get(
                        "timestamp_seconds",
                        0
                    ),

                "frame_path":
                    metadata.get(
                        "frame_path",
                        ""
                    )
            })

        return normalized_results

    # =========================================================
    # DISPLAY SEARCH RESULTS
    # =========================================================

    def display_results(
            self,
            results
    ):

        if not results:

            print(
                "\nNo results to display."
            )

            return

        print(
            "\n"
        )

        print(
            "=" * 80
        )

        print(
            "SEARCH RESULTS"
        )

        print(
            "=" * 80
        )

        for result in results:

            print(
                "\n" + "=" * 60
            )

            print(
                f"Rank #{result['rank']}"
            )

            print(
                "=" * 60
            )

            print(
                f"Distance : "
                f"{result['distance']}"
            )

            print(
                f"Document : "
                f"{result['document']}"
            )

            print(
                f"Source   : "
                f"{result['source']}"
            )

            print(
                f"Type     : "
                f"{result['type']}"
            )

            source_type = (
                result["type"]
                .lower()
            )

            # -------------------------------------------------
            # Audio / Video Transcript
            # -------------------------------------------------

            if source_type in [
                "audio",
                "video"
            ]:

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

            # -------------------------------------------------
            # Video Frame
            # -------------------------------------------------

            elif source_type == "video_frame":

                print(
                    f"Frame Number : "
                    f"{result['frame_number']}"
                )

                print(
                    f"Timestamp    : "
                    f"{result['timestamp']}"
                )

                print(
                    f"Frame Path   : "
                    f"{result['frame_path']}"
                )

            # -------------------------------------------------
            # PDF / Other
            # -------------------------------------------------

            else:

                print(
                    f"Heading  : "
                    f"{result['heading']}"
                )

                print(
                    f"Page     : "
                    f"{result['page']}"
                )

            print(
                f"Words    : "
                f"{result['word_count']}"
            )

            print(
                "\nContent"
            )

            print(
                "-" * 60
            )

            print(
                result["content"]
            )

        print(
            "\n" + "=" * 80
        )

        print(
            f"Total Results : "
            f"{len(results)}"
        )

        print(
            "=" * 80
        )

    # =========================================================
    # BUILD CONTEXT
    # =========================================================

    def build_context(
            self,
            results
    ):
        """
        Build an optimized context string from
        semantic search results.

        Steps:

        1. Remove low-quality chunks.
        2. Remove duplicates.
        3. Limit total context size.
        4. Format PDF, audio, video and video-frame
           information appropriately.
        """

        accepted_media = []

        context_parts = []

        seen_chunks = set()

        total_words = 0

        filtered_count = 0

        duplicate_count = 0

        if not results:

            return ""

        # -----------------------------------------------------
        # Process results
        # -----------------------------------------------------

        for result in results:

            # -------------------------------------------------
            # Distance filtering
            # -------------------------------------------------

            if result["distance"] > MAX_DISTANCE:

                filtered_count += 1

                continue

            # -------------------------------------------------
            # Duplicate filtering
            # -------------------------------------------------

            chunk_id = result["chunk_id"]

            if chunk_id in seen_chunks:

                duplicate_count += 1

                continue

            seen_chunks.add(
                chunk_id
            )

            # -------------------------------------------------
            # Word limit
            # -------------------------------------------------

            words = result["word_count"]

            if (
                total_words + words
                > MAX_CONTEXT_WORDS
            ):

                break

            total_words += words

            source_type = (
                result["type"]
                .lower()
            )

            # =================================================
            # AUDIO / VIDEO TRANSCRIPT
            # =================================================

            if source_type in [
                "audio",
                "video"
            ]:

                chunk = (

                    "=====================================================\n"

                    f"Document : "
                    f"{result['document']}\n"

                    f"Source   : "
                    f"{result['source']}\n"

                    f"Type     : "
                    f"{source_type.capitalize()}\n"

                    f"Timestamp: "
                    f"{result['start_time']} - "
                    f"{result['end_time']}\n"

                    f"Duration : "
                    f"{result['duration']:.2f} sec\n"

                    f"Language : "
                    f"{result['language']}\n"

                    "-----------------------------------------------------\n"

                    f"{result['content']}\n"
                )

                accepted_media.append(
                    (
                        source_type,
                        result["start_time"],
                        result["end_time"]
                    )
                )

            # =================================================
            # VIDEO FRAME
            # =================================================

            elif source_type == "video_frame":

                chunk = (

                    "=====================================================\n"

                    f"Document     : "
                    f"{result['document']}\n"

                    f"Source       : "
                    f"{result['source']}\n"

                    f"Type         : "
                    f"Video Frame\n"

                    f"Frame Number : "
                    f"{result['frame_number']}\n"

                    f"Timestamp    : "
                    f"{result['timestamp']}\n"

                    f"Frame Path   : "
                    f"{result['frame_path']}\n"

                    "-----------------------------------------------------\n"

                    f"{result['content']}\n"
                )

                accepted_media.append(
                    (
                        "video_frame",
                        result["timestamp"],
                        result["timestamp"]
                    )
                )

            # =================================================
            # PDF / OTHER
            # =================================================

            else:

                chunk = (

                    "=====================================================\n"

                    f"Document : "
                    f"{result['document']}\n"

                    f"Heading  : "
                    f"{result['heading']}\n"

                    f"Page     : "
                    f"{result['page']}\n"

                    f"Type     : "
                    f"{result['type']}\n"

                    "-----------------------------------------------------\n"

                    f"{result['content']}\n"
                )

            context_parts.append(
                chunk
            )

        # =====================================================
        # RETRIEVAL STATISTICS
        # =====================================================

        accepted_audio_chunks = sum(

            1

            for media_type, _, _
            in accepted_media

            if media_type == "audio"
        )

        accepted_video_chunks = sum(

            1

            for media_type, _, _
            in accepted_media

            if media_type == "video"
        )

        accepted_video_frame_chunks = sum(

            1

            for media_type, _, _
            in accepted_media

            if media_type == "video_frame"
        )

        # Video-related total
        video_related_chunks = (
            accepted_video_chunks
            + accepted_video_frame_chunks
        )

        print(
            "\n========================================"
        )

        print(
            "Retrieval Statistics"
        )

        print(
            "========================================"
        )

        print(
            f"Original Chunks   : "
            f"{len(results)}"
        )

        print(
            f"Rejected Chunks   : "
            f"{filtered_count}"
        )

        print(
            f"Duplicate Chunks  : "
            f"{duplicate_count}"
        )

        print(
            f"Context Chunks    : "
            f"{len(context_parts)}"
        )

        print(
            f"Total Words       : "
            f"{total_words}"
        )

        print(
            f"Media Chunks      : "
            f"{len(accepted_media)}"
        )

        print(
            f"Audio Chunks      : "
            f"{accepted_audio_chunks}"
        )

        print(
            f"Video Chunks      : "
            f"{accepted_video_chunks}"
        )

        print(
            f"Video Frame Chunks: "
            f"{accepted_video_frame_chunks}"
        )

        print(
            f"Video Related     : "
            f"{video_related_chunks}"
        )

        if not context_parts:

            print(
                "\nNo chunks satisfied "
                "the similarity threshold."
            )

            return ""

        # =====================================================
        # BUILD FINAL CONTEXT
        # =====================================================

        separator = (
            "\n\n"
            + ("-" * 80)
            + "\n\n"
        )

        context = separator.join(
            context_parts
        )

        print(
            f"Context Size : "
            f"{len(context)} characters"
        )

        # =====================================================
        # MEDIA TIMELINE
        # =====================================================

        if accepted_media:

            print(
                "\nRetrieved Media Timeline"
            )

            print(
                "------------------------"
            )

            for (
                    media_type,
                    start,
                    end
            ) in accepted_media:

                if media_type == "video_frame":

                    print(
                        f"Video Frame : "
                        f"{start}"
                    )

                else:

                    print(
                        f"{media_type.capitalize()} : "
                        f"{start} -> {end}"
                    )

        return context