from chunker import DocumentChunker


if __name__ == "__main__":

    print("=" * 80)
    print("VIDEO CHUNKER TEST")
    print("=" * 80)

    chunker = DocumentChunker()

    chunks = chunker.chunk_document(
        "Nature-Relaxation.mp4"
    )

    print(
        f"\nChunking completed."
        f" Total chunks: {len(chunks)}"
    )

    # -------------------------------------------------
    # Count chunk types
    # -------------------------------------------------

    transcript_count = 0
    visual_count = 0

    for chunk in chunks:

        chunk_type = chunk[
            "metadata"
        ]["type"]

        if chunk_type == "video":
            transcript_count += 1

        elif chunk_type == "video_frame":
            visual_count += 1

    print("\n" + "=" * 80)
    print("CHUNK TYPE SUMMARY")
    print("=" * 80)

    print(
        f"Transcript Chunks : "
        f"{transcript_count}"
    )

    print(
        f"Visual Chunks     : "
        f"{visual_count}"
    )

    print(
        f"Total Chunks      : "
        f"{len(chunks)}"
    )

    # -------------------------------------------------
    # Show first visual chunk
    # -------------------------------------------------

    visual_chunks = [
        chunk
        for chunk in chunks
        if chunk["metadata"]["type"] == "video_frame"
    ]

    if visual_chunks:

        print("\n" + "=" * 80)
        print("FIRST VISUAL CHUNK")
        print("=" * 80)

        chunk = visual_chunks[0]

        print(
            f"\nChunk ID  : "
            f"{chunk['chunk_id']}"
        )

        print(
            f"Type      : "
            f"{chunk['metadata']['type']}"
        )

        print(
            f"Frame     : "
            f"{chunk['metadata']['frame_number']}"
        )

        print(
            f"Timestamp : "
            f"{chunk['metadata']['timestamp']}"
        )

        print("\nContent:")
        print(chunk["content"])

        print("\nEmbedding Text:")
        print(chunk["embedding_text"])

    else:

        print(
            "\nWARNING: No visual chunks found."
        )