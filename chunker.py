import json
import os

from config import (
    EXTRACTED_DIR,
    CHUNK_DIR,
    MAX_WORDS_PER_CHUNK,
    CHUNK_OVERLAP,
)


class DocumentChunker:

    def __init__(self):
        self.chunk_id = 1

    def chunk_document(self, source_name="unknown.pdf"):

        extracted_file = os.path.join(
            EXTRACTED_DIR,
            "extracted.json"
        )

        with open(extracted_file, "r", encoding="utf-8") as f:
            elements = json.load(f)

        chunks = []

        current_heading = "General"

        for element in elements:

            element_type = element["type"]
            page = element["page"]
            content = element["content"].strip()

            if not content:
                continue

            if element_type == "heading":
                current_heading = content
                continue

            if element_type == "table":

                chunks.append(
                    self.create_chunk(
                        current_heading,
                        page,
                        "table",
                        content,
                        source_name
                    )
                )

                continue

            if element_type == "text":

                text_chunks = self.split_text(content)

                for txt in text_chunks:

                    chunks.append(
                        self.create_chunk(
                            current_heading,
                            page,
                            "text",
                            txt,
                            source_name
                        )
                    )

        output_file = os.path.join(
            CHUNK_DIR,
            "chunks.json"
        )

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                chunks,
                f,
                indent=4,
                ensure_ascii=False
            )

        print("\n========== CHUNK SUMMARY ==========\n")

        print(f"Total Chunks : {len(chunks)}")

        text_chunks = len(
            [c for c in chunks if c["metadata"]["type"] == "text"]
        )

        table_chunks = len(
            [c for c in chunks if c["metadata"]["type"] == "table"]
        )

        print(f"Text Chunks  : {text_chunks}")
        print(f"Table Chunks : {table_chunks}")

        print("\n===================================\n")

        print("========== PREVIEW ==========\n")

        for chunk in chunks[:5]:
            print(f"Chunk ID : {chunk['chunk_id']}")
            print(f"Heading  : {chunk['metadata']['heading']}")
            print(f"Type     : {chunk['metadata']['type']}")
            print(f"Page     : {chunk['metadata']['page']}")
            print(f"Words    : {chunk['metadata']['word_count']}")
            print()

            print(chunk["content"][:250])

            print("-" * 80)

        print(f"\nSaved chunks -> {output_file}")

        return chunks

    def split_text(self, text):

        words = text.split()

        chunks = []

        start = 0

        while start < len(words):

            end = start + MAX_WORDS_PER_CHUNK

            chunk = " ".join(words[start:end])

            chunks.append(chunk)

            start = end - CHUNK_OVERLAP

            if start < 0:
                start = 0

        return chunks

    def create_chunk(
            self,
            heading,
            page,
            chunk_type,
            content,
            source
    ):
        """
        Create a semantic chunk with metadata.

        The 'embedding_text' field is used for generating embeddings,
        while 'content' is preserved for displaying search results and
        LLM context.
        """

        # Remove Markdown heading markers (##, ###, etc.)
        clean_heading = heading.lstrip("#").strip()

        # Unique chunk ID
        chunk_id = f"{os.path.splitext(source)[0]}_p{page}_chunk{self.chunk_id}"

        # Text that will be embedded
        embedding_text = (
            f"Document: {os.path.splitext(source)[0]}\n"
            f"Heading: {clean_heading}\n\n"
            f"Content:\n{content}"
        )

        chunk = {
        "chunk_id": chunk_id,
        "content": content,
        "embedding_text": embedding_text,
        "metadata": {
            "heading": clean_heading,
            "type": chunk_type,
            "page": page,
            "source": source,
            "document": os.path.splitext(source)[0],
            "word_count": len(content.split()),
            "chunk_number": self.chunk_id
        }
        }

        self.chunk_id += 1

        return chunk