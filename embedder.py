import json
import os

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_DIR,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)


class DocumentEmbedder:

    def __init__(self):

        print("\nLoading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Embedding model loaded.\n")

        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME
        )

        # Get all existing chunk IDs from ChromaDB
        existing = self.collection.get(include=[])

        existing_ids = set(existing["ids"])

    # ---------------------------------------------------------

    def create_embeddings(self):

        chunk_file = os.path.join(
            CHUNK_DIR,
            "chunks.json"
        )

        with open(chunk_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        print(f"Loaded {len(chunks)} chunks.\n")

        # Get all existing IDs
        existing = self.collection.get(include=[])

        existing_ids = set(existing["ids"])

        ids = []
        documents = []
        embeddings = []
        metadatas = []

        new_chunks = 0
        skipped_chunks = 0

        for chunk in chunks:

            chunk_id = chunk["chunk_id"]

            # Skip if already indexed
            if chunk_id in existing_ids:
                skipped_chunks += 1
                continue

            new_chunks += 1

            ids.append(chunk_id)

            documents.append(
                chunk["embedding_text"]
            )

            # Copy metadata
            metadata = chunk["metadata"].copy()

            # Optional: Store original content
            metadata["content"] = chunk["content"]

            metadatas.append(metadata)

            embedding = self.model.encode(
                chunk["embedding_text"],
                normalize_embeddings=True
            )

            embeddings.append(
                embedding.tolist()
            )

        print("Saving embeddings to ChromaDB...")

        if ids:
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )

        print("\n===============================")
        if new_chunks > 0:
            print("Embedding Completed")
        else:
            print("No New Chunks to Embed")

        print("===============================")
        print("\n========== INDEX SUMMARY ==========\n")
        print(f"Skipped Chunks : {skipped_chunks}")
        print(f"New Chunks     : {new_chunks}")
        print(f"Total Chunks   : {self.collection.count()}")
        print(f"Collection     : {COLLECTION_NAME}")
        embedding_dimension = self.model.get_embedding_dimension()
        print(f"Embedding Dimension : {embedding_dimension}")

        print("\nDone.\n")

        print("\n========== DATABASE CHECK ==========\n")

        print("Collection :", COLLECTION_NAME)
        print("Total Records :", self.collection.count())

        sample = self.collection.peek(limit=2)

        print("\nSample Records:\n")

        for i in range(len(sample["ids"])):
            print(f"Content  : {sample['metadatas'][i].get('content', 'Not Stored')[:100]}...")
            print(f"ID       : {sample['ids'][i]}")
            print(f"Heading  : {sample['metadatas'][i]['heading']}")
            print(f"Type     : {sample['metadatas'][i]['type']}")
            print(f"Page     : {sample['metadatas'][i]['page']}")
            print(f"Source   : {sample['metadatas'][i]['source']}")
            print(f"Words    : {sample['metadatas'][i]['word_count']}")

            print("-" * 70)