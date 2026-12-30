from embedder import DocumentEmbedder


if __name__ == "__main__":

    print("=" * 80)
    print("EMBEDDER TEST")
    print("=" * 80)

    embedder = DocumentEmbedder()

    embedder.create_embeddings()

    print("\n" + "=" * 80)
    print("EMBEDDER TEST COMPLETED")
    print("=" * 80)