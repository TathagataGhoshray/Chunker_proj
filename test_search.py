from search import SemanticSearcher


def main():

    print("\n" + "=" * 80)
    print("VIDEO SEARCH TEST")
    print("=" * 80)

    # -------------------------------------------------
    # Initialize Searcher
    # -------------------------------------------------

    searcher = SemanticSearcher()

    # -------------------------------------------------
    # Ask questions
    # -------------------------------------------------

    while True:

        question = input(
            "\nEnter your question "
            "(type 'exit' to quit): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        print("\nSearching...\n")

        # -------------------------------------------------
        # Semantic Search
        # -------------------------------------------------

        results = searcher.search(
            question,
            top_k=5
        )

        # -------------------------------------------------
        # Display Retrieved Results
        # -------------------------------------------------

        searcher.display_results(results)

        # -------------------------------------------------
        # Build Context
        # -------------------------------------------------

        print("\n" + "=" * 80)
        print("BUILDING CONTEXT")
        print("=" * 80)

        context = searcher.build_context(results)

        if context:

            print("\n========== FINAL CONTEXT ==========\n")
            print(context)

        else:

            print(
                "\nNo relevant context found."
            )


if __name__ == "__main__":
    main()