from rag import VideoRAG


def main():

    print("=" * 80)
    print("VIDEO RAG TEST")
    print("=" * 80)

    rag = VideoRAG()

    while True:

        question = input(
            "\nEnter your question "
            "(type 'exit' to stop): "
        )

        if question.lower() == "exit":
            break

        answer = rag.ask(
            question
        )

        print("\n")
        print("=" * 80)
        print("FINAL ANSWER")
        print("=" * 80)

        print(answer)


if __name__ == "__main__":
    main()