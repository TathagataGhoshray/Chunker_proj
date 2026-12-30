from search import SemanticSearcher
from judge import RetrievalJudge
from llm import LocalLLM


class VideoRAG:

    def __init__(self):

        print("\n")
        print("=" * 80)
        print("INITIALIZING VIDEO RAG")
        print("=" * 80)

        self.searcher = SemanticSearcher()

        self.judge = RetrievalJudge()

        self.llm = LocalLLM()

        print("\nVideo RAG initialized successfully.\n")

    def ask(self, question):

        print("\n")
        print("=" * 80)
        print("RAG QUERY")
        print("=" * 80)

        print(f"\nOriginal Question:")
        print(question)

        # -------------------------------------------------
        # Step 1: Rewrite follow-up question
        # -------------------------------------------------

        search_query = self.llm.rewrite_question(
            question
        )

        print(
            f"\nSearch Query:\n{search_query}"
        )

        # -------------------------------------------------
        # Step 2: Semantic Search
        # -------------------------------------------------

        print("\nSearching ChromaDB...")

        results = self.searcher.search(
            search_query
        )

        # -------------------------------------------------
        # Step 3: Display retrieved chunks
        # -------------------------------------------------

        self.searcher.display_results(
            results
        )

        # -------------------------------------------------
        # Step 4: Build context
        # -------------------------------------------------

        context = self.searcher.build_context(
            results
        )

        if not context:

            print(
                "\nNo relevant context found."
            )

            return (
                "I could not find the answer "
                "in the provided document."
            )

        # -------------------------------------------------
        # Step 5: Retrieval Judge
        # -------------------------------------------------

        print("\nRunning Retrieval Judge...")

        judge_result = self.judge.evaluate(
            search_query,
            context
        )

        print(
            f"\nRetrieval Judge : {judge_result}"
        )

        # -------------------------------------------------
        # Step 6: Reject bad retrieval
        # -------------------------------------------------

        if judge_result != "GOOD":

            print(
                "\nRetrieval judged insufficient."
            )

            return (
                "I could not find the answer "
                "in the provided document."
            )

        # -------------------------------------------------
        # Step 7: Generate final answer
        # -------------------------------------------------

        print("\nGenerating final answer...")

        answer = self.llm.generate_response(
            question,
            context
        )

        return answer