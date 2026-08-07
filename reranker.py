from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(self):

        print("Loading CrossEncoder...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("CrossEncoder Loaded.")

    def rerank(self, question, results, top_k=5):

        if not results:
            return []

        pairs = []

        for result in results:

            pairs.append(
                (
                    question,
                    result["content"]
                )
            )

        scores = self.model.predict(pairs)

        for result, score in zip(results, scores):

            result["rerank_score"] = float(score)

        results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return results[:top_k]