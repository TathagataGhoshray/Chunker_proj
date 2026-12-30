import ollama

from config import (
    OLLAMA_HOST,
    LLM_MODEL,
    JUDGE_THRESHOLD
)


class RetrievalJudge:

    def __init__(self):

        self.client = ollama.Client(
            host=OLLAMA_HOST
        )

        self.model = LLM_MODEL

    def evaluate(
            self,
            question,
            context
    ):

        prompt = f"""
You are a retrieval quality evaluator.

Your task is to evaluate how well the retrieved context
can answer the user's question.

Question:
{question}

Retrieved Context:
{context}

Evaluate the retrieved context using the following criteria:

0-20   = Completely irrelevant
21-40  = Mostly irrelevant
41-60  = Partially relevant
61-70  = Moderately sufficient
71-85  = Good
86-100 = Excellent and directly answers the question

Rules:

1. Evaluate ONLY the retrieved context.

2. Do not use outside knowledge.

3. Do not answer the question.

4. Give a score between 0 and 100.

5. Return ONLY the numeric score.

Example:

85
"""

        try:

            response = self.client.chat(

                model=self.model,

                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                options={
                    "temperature": 0
                }
            )

            raw_result = (
                response["message"]["content"]
                .strip()
            )

            try:

                score = int(raw_result)

            except ValueError:

                print(
                    f"Invalid Judge response: "
                    f"{raw_result}"
                )

                return 0, "BAD"

            # Keep score within valid range

            score = max(
                0,
                min(100, score)
            )

            if score >= JUDGE_THRESHOLD:

                decision = "GOOD"

            else:

                decision = "BAD"

            print(
                f"\nRetrieval Judge Score : "
                f"{score}%"
            )

            print(
                f"Retrieval Judge Decision : "
                f"{decision}"
            )

            return score, decision

        except Exception as e:

            print(
                f"Retrieval Judge Error: {e}"
            )

            return 0, "BAD"