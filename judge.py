import ollama

from config import LLM_MODEL
class RetrievalJudge:

    def __init__(self):
        self.client = ollama.Client()

    def evaluate(self, question, context):

        prompt = f"""
You are a retrieval evaluator.

Question:
{question}

Retrieved Context:
{context}

Determine whether the retrieved context is sufficient to answer the question.

Reply with ONLY one word.

GOOD
or
BAD
"""

        response = self.client.chat(
            model=LLM_MODEL,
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

        result = (
            response["message"]["content"]
            .strip()
            .upper()
        )

        if "GOOD" in result:
            return "GOOD"

        return "BAD"