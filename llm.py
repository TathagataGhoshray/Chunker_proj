from ollama import Client
import time
from config import (
    OLLAMA_HOST,
    LLM_MODEL,
    LLM_TEMPERATURE,
    MAX_HISTORY
)


class LocalLLM:

    def __init__(self):

        print("\nInitializing Ollama...")
        self.history = []

        self.system_prompt = (
            "You are an AI assistant for document question answering. "
            "Answer ONLY using the supplied document context. "
            "Use the previous conversation only to understand follow-up questions. "
            "Never invent information. "
            "If the answer is not present in the context, reply exactly:\n"
            "'I could not find the answer in the provided document.'"
        )
        self.client = Client(
            host=OLLAMA_HOST
        )

        self.model = LLM_MODEL
        print(f"LLM Model : {self.model}")
        print("Ollama initialized successfully.\n")

    def test_connection(self):
        """
        Test the connection to the local Ollama server.
        """

        print("Testing Ollama connection...\n")

        try:

            response = self.client.chat(

                model=self.model,

                messages=[
                    {
                        "role": "user",
                        "content": "Introduce yourself in one sentence."
                    }
                ],

                options={
                    "temperature": LLM_TEMPERATURE
                }

            )

            print("LLM Response:\n")
            print(response["message"]["content"])

        except Exception as e:

            print("Failed to connect to Ollama.")
            print(f"Error: {e}")

    def generate_response(self, question, context):

        """
            Generate an answer from the local LLM using
            the retrieved document context.
            """

        start = time.perf_counter()
        try:
            conversation_history = self.build_history()
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an AI assistant for document question answering. "
                            "Answer only from the supplied context. "
                            "If the answer is not present in the context, reply exactly: "
                            "'I could not find the answer in the provided document.' "
                            "Do not make assumptions or use outside knowledge."
                        )
                    },
                    {
                        "role": "user",
                        "content": (

                            f"Conversation History:\n"
                            f"{conversation_history}\n\n"

                            f"Document Context:\n"
                            f"{context}\n\n"

                            f"Current Question:\n"
                            f"{question}\n\n"

                            "Answer:"
                        )
                    }
                ],
                options={
                    "temperature": LLM_TEMPERATURE
                }

            )
            end = time.perf_counter()
            print(f"LLM Time : {(end - start):.3f} sec")

            answer = response["message"]["content"]
            self.history.append(
                {
                    "question": question,
                    "answer": answer
                }
            )
            if len(self.history) > MAX_HISTORY:
                self.history.pop(0)

            return answer

        except Exception as e:
            print(f"Error: {e}")
            return None

    def build_history(self):

        if not self.history:
            return ""

        history_text = ""

        for item in self.history:
            history_text += (
                f"User: {item['question']}\n"
                f"Assistant: {item['answer']}\n\n"
            )

        return history_text

    def rewrite_question(self, question):
        """
        Rewrite a follow-up question into a standalone question
        before semantic search.
        """

        if not self.history:
            return question

        conversation_history = self.build_history()

        try:

            response = self.client.chat(

                model=self.model,

                messages=[

                    {
                        "role": "system",
                        "content":
                            (
                                "You are a question rewriting assistant.\n"
                                "Your task is to rewrite the user's current question into a "
                                "complete standalone question using the conversation history.\n\n"
    
                                "Rules:\n"
                                "- Do NOT answer the question.\n"
                                "- Do NOT add any new information.\n"
                                "- Resolve pronouns such as it, they, them, those, these, this.\n"
                                "- Return ONLY one standalone question.\n"
                                "- Do NOT explain your reasoning.\n"
                                "- Do NOT use markdown.\n"
                                "- Do NOT prefix the output with labels such as "
                                "'Rewritten Question:', 'Standalone Question:', or anything else.\n"
                                "- Output only the rewritten question."
                            )
                    },

                    {
                        "role": "user",
                        "content":
                            (
                                f"Conversation History:\n"
                                f"{conversation_history}\n\n"

                                f"Current Question:\n"
                                f"{question}"
                            )
                    }

                ],

                options={
                    "temperature": 0
                }

            )

            rewritten = response["message"]["content"].strip()

            # Remove common prefixes if present
            for prefix in [
                "Rewritten Question:",
                "Standalone Question:",
                "Question:"
            ]:
                if rewritten.startswith(prefix):
                    rewritten = rewritten[len(prefix):].strip()

            print(f"\nSearch Query: {rewritten}")

            return rewritten

        except Exception as e:

            print(f"Rewrite failed: {e}")

            return question