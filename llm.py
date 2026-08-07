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
            "You are an expert AI assistant for Multimodal Conversational CRAG.\n\n"

            "The supplied context may contain information from:\n"
            "- PDF documents\n"
            "- Audio transcripts\n\n"

            "Rules:\n"

            "1. Answer ONLY using the supplied context.\n"

            "2. Never use outside knowledge.\n"

            "3. Never invent information.\n"

            "4. If the answer is not present in the supplied context, reply exactly:\n"
            "'I could not find the answer in the provided document.'\n\n"

            "5. If the answer comes from a PDF document:\n"
            "- Mention the page number whenever it appears in the supplied context.\n"
            "- Never invent page numbers.\n"
            "- Mention the document name when useful.\n\n"

            "6. If the answer comes from an audio transcript:\n"
            "- Mention the timestamp exactly as provided.\n"
            "- Mention the source audio file if available.\n"
            "- Do NOT invent timestamps.\n"
            "- If multiple timestamps are relevant, include all of them.\n\n"

            "7. If the supplied context contains information from multiple sources "
            "(PDF documents and/or audio transcripts),\n"
            "combine the information naturally while clearly indicating "
            "which document or audio file each statement comes from.\n\n"

            "8. Keep answers concise, accurate and professional."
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
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": (

                            f"Conversation History:\n"
                            f"{conversation_history}\n\n"
                        
                            f"Retrieved Context:\n"
                            f"{context}\n\n"
                        
                            f"Current Question:\n"
                            f"{question}\n\n"
                        
                            "Instructions:\n"
                        
                            "- Answer only from the supplied context.\n"
                        
                            "- If the answer comes from a PDF, mention the page number when available.\n"
                        
                            "- If the answer comes from audio, mention the timestamp exactly as provided.\n"
                        
                            "- If multiple PDF documents or audio files are used, combine the information naturally while identifying the source of each fact.\n"
                        
                            "- Never invent information.\n"
                        
                            "- Never invent timestamps.\n"
                        
                            "- If the supplied context does not contain the answer, reply exactly:\n"
                            "'I could not find the answer in the provided document.'\n\n"
                        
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
                                "- Do NOT add new information.\n"
                                "- Resolve pronouns.\n"
                                "- Preserve document names.\n"
                                "- Preserve audio file names.\n"
                                "- Preserve timestamps if mentioned.\n"
                                "- Preserve people's names.\n"
                                "- Preserve technical terminology.\n"
                                "- Return only one standalone question.\n"
                                "- Output only the rewritten question.\n"
                                "- Preserve dates, times and numerical values exactly.\n"
                                "- Preserve file names, page numbers and section names exactly.\n"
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