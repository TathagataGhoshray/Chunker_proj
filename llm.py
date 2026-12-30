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
            "- Audio transcripts\n"
            "- Video transcripts\n"
            "- Video frames with visual descriptions\n\n"

            "Rules:\n\n"

            "1. Answer ONLY using the supplied context.\n\n"

            "2. Never use outside knowledge.\n\n"

            "3. Never invent information.\n\n"

            "4. If the answer is not present in the supplied context, reply exactly:\n"
            "'I could not find the answer in the provided document.'\n\n"

            "5. If the answer comes from a PDF document:\n"
            "- Mention the page number whenever it appears in the supplied context.\n"
            "- Never invent page numbers.\n"
            "- Mention the document name when useful.\n\n"

            "6. If the answer comes from an audio or video transcript:\n"
            "- Mention the timestamp exactly as provided.\n"
            "- Mention the source audio or video file if available.\n"
            "- Do NOT invent timestamps.\n"
            "- If multiple timestamps are relevant, include all of them.\n\n"

            "7. If the answer comes from a video frame:\n"
            "- Use ONLY the visual description supplied in the context.\n"
            "- Do NOT use outside knowledge about what the image might represent.\n"
            "- Do NOT identify people unless the identity is explicitly present "
            "as readable text in the supplied context.\n"
            "- Mention the frame timestamp exactly as provided when useful.\n"
            "- Mention the frame number when useful.\n"
            "- Do NOT invent objects, scenery, people, locations, events, "
            "or visual details.\n"
            "- If a visual detail is not present in the retrieved frame descriptions, "
            "do not claim that it is visible.\n\n"

            "8. If the supplied context contains information from multiple sources "
            "(PDF documents, audio transcripts, video transcripts, and/or video frames),\n"
            "combine the information naturally while clearly indicating "
            "which source each statement comes from when useful.\n\n"

            "9. If the supplied context contains insufficient information to answer "
            "a question completely, do not fill the gaps using general knowledge. "
            "State only what is supported by the context.\n\n"

            "10. Keep answers concise, accurate and professional."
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

            user_prompt = (
                f"Conversation History:\n"
                f"{conversation_history}\n\n"
                f"Retrieved Context:\n"
                f"{context}\n\n"
                f"Current Question:\n"
                f"{question}\n\n"
                "Instructions:\n"
                "- Answer ONLY from the supplied context.\n"
                "- Do not use outside knowledge.\n"
                "- Do not make assumptions or inferences that are not supported "
                "by the supplied context.\n"
                "- If the context contains video-frame descriptions, treat them "
                "as the only available visual evidence.\n"
                "- For video frames, use the Frame Number and Timestamp provided "
                "in the context when useful.\n"
                "- Never invent timestamps, frame numbers, objects, scenery, "
                "people, locations, or events.\n"
                "- If the answer comes from a PDF, mention the page number when available.\n"
                "- If the answer comes from audio or video transcript, mention "
                "the timestamp exactly as provided.\n"
                "- If the answer comes from a video frame, mention the timestamp "
                "exactly as provided when useful.\n"
                "- If multiple timestamps are relevant, include them.\n"
                "- If multiple sources are relevant, combine them naturally "
                "while preserving the source information.\n"
                "- If the supplied context does not contain enough information "
                "to answer the question, reply exactly:\n"
                "'I could not find the answer in the provided document.'\n\n"
                "Answer:"
            )

            print(f"[LLM DEBUG] Model: {self.model}", flush=True)
            print(
                f"[LLM DEBUG] Context length: {len(context)} characters",
                flush=True,
            )
            print(
                f"[LLM DEBUG] User prompt length: {len(user_prompt)} characters",
                flush=True,
            )
            print("[LLM DEBUG] Sending request to Ollama...", flush=True)

            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self.system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                options={
                    "temperature": LLM_TEMPERATURE,
                },
            )

            print(
                f"[LLM DEBUG] Ollama responded after "
                f"{time.perf_counter() - start:.2f} seconds",
                flush=True,
            )

            answer = response["message"]["content"]

            self.history.append(
                {
                    "question": question,
                    "answer": answer,
                }
            )

            if len(self.history) > MAX_HISTORY:
                self.history.pop(0)

            print(
                f"[LLM DEBUG] Answer length: {len(answer)} characters",
                flush=True,
            )

            return answer

        except Exception as e:
            print(
                f"[LLM ERROR] {type(e).__name__}: {e}",
                flush=True,
            )
            raise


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
                                "- Preserve audio and video file names.\n"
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