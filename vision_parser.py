import base64
import os

import ollama

from config import (
    OLLAMA_HOST,
    VISION_MODEL
)


class VisionParser:

    def __init__(self):

        print("\nInitializing Vision Model...")

        self.client = ollama.Client(
            host=OLLAMA_HOST
        )

        self.model = VISION_MODEL

        print(
            f"Vision Model : {self.model}"
        )

        print(
            "Vision model initialized successfully."
        )

    def encode_image(
            self,
            image_path
    ):

        if not os.path.exists(image_path):

            raise FileNotFoundError(
                image_path
            )

        with open(
            image_path,
            "rb"
        ) as image_file:

            image_data = image_file.read()

        return base64.b64encode(
            image_data
        ).decode("utf-8")

    def describe_frame(
            self,
            image_path,
            timestamp=None
    ):
        image_base64 = self.encode_image(
            image_path
        )

        prompt = """You are analyzing a frame extracted from a video for a retrieval-augmented
generation system.

Describe ONLY information that can be directly observed in the image.

Your description will be stored in a knowledge base and later used to answer
questions. Accuracy is more important than guessing.

Focus on:

- people and their visible actions
- objects
- presentation slides
- charts
- graphs
- tables
- diagrams
- visible text
- screens
- logos and flags when clearly visible
- locations or settings when visually obvious
- important visual events

IMPORTANT RULES:

1. Do NOT identify a person's name.
2. Do NOT infer a person's profession, political position, organization,
   nationality, or identity.
3. Do NOT identify a person based on appearance or prior knowledge.
4. Do NOT guess what an object, location, or event represents.
5. If text containing a person's name or organization is clearly readable
   in the image, you may report that visible text.
6. If something is uncertain, describe only what is visibly observable.
7. Do NOT use information from the video transcript.
8. Do NOT use outside knowledge.
9. Do not invent details.

For example, instead of saying:

"The image shows Narendra Modi, the Prime Minister of India."

say:

"The image shows a man standing behind a podium wearing a dark suit.
A microphone is positioned in front of him."

Return a concise but informative visual description.
"""
        if timestamp:
            prompt += (
                f"\n\nVideo timestamp metadata: {timestamp}"
            )

        try:

            response = self.client.chat(

                model=self.model,

                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [
                            image_base64
                        ]
                    }
                ],

                options={
                    "temperature": 0
                }
            )

            description = (
                response["message"]["content"]
                .strip()
            )

            return description

        except Exception as e:

            print(
                f"Vision model error: {e}"
            )

            return ""