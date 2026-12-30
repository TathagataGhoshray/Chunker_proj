import json
import os

from config import (
    EXTRACTED_DIR,
    CHUNK_DIR,
    MAX_WORDS_PER_CHUNK,
    CHUNK_OVERLAP,
    VIDEO_FRAME_JSON
)


class DocumentChunker:

    def __init__(self):
        self.chunk_id = 1

    def chunk_document(self, source_name="unknown.pdf"):
        extension = os.path.splitext(
            source_name
        )[1].lower()

        if extension == ".pdf":

            return self.chunk_pdf(
                source_name
            )

        elif extension in [
            ".mp3",
            ".wav",
            ".m4a",
            ".flac"
        ]:
            return self.chunk_transcript(
                source_name,
                "audio"
            )
        elif extension in [
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm"
        ]:
            return self.chunk_video(
                source_name
            )
        else:

            raise ValueError(
                f"Unsupported file : {source_name}"
            )

    def chunk_pdf(
            self,
            source_name
    ):
        extracted_file = os.path.join(
            EXTRACTED_DIR,
            "extracted.json"
        )

        with open(extracted_file, "r", encoding="utf-8") as f:
            elements = json.load(f)

        chunks = []

        current_heading = "General"

        for element in elements:

            element_type = element["type"]
            page = element["page"]
            content = element["content"].strip()

            if not content:
                continue

            if element_type == "heading":
                current_heading = content
                continue

            if element_type == "table":

                chunks.append(
                    self.create_chunk(
                        current_heading,
                        page,
                        "table",
                        content,
                        source_name
                    )
                )

                continue

            if element_type == "text":

                text_chunks = self.split_text(content)

                for txt in text_chunks:

                    chunks.append(
                        self.create_chunk(
                            current_heading,
                            page,
                            "text",
                            txt,
                            source_name
                        )
                    )

        output_file = os.path.join(
            CHUNK_DIR,
            "chunks.json"
        )

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                chunks,
                f,
                indent=4,
                ensure_ascii=False
            )

        print("\n========== CHUNK SUMMARY ==========\n")
        print(f"Total Chunks : {len(chunks)}")
        print("\n===================================\n")

        text_chunks = len(
            [c for c in chunks if c["metadata"]["type"] == "text"]
        )

        table_chunks = len(
            [c for c in chunks if c["metadata"]["type"] == "table"]
        )

        print(f"Text Chunks  : {text_chunks}")
        print(f"Table Chunks : {table_chunks}")

        print("\n===================================\n")

        print("========== PREVIEW ==========\n")

        for chunk in chunks[:5]:
            print(f"Chunk ID : {chunk['chunk_id']}")
            print(f"Heading  : {chunk['metadata']['heading']}")
            print(f"Type     : {chunk['metadata']['type']}")
            print(f"Page     : {chunk['metadata']['page']}")
            print(f"Words    : {chunk['metadata']['word_count']}")
            print()

            print(chunk["content"][:250])

            print("-" * 80)

        print(f"\nSaved chunks -> {output_file}")

        return chunks

    def chunk_transcript(
            self,
            source_name,
            source_type
    ):

        transcript_json = os.path.join(
            EXTRACTED_DIR,
            os.path.splitext(source_name)[0] + ".json"
        )

        with open(
                transcript_json,
                "r",
                encoding="utf-8"
        ) as file:

            data = json.load(file)

        segments = data.get(
            "segments",
            []
        )

        language = data.get(
            "language",
            "unknown"
        )
        json_source_type = data.get(
            "type",
            source_type
        )

        if json_source_type != source_type:
            print(
                f"Warning: Expected {source_type}, "
                f"but transcript JSON contains {json_source_type}"
            )

        if not segments:
            print(
                f"\nNo {source_type} segments found."
            )

            return []

        chunks = []

        current_segments = []

        current_words = 0

        for segment in segments:

            text = segment.get(
                "text",
                ""
            ).strip()

            if not text:
                continue

            words = len(
                text.split()
            )

            if (
                    current_segments
                    and
                    current_words + words > MAX_WORDS_PER_CHUNK
            ):
                chunks.append(
                    self.create_transcript_chunk(
                        current_segments,
                        source_name,
                        source_type,
                        language
                    )
                )

                current_segments = []

                current_words = 0

            current_segments.append(
                segment
            )

            current_words += words

        if current_segments:
            chunks.append(
                self.create_transcript_chunk(
                    current_segments,
                    source_name,
                    source_type,
                    language
                )
            )

        output_file = os.path.join(
            CHUNK_DIR,
            "chunks.json"
        )

        with open(
                output_file,
                "w",
                encoding="utf-8"
        ) as file:

            json.dump(
                chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"\n========== "
            f"{source_type.upper()} CHUNK SUMMARY "
            f"==========\n"
        )

        print(
            f"Total Chunks : {len(chunks)}"
        )

        print(
            "\n========== PREVIEW ==========\n"
        )

        for chunk in chunks[:5]:
            metadata = chunk["metadata"]

            print(
                f"Chunk ID : "
                f"{chunk['chunk_id']}"
            )

            print(
                f"Type     : "
                f"{metadata['type']}"
            )

            print(
                f"Source   : "
                f"{metadata['source']}"
            )

            print(
                f"Time     : "
                f"{metadata['start_time']} -> "
                f"{metadata['end_time']}"
            )

            print(
                f"Segments : "
                f"{metadata['segment_start']} -> "
                f"{metadata['segment_end']}"
            )

            print(
                f"Duration : "
                f"{metadata['duration']:.2f} sec"
            )

            print(
                f"Chunk No : "
                f"{metadata['chunk_number']}"
            )

            print(
                f"Words    : "
                f"{metadata['word_count']}"
            )

            print()

            print(
                chunk["content"][:250]
            )

            print(
                "-" * 80
            )

        print(
            f"\nSaved chunks -> {output_file}"
        )

        if chunks:
            last = chunks[-1]["metadata"]

            print(
                f"Covered Duration : "
                f"{last['end_time']}"
            )

            print(
                f"Language         : "
                f"{language}"
            )

        return chunks

    def create_transcript_chunk(
            self,
            segments,
            source,
            source_type,
            language
    ):

        content = "\n".join(
            segment["text"]
            for segment in segments
        )

        start = segments[0]["start"]

        end = segments[-1]["end"]

        start_time = segments[0]["start_time"]

        end_time = segments[-1]["end_time"]

        segment_start = segments[0]["segment_id"]

        segment_end = segments[-1]["segment_id"]

        document = os.path.splitext(
            source
        )[0]

        chunk_id = (
            f"{document}"
            f"_seg{segment_start}"
            f"_chunk{self.chunk_id}"
        )

        embedding_text = (
            f"Document: {document}\n"
            f"Source: {source}\n"
            f"Type: {source_type}\n"
            f"Language: {language}\n"
            f"Timestamp: {start_time} - {end_time}\n\n"
            f"Transcript:\n"
            f"{content}"
        )

        chunk = {

            "chunk_id": chunk_id,

            "content": content,

            "embedding_text": embedding_text,

            "metadata": {

                "type": source_type,

                "source": source,

                "document": document,

                "word_count": len(
                    content.split()
                ),

                "chunk_number": self.chunk_id,

                "segment_start": segment_start,

                "segment_end": segment_end,

                "start": start,

                "end": end,

                "duration": round(
                    end - start,
                    2
                ),

                "start_time": start_time,

                "end_time": end_time,

                "language": language

            }

        }

        self.chunk_id += 1

        return chunk


    def split_text(self, text):

        words = text.split()

        chunks = []

        start = 0

        while start < len(words):

            end = start + MAX_WORDS_PER_CHUNK

            chunk = " ".join(words[start:end])

            chunks.append(chunk)

            start = end - CHUNK_OVERLAP

            if start < 0:
                start = 0

        return chunks

    def create_chunk(
            self,
            heading,
            page,
            chunk_type,
            content,
            source
    ):
        """
        Create a semantic chunk with metadata.

        The 'embedding_text' field is used for generating embeddings,
        while 'content' is preserved for displaying search results and
        LLM context.
        """

        # Remove Markdown heading markers (##, ###, etc.)
        clean_heading = heading.lstrip("#").strip()

        # Unique chunk ID
        chunk_id = f"{os.path.splitext(source)[0]}_p{page}_chunk{self.chunk_id}"

        # Text that will be embedded
        embedding_text = (
            f"Document: {os.path.splitext(source)[0]}\n"
            f"Heading: {clean_heading}\n\n"
            f"Content:\n{content}"
        )

        chunk = {
        "chunk_id": chunk_id,
        "content": content,
        "embedding_text": embedding_text,
        "metadata": {
            "heading": clean_heading,
            "type": chunk_type,
            "page": page,
            "source": source,
            "document": os.path.splitext(source)[0],
            "word_count": len(content.split()),
            "chunk_number": self.chunk_id
        }
        }

        self.chunk_id += 1

        return chunk


    def chunk_video(
            self,
            source_name
    ):

        # ---------------------------------------------
        # 1. Create transcript chunks
        # ---------------------------------------------

        transcript_chunks = self.chunk_transcript(
            source_name,
            "video"
        )

        # ---------------------------------------------
        # 2. Create visual frame chunks
        # ---------------------------------------------

        visual_chunks = self.chunk_video_frames(
            source_name
        )

        # ---------------------------------------------
        # 3. Combine both
        # ---------------------------------------------

        chunks = (
            transcript_chunks
            + visual_chunks
        )

        # ---------------------------------------------
        # 4. Save combined chunks
        # ---------------------------------------------

        output_file = os.path.join(
            CHUNK_DIR,
            "chunks.json"
        )

        with open(
                output_file,
                "w",
                encoding="utf-8"
        ) as file:

            json.dump(
                chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 80)
        print("VIDEO CHUNK SUMMARY")
        print("=" * 80)

        print(
            f"Transcript Chunks : "
            f"{len(transcript_chunks)}"
        )

        print(
            f"Visual Chunks     : "
            f"{len(visual_chunks)}"
        )

        print(
            f"Total Chunks      : "
            f"{len(chunks)}"
        )

        print(
            f"\nSaved chunks -> {output_file}"
        )

        return chunks

    def chunk_video_frames(
            self,
            source_name
    ):

        if not os.path.exists(
                VIDEO_FRAME_JSON
        ):
            print(
                f"\nVideo frame JSON not found: "
                f"{VIDEO_FRAME_JSON}"
            )

            return []

        with open(
                VIDEO_FRAME_JSON,
                "r",
                encoding="utf-8"
        ) as file:

            frames = json.load(file)

        if not frames:
            print(
                "\nNo video frame records found."
            )

            return []

        # ---------------------------------------------
        # Filter frames for current video
        # ---------------------------------------------

        video_frames = [
            frame
            for frame in frames
            if frame.get("source", "") == source_name
        ]

        if not video_frames:
            print(
                f"\nNo frames found for "
                f"{source_name}"
            )

            return []

        chunks = []

        document = os.path.splitext(
            source_name
        )[0]

        for frame in video_frames:

            description = (
                frame.get(
                    "description",
                    ""
                )
                .strip()
            )

            if not description:
                continue

            frame_number = frame.get(
                "frame_number",
                0
            )

            timestamp = frame.get(
                "timestamp",
                "00:00:00"
            )

            timestamp_seconds = frame.get(
                "timestamp_seconds",
                0.0
            )

            frame_path = frame.get(
                "frame_path",
                ""
            )

            # -----------------------------------------
            # Chunk ID
            # -----------------------------------------

            chunk_id = (
                f"{document}"
                f"_frame{frame_number:06d}"
            )

            # -----------------------------------------
            # Embedding text
            # -----------------------------------------

            embedding_text = (
                f"Document: {document}\n"
                f"Source: {source_name}\n"
                f"Type: video_frame\n"
                f"Timestamp: {timestamp}\n\n"
                f"Visual Description:\n"
                f"{description}"
            )

            # -----------------------------------------
            # Create chunk
            # -----------------------------------------

            chunk = {

                "chunk_id":
                    chunk_id,

                "content":
                    description,

                "embedding_text":
                    embedding_text,

                "metadata": {

                    "type":
                        "video_frame",

                    "source":
                        source_name,

                    "document":
                        document,

                    "frame_number":
                        frame_number,

                    "timestamp":
                        timestamp,

                    "timestamp_seconds":
                        timestamp_seconds,

                    "frame_path":
                        frame_path,

                    "word_count":
                        len(
                            description.split()
                        )
                }
            }

            chunks.append(
                chunk
            )

        print("\n" + "=" * 80)
        print("VIDEO FRAME CHUNK SUMMARY")
        print("=" * 80)

        print(
            f"Input Frame Records : "
            f"{len(frames)}"
        )

        print(
            f"Frames For Video    : "
            f"{len(video_frames)}"
        )

        print(
            f"Visual Chunks       : "
            f"{len(chunks)}"
        )

        print(
            "\n========== PREVIEW ==========\n"
        )

        for chunk in chunks[:5]:
            metadata = chunk[
                "metadata"
            ]

            print(
                f"Chunk ID : "
                f"{chunk['chunk_id']}"
            )

            print(
                f"Type     : "
                f"{metadata['type']}"
            )

            print(
                f"Source   : "
                f"{metadata['source']}"
            )

            print(
                f"Frame    : "
                f"{metadata['frame_number']}"
            )

            print(
                f"Time     : "
                f"{metadata['timestamp']}"
            )

            print(
                f"Words    : "
                f"{metadata['word_count']}"
            )

            print()

            print(
                chunk["content"][:250]
            )

            print(
                "-" * 80
            )

        return chunks