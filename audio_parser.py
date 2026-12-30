"""
audio_parser.py

Converts an audio file into text using Faster-Whisper.

Outputs:
    - Markdown transcript
    - JSON transcript
"""

import json
import os
import time

from faster_whisper import WhisperModel

from config import (
    EXTRACTED_DIR,
    WHISPER_MODEL,
    DEVICE,
    COMPUTE_TYPE,
    AUDIO_LANGUAGE,
    WHISPER_BEAM_SIZE
)


class AudioParser:
    """
    Parses audio files using Faster-Whisper and produces
    Markdown and JSON transcript files.
    """

    def __init__(self):

        print("\nInitializing Faster-Whisper...")

        start = time.perf_counter()

        self.model = WhisperModel(
            WHISPER_MODEL,
            device=DEVICE,
            compute_type=COMPUTE_TYPE
        )

        end = time.perf_counter()

        print(f"Whisper Model : {WHISPER_MODEL}")
        print(f"Device        : {DEVICE}")
        print(f"Compute Type  : {COMPUTE_TYPE}")
        print(f"Load Time     : {(end-start):.2f} sec")
        print("Faster-Whisper initialized successfully.\n")

    def parse_audio(
            self,
            audio_path,
            source_name=None,
            source_type="audio"
    ):
        """
        Convert an audio file into transcript.

        Parameters
        ----------
        audio_path : str
            Full path of the audio file that Whisper will process.

        source_name : str, optional
            Original source filename.

            For normal audio:
                meeting.mp3

            For video:
                meeting.mp4

        source_type : str
            Source type.

            "audio" for normal audio files.
            "video" for audio extracted from video.

        Returns
        -------
        str
            Transcript text.
        """

        if not os.path.exists(audio_path):
            raise FileNotFoundError(audio_path)

        print("=" * 80)
        print("AUDIO PARSER")
        print("=" * 80)

        print(f"\nAudio File : {audio_path}")

        if source_name:
            print(f"Source     : {source_name}")

        print(f"Type       : {source_type}")

        start = time.perf_counter()

        segments, info = self.model.transcribe(
            audio_path,
            language=AUDIO_LANGUAGE,
            beam_size=WHISPER_BEAM_SIZE
        )

        # Plain transcript used for returning text
        transcript = []

        # Rich transcript with timestamp metadata
        json_segments = []

        for index, segment in enumerate(segments):

            text = segment.text.strip()

            transcript.append(text)

            json_segments.append(
                {
                    "segment_id": index,

                    "start": round(
                        segment.start,
                        2
                    ),

                    "end": round(
                        segment.end,
                        2
                    ),

                    "duration": round(
                        segment.end - segment.start,
                        2
                    ),

                    "start_time": self.format_timestamp(
                        segment.start
                    ),

                    "end_time": self.format_timestamp(
                        segment.end
                    ),

                    "text": text
                }
            )

        transcript_text = "\n".join(transcript)

        end = time.perf_counter()

        # Use original source name when supplied.
        #
        # Example:
        # video source = meeting.mp4
        # extracted audio = meeting.wav
        #
        # Output will be:
        # meeting.json
        # meeting.md

        base_name = os.path.splitext(
            os.path.basename(
                source_name if source_name else audio_path
            )
        )[0]

        markdown_path = os.path.join(
            EXTRACTED_DIR,
            base_name + ".md"
        )

        json_path = os.path.join(
            EXTRACTED_DIR,
            base_name + ".json"
        )

        self.save_markdown(
            markdown_path,
            json_segments
        )

        self.save_json(
            json_path,
            base_name,
            source_name if source_name else audio_path,
            info,
            json_segments,
            source_type
        )

        print("\n")
        print("=" * 80)
        print("AUDIO INFORMATION")
        print("=" * 80)

        print(f"Language          : {info.language}")
        print(f"Duration          : {info.duration:.2f} sec")
        print(f"Segments          : {len(json_segments)}")

        if json_segments:

            print(
                f"First Timestamp  : "
                f"{json_segments[0]['start_time']}"
            )

            print(
                f"Last Timestamp   : "
                f"{json_segments[-1]['end_time']}"
            )

        print(
            f"Transcript Length : "
            f"{len(transcript_text)} characters"
        )

        print(f"Markdown File     : {markdown_path}")
        print(f"JSON File         : {json_path}")
        print(
            f"Parsing Time      : "
            f"{(end-start):.2f} sec"
        )

        return transcript_text

    def save_markdown(
            self,
            output_file,
            segments
    ):
        """
        Save transcript as Markdown.
        """

        with open(
                output_file,
                "w",
                encoding="utf-8"
        ) as file:

            file.write(
                "# Audio Transcript\n\n"
            )

            for segment in segments:

                file.write(
                    f"### {segment['start_time']} → "
                    f"{segment['end_time']}\n\n"
                )

                file.write(
                    segment["text"]
                )

                file.write(
                    "\n\n---\n\n"
                )

    def save_json(
            self,
            output_file,
            document_name,
            source_file,
            info,
            segments,
            source_type="audio"
    ):
        """
        Save transcript as JSON.
        """

        json_data = {

            "document": document_name,

            "source": os.path.basename(
                source_file
            ),

            "type": source_type,

            "language": info.language,

            "duration": round(
                info.duration,
                2
            ),

            "segment_count": len(segments),

            "segments": segments

        }

        with open(
                output_file,
                "w",
                encoding="utf-8"
        ) as file:

            json.dump(
                json_data,
                file,
                indent=4,
                ensure_ascii=False
            )

    def format_timestamp(
            self,
            seconds
    ):
        """
        Convert seconds into HH:MM:SS.
        """

        total_seconds = int(seconds)

        hours = total_seconds // 3600

        minutes = (
            total_seconds % 3600
        ) // 60

        secs = (
            total_seconds % 60
        )

        return (
            f"{hours:02}:"
            f"{minutes:02}:"
            f"{secs:02}"
        )


if __name__ == "__main__":

    from config import AUDIO_DIR

    parser = AudioParser()

    audio_file = os.path.join(
        AUDIO_DIR,
        "meeting.mp3"
    )

    transcript = parser.parse_audio(
        audio_file
    )

    print("\n")
    print("=" * 80)
    print("TRANSCRIPT")
    print("=" * 80)
    print(transcript)