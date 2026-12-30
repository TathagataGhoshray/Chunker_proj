import os
import subprocess

from audio_parser import AudioParser
from config import (
    VIDEO_DIR,
    TEMP_AUDIO_DIR
)



class VideoParser:

    def __init__(self):

        os.makedirs(
            TEMP_AUDIO_DIR,
            exist_ok=True
        )

    def extract_audio(
            self,
            video_path,
            audio_path
    ):
        """
        Extract audio from a video using FFmpeg.
        """

        print("\nExtracting audio from video...")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-vn",
                "-acodec",
                "pcm_s16le",
                audio_path
            ],
            check=True
        )

        print(
            f"Audio extracted to: {audio_path}"
        )

    def parse_video(
            self,
            video_path
    ):
        """
        Extract audio from a video and send it
        to the existing AudioParser.
        """

        if not os.path.exists(video_path):
            raise FileNotFoundError(
                video_path
            )

        video_name = os.path.splitext(
            os.path.basename(video_path)
        )[0]

        audio_file = os.path.join(
            TEMP_AUDIO_DIR,
            video_name + ".wav"
        )

        print("\n" + "=" * 80)
        print("VIDEO PARSER")
        print("=" * 80)

        print(
            f"Video File : {video_path}"
        )

        print(
            f"Temp Audio : {audio_file}"
        )

        # -------------------------------------------------
        # Step 1: Extract audio from video
        # -------------------------------------------------

        self.extract_audio(
            video_path,
            audio_file
        )

        # -------------------------------------------------
        # Step 2: Transcribe extracted audio
        # -------------------------------------------------

        parser = AudioParser()

        parser.parse_audio(
            audio_file,
            source_name=os.path.basename(video_path),
            source_type="video"
        )

        print(
            "\nVideo processing completed."
        )

