import os

from video_parser import VideoParser
from config import VIDEO_DIR


if __name__ == "__main__":

    video_file = os.path.join(
        VIDEO_DIR,
        "Original_recording1.mp4"
    )

    parser = VideoParser()

    parser.parse_video(video_file)