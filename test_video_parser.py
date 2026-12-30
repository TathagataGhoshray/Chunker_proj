import os

from video_parser import VideoParser
from config import VIDEO_DIR


if __name__ == "__main__":

    print("=" * 80)
    print("VIDEO PARSER TEST")
    print("=" * 80)

    video_name = input(
        "\nEnter video file name : "
    ).strip()

    video_path = os.path.join(
        VIDEO_DIR,
        video_name
    )

    print(
        f"\nVideo File : {video_path}"
    )

    if not os.path.exists(video_path):

        print(
            f"\nFile not found: {video_path}"
        )

        exit()

    parser = VideoParser()

    try:

        parser.parse_video(
            video_path
        )

        print("\n" + "=" * 80)
        print("VIDEO PARSER TEST COMPLETED")
        print("=" * 80)

    except Exception as e:

        print("\n" + "=" * 80)
        print("VIDEO PARSER FAILED")
        print("=" * 80)

        print(
            f"\nError Type : "
            f"{type(e).__name__}"
        )

        print(
            f"Error      : "
            f"{e}"
        )