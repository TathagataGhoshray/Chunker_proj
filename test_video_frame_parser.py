import os

from config import VIDEO_DIR
from video_frame_parser import VideoFrameParser


def main():

    print("=" * 80)
    print("VIDEO FRAME PARSER TEST")
    print("=" * 80)

    source_name = input(
        "\nEnter video file name : "
    ).strip()

    video_path = os.path.join(
        VIDEO_DIR,
        source_name
    )

    if not os.path.exists(video_path):

        print(
            f"\nFile not found: {video_path}"
        )

        return

    parser = VideoFrameParser()

    try:

        frames = parser.parse_video_frames(
            video_path
        )

    except Exception as e:

        print(
            f"\nFrame extraction failed: {e}"
        )

        return

    print("\n" + "=" * 80)
    print("FRAME SUMMARY")
    print("=" * 80)

    print(
        f"Total Frames : {len(frames)}"
    )

    print("\nFirst 5 Frames:")
    print("-" * 80)

    for frame in frames[:5]:

        print(
            f"Frame ID  : "
            f"{frame['frame_id']}"
        )

        print(
            f"Timestamp : "
            f"{frame['timestamp']}"
        )

        print(
            f"Path      : "
            f"{frame['frame_path']}"
        )

        print("-" * 80)


if __name__ == "__main__":
    main()