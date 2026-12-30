import os

from config import VIDEO_FRAME_DIR
from vision_parser import VisionParser


def main():

    print("=" * 80)
    print("VISION PARSER TEST")
    print("=" * 80)

    video_name = input(
        "\nEnter video name without extension: "
    ).strip()

    frame_number = input(
        "Enter frame number: "
    ).strip()

    try:
        frame_number = int(frame_number)

    except ValueError:

        print(
            "\nInvalid frame number."
        )

        return

    frame_filename = (
        f"frame_{frame_number:06d}.jpg"
    )

    image_path = os.path.join(
        VIDEO_FRAME_DIR,
        video_name,
        frame_filename
    )

    print(
        f"\nFrame : {image_path}"
    )

    if not os.path.exists(image_path):

        print(
            "\nFrame not found."
        )

        return

    parser = VisionParser()

    print(
        "\nAnalyzing frame..."
    )

    description = parser.describe_frame(
        image_path
    )

    print("\n")
    print("=" * 80)
    print("VISION DESCRIPTION")
    print("=" * 80)

    print(description)

    print("\n")
    print("=" * 80)
    print("Vision test completed.")
    print("=" * 80)


if __name__ == "__main__":
    main()