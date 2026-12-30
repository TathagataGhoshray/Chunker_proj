import os

from config import VIDEO_DIR

from video_frame_parser import VideoFrameParser
from video_frame_processor import VideoFrameProcessor


def main():

    print("=" * 80)
    print("VIDEO FRAME PROCESSOR TEST")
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

    # -------------------------------------------------
    # Step 1: Get frame metadata
    # -------------------------------------------------

    print("\n")
    print("=" * 80)
    print("STEP 1 : FRAME EXTRACTION")
    print("=" * 80)

    frame_parser = VideoFrameParser()

    try:

        frames = frame_parser.parse_video_frames(
            video_path
        )

    except Exception as e:

        print(
            f"\nFrame extraction failed: {e}"
        )

        return

    if not frames:

        print(
            "\nNo frames were extracted."
        )

        return

    print(
        f"\nTotal extracted frames : "
        f"{len(frames)}"
    )

    # -------------------------------------------------
    # Step 2: Select all frames
    # -------------------------------------------------

    selected_frames = frames.copy()

    print("\n")
    print("=" * 80)
    print("STEP 2 : ALL FRAMES")
    print("=" * 80)

    print(
        f"Frames selected for processing : "
        f"{len(selected_frames)}"
    )

    for frame in selected_frames:
        print(
            f"\nFrame ID  : "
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

    # -------------------------------------------------
    # Step 3: Process frames using Vision Model
    # -------------------------------------------------

    print("\n")
    print("=" * 80)
    print("STEP 3 : VISION PROCESSING")
    print("=" * 80)

    try:

        processor = VideoFrameProcessor()

        processed_frames = (
            processor.process_frames(
                selected_frames
            )
        )

    except Exception as e:

        print(
            f"\nVideo frame processing failed: "
            f"{e}"
        )

        return

    # -------------------------------------------------
    # Step 4: Display results
    # -------------------------------------------------

    print("\n")
    print("=" * 80)
    print("PROCESSING SUMMARY")
    print("=" * 80)

    print(
        f"Input Frames     : "
        f"{len(selected_frames)}"
    )

    print(
        f"Processed Frames : "
        f"{len(processed_frames)}"
    )

    print(
        f"Failed Frames    : "
        f"{len(selected_frames) - len(processed_frames)}"
    )

    # -------------------------------------------------
    # Step 4: Display results
    # -------------------------------------------------

    print("\n")
    print("=" * 80)
    print("PROCESSING SUMMARY")
    print("=" * 80)

    print(
        f"Input Frames     : "
        f"{len(selected_frames)}"
    )

    print(
        f"Processed Frames : "
        f"{len(processed_frames)}"
    )

    print(
        f"Failed Frames    : "
        f"{len(selected_frames) - len(processed_frames)}"
    )

    print("\n")
    print("=" * 80)
    print("VISUAL DESCRIPTION SUMMARY")
    print("=" * 80)

    for frame in processed_frames:
        print("\n" + "-" * 80)

        print(
            f"Frame ID  : "
            f"{frame['frame_id']}"
        )

        print(
            f"Timestamp : "
            f"{frame['timestamp']}"
        )

        print(
            f"Description : "
            f"{frame['description'][:200]}..."
        )

    # -------------------------------------------------
    # Step 5: Save results
    # -------------------------------------------------

    if processed_frames:

        print("\n")
        print("=" * 80)
        print("STEP 4 : SAVE RESULTS")
        print("=" * 80)

        try:

            processor.save_results(
                processed_frames
            )

        except Exception as e:

            print(
                f"\nFailed to save results: "
                f"{e}"
            )

            return

    print("\n")
    print("=" * 80)
    print("VIDEO FRAME PROCESSOR TEST COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()