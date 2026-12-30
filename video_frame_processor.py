import json
import os

from vision_parser import VisionParser
from config import VIDEO_FRAME_JSON


class VideoFrameProcessor:

    def __init__(self):

        print("\nInitializing Video Frame Processor...")

        self.vision_parser = VisionParser()

        print(
            "Video Frame Processor initialized successfully."
        )

    def process_frames(
            self,
            frames
    ):

        if not frames:
            print(
                "\nNo frames to process."
            )

            return []

        processed_frames = []

        # -------------------------------------------------
        # Track already processed frame IDs
        # -------------------------------------------------

        processed_frame_ids = set()

        print("\n" + "=" * 80)
        print("VIDEO FRAME PROCESSOR")
        print("=" * 80)

        print(
            f"Total Frames : {len(frames)}"
        )

        # -------------------------------------------------
        # Process each frame
        # -------------------------------------------------

        for index, frame in enumerate(
                frames,
                start=1
        ):

            frame_id = frame["frame_id"]

            # -------------------------------------------------
            # Duplicate Frame Check
            # -------------------------------------------------

            if frame_id in processed_frame_ids:
                print(
                    f"\nSkipping duplicate frame: "
                    f"{frame_id}"
                )

                continue

            processed_frame_ids.add(
                frame_id
            )

            # -------------------------------------------------
            # Frame Information
            # -------------------------------------------------

            frame_path = frame["frame_path"]

            print(
                f"\nProcessing frame "
                f"{index}/{len(frames)}"
            )

            print(
                f"Frame ID  : "
                f"{frame_id}"
            )

            print(
                f"Timestamp : "
                f"{frame['timestamp']}"
            )

            # -------------------------------------------------
            # Check Frame File
            # -------------------------------------------------

            if not os.path.exists(
                    frame_path
            ):
                print(
                    f"Frame not found: "
                    f"{frame_path}"
                )

                continue

            # -------------------------------------------------
            # Generate Visual Description
            # -------------------------------------------------

            description = (
                self.vision_parser.describe_frame(
                    image_path=frame_path,
                    timestamp=frame["timestamp"]
                )
            )

            # -------------------------------------------------
            # Validate Description
            # -------------------------------------------------

            if not description:
                print(
                    "No description generated."
                )

                continue

            # -------------------------------------------------
            # Create Processed Frame
            # -------------------------------------------------

            processed_frame = {

                "frame_id":
                    frame["frame_id"],

                "document":
                    frame["document"],

                "source":
                    frame["source"],

                "type":
                    "video_frame",

                "frame_number":
                    frame["frame_number"],

                "timestamp":
                    frame["timestamp"],

                "timestamp_seconds":
                    frame["timestamp_seconds"],

                "frame_path":
                    frame["frame_path"],

                "description":
                    description
            }

            processed_frames.append(
                processed_frame
            )

            # -------------------------------------------------
            # Display Description Preview
            # -------------------------------------------------

            print(
                f"Description : "
                f"{description[:200]}..."
            )

        # -------------------------------------------------
        # Processing Summary
        # -------------------------------------------------

        print("\n" + "=" * 80)
        print("VIDEO FRAME PROCESSING COMPLETED")
        print("=" * 80)

        print(
            f"Input Frames       : "
            f"{len(frames)}"
        )

        print(
            f"Unique Frames      : "
            f"{len(processed_frame_ids)}"
        )

        print(
            f"Processed Frames   : "
            f"{len(processed_frames)}"
        )

        print(
            f"Failed Frames      : "
            f"{len(processed_frame_ids) - len(processed_frames)}"
        )

        print(
            f"Duplicate Frames   : "
            f"{len(frames) - len(processed_frame_ids)}"
        )

        return processed_frames

    def save_results(
            self,
            frames
    ):
        """
        Save processed visual frame information
        into JSON.
        """

        if not frames:

            print(
                "\nNo processed frames to save."
            )

            return

        output_dir = os.path.dirname(
            VIDEO_FRAME_JSON
        )

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        with open(
                VIDEO_FRAME_JSON,
                "w",
                encoding="utf-8"
        ) as file:

            json.dump(
                frames,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 80)
        print("VISUAL FRAME DATA SAVED")
        print("=" * 80)

        print(
            f"Output File : "
            f"{VIDEO_FRAME_JSON}"
        )

        print(
            f"Records     : "
            f"{len(frames)}"
        )