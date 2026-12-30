import os
import cv2

from config import (
    VIDEO_DIR,
    VIDEO_FRAME_DIR,
    VIDEO_FRAME_INTERVAL
)


class VideoFrameParser:

    def __init__(self):

        os.makedirs(
            VIDEO_FRAME_DIR,
            exist_ok=True
        )

    def parse_video_frames(
            self,
            video_path
    ):

        if not os.path.exists(video_path):

            raise FileNotFoundError(
                video_path
            )

        video_name = os.path.splitext(
            os.path.basename(video_path)
        )[0]

        output_dir = os.path.join(
            VIDEO_FRAME_DIR,
            video_name
        )

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        print("\n" + "=" * 80)
        print("VIDEO FRAME PARSER")
        print("=" * 80)

        print(
            f"Video File : {video_path}"
        )

        print(
            f"Frame Interval : "
            f"{VIDEO_FRAME_INTERVAL} seconds"
        )

        print(
            f"Output Directory : "
            f"{output_dir}"
        )

        # -------------------------------------------------
        # Open video
        # -------------------------------------------------

        cap = cv2.VideoCapture(
            video_path
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Unable to open video: {video_path}"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        frame_count = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        duration = (
            frame_count / fps
            if fps > 0
            else 0
        )

        print(
            f"\nFPS      : {fps:.2f}"
        )

        print(
            f"Frames   : {frame_count}"
        )

        print(
            f"Duration : {duration:.2f} sec"
        )

        # -------------------------------------------------
        # Extract frames
        # -------------------------------------------------

        frames = []

        current_time = 0.0
        frame_number = 0

        while current_time < duration:

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                current_time * 1000
            )

            success, frame = cap.read()

            if not success:

                print(
                    f"\nUnable to read frame at "
                    f"{current_time:.2f} sec"
                )

                break

            timestamp = self.format_timestamp(
                current_time
            )

            frame_filename = (
                f"frame_"
                f"{frame_number:06d}.jpg"
            )

            frame_path = os.path.join(
                output_dir,
                frame_filename
            )

            saved = cv2.imwrite(
                frame_path,
                frame
            )

            if not saved:
                print(
                    f"Failed to save frame: {frame_path}"
                )
                continue

            frame_info = {

                "frame_id": (
                    f"{video_name}"
                    f"_frame{frame_number:06d}"
                ),

                "document": video_name,

                "source": os.path.basename(
                    video_path
                ),

                "type": "video_frame",

                "frame_number": frame_number,

                "timestamp": timestamp,

                "timestamp_seconds": round(
                    current_time,
                    2
                ),

                "frame_path": frame_path
            }

            frames.append(
                frame_info
            )

            print(
                f"Frame {frame_number:03d} "
                f"-> {timestamp}"
            )

            frame_number += 1

            current_time += VIDEO_FRAME_INTERVAL

        cap.release()

        print("\n" + "=" * 80)
        print("FRAME EXTRACTION COMPLETED")
        print("=" * 80)

        print(
            f"Total Frames : {len(frames)}"
        )

        print(
            f"Video Duration : "
            f"{duration:.2f} sec"
        )

        return frames

    def format_timestamp(
            self,
            seconds
    ):

        seconds = int(
            seconds
        )

        hours = seconds // 3600

        minutes = (
            seconds % 3600
        ) // 60

        remaining_seconds = (
            seconds % 60
        )

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"
        )