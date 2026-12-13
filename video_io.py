"""FFmpeg probing, frame streaming, and MP4 encoding."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from fractions import Fraction
import json
import subprocess

import numpy as np


def ffmpeg():
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]


def video_info(source):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_streams",
         "-of", "json", str(source)],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError(f"No video stream found: {source}")
    stream = streams[0]
    width, height = stream["width"], stream["height"]
    rate = Fraction(stream["avg_frame_rate"]) if stream["avg_frame_rate"] != "0/0" else 0
    if rate <= 0 and stream["r_frame_rate"] != "0/0":
        rate = Fraction(stream["r_frame_rate"])
    if rate <= 0:
        raise ValueError(f"Could not determine the frame rate: {source}")
    sar = stream.get("sample_aspect_ratio", "1:1")
    if sar in ("N/A", "0:1"):
        sar = "1:1"
    rotation = next(
        (side["rotation"] for side in stream.get("side_data_list", []) if "rotation" in side),
        0,
    )
    if round(rotation) % 180 == 90:
        width, height = height, width
        sar = ":".join(reversed(sar.split(":")))
    return stream["index"], width, height, f"{rate.numerator}/{rate.denominator}", sar


def colorize_video(source, output, colorizer, audio_codec):
    index, width, height, rate, sar = video_info(source)
    decode = [
        *ffmpeg(), "-threads", "2", "-i", str(source), "-map", f"0:{index}",
        "-filter_threads", "2", "-vf", f"fps={rate}:start_time=0",
        "-an", "-threads", "2", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    pixel_format = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
    encode = [
        *ffmpeg(), "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", rate, "-i", "pipe:0", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1",
        "-filter_threads", "2", "-vf", f"setsar={sar.replace(':', '/')}:max=10000",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "6",
        "-pix_fmt", pixel_format, "-c:a", audio_codec, str(output),
    ]
    frames = 0
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader:
        try:
            with subprocess.Popen(encode, stdin=subprocess.PIPE) as writer:
                try:
                    frames = stream_frames(reader.stdout, writer.stdin, width, height, colorizer)
                    if reader.wait() != 0 or frames == 0:
                        raise RuntimeError("FFmpeg could not decode video frames from the input.")
                    writer.stdin.close()
                    if writer.wait() != 0:
                        raise RuntimeError("FFmpeg could not encode the output video.")
                finally:
                    if writer.poll() is None:
                        writer.kill()
                        writer.wait()
        finally:
            if reader.poll() is None:
                reader.kill()
                reader.wait()
    return frames, f"{frames} frames, {width}×{height}, {rate} fps"


def stream_frames(source, target, width, height, colorizer):
    # Single consumer per stage keeps the temporal state and encoder in frame order.
    # Only a bounded number of frames may be in flight, even for long videos.
    stages = ((colorizer.prepare, colorizer.predict, colorizer.filter_frame, colorizer.finish)
              if hasattr(colorizer, "filter_frame") else (colorizer,))
    pending = deque()
    count = 0

    def apply(stage, previous):
        return stage(previous.result())

    def write_next():
        rgb = np.ascontiguousarray(pending.popleft().result())
        target.write(memoryview(rgb).cast("B"))

    with ExitStack() as stack:
        pools = [stack.enter_context(ThreadPoolExecutor(1)) for _ in stages]
        while True:
            frame = np.empty((height, width), np.uint8)
            size = source.readinto(frame)
            if not size:
                break
            if size != frame.size:
                raise RuntimeError("FFmpeg returned an incomplete grayscale frame.")
            future = pools[0].submit(stages[0], frame)
            for pool, stage in zip(pools[1:], stages[1:]):
                future = pool.submit(apply, stage, future)
            pending.append(future)
            count += 1
            if len(pending) >= len(stages) + 2:
                write_next()
        while pending:
            write_next()
    return count
