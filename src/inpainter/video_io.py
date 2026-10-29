"""Portable video I/O for stereo conversion using the installed PyAV codecs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path

import av
import numpy as np
from PIL import Image
from tqdm import tqdm


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_rate: str


def probe_video(source: Path) -> VideoMetadata:
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        if rate is None or rate <= 0:
            raise ValueError("Input video has no valid average frame rate.")
        return VideoMetadata(stream.width, stream.height, float(rate), str(rate))


def decode_video(
    source: Path,
    image_dir: Path,
    metadata: VideoMetadata,
    *,
    working_width: int,
    max_frames: int,
    resume: bool,
) -> None:
    completion = image_dir.parent / "pyav_decode.json"
    if resume and completion.is_file():
        count = json.loads(completion.read_text())["frames"]
        if (
            count > 0
            and len(list(image_dir.glob("*.png"))) == count
            and all((image_dir / f"{i:06d}.png").is_file() for i in range(count))
        ):
            return
    image_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(
            tqdm(
                container.decode(stream), total=stream.frames or None, desc="Decoding", unit="frame"
            )
        ):
            if max_frames and index >= max_frames:
                break
            image = frame.to_image()
            if working_width > 0 and metadata.width > working_width:
                height = max(2, round(metadata.height * working_width / metadata.width / 2) * 2)
                image = image.resize((working_width, height), Image.Resampling.LANCZOS)
            temporary = image_dir / f".{index:06d}.png"
            image.save(temporary)
            temporary.replace(image_dir / f"{index:06d}.png")
            count += 1
    if count == 0:
        raise ValueError("Input video contains no decodable frames.")
    if len(list(image_dir.glob("*.png"))) != count:
        raise ValueError("Unexpected extra decoded frames; use a clean work directory.")
    temporary = completion.with_suffix(".tmp")
    temporary.write_text(json.dumps({"frames": count, "backend": "PyAV"}) + "\n")
    temporary.replace(completion)


def encode_sbs(
    frames: Path,
    source: Path,
    output: Path,
    metadata: VideoMetadata,
    *,
    right_only: bool = False,
) -> None:
    paths = sorted(frames.glob("*.png"))
    if not paths or [path.stem for path in paths] != [f"{i:06d}" for i in range(len(paths))]:
        raise ValueError("Stereo frames must be a contiguous sequence starting at 000000.png.")
    with Image.open(paths[0]) as first:
        width, height = first.size
    if width % 4 or height % 2:
        raise ValueError("Both stereo eyes must have even dimensions for H.264 export.")

    def rgb_frames():
        for path in paths:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            if rgb.shape[:2] != (height, width):
                raise ValueError(f"Stereo frame dimensions changed: {path}")
            yield rgb[:, width // 2 :] if right_only else rgb

    encode_rgb_video(
        rgb_frames(),
        source,
        output,
        metadata,
        frame_count=len(paths),
        stereo_mode="mono" if right_only else "left_right",
    )


def encode_rgb_video(
    frames: Iterable[np.ndarray],
    source: Path,
    output: Path,
    metadata: VideoMetadata,
    *,
    frame_count: int,
    stereo_mode: str = "mono",
    copy_audio: bool = True,
) -> None:
    """Stream RGB frames to an atomic H.264 MP4, optionally preserving source audio."""
    if output.suffix.lower() != ".mp4":
        raise ValueError("The PyAV backend exports .mp4 files.")
    frames = iter(frames)
    first = next(frames, None)
    if first is None or frame_count <= 0:
        raise ValueError("Cannot encode an empty video.")
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Video frames must have shape [H,W,3].")
    height, width = first.shape[:2]
    if width % 2 or height % 2:
        raise ValueError("H.264 export requires even dimensions.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.partial.mp4")
    rate = Fraction(metadata.frame_rate)
    duration = frame_count / rate
    with (
        av.open(str(source)) as original,
        av.open(str(temporary), "w", options={"movflags": "+faststart+use_metadata_tags"}) as dst,
    ):
        video = dst.add_stream("libx264", rate=rate)
        video.width = width
        video.height = height
        video.pix_fmt = "yuv420p"
        video.options = {"crf": "18", "preset": "medium"}
        video.metadata["stereo_mode"] = stereo_mode
        dst.metadata["stereo_mode"] = stereo_mode
        audio_streams = list(original.streams.audio) if copy_audio else []
        audio_outputs = {
            stream.index: dst.add_stream_from_template(stream) for stream in audio_streams
        }
        source_start = original.streams.video[0].start_time or 0
        source_start_time = source_start * original.streams.video[0].time_base
        count = 0
        for index, rgb in enumerate(
            tqdm(
                chain((first,), frames),
                total=frame_count,
                desc=f"Encoding {output.name}",
                unit="frame",
            )
        ):
            if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"Frame {index} has invalid RGB dimensions or dtype.")
            if index >= frame_count:
                raise ValueError("More video frames than expected.")
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            frame.pts = index
            frame.time_base = 1 / rate
            for packet in video.encode(frame):
                dst.mux(packet)
            count += 1
        if count != frame_count:
            raise ValueError(f"Expected {frame_count} frames, received {count}.")
        for packet in video.encode():
            dst.mux(packet)
        if audio_streams:
            for packet in original.demux(audio_streams):
                if packet.dts is None:
                    continue
                offset = round(source_start_time / packet.time_base)
                packet.dts -= offset
                if packet.pts is not None:
                    packet.pts -= offset
                timestamp = packet.pts if packet.pts is not None else packet.dts
                if timestamp * packet.time_base >= duration:
                    continue
                packet.stream = audio_outputs[packet.stream.index]
                dst.mux(packet)
    temporary.replace(output)
