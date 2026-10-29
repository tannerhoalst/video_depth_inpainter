from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from inpainter.stage_export import export_stages
from inpainter.video_io import decode_video, encode_sbs, probe_video
from PIL import Image


def _make_video(path: Path, rate: Fraction) -> None:
    with av.open(str(path), "w") as container:
        video = container.add_stream("libx264", rate=rate)
        video.width = video.height = 16
        video.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=48000)
        audio.layout = "stereo"
        for index in range(12):
            rgb = np.full((16, 16, 3), [60, 100, 180], dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, 1 / rate
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        samples = int(12 / rate * 48000)
        for start in range(0, samples, 1024):
            count = min(1024, samples - start)
            sound = np.sin(np.arange(start, start + count) * 440 * 2 * np.pi / 48000)
            data = np.stack([sound, sound]).astype(np.float32) * 0.05
            frame = av.AudioFrame.from_ndarray(data, format="fltp", layout="stereo")
            frame.sample_rate = 48000
            frame.pts, frame.time_base = start, Fraction(1, 48000)
            for packet in audio.encode(frame):
                container.mux(packet)
        for packet in audio.encode():
            container.mux(packet)


def _audio_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with av.open(str(path)) as container:
        for packet in container.demux(audio=0):
            if packet.dts is not None:
                digest.update(bytes(packet))
    return digest.hexdigest()


@pytest.mark.parametrize("rate", [Fraction(24), Fraction(24000, 1001)])
def test_pyav_export_preserves_timing_audio_and_eye_order(tmp_path: Path, rate: Fraction) -> None:
    source = tmp_path / "source.mp4"
    _make_video(source, rate)
    metadata = probe_video(source)
    assert Fraction(metadata.frame_rate) == rate
    images = tmp_path / "decoded"
    decode_video(source, images, metadata, working_width=0, max_frames=0, resume=False)
    frames = tmp_path / "stereo"
    frames.mkdir()
    with Image.open(images / "000000.png") as image:
        expected_left = np.asarray(image).mean((0, 1))
    for path in images.glob("*.png"):
        with Image.open(path) as image:
            rgb = np.asarray(image)
            right = np.full_like(rgb, [180, 30, 50])
            Image.fromarray(np.concatenate([rgb, right], axis=1)).save(frames / path.name)
    for right_only in (False, True):
        output = tmp_path / f"output_{right_only}.mp4"
        encode_sbs(frames, source, output, metadata, right_only=right_only)
        with av.open(str(output)) as container:
            stream = container.streams.video[0]
            assert stream.average_rate == rate
            assert (stream.width, stream.height) == (16 if right_only else 32, 16)
            decoded = list(container.decode(video=0))
            assert len(decoded) == 12
            assert [float(frame.time) for frame in decoded] == pytest.approx(
                [float(index / rate) for index in range(12)]
            )
            rgb = decoded[0].to_ndarray(format="rgb24")
            np.testing.assert_allclose(rgb[:, -16:].mean((0, 1)), [180, 30, 50], atol=5)
            if not right_only:
                np.testing.assert_allclose(rgb[:, :16].mean((0, 1)), expected_left, atol=5)
                assert container.metadata["stereo_mode"] == "left_right"
        assert _audio_digest(output) == _audio_digest(source)
        with av.open(str(output)) as container:
            assert sum(frame.samples for frame in container.decode(audio=0)) > 0


def test_pyav_decode_repairs_incomplete_cached_sequence(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_video(source, Fraction(24))
    metadata = probe_video(source)
    images = tmp_path / "frames"
    decode_video(source, images, metadata, working_width=0, max_frames=5, resume=False)
    (images / "000002.png").unlink()
    decode_video(source, images, metadata, working_width=0, max_frames=5, resume=True)
    assert len(list(images.glob("*.png"))) == 5
    assert (images / "000002.png").is_file()


def test_pyav_export_rejects_gaps_before_replacing_output(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _make_video(source, Fraction(24))
    output = tmp_path / "output.mp4"
    output.write_bytes(b"keep-existing-output")
    frames = tmp_path / "frames"
    frames.mkdir()
    Image.new("RGB", (32, 16)).save(frames / "000001.png")
    with pytest.raises(ValueError, match="contiguous"):
        encode_sbs(frames, source, output, probe_video(source))
    assert output.read_bytes() == b"keep-existing-output"


@pytest.mark.parametrize(
    "refinement",
    [None, "bounded-motion-depth-refinement", "edge-preserving-depth-surface-smoothing"],
)
def test_stage_exports_are_synchronized_and_retain_metric_depth(
    tmp_path: Path, refinement: str | None
) -> None:
    source = tmp_path / "source.mp4"
    _make_video(source, Fraction(24))
    sequence = tmp_path / "raw" / "sequence"
    for directory in ("image", "warped_right", "inpaint_mask", "depthpro", "stereo_frames"):
        (sequence / directory).mkdir(parents=True)
    for index in range(12):
        left = np.full((16, 16, 3), [60, 100, 180], dtype=np.uint8)
        right = np.full_like(left, [180, 30, 50])
        for directory, pixels in (
            ("image", left),
            ("warped_right", left),
            ("inpaint_mask", np.zeros((16, 16), dtype=np.uint8)),
            ("stereo_frames", np.concatenate([left, right], axis=1)),
        ):
            Image.fromarray(pixels).save(sequence / directory / f"{index:06d}.png")
        depth = np.full((16, 16), 2, dtype=np.float32)
        depth[:, 8:] = 4 + index
        np.save(sequence / "depthpro" / f"mono_depth_{index:06d}.npy", depth)
    if refinement:
        original_dir = sequence / "video_depth_anything"
        original_dir.mkdir()
        for index in range(12):
            np.save(
                original_dir / f"{index:06d}.npy",
                np.load(sequence / "depthpro" / f"mono_depth_{index:06d}.npy") * 1.01,
            )
        (sequence / "depthpro/report.json").write_text(
            json.dumps(
                {
                    "method": refinement,
                    "input_depth_directory": str(original_dir),
                }
            )
        )
    manifest = export_stages(
        sequence,
        sequence / "depthpro",
        "mono_depth_{index:06d}.npy",
        source,
        tmp_path / "scene_Full_SBS.mp4",
        tmp_path / "stages",
        probe_video(source),
        12,
    )
    assert manifest["metric_depth"]["units"] == "metres"
    assert ("left_depth_unfiltered" in manifest["videos"]) == bool(refinement)
    depth_colors = []
    for name, path in manifest["videos"].items():
        with av.open(path) as container:
            video = container.streams.video[0]
            assert (video.width, video.height, video.average_rate) == (16, 16, 24)
            frames = list(container.decode(video=0))
            assert len(frames) == 12
            assert [float(frame.time) for frame in frames] == pytest.approx(
                [index / 24 for index in range(12)]
            )
            if name == "left_depth":
                depth_colors = [frame.to_ndarray(format="rgb24")[4, 2] for frame in frames]
            if name == "right_inpainted":
                np.testing.assert_allclose(
                    frames[0].to_ndarray(format="rgb24").mean((0, 1)), [180, 30, 50], atol=5
                )
            assert len(container.streams.audio) == (
                0 if name in {"left_depth", "left_depth_unfiltered", "inpaint_mask"} else 1
            )
    np.testing.assert_allclose(depth_colors, np.broadcast_to(depth_colors[0], (12, 3)), atol=5)
    np.testing.assert_array_equal(
        np.load(sequence / "depthpro" / "mono_depth_000011.npy")[:, 8:], 15
    )
