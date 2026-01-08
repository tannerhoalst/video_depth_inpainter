"""Create a side-by-side comparison video from two inputs."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stack two videos horizontally for side-by-side comparison."
    )
    parser.add_argument("--video-1", type=Path, required=True, help="First input video path.")
    parser.add_argument("--video-2", type=Path, required=True, help="Second input video path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for the output video.")
    parser.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Optional output filename (defaults to '<v1>_vs_<v2>.mp4').",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=None,
        help="Optional output height; defaults to the smaller input height when available.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output file if it exists.",
    )
    return parser.parse_args()


def probe_height(ffprobe_bin: str, video_path: Path) -> Optional[int]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=height",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout.decode("utf-8", errors="ignore"))
    except json.JSONDecodeError:
        return None
    streams = data.get("streams") or []
    if not streams:
        return None
    height = streams[0].get("height")
    if isinstance(height, int) and height > 0:
        return height
    return None


def build_filter(target_height: Optional[int]) -> str:
    if target_height is not None:
        return (
            f"[0:v]scale=-2:{target_height}[v0];"
            f"[1:v]scale=-2:{target_height}[v1];"
            "[v0][v1]hstack=inputs=2:shortest=1[v]"
        )
    return (
        "[0:v][1:v]scale2ref=w=iw:h=ih[v0][v1];"
        "[v0][v1]hstack=inputs=2:shortest=1[v]"
    )


def main() -> None:
    args = parse_args()
    for label, path in (("video-1", args.video_1), ("video-2", args.video_2)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found on PATH.")

    ffprobe_bin = shutil.which("ffprobe")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out_name = args.out_name
    if out_name is None:
        out_name = f"{args.video_1.stem}_vs_{args.video_2.stem}.mp4"
    if not out_name.lower().endswith(".mp4"):
        out_name += ".mp4"

    out_path = args.out_dir / out_name
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output exists: {out_path} (use --overwrite to replace)."
        )

    target_height = args.target_height
    if target_height is None and ffprobe_bin is not None:
        h1 = probe_height(ffprobe_bin, args.video_1)
        h2 = probe_height(ffprobe_bin, args.video_2)
        heights = [h for h in (h1, h2) if h is not None]
        if heights:
            target_height = min(heights)

    filter_complex = build_filter(target_height)
    cmd = [
        ffmpeg_bin,
        "-y" if args.overwrite else "-n",
        "-i",
        str(args.video_1),
        "-i",
        str(args.video_2),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"ffmpeg failed:\n{stderr}")

    print(f"Wrote side-by-side video to {out_path}")


if __name__ == "__main__":
    main()
