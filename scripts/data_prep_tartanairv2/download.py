#!/usr/bin/env python3
"""Download TartanAir v2 subsets using the tartanair API."""

from __future__ import annotations

import argparse
import random
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Sequence, Tuple


def _parse_csv_list(value: str) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download TartanAir v2 data via the tartanair API.")
    p.add_argument("--root", type=Path, required=True, help="TartanAir v2 root directory.")
    p.add_argument("--env", type=str, default="", help="Comma-separated env names (empty = all).")
    p.add_argument("--difficulty", type=str, default="", help="Comma-separated difficulties: easy,hard (empty = all).")
    p.add_argument(
        "--modalities",
        type=str,
        default="image,depth",
        help="Comma-separated modalities (e.g., image,depth,seg,imu,lidar,flow).",
    )
    p.add_argument(
        "--cameras",
        type=str,
        default="lcam_front",
        help="Comma-separated camera names (e.g., lcam_front,lcam_left).",
    )
    p.add_argument("--config", type=Path, help="Optional YAML config (tartanair format).")
    p.add_argument("--all", action="store_true", help="Download the entire dataset.")
    p.add_argument("--num-workers", type=int, default=4, help="Download workers.")
    p.add_argument("--max-failure-trial", type=int, default=3, help="Per-file download retries inside tartanair.")
    p.add_argument("--max-retries", type=int, default=5, help="Retries per env/difficulty on transient failures.")
    p.add_argument("--retry-backoff", type=float, default=10.0, help="Base backoff (seconds) between retries.")
    p.add_argument("--retry-max-backoff", type=float, default=300.0, help="Maximum retry backoff (seconds).")
    p.add_argument(
        "--source",
        choices=("airlab", "cloudflare"),
        default="airlab",
        help="Download backend to use.",
    )
    p.add_argument("--keep-zips", action="store_true", help="Keep downloaded zip files.")
    p.add_argument("--unzip", dest="unzip", action="store_true", help="Unzip after download (default).")
    p.add_argument("--no-unzip", dest="unzip", action="store_false", help="Do not unzip after download.")
    p.set_defaults(unzip=True)
    return p.parse_args()


def _delete_zip_files(root: Path) -> None:
    for path in root.rglob("*.zip"):
        if path.is_file():
            path.unlink()


_RETRYABLE_ERRNOS = {101, 104, 110, 111, 113}
_SUBMIT_DELAY_S = 2.0


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    try:
        import urllib3

        if isinstance(exc, urllib3.exceptions.HTTPError):
            return True
    except Exception:  # noqa: BLE001
        pass
    if isinstance(exc, OSError) and exc.errno in _RETRYABLE_ERRNOS:
        return True
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "timed out",
            "connection reset",
            "connection aborted",
            "connection refused",
            "failed to establish a new connection",
            "max retries exceeded",
        )
    )


def _retry_backoff_seconds(base: float, attempt: int, max_backoff: float) -> float:
    delay = min(max_backoff, base * (2 ** (attempt - 1)))
    jitter = delay * 0.1 * random.random()
    return delay + jitter


def _configure_downloader(ta_module, source: str) -> None:
    if source == "airlab":
        return
    from tartanair.downloader import CloudFlareDownloader  # type: ignore

    if ta_module.downloader is None:
        raise SystemExit("TartanAir downloader is not initialized. Did init() run?")
    ta_module.downloader.downloader = CloudFlareDownloader()


def _resolve_targets(
    args: argparse.Namespace, ta_module
) -> Tuple[Sequence[str], Sequence[str], Sequence[str], Sequence[str], str | None, bool]:
    if args.all and args.config:
        raise SystemExit("--all and --config cannot be used together.")

    config_path = str(args.config) if args.config else None
    if args.all:
        payload = ta_module.get_all_data()
        return (
            payload["env"],
            payload["difficulty"],
            payload["modality"],
            payload["camera_name"],
            config_path,
            args.unzip,
        )

    envs = _parse_csv_list(args.env)
    diffs = _parse_csv_list(args.difficulty)
    mods = _parse_csv_list(args.modalities)
    cams = _parse_csv_list(args.cameras)
    if ta_module.downloader is None:
        raise SystemExit("TartanAir downloader is not initialized. Did init() run?")
    envs, diffs, mods, cams, unzip = ta_module.downloader.refine_parameters(
        envs, diffs, mods, cams, args.unzip, config_path
    )
    return envs, diffs, mods, cams, config_path, unzip


def _download_with_retries(
    downloader,
    env: str,
    difficulty: str,
    modalities: Sequence[str],
    cameras: Sequence[str],
    config_path: str | None,
    unzip: bool,
    max_failure_trial: int,
    max_retries: int,
    retry_backoff: float,
    retry_max_backoff: float,
) -> None:
    attempts = 0
    while True:
        try:
            downloader.download(
                env=[env],
                difficulty=[difficulty],
                modality=list(modalities),
                camera_name=list(cameras),
                config=config_path,
                unzip=unzip,
                max_failure_trial=max_failure_trial,
            )
            return
        except Exception as exc:  # noqa: BLE001
            if not _is_retryable_error(exc) or attempts >= max_retries:
                raise RuntimeError(f"Download failed for {env}/{difficulty}.") from exc
            attempts += 1
            delay = _retry_backoff_seconds(retry_backoff, attempts, retry_max_backoff)
            print(
                f"Retryable error for {env}/{difficulty}: {exc} "
                f"(retry {attempts}/{max_retries} in {delay:.1f}s)."
            )
            time.sleep(delay)


def _run_downloads(
    downloader,
    envs: Sequence[str],
    diffs: Sequence[str],
    modalities: Sequence[str],
    cameras: Sequence[str],
    config_path: str | None,
    unzip: bool,
    num_workers: int,
    max_failure_trial: int,
    max_retries: int,
    retry_backoff: float,
    retry_max_backoff: float,
) -> None:
    failures = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for env in envs:
            for difficulty in diffs:
                future = executor.submit(
                    _download_with_retries,
                    downloader,
                    env,
                    difficulty,
                    modalities,
                    cameras,
                    config_path,
                    unzip,
                    max_failure_trial,
                    max_retries,
                    retry_backoff,
                    retry_max_backoff,
                )
                futures[future] = (env, difficulty)
                time.sleep(_SUBMIT_DELAY_S)

        for future in as_completed(futures):
            env, difficulty = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001
                failures.append((env, difficulty, exc))

    if failures:
        for env, difficulty, exc in failures:
            print(f"Failed {env}/{difficulty}: {exc}")
        raise SystemExit(f"{len(failures)} download job(s) failed.")


def main() -> None:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1.")

    try:
        from tartanair import tartanair as ta_core  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Failed to import tartanair: {exc}") from exc

    ta_core.init(str(args.root))
    _configure_downloader(ta_core, args.source)

    envs, diffs, mods, cams, config_path, unzip = _resolve_targets(args, ta_core)
    _run_downloads(
        ta_core.downloader,
        envs,
        diffs,
        mods,
        cams,
        config_path,
        unzip,
        int(args.num_workers),
        int(args.max_failure_trial),
        int(args.max_retries),
        float(args.retry_backoff),
        float(args.retry_max_backoff),
    )

    if not args.keep_zips:
        _delete_zip_files(args.root)


if __name__ == "__main__":
    main()
