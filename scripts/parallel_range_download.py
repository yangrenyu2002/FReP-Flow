#!/usr/bin/env python3
import argparse
import concurrent.futures
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def get_size(url: str, timeout: int) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        size = response.headers.get("Content-Length")
    if not size:
        raise RuntimeError("Server did not return Content-Length")
    return int(size)


def download_range(url, part_path, start, end, timeout, retries):
    expected = end - start + 1
    part_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, retries + 1):
        current = part_path.stat().st_size if part_path.exists() else 0
        if current == expected:
            return
        if current > expected:
            part_path.unlink()
            current = 0

        range_start = start + current
        req = urllib.request.Request(url)
        req.add_header("Range", f"bytes={range_start}-{end}")

        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                mode = "ab" if current else "wb"
                with part_path.open(mode) as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
        except (TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as exc:
            if attempt == retries:
                raise RuntimeError(f"{part_path.name} failed after {retries} attempts: {exc}") from exc
            time.sleep(min(5 * attempt, 60))

    if part_path.stat().st_size != expected:
        raise RuntimeError(f"{part_path.name} incomplete")


def print_progress(part_dir, output_path, total_size, stop_event):
    while not stop_event.wait(10):
        downloaded = 0
        if output_path.exists():
            downloaded += output_path.stat().st_size
        for part in part_dir.glob("part-*"):
            downloaded += part.stat().st_size
        pct = min(downloaded / total_size * 100, 100.0)
        print(f"downloaded {downloaded / (1024**3):.2f} GiB / {total_size / (1024**3):.2f} GiB ({pct:.1f}%)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Parallel HTTP Range downloader with resume support.")
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--size", type=int, default=None)
    args = parser.parse_args()

    output_path = Path(args.output)
    part_dir = output_path.with_suffix(output_path.suffix + ".parts")
    total_size = args.size if args.size is not None else get_size(args.url, args.timeout)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and output_path.stat().st_size == total_size:
        print(f"Already complete: {output_path}")
        return

    # Reuse an existing prefix file created by wget/curl as the first range part.
    if output_path.exists() and output_path.stat().st_size < total_size:
        first_part = part_dir / "part-0000"
        if not first_part.exists():
            output_path.rename(first_part)
            print(f"Moved existing partial file to {first_part}")

    chunk_size = (total_size + args.connections - 1) // args.connections
    ranges = []
    for idx in range(args.connections):
        start = idx * chunk_size
        if start >= total_size:
            break
        end = min(start + chunk_size - 1, total_size - 1)
        ranges.append((idx, start, end, part_dir / f"part-{idx:04d}"))

    stop_event = threading.Event()
    progress_thread = threading.Thread(
        target=print_progress,
        args=(part_dir, output_path, total_size, stop_event),
        daemon=True,
    )
    progress_thread.start()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.connections) as executor:
            futures = [
                executor.submit(download_range, args.url, part_path, start, end, args.timeout, args.retries)
                for _, start, end, part_path in ranges
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()
    finally:
        stop_event.set()

    temp_output = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_output.open("wb") as out:
        for _, start, end, part_path in ranges:
            expected = end - start + 1
            if not part_path.exists() or part_path.stat().st_size != expected:
                raise RuntimeError(f"Missing or incomplete part: {part_path}")
            with part_path.open("rb") as part:
                shutil.copyfileobj(part, out, length=1024 * 1024)

    if temp_output.stat().st_size != total_size:
        raise RuntimeError("Merged file has incorrect size")

    temp_output.rename(output_path)
    print(f"Complete: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume.", file=sys.stderr)
        raise
