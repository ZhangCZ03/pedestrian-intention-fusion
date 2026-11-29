"""Download the entire official PIE video manifest, with bounded parallelism and resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

from .download_jaad import download


def fetch_video(video, root):
    path = Path(root) / video["set_id"] / f"{video['video_name']}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            download(video["url"], path)
            return path
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if len(manifest["videos"]) != 53:
        raise ValueError("This job expects the full official 53-video PIE manifest")
    status = {"completed": [], "failed": {}}
    args.cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_video, video, args.cache): video for video in manifest["videos"]}
        for future in as_completed(futures):
            video = futures[future]
            try:
                path = future.result()
                status["completed"].append({"video_id": video["video_id"], "bytes": path.stat().st_size})
                print(f"VIDEO_READY {len(status['completed'])}/53 {video['video_id']}", flush=True)
            except Exception as error:
                status["failed"][video["video_id"]] = str(error)
                print(f"DOWNLOAD_FAILED {video['video_id']}: {error}", flush=True)
            temporary = args.cache / "download_status.json.tmp"
            temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
            temporary.replace(args.cache / "download_status.json")
    if status["failed"]:
        raise RuntimeError(f"Download failures: {status['failed']}")
    print("ALL_53_VIDEOS_DOWNLOADED", flush=True)


if __name__ == "__main__":
    main()
