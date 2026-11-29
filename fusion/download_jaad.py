"""Download official JAAD clips and annotations, plus the team's public midterm source.

Only data are extracted. Downloaded Python/shell files are never executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import time
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "annotations": "https://codeload.github.com/ykotseruba/JAAD/zip/refs/heads/JAAD_2.0",
    "midterm_source": "https://codeload.github.com/use08174/pedestrian-intention/zip/refs/heads/main",
    "videos": "https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip",
}


def download(url, target):
    if target.exists():
        print(f"Already downloaded: {target.name}", flush=True)
        return
    temporary = target.with_suffix(target.suffix + ".part")
    offset = temporary.stat().st_size if temporary.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "PedestrianFusionResearch/1.0",
                                                  **({"Range": f"bytes={offset}-"} if offset else {})})
    with urllib.request.urlopen(request, timeout=60) as response:
        if offset and response.status != 206:
            offset = 0
        length = int(response.headers.get("Content-Length", 0))
        total = offset + length if length else None
        remaining = length or 500_000_000
        if shutil.disk_usage(target.parent).free < remaining + 5_000_000_000:
            raise OSError("Not enough space to download while retaining a 5 GB reserve")
        received, last_report, started = offset, time.monotonic(), time.monotonic()
        with temporary.open("ab" if offset else "wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
                received += len(block)
                now = time.monotonic()
                if now - last_report >= 10:
                    percent = f" {received / total:.1%}" if total else ""
                    print(f"{target.name}: {received / 1e6:.1f} MB{percent}, {(received-offset)/max(now-started, 0.01)/1e6:.1f} MB/s", flush=True)
                    last_report = now
        if total is not None and received != total:
            raise OSError(f"Incomplete download: {received} of {total} bytes")
    temporary.replace(target)
    print(f"Downloaded {target.name}: {received:,} bytes", flush=True)


def extract_checked(archive_path, destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe archive entry: {member.filename}")
        expanded = sum(member.file_size for member in archive.infolist())
        if shutil.disk_usage(destination).free < expanded + 5_000_000_000:
            raise OSError("Not enough space to extract while retaining a 5 GB reserve")
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == member.file_size:
                continue
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    return expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/jaad"))
    parser.add_argument("--annotations-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for name, url in SOURCES.items():
        if name == "videos" and args.annotations_only:
            continue
        archive = root / f"{name}.zip"
        download(url, archive)
        extract_checked(archive, root / name)
        digest = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
        manifest[name] = {"source": url, "archive": str(archive), "bytes": archive.stat().st_size,
                          "sha256": digest, "extracted_to": str(root / name)}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Verified and extracted {name}", flush=True)
    if "videos" in manifest:
        clips = sorted((root / "videos").rglob("*.mp4"))
        if len(clips) != 346:
            raise ValueError(f"Expected 346 official JAAD clips, got {len(clips)}")
        print(f"Ready: {len(clips)} JAAD clips in {root}", flush=True)


if __name__ == "__main__":
    main()
