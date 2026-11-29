"""Download precisely the public model revisions recorded by the JAAD experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from .download_jaad import download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    allowed_repos = {"nvidia/segformer-b0-finetuned-cityscapes-1024-1024", "depth-anything/Depth-Anything-V2-Small-hf"}
    for folder, model in manifest.items():
        if not re.fullmatch(r"[a-z0-9-]+", folder) or model["repository"] not in allowed_repos:
            raise ValueError("Unexpected model repository")
        if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError("A pinned model revision is required")
        destination = args.output / folder
        destination.mkdir(parents=True, exist_ok=True)
        for entry in model["files"]:
            name = entry["name"]
            if name not in {"config.json", "preprocessor_config.json", "pytorch_model.bin", "model.safetensors"}:
                raise ValueError("Unexpected model file")
            path = destination / name
            url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}"
            download(url, path)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                raise ValueError(f"Model checksum mismatch: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scene_models_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Both pinned spatial models downloaded and verified")


if __name__ == "__main__":
    main()
