"""Promote an evaluated YOLO checkpoint without overwriting model files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    default_models = Path(__file__).resolve().parents[1] / "models" / "echocare_vision"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--version", required=True, help="Version ID such as yolo-coco-v1")
    parser.add_argument("--models-dir", type=Path, default=default_models)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.version):
        parser.error("version may contain letters, numbers, dot, underscore and dash only")
    candidate = args.candidate.resolve()
    dataset_manifest = args.dataset_manifest.resolve()
    metrics = args.metrics.resolve()
    if not candidate.is_file():
        parser.error(f"candidate checkpoint not found: {candidate}")
    if not dataset_manifest.is_file() or not metrics.is_file():
        parser.error("dataset manifest and evaluation metrics must exist")

    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    version_dir = models_dir / args.version
    version_dir.mkdir(exist_ok=False)
    promoted = version_dir / "model.pt"
    shutil.copy2(candidate, promoted)
    manifest = {
        "version": args.version,
        "candidate_sha256": sha256(candidate),
        "promoted_sha256": sha256(promoted),
        "dataset_manifest": str(dataset_manifest),
        "metrics": str(metrics),
        "promoted_at": datetime.now(timezone.utc).isoformat(),
    }
    (version_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pointer = models_dir / "active.txt"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=models_dir, delete=False) as stream:
        stream.write(f"{args.version}/model.pt\n")
        temporary = Path(stream.name)
    temporary.replace(pointer)
    print(f"Activated {promoted} (sha256 {manifest['promoted_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
