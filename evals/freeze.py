"""Freeze dev/test dataset hashes into evals/manifest.json with version + changelog guard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def freeze_manifest(
    version: str,
    docs_commit: str,
    dev_path: Path = Path("evals/datasets/fastapi_qa_dev.jsonl"),
    test_path: Path = Path("evals/datasets/fastapi_qa_test.jsonl"),
    manifest_path: Path = Path("evals/manifest.json"),
    changelog_path: Path = Path("evals/CHANGELOG.md"),
) -> dict[str, object]:
    """Recompute dataset SHA-256 hashes and update manifest.json after checks."""
    dev_hash = hashlib.sha256(dev_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    test_hash = hashlib.sha256(test_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        old_version = old.get("dataset_version", "")
        old_test_hash = old.get("files", {}).get("fastapi_qa_test.jsonl", "")
        if test_hash != old_test_hash and version == old_version:
            raise ValueError(
                f"Test dataset hash changed; must bump dataset_version beyond '{old_version}'."
            )

    changelog_text = changelog_path.read_text(encoding="utf-8")
    if f"## {version}" not in changelog_text:
        raise ValueError(
            f"Missing '## {version}' entry in {changelog_path}. "
            "Add changelog notes before freezing."
        )

    manifest: dict[str, object] = {
        "dataset_version": version,
        "docs_commit": docs_commit,
        "hash_normalization": "lf",
        "files": {
            "fastapi_qa_dev.jsonl": dev_hash,
            "fastapi_qa_test.jsonl": test_hash,
        },
    }
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze dataset SHA-256 manifest.")
    parser.add_argument("--version", required=True, help="New dataset_version (e.g. 0.2.0)")
    parser.add_argument(
        "--docs-commit",
        default="0124309edd2a59c8413716739e267c4f4e6e2d14",
    )
    args = parser.parse_args()
    manifest = freeze_manifest(version=args.version, docs_commit=args.docs_commit)
    print(f"Froze manifest v{args.version}: {manifest['files']}")


if __name__ == "__main__":
    main()
