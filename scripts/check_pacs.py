"""Check local PACS counts and optionally calculate a directory fingerprint."""

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_COUNTS = {
    "art_painting": 2048,
    "cartoon": 2344,
    "photo": 1670,
    "sketch": 3929,
}
EXPECTED_CLASSES = {"dog", "elephant", "giraffe", "guitar", "horse", "house", "person"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}


def inspect_dataset(root: Path, fingerprint: bool = False) -> dict:
    """Count images per class; optionally hash sorted relative paths and bytes."""
    result = {}
    digest = hashlib.sha256()
    if not root.is_dir():
        raise ValueError("The data root must contain a PACS directory")
    domains = {p.name for p in root.iterdir() if p.is_dir()}
    if domains != EXPECTED_COUNTS.keys():
        raise ValueError(f"Unexpected PACS domain directories: {sorted(domains)}")
    for domain, expected_count in EXPECTED_COUNTS.items():
        folder = root / domain
        classes = {p.name for p in folder.iterdir() if p.is_dir()}
        if classes != EXPECTED_CLASSES:
            raise ValueError(f"Unexpected class directories in {domain}")
        counts = {}
        for name in sorted(classes):
            paths = sorted(
                p
                for p in (folder / name).rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            )
            if not paths:
                raise ValueError(f"No supported images in {domain}/{name}")
            counts[name] = len(paths)
            if fingerprint:
                for path in paths:
                    digest.update(path.relative_to(root).as_posix().encode("utf-8"))
                    digest.update(b"\x00")
                    with path.open("rb") as handle:
                        file_digest = hashlib.sha256()
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            file_digest.update(chunk)
                    digest.update(file_digest.digest())
        count = sum(counts.values())
        if count != expected_count:
            raise ValueError(f"{domain}: expected {expected_count}, got {count}")
        result[domain] = {"count": count, "classes": counts}
    return {
        "domains": result,
        "total": sum(EXPECTED_COUNTS.values()),
        "directory_sha256": digest.hexdigest() if fingerprint else None,
    }


def main() -> None:
    """Print an integrity report without copying or modifying images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sha256", action="store_true")
    args = parser.parse_args()
    try:
        report = inspect_dataset(args.data_dir / "PACS", args.sha256)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
