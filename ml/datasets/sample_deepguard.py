"""Download a reproducible DeepGuard sample or its complete image collection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError

DATASET_ID = "Sowaiba01/Deepfake"
REVISION = "d8b189507fc026b3e0c794a06c318cb13d0c8743"
BASE_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}"
METADATA_URL = f"{BASE_URL}/metadata.csv"
API_TREE_URL = (
    f"https://huggingface.co/api/datasets/{DATASET_ID}/tree/{REVISION}"
)
REQUIRED_COLUMNS = {
    "id",
    "fake_file",
    "real_file",
    "method",
    "source_identity",
    "target_face",
    "label_fake",
    "label_real",
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
EXPECTED_CLASS_IMAGE_COUNTS = {"real": 5426, "fake": 5426}
EXPECTED_CLASS_IMAGE_BYTES = {"real": 156285658, "fake": 127346012}


class SamplingError(Exception):
    """Raised when the audited dataset cannot be sampled as expected."""


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ExplainableDeepfakeResearch/0.1"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise SamplingError(f"Resource exceeds the 20 MiB limit: {url}")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise SamplingError(f"Failed to fetch {url}: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 3:
                raise SamplingError(f"Failed to fetch {url}: {exc}") from exc
        time.sleep(2**attempt)
    raise SamplingError(f"Failed to fetch {url} after retries.")


def fetch_json(url: str) -> tuple[object, str | None]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ExplainableDeepfakeResearch/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response), response.headers.get("Link")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise SamplingError(f"Failed to read dataset file listing {url}: {exc}") from exc


def read_metadata(data: bytes) -> list[dict[str, str]]:
    try:
        text = data.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise SamplingError(
                f"Metadata schema mismatch; expected columns: "
                f"{', '.join(sorted(REQUIRED_COLUMNS))}"
            )
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise SamplingError(f"Could not parse dataset metadata: {exc}") from exc

    if not rows:
        raise SamplingError("Dataset metadata contains no pair records.")

    seen_ids: set[str] = set()
    for row in rows:
        row_id = row["id"]
        if not row_id or row_id in seen_ids:
            raise SamplingError(f"Missing or duplicate pair id: {row_id!r}")
        seen_ids.add(row_id)
        if row["label_fake"] != "1" or row["label_real"] != "0":
            raise SamplingError(
                f"Unexpected label mapping for pair {row_id}: "
                f"fake={row['label_fake']!r}, real={row['label_real']!r}"
            )
        for field in ("fake_file", "real_file"):
            path = PurePosixPath(row[field])
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.suffix.lower() not in {".jpg", ".jpeg"}
            ):
                raise SamplingError(f"Unsafe or unsupported {field}: {row[field]!r}")
    return rows


def choose_pairs(rows: list[dict[str, str]], count: int, seed: int) -> list[dict[str, str]]:
    if count < 1:
        raise SamplingError("Pair count must be at least one.")
    if count > len(rows):
        raise SamplingError(
            f"Requested {count} pairs but metadata contains only {len(rows)}."
        )
    return random.Random(seed).sample(rows, count)


def list_class_images(class_name: str) -> list[dict[str, object]]:
    next_url = (
        f"{API_TREE_URL}/{class_name}"
        "?recursive=true&expand=true&limit=100"
    )
    files: list[dict[str, object]] = []
    seen_paths: set[str] = set()
    while next_url:
        payload, link_header = fetch_json(next_url)
        if not isinstance(payload, list):
            raise SamplingError(f"Unexpected repository listing for {class_name}.")
        for item in payload:
            if not isinstance(item, dict):
                raise SamplingError(f"Malformed repository listing for {class_name}.")
            path = item.get("path")
            if (
                item.get("type") != "file"
                or not isinstance(path, str)
                or PurePosixPath(path).suffix.lower() not in {".jpg", ".jpeg"}
            ):
                continue
            pure_path = PurePosixPath(path)
            if pure_path.is_absolute() or ".." in pure_path.parts:
                raise SamplingError(f"Unsafe repository path: {path!r}")
            if pure_path.parts[0] != class_name or path in seen_paths:
                raise SamplingError(f"Unexpected or duplicate repository path: {path}")
            size = item.get("size")
            lfs = item.get("lfs")
            digest = lfs.get("oid") if isinstance(lfs, dict) else None
            if (
                not isinstance(size, int)
                or size < 1
                or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            ):
                raise SamplingError(f"Missing size or SHA-256 metadata for {path}")
            seen_paths.add(path)
            files.append({"path": path, "size": size, "sha256": digest})
        match = re.search(r'<([^>]+)>\s*;\s*rel="next"', link_header or "")
        next_url = urllib.parse.urljoin(next_url, match.group(1)) if match else ""

    files.sort(key=lambda item: str(item["path"]))
    expected_count = EXPECTED_CLASS_IMAGE_COUNTS[class_name]
    expected_bytes = EXPECTED_CLASS_IMAGE_BYTES[class_name]
    actual_bytes = sum(int(item["size"]) for item in files)
    if len(files) != expected_count or actual_bytes != expected_bytes:
        raise SamplingError(
            f"{class_name} inventory changed: expected {expected_count} images/"
            f"{expected_bytes} bytes, found {len(files)}/{actual_bytes}."
        )
    return files


def safe_dataset_url(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise SamplingError(f"Unsafe dataset path: {relative_path!r}")
    encoded_path = urllib.parse.quote(path.as_posix(), safe="/")
    return f"{BASE_URL}/{encoded_path}"


def validate_jpeg(data: bytes, source_path: str) -> None:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                raise SamplingError(f"Expected JPEG image: {source_path}")
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise SamplingError(f"Invalid image {source_path}: {exc}") from exc


def fetch_and_validate_image(item: dict[str, object]) -> tuple[str, bytes]:
    source_path = str(item["path"])
    image_bytes = fetch_bytes(safe_dataset_url(source_path))
    if len(image_bytes) != item["size"]:
        raise SamplingError(f"Downloaded size mismatch for {source_path}")
    if hashlib.sha256(image_bytes).hexdigest() != item["sha256"]:
        raise SamplingError(f"SHA-256 mismatch for {source_path}")
    validate_jpeg(image_bytes, source_path)
    return source_path, image_bytes


def download_full_dataset(
    metadata_rows: list[dict[str, str]],
    output_dir: Path,
    seed: int,
) -> int:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise SamplingError(
            f"Output already exists; choose a new path rather than overwriting it: "
            f"{output_dir}"
        )
    metadata_by_path: dict[str, tuple[dict[str, str], str]] = {}
    for row in metadata_rows:
        metadata_by_path[row["real_file"]] = (row, "REAL")
        metadata_by_path[row["fake_file"]] = (row, "FAKE")

    all_files = list_class_images("real") + list_class_images("fake")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".deepguard-full-", dir=output_dir.parent))
    manifest_path = stage / "manifest.csv"
    manifest_fields = [
        "source_pair_id",
        "source_identity",
        "target_face",
        "method",
        "label",
        "file",
        "upstream_file",
        "revision",
        "seed",
        "paired_in_metadata",
    ]
    try:
        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
            writer.writeheader()
            with ThreadPoolExecutor(max_workers=8) as executor:
                for index, result in enumerate(
                    executor.map(fetch_and_validate_image, all_files), start=1
                ):
                    source_path, image_bytes = result
                    relative_output = Path(source_path)
                    destination = stage / relative_output
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(image_bytes)
                    row_and_label = metadata_by_path.get(source_path)
                    row, label = row_and_label if row_and_label else ({}, "")
                    writer.writerow(
                        {
                            "source_pair_id": row.get("id", ""),
                            "source_identity": row.get("source_identity", ""),
                            "target_face": row.get("target_face", ""),
                            "method": row.get("method", ""),
                            "label": label or relative_output.parent.name.upper(),
                            "file": relative_output.as_posix(),
                            "upstream_file": source_path,
                            "revision": REVISION,
                            "seed": seed,
                            "paired_in_metadata": bool(row),
                        }
                    )
                    if index % 500 == 0:
                        print(f"Downloaded and verified {index}/{len(all_files)} images.")
        stage.rename(output_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return len(all_files)


def download_sample(rows: list[dict[str, str]], output_dir: Path, seed: int) -> None:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise SamplingError(
            f"Output already exists; choose a new path rather than overwriting it: "
            f"{output_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".deepguard-sample-", dir=output_dir.parent))
    manifest_path = stage / "manifest.csv"

    try:
        manifest_fields = [
            "sample_pair_id",
            "source_pair_id",
            "source_identity",
            "target_face",
            "method",
            "label",
            "file",
            "upstream_file",
            "revision",
            "seed",
        ]
        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
            writer.writeheader()
            for sample_id, row in enumerate(rows):
                pair_name = f"pair_{sample_id:04d}"
                for label, field, class_name in (
                    ("REAL", "real_file", "real"),
                    ("FAKE", "fake_file", "fake"),
                ):
                    source_path = row[field]
                    image_bytes = fetch_bytes(safe_dataset_url(source_path))
                    validate_jpeg(image_bytes, source_path)
                    relative_output = Path(class_name) / f"{pair_name}.jpg"
                    destination = stage / relative_output
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(image_bytes)
                    writer.writerow(
                        {
                            "sample_pair_id": pair_name,
                            "source_pair_id": row["id"],
                            "source_identity": row["source_identity"],
                            "target_face": row["target_face"],
                            "method": row["method"],
                            "label": label,
                            "file": relative_output.as_posix(),
                            "upstream_file": source_path,
                            "revision": REVISION,
                            "seed": seed,
                        }
                    )

        stage.rename(output_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=int,
        default=500,
        help="Number of paired rows (each row yields one real and one fake image).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination directory; it must not already exist.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download and verify every image in both official class folders.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and validate metadata, but do not download image files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output or (
        Path(__file__).resolve().parents[2]
        / "data"
        / "raw"
        / ("deepguard-full" if args.full else "deepguard-sample")
    )
    try:
        metadata = read_metadata(fetch_bytes(METADATA_URL))
        if args.full:
            if args.dry_run:
                all_files = list_class_images("real") + list_class_images("fake")
                total_bytes = sum(int(item["size"]) for item in all_files)
                print(
                    f"Validated {len(metadata)} metadata pairs and "
                    f"{len(all_files)} images ({total_bytes:,} bytes) at "
                    f"revision {REVISION}. No image files were downloaded."
                )
                return 0
            count = download_full_dataset(metadata, output_dir, args.seed)
            print(
                f"Downloaded and verified {count} images to {output_dir.resolve()} "
                f"from {DATASET_ID}@{REVISION}."
            )
            return 0

        selected = choose_pairs(metadata, args.pairs, args.seed)
        if args.dry_run:
            print(
                f"Validated {len(metadata)} pair records at revision {REVISION}; "
                f"would download {len(selected)} real and {len(selected)} fake images "
                f"with seed {args.seed}. No image files were downloaded."
            )
            return 0
        download_sample(selected, output_dir, args.seed)
    except SamplingError as exc:
        print(f"Sampling failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Downloaded {len(selected)} real/fake pairs to {output_dir.resolve()} "
        f"from {DATASET_ID}@{REVISION}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
