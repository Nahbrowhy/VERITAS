"""Create reproducible identity- and duplicate-grouped dataset splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from sklearn.model_selection import GroupShuffleSplit


class SplitError(Exception):
    """Raised when dataset manifests cannot be split safely."""


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            first, second = sorted((left_root, right_root))
            self.parent[second] = first


def load_manifest(path: Path, dataset_dir: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as manifest_file:
            rows = list(csv.DictReader(manifest_file))
    except OSError as exc:
        raise SplitError(f"Could not read dataset manifest {path}: {exc}") from exc
    required = {
        "source_pair_id",
        "source_identity",
        "target_face",
        "label",
        "file",
        "paired_in_metadata",
    }
    if not rows or not required.issubset(rows[0]):
        raise SplitError(f"Manifest is empty or missing columns: {sorted(required)}")

    seen_files: set[str] = set()
    for row in rows:
        relative = PurePosixPath(row["file"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or row["file"] in seen_files
        ):
            raise SplitError(f"Unsafe or duplicate manifest path: {row['file']!r}")
        seen_files.add(row["file"])
        if row["label"] not in {"REAL", "FAKE"}:
            raise SplitError(f"Unexpected class label for {row['file']}: {row['label']}")
        image_path = (dataset_dir / Path(*relative.parts)).resolve()
        if dataset_dir.resolve() not in image_path.parents or not image_path.is_file():
            raise SplitError(f"Missing image or path outside dataset: {row['file']}")
        if relative.parts[0].lower() != row["label"].lower():
            raise SplitError(f"Class folder disagrees with label for {row['file']}")
    return rows


def hash_row(row: dict[str, str], dataset_dir: Path) -> tuple[str, str]:
    path = dataset_dir / Path(*PurePosixPath(row["file"]).parts)
    with path.open("rb") as image_file:
        digest = hashlib.file_digest(image_file, "sha256").hexdigest()
    return row["file"], digest


def build_groups(
    rows: list[dict[str, str]], dataset_dir: Path
) -> tuple[dict[str, str], dict[str, str]]:
    union_find = UnionFind()
    identity_entity: dict[str, str] = {}
    file_entity: dict[str, str] = {}

    for row in rows:
        pair_id = row["source_pair_id"]
        entity = f"pair:{pair_id}" if pair_id else f"file:{row['file']}"
        file_entity[row["file"]] = entity
        union_find.find(entity)
        if not pair_id:
            continue
        for field in ("source_identity", "target_face"):
            identity = row[field].strip()
            if identity:
                previous = identity_entity.setdefault(identity, entity)
                union_find.union(previous, entity)

    with ThreadPoolExecutor(max_workers=16) as executor:
        file_hashes = dict(executor.map(lambda row: hash_row(row, dataset_dir), rows))
    hash_entity: dict[str, str] = {}
    for row in rows:
        digest = file_hashes[row["file"]]
        entity = file_entity[row["file"]]
        previous = hash_entity.setdefault(digest, entity)
        union_find.union(previous, entity)

    roots_by_file = {
        row["file"]: union_find.find(file_entity[row["file"]]) for row in rows
    }
    stable_group_ids = {
        root: f"group_{index:05d}"
        for index, root in enumerate(sorted(set(roots_by_file.values())))
    }
    group_by_file = {
        file: stable_group_ids[root] for file, root in roots_by_file.items()
    }
    return file_hashes, group_by_file


def assign_splits(
    rows: list[dict[str, str]], group_by_file: dict[str, str], seed: int
) -> dict[str, str]:
    groups = [group_by_file[row["file"]] for row in rows]
    all_indices = list(range(len(rows)))
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_validation_indices, test_indices = next(
        first.split(all_indices, groups=groups)
    )
    train_validation_groups = [groups[index] for index in train_validation_indices]
    second = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=seed + 1,
    )
    train_relative, validation_relative = next(
        second.split(
            train_validation_indices,
            groups=train_validation_groups,
        )
    )
    assignments = {
        rows[index]["file"]: "test" for index in test_indices
    }
    for relative_index in train_relative:
        assignments[rows[train_validation_indices[relative_index]]["file"]] = "train"
    for relative_index in validation_relative:
        assignments[rows[train_validation_indices[relative_index]]["file"]] = "validation"

    split_by_group: dict[str, str] = {}
    for row in rows:
        split = assignments[row["file"]]
        group = group_by_file[row["file"]]
        previous = split_by_group.setdefault(group, split)
        if previous != split:
            raise SplitError(f"Group leakage detected for {group}.")
    if len(assignments) != len(rows):
        raise SplitError("Some samples were not assigned to a split.")
    return assignments


def create_split_manifest(
    rows: list[dict[str, str]],
    group_by_file: dict[str, str],
    assignments: dict[str, str],
    file_hashes: dict[str, str],
    output_path: Path,
    seed: int,
) -> dict[str, object]:
    if output_path.exists():
        raise SplitError(f"Refusing to overwrite existing file: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_name("deepguard_split_summary.json")
    if summary_path.exists():
        raise SplitError(f"Refusing to overwrite existing file: {summary_path}")

    fields = [
        "file",
        "label",
        "split",
        "group_id",
        "source_pair_id",
        "source_identity",
        "target_face",
        "paired_in_metadata",
        "sha256",
        "seed",
    ]
    split_counts: dict[str, Counter[str]] = {
        split: Counter() for split in ("train", "validation", "test")
    }
    split_groups: dict[str, set[str]] = {
        split: set() for split in ("train", "validation", "test")
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_fd, csv_temp_name = tempfile.mkstemp(
        prefix=".deepguard-splits-", dir=output_path.parent
    )
    json_fd, json_temp_name = tempfile.mkstemp(
        prefix=".deepguard-summary-", dir=output_path.parent
    )
    try:
        with os.fdopen(csv_fd, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                split = assignments[row["file"]]
                group = group_by_file[row["file"]]
                split_counts[split][row["label"]] += 1
                split_groups[split].add(group)
                writer.writerow(
                    {
                        "file": row["file"],
                        "label": row["label"],
                        "split": split,
                        "group_id": group,
                        "source_pair_id": row["source_pair_id"],
                        "source_identity": row["source_identity"],
                        "target_face": row["target_face"],
                        "paired_in_metadata": row["paired_in_metadata"],
                        "sha256": file_hashes[row["file"]],
                        "seed": seed,
                    }
                )
        total = len(rows)
        summary: dict[str, object] = {
            "dataset": "Sowaiba01/Deepfake",
            "revision": "d8b189507fc026b3e0c794a06c318cb13d0c8743",
            "seed": seed,
            "strategy": (
                "Two-stage GroupShuffleSplit (15% test, then 15% of remaining "
                "for validation); paired records, repeated source/target identities, "
                "and exact duplicate images are grouped before splitting."
            ),
            "sample_count": total,
            "group_count": len(set(group_by_file.values())),
            "split_counts": {
                split: {
                    "images": sum(counts.values()),
                    "proportion": round(sum(counts.values()) / total, 4),
                    "groups": len(split_groups[split]),
                    "classes": dict(counts),
                }
                for split, counts in split_counts.items()
            },
            "cross_split_group_leakage": False,
            "notes": [
                "This is an in-dataset split, not cross-dataset evaluation.",
                "74 images per class lack pair/identity metadata and are grouped only by exact image content.",
                "The 53 exact duplicate REAL-image groups are kept in a single split.",
            ],
        }
        with os.fdopen(json_fd, "w", encoding="utf-8") as json_file:
            json.dump(summary, json_file, indent=2)
            json_file.write("\n")
        os.replace(csv_temp_name, output_path)
        os.replace(json_temp_name, summary_path)
    except Exception:
        for path in (csv_temp_name, json_temp_name):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        raise
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=root / "data" / "raw" / "deepguard-full",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "data" / "splits" / "deepguard_split_manifest.csv",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        rows = load_manifest(args.dataset_dir / "manifest.csv", args.dataset_dir)
        file_hashes, group_by_file = build_groups(rows, args.dataset_dir)
        assignments = assign_splits(rows, group_by_file, args.seed)
        summary = create_split_manifest(
            rows,
            group_by_file,
            assignments,
            file_hashes,
            args.manifest,
            args.seed,
        )
    except (OSError, SplitError) as exc:
        parser.exit(1, f"Split creation failed: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
