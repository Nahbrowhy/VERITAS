from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from ml.constants import CLASS_TO_INDEX


def build_preprocessing(
    image_size: int | tuple[int, int],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> transforms.Compose:
    size = (image_size, image_size) if isinstance(image_size, int) else image_size
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class DeepfakeImageDataset(Dataset[tuple[object, int]]):
    def __init__(
        self,
        manifest_path: Path,
        dataset_dir: Path,
        split: str,
        image_size: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        training: bool = False,
    ) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.split = split
        self.rows: list[dict[str, str]] = []
        with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
            for row in csv.DictReader(manifest_file):
                if row.get("split") != split:
                    continue
                relative = PurePosixPath(row["file"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe dataset path in split manifest: {row['file']}")
                image_path = (self.dataset_dir / Path(*relative.parts)).resolve()
                if self.dataset_dir not in image_path.parents or not image_path.is_file():
                    raise FileNotFoundError(f"Manifest image not found: {image_path}")
                if row.get("label") not in CLASS_TO_INDEX:
                    raise ValueError(f"Invalid class label for {row['file']}: {row.get('label')}")
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No images found for split {split!r} in {manifest_path}")

        if training:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(
                        brightness=0.05,
                        contrast=0.05,
                        saturation=0.05,
                        hue=0.01,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
        else:
            self.transform = build_preprocessing(image_size, mean, std)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[object, int]:
        row = self.rows[index]
        image_path = self.dataset_dir / Path(*PurePosixPath(row["file"]).parts)
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not load image {image_path}: {exc}") from exc
        return self.transform(image), CLASS_TO_INDEX[row["label"]]
