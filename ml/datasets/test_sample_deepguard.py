import csv
import hashlib
import io
import unittest
from unittest.mock import patch

from PIL import Image

from ml.datasets import sample_deepguard as sampler


def metadata_row() -> dict[str, str]:
    return {
        "id": "0",
        "fake_file": "fake/fake_00000.jpg",
        "real_file": "real/real_00000.jpg",
        "method": "inswapper_128",
        "source_identity": "source.jpg",
        "target_face": "target.jpg",
        "label_fake": "1",
        "label_real": "0",
    }


def jpeg_bytes() -> bytes:
    image = Image.new("RGB", (4, 4), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class DeepGuardSamplerTests(unittest.TestCase):
    def test_metadata_label_mapping_and_schema_are_validated(self) -> None:
        row = metadata_row()
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

        self.assertEqual(sampler.read_metadata(stream.getvalue().encode()), [row])

    def test_unexpected_label_mapping_is_rejected(self) -> None:
        row = metadata_row()
        row["label_real"] = "1"
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

        with self.assertRaisesRegex(sampler.SamplingError, "Unexpected label mapping"):
            sampler.read_metadata(stream.getvalue().encode())

    def test_pair_sampling_is_reproducible(self) -> None:
        rows = [metadata_row() | {"id": str(index)} for index in range(10)]

        self.assertEqual(
            sampler.choose_pairs(rows, 5, seed=42),
            sampler.choose_pairs(rows, 5, seed=42),
        )

    def test_dataset_paths_cannot_escape_repository(self) -> None:
        with self.assertRaisesRegex(sampler.SamplingError, "Unsafe dataset path"):
            sampler.safe_dataset_url("../outside.jpg")

    def test_jpeg_validation_rejects_corrupted_data(self) -> None:
        with self.assertRaisesRegex(sampler.SamplingError, "Invalid image"):
            sampler.validate_jpeg(b"not an image", "fake/broken.jpg")

    def test_downloaded_image_size_and_digest_are_verified(self) -> None:
        data = jpeg_bytes()
        item = {
            "path": "fake/fake_00000.jpg",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        with patch.object(sampler, "fetch_bytes", return_value=data):
            path, result = sampler.fetch_and_validate_image(item)
        self.assertEqual(path, item["path"])
        self.assertEqual(result, data)

    def test_digest_mismatch_is_rejected(self) -> None:
        data = jpeg_bytes()
        item = {
            "path": "fake/fake_00000.jpg",
            "size": len(data),
            "sha256": "0" * 64,
        }
        with patch.object(sampler, "fetch_bytes", return_value=data):
            with self.assertRaisesRegex(sampler.SamplingError, "SHA-256 mismatch"):
                sampler.fetch_and_validate_image(item)


if __name__ == "__main__":
    unittest.main()
