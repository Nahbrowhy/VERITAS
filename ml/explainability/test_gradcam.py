import unittest

import numpy as np
import torch
from PIL import Image
from torch import nn

from ml.explainability.gradcam import create_explanation_panel, generate_gradcam


class ToyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.conv(images))
        return self.classifier(self.pool(features).flatten(1))


class GradCAMTests(unittest.TestCase):
    def test_gradcam_returns_normalized_input_sized_map(self) -> None:
        torch.manual_seed(3)
        model = ToyClassifier()
        result = generate_gradcam(
            model,
            torch.randn(1, 3, 32, 32),
            model.conv,
        )

        self.assertEqual(result.heatmap.shape, (32, 32))
        self.assertTrue(np.isfinite(result.heatmap).all())
        self.assertGreaterEqual(float(result.heatmap.min()), 0.0)
        self.assertLessEqual(float(result.heatmap.max()), 1.0)
        self.assertIn(result.class_index, (0, 1))

    def test_explanation_panel_contains_three_labeled_image_panels(self) -> None:
        image = Image.new("RGB", (40, 30), color=(100, 110, 120))
        panel = create_explanation_panel(image, np.ones((8, 8), dtype=np.float32))

        self.assertEqual(panel.size[0], 120)
        self.assertGreater(panel.size[1], 30)

    def test_gradcam_rejects_multiple_images(self) -> None:
        model = ToyClassifier()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            generate_gradcam(model, torch.randn(2, 3, 32, 32), model.conv)

    def test_threshold_uses_fake_class_for_exact_probability_tie(self) -> None:
        model = ToyClassifier()
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()

        result = generate_gradcam(
            model,
            torch.randn(1, 3, 32, 32),
            model.conv,
            decision_threshold=0.5,
        )

        self.assertEqual(result.class_index, 1)
        self.assertEqual(result.confidence, 0.5)


if __name__ == "__main__":
    unittest.main()
