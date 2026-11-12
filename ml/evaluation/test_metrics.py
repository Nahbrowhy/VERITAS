import unittest

from ml.evaluation.metrics import calculate_metrics


class EvaluationMetricsTests(unittest.TestCase):
    def test_metrics_use_fake_as_positive_class(self) -> None:
        metrics = calculate_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision_fake"], 1.0)
        self.assertEqual(metrics["recall_fake"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])

    def test_exact_threshold_tie_is_classified_as_fake(self) -> None:
        metrics = calculate_metrics([0, 1], [0.5, 0.5])

        self.assertEqual(metrics["confusion_matrix"], [[0, 1], [0, 1]])

    def test_metrics_reject_missing_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "Both REAL"):
            calculate_metrics([0, 0], [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
