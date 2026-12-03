import unittest

import torch
from torch.utils.data import TensorDataset

from training.train_model import split_dataset


class SplitDatasetTests(unittest.TestCase):
    def setUp(self):
        self.dataset = TensorDataset(torch.arange(20))

    def test_rejects_ratios_outside_open_unit_interval(self):
        for ratio in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(ratio=ratio):
                with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
                    split_dataset(self.dataset, train_ratio=ratio)

    def test_rejects_non_finite_ratios(self):
        for ratio in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(ratio=ratio):
                with self.assertRaisesRegex(ValueError, "finite value"):
                    split_dataset(self.dataset, train_ratio=ratio)

    def test_valid_ratio_preserves_all_samples(self):
        train, validation = split_dataset(self.dataset, train_ratio=0.8, seed=7)

        self.assertEqual(len(train) + len(validation), len(self.dataset))
        self.assertEqual(len(train), 16)
        self.assertEqual(len(validation), 4)


if __name__ == "__main__":
    unittest.main()
