import unittest

import numpy as np

from inference.predict import prepare_input_features


class PrepareInputFeaturesTests(unittest.TestCase):
    def test_accepts_four_finite_numeric_samples(self):
        trajectory = [
            [10.0, 20.0, 1.0, 0.0],
            [11.0, 20.0, 1.0, 0.0],
            [12.0, 20.0, 1.0, 0.0],
            [13.0, 20.0, 1.0, 0.0],
        ]

        prepared, origin = prepare_input_features(trajectory)

        self.assertEqual(prepared.shape, (4, 4))
        np.testing.assert_array_equal(origin, np.array([10.0, 20.0], dtype=np.float32))
        np.testing.assert_array_equal(prepared[0, :2], np.array([0.0, 0.0], dtype=np.float32))

    def test_rejects_incorrect_shape(self):
        with self.assertRaisesRegex(ValueError, "Expected trajectory shape"):
            prepare_input_features([[0.0, 1.0, 2.0, 3.0]])

    def test_rejects_non_finite_values(self):
        for invalid_value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=invalid_value):
                trajectory = np.zeros((4, 4), dtype=np.float32)
                trajectory[1, 2] = invalid_value

                with self.assertRaisesRegex(ValueError, "must all be finite"):
                    prepare_input_features(trajectory)

    def test_rejects_non_numeric_values(self):
        trajectory = [
            ["not-a-number", 20.0, 1.0, 0.0],
            [11.0, 20.0, 1.0, 0.0],
            [12.0, 20.0, 1.0, 0.0],
            [13.0, 20.0, 1.0, 0.0],
        ]

        with self.assertRaisesRegex(ValueError, "only numeric values"):
            prepare_input_features(trajectory)


if __name__ == "__main__":
    unittest.main()
