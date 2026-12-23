import unittest

import numpy as np
import pandas as pd

from stage1 import TARGET, choose_threshold, clean_dataframe, split_dataset


class Stage1Tests(unittest.TestCase):
    def test_cleaning_removes_exact_duplicates_and_handles_missing_features(self):
        frame = pd.DataFrame(
            [
                {"job_id": 1, "title": "Engineer", "description": None, TARGET: 0},
                {"job_id": 2, "title": "Remote role", "description": "Pay fee", TARGET: 1},
                {"job_id": 1, "title": "Engineer", "description": None, TARGET: 0},
            ]
        )

        cleaned, duplicate_count = clean_dataframe(frame)

        self.assertEqual(duplicate_count, 1)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.loc[0, "combined_text"], "Engineer")

    def test_splits_are_disjoint_and_keep_fake_examples(self):
        frame = pd.DataFrame(
            {
                "job_id": range(100),
                "title": [f"Job {index}" for index in range(100)],
                TARGET: [int(index % 10 == 0) for index in range(100)],
            }
        )
        cleaned, _ = clean_dataframe(frame)

        train, validation, test = split_dataset(cleaned)

        self.assertEqual((len(train), len(validation), len(test)), (70, 15, 15))
        self.assertTrue(all(split[TARGET].sum() > 0 for split in (train, validation, test)))
        self.assertEqual(len(set(train.job_id) | set(validation.job_id) | set(test.job_id)), 100)

    def test_threshold_maximizes_validation_fake_class_f1(self):
        labels = np.array([0, 1, 1, 0])
        scores = np.array([0.1, 0.6, 0.4, 0.3])

        self.assertEqual(choose_threshold(labels, scores), 0.4)


if __name__ == "__main__":
    unittest.main()
