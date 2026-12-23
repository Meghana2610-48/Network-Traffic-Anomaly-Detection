"""Small automated checks for data loading, preprocessing and traffic validation."""
import io
import unittest
import numpy as np
import pandas as pd
import nids_core as N


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = N.read_nsl("dataset/KDDTrain+.txt")
        cls.test = N.read_nsl("dataset/KDDTest+.txt")

    def test_dataset_shapes_and_columns(self):
        self.assertEqual(self.train.shape[1], 43)
        self.assertEqual(self.test.shape[1], 43)
        self.assertEqual(list(self.train.columns), N.COLS)
        self.assertFalse(self.train.isna().any().any())
        self.assertFalse(self.test.isna().any().any())

    def test_preprocessing_dimensions_and_unseen_categories(self):
        prep = N.Prep(k=20).fit(self.train)
        sample = self.test[N.FEATS].head(8).copy()
        sample.loc[sample.index[0], "service"] = "unseen_test_service"
        transformed = prep.transform(sample)
        self.assertEqual(transformed["full"].shape, (8, 41))
        self.assertEqual(transformed["pca"].shape, (8, 20))
        self.assertTrue(np.isfinite(transformed["full"]).all())

    def test_traffic_reader_rejects_bad_numeric_values(self):
        row = self.test[N.FEATS].head(1).astype(object).copy()
        row.loc[row.index[0], "duration"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            N.read_traffic(io.StringIO(row.to_csv(index=False, header=False)))

    def test_traffic_reader_accepts_valid_unlabeled_data(self):
        row = self.test[N.FEATS].head(3)
        features, labels = N.read_traffic(io.StringIO(row.to_csv(index=False, header=False)))
        self.assertEqual(features.shape, (3, 41))
        self.assertIsNone(labels)

    def test_attack_mapping_covers_training_labels(self):
        self.assertFalse(set(self.train["label"]) - set(N.ATTACK_MAP))


if __name__ == "__main__":
    unittest.main(verbosity=2)
