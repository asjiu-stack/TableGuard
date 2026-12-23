import unittest
import pandas as pd
from tableguard import generate_documents, make_features
from extended_evaluation import magnitude_variant


class EvaluationTests(unittest.TestCase):
    def test_reference_does_not_change_observations(self):
        plain = generate_documents(n_docs=12)
        reference = generate_documents(n_docs=12, include_reference=True)
        pd.testing.assert_frame_equal(plain, reference.drop(columns="reference_qty"))

    def test_features_exclude_labels_and_reference(self):
        data = generate_documents(n_docs=12, include_reference=True)
        before = make_features(data)
        changed = data.copy()
        changed["error"] = "changed"
        changed["reference_qty"] = -999
        pd.testing.assert_frame_equal(before, make_features(changed))

    def test_stress_preserves_error_types(self):
        data = generate_documents(n_docs=12)
        variant = magnitude_variant(data, 0.001)
        pd.testing.assert_series_equal(data.error, variant.error)
        pd.testing.assert_series_equal(data.qty, variant.qty)


if __name__ == "__main__":
    unittest.main()
