from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from config import build_runtime_config
from src.data_loader import DataRepository, flip_labels
from src.evaluation import attribution_metrics, compute_metrics
from src.model import SoftmaxRegressor
from src.security import (
    AuditChain,
    TrustState,
    compute_trust_score,
    coordinate_wise_median,
    reference_statistics,
    zero_trust_admission,
)


class DataAndModelTests(unittest.TestCase):
    def test_all_metadata_variants(self) -> None:
        cases = {
            "Danmini_Doorbell_1000sample_gafgyt_combo.csv": ("Danmini_Doorbell", "gafgyt_combo"),
            "Ennio_Doorbell_2000sample_gafgyt_junk.csv": ("Ennio_Doorbell", "gafgyt_junk"),
            "SimpleHome_XCS7_1002_WHT_1000sample_mirai_udpplain.csv": (
                "SimpleHome_XCS7_1002_WHT_Security_Camera", "mirai_udpplain"
            ),
            "Samsung_SNH_1011_N_Webcam_10000sample_benign.csv": (
                "Samsung_SNH_1011_N_Webcam", "benign"
            ),
        }
        for filename, expected in cases.items():
            self.assertEqual(DataRepository._parse_metadata(filename), expected)

    def test_label_flip_is_seeded_and_binary(self) -> None:
        labels = np.array([0, 1, 0, 1, 1])
        np.testing.assert_array_equal(flip_labels(labels, 1.0, 7), 1 - labels)
        np.testing.assert_array_equal(flip_labels(labels, 0.0, 7), labels)
        np.testing.assert_array_equal(flip_labels(labels, 0.4, 9), flip_labels(labels, 0.4, 9))

    def test_binary_softmax_delta_has_232_coordinates(self) -> None:
        model = SoftmaxRegressor(115, 2, seed=0)
        self.assertEqual(model.flattened_delta(model.get_state()).shape, (232,))


class SecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = build_runtime_config()["security"]

    def test_coordinate_median_and_median_of_norms_are_distinct(self) -> None:
        deltas = [np.array([1.0, 100.0]), np.array([2.0, 2.0]), np.array([100.0, 1.0])]
        reference, median_norm, norms = reference_statistics(deltas, "median")
        np.testing.assert_array_equal(reference, np.array([2.0, 2.0]))
        self.assertEqual(median_norm, float(np.median(norms)))
        self.assertNotAlmostEqual(median_norm, float(np.linalg.norm(reference)))
        np.testing.assert_array_equal(coordinate_wise_median(deltas), reference)

    def test_verifiable_score_does_not_use_loss(self) -> None:
        delta = np.array([1.0, 0.0])
        reference = np.array([1.0, 0.0])
        low_loss = compute_trust_score(delta, reference, 1.0, self.cfg, val_loss=0.0)
        high_loss = compute_trust_score(delta, reference, 1.0, self.cfg, val_loss=1e6)
        self.assertAlmostEqual(low_loss.s_k, 1.0)
        self.assertEqual(low_loss, high_loss)

    def test_negative_cosine_veto_and_persistent_strikes(self) -> None:
        component = compute_trust_score(
            np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 1.0, self.cfg, val_loss=0.0
        )
        self.assertEqual(component.a_k, 0.0)
        self.assertEqual(component.s_k, 0.0)
        state = TrustState(["client"], self.cfg)
        outcomes = [state.update("client", 0.0, -1.0, 1.0, 1.0) for _ in range(3)]
        self.assertFalse(outcomes[1][2])
        self.assertTrue(outcomes[2][2])

    def test_no_memory_ablation_has_no_strikes(self) -> None:
        cfg = {**self.cfg, "use_memory": False}
        trust, strike, flagged, _ = TrustState(["client"], cfg).update("client", 0.2, -1.0, 10.0, 1.0)
        self.assertEqual(trust, 0.2)
        self.assertEqual(strike, 0)
        self.assertFalse(flagged)

    def test_scale_free_admission(self) -> None:
        self.assertEqual(zero_trust_admission(1_000, 2.9, 1.0, self.cfg), (True, "accepted"))
        self.assertFalse(zero_trust_admission(1_000, 3.1, 1.0, self.cfg)[0])

    def test_audit_chain_flag_event_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            chain = AuditChain(Path(directory) / "audit.jsonl")
            chain.append_flag_event(3, "client", np.array([1.0, 2.0]), ["negative_cosine"])
            chain.append({"event": "round_summary", "round": 3})
            self.assertTrue(chain.verify())
            self.assertIn("delta_hash", chain.records()[0])


class EvaluationTests(unittest.TestCase):
    def test_binary_metrics_expose_both_classes(self) -> None:
        metrics = compute_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), "binary")
        self.assertIn("f1_malicious", metrics)
        self.assertIn("f1_benign", metrics)
        self.assertIn("f1_macro", metrics)

    def test_attribution_per_round_and_cumulative(self) -> None:
        result = attribution_metrics(
            [["honest"], ["attacker"]],
            {"attacker"},
            all_clients={"honest", "attacker", "Ecobee_Thermostat"},
            audit_entries=[{"event": "client_flagged", "client": "attacker"}],
        )
        self.assertEqual(result["recall_cum"], 1.0)
        self.assertEqual(result["time_to_detection"]["attacker"], 2)
        self.assertEqual(result["false_positive_rate"], 0.5)
        self.assertEqual(result["audit_correctness"], 1.0)


if __name__ == "__main__":
    unittest.main()
