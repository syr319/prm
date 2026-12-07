import unittest

from distill.release_data import first_error_records, refine_records


class ReleaseDataTests(unittest.TestCase):
    def test_adjacent_targets_preserve_routing_scores_and_boundaries(self):
        records = [
            {"conv_idx": 1, "step_index": 1, "total_steps": 2, "soft_score": 0.2},
            {"conv_idx": 2, "step_index": 0, "total_steps": 1, "soft_score": 0.9},
            {"conv_idx": 1, "step_index": 0, "total_steps": 2, "soft_score": 0.8},
        ]
        refined = refine_records(records, "adjacent")
        self.assertEqual([record["kl_target"] for record in refined], [0.2, 0.9, 0.2])
        self.assertEqual([record["soft_score"] for record in refined], [0.2, 0.9, 0.8])
        self.assertNotIn("kl_target", records[0])

    def test_refinement_rejects_missing_successor(self):
        records = [{"conv_idx": 1, "step_index": 0, "total_steps": 2, "soft_score": 0.7}]
        with self.assertRaisesRegex(ValueError, "Missing successor"):
            refine_records(records, "adjacent")

    def test_mc_only_penalizes_nonterminal_steps(self):
        records = [
            {"conv_idx": 1, "step_index": 0, "total_steps": 2,
             "soft_score": 0.8, "progress_ratio": 0.5},
            {"conv_idx": 1, "step_index": 1, "total_steps": 2, "soft_score": 0.9},
        ]
        refined = refine_records(records, "mc")
        self.assertEqual([record["kl_target"] for record in refined], [0.4, 0.9])

    def test_reward_labels_end_at_first_error(self):
        rows = [{"problem": "q", "steps": ["first", "error", "unknown"], "label": 1}]
        self.assertEqual(
            [(row["context"], row["current_step"], row["hard_label"])
             for row in first_error_records(rows)],
            [("", "first", 1), ("first", "error", 0)],
        )


if __name__ == "__main__":
    unittest.main()
