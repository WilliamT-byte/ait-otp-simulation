from unittest import TestCase

from experiments.plot_results import group_metrics, summarize_groups


class PlotResultsTests(TestCase):
    def test_summary_reports_ranges_and_counts_only_detected_latencies(self):
        common = {"scenario": "spread_out", "defense": "ml"}
        groups = group_metrics([
            dict(common, seed="300", recall="0.25", false_positive_rate="0.02",
                 first_detection_seconds="0"),
            dict(common, seed="400", recall="0.75", false_positive_rate="0.04",
                 first_detection_seconds="10"),
            dict(common, seed="500", recall="0", false_positive_rate="N/A",
                 first_detection_seconds="N/A"),
        ])
        result, = summarize_groups(groups)

        self.assertEqual(result["seeds"], 3)
        self.assertEqual(result["seeds_with_detection"], 2)
        self.assertAlmostEqual(result["recall_mean"], 1 / 3)
        self.assertEqual(result["recall_range_min"], 0)
        self.assertEqual(result["recall_range_max"], 0.75)
        self.assertEqual(result["false_positive_rate_mean"], 0.03)
        self.assertEqual(result["first_detection_seconds_mean"], 5)
        self.assertEqual(result["first_detection_seconds_range_min"], 0)

    def test_grouping_rejects_a_duplicate_seed_for_a_defense_and_workload(self):
        row = {"scenario": "small", "defense": "none", "seed": "300"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            group_metrics([row, row])
