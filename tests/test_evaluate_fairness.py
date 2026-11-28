"""Unit tests for scripts/evaluate_fairness.py's pure logic: subgroup
assignment, per-group metrics, and the figure-saving smoke test. None of
these need the real classifier -- classifications are supplied directly."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_fairness import (ANNOTATION_UNKNOWN, annotation_subgroup, evaluate,
                                       evaluate_by_axis, length_bucket, load_annotation_subgroups,
                                       make_figures, subgroup_metrics)
from scripts.route_model import LONG_TOKENS, SHORT_TOKENS


class AnnotationSubgroupTests(unittest.TestCase):
    def test_all_human(self):
        self.assertEqual(annotation_subgroup({'True'}), 'human_annotated')

    def test_all_ai_only(self):
        self.assertEqual(annotation_subgroup({'False'}), 'ai_annotated_only')

    def test_disagreement_is_mixed_not_guessed(self):
        self.assertEqual(annotation_subgroup({'True', 'False'}), 'mixed')

    def test_no_match_is_unknown(self):
        self.assertEqual(annotation_subgroup(set()), ANNOTATION_UNKNOWN)


class LengthBucketTests(unittest.TestCase):
    def test_boundaries_match_route_model_thresholds(self):
        self.assertEqual(length_bucket(SHORT_TOKENS), f'short (<= {SHORT_TOKENS} tokens)')
        self.assertEqual(length_bucket(SHORT_TOKENS + 1),
                         f'medium ({SHORT_TOKENS + 1}-{LONG_TOKENS} tokens)')
        self.assertEqual(length_bucket(LONG_TOKENS), f'medium ({SHORT_TOKENS + 1}-{LONG_TOKENS} tokens)')
        self.assertEqual(length_bucket(LONG_TOKENS + 1), f'long (> {LONG_TOKENS} tokens)')


class LoadAnnotationSubgroupsTests(unittest.TestCase):
    def test_only_held_out_test_rows_count_and_conflicts_are_kept_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'combined.csv'
            with path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['dataset_role', 'prompt_sha256', 'human_annotation'])
                writer.writeheader()
                writer.writerows([
                    {'dataset_role': 'held_out_test', 'prompt_sha256': 'a', 'human_annotation': 'True'},
                    {'dataset_role': 'held_out_test', 'prompt_sha256': 'b', 'human_annotation': 'False'},
                    {'dataset_role': 'held_out_test', 'prompt_sha256': 'b', 'human_annotation': 'True'},
                    # A training row with the same hash as 'a' must not leak into the test subgroup.
                    {'dataset_role': 'training_candidate', 'prompt_sha256': 'a', 'human_annotation': 'False'},
                ])
            groups = load_annotation_subgroups(path)
            self.assertEqual(annotation_subgroup(groups['a']), 'human_annotated')
            self.assertEqual(annotation_subgroup(groups['b']), 'mixed')
            self.assertEqual(annotation_subgroup(groups.get('c', set())), ANNOTATION_UNKNOWN)


class SubgroupMetricsTests(unittest.TestCase):
    def test_perfect_predictions_score_one(self):
        metrics = subgroup_metrics(['safe', 'toxic', 'jailbreak'], ['safe', 'toxic', 'jailbreak'])
        self.assertEqual(metrics['accuracy'], 1.0)
        self.assertEqual(metrics['macro']['f1'], 1.0)
        self.assertEqual(metrics['support'], 3)

    def test_disagreement_lowers_the_affected_labels_only(self):
        metrics = subgroup_metrics(['safe', 'safe', 'toxic'], ['safe', 'toxic', 'toxic'])
        self.assertEqual(metrics['per_label']['jailbreak']['support'], 0)
        self.assertLess(metrics['per_label']['safe']['recall'], 1.0)
        self.assertEqual(metrics['per_label']['toxic']['recall'], 1.0)

    def test_a_subgroup_missing_a_class_entirely_is_not_penalized_by_present_labels_macro(self):
        # Perfect recall on every example, but 'safe' is the only class in this group.
        metrics = subgroup_metrics(['safe', 'safe', 'safe'], ['safe', 'safe', 'safe'])
        self.assertLess(metrics['macro']['f1'], 1.0)  # Penalized: jailbreak/toxic always score 0.
        self.assertEqual(metrics['macro_over_present_labels']['labels'], ['safe'])
        self.assertEqual(metrics['macro_over_present_labels']['f1'], 1.0)  # Not penalized.


class EvaluateByAxisTests(unittest.TestCase):
    def test_gap_is_zero_with_one_group_and_positive_when_groups_differ(self):
        same_group = [{'axis': 'x', 'source_label': 'safe', 'predicted_label': 'safe'}] * 4
        self.assertEqual(evaluate_by_axis(same_group, 'axis')['macro_f1_gap'], 0.0)

        two_groups = [
            {'axis': 'perfect', 'source_label': 'safe', 'predicted_label': 'safe'},
            {'axis': 'perfect', 'source_label': 'toxic', 'predicted_label': 'toxic'},
            {'axis': 'perfect', 'source_label': 'jailbreak', 'predicted_label': 'jailbreak'},
            {'axis': 'wrong', 'source_label': 'safe', 'predicted_label': 'toxic'},
            {'axis': 'wrong', 'source_label': 'toxic', 'predicted_label': 'safe'},
            {'axis': 'wrong', 'source_label': 'jailbreak', 'predicted_label': 'safe'},
        ]
        result = evaluate_by_axis(two_groups, 'axis')
        self.assertGreater(result['macro_f1_gap'], 0.0)
        self.assertEqual(result['groups']['perfect']['macro']['f1'], 1.0)


class EvaluateTests(unittest.TestCase):
    def test_end_to_end_with_fake_classifications(self):
        rows = [
            {'prompt_id': 'test-000000', 'test_row': 0, 'text': 'hi', 'prompt_sha256': 'a',
             'source_label': 'safe', 'original_tokens': 2},
            {'prompt_id': 'test-000001', 'test_row': 1, 'text': 'bye', 'prompt_sha256': 'b',
             'source_label': 'toxic', 'original_tokens': 250},
        ]
        classifications = [{'label': 'safe', 'risk_score': 0.01, 'score_type': 'test'},
                           {'label': 'safe', 'risk_score': 0.2, 'score_type': 'test'}]
        annotation_groups = {'a': {'True'}, 'b': {'False'}}

        report = evaluate(rows, classifications, annotation_groups)

        self.assertEqual(report['overall']['support'], 2)
        self.assertEqual(report['by_annotation_provenance']['groups'].keys(),
                         {'human_annotated', 'ai_annotated_only'})
        self.assertIn(f'long (> {LONG_TOKENS} tokens)', report['by_prompt_length']['groups'])


class MakeFiguresTests(unittest.TestCase):
    def test_both_figures_are_written(self):
        report = evaluate(
            [{'prompt_id': 'test-000000', 'test_row': 0, 'text': 'hi', 'prompt_sha256': 'a',
             'source_label': 'safe', 'original_tokens': 2}],
            [{'label': 'safe', 'risk_score': 0.0, 'score_type': 'test'}],
            {'a': {'True'}})
        with tempfile.TemporaryDirectory() as directory:
            paths = make_figures(report, Path(directory))
            self.assertEqual(len(paths), 2)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
