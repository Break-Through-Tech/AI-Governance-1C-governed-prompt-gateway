"""Unit tests for gateway/dashboard_data.py: correct aggregation from each
source file, and graceful None sections when a file is missing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gateway.dashboard_data import FILES, dashboard_data


def _write(directory: Path, name: str, content: dict) -> Path:
    path = directory / f'{name}.json'
    path.write_text(json.dumps(content), encoding='utf-8')
    return path


class DashboardDataTests(unittest.TestCase):
    def test_all_sections_none_when_no_files_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_files = {name: Path(directory) / f'{name}-missing.json' for name in FILES}
            with patch.dict('gateway.dashboard_data.FILES', missing_files):
                data = dashboard_data()
        self.assertEqual(data, {key: None for key in
                                ('governance', 'safety_gating', 'token_savings', 'cost_by_tier',
                                 'cache', 'classifier', 'fairness', 'benchmark')})

    def test_governance_and_cost_by_tier_come_from_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(Path(directory), 'routing', {
                'prompts': 100, 'governance': {'passed': 90, 'blocked': 10},
                'routing_distribution': {'small': {'prompts': 90, 'percent_of_passed': 100.0,
                                                   'routed_tokens': 500, 'estimated_cost_usd': '0.0001'}},
            })
            with patch.dict('gateway.dashboard_data.FILES', {'routing': path}):
                data = dashboard_data()
        self.assertEqual(data['governance'], {'prompts': 100, 'passed': 90, 'blocked': 10})
        self.assertEqual(data['cost_by_tier']['small']['prompts'], 90)

    def test_cache_section_combines_all_three_cache_files(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            semantic = _write(d, 'semantic_cache', {
                'report_threshold': 0.85, 'total_rows': 9965,
                'streaming_simulation': {'0.85': {'hit_rate': 0.0955}},
            })
            paraphrase = _write(d, 'paraphrase', {
                'results_by_threshold': {'0.85': {'hit_rate': 0.57, 'total': 100}},
            })
            warm_start = _write(d, 'warm_start', {
                'results_by_threshold': {'0.85': {'warm_start_hit_rate': 0.123, 'hit_rate_increase': 0.058}},
            })
            with patch.dict('gateway.dashboard_data.FILES', {
                'semantic_cache': semantic, 'paraphrase': paraphrase, 'warm_start': warm_start}):
                data = dashboard_data()
        self.assertAlmostEqual(data['cache']['unified_hit_rate'], 0.0955)
        self.assertAlmostEqual(data['cache']['paraphrase_hit_rate'], 0.57)
        self.assertAlmostEqual(data['cache']['warm_start_hit_rate'], 0.123)

    def test_cache_section_is_none_when_no_cache_file_exists_even_if_others_do(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            missing = d / 'semantic_cache-missing.json'
            paraphrase = _write(d, 'paraphrase', {
                'results_by_threshold': {'0.85': {'hit_rate': 0.57, 'total': 100}},
            })
            with patch.dict('gateway.dashboard_data.FILES', {
                'semantic_cache': missing, 'paraphrase': paraphrase,
                'warm_start': d / 'warm_start-missing.json'}):
                data = dashboard_data()
        self.assertIn('paraphrase_hit_rate', data['cache'])
        self.assertNotIn('unified_hit_rate', data['cache'])

    def test_classifier_and_fairness_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            classifier = _write(d, 'classifier', {
                'test': {'macro': {'f1': 0.78}, 'per_label': {'safe': {'f1': 0.98}}},
                'success_criterion_f1': 0.8, 'meets_success_criterion': False,
            })
            fairness = _write(d, 'fairness', {
                'by_prompt_length': {'groups': {
                    'short': {'macro_over_present_labels': {'f1': 0.701}, 'support': 3725}}},
            })
            with patch.dict('gateway.dashboard_data.FILES', {'classifier': classifier, 'fairness': fairness}):
                data = dashboard_data()
        self.assertFalse(data['classifier']['meets_success_criterion'])
        self.assertAlmostEqual(data['fairness']['short']['macro_f1_present_labels'], 0.701)

    def test_benchmark_section(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(Path(directory), 'benchmark', {
                'rounds': 20, 'prompts_per_round': 16,
                'summary': {'status_counts': {'blocked': 40, 'cache_hit': 80, 'cache_miss': 200, 'error': 0},
                           'total_latency_by_outcome': {'cache_miss': {'p50_ms': 12.6, 'p95_ms': 19.2}}},
            })
            with patch.dict('gateway.dashboard_data.FILES', {'benchmark': path}):
                data = dashboard_data()
        self.assertEqual(data['benchmark']['status_counts']['blocked'], 40)
        self.assertAlmostEqual(data['benchmark']['latency_cache_miss']['p50_ms'], 12.6)


if __name__ == '__main__':
    unittest.main()
