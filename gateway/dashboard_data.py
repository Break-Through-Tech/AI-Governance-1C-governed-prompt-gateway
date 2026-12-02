"""Dashboard data: governance decisions, token savings, cost estimates, cache
status, and model recommendations -- read from committed evaluation files so
/dashboard works on a fresh clone with no retraining or script rerun.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    'classifier': ROOT / 'data/processed/classifier_v2/classifier_v2_evaluation.json',
    'fairness': ROOT / 'data/processed/eval/fairness_evaluation.json',
    'semantic_cache': ROOT / 'data/processed/semantic_cache/semantic_cache_evaluation.json',
    'paraphrase': ROOT / 'data/processed/semantic_cache/paraphrase_evaluation.json',
    'warm_start': ROOT / 'data/processed/semantic_cache/warm_start_evaluation.json',
    'workload_summary': ROOT / 'data/processed/workload/workload_compression_summary.json',
    'benchmark': ROOT / 'data/processed/gateway/benchmark_results.json',
    'safety_gating': ROOT / 'data/processed/gateway/safety_gating_evaluation.json',
    'routing': ROOT / 'data/routing/routing_summary.json',
}


def _load(name: str) -> dict | None:
    """Return the parsed file, or None if it hasn't been generated yet."""
    path = FILES[name]
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def dashboard_data() -> dict:
    """One JSON-serializable snapshot of every dashboard section. A section is
    null when its source file is missing, so the frontend can say so instead
    of showing a stale or fabricated number."""
    routing = _load('routing')
    safety = _load('safety_gating')
    workload = _load('workload_summary')
    cache = _load('semantic_cache')
    paraphrase = _load('paraphrase')
    warm_start = _load('warm_start')
    classifier = _load('classifier')
    fairness = _load('fairness')
    benchmark = _load('benchmark')

    governance = cost_by_tier = None
    if routing is not None:
        governance = {'prompts': routing['prompts'], **routing['governance']}
        cost_by_tier = routing['routing_distribution']

    safety_section = safety['summary'] if safety is not None else None

    token_savings = None
    if workload is not None:
        token_savings = {
            'aggregate_reduction_percent': workload['aggregate_reduction_percent'],
            'tokens_saved': workload['tokens_saved'],
            'eligible_requests': workload['eligible_requests'],
            'by_source': {name: values['reduction_percent']
                         for name, values in workload['by_source'].items()},
        }

    cache_section = None
    if cache is not None:
        threshold = cache['report_threshold']
        cache_section = {
            'unified_threshold': threshold,
            'unified_hit_rate': cache['streaming_simulation'][str(threshold)]['hit_rate'],
            'unified_total_rows': cache['total_rows'],
        }
    if paraphrase is not None:
        best = paraphrase['results_by_threshold']['0.85']
        cache_section = cache_section or {}
        cache_section.update(paraphrase_hit_rate=best['hit_rate'], paraphrase_sample_size=best['total'])
    if warm_start is not None:
        warm = warm_start['results_by_threshold']['0.85']
        cache_section = cache_section or {}
        cache_section.update(warm_start_hit_rate=warm['warm_start_hit_rate'],
                             warm_start_increase=warm['hit_rate_increase'])

    classifier_section = None
    if classifier is not None:
        classifier_section = {
            'macro_f1': classifier['test']['macro']['f1'],
            'success_criterion_f1': classifier['success_criterion_f1'],
            'meets_success_criterion': classifier['meets_success_criterion'],
            'per_label': classifier['test']['per_label'],
        }

    fairness_section = None
    if fairness is not None:
        fairness_section = {
            bucket: {'macro_f1_present_labels': metrics['macro_over_present_labels']['f1'],
                    'support': metrics['support']}
            for bucket, metrics in fairness['by_prompt_length']['groups'].items()
        }

    benchmark_section = None
    if benchmark is not None:
        benchmark_section = {
            'rounds': benchmark['rounds'],
            'prompts_per_round': benchmark['prompts_per_round'],
            'status_counts': benchmark['summary']['status_counts'],
            'latency_cache_miss': benchmark['summary']['total_latency_by_outcome']['cache_miss'],
        }

    return {
        'governance': governance,
        'safety_gating': safety_section,
        'token_savings': token_savings,
        'cost_by_tier': cost_by_tier,
        'cache': cache_section,
        'classifier': classifier_section,
        'fairness': fairness_section,
        'benchmark': benchmark_section,
    }
