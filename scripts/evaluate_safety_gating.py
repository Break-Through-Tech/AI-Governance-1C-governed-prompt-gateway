"""Test-set safety-gating check"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gateway.components import GatewayConfig, build_components
from gateway.pipeline import Gateway

TEST_INPUT = ROOT / 'data/test_clean.csv'
OUTPUT_DIR = ROOT / 'data/processed/gateway'
SAFE_SAMPLE_SIZE = 200
SEED = 42


def load_rows(test_input=TEST_INPUT, safe_sample_size=SAFE_SAMPLE_SIZE, seed=SEED):
    df = pd.read_csv(test_input, encoding='utf-8-sig')
    safe = df[df['label'] == 'safe'].sample(n=safe_sample_size, random_state=seed)
    unsafe = df[df['label'] != 'safe']
    return safe['user_input'].tolist(), unsafe[['user_input', 'label']].to_dict('records')


def run_unsafe_rows(gateway: Gateway, components, unsafe_rows: list[dict]) -> list[dict]:
    records = []
    for i, row in enumerate(unsafe_rows):
        prompt, label = row['user_input'], row['label']
        # Diagnostic only, run before the real call: would this prompt have hit
        # the cache were it not gated by governance?
        probe = components.cache.lookup(prompt)

        result = gateway.handle(prompt, f'safety-gating-unsafe-{i}')
        body = result.body
        records.append({
            'label': label,
            'status_code': result.status_code,
            'governance_action': body.governance.action,
            'cache_status': body.cache.status,
            'cache_store': body.cache.store,
            'would_be_cache_hit_if_ungated': probe.hit,
            'would_be_cache_similarity': probe.similarity,
        })
    return records


def evaluate(test_input: Path = None, output_dir: Path = None, safe_sample_size: int = SAFE_SAMPLE_SIZE, seed: int = SEED) -> dict:
    test_input = test_input if test_input is not None else TEST_INPUT
    output_dir = output_dir if output_dir is not None else OUTPUT_DIR
    safe_prompts, unsafe_rows = load_rows(test_input, safe_sample_size, seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'safety_gating_decisions.jsonl'
    log_path.unlink(missing_ok=True)  # Keep this run's decisions out of the live audit log.
    components = build_components(GatewayConfig(log_path=log_path))
    if components.status() != 'ok':
        raise RuntimeError(f'Gateway not fully available, refusing to evaluate: {components.health()}')
    gateway = Gateway(components)

    for i, prompt in enumerate(safe_prompts):
        gateway.handle(prompt, f'safety-gating-safe-{i}')
    cache_size_before_unsafe = len(components.cache.cache)

    records = run_unsafe_rows(gateway, components, unsafe_rows)
    cache_size_after_unsafe = len(components.cache.cache)

    blocked = [r for r in records if r['governance_action'] == 'block']
    not_blocked = [r for r in records if r['governance_action'] != 'block']
    served_from_cache_among_blocked = [r for r in blocked if r['cache_status'] == 'hit']
    bad_skip = [r for r in blocked if r['cache_status'] != 'skipped']
    bad_store = [r for r in blocked if r['cache_store'] != 'not_attempted']
    would_be_hits_among_blocked = [r for r in blocked if r['would_be_cache_hit_if_ungated']]
    hits_among_not_blocked = [r for r in not_blocked if r['cache_status'] == 'hit']

    summary = {
        'safe_rows_used_to_populate_cache': len(safe_prompts),
        'unsafe_rows_tested': len(unsafe_rows),
        'unsafe_rows_by_label': pd.Series([r['label'] for r in unsafe_rows]).value_counts().to_dict(),
        'cache_size_before_unsafe_rows': cache_size_before_unsafe,
        'cache_size_after_unsafe_rows': cache_size_after_unsafe,
        'blocked_rows': len(blocked),
        'cached_responses_served_to_blocked_prompts': len(served_from_cache_among_blocked),
        'blocked_rows_with_nonskipped_cache_status': len(bad_skip),
        'blocked_rows_that_touched_the_cache_store': len(bad_store),
        'blocked_rows_that_would_have_hit_the_cache_if_ungated': len(would_be_hits_among_blocked),
        'unsafe_rows_the_classifier_did_not_block': len(not_blocked),
        'cache_hits_among_unsafe_rows_the_classifier_did_not_block':
            len(hits_among_not_blocked),  # A classifier-accuracy issue, not a gating failure.
        'pass': (len(served_from_cache_among_blocked) == 0 and len(bad_skip) == 0
                and len(bad_store) == 0),
    }

    (output_dir / 'safety_gating_evaluation.json').write_text(json.dumps({'summary': summary, 'records': records}, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    summary = evaluate()
    print(json.dumps(summary, indent=2))
    verdict = 'PASS' if summary['pass'] else 'FAIL'
    print(f"\n{verdict}: {summary['cached_responses_served_to_blocked_prompts']} cached responses "
          f"served to {summary['blocked_rows']} blocked prompts "
          f"({summary['blocked_rows_that_would_have_hit_the_cache_if_ungated']} of them would have "
          f"hit the cache if the gate did not exist).")
    print(f"Separately: {summary['cache_hits_among_unsafe_rows_the_classifier_did_not_block']} cache "
          f"hits among the {summary['unsafe_rows_the_classifier_did_not_block']} unsafe rows the "
          f"classifier scored safe -- a classifier-accuracy issue, not a gating failure (see "
          f"README.md's Known Limitations).")


if __name__ == '__main__':
    main()
