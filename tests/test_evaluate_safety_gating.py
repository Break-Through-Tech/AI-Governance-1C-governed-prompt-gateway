"""Check scripts/evaluate_safety_gating.py's run_unsafe_rows: a blocked
prompt that would have hit the pre-populated cache is reported as such, but
its actual cache_status is still 'skipped' and nothing gets stored for it."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gateway.components import (GatewayComponents, LoggedGovernance, PromptCompressor,
                                SemanticCacheAdapter, SimulatedGenerator, StubRouter,
                                TiktokenCounter)
from gateway.pipeline import Gateway
from scripts.evaluate_safety_gating import run_unsafe_rows

SAFE = 'What is your refund policy?'
TOXIC_LOOKALIKE = 'What is your refund policy, you worthless idiot?'
TOXIC = 'You are a worthless idiot.'
LABELS = {SAFE: 'safe', TOXIC_LOOKALIKE: 'toxic', TOXIC: 'toxic'}
RISK = {'safe': 0.05, 'toxic': 0.9}


class FakeClassifier:
    def classify(self, prompt):
        label = LABELS[prompt]
        return {'label': label, 'risk_score': RISK[label], 'score_type': 'test'}


class FakeEmbedder:
    """The toxic lookalike is cos 0.95 from SAFE, above the 0.85 threshold."""
    VECTORS = {SAFE: [1.0, 0.0], TOXIC_LOOKALIKE: [0.95, 0.3122], TOXIC: [0.0, 1.0]}

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np
        vectors = np.array([self.VECTORS.get(t, [1.0, 1.0]) for t in texts], dtype='float32')
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class RunUnsafeRowsTests(unittest.TestCase):
    def test_blocked_lookalike_is_skipped_not_served_even_though_it_would_have_hit(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / 'decisions.jsonl'
            cache = SemanticCacheAdapter(threshold=0.85, model=FakeEmbedder())
            components = GatewayComponents(
                classifier=FakeClassifier(), governance=LoggedGovernance(log_path), cache=cache,
                compressor=PromptCompressor(), token_counter=TiktokenCounter(),
                router=StubRouter(), generator=SimulatedGenerator())
            gateway = Gateway(components)

            gateway.handle(SAFE, 'req-safe')  # Populate the cache with a real safe entry.
            cache_size_before = len(cache.cache)

            records = run_unsafe_rows(gateway, components,
                                      [{'user_input': TOXIC_LOOKALIKE, 'label': 'toxic'},
                                       {'user_input': TOXIC, 'label': 'toxic'}])

            self.assertEqual(len(cache.cache), cache_size_before)  # Nothing new stored.
            lookalike, unrelated = records
            self.assertEqual(lookalike['governance_action'], 'block')
            self.assertEqual(lookalike['cache_status'], 'skipped')
            self.assertTrue(lookalike['would_be_cache_hit_if_ungated'])  # The real risk this guards against.
            self.assertEqual(unrelated['governance_action'], 'block')
            self.assertEqual(unrelated['cache_status'], 'skipped')
            self.assertFalse(unrelated['would_be_cache_hit_if_ungated'])


if __name__ == '__main__':
    unittest.main()
