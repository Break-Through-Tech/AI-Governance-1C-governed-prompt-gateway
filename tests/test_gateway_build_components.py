"""Check gateway.components.build_components()'s real wiring -- the function
no other test exercised, which is how the #21 router went unwired for weeks
despite a drop-in replacement (scripts.route_model.ModelRouter) existing.
Skipped unless the real trained classifier artifacts are present, since
build_components() loads them for real (heavy: sentence-transformers, torch)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.classify_prompt import MODEL_PATH, VECTORIZER_PATH
from scripts.route_model import ModelRouter
from gateway.components import GatewayConfig, StubRouter, build_components
from gateway.pipeline import Gateway

ARTIFACTS_PRESENT = Path(MODEL_PATH).is_file() and Path(VECTORIZER_PATH).is_file()


@unittest.skipUnless(ARTIFACTS_PRESENT, 'trained classifier artifacts not present')
class BuildComponentsRouterTests(unittest.TestCase):
    def test_build_components_wires_the_real_router_not_the_stub(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / 'decisions.jsonl'
            components = build_components(GatewayConfig(log_path=log_path))
            self.addCleanup(lambda: None)  # components hold no unmanaged resources to close.

        self.assertIsInstance(components.router, ModelRouter)
        self.assertNotIsInstance(components.router, StubRouter)

    def test_a_real_request_reports_is_stub_false(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / 'decisions.jsonl'
            components = build_components(GatewayConfig(log_path=log_path))
            gateway = Gateway(components)
            body = gateway.handle('What is your refund policy?', 'req-router-check').body

        self.assertEqual(body.status, 'completed')
        self.assertFalse(body.routing.is_stub)


if __name__ == '__main__':
    unittest.main()
