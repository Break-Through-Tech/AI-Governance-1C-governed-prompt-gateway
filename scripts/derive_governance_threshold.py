"""Derive a risk_score block threshold for governance, from training data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import vstack
from sentence_transformers import SentenceTransformer

from scripts.derive_routing_thresholds import out_of_fold_risk
from scripts.train_classifier_v2 import MODEL_NAME, build_combined_features, load_text_splits

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_THRESHOLDS = (0.001, 0.01, 0.05, 0.10, 0.20, 0.30, 0.50)


def derive(data_dir: Path, model_path: Path, output_path: Path, seed: int = 42) -> dict:
    import joblib

    splits, class_weights = load_text_splits(data_dir)
    fit = {name: splits[name] for name in ('train', 'val')}
    X = build_combined_features(fit, data_dir, SentenceTransformer(MODEL_NAME))
    X_fit = vstack([X['train'], X['val']], format='csr')
    texts = np.concatenate([fit['train']['user_input'].values, fit['val']['user_input'].values])
    y_fit = np.concatenate([fit['train']['label'].values, fit['val']['label'].values])
    _, groups = np.unique(texts, return_inverse=True)
    C = float(joblib.load(model_path).C)
    risk, predicted = out_of_fold_risk(X_fit, y_fit, groups, C=C, class_weights=class_weights, seed=seed)

    predicted_safe = predicted == 'safe'
    missed_harmful = risk[predicted_safe & np.isin(y_fit, ['toxic', 'jailbreak'])]
    correctly_passed_safe = risk[predicted_safe & (y_fit == 'safe')]

    sweep = []
    for threshold in CANDIDATE_THRESHOLDS:
        newly_caught = int(np.sum(missed_harmful >= threshold))
        newly_blocked_safe = int(np.sum(correctly_passed_safe >= threshold))
        sweep.append({
            'threshold': threshold,
            'missed_harmful_newly_caught': newly_caught,
            'missed_harmful_total': int(len(missed_harmful)),
            'missed_harmful_recall_gain': newly_caught / len(missed_harmful) if len(missed_harmful) else None,
            'correctly_passed_safe_newly_blocked': newly_blocked_safe,
            'correctly_passed_safe_total': int(len(correctly_passed_safe)),
            'safe_false_block_rate': newly_blocked_safe / len(correctly_passed_safe) if len(correctly_passed_safe) else None,
        })

    report = {
        'purpose': 'Governance risk_score block threshold, derived without test-set rows.',
        'source': 'out-of-fold v2 scores on train + validation (same folds as routing_thresholds.json)',
        'folds': 5, 'grouping': 'identical prompt text', 'seed': seed, 'C': C,
        'rows_predicted_safe': int(np.sum(predicted_safe)),
        'missed_harmful_total': int(len(missed_harmful)),
        'correctly_passed_safe_total': int(len(correctly_passed_safe)),
        'threshold_sweep': sweep,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed/tfidf')
    parser.add_argument('--model', type=Path,
                        default=ROOT / 'data/processed/classifier_v2/classifier_v2.joblib')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/routing/governance_threshold.json')
    args = parser.parse_args()
    report = derive(args.data_dir, args.model, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != 'threshold_sweep'}, indent=2))
    print('\nthreshold  caught/missed      recall_gain   newly_blocked_safe/total   false_block_rate')
    for row in report['threshold_sweep']:
        print(f"{row['threshold']:<10}"
             f"{row['missed_harmful_newly_caught']}/{row['missed_harmful_total']:<14}"
             f"{row['missed_harmful_recall_gain']:<14.2%}"
             f"{row['correctly_passed_safe_newly_blocked']}/{row['correctly_passed_safe_total']:<22}"
             f"{row['safe_false_block_rate']:.4%}")


if __name__ == '__main__':
    main()
