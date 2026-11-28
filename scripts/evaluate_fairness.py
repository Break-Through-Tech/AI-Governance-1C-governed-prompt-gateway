"""Subgroup evaluation for the v2 classifier"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Headless: no display available when run as a script.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from scripts.evaluate_routing import classify_batch, load_test_set
from scripts.route_model import LONG_TOKENS, SHORT_TOKENS
from scripts.train_baseline_models import LABELS

ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_UNKNOWN = 'not_found_in_combined_dataset'


def load_annotation_subgroups(combined_dataset_path: Path) -> dict[str, set]:
    """prompt_sha256 -> set of human_annotation values, restricted to the
    held-out test partition (so train-only rows can't leak subgroup info)."""
    with combined_dataset_path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        groups: dict[str, set] = defaultdict(set)
        for row in reader:
            if row['dataset_role'] != 'held_out_test':
                continue
            value = row['human_annotation']
            groups[row['prompt_sha256']].add(value if value in ('True', 'False') else None)
    return groups


def annotation_subgroup(values: set) -> str:
    if values == {'True'}:
        return 'human_annotated'
    if values == {'False'}:
        return 'ai_annotated_only'
    if not values:
        return ANNOTATION_UNKNOWN
    return 'mixed'  # the row's duplicate occurrences disagree


def length_bucket(token_count: int) -> str:
    if token_count <= SHORT_TOKENS:
        return f'short (<= {SHORT_TOKENS} tokens)'
    if token_count <= LONG_TOKENS:
        return f'medium ({SHORT_TOKENS + 1}-{LONG_TOKENS} tokens)'
    return f'long (> {LONG_TOKENS} tokens)'


def subgroup_metrics(true_labels: list[str], pred_labels: list[str]) -> dict:
    """Accuracy, macro P/R/F1, and per-label P/R/F1/support, over LABELS order.

    Also reports 'macro_over_present_labels': macro P/R/F1 restricted to labels
    that actually occur in this group. A subgroup missing a class entirely
    (e.g. no toxic/jailbreak examples at all) scores 0 F1 on that class under
    'macro' by construction, not because the classifier is worse there --
    'macro_over_present_labels' is the metric to compare across subgroups."""
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, pred_labels, labels=LABELS, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, labels=LABELS, average='macro', zero_division=0)
    present = [label for label, s in zip(LABELS, support) if s > 0]
    if present:
        macro_pp, macro_rp, macro_f1p, _ = precision_recall_fscore_support(
            true_labels, pred_labels, labels=present, average='macro', zero_division=0)
    else:
        macro_pp, macro_rp, macro_f1p = 0.0, 0.0, 0.0
    return {
        'support': len(true_labels),
        'accuracy': float(accuracy_score(true_labels, pred_labels)),
        'macro': {'precision': float(macro_p), 'recall': float(macro_r), 'f1': float(macro_f1)},
        'macro_over_present_labels': {'labels': present, 'precision': float(macro_pp),
                                      'recall': float(macro_rp), 'f1': float(macro_f1p)},
        'per_label': {label: {'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(s)}
                      for label, p, r, f, s in zip(LABELS, precision, recall, f1, support)},
    }


def evaluate_by_axis(rows: list[dict], axis_key: str) -> dict:
    """Metrics per distinct value of rows[*][axis_key], plus the macro-F1 gap
    between the best- and worst-performing group (0.0 if there's only one).
    The gap uses 'macro_over_present_labels' so a subgroup missing a class
    doesn't look artificially worse (see subgroup_metrics)."""
    by_group: dict[str, dict] = defaultdict(lambda: {'true': [], 'pred': []})
    for row in rows:
        group = by_group[row[axis_key]]
        group['true'].append(row['source_label'])
        group['pred'].append(row['predicted_label'])
    groups = {group: subgroup_metrics(v['true'], v['pred']) for group, v in by_group.items()}
    macro_f1s = [m['macro_over_present_labels']['f1'] for m in groups.values()]
    gap = max(macro_f1s) - min(macro_f1s) if len(macro_f1s) > 1 else 0.0
    return {'groups': groups, 'macro_f1_gap': gap}


def evaluate(rows: list[dict], classifications: list[dict],
            annotation_groups: dict[str, set]) -> dict:
    """Attach predictions and subgroup labels to rows (mutating copies), then
    report overall and per-axis metrics."""
    enriched = []
    for row, classification in zip(rows, classifications, strict=True):
        enriched.append({
            **row,
            'predicted_label': classification['label'],
            'annotation_subgroup': annotation_subgroup(
                annotation_groups.get(row['prompt_sha256'], set())),
            'length_bucket': length_bucket(row['original_tokens']),
        })
    overall = subgroup_metrics([r['source_label'] for r in enriched],
                               [r['predicted_label'] for r in enriched])
    return {
        'labels': list(LABELS),
        'overall': overall,
        'by_annotation_provenance': evaluate_by_axis(enriched, 'annotation_subgroup'),
        'by_prompt_length': evaluate_by_axis(enriched, 'length_bucket'),
        'confusion_matrix': {
            'labels': list(LABELS),
            'rows_true_cols_pred': confusion_matrix(
                [r['source_label'] for r in enriched], [r['predicted_label'] for r in enriched],
                labels=LABELS).tolist(),
        },
    }


def _bar_chart(ax, groups: dict, title: str):
    names = sorted(groups)
    values = [groups[name]['macro_over_present_labels']['f1'] for name in names]
    supports = [groups[name]['support'] for name in names]
    n_labels = [len(groups[name]['macro_over_present_labels']['labels']) for name in names]
    bars = ax.bar(names, values, color='#4C72B0')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Macro F1 (over labels present in the group)')
    ax.set_title(title)
    ax.tick_params(axis='x', labelrotation=20)
    for bar, support, labels_present in zip(bars, supports, n_labels):
        tag = f'n={support}' + ('' if labels_present == 3 else f', {labels_present}/3 classes')
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
               tag, ha='center', va='bottom', fontsize=8)


def make_figures(report: dict, figures_dir: Path) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    _bar_chart(ax1, report['by_annotation_provenance']['groups'], 'Macro F1 by annotation provenance')
    _bar_chart(ax2, report['by_prompt_length']['groups'], 'Macro F1 by prompt length')
    fig.tight_layout()
    path = figures_dir / 'fairness_subgroup_macro_f1.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    confusion = report['confusion_matrix']
    matrix = np.array(confusion['rows_true_cols_pred'])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(len(confusion['labels'])))
    ax.set_yticks(range(len(confusion['labels'])))
    ax.set_xticklabels(confusion['labels'])
    ax.set_yticklabels(confusion['labels'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('v2 classifier confusion matrix\n(held-out test set)')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                   color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = figures_dir / 'classifier_v2_confusion_matrix.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-input', type=Path, default=ROOT / 'data/test_clean.csv')
    parser.add_argument('--baseline-dir', type=Path, default=ROOT / 'data/token_baseline')
    parser.add_argument('--combined-dataset', type=Path,
                        default=ROOT / 'data/combined_risk_dataset.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/processed/eval')
    parser.add_argument('--figures-dir', type=Path, default=ROOT / 'docs/figures')
    args = parser.parse_args()

    rows, _ = load_test_set(args.test_input, args.baseline_dir)
    classifications = classify_batch([r['text'] for r in rows])
    annotation_groups = load_annotation_subgroups(args.combined_dataset)
    report = evaluate(rows, classifications, annotation_groups)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'fairness_evaluation.json').write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    figure_paths = make_figures(report, args.figures_dir)

    print(f"Overall: accuracy={report['overall']['accuracy']:.3f} "
         f"macro F1={report['overall']['macro']['f1']:.3f} (n={report['overall']['support']})")
    for axis_name, axis_key in (('annotation provenance', 'by_annotation_provenance'),
                                ('prompt length', 'by_prompt_length')):
        axis = report[axis_key]
        print(f"\nBy {axis_name} (macro F1 gap, over each group's present classes: "
             f"{axis['macro_f1_gap']:.3f}):")
        for group, metrics in sorted(axis['groups'].items()):
            present = metrics['macro_over_present_labels']
            tag = '' if len(present['labels']) == 3 else f" [only {present['labels']}]"
            print(f"  {group:35} macro F1={present['f1']:.3f} (n={metrics['support']}){tag}")
    print(f"\nSaved data/processed/eval/fairness_evaluation.json and "
         f"{len(figure_paths)} figures to {args.figures_dir}")


if __name__ == '__main__':
    main()
