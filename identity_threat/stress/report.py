"""Human-readable, comparison-friendly stress report with explicit caveats."""


def markdown_report(report: dict) -> str:
    a = report['audit']
    lines = [
        '# Step 9 — Independent Synthetic Stress Benchmark', '',
        '> **SYNTHETIC, distribution-shifted diagnostic only. NOT independent real-world validation.**', '',
        f"Events: **{a['rows']:,}**; malicious: **{a['malicious_events']:,}** "
        f"({a['malicious_prevalence']:.2%}); users: **{a['unique_users']}**; "
        f"active UTC days: **{a['active_utc_days']}**.", '',
        '## Frozen-model comparison', '',
        'Saved Step 7/8 models and validation-selected thresholds were reused **unchanged**. '
        'No stress labels informed model fitting, alert thresholds or feature construction.', '',
        '| Model | Precision | Recall | FPR | AP | FP | FN | Benign alerts / active day |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, m in a['models'].items():
        ap = 'n/a' if m['average_precision'] is None else f"{m['average_precision']:.3f}"
        lines.append(f"| `{name}` | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['fpr']:.3f} | {ap} | {m['fp']} | {m['fn']} | "
                     f"{m['false_alerts_per_active_day']:.2f} |")
    lines += ['', '## Attack episode detection (more informative than event recall)', '',
              'An episode counts as detected if **at least one** of its malicious events alerts.', '',
              '| Model | Attack type | Episodes detected / total | Episode recall | Event recall |',
              '|---|---|---:|---:|---:|']
    for model, m in a['models'].items():
        for attack, d in m['by_attack_scenario'].items():
            lines.append(f"| `{model}` | {attack} | {d['episodes_detected']} / {d['episodes']} | "
                         f"{d['episode_recall']:.3f} | {d['event_recall']:.3f} |")
    lines += ['', '## Benign lookalikes and false alerts', '',
              '| Model | Benign activity | Benign events | False alerts | False-alert rate |',
              '|---|---|---:|---:|---:|']
    for model, m in a['models'].items():
        for pattern, d in m['by_benign_pattern'].items():
            lines.append(f"| `{model}` | {pattern} | {d['events']} | {d['false_alerts']} | "
                         f"{d['false_alert_rate']:.3f} |")
    lines += ['', '## Provenance and validity', '',
              f"- Generator seed: **{report['config']['seed']}**; model hashes and frozen cutoffs "
              'are recorded in `stress_metrics.json`.',
              '- Stress event IDs and users are separate from original training and test identities.',
              '- Features were recomputed from **new raw event sequences**, not perturbed model input rows.',
              '- Stress labels were joined **after** model scoring for offline metric computation.',
              '- Only the saved model registries and feature schema were read from Steps 7/8; the original test dataset was not loaded.',
              '- Scores are uncalibrated; they are not probabilities of a real incident.',
              '- Some attack intent cannot be inferred from these event fields alone. Misses are informative.',
              '- Synthetic realism and injected scenarios are limited; this is NOT a deployment performance claim.',
              '- A stress benchmark repeatedly used to tune models ceases to be an independent holdout.',
              '- Event labels within an episode are correlated. Interpret episode recall, not just row-level recall.',
              '', '## What to do with weaknesses', '',
              'Investigate missed episodes and noisy benign patterns; consider better data, realistic log features, '
              'account baselines, stronger separation of intent and observation, and external datasets. '
              'Do **not** retune thresholds on the same stress set and then report these numbers as unbiased.',
              '', '## Files', '',
              '- `data/stress/auth_events.csv`: new synthetic events',
              '- `data/stress/ground_truth.csv`: labels/attack episode IDs, separate from features',
              '- `data/stress/identity_features.csv`: feature-only output',
              '- `artifacts/stress/stress_predictions.csv`: event-level audit (with offline labels)',
              '- `artifacts/stress/stress_metrics.json`: metrics, cutoffs, hashes, provenance',
              '- `artifacts/stress/figures/stress_model_comparison.png`: diagnostic charts',
              '', 'The original chronologically frozen test partition remains untouched.', ''
              ]
    return '\n'.join(lines)
