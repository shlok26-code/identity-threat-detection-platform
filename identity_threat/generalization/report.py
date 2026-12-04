"""Security-focused offline diagnostics and human-readable synthetic report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def diagnostic_details(val:pd.DataFrame, scores:np.ndarray, threshold:float):
    frame=val[['event_id','timestamp','user_id','is_malicious','scenario','episode_id','benign_pattern']].copy()
    frame['score']=scores
    frame['alert']=(scores>=threshold).astype(int)
    active_days=max(int(pd.to_datetime(frame.timestamp,utc=True).dt.date.nunique()),1)
    benign=frame.loc[frame.is_malicious==0]
    attacks=frame.loc[frame.is_malicious==1]
    by_attack={}
    for name,group in attacks.groupby('scenario'):
        eps=group.groupby('episode_id').alert.max()
        by_attack[name]={
            'events':int(len(group)), 'event_recall':float(group.alert.mean()),
            'episodes':int(len(eps)), 'episodes_detected':int(eps.sum()),
            'episode_recall':float(eps.mean())}
    by_benign={}
    for name,group in benign.groupby('benign_pattern'):
        by_benign[name]={'events':int(len(group)), 'false_alerts':int(group.alert.sum()),
                         'false_alert_rate':float(group.alert.mean())}
    return {'false_alerts_per_active_day':float(benign.alert.sum()/active_days),
            'active_utc_days':active_days,'by_attack_scenario':by_attack,
            'by_benign_pattern':by_benign},frame


def create_pr_chart(val,results,destination:Path):
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,5))
    y=val.is_malicious.to_numpy(dtype=int)
    for name,item in results.items():
        p,r,_=precision_recall_curve(y,item['scores'])
        ax.plot(r,p,label=name)
    ax.set(xlabel='Event-level recall',ylabel='Event-level precision',
           title='New synthetic development validation (NOT independent test)',
           xlim=(0,1),ylim=(0,1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def write_summary(output:Path, report:dict):
    rows=[
        '# Step 10 — Synthetic Generalization Development Audit', '',
        '> Development validation only. NOT real-world or independent test performance.', '',
        '## Input and provenance', '',
        f"- Training events: **{report['train_events']:,}**; development validation events: **{report['validation_events']:,}**.",
        f"- Training users: **{report['train_users']}**; validation users: **{report['validation_users']}** (disjoint).",
        '- New generated development data only. Original January test and April stress set were NOT opened.',
        '- Historical features come only from observed events; labels joined after feature construction.',
        '- Each cohort uses its own user history and distinct nonoverlapping time period.',
        '- Both models fitted on development TRAIN only; threshold chosen using development VALIDATION labels.',
        '- Hence the displayed validation scores are **optimistically selected development diagnostics**.', '',
        '## Model comparison', '',
        '| Model | Precision | Recall | FPR | AP | FP | FN | False alerts / active day |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name,m in report['models'].items():
        v = m['metrics']
        d = m['diagnostics']
        rows.append(f"| `{name}` | {v['precision']:.3f} | {v['recall']:.3f} | {v['fpr']:.3f} | {v['average_precision']:.3f} | {v['fp']} | {v['fn']} | {d['false_alerts_per_active_day']:.2f} |")
    for name,m in report['models'].items():
        rows.extend(['',f'## {name}: attack episode detection','',
                     '| Scenario | Episodes detected / total | Episode recall | Event recall |',
                     '|---|---:|---:|---:|'])
        for scen,d in m['diagnostics']['by_attack_scenario'].items():
            rows.append(f"| {scen} | {d['episodes_detected']} / {d['episodes']} | {d['episode_recall']:.3f} | {d['event_recall']:.3f} |")
        rows.extend(['','### Benign lookalike false alerts','',
                     '| Pattern | False alerts / events | False alert rate |',
                     '|---|---:|---:|'])
        for p,d in m['diagnostics']['by_benign_pattern'].items():
            rows.append(f"| {p} | {d['false_alerts']} / {d['events']} | {d['false_alert_rate']:.3f} |")
    rows.extend(['','## Limitations and next action','',
        '- The simulator is synthetic and necessarily encodes unrealistic patterns; varied simulation does not prove generalization.',
        '- Some compromised trusted sessions and legitimate sessions are observationally similar in the v1 schema.',
        '- To distinguish them, consider real authorization approval, session/device posture, MFA push context, and network context, with lawful datasets.',
        '- Event rows in the same attack episode are correlated; episode recall is more meaningful than per-row recall alone.',
        '- Class prevalence and cohorts here differ from the April stress benchmark; direct precision comparisons are misleading.',
        '- Do NOT repeatedly tune against the April stress suite and call it independent. A fresh holdout must be used later.',
        '- Development validation was used for threshold selection and comparison. Do NOT call these unbiased final metrics.',
        '- Saved XGBoost / Logistic models are experimental; scores are not calibrated incident probabilities.',
        '- No original test evaluation, deployability or production-SLA claims.', '',
        '## Outputs','',
        '- `development_metrics.json` — explicit inputs, hashes, cutoffs, metrics and breakdowns.',
        '- `development_predictions.csv` — development validation predictions with offline labels.',
        '- `models/` — new training-only fitted estimators and registry.',
        '- `figures/development_precision_recall.png` — synthetic development PR comparison.',
    ])
    output.write_text('\n'.join(rows)+'\n',encoding='utf-8')
