"""Train-only fits on fresh synthetic cohorts; choose cutoffs on new dev-validation.

No original Step 6 test set or Step 9 stress labels are accessed here.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from identity_threat.models.metrics import choose_threshold_on_validation, metrics_at_threshold
from identity_threat.models.rules import rule_score

FORBIDDEN = {'event_id','timestamp','user_id','is_malicious','scenario','episode_id',
             'benign_pattern','split','country','source_ip','device_id','outcome','event_type'}


def load_allowlist(path: Path) -> list[str]:
    manifest = json.loads(path.read_text(encoding='utf-8'))
    names = manifest.get('feature_columns')
    if (not isinstance(names,list) or len(names)!=24 or len(set(names))!=len(names)
        or not all(isinstance(n,str) for n in names) or set(names)&FORBIDDEN):
        raise ValueError('Expected validated 24-feature v1 allowlist without labels/metadata')
    return names


def prepare_cohort(events: pd.DataFrame, labels: pd.DataFrame, features: pd.DataFrame,
                   names: list[str]) -> pd.DataFrame:
    if set(features.columns) != set(names)|{'event_id','timestamp','user_id'}:
        raise ValueError('Feature schema mismatch; possible leakage column')
    if any(len(f)!=len(events) for f in [labels,features]):
        raise ValueError('Mismatched feature/event/label lengths')
    if set(features.event_id)!=set(labels.event_id) or set(events.event_id)!=set(labels.event_id):
        raise ValueError('Feature/label IDs do not match')
    if any(f.event_id.duplicated().any() for f in [events,labels,features]):
        raise ValueError('Duplicate IDs detected')
    if not all(pd.api.types.is_numeric_dtype(features[x]) for x in names):
        raise ValueError('Nonnumeric feature in allowlist')
    if not np.isfinite(features[names].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite feature values')
    return features.merge(labels, on='event_id', validate='one_to_one').sort_values(
        ['timestamp','event_id'],kind='stable').reset_index(drop=True)


def train_candidates(train:pd.DataFrame, validation:pd.DataFrame,
                     names:list[str], max_fpr:float, random_seed:int):
    ytr=train.is_malicious.to_numpy(dtype=int)
    yval=validation.is_malicious.to_numpy(dtype=int)
    if set(ytr)!={0,1} or set(yval)!={0,1}:
        raise ValueError('Both development partitions need two classes')
    if set(names)&FORBIDDEN:
        raise ValueError('A label or metadata column is listed as a feature')
    xtrain=train[names]
    xval=validation[names]
    nneg = int((ytr == 0).sum())
    npos = int((ytr == 1).sum())
    estimators = {
        'logistic_v2':make_pipeline(StandardScaler(),LogisticRegression(
            class_weight='balanced',max_iter=1000,random_state=random_seed)),
        'xgboost_v2':XGBClassifier(
            n_estimators=180,max_depth=3,learning_rate=0.04,subsample=0.8,
            colsample_bytree=0.85,min_child_weight=8,reg_lambda=8,
            objective='binary:logistic',eval_metric='logloss',tree_method='hist',
            scale_pos_weight=nneg/npos,random_state=random_seed,n_jobs=2),
    }
    results={}
    for name,estimator in estimators.items():
        estimator.fit(xtrain,ytr)  # train ONLY, no validation-based early stopping
        scores=estimator.predict_proba(xval)[:,1]
        if not np.isfinite(scores).all():
            raise ValueError(f'{name} generated nonfinite predictions')
        threshold=choose_threshold_on_validation(yval,scores,max_fpr)
        result=metrics_at_threshold(yval,scores,threshold)
        results[name]={'model':estimator,'threshold':threshold,'scores':scores,'metrics':result}
    # The old fixed rules are a descriptive baseline, never tuned to validation.
    rule_scores=rule_score(validation[names])
    results['rules_v1']={'model':None,'threshold':1.,'scores':rule_scores,
                         'metrics':metrics_at_threshold(yval,rule_scores,1.)}
    return results


def sha256_file(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
