"""Step 10 protections: determinism, cohort isolation, no labels in features."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from identity_threat.features.build_features import build_features
from identity_threat.generalization.config import CohortConfig,GeneralizationConfig
from identity_threat.generalization.generate import (ATTACKS,BENIGN,generate_cohort,
                                                      validate_cohorts)
from identity_threat.generalization.modeling import (load_allowlist,prepare_cohort,
                                                     train_candidates)
from identity_threat.generalization.report import diagnostic_details


def cohort(seed,start):
    return CohortConfig(seed=seed,start_date=start,days=16,num_users=10,
                        normal_events_per_user=6,benign_episodes=5,attack_episodes=8)


def paired():
    a,b=cohort(91,date(2026,5,1)),cohort(92,date(2026,7,1))
    tr_e,tr_l=generate_cohort(a,'DTRA',shift=False)
    va_e,va_l=generate_cohort(b,'DVAL',shift=True)
    return tr_e,tr_l,va_e,va_l


def test_repeatable_train_cohort():
    cfg=cohort(91,date(2026,5,1))
    e1,l1=generate_cohort(cfg,'DTRA',shift=False)
    e2,l2=generate_cohort(cfg,'DTRA',shift=False)
    pd.testing.assert_frame_equal(e1,e2)
    pd.testing.assert_frame_equal(l1,l2)


def test_cohorts_disjoint_and_labels_separate():
    tr_e,tr_l,va_e,va_l=paired()
    validate_cohorts(tr_e,tr_l,va_e,va_l)
    assert {'is_malicious','scenario','episode_id','benign_pattern'}.isdisjoint(tr_e.columns)
    assert {'is_malicious','scenario','episode_id','benign_pattern'}.isdisjoint(va_e.columns)
    assert tr_l.is_malicious.sum()>0 and va_l.is_malicious.sum()>0
    assert set(tr_e.user_id).isdisjoint(va_e.user_id)
    assert set(tr_e.event_id).isdisjoint(va_e.event_id)
    assert set(tr_l.loc[tr_l.is_malicious==1,'scenario']) == set(ATTACKS)
    assert set(tr_l.loc[tr_l.is_malicious==0,'benign_pattern']) == set(BENIGN)


def test_invalid_cohort_alignment_rejected():
    tr_e,tr_l,va_e,va_l=paired()
    va_l.loc[0,'event_id']='BAD'
    with pytest.raises(ValueError,match='IDs disagree'):
        validate_cohorts(tr_e,tr_l,va_e,va_l)


def test_no_label_columns_in_feature_builder():
    tr_e,tr_l,_,_=paired()
    tr_f=build_features(tr_e)
    assert len(tr_f)==len(tr_e)
    assert tr_f.shape[1]==27
    assert set(tr_f.columns).isdisjoint({'is_malicious','scenario','episode_id','benign_pattern'})
    assert tr_f.event_id.is_unique
    assert tr_f.drop(columns=['event_id','timestamp','user_id']).notna().all().all()


def test_manifest_rejects_ground_truth_column(tmp_path):
    p=tmp_path/'manifest.json'
    p.write_text(json.dumps({'feature_columns':['is_login']*23+['is_malicious']}))
    with pytest.raises(ValueError,match='allowlist'):
        load_allowlist(p)


def test_prepare_cohort_rejects_label_leakage():
    tr_e,tr_l,_,_=paired()
    tr_f=build_features(tr_e)
    cols=[n for n in tr_f if n not in {'event_id','timestamp','user_id'}]
    assert len(cols)==24
    prepared=prepare_cohort(tr_e,tr_l,tr_f,cols)
    assert prepared.is_malicious.sum()==tr_l.is_malicious.sum()
    leaking=tr_f.assign(is_malicious=1)
    with pytest.raises(ValueError,match='schema mismatch'):
        prepare_cohort(tr_e,tr_l,leaking,cols)


def test_models_fit_on_new_cohorts():
    tr_e,tr_l,va_e,va_l=paired()
    tr_f,va_f=build_features(tr_e),build_features(va_e)
    cols=[n for n in tr_f if n not in {'event_id','timestamp','user_id'}]
    tr=prepare_cohort(tr_e,tr_l,tr_f,cols)
    va=prepare_cohort(va_e,va_l,va_f,cols)
    # Sanity checks only, not an estimate of performance.
    result=train_candidates(tr,va,cols,max_fpr=.10,random_seed=10)
    assert set(result)=={'logistic_v2','xgboost_v2','rules_v1'}
    for item in result.values():
        assert len(item['scores'])==len(va)
        assert np.isfinite(item['scores']).all()
        assert item['metrics']['tp']+item['metrics']['fp']+item['metrics']['tn']+item['metrics']['fn']==len(va)


def test_episode_diagnostic_has_expected_counts():
    _,_,va_e,va_l=paired()
    va_f=build_features(va_e)
    cols=[n for n in va_f if n not in {'event_id','timestamp','user_id'}]
    va=prepare_cohort(va_e,va_l,va_f,cols)
    details,frame=diagnostic_details(va,np.zeros(len(va)),0.5)
    assert sum(x['episodes'] for x in details['by_attack_scenario'].values()) == va_l.loc[va_l.is_malicious==1,'episode_id'].nunique()
    assert sum(x['episodes_detected'] for x in details['by_attack_scenario'].values())==0
    assert details['by_benign_pattern']['routine']['false_alerts']==0


def test_config_protects_stress_and_test():
    train = cohort(91, date(2026, 5, 1))
    val = cohort(92, date(2026, 7, 1))
    with pytest.raises(ValueError,match='overlap'):
        GeneralizationConfig(train=train,validation=val,output_data_dir=Path('data/stress'))
    with pytest.raises(ValueError,match='disjoint'):
        GeneralizationConfig(train=train,validation=cohort(92,date(2026,5,10)))
    with pytest.raises(ValueError,match='different random seeds'):
        GeneralizationConfig(train=train,validation=cohort(91,date(2026,7,1)))
