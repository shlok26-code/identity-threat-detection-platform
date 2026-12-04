"""Step 17: determinism, no negative labels, window safety and integration."""
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import pytest

from identity_threat.external.cohort.config import load_config, CohortConfig
from identity_threat.external.cohort.plan import build_plan
from identity_threat.external.cohort.run_cohort import run
from identity_threat.external.labels import load_redteam_keys


@pytest.fixture
def cfg():
    return load_config('configs/lanl_cohort_demo.yaml')


@pytest.fixture
def isolated(cfg, tmp_path):
    return replace(cfg, history=replace(cfg.history,
                                        output_dir=tmp_path/'lanl_cohort_demo',
                                        report_dir=tmp_path/'reports'))


def keys(cfg):
    return load_redteam_keys(cfg.history.redteam_path)


def test_plan_is_deterministic(cfg):
    assert build_plan(cfg, keys(cfg))['audit'] == build_plan(cfg, keys(cfg))['audit']


def test_demo_selects_two_separated_attack_windows(cfg):
    plan = build_plan(cfg, keys(cfg))
    assert plan['audit']['selected_attack_anchors'] == [151648, 151993]
    assert [w.kind for w in plan['windows']] == ['reference', 'attack_targeted', 'attack_targeted']
    assert len({w.id for w in plan['windows']}) == 3


def test_reference_anchors_independent_of_positive_labels(cfg):
    original = build_plan(cfg, keys(cfg))
    modified = build_plan(cfg, {(151648, 'U', 'C', 'C'), (154000, 'X', 'A', 'B')})
    def refs(plan):
        return [(w.anchor, w.warm_start, w.analysis_start, w.analysis_end)
                for w in plan['windows'] if w.kind == 'reference']
    assert refs(original) == refs(modified)


def test_close_attack_times_cluster_to_one(cfg):
    x = {(151648,'A','B','C'), (151649,'Q','Z','Y'), (151700,'B','C','D'),
         (152000,'M','N','O')}
    plan = build_plan(cfg, x)
    assert plan['audit']['selected_attack_anchors'] == [151648, 152000]


def test_reference_early_overlap_preserves_reference(cfg):
    x = {(20, 'A', 'B', 'C'), (151648, 'D', 'E', 'F'), (151993, 'G', 'H', 'I')}
    plan = build_plan(cfg, x)
    assert plan['audit']['reference_anchors_from_config'] == [20]
    assert 20 not in plan['audit']['selected_attack_anchors']
    assert plan['audit']['skipped_attack_timestamps_overlapping_reference_windows'] >= 1


def test_fail_if_too_few_separated_anchors(cfg):
    x = {(151648, 'A','B','C')}
    with pytest.raises(ValueError, match='Only 1 separated'):
        build_plan(cfg, x)


def test_overlapping_references_fail(cfg):
    other = replace(cfg, history=replace(cfg.history, reference_anchors_seconds=(20,25)))
    with pytest.raises(ValueError, match='Reference windows'):
        build_plan(other, keys(other))


def test_bad_yaml_fails_closed(tmp_path):
    p = tmp_path / 'bad.yaml'
    p.write_text('cohort: {mode: real_lanl}\n', encoding='utf8')
    with pytest.raises(ValueError, match='mismatch'):
        load_config(p)


def test_bad_gap_fails(tmp_path):
    original = Path('configs/lanl_cohort_demo.yaml').read_text(encoding='utf8')
    p = tmp_path / 'bad.yaml'
    p.write_text(original.replace('min_attack_separation_seconds: 60', 'min_attack_separation_seconds: 30'))
    with pytest.raises(ValueError, match='separation'):
        load_config(p)


def test_plan_only_does_not_scan(monkeypatch, cfg, tmp_path):
    from identity_threat.external.cohort import run_cohort
    cfg2 = replace(cfg,history=replace(cfg.history, auth_path=tmp_path/'NOT_EXIST',output_dir=tmp_path/'lanl_cohort_demo',report_dir=tmp_path/'reports'))
    monkeypatch.setattr(run_cohort, 'load_config', lambda _: cfg2)
    plan = run_cohort.run('configs/lanl_cohort_demo.yaml',plan_only=True)
    assert len(plan['planned_windows']) == 3
    assert not cfg2.history.output_dir.exists()


def test_run_produces_aligned_label_blind_features(monkeypatch, isolated, tmp_path):
    from identity_threat.external.cohort import run_cohort
    monkeypatch.setattr(run_cohort, 'load_config', lambda _: isolated)
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text('fixture: true')
    result=run_cohort.run(cfg_path)
    data=isolated.history.output_dir
    events=pd.read_csv(data/'analysis_events.csv')
    features=pd.read_csv(data/'analysis_features.csv')
    labels=pd.read_csv(data/'partial_labels.csv')
    membership=pd.read_csv(data/'window_membership.csv')
    assert len(features)==len(events)==len(labels)==len(membership)
    assert events.event_id.tolist()==features.event_id.tolist()==labels.event_id.tolist()
    assert not {'label_status','is_malicious','window_kind'}.intersection(features.columns)
    assert set(labels.label_status).issubset({'redteam_key_match','unverified'})
    assert int((labels.label_status=='redteam_key_match').sum()) == 3
    assert set(membership.window_id)=={0,1,2}
    assert (isolated.history.report_dir/'cohort_summary.md').is_file()
    assert (isolated.history.report_dir/'cohort_audit.json').is_file()
    assert result['streaming_coverage']['completed_all_requested_windows']
    assert result['feature_schema']=='LANL_BEHAVIOR_V1'
    assert 'precision' not in (isolated.history.report_dir/'cohort_summary.md').read_text().split('## Observed windows')[0].lower()


def test_run_fails_closed_on_scan_limit(isolated):
    from identity_threat.external.history.stream import stream_history
    tiny = replace(isolated,history=replace(isolated.history,max_scanned_lines=5))
    with pytest.raises(ValueError, match='max_scanned_lines'):
        stream_history(tiny.history,build_plan(tiny, keys(tiny))['windows'], keys(tiny))
    assert not list(tiny.history.output_dir.glob('*.csv'))


def test_no_fit_or_predictions_saved(monkeypatch, isolated, tmp_path):
    from identity_threat.external.cohort import run_cohort
    monkeypatch.setattr(run_cohort,'load_config',lambda _:isolated)
    p = tmp_path / 'dummy.yaml'
    p.write_text('dummy: yes')
    run_cohort.run(p)
    assert not list(isolated.history.output_dir.glob('*.joblib'))
    assert not list(isolated.history.report_dir.glob('*predictions*'))
    audit=json.loads((isolated.history.report_dir/'cohort_audit.json').read_text())
    assert audit['no_certified_negatives'] is True
    assert audit['inputs_label_blind'] is True


def test_bad_output_guard(tmp_path):
    p=tmp_path/'bad.yaml'
    txt=Path('configs/lanl_cohort_demo.yaml').read_text(encoding='utf8').replace('output_dir: data/external/lanl_cohort_demo','output_dir: data/external/lanl_history_demo')
    p.write_text(txt)
    with pytest.raises(ValueError, match='dedicated'):
        load_config(p)
