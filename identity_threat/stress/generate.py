"""Independent synthetic stress generator with benign lookalikes and altered attacks.

Different from Step 4's scripted attack generator; not a real-world dataset.
Labels/episodes are intentionally kept separate from observation records.
"""
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from identity_threat.data.schema import AuthenticationEvent
from identity_threat.stress.config import StressConfig

COUNTRIES = ('US', 'GB', 'IN', 'DE', 'SG')
RESOURCES = ('CRM', 'HR_PORTAL', 'INTRANET', 'FINANCE_APP', 'ADMIN_CONSOLE')
BENIGN_PATTERNS = ('routine', 'password_reset_retries', 'legitimate_travel',
                   'planned_admin_work', 'vpn_rotation')
ATTACK_PATTERNS = ('slow_credential_attack', 'trusted_device_takeover',
                   'quiet_privilege_abuse')
EVENT_COLS = list(AuthenticationEvent.model_fields)
LABEL_COLS = ['event_id', 'is_malicious', 'scenario', 'episode_id', 'benign_pattern']


@dataclass(frozen=True)
class Profile:
    user_id: str
    home: str
    normal_device: str
    alternate_device: str
    usual_ip: str


def _doc_ip(rng):
    block = ('192.0.2', '198.51.100', '203.0.113')[int(rng.integers(0, 3))]
    return f'{block}.{int(rng.integers(1, 255))}'


def _new_device(rng):
    return f'STDEV{int(rng.integers(1, 999999)):06d}'


def _other_country(rng, home):
    return str(rng.choice([c for c in COUNTRIES if c != home]))


def _event(at, user, kind='login', *, ip=None, country=None, device=None,
           resource=None, outcome='success', mfa=None):
    if mfa is None:
        mfa = ('passed' if outcome == 'success' else 'not_required') if kind == 'login' else 'not_applicable'
    return {
        'timestamp': at, 'user_id': user.user_id, 'event_type': kind,
        'source_ip': ip or user.usual_ip, 'country': country or user.home,
        'device_id': device or user.normal_device,
        'resource_id': resource or ('SSO_PORTAL' if kind == 'login' else
                                    'IAM_ADMIN' if kind == 'privilege_change' else 'CRM'),
        'outcome': outcome, 'mfa_result': mfa,
    }


def _timestamp(rng, start, days, *, warmup=False):
    lo = 8 if warmup else 0
    hi = max(lo + 1, days - 3)
    return start + timedelta(days=int(rng.integers(lo, hi)),
                             hours=int(rng.integers(0, 24)),
                             minutes=int(rng.integers(0, 60)))


def _routine(rng, profile, start, days):
    at = _timestamp(rng, start, days)
    p = rng.random()
    kind = 'login' if p < .75 else 'resource_access' if p < .97 else 'privilege_change'
    outcome = 'failure' if kind == 'privilege_change' else (
        'failure' if rng.random() < .09 else 'success')
    country = profile.home if rng.random() < .91 else _other_country(rng, profile.home)
    device = profile.normal_device if rng.random() < .84 else (
        profile.alternate_device if rng.random() < .7 else _new_device(rng))
    ip = profile.usual_ip if rng.random() < .73 else _doc_ip(rng)
    resource = ('SSO_PORTAL' if kind == 'login' else
                'IAM_ADMIN' if kind == 'privilege_change' else str(rng.choice(RESOURCES)))
    return _event(at, profile, kind, ip=ip, country=country, device=device,
                  resource=resource, outcome=outcome)


def _benign_episode(rng, profile, start, days, name):
    at = _timestamp(rng, start, days, warmup=True)
    if name == 'password_reset_retries':
        count = int(rng.integers(3, 8))
        events = [_event(at + timedelta(minutes=int(2 * j + rng.integers(0, 2))), profile,
                         outcome='failure', mfa='failed' if j % 2 else 'not_required')
                  for j in range(count)]
        events.append(_event(at + timedelta(minutes=count * 2 + 1), profile))
        return events
    if name == 'legitimate_travel':
        country = _other_country(rng, profile.home)
        ip, device = _doc_ip(rng), _new_device(rng)
        return [_event(at + timedelta(minutes=11 * j), profile,
                       kind='login' if j in (0, 2) else 'resource_access',
                       country=country, ip=ip, device=device,
                       resource='SSO_PORTAL' if j in (0, 2) else 'FINANCE_APP')
                for j in range(4)]
    if name == 'planned_admin_work':
        return [_event(at + timedelta(minutes=j * 14), profile,
                       kind='privilege_change' if j == 0 else 'resource_access',
                       resource='IAM_ADMIN' if j == 0 else 'ADMIN_CONSOLE')
                for j in range(3)]
    if name == 'vpn_rotation':
        return [_event(at + timedelta(minutes=j * 3), profile,
                       ip=_doc_ip(rng), device=profile.normal_device)
                for j in range(5)]
    raise ValueError(f'Unsupported benign pattern: {name}')


def _attack_episode(rng, profile, start, days, name):
    at = _timestamp(rng, start, days, warmup=True)
    if name == 'slow_credential_attack':
        # No rapid repeated failures; rotate origin devices/IPs over hours.
        return [_event(at + timedelta(minutes=65 * j), profile,
                       ip=_doc_ip(rng), device=_new_device(rng),
                       outcome='failure', mfa='not_required')
                for j in range(4)]
    if name == 'trusted_device_takeover':
        # Stolen trusted session: identity telemetry alone may NOT disambiguate.
        return [_event(at + timedelta(minutes=36 * j), profile,
                       kind='login' if j == 0 else 'resource_access',
                       device=profile.normal_device, ip=profile.usual_ip,
                       resource='SSO_PORTAL' if j == 0 else 'FINANCE_APP')
                for j in range(3)]
    if name == 'quiet_privilege_abuse':
        # Familiar device; intent is hidden, so some cases can be undetectable.
        return [_event(at + timedelta(minutes=65 * j), profile,
                       kind='privilege_change' if j == 0 else 'resource_access',
                       resource='IAM_ADMIN' if j == 0 else 'ADMIN_CONSOLE')
                for j in range(3)]
    raise ValueError(f'Unsupported attack: {name}')


def generate_stress_dataset(cfg: StressConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    start = datetime.combine(cfg.start_date, time.min, tzinfo=timezone.utc)
    profiles = [Profile(
        user_id=f'STUSER{i:05d}', home=str(rng.choice(COUNTRIES)),
        normal_device=_new_device(rng), alternate_device=_new_device(rng),
        usual_ip=_doc_ip(rng),
    ) for i in range(1, cfg.num_users + 1)]
    records: list[tuple[dict, int, str, str, str]] = []
    for profile in profiles:
        for _ in range(cfg.normal_events_per_user):
            records.append((_routine(rng, profile, start, cfg.days), 0, 'benign', '', 'routine'))
    for i in range(cfg.benign_episodes):
        pattern = BENIGN_PATTERNS[1 + i % (len(BENIGN_PATTERNS) - 1)]
        profile = profiles[int(rng.integers(0, len(profiles)))]
        for event in _benign_episode(rng, profile, start, cfg.days, pattern):
            records.append((event, 0, 'benign', '', pattern))
    for i in range(cfg.attack_episodes):
        scenario = ATTACK_PATTERNS[i % len(ATTACK_PATTERNS)]
        profile = profiles[int(rng.integers(0, len(profiles)))]
        episode = f'STATTACK{i + 1:05d}'
        for event in _attack_episode(rng, profile, start, cfg.days, scenario):
            records.append((event, 1, scenario, episode, ''))

    records.sort(key=lambda row: row[0]['timestamp'])
    events, labels = [], []
    for i, (event, malicious, scenario, episode, pattern) in enumerate(records, start=1):
        eid = f'STREV{i:08d}'
        item = {'event_id': eid, **event}
        AuthenticationEvent.model_validate(item)
        events.append(item)
        labels.append({'event_id': eid, 'is_malicious': malicious, 'scenario': scenario,
                       'episode_id': episode, 'benign_pattern': pattern})
    return pd.DataFrame(events, columns=EVENT_COLS), pd.DataFrame(labels, columns=LABEL_COLS)


def validate_stress_dataset(events: pd.DataFrame, labels: pd.DataFrame) -> None:
    if set(events.columns) != set(EVENT_COLS) or set(labels.columns) != set(LABEL_COLS):
        raise ValueError('Stress event/label schema mismatch')
    if events.empty or labels.empty or len(events) != len(labels):
        raise ValueError('Empty or mismatched stress dataset')
    if events.isna().any().any() or labels.isna().any().any():
        raise ValueError('Missing stress data values')
    if events.event_id.duplicated().any() or labels.event_id.duplicated().any():
        raise ValueError('Duplicate stress event_id')
    if set(events.event_id) != set(labels.event_id):
        raise ValueError('Stress event/label IDs disagree')
    if not all(str(uid).startswith('STUSER') for uid in events.user_id):
        raise ValueError('Stress users must be disjoint from training users')
    if not all(str(eid).startswith('STREV') for eid in events.event_id):
        raise ValueError('Stress event IDs must differ from training event IDs')
    for item in events.to_dict('records'):
        AuthenticationEvent.model_validate(item)
    if not labels.is_malicious.isin([0, 1]).all():
        raise ValueError('Invalid attack label')
    bad_attack = labels.loc[labels.is_malicious == 1]
    bad_benign = labels.loc[labels.is_malicious == 0]
    if (bad_attack.episode_id == '').any() or (bad_attack.benign_pattern != '').any() or (
        ~bad_attack.scenario.isin(ATTACK_PATTERNS)).any():
        raise ValueError('Attack labels must include scenario and episode ID')
    if (bad_benign.episode_id != '').any() or (bad_benign.scenario != 'benign').any() or (
        ~bad_benign.benign_pattern.isin(BENIGN_PATTERNS)).any():
        raise ValueError('Benign labels must have valid benign pattern')
    episodes = bad_attack.groupby('episode_id').agg(n_scenarios=('scenario', 'nunique'),
                                                      n_events=('event_id', 'count'))
    if (episodes.n_scenarios != 1).any() or (episodes.n_events < 1).any():
        raise ValueError('Attack episode IDs must each represent one attack scenario')


def save_stress_dataset(events: pd.DataFrame, labels: pd.DataFrame, destination: Path):
    validate_stress_dataset(events, labels)
    destination.mkdir(parents=True, exist_ok=True)
    events.to_csv(destination / 'auth_events.csv', index=False,
                  date_format='%Y-%m-%dT%H:%M:%S%z')
    labels.to_csv(destination / 'ground_truth.csv', index=False)
