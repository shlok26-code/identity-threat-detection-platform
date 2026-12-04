"""Varied, entirely SYNTHETIC IAM development-cohort generator.

Different random seeds, time periods, and users form separate development cohorts.
No existing test set or Step 9 stress data is read. Ground truth remains separate.

Note: the 10-column v1 observation schema cannot reveal hidden attacker intent.
A trusted-session misuse can therefore be observationally equivalent to benign work.
"""
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.data.schema import AuthenticationEvent
from identity_threat.generalization.config import CohortConfig

COUNTRIES = ('US', 'GB', 'IN', 'DE', 'SG')
SENSITIVE = ('ADMIN_CONSOLE', 'FINANCE_APP', 'IAM_ADMIN')
NORMAL_RESOURCES = ('CRM', 'HR_PORTAL', 'INTRANET', 'FINANCE_APP')
ATTACKS = ('variable_credential_attack', 'mfa_fatigue', 'session_misuse', 'privilege_misuse')
BENIGN = ('routine', 'password_recovery', 'approved_admin_change',
          'legitimate_trip', 'vpn_ip_rotation', 'off_hours_project')
RAW_COLUMNS = list(AuthenticationEvent.model_fields)
LABEL_COLUMNS = ['event_id', 'is_malicious', 'scenario', 'episode_id', 'benign_pattern']


@dataclass(frozen=True)
class Profile:
    user: str
    country: str
    device: str
    backup_device: str
    ip: str


def _ip(rng):
    """RFC 5737 documentation ranges; not real production identity sources."""
    prefix = ('192.0.2', '198.51.100', '203.0.113')[int(rng.integers(0, 3))]
    return f'{prefix}.{int(rng.integers(1, 255))}'


def _country_other(rng, home):
    return str(rng.choice([c for c in COUNTRIES if c != home]))


def _mk(when, p, *, kind='login', outcome='success', mfa=None,
        device=None, country=None, ip=None, resource=None):
    if mfa is None:
        mfa = ('passed' if outcome == 'success' else 'not_required') if kind == 'login' else 'not_applicable'
    return dict(timestamp=when, user_id=p.user, event_type=kind,
                source_ip=ip or p.ip, country=country or p.country,
                device_id=device or p.device,
                resource_id=resource or ('SSO_PORTAL' if kind == 'login' else
                                        'IAM_ADMIN' if kind == 'privilege_change' else 'CRM'),
                outcome=outcome, mfa_result=mfa)


def _time(rng, start, days, warmup=False):
    begin = min(5, days - 3) if warmup else 0
    return start + timedelta(days=int(rng.integers(begin, days - 1)),
                             hours=int(rng.integers(0, 24)),
                             minutes=int(rng.integers(0, 60)))


def _routine(rng, p, start, days, shift):
    when = _time(rng, start, days)
    r = rng.random()
    kind = 'login' if r < .68 else 'resource_access' if r < .95 else 'privilege_change'
    outcome = ('failure' if rng.random() < (.13 if shift else .08) else 'success') if kind == 'login' else ('failure' if kind == 'privilege_change' and rng.random() < .55 else 'success')
    device = p.device if rng.random() < (.78 if shift else .86) else p.backup_device
    country = p.country if rng.random() < (.88 if shift else .94) else _country_other(rng, p.country)
    ip = p.ip if rng.random() < (.65 if shift else .75) else _ip(rng)
    resource = str(rng.choice(NORMAL_RESOURCES)) if kind == 'resource_access' else None
    return _mk(when, p, kind=kind, outcome=outcome, device=device, country=country,
               ip=ip, resource=resource)


def _benign(rng, p, start, days, name, shift):
    at = _time(rng, start, days, warmup=True)
    if name == 'password_recovery':
        n = int(rng.integers(2, 7))
        gap = int(rng.integers(2, 25 if shift else 12))
        rows = [_mk(at + timedelta(minutes=j*gap), p, outcome='failure',
                    mfa='failed' if j % 3 == 0 else 'not_required') for j in range(n)]
        rows.append(_mk(at + timedelta(minutes=n*gap), p))
        return rows
    if name == 'approved_admin_change':
        n = int(rng.integers(2, 5))
        return [_mk(at + timedelta(minutes=j*int(rng.integers(15, 50))), p,
                    kind='privilege_change' if j == 0 else 'resource_access',
                    resource='IAM_ADMIN' if j == 0 else 'ADMIN_CONSOLE') for j in range(n)]
    if name == 'legitimate_trip':
        country, ip = _country_other(rng, p.country), _ip(rng)
        return [_mk(at + timedelta(hours=j*2), p,
                    device=p.backup_device, country=country, ip=ip,
                    kind='login' if j == 0 else 'resource_access',
                    resource='SSO_PORTAL' if j == 0 else 'FINANCE_APP') for j in range(3)]
    if name == 'vpn_ip_rotation':
        return [_mk(at + timedelta(minutes=j*int(rng.integers(4, 25))), p,
                    ip=_ip(rng)) for j in range(4)]
    if name == 'off_hours_project':
        return [_mk(at + timedelta(minutes=j*int(rng.integers(15, 65))), p,
                    kind='resource_access', resource='FINANCE_APP') for j in range(3)]
    raise ValueError(f'Unsupported benign scenario: {name}')


def _attack(rng, p, start, days, name, shift):
    at = _time(rng, start, days, warmup=True)
    if name == 'variable_credential_attack':
        n = int(rng.integers(3, 9))
        gap = int(rng.integers(3, 180 if shift else 120))
        novel = rng.random() < .65
        return [_mk(at + timedelta(minutes=j*gap), p,
                    device=(p.backup_device if novel else p.device),
                    ip=_ip(rng) if rng.random() < .55 else p.ip,
                    outcome='failure', mfa='failed' if rng.random() < .2 else 'not_required')
                for j in range(n)]
    if name == 'mfa_fatigue':
        n = int(rng.integers(3, 7))
        gap = int(rng.integers(2, 35))
        return [_mk(at + timedelta(minutes=j*gap), p, outcome='failure', mfa='failed')
                for j in range(n)] + [_mk(at + timedelta(minutes=n*gap), p)]
    if name == 'session_misuse':
        # Some compromised sessions reuse a fully trusted device/IP; v1 signals
        # alone may be insufficient to distinguish these from legitimate behavior.
        familiar = rng.random() < (.7 if shift else .5)
        device = p.device if familiar else p.backup_device
        ip = p.ip if familiar else _ip(rng)
        country = p.country if familiar else _country_other(rng, p.country)
        return [_mk(at, p, device=device, ip=ip, country=country)] + [
            _mk(at + timedelta(minutes=j*int(rng.integers(25, 90))), p,
                kind='resource_access', resource=str(rng.choice(SENSITIVE)),
                device=device, ip=ip, country=country)
            for j in (1, 2, 3)]
    if name == 'privilege_misuse':
        # Intention/approval is NOT present in the v1 event schema.
        return [_mk(at, p, kind='privilege_change', resource='IAM_ADMIN')] + [
            _mk(at + timedelta(minutes=j*int(rng.integers(20, 100))), p,
                kind='resource_access', resource='ADMIN_CONSOLE') for j in (1, 2)]
    raise ValueError(f'Unsupported attack scenario: {name}')


def generate_cohort(cfg: CohortConfig, prefix: str, *, shift: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return events and isolated offline labels for a development cohort."""
    if not prefix.isalnum() or len(prefix) < 3:
        raise ValueError('Cohort prefix must contain at least three alphanumeric characters')
    rng = np.random.default_rng(cfg.seed)
    start = datetime.combine(cfg.start_date, time.min, tzinfo=timezone.utc)
    profiles = [Profile(f'{prefix}USER{i:05d}', str(rng.choice(COUNTRIES)),
                        f'{prefix}DEV{i:05d}', f'{prefix}ALT{i:05d}', _ip(rng))
                for i in range(cfg.num_users)]
    emitted = []
    for p in profiles:
        for _ in range(cfg.normal_events_per_user):
            emitted.append((_routine(rng,p,start,cfg.days,shift),0,'benign','','routine'))
    for i in range(cfg.benign_episodes):
        name = BENIGN[1 + i % (len(BENIGN)-1)]
        p = profiles[int(rng.integers(0, len(profiles)))]
        for event in _benign(rng,p,start,cfg.days,name,shift):
            emitted.append((event,0,'benign','',name))
    for i in range(cfg.attack_episodes):
        name = ATTACKS[i % len(ATTACKS)]
        p = profiles[int(rng.integers(0, len(profiles)))]
        for event in _attack(rng,p,start,cfg.days,name,shift):
            emitted.append((event,1,name,f'{prefix}ATTACK{i+1:06d}',''))
    emitted.sort(key=lambda z: z[0]['timestamp'])
    events, labels = [], []
    for i, (event, malicious, scenario, episode, benign) in enumerate(emitted, start=1):
        eid = f'{prefix}EVT{i:08d}'
        full = {'event_id':eid, **event}
        AuthenticationEvent.model_validate(full)
        events.append(full)
        labels.append(dict(event_id=eid,is_malicious=malicious,
                           scenario=scenario,episode_id=episode,benign_pattern=benign))
    return pd.DataFrame(events,columns=RAW_COLUMNS), pd.DataFrame(labels,columns=LABEL_COLUMNS)


def validate_cohorts(train_events, train_labels, val_events, val_labels):
    for events, labels in ((train_events,train_labels),(val_events,val_labels)):
        if set(events.columns) != set(RAW_COLUMNS) or set(labels.columns) != set(LABEL_COLUMNS):
            raise ValueError('Incorrect event/label schemas')
        if events.empty or labels.empty or len(events) != len(labels):
            raise ValueError('Events/labels missing or mismatched')
        if events.event_id.duplicated().any() or labels.event_id.duplicated().any():
            raise ValueError('Duplicate event IDs')
        if events.isna().any().any() or labels.isna().any().any():
            raise ValueError('Missing field values')
        if set(events.event_id) != set(labels.event_id):
            raise ValueError('Event/label IDs disagree')
        if not labels.is_malicious.isin([0,1]).all():
            raise ValueError('Invalid binary labels')
        if (labels.loc[labels.is_malicious==1,'episode_id']=='').any():
            raise ValueError('Missing attack episode ID')
        if (labels.loc[labels.is_malicious==0,'episode_id']!='').any():
            raise ValueError('Benign event has attack episode ID')
    if set(train_events.event_id) & set(val_events.event_id):
        raise ValueError('Train/validation event IDs overlap')
    if set(train_events.user_id) & set(val_events.user_id):
        raise ValueError('Train/validation users overlap')
    tr_time = pd.to_datetime(train_events.timestamp,utc=True)
    va_time = pd.to_datetime(val_events.timestamp,utc=True)
    if tr_time.max() >= va_time.min():
        raise ValueError('Train/validation periods overlap')


def save_cohort(events: pd.DataFrame, labels: pd.DataFrame, folder: Path):
    folder.mkdir(parents=True,exist_ok=True)
    events.to_csv(folder/'auth_events.csv', index=False, date_format='%Y-%m-%dT%H:%M:%S%z')
    labels.to_csv(folder/'ground_truth.csv', index=False)
