"""Generate reproducible, synthetic IAM events and separate attack labels.

Run from the repository root:
    python -m identity_threat.data.generate_events --config configs/config.yaml

WARNING: Fully synthetic benchmark data, NOT evidence of production accuracy.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from identity_threat.config import GenerationConfig, load_generation_config
from identity_threat.data.schema import AuthenticationEvent, GroundTruthLabel

COUNTRIES = ("US", "GB", "IN", "DE", "SG")
UTC_OFFSETS = {"US": -5, "GB": 0, "IN": 5.5, "DE": 1, "SG": 8}
NORMAL_RESOURCES = ("CRM", "HR_PORTAL", "INTRANET", "FINANCE_APP", "ADMIN_CONSOLE")
EVENT_COLUMNS = list(AuthenticationEvent.model_fields)
LABEL_COLUMNS = list(GroundTruthLabel.model_fields)


@dataclass(frozen=True)
class UserProfile:
    user_id: str
    home_country: str
    utc_offset: float
    familiar_devices: tuple[str, str]
    familiar_ip: str
    privileged: bool


def random_ip(rng: np.random.Generator) -> str:
    """Use RFC 5737 documentation addresses; never generate real-looking PII."""
    prefix = ("192.0.2", "198.51.100", "203.0.113")[int(rng.integers(0, 3))]
    return f"{prefix}.{int(rng.integers(1, 255))}"


def random_device(rng: np.random.Generator) -> str:
    return f"DEV{int(rng.integers(1, 100_000)):05d}"


def other_country(rng: np.random.Generator, home: str) -> str:
    return str(rng.choice([country for country in COUNTRIES if country != home]))


def create_profiles(rng: np.random.Generator, count: int) -> list[UserProfile]:
    profiles = []
    for i in range(1, count + 1):
        country = str(rng.choice(COUNTRIES, p=[0.45, 0.15, 0.20, 0.12, 0.08]))
        profiles.append(
            UserProfile(
                user_id=f"USER{i:05d}",
                home_country=country,
                utc_offset=UTC_OFFSETS[country],
                familiar_devices=(random_device(rng), random_device(rng)),
                familiar_ip=random_ip(rng),
                privileged=bool(rng.random() < 0.08),
            )
        )
    return profiles


def normal_timestamp(
    rng: np.random.Generator, start: datetime, days: int, offset: float
) -> datetime:
    day = int(rng.integers(0, days))
    # Most activity is during the user's local working hours, with some exceptions.
    local_hour = int(rng.integers(8, 19) if rng.random() < 0.86 else rng.integers(0, 24))
    minute = int(rng.integers(0, 60))
    return start + timedelta(days=day, hours=local_hour - offset, minutes=minute)


def make_event(
    *, timestamp: datetime, user: UserProfile, event_type: str,
    country: str, device_id: str, source_ip: str, resource_id: str,
    outcome: str, mfa_result: str,
) -> dict:
    return {
        "timestamp": timestamp,
        "user_id": user.user_id,
        "event_type": event_type,
        "source_ip": source_ip,
        "country": country,
        "device_id": device_id,
        "resource_id": resource_id,
        "outcome": outcome,
        "mfa_result": mfa_result,
    }


def normal_event(
    rng: np.random.Generator, user: UserProfile, start: datetime, days: int
) -> dict:
    event_type = str(rng.choice(("login", "resource_access", "privilege_change"), p=[0.80, 0.18, 0.02]))
    # Ordinary users can request privilege changes, but those usually fail.
    outcome = "success" if rng.random() < (0.95 if event_type == "login" else 0.97) else "failure"
    if event_type == "privilege_change" and not user.privileged:
        outcome = "failure"
    mfa_result = "not_applicable"
    if event_type == "login":
        mfa_result = (
            ("passed" if rng.random() < 0.84 else "not_required")
            if outcome == "success"
            else ("failed" if rng.random() < 0.30 else "not_required")
        )
    resource = "SSO_PORTAL" if event_type == "login" else (
        "IAM_ADMIN" if event_type == "privilege_change" else str(rng.choice(NORMAL_RESOURCES))
    )
    return make_event(
        timestamp=normal_timestamp(rng, start, days, user.utc_offset),
        user=user,
        event_type=event_type,
        country=user.home_country if rng.random() < 0.94 else other_country(rng, user.home_country),
        device_id=(str(rng.choice(user.familiar_devices)) if rng.random() < 0.94 else random_device(rng)),
        source_ip=user.familiar_ip if rng.random() < 0.84 else random_ip(rng),
        resource_id=resource,
        outcome=outcome,
        mfa_result=mfa_result,
    )


def attack_sequence(
    rng: np.random.Generator, user: UserProfile, start: datetime, days: int,
    scenario: str,
) -> list[dict]:
    beginning = start + timedelta(
        days=int(rng.integers(0, days)), minutes=int(rng.integers(0, 24 * 60))
    )
    country = user.home_country if rng.random() < 0.18 else other_country(rng, user.home_country)
    device_id = str(rng.choice(user.familiar_devices)) if rng.random() < 0.15 else random_device(rng)
    source_ip = user.familiar_ip if rng.random() < 0.12 else random_ip(rng)

    if scenario == "credential_stuffing":
        count = int(rng.integers(4, 10))
        return [
            make_event(
                timestamp=beginning + timedelta(seconds=30 * index),
                user=user, event_type="login", country=country,
                device_id=device_id, source_ip=source_ip,
                resource_id="SSO_PORTAL", outcome="failure",
                mfa_result="not_required" if index % 3 else "failed",
            )
            for index in range(count)
        ]

    if scenario == "account_takeover":
        return [
            make_event(
                timestamp=beginning + timedelta(minutes=2 * index),
                user=user, event_type="login" if index == 0 else "resource_access",
                country=country, device_id=device_id, source_ip=source_ip,
                resource_id="SSO_PORTAL" if index == 0 else str(rng.choice(NORMAL_RESOURCES)),
                outcome="success", mfa_result="passed" if index == 0 else "not_applicable",
            )
            for index in range(3)
        ]

    if scenario == "privilege_abuse":
        return [
            make_event(
                timestamp=beginning + timedelta(minutes=3 * index),
                user=user, event_type="privilege_change" if index == 0 else "resource_access",
                country=country, device_id=device_id, source_ip=source_ip,
                resource_id="IAM_ADMIN" if index == 0 else "ADMIN_CONSOLE",
                outcome="success", mfa_result="not_applicable",
            )
            for index in range(3)
        ]
    raise ValueError(f"Unsupported scenario: {scenario}")


def generate_dataset(config: GenerationConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return chronological events and one-to-one ground-truth labels."""
    rng = np.random.default_rng(config.seed)
    start = datetime.combine(config.start_date, datetime.min.time(), tzinfo=timezone.utc)
    profiles = create_profiles(rng, config.num_users)
    examples: list[tuple[dict, str]] = []

    for user in profiles:
        for _ in range(config.normal_events_per_user):
            examples.append((normal_event(rng, user, start, config.days), "benign"))

    scenarios = ("credential_stuffing", "account_takeover", "privilege_abuse")
    for index in range(config.attack_sequences):
        scenario = scenarios[index % len(scenarios)]
        user = profiles[int(rng.integers(0, len(profiles)))]
        for event in attack_sequence(rng, user, start, config.days, scenario):
            examples.append((event, scenario))

    examples.sort(key=lambda item: item[0]["timestamp"])
    events, labels = [], []
    for index, (event, scenario) in enumerate(examples, start=1):
        event_id = f"EVT{index:08d}"
        event_with_id = {"event_id": event_id, **event}
        AuthenticationEvent.model_validate(event_with_id)
        label = {
            "event_id": event_id,
            "is_malicious": int(scenario != "benign"),
            "scenario": scenario,
        }
        GroundTruthLabel.model_validate(label)
        events.append(event_with_id)
        labels.append(label)

    return (
        pd.DataFrame(events, columns=EVENT_COLUMNS),
        pd.DataFrame(labels, columns=LABEL_COLUMNS),
    )


def save_dataset(
    events: pd.DataFrame, labels: pd.DataFrame, output_dir: str | Path
) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    events_path = destination / "auth_events.csv"
    labels_path = destination / "ground_truth.csv"
    events.to_csv(events_path, index=False, date_format="%Y-%m-%dT%H:%M:%S%z")
    labels.to_csv(labels_path, index=False)
    return events_path, labels_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic identity events")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_generation_config(args.config)
    events, labels = generate_dataset(config)
    events_path, labels_path = save_dataset(events, labels, config.output_dir)
    print(f"Generated {len(events):,} events for {config.num_users:,} users")
    print(f"Malicious events: {labels['is_malicious'].sum():,}")
    print(f"Events saved to: {events_path}")
    print(f"Labels saved to: {labels_path}")
    print("Synthetic data only. Do not interpret this as real-world model performance.")


if __name__ == "__main__":
    main()
