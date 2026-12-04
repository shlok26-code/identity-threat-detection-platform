"""Stateful per-user feature logic using only strictly prior observations.

Feature schema v1: fixed 5/15/60-minute failure windows and a 24-hour
activity window. Changing these requires a schema/version update.
"""
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta
from math import cos, pi, sin

import pandas as pd


SENSITIVE_RESOURCES = frozenset({"FINANCE_APP", "ADMIN_CONSOLE", "IAM_ADMIN"})
HISTORY_WINDOW = timedelta(hours=24)
FAILURE_WINDOWS = (5, 15, 60)
MISSING_ELAPSED_SECONDS = -1.0


@dataclass(frozen=True)
class HistoricalEvent:
    timestamp: pd.Timestamp
    event_type: str
    outcome: str
    source_ip: str
    country: str
    resource_id: str


@dataclass
class UserHistory:
    """Keeps bounded recent events and lifetime-seen identity attributes."""

    seen_count: int = 0
    known_devices: set[str] = field(default_factory=set)
    known_ips: set[str] = field(default_factory=set)
    known_countries: set[str] = field(default_factory=set)
    recent_events: deque[HistoricalEvent] = field(default_factory=deque)
    last_event_timestamp: pd.Timestamp | None = None
    last_successful_login_at: pd.Timestamp | None = None
    last_successful_login_country: str | None = None

    def expire(self, now: pd.Timestamp) -> None:
        """Discard events at or beyond the 24-hour lookback boundary."""
        cutoff = now - HISTORY_WINDOW
        while self.recent_events and self.recent_events[0].timestamp <= cutoff:
            self.recent_events.popleft()

    def compute(self, row: dict, now: pd.Timestamp) -> dict[str, int | float]:
        """Compute features BEFORE applying the current event to history."""
        self.expire(now)
        recent = self.recent_events
        failed_login_ages = []
        login_attempts_15m = 0
        successful_logins_24h = 0
        privilege_changes_24h = 0
        sensitive_access_24h = 0
        recent_ips: set[str] = set()
        recent_countries: set[str] = set()

        for previous in recent:
            age_seconds = (now - previous.timestamp).total_seconds()
            # All snapshots must predate 'now'; same-time events are buffered.
            if age_seconds <= 0:
                raise RuntimeError("History contains a non-prior event")
            recent_ips.add(previous.source_ip)
            recent_countries.add(previous.country)
            if previous.event_type == "login":
                if age_seconds < 15 * 60:
                    login_attempts_15m += 1
                if previous.outcome == "failure":
                    failed_login_ages.append(age_seconds)
                elif previous.outcome == "success":
                    successful_logins_24h += 1
            if previous.event_type == "privilege_change":
                privilege_changes_24h += 1
            if previous.event_type == "resource_access" and previous.resource_id in SENSITIVE_RESOURCES:
                sensitive_access_24h += 1

        last_event_age = (
            (now - self.last_event_timestamp).total_seconds()
            if self.last_event_timestamp is not None
            else MISSING_ELAPSED_SECONDS
        )
        last_success_age = (
            (now - self.last_successful_login_at).total_seconds()
            if self.last_successful_login_at is not None
            else MISSING_ELAPSED_SECONDS
        )
        hour_decimal = now.hour + now.minute / 60 + now.second / 3600
        cycle = 2 * pi * hour_decimal / 24

        values: dict[str, int | float] = {
            "is_login": int(row["event_type"] == "login"),
            "is_failed_login": int(row["event_type"] == "login" and row["outcome"] == "failure"),
            "is_mfa_failed": int(row["mfa_result"] == "failed"),
            "is_privilege_change": int(row["event_type"] == "privilege_change"),
            "is_sensitive_resource": int(row["resource_id"] in SENSITIVE_RESOURCES),
            "hour_utc_sin": sin(cycle),
            "hour_utc_cos": cos(cycle),
            "has_user_history": int(self.seen_count > 0),
            "prior_user_events": self.seen_count,
            "seconds_since_last_event": last_event_age,
            "seconds_since_last_successful_login": last_success_age,
            "is_new_device": int(row["device_id"] not in self.known_devices),
            "is_new_ip": int(row["source_ip"] not in self.known_ips),
            "is_new_country": int(row["country"] not in self.known_countries),
            "country_changed_since_last_success": int(
                self.last_successful_login_country is not None
                and row["country"] != self.last_successful_login_country
            ),
            "prior_login_attempts_15m": login_attempts_15m,
            "prior_successful_logins_24h": successful_logins_24h,
            "prior_privilege_changes_24h": privilege_changes_24h,
            "prior_sensitive_access_24h": sensitive_access_24h,
            "prior_distinct_ips_24h": len(recent_ips),
            "prior_distinct_countries_24h": len(recent_countries),
        }
        for minutes in FAILURE_WINDOWS:
            values[f"prior_failed_logins_{minutes}m"] = sum(
                age < minutes * 60 for age in failed_login_ages
            )
        return values

    def update(self, row: dict, now: pd.Timestamp) -> None:
        """Store observation after its timestamp group's features were computed."""
        self.seen_count += 1
        self.known_devices.add(row["device_id"])
        self.known_ips.add(row["source_ip"])
        self.known_countries.add(row["country"])
        self.last_event_timestamp = now
        if row["event_type"] == "login" and row["outcome"] == "success":
            self.last_successful_login_at = now
            self.last_successful_login_country = row["country"]
        self.recent_events.append(
            HistoricalEvent(
                timestamp=now,
                event_type=row["event_type"],
                outcome=row["outcome"],
                source_ip=row["source_ip"],
                country=row["country"],
                resource_id=row["resource_id"],
            )
        )
