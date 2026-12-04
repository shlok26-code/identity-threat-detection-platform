"""Historical LANL-native numeric features. No labels; no fabricated telemetry.

Only strictly earlier timestamp groups contribute to historical features.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

WINDOW_15M = 900
WINDOW_1H = 3600
WINDOW_24H = 86400
METADATA = ("event_id", "time_seconds", "source_user")


@dataclass
class UserState:
    count: int = 0
    last_second: int | None = None
    seen_sources: set[str] = field(default_factory=set)
    seen_destinations: set[str] = field(default_factory=set)
    recent: deque = field(default_factory=deque)

    def features(self, row: dict) -> dict:
        t = row["time_seconds"]
        while self.recent and self.recent[0][0] <= t - WINDOW_24H:
            self.recent.popleft()
        recent = list(self.recent)
        return {
            "is_failure": int(row["outcome"] in ("Fail", "Failure")),
            "is_network_logon": int(row["logon_type"].lower() == "network"),
            "is_kerberos": int(row["authentication_type"].lower() == "kerberos"),
            "is_ntlm": int(row["authentication_type"].lower() == "ntlm"),
            "is_machine_account": int(row["source_user"].split("@")[0].endswith("$")),
            "is_local_source_destination": int(row["source_computer"] == row["destination_computer"]),
            "auth_type_unavailable": int(row["authentication_type"] == "?"),
            "logon_type_unavailable": int(row["logon_type"] == "?"),
            "has_user_history": int(self.count > 0),
            "prior_user_events": self.count,
            "seconds_since_last_user_event": -1 if self.last_second is None else t - self.last_second,
            "is_new_source_for_user": int(row["source_computer"] not in self.seen_sources),
            "is_new_destination_for_user": int(row["destination_computer"] not in self.seen_destinations),
            "prior_user_logons_15m": sum(t - e[0] < WINDOW_15M for e in recent),
            "prior_user_failures_1h": sum(t-e[0] < WINDOW_1H and e[1] for e in recent),
            "prior_user_events_24h": len(recent),
            "prior_distinct_destinations_24h": len({e[2] for e in recent}),
            "prior_distinct_sources_24h": len({e[3] for e in recent}),
        }

    def update(self, row: dict) -> None:
        t = row["time_seconds"]
        self.count += 1
        self.last_second = t
        self.seen_sources.add(row["source_computer"])
        self.seen_destinations.add(row["destination_computer"])
        self.recent.append((t, row["outcome"] in ("Fail", "Failure"),
                            row["destination_computer"], row["source_computer"]))


def build_lanl_features(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        raise ValueError("Cannot build features from empty input")
    if not events["time_seconds"].is_monotonic_increasing:
        raise ValueError("LANL input must be chronological")
    if any(x in events.columns for x in ("label_status", "is_malicious", "scenario")):
        raise ValueError("Label columns must never enter LANL feature engineering")
    states = defaultdict(UserState)
    output = []
    for second, group in events.groupby("time_seconds", sort=False):
        rows = group.to_dict(orient="records")
        for row in rows:
            item = {"event_id": row["event_id"], "time_seconds": second, "source_user": row["source_user"]}
            item.update(states[row["source_user"]].features(row))
            output.append(item)
        for row in rows:
            states[row["source_user"]].update(row)
    return pd.DataFrame.from_records(output)
