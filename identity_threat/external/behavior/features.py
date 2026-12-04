"""One-pass, time-batched observation-only features with independent window states.

Same-second events use exactly the same prior state. No labels are ever passed in.
Each separately extracted time window resets history, avoiding false continuity
through unobserved gaps. First-seen flags mean *in this extracted window* only.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

from identity_threat.external.adapter import validate_native

METADATA = ("event_id", "time_seconds", "source_user", "window_id")


@dataclass
class UserContext:
    observed: int = 0
    last_t: int | None = None
    seen_sources: set[str] = field(default_factory=set)
    seen_destinations: set[str] = field(default_factory=set)
    seen_edges: set[tuple[str, str]] = field(default_factory=set)
    recent: deque = field(default_factory=deque)  # (t, was_failure)


@dataclass
class ContextState:
    users: dict[str, UserContext] = field(default_factory=lambda: defaultdict(UserContext))
    recent_edge: dict[tuple[str, str, str], deque] = field(default_factory=lambda: defaultdict(deque))
    recent_source_failures: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))


def _prune(q: deque, t: int, seconds: int) -> None:
    while q and (q[0][0] if isinstance(q[0], tuple) else q[0]) <= t - seconds:
        q.popleft()


def build_behavior_features(events: pd.DataFrame, windows: list[tuple[int, int]], short: int, long: int) -> pd.DataFrame:
    """Return numeric contextual indicators; no labels, scenarios, scores or ML models."""
    validate_native(events)
    if any(col in events for col in ("label_status", "is_malicious", "scenario")):
        raise ValueError("No ground-truth fields allowed in feature construction")
    if not 0 < short < long:
        raise ValueError("Invalid history windows")
    output = []
    window_idx = 0
    context = ContextState()
    for t, group in events.groupby("time_seconds", sort=False):
        t = int(t)
        while window_idx < len(windows) and t > windows[window_idx][1]:
            window_idx += 1
            context = ContextState()  # Do not borrow history across extraction gaps
        if window_idx >= len(windows) or not (windows[window_idx][0] <= t <= windows[window_idx][1]):
            raise ValueError("Event outside requested windows")
        rows = group.to_dict(orient="records")
        # Compute every same-second feature BEFORE any update to any context.
        for row in rows:
            user = row["source_user"]
            src = row["source_computer"]
            dst = row["destination_computer"]
            u = context.users[user]
            edge = (user, src, dst)
            _prune(u.recent, t, long)
            _prune(context.recent_edge[edge], t, long)
            _prune(context.recent_source_failures[src], t, short)
            recent_short = sum(ts > t - short for ts, _ in u.recent)
            failure_short = sum(ts > t - short and failed for ts, failed in u.recent)
            failure_long = sum(failed for _, failed in u.recent)
            # Distinct source/destination flags are based ONLY on selected, earlier timestamp groups.
            output.append({
                "event_id": row["event_id"],
                "time_seconds": t,
                "source_user": user,
                "window_id": window_idx,
                "is_failure": int(row["outcome"] in ("Fail", "Failure")),
                "is_machine_account": int(user.split("@")[0].endswith("$")),
                "is_network_logon": int(str(row["logon_type"]).lower() == "network"),
                "auth_type_missing": int(row["authentication_type"] == "?"),
                "logon_type_missing": int(row["logon_type"] == "?"),
                "has_observed_user_history": int(u.observed > 0),
                "observed_prior_user_events": u.observed,
                "seconds_since_last_observed_user_event": -1 if u.last_t is None else t - u.last_t,
                "observed_prior_user_events_short": recent_short,
                "observed_prior_user_events_long": len(u.recent),
                "observed_prior_user_failures_short": failure_short,
                "observed_prior_user_failures_long": failure_long,
                "observed_prior_edge_events_long": len(context.recent_edge[edge]),
                "observed_prior_source_failures_short": len(context.recent_source_failures[src]),
                "observed_distinct_sources_for_user": len(u.seen_sources),
                "observed_distinct_destinations_for_user": len(u.seen_destinations),
                "is_first_observed_source_for_user": int(src not in u.seen_sources),
                "is_first_observed_destination_for_user": int(dst not in u.seen_destinations),
                "is_first_observed_edge_for_user": int((src, dst) not in u.seen_edges),
                "history_left_censored": 1,  # every window begins after unobserved events
            })
        for row in rows:
            user = row["source_user"]
            src = row["source_computer"]
            dst = row["destination_computer"]
            failed = row["outcome"] in ("Fail", "Failure")
            u = context.users[user]
            u.observed += 1
            u.last_t = t
            u.seen_sources.add(src)
            u.seen_destinations.add(dst)
            u.seen_edges.add((src, dst))
            u.recent.append((t, failed))
            context.recent_edge[(user, src, dst)].append(t)
            if failed:
                context.recent_source_failures[src].append(t)
    return pd.DataFrame.from_records(output)
