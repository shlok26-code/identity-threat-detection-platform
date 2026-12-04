"""Streaming equivalent of Step 14's within-window 20-feature engine.

Same-second events see precisely the same previous context; warmup rows update
state but are never written to the analysis output. No labels enter this class.
"""
from identity_threat.external.behavior.features import ContextState, _prune

META = ("event_id", "time_seconds", "source_user", "window_id")
FEATURES = (
    "is_failure", "is_machine_account", "is_network_logon",
    "auth_type_missing", "logon_type_missing", "has_observed_user_history",
    "observed_prior_user_events", "seconds_since_last_observed_user_event",
    "observed_prior_user_events_short", "observed_prior_user_events_long",
    "observed_prior_user_failures_short", "observed_prior_user_failures_long",
    "observed_prior_edge_events_long", "observed_prior_source_failures_short",
    "observed_distinct_sources_for_user", "observed_distinct_destinations_for_user",
    "is_first_observed_source_for_user", "is_first_observed_destination_for_user",
    "is_first_observed_edge_for_user", "history_left_censored",
)


class StreamingFeatureEngine:
    def __init__(self, short: int, long: int):
        if not 0 < short < long:
            raise ValueError("History window length invalid")
        self.short = short
        self.long = long
        self.state = ContextState()
        self.last_batch_time: int | None = None

    def consume(self, rows: list[dict], window_id: int, emit: bool) -> list[dict]:
        if not rows:
            return []
        t = int(rows[0]["time_seconds"])
        if any(int(r["time_seconds"]) != t for r in rows):
            raise ValueError("All rows in a batch must have identical timestamps")
        if self.last_batch_time is not None and t <= self.last_batch_time:
            raise ValueError("Time batches must be strictly increasing; collect all same-second rows together")
        self.last_batch_time = t
        # Prune active histories even during warmup, so the streaming engine
        # does not retain entire high-volume warmup sequences in its deques.
        for user in {r["source_user"] for r in rows}:
            _prune(self.state.users[user].recent, t, self.long)
        for edge in {(r["source_user"], r["source_computer"], r["destination_computer"]) for r in rows}:
            _prune(self.state.recent_edge[edge], t, self.long)
        for src in {r["source_computer"] for r in rows}:
            _prune(self.state.recent_source_failures[src], t, self.short)
        result = []
        if emit:
            for r in rows:
                u = self.state.users[r["source_user"]]
                src = r["source_computer"]
                dst = r["destination_computer"]
                edge = (r["source_user"], src, dst)
                _prune(u.recent, t, self.long)
                _prune(self.state.recent_edge[edge], t, self.long)
                _prune(self.state.recent_source_failures[src], t, self.short)
                feature = {
                    "event_id": r["event_id"], "time_seconds": t,
                    "source_user": r["source_user"], "window_id": window_id,
                    "is_failure": int(r["outcome"] in ("Fail", "Failure")),
                    "is_machine_account": int(r["source_user"].split("@")[0].endswith("$")),
                    "is_network_logon": int(r["logon_type"].lower() == "network"),
                    "auth_type_missing": int(r["authentication_type"] == "?"),
                    "logon_type_missing": int(r["logon_type"] == "?"),
                    "has_observed_user_history": int(u.observed > 0),
                    "observed_prior_user_events": u.observed,
                    "seconds_since_last_observed_user_event": -1 if u.last_t is None else t - u.last_t,
                    "observed_prior_user_events_short": sum(ts > t-self.short for ts, _ in u.recent),
                    "observed_prior_user_events_long": len(u.recent),
                    "observed_prior_user_failures_short": sum(ts > t-self.short and f for ts, f in u.recent),
                    "observed_prior_user_failures_long": sum(f for _, f in u.recent),
                    "observed_prior_edge_events_long": len(self.state.recent_edge[edge]),
                    "observed_prior_source_failures_short": len(self.state.recent_source_failures[src]),
                    "observed_distinct_sources_for_user": len(u.seen_sources),
                    "observed_distinct_destinations_for_user": len(u.seen_destinations),
                    "is_first_observed_source_for_user": int(src not in u.seen_sources),
                    "is_first_observed_destination_for_user": int(dst not in u.seen_destinations),
                    "is_first_observed_edge_for_user": int((src, dst) not in u.seen_edges),
                    "history_left_censored": 1,
                }
                result.append(feature)
        # State update is intentionally deferred until all same-second feature rows are computed.
        for r in rows:
            src = r["source_computer"]
            dst = r["destination_computer"]
            u = self.state.users[r["source_user"]]
            u.observed += 1
            u.last_t = t
            u.seen_sources.add(src)
            u.seen_destinations.add(dst)
            u.seen_edges.add((src, dst))
            u.recent.append((t, r["outcome"] in ("Fail", "Failure")))
            self.state.recent_edge[(r["source_user"], src, dst)].append(t)
            if r["outcome"] in ("Fail", "Failure"):
                self.state.recent_source_failures[src].append(t)
        return result
