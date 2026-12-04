"""Descriptive-only statistics. Unverified rows are never counted as negatives."""

import pandas as pd


def summarize(events: pd.DataFrame, feats: pd.DataFrame, labels: pd.DataFrame) -> dict:
    statuses = labels.set_index("event_id")["label_status"].reindex(events.event_id)
    if statuses.isna().any():
        raise ValueError("Partial labels do not match event IDs")
    failures = events["outcome"].isin(("Fail", "Failure"))
    per_user = events.groupby("source_user", sort=False).size().sort_values(ascending=False)
    volume = events.groupby("time_seconds", sort=False).size()
    candidates = feats.merge(labels, on="event_id", how="left", validate="one_to_one")
    pos = candidates.loc[candidates.label_status.eq("redteam_key_match")]
    return {
        "events": int(len(events)),
        "candidate_key_match_rows": int((statuses == "redteam_key_match").sum()),
        "unverified_rows_not_benign": int((statuses == "unverified").sum()),
        "observed_failure_events": int(failures.sum()),
        "observed_success_events": int((events.outcome == "Success").sum()),
        "unique_source_users": int(events.source_user.nunique()),
        "unique_source_computers": int(events.source_computer.nunique()),
        "unique_destination_computers": int(events.destination_computer.nunique()),
        "distinct_user_source_destination_edges": int(events[["source_user", "source_computer", "destination_computer"]].drop_duplicates().shape[0]),
        "observed_time_min_seconds": int(events.time_seconds.min()),
        "observed_time_max_seconds": int(events.time_seconds.max()),
        "time_seconds_covered_as_elapsed_span": int(events.time_seconds.max() - events.time_seconds.min()),
        "peak_observed_events_in_one_second": int(volume.max()),
        "max_events_for_one_user_in_sample": int(per_user.iloc[0]),
        "rows_without_previously_observed_user_history": int((feats.has_observed_user_history == 0).sum()),
        "candidate_context": [
            {k: (int(v) if isinstance(v, (int, float)) and float(v).is_integer() else v)
             for k, v in row.items() if k != "label_status"}
            for row in pos.to_dict(orient="records")
        ],
        "no_negative_ground_truth": True,
        "history_is_left_censored": True,
    }
