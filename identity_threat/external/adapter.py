"""Native LANL 9-field schema with optional interoperability mapping.

Do NOT synthesize IP address, geographic position, MFA outcome or privilege
changes. Those fields simply do not exist in this dataset.
"""

import pandas as pd

REQUIRED = {
    "event_id", "time_seconds", "source_user", "destination_user",
    "source_computer", "destination_computer", "authentication_type", "logon_type",
    "authentication_orientation", "outcome",
}


def validate_native(events: pd.DataFrame) -> dict:
    if set(events.columns) != REQUIRED:
        raise ValueError(f"LANL native schema mismatch: {sorted(set(events.columns) ^ REQUIRED)}")
    if events.empty or events["event_id"].duplicated().any():
        raise ValueError("LANL frame must be nonempty with unique event IDs")
    if not pd.to_numeric(events["time_seconds"]).is_monotonic_increasing:
        raise ValueError("LANL input must be chronological")
    invalid_outcomes = set(events["outcome"]) - {"Success", "Fail", "Failure"}
    if invalid_outcomes:
        raise ValueError(f"Unsupported outcome labels: {sorted(invalid_outcomes)}")
    return {"rows": len(events), "users": int(events["source_user"].nunique()),
            "hosts": int(pd.concat([events["source_computer"],events["destination_computer"]]).nunique()),
            "missing_auth_type": int((events["authentication_type"] == "?").sum()),
            "missing_logon_type": int((events["logon_type"] == "?").sum())}


def coverage_profile() -> dict:
    return {
        "observed": ["time_seconds", "source_user", "destination_user", "source_computer",
                     "destination_computer", "authentication_type", "logon_type",
                     "authentication_orientation", "outcome"],
        "unavailable_from_lanl_auth": ["source_ip", "country", "mfa_result", "device_posture",
                 "privilege_change", "approval_context", "actual_wall_clock_time"],
        "policy": "Never fabricate unavailable telemetry to satisfy v1 synthetic schema.",
        "feature_schema": "LANL_AUTH_V1; incompatible with synthetic v1 model artifacts",
    }
