"""Pre-specified, transparent rules: a baseline, not learned ML.

Each flag is determined using only event-time engineered features.
Rule criteria are set a priori and intentionally NOT tuned on validation.
"""

import numpy as np
import pandas as pd

REQUIRED = frozenset({
    "is_failed_login", "prior_failed_logins_5m", "is_new_device",
    "country_changed_since_last_success", "is_login", "prior_privilege_changes_24h",
    "is_sensitive_resource", "prior_login_attempts_15m", "is_new_ip",
})


def rule_flags(features: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(features.columns)
    if missing:
        raise ValueError(f"Missing rule inputs: {sorted(missing)}")
    # Conservative combined conditions; a single new device is not enough.
    return pd.DataFrame({
        "repeated_login_failures": ((features.is_failed_login == 1) &
                                    (features.prior_failed_logins_5m >= 3)).astype(int),
        "possible_account_takeover": ((features.is_login == 1) &
                                      (features.is_new_device == 1) &
                                      (features.country_changed_since_last_success == 1)).astype(int),
        "privilege_change_followup": ((features.is_sensitive_resource == 1) &
                                     (features.prior_privilege_changes_24h >= 1)).astype(int),
        "rapid_new_ip_activity": ((features.is_new_ip == 1) &
                                  (features.prior_login_attempts_15m >= 4)).astype(int),
    }, index=features.index)


def rule_score(features: pd.DataFrame) -> np.ndarray:
    """Continuous-integer score (0–4). Alarm if score >= 1 (fixed policy)."""
    return rule_flags(features).sum(axis=1).to_numpy(dtype=float)
