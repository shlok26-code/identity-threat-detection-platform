"""Shared contract for raw identity events and separate ground-truth labels."""
from datetime import datetime
from ipaddress import ip_address
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


EventType = Literal["login", "resource_access", "privilege_change"]
Scenario = Literal["benign", "credential_stuffing", "account_takeover", "privilege_abuse"]


class AuthenticationEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    timestamp: datetime
    user_id: str
    event_type: EventType
    source_ip: str
    country: Literal["US", "GB", "IN", "DE", "SG"]
    device_id: str
    resource_id: str
    outcome: Literal["success", "failure"]
    mfa_result: Literal["passed", "failed", "not_required", "not_applicable"]

    @field_validator("timestamp")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")
        return value

    @field_validator("source_ip")
    @classmethod
    def require_valid_ip(cls, value: str) -> str:
        ip_address(value)
        return value

    @model_validator(mode="after")
    def require_consistent_mfa(self):
        if self.event_type == "login" and self.mfa_result == "not_applicable":
            raise ValueError("login events require an MFA status")
        if self.event_type != "login" and self.mfa_result != "not_applicable":
            raise ValueError("non-login events must use 'not_applicable'")
        return self


class GroundTruthLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    is_malicious: Literal[0, 1]
    scenario: Scenario

    @model_validator(mode="after")
    def require_consistent_label(self):
        if (self.scenario != "benign") != bool(self.is_malicious):
            raise ValueError("scenario and is_malicious disagree")
        return self
