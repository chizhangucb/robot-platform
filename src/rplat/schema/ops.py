"""Safety and operations: start token, exception, cost entry, feature status."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from rplat.schema.base import Model, Name, Record, Ref, Text, TimeNs, now
from rplat.schema.vocab import CostKind


class StartToken(Record):
    """Proof that a person physically at the station gave the start. Real motion needs one (ADR 0005)."""

    KIND = "start_token"
    station_id: Ref("sta")
    member_id: Ref("mem")  # the person at the station
    session_id: Ref("ses") | None = None
    method: Name  # how presence was shown, such as station_button
    issued_at_ns: TimeNs
    expires_at_ns: TimeNs

    @model_validator(mode="after")
    def _window(self) -> "StartToken":
        if self.expires_at_ns <= self.issued_at_ns:
            raise ValueError("a start token expires after it is issued")
        return self


class CheckException(Record):
    """A skipped check, with who skipped it and why. What it covers is excluded from clean comparisons."""

    KIND = "exception"
    check: Name
    skipped_by: Ref("mem")
    reason: Text
    approved_by: Ref("mem") | None = None
    station_id: Ref("sta") | None = None
    session_id: Ref("ses") | None = None
    episode_id: Ref("ep") | None = None
    trial_id: Ref("tr") | None = None

    @model_validator(mode="after")
    def _scope(self) -> "CheckException":
        if not any((self.station_id, self.session_id, self.episode_id, self.trial_id)):
            raise ValueError("an exception needs a scope: station, session, episode or trial")
        return self

    @property
    def excludes_from_clean_comparisons(self) -> bool:
        return True


class CostEntry(Record):
    """One line of the cost ledger: an estimate or an actual, in exact decimal money."""

    KIND = "cost_entry"
    kind: CostKind
    amount: Annotated[Decimal, Field(ge=0)]
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] = "USD"
    provider: Name
    resource: Name  # the paid thing, tracked until it is shut down
    basis: str = ""  # for estimates: measured throughput or a guess, labeled as such
    training_job_id: Ref("job") | None = None
    experiment_id: Ref("exp") | None = None
    recorded_by: Ref("mem") | None = None
    note: str = ""


class Proof(Model):
    evidence: Text  # PR, CI run, test name or bench runbook
    by: Ref("mem")
    at: datetime = Field(default_factory=now)
    session_id: Ref("ses") | None = None  # the bench session, for hardware-proven


class FeatureStatus(Record):
    """A feature's two labels for done, kept apart (ADR 0006). Hardware-proven needs a bench session."""

    KIND = "feature_status"
    feature: Name
    sim_proven: Proof | None = None
    hardware_proven: Proof | None = None

    @model_validator(mode="after")
    def _bench(self) -> "FeatureStatus":
        if self.hardware_proven is not None and self.hardware_proven.session_id is None:
            raise ValueError("hardware-proven needs the bench session id")
        return self
