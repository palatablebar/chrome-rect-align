"""Data contracts and errors for SQLite WAL rectifier checkpoint persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from chrome_rect_align.burn_edge_arbiter.schemas import TankBurnReport
from chrome_rect_align.plating_grad_sched.schemas import RectifierStepUpdate
from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator


class CheckpointStoreError(Exception):
    """Base error for rectifier checkpoint database operations."""


class OptimisticLockError(CheckpointStoreError):
    """Raised when expected_state_version does not match the persisted checkpoint."""


class BatchLockTimeoutError(CheckpointStoreError):
    """Raised when the bounded write-lock wait deadline elapses under contention."""


class CommitConflictError(CheckpointStoreError):
    """Raised when a commit_key is replayed with a conflicting payload digest."""


class RuleVersionNotFoundError(CheckpointStoreError):
    """Raised when switching or rolling back to an unknown rule_version."""


class CommitNotFoundError(CheckpointStoreError):
    """Raised when retracting an unknown or already-retracted commit_key."""


@dataclass(frozen=True)
class BathRuleVersion:
    """Persisted chromic-acid plating bath formula version record."""

    rule_version: int
    target_cd_ma: float
    max_cd_delta: float
    burn_threshold: float
    max_grad_norm: float
    learning_rate: float
    status: str
    created_at_ms: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JigCommitRecord:
    """Idempotent ledger entry for one committed jig batch."""

    commit_key: str
    tank_id: str
    rule_version: int
    watermark_ms: int
    sample_count: int
    active_count: int
    payload_digest: str
    status: str
    retracted: bool
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TankCheckpointRecord:
    """Version-isolated persisted tank checkpoint including serialized Decimal accumulator."""

    tank_id: str
    rule_version: int
    state_version: int
    watermark_ms: int
    active_count: int
    masked_count: int
    mean_cd: str
    std_cd: str
    grad_norm: str
    burn_quarantined: int
    accumulator: TankCellAccumulator
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("accumulator", None)
        return data


@dataclass(frozen=True)
class CommitOutcome:
    """Result of an atomic idempotent tank checkpoint commit."""

    commit_key: str
    idempotent_replay: bool
    checkpoint: TankCheckpointRecord


@dataclass(frozen=True)
class JigBatchCommitRecord:
    """Idempotent ledger entry for one atomic multi-tank jig batch submission."""

    batch_commit_key: str
    rule_version: int
    watermark_ms: int
    tank_count: int
    sample_count: int
    active_count: int
    payload_digest: str
    status: str
    retracted: bool
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TankBatchPlan:
    """Precomputed per-tank deltas for one atomic batch commit."""

    tank_id: str
    commit_key: str
    watermark_ms: int
    sample_count: int
    payload_digest: str
    delta_accum: TankCellAccumulator
    grad_update: RectifierStepUpdate
    burn_report: TankBurnReport
    expected_state_version: int | None = None


@dataclass(frozen=True)
class JigBatchCommitOutcome:
    """Result of an all-or-nothing multi-tank batch commit."""

    batch_commit_key: str
    idempotent_replay: bool
    lock_wait_ms: int
    tank_outcomes: tuple[CommitOutcome, ...]

    @property
    def checkpoints(self) -> tuple[TankCheckpointRecord, ...]:
        return tuple(outcome.checkpoint for outcome in self.tank_outcomes)


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of activating or rolling back bath_rule_versions."""

    previous_version: int
    active_version: int
    active_rule: BathRuleVersion
    isolated_checkpoint_count: int
