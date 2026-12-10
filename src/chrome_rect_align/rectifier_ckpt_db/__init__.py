"""Public facade for SQLite WAL rectifier rule-version and checkpoint persistence."""

from .facade import RectifierCheckpointStore
from .schemas import (
    BathRuleVersion,
    BatchLockTimeoutError,
    CheckpointStoreError,
    CommitConflictError,
    CommitNotFoundError,
    CommitOutcome,
    JigBatchCommitOutcome,
    JigBatchCommitRecord,
    JigCommitRecord,
    OptimisticLockError,
    RollbackOutcome,
    RuleVersionNotFoundError,
    TankBatchPlan,
    TankCheckpointRecord,
)

__all__ = [
    "CheckpointStoreError",
    "OptimisticLockError",
    "BatchLockTimeoutError",
    "CommitConflictError",
    "RuleVersionNotFoundError",
    "CommitNotFoundError",
    "BathRuleVersion",
    "JigCommitRecord",
    "JigBatchCommitRecord",
    "TankCheckpointRecord",
    "CommitOutcome",
    "JigBatchCommitOutcome",
    "TankBatchPlan",
    "RollbackOutcome",
    "RectifierCheckpointStore",
]
