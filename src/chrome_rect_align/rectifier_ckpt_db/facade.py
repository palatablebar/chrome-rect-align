"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic locking and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from chrome_rect_align.burn_edge_arbiter.schemas import TankBurnReport
from chrome_rect_align.plating_grad_sched.schemas import RectifierStepUpdate
from chrome_rect_align.tank_cell_reducer.facade import (
    empty_accumulator,
    merge_accumulators,
    retract_accumulator,
    summarize_accumulator,
)
from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator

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

_SCHEMA_STMTS = (
    """CREATE TABLE IF NOT EXISTS bath_rule_versions (
        rule_version INTEGER PRIMARY KEY, target_cd_ma REAL NOT NULL, max_cd_delta REAL NOT NULL,
        burn_threshold REAL NOT NULL, max_grad_norm REAL NOT NULL, learning_rate REAL NOT NULL,
        status TEXT NOT NULL, created_at_ms INTEGER NOT NULL, note TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS jig_commits (
        commit_key TEXT PRIMARY KEY, tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, sample_count INTEGER NOT NULL, active_count INTEGER NOT NULL,
        payload_digest TEXT NOT NULL, status TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
        delta_accum_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS jig_batch_ledger (
        batch_commit_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, watermark_ms INTEGER NOT NULL,
        tank_count INTEGER NOT NULL, sample_count INTEGER NOT NULL, active_count INTEGER NOT NULL,
        payload_digest TEXT NOT NULL, status TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
        committed_at_ms INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS tank_checkpoints (
        tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL, state_version INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL,
        mean_cd TEXT NOT NULL, std_cd TEXT NOT NULL, grad_norm TEXT NOT NULL,
        burn_quarantined INTEGER NOT NULL, accum_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL,
        PRIMARY KEY (tank_id, rule_version))""",
)


def _now_ms() -> int:
    return int(time.time() * 1000)


class RectifierCheckpointStore:
    """Thread-safe SQLite WAL store for rule versions, commits, and tank checkpoints."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        lock_wait_timeout_ms: float = 5_000.0,
    ) -> None:
        self._db_path = str(db_path)
        if lock_wait_timeout_ms < 0.0:
            raise ValueError("lock_wait_timeout_ms must be non-negative")
        self._lock_wait_timeout_ms = float(lock_wait_timeout_ms)
        self._last_lock_wait_ms = 0
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._write_tx() as cur:
            for stmt in _SCHEMA_STMTS:
                cur.execute(stmt)
            row = cur.execute("SELECT COUNT(*) AS cnt FROM bath_rule_versions").fetchone()
            if row is not None and int(row["cnt"]) == 0:
                cur.execute(
                    "INSERT INTO bath_rule_versions VALUES (?,?,?,?,?,?,?,?,?)",
                    (1, 100_000_000.0, 50.0, 3.2, 2.0, 0.25, "ACTIVE", _now_ms(), "default bath recipe"),
                )

    @property
    def lock_wait_timeout_ms(self) -> float:
        """Bounded deadline for acquiring the serialized write lock under contention."""
        return self._lock_wait_timeout_ms

    @contextmanager
    def _write_tx(self, timeout_ms: float | None = None) -> Iterator[sqlite3.Cursor]:
        deadline = self._lock_wait_timeout_ms if timeout_ms is None else max(0.0, float(timeout_ms))
        wait_started = time.perf_counter()
        acquired = self._lock.acquire(blocking=True, timeout=deadline / 1000.0)
        if not acquired:
            raise BatchLockTimeoutError(
                f"Write lock wait exceeded deadline of {deadline:.0f} ms; batch rejected for field resubmission"
            )
        self._last_lock_wait_ms = int((time.perf_counter() - wait_started) * 1000.0)
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]) if row is not None else "unknown"

    @staticmethod
    def _to_rule(r: sqlite3.Row) -> BathRuleVersion:
        return BathRuleVersion(
            int(r["rule_version"]), float(r["target_cd_ma"]), float(r["max_cd_delta"]),
            float(r["burn_threshold"]), float(r["max_grad_norm"]), float(r["learning_rate"]),
            str(r["status"]), int(r["created_at_ms"]), str(r["note"]),
        )

    @staticmethod
    def _to_ckpt(r: sqlite3.Row) -> TankCheckpointRecord:
        return TankCheckpointRecord(
            str(r["tank_id"]), int(r["rule_version"]), int(r["state_version"]),
            int(r["watermark_ms"]), int(r["active_count"]), int(r["masked_count"]),
            str(r["mean_cd"]), str(r["std_cd"]), str(r["grad_norm"]), int(r["burn_quarantined"]),
            TankCellAccumulator.from_dict(json.loads(str(r["accum_json"]))), int(r["updated_at_ms"]),
        )

    @staticmethod
    def _to_commit(r: sqlite3.Row) -> JigCommitRecord:
        return JigCommitRecord(
            str(r["commit_key"]), str(r["tank_id"]), int(r["rule_version"]), int(r["watermark_ms"]),
            int(r["sample_count"]), int(r["active_count"]), str(r["payload_digest"]),
            str(r["status"]), bool(int(r["retracted"])), int(r["committed_at_ms"]),
        )

    def _fetch_ckpt_row(self, cur: sqlite3.Cursor, tank_id: str, rule_version: int) -> sqlite3.Row | None:
        return cur.execute("SELECT * FROM tank_checkpoints WHERE tank_id=? AND rule_version=?", (tank_id, rule_version)).fetchone()

    def get_active_rule(self) -> BathRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bath_rule_versions WHERE status='ACTIVE' ORDER BY rule_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuleVersionNotFoundError("No ACTIVE bath_rule_versions entry found")
            return self._to_rule(row)

    def list_rule_versions(self) -> tuple[BathRuleVersion, ...]:
        with self._lock:
            return tuple(self._to_rule(r) for r in self._conn.execute("SELECT * FROM bath_rule_versions ORDER BY rule_version ASC").fetchall())

    def register_rule_version(
        self, *, rule_version: int, target_cd_ma: float, max_cd_delta: float,
        burn_threshold: float, max_grad_norm: float, learning_rate: float, activate: bool = True, note: str = "",
    ) -> BathRuleVersion:
        now_ms, status = _now_ms(), ("ACTIVE" if activate else "RETIRED")
        with self._write_tx() as cur:
            if activate:
                cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute("INSERT INTO bath_rule_versions VALUES (?,?,?,?,?,?,?,?,?)",
                        (rule_version, target_cd_ma, max_cd_delta, burn_threshold, max_grad_norm, learning_rate, status, now_ms, note))
        return BathRuleVersion(rule_version, target_cd_ma, max_cd_delta, burn_threshold, max_grad_norm, learning_rate, status, now_ms, note)

    def rollback_rule_version(self, target_version: int) -> RollbackOutcome:
        with self._write_tx() as cur:
            prev_row = cur.execute("SELECT rule_version FROM bath_rule_versions WHERE status='ACTIVE' LIMIT 1").fetchone()
            prev_ver = int(prev_row["rule_version"]) if prev_row is not None else 0
            if cur.execute("SELECT 1 FROM bath_rule_versions WHERE rule_version=?", (target_version,)).fetchone() is None:
                raise RuleVersionNotFoundError(f"Unknown bath_rule_versions id: {target_version}")
            cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute("UPDATE bath_rule_versions SET status='ACTIVE' WHERE rule_version=?", (target_version,))
            iso = cur.execute("SELECT COUNT(*) AS cnt FROM tank_checkpoints WHERE rule_version!=?", (target_version,)).fetchone()
            active_row = cur.execute("SELECT * FROM bath_rule_versions WHERE rule_version=?", (target_version,)).fetchone()
            assert active_row is not None
            return RollbackOutcome(prev_ver, target_version, self._to_rule(active_row), int(iso["cnt"]) if iso else 0)

    def get_checkpoint(self, tank_id: str, rule_version: int | None = None) -> TankCheckpointRecord | None:
        ver = rule_version if rule_version is not None else self.get_active_rule().rule_version
        with self._lock:
            row = self._conn.execute("SELECT * FROM tank_checkpoints WHERE tank_id=? AND rule_version=?", (tank_id, ver)).fetchone()
            return self._to_ckpt(row) if row is not None else None

    def list_checkpoints(self, rule_version: int | None = None) -> tuple[TankCheckpointRecord, ...]:
        ver = rule_version if rule_version is not None else self.get_active_rule().rule_version
        with self._lock:
            return tuple(self._to_ckpt(r) for r in self._conn.execute("SELECT * FROM tank_checkpoints WHERE rule_version=? ORDER BY tank_id ASC", (ver,)).fetchall())

    def list_commits(self, limit: int = 50) -> tuple[JigCommitRecord, ...]:
        with self._lock:
            return tuple(self._to_commit(r) for r in self._conn.execute("SELECT * FROM jig_commits ORDER BY committed_at_ms DESC, commit_key DESC LIMIT ?", (max(1, limit),)).fetchall())

    @staticmethod
    def _to_batch_commit(r: sqlite3.Row) -> JigBatchCommitRecord:
        return JigBatchCommitRecord(
            str(r["batch_commit_key"]), int(r["rule_version"]), int(r["watermark_ms"]),
            int(r["tank_count"]), int(r["sample_count"]), int(r["active_count"]),
            str(r["payload_digest"]), str(r["status"]), bool(int(r["retracted"])), int(r["committed_at_ms"]),
        )

    def _apply_tank_plan(
        self, cur: sqlite3.Cursor, plan: TankBatchPlan, now_ms: int
    ) -> CommitOutcome:
        """Idempotency + optimistic-lock check + checkpoint upsert for one tank, inside a tx."""
        commit_key = plan.commit_key
        existing = cur.execute("SELECT * FROM jig_commits WHERE commit_key=?", (commit_key,)).fetchone()
        if existing is not None:
            if str(existing["payload_digest"]) != plan.payload_digest:
                raise CommitConflictError(f"commit_key={commit_key} replayed with mismatched payload_digest")
            ckpt_row = self._fetch_ckpt_row(cur, plan.tank_id, int(existing["rule_version"]))
            if ckpt_row is None:
                raise CheckpointStoreError("Checkpoint missing for idempotent commit")
            return CommitOutcome(commit_key, True, self._to_ckpt(ckpt_row))

        rule_version = plan.delta_accum.rule_version
        ckpt_row = self._fetch_ckpt_row(cur, plan.tank_id, rule_version)
        current_ver = int(ckpt_row["state_version"]) if ckpt_row is not None else 0
        if plan.expected_state_version is not None and current_ver != plan.expected_state_version:
            raise OptimisticLockError(
                f"Optimistic lock mismatch for {plan.tank_id}@v{rule_version}: "
                f"expected={plan.expected_state_version}, actual={current_ver}"
            )

        base_acc = (
            empty_accumulator(plan.tank_id, rule_version)
            if ckpt_row is None
            else TankCellAccumulator.from_dict(json.loads(str(ckpt_row["accum_json"])))
        )
        merged = merge_accumulators(base_acc, plan.delta_accum)
        summary = summarize_accumulator(merged)
        prev_q = int(ckpt_row["burn_quarantined"]) if ckpt_row is not None else 0
        prev_wm = int(ckpt_row["watermark_ms"]) if ckpt_row is not None else 0

        cur.execute("INSERT INTO jig_commits VALUES (?,?,?,?,?,?,?,?,0,?,?)",
                    (commit_key, plan.tank_id, rule_version, plan.watermark_ms, plan.sample_count,
                     plan.delta_accum.active_count, plan.payload_digest, "COMMITTED",
                     json.dumps(plan.delta_accum.to_dict(), sort_keys=True), now_ms))
        cur.execute(
            """INSERT INTO tank_checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(tank_id, rule_version) DO UPDATE SET state_version=excluded.state_version,
               watermark_ms=excluded.watermark_ms, active_count=excluded.active_count, masked_count=excluded.masked_count,
               mean_cd=excluded.mean_cd, std_cd=excluded.std_cd, grad_norm=excluded.grad_norm,
               burn_quarantined=excluded.burn_quarantined, accum_json=excluded.accum_json, updated_at_ms=excluded.updated_at_ms""",
            (plan.tank_id, rule_version, current_ver + 1, max(prev_wm, plan.watermark_ms), merged.active_count,
             merged.masked_count, summary.mean_cd_str, summary.std_cd_str,
             f"{plan.grad_update.grad_norm:.12f}", prev_q + plan.burn_report.quarantined_count,
             json.dumps(merged.to_dict(), sort_keys=True), now_ms),
        )
        saved = self._fetch_ckpt_row(cur, plan.tank_id, rule_version)
        assert saved is not None
        return CommitOutcome(commit_key, False, self._to_ckpt(saved))

    def commit_tank_batch(
        self, *, commit_key: str, tank_id: str, rule_version: int, watermark_ms: int, sample_count: int,
        payload_digest: str, delta_accum: TankCellAccumulator, grad_update: RectifierStepUpdate,
        burn_report: TankBurnReport, expected_state_version: int | None = None,
    ) -> CommitOutcome:
        now_ms = _now_ms()
        plan = TankBatchPlan(
            tank_id=tank_id, commit_key=commit_key, watermark_ms=watermark_ms, sample_count=sample_count,
            payload_digest=payload_digest, delta_accum=delta_accum, grad_update=grad_update,
            burn_report=burn_report, expected_state_version=expected_state_version,
        )
        with self._write_tx() as cur:
            return self._apply_tank_plan(cur, plan, now_ms)

    def commit_jig_batch(
        self,
        *,
        batch_commit_key: str,
        rule_version: int,
        watermark_ms: int,
        payload_digest: str,
        tank_plans: Sequence[TankBatchPlan],
    ) -> JigBatchCommitOutcome:
        """Atomically commit every tank of one batch in a single serialized transaction.

        All-or-nothing semantics: an optimistic-lock mismatch or a digest conflict
        on any single tank rolls back every tank, so checkpoints never retain a
        half-applied batch and rectifier outputs stay aligned with durable state.
        A replay of the same ``batch_commit_key`` with an identical digest returns
        the stored ledger entry and current checkpoints without re-applying deltas.
        """
        if not tank_plans:
            raise ValueError("tank_plans must contain at least one tank")
        tank_ids = [plan.tank_id for plan in tank_plans]
        if len(set(tank_ids)) != len(tank_ids):
            raise ValueError("tank_plans must not contain duplicate tank_id entries")
        now_ms = _now_ms()
        with self._write_tx() as cur:
            lock_wait_ms = self._last_lock_wait_ms
            existing_batch = cur.execute(
                "SELECT * FROM jig_batch_ledger WHERE batch_commit_key=?", (batch_commit_key,)
            ).fetchone()
            if existing_batch is not None:
                if str(existing_batch["payload_digest"]) != payload_digest:
                    raise CommitConflictError(
                        f"batch_commit_key={batch_commit_key} replayed with mismatched payload_digest"
                    )
                outcomes: list[CommitOutcome] = []
                for plan in tank_plans:
                    row = cur.execute(
                        "SELECT * FROM jig_commits WHERE commit_key=?", (plan.commit_key,)
                    ).fetchone()
                    if row is None:
                        raise CheckpointStoreError(
                            f"Batch ledger entry exists but tank commit {plan.commit_key} is missing"
                        )
                    ckpt_row = self._fetch_ckpt_row(cur, plan.tank_id, int(row["rule_version"]))
                    if ckpt_row is None:
                        raise CheckpointStoreError("Checkpoint missing for idempotent batch commit")
                    outcomes.append(CommitOutcome(plan.commit_key, True, self._to_ckpt(ckpt_row)))
                return JigBatchCommitOutcome(batch_commit_key, True, lock_wait_ms, tuple(outcomes))

            # Validate every tank before any write: a single conflict aborts the whole batch.
            for plan in tank_plans:
                row = cur.execute(
                    "SELECT 1 FROM jig_commits WHERE commit_key=? AND payload_digest!=?",
                    (plan.commit_key, plan.payload_digest),
                ).fetchone()
                if row is not None:
                    raise CommitConflictError(
                        f"commit_key={plan.commit_key} replayed with mismatched payload_digest"
                    )
                ckpt_row = self._fetch_ckpt_row(cur, plan.tank_id, rule_version)
                current_ver = int(ckpt_row["state_version"]) if ckpt_row is not None else 0
                if plan.expected_state_version is not None and current_ver != plan.expected_state_version:
                    raise OptimisticLockError(
                        f"Optimistic lock mismatch for {plan.tank_id}@v{rule_version}: "
                        f"expected={plan.expected_state_version}, actual={current_ver}"
                    )

            applied = [self._apply_tank_plan(cur, plan, now_ms) for plan in tank_plans]
            cur.execute(
                "INSERT INTO jig_batch_ledger VALUES (?,?,?,?,?,?,?,?,0,?)",
                (batch_commit_key, rule_version, watermark_ms, len(tank_plans),
                 sum(plan.sample_count for plan in tank_plans),
                 sum(plan.delta_accum.active_count for plan in tank_plans),
                 payload_digest, "COMMITTED", now_ms),
            )
            return JigBatchCommitOutcome(batch_commit_key, False, lock_wait_ms, tuple(applied))

    def get_batch_commit(self, batch_commit_key: str) -> JigBatchCommitRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jig_batch_ledger WHERE batch_commit_key=?", (batch_commit_key,)
            ).fetchone()
            return self._to_batch_commit(row) if row is not None else None

    def list_batch_commits(self, limit: int = 50) -> tuple[JigBatchCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jig_batch_ledger ORDER BY committed_at_ms DESC, batch_commit_key DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            return tuple(self._to_batch_commit(r) for r in rows)

    def retract_commit(self, commit_key: str) -> TankCheckpointRecord:
        now_ms = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM jig_commits WHERE commit_key=?", (commit_key,)).fetchone()
            if row is None or int(row["retracted"]) == 1:
                raise CommitNotFoundError(f"Commit {commit_key} not found or already retracted")
            tank_id, rule_ver = str(row["tank_id"]), int(row["rule_version"])
            ckpt_row = self._fetch_ckpt_row(cur, tank_id, rule_ver)
            if ckpt_row is None:
                raise CheckpointStoreError(f"Checkpoint missing for {tank_id}@v{rule_ver}")
            updated_acc = retract_accumulator(
                TankCellAccumulator.from_dict(json.loads(str(ckpt_row["accum_json"]))),
                TankCellAccumulator.from_dict(json.loads(str(row["delta_accum_json"]))),
            )
            summary = summarize_accumulator(updated_acc)
            cur.execute("UPDATE jig_commits SET retracted=1, status='RETRACTED' WHERE commit_key=?", (commit_key,))
            cur.execute(
                "UPDATE tank_checkpoints SET state_version=?, active_count=?, masked_count=?, mean_cd=?, std_cd=?, accum_json=?, updated_at_ms=? WHERE tank_id=? AND rule_version=?",
                (int(ckpt_row["state_version"]) + 1, updated_acc.active_count, updated_acc.masked_count,
                 summary.mean_cd_str, summary.std_cd_str, json.dumps(updated_acc.to_dict(), sort_keys=True), now_ms, tank_id, rule_ver),
            )
            saved = self._fetch_ckpt_row(cur, tank_id, rule_ver)
            assert saved is not None
            return self._to_ckpt(saved)
