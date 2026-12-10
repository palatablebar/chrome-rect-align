"""Atomic multi-tank batch commit, rectifier drift isolation, and bounded lock wait tests."""

from __future__ import annotations

import dataclasses
import threading
import unittest

from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
)
from chrome_rect_align.plating_grad_sched import GradSchedConfig, PlatingGradScheduler
from chrome_rect_align.rectifier_ckpt_db import (
    BatchLockTimeoutError,
    CommitConflictError,
    OptimisticLockError,
    RectifierCheckpointStore,
    TankBatchPlan,
)
from chrome_rect_align.tank_cell_reducer import reduce_shard, summarize_accumulator
from chrome_rect_align.workflow import PlatingAlignmentWorkflow

WM = 10_000
TANKS = ("TANK-CR01", "TANK-CR02")


def _sanitized(samples: list[JigCurrentSample]):
    return ingest_jig_samples(samples, LoaderPolicy(watermark_ms=WM)).all_in_window


def _sample(tank: str, shard: str, idx: int, cd: float, ts: int | None = None) -> JigCurrentSample:
    return JigCurrentSample(tank, shard, f"JIG-{idx:03d}", idx, WM - 100 if ts is None else ts, cd, 55.0)


def _two_tank_batch(seed: int = 0, baseline: float = 100_000_000.0) -> list[JigCurrentSample]:
    return [
        _sample("TANK-CR01", "SHARD-A", 1 + seed, baseline + 1.0),
        _sample("TANK-CR01", "SHARD-B", 2 + seed, baseline + 3.0),
        _sample("TANK-CR02", "SHARD-A", 3 + seed, baseline - 2.0),
        _sample("TANK-CR02", "SHARD-C", 4 + seed, baseline + 5.0),
    ]


def _tank_snapshot(wf: PlatingAlignmentWorkflow, tank: str) -> dict[str, float]:
    ckpt = wf.store.get_checkpoint(tank, wf.active_rule.rule_version)
    assert ckpt is not None
    summary = summarize_accumulator(ckpt.accumulator)
    return {
        "state_version": ckpt.state_version,
        "active_count": ckpt.active_count,
        "mean_cd": summary.mean_cd,
        "std_cd": summary.std_cd,
        "grad_norm": float(ckpt.grad_norm),
    }


class TestAtomicBatchCommit(unittest.TestCase):
    """All tanks of one jig batch must commit together or roll back together."""

    def test_conflict_on_one_tank_rolls_back_every_tank(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            first = wf.align_batch(_two_tank_batch(seed=0), watermark_ms=WM, commit_key="batch-1")
            self.assertEqual(set(first.tank_results), set(TANKS))
            before_01 = _tank_snapshot(wf, "TANK-CR01")
            before_02 = _tank_snapshot(wf, "TANK-CR02")

            # TANK-CR01 moved to state_version 1; a stale expected version for that
            # single tank must reject the whole batch, leaving both tanks untouched.
            stale = {"TANK-CR01": 0, "TANK-CR02": before_02["state_version"]}
            with self.assertRaises(OptimisticLockError):
                wf.align_batch(
                    _two_tank_batch(seed=10), watermark_ms=WM,
                    commit_key="batch-2", expected_state_versions=stale,
                )

            after_01 = _tank_snapshot(wf, "TANK-CR01")
            after_02 = _tank_snapshot(wf, "TANK-CR02")
            self.assertEqual(after_01, before_01)
            self.assertEqual(after_02, before_02)

            audit = wf.get_audit_snapshot()
            # Only batch-1 landed: one batch ledger row and one jig_commits row per tank.
            self.assertEqual(audit["summary"]["batch_commit_count"], 1)
            self.assertEqual(audit["summary"]["commit_count"], 2)
        finally:
            wf.close()

    def test_digest_conflict_on_one_tank_aborts_full_batch(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            plans_a = self._plans(store, "bk", 1.0)
            outcome = store.commit_jig_batch(
                batch_commit_key="bk", rule_version=1, watermark_ms=WM,
                payload_digest="digest-a", tank_plans=plans_a,
            )
            self.assertFalse(outcome.idempotent_replay)
            self.assertEqual(len(outcome.tank_outcomes), 2)

            # Same tank commit key on the first tank but a conflicting digest.
            plans_b = self._plans(store, "bk", 9.0)
            plans_b[0] = dataclasses.replace(plans_b[0], payload_digest="tampered")
            with self.assertRaises(CommitConflictError):
                store.commit_jig_batch(
                    batch_commit_key="bk-2", rule_version=1, watermark_ms=WM,
                    payload_digest="digest-b", tank_plans=plans_b,
                )
            # Neither tank advanced past the first batch's state version.
            for tank in TANKS:
                ckpt = store.get_checkpoint(tank, 1)
                assert ckpt is not None
                self.assertEqual(ckpt.state_version, 1)
        finally:
            store.close()

    @staticmethod
    def _plans(store: RectifierCheckpointStore, key_prefix: str, offset: float) -> list[TankBatchPlan]:
        from chrome_rect_align.burn_edge_arbiter import TankBurnReport
        from chrome_rect_align.plating_grad_sched import RectifierStepUpdate

        plans = []
        for tank in TANKS:
            samples = _sanitized([
                _sample(tank, "SHARD-A", 1, 1e8 + offset),
                _sample(tank, "SHARD-B", 2, 1e8 + offset + 2.0),
            ])
            acc = reduce_shard(tank, samples, 1)
            plans.append(
                TankBatchPlan(
                    tank_id=tank, commit_key=f"{key_prefix}:{tank}", watermark_ms=WM, sample_count=2,
                    payload_digest=summarize_accumulator(acc).digest, delta_accum=acc,
                    grad_update=RectifierStepUpdate(tank, 1, 0, 2, 0.1, 0.1, 0.1, False, 0.25, -0.025),
                    burn_report=TankBurnReport(tank, 1, 2, 0, 0, 0.5, 1.0, ()),
                )
            )
        return plans

    def test_batch_replay_is_idempotent_and_does_not_reapply_deltas(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            first = wf.align_batch(_two_tank_batch(seed=0), watermark_ms=WM, commit_key="idem-1")
            replay = wf.align_batch(_two_tank_batch(seed=0), watermark_ms=WM, commit_key="idem-1")
            self.assertEqual(first.payload_digest, replay.payload_digest)
            self.assertEqual(replay.idempotent_replays, 2)
            self.assertTrue(all(r["idempotent_replay"] for r in replay.tank_results.values()))
            for tank in TANKS:
                self.assertEqual(_tank_snapshot(wf, tank)["state_version"], 1)
            ledger = wf.store.get_batch_commit("idem-1")
            assert ledger is not None
            self.assertEqual(ledger.tank_count, 2)
            self.assertFalse(ledger.retracted)
        finally:
            wf.close()


class TestRectifierDriftAfterRejection(unittest.TestCase):
    """A rejected batch must not move rectifier state; retry and later batches match a clean run."""

    def test_rejected_then_retried_batch_matches_never_rejected_path(self) -> None:
        clean = PlatingAlignmentWorkflow(":memory:")
        contended = PlatingAlignmentWorkflow(":memory:")
        try:
            clean.align_batch(_two_tank_batch(seed=0), watermark_ms=WM, commit_key="c-1")
            contended.align_batch(_two_tank_batch(seed=0), watermark_ms=WM, commit_key="c-1")

            # contended path: stale lock rejects batch-2 entirely (no rectifier advance).
            with self.assertRaises(OptimisticLockError):
                contended.align_batch(
                    _two_tank_batch(seed=10), watermark_ms=WM, commit_key="c-2",
                    expected_state_versions={"TANK-CR01": 0, "TANK-CR02": 0},
                )
            # Field resubmission of the exact same batch payload and key.
            contended.align_batch(_two_tank_batch(seed=10), watermark_ms=WM, commit_key="c-2")
            clean.align_batch(_two_tank_batch(seed=10), watermark_ms=WM, commit_key="c-2")

            # Next fresh batch must produce identical rectifier output on both paths.
            clean_out = clean.align_batch(_two_tank_batch(seed=20), watermark_ms=WM, commit_key="c-3")
            cont_out = contended.align_batch(_two_tank_batch(seed=20), watermark_ms=WM, commit_key="c-3")
            for tank in TANKS:
                self.assertEqual(
                    clean_out.tank_results[tank]["gradient"], cont_out.tank_results[tank]["gradient"]
                )
                self.assertEqual(_tank_snapshot(clean, tank), _tank_snapshot(contended, tank))
                self.assertEqual(
                    clean_out.tank_results[tank]["state_version"],
                    cont_out.tank_results[tank]["state_version"],
                )
        finally:
            clean.close()
            contended.close()

    def test_stale_rule_version_batch_rejected_then_next_batch_current_matches_clean(self) -> None:
        clean = PlatingAlignmentWorkflow(":memory:")
        stale_wf = PlatingAlignmentWorkflow(":memory:")
        try:
            for wf in (clean, stale_wf):
                wf.register_rule(
                    rule_version=2, target_cd_ma=100_000_010.0, max_cd_delta=40.0,
                    burn_threshold=2.8, max_grad_norm=1.5, learning_rate=0.2,
                )
                # Roll back to v1 so checkpoints accumulate under rule 1.
                wf.rollback_rule(1)

            v1_samples = _two_tank_batch(seed=0)
            clean.align_batch(v1_samples, watermark_ms=WM, commit_key="r-1")
            stale_wf.align_batch(v1_samples, watermark_ms=WM, commit_key="r-1")

            # Switch both to rule 2, then feed stale_wf a batch whose per-tank
            # expected versions are wrong -> whole batch rejected under new rule.
            clean.rollback_rule(2)
            stale_wf.rollback_rule(2)
            with self.assertRaises(OptimisticLockError):
                stale_wf.align_batch(
                    _two_tank_batch(seed=5), watermark_ms=WM, commit_key="r-2",
                    expected_state_versions={"TANK-CR01": 99, "TANK-CR02": 99},
                )

            clean_next = clean.align_batch(_two_tank_batch(seed=5), watermark_ms=WM, commit_key="r-2")
            stale_next = stale_wf.align_batch(_two_tank_batch(seed=5), watermark_ms=WM, commit_key="r-2")
            for tank in TANKS:
                self.assertEqual(
                    clean_next.tank_results[tank]["gradient"], stale_next.tank_results[tank]["gradient"]
                )
        finally:
            clean.close()
            stale_wf.close()

    def test_preview_commit_is_non_destructive_and_discard_keeps_step_counter(self) -> None:
        sched = PlatingGradScheduler(GradSchedConfig(rule_version=1, target_cd_ma=1e8))
        tank1 = [s for s in _sanitized(_two_tank_batch(seed=0)) if s.tank_id == "TANK-CR01"]
        sched.accumulate("TANK-CR01", tank1)
        preview = sched.preview_commit("TANK-CR01")
        # Preview twice: identical, accumulator retained, no step advancement.
        self.assertEqual(sched.preview_commit("TANK-CR01").to_dict(), preview.to_dict())
        self.assertEqual(sched.pending_tanks(), ("TANK-CR01",))

        sched.discard_pending(("TANK-CR01",))
        self.assertEqual(sched.pending_tanks(), ())
        # A fresh accumulate after rejection starts from zero; step index still 0.
        sched.accumulate("TANK-CR01", tank1)
        step = sched.advance_step("TANK-CR01")
        self.assertEqual(step.step_index, 0)
        self.assertLess(abs(step.clipped_grad - preview.clipped_grad), 1e-12)


class TestShardOrderingAndInterruptedParity(unittest.TestCase):
    """High-baseline out-of-order shards and interrupted resumes match a whole batch."""

    def test_out_of_order_shard_arrival_matches_canonical_batch(self) -> None:
        baseline = 100_000_000.0
        ordered: list[JigCurrentSample] = []
        for i, cd in enumerate((1.0, 3.0, -2.0, 5.0, 0.25, -1.5), start=1):
            ordered.append(_sample("TANK-CR01", f"SHARD-{chr(65 + i % 3)}", i, baseline + cd))
        shuffled = list(reversed(ordered))

        ref = PlatingAlignmentWorkflow(":memory:")
        scrambled = PlatingAlignmentWorkflow(":memory:")
        try:
            ref_out = ref.align_batch(ordered, watermark_ms=WM, commit_key="ord-1")
            scr_out = scrambled.align_batch(shuffled, watermark_ms=WM, commit_key="ord-2")
            ref_tank = ref_out.tank_results["TANK-CR01"]
            scr_tank = scr_out.tank_results["TANK-CR01"]
            self.assertEqual(ref_tank["summary"], scr_tank["summary"])
            self.assertEqual(ref_tank["gradient"], scr_tank["gradient"])
            self.assertEqual(_tank_snapshot(ref, "TANK-CR01"), _tank_snapshot(scrambled, "TANK-CR01"))
        finally:
            ref.close()
            scrambled.close()

    def test_interrupted_resume_converges_to_whole_batch_checkpoint(self) -> None:
        baseline = 100_000_000.0
        full = [
            _sample("TANK-CR01", "SHARD-A", 1, baseline + 1.0),
            _sample("TANK-CR01", "SHARD-A", 2, baseline + 1.5),
            _sample("TANK-CR01", "SHARD-B", 3, baseline - 2.0),
            _sample("TANK-CR01", "SHARD-B", 4, baseline + 4.0),
            _sample("TANK-CR02", "SHARD-A", 5, baseline + 0.5),
            _sample("TANK-CR02", "SHARD-C", 6, baseline - 0.75),
        ]
        whole = PlatingAlignmentWorkflow(":memory:")
        resumed = PlatingAlignmentWorkflow(":memory:")
        try:
            whole.align_batch(full, watermark_ms=WM, commit_key="full-1")

            # Interrupted run: first half lands, the second half is "resumed" later
            # as a separate micro-batch with its own commit key.
            resumed.align_batch(full[:3], watermark_ms=WM, commit_key="part-1")
            resumed.align_batch(full[3:], watermark_ms=WM, commit_key="part-2")

            for tank in TANKS:
                whole_ck = _tank_snapshot(whole, tank)
                resume_ck = _tank_snapshot(resumed, tank)
                self.assertAlmostEqual(whole_ck["mean_cd"], resume_ck["mean_cd"], delta=1e-12)
                self.assertAlmostEqual(whole_ck["std_cd"], resume_ck["std_cd"], delta=1e-12)
                self.assertEqual(whole_ck["active_count"], resume_ck["active_count"])

            # The split run consumed two durable rectifier steps per tank; the
            # rejected-batch scenario in the drift tests proves failed attempts
            # never add phantom steps.
            t1 = resumed.store.get_checkpoint("TANK-CR01", 1)
            assert t1 is not None
            self.assertEqual(t1.state_version, 2)
        finally:
            whole.close()
            resumed.close()


class TestBoundedLockWait(unittest.TestCase):
    """Contention waits up to a configured deadline then rejects instead of blocking forever."""

    def test_lock_wait_timeout_raises_and_preserves_state(self) -> None:
        store = RectifierCheckpointStore(":memory:", lock_wait_timeout_ms=300.0)
        release = threading.Event()
        holder_done = threading.Event()

        def hold_lock() -> None:
            with store._write_tx():  # noqa: SLF001 - deliberate concurrency probe
                release.set()
                holder_done.wait(timeout=2.0)

        t = threading.Thread(target=hold_lock)
        t.start()
        self.assertTrue(release.wait(timeout=2.0))
        try:
            plans = TestAtomicBatchCommit._plans(store, "lock-bk", 1.0)
            started = threading.Event()

            def attempt() -> None:
                started.set()
                with self.assertRaises(BatchLockTimeoutError):
                    store.commit_jig_batch(
                        batch_commit_key="lock-bk", rule_version=1, watermark_ms=WM,
                        payload_digest="d", tank_plans=plans,
                    )

            waiter = threading.Thread(target=attempt)
            waiter.start()
            self.assertTrue(started.wait(timeout=2.0))
            waiter.join(timeout=2.0)
            self.assertFalse(waiter.is_alive())
            for tank in TANKS:
                self.assertIsNone(store.get_checkpoint(tank, 1))
        finally:
            holder_done.set()
            t.join(timeout=2.0)
            store.close()

    def test_zero_timeout_succeeds_without_contention(self) -> None:
        store = RectifierCheckpointStore(":memory:", lock_wait_timeout_ms=0.0)
        try:
            plans = TestAtomicBatchCommit._plans(store, "z-bk", 1.0)
            outcome = store.commit_jig_batch(
                batch_commit_key="z-bk", rule_version=1, watermark_ms=WM,
                payload_digest="d", tank_plans=plans,
            )
            self.assertEqual(len(outcome.tank_outcomes), 2)
            self.assertGreaterEqual(outcome.lock_wait_ms, 0)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
