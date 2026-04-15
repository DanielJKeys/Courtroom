"""
data/case_db.py — SQLite-backed CaseDatabase with curriculum-aware sampling.

This module provides:
  - Persistent storage of normalized CaseRecord objects in SQLite
  - Curriculum-stage-aware sampling for the training loop
  - Train/eval split management
  - Domain-stratified sampling to prevent domain imbalance
"""

from __future__ import annotations

import json
import logging
import random
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Iterator, List, Optional

from ai_courtroom.data.schema import (
    CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
)

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS cases (
    case_id         TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    source          TEXT NOT NULL,
    source_id       TEXT NOT NULL,
    source_url      TEXT DEFAULT '',
    court           TEXT DEFAULT '',
    jurisdiction    TEXT DEFAULT '',
    year            INTEGER,
    domain          TEXT DEFAULT 'other',
    facts_summary   TEXT DEFAULT '',
    charges_or_claims TEXT DEFAULT '',
    prosecution_position TEXT DEFAULT '',
    defense_position     TEXT DEFAULT '',
    actual_outcome  TEXT DEFAULT 'unknown',
    outcome_notes   TEXT DEFAULT '',
    difficulty      REAL DEFAULT 0.5,
    curriculum_stage INTEGER DEFAULT 2,
    is_eval         INTEGER DEFAULT 0,
    oyez_transcript TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_curriculum ON cases (curriculum_stage, is_eval);
CREATE INDEX IF NOT EXISTS idx_domain ON cases (domain);
CREATE INDEX IF NOT EXISTS idx_source ON cases (source);
CREATE INDEX IF NOT EXISTS idx_outcome ON cases (actual_outcome);
"""


class CaseDatabase:
    """
    SQLite-backed store for CaseRecord objects.

    Thread safety: SQLite connections are not thread-safe by default.
    Use get_connection() context manager for safe access. For parallel
    rollout collection, open separate CaseDatabase instances per worker.
    """

    def __init__(self, db_path: Path | str):
        self._in_memory = str(db_path) == ":memory:"
        if self._in_memory:
            self._persistent_conn = __import__("sqlite3").connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = __import__("sqlite3").Row
            self._persistent_conn.executescript(CREATE_TABLE_SQL)
            self._persistent_conn.commit()
            self.db_path = Path(".")
        else:
            self._persistent_conn = None
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(CREATE_TABLE_SQL)

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        if self._in_memory:
            try:
                yield self._persistent_conn
                self._persistent_conn.commit()
            except Exception:
                self._persistent_conn.rollback()
                raise
            return
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Write ────────────────────────────────────────────────────────────────

    def insert(self, record: CaseRecord, skip_existing: bool = True) -> bool:
        """
        Insert a single CaseRecord.

        Returns True if inserted, False if skipped (already exists).
        """
        sql = (
            "INSERT OR IGNORE INTO cases VALUES "
            "(:case_id, :title, :source, :source_id, :source_url, :court, "
            ":jurisdiction, :year, :domain, :facts_summary, :charges_or_claims, "
            ":prosecution_position, :defense_position, :actual_outcome, "
            ":outcome_notes, :difficulty, :curriculum_stage, :is_eval, :oyez_transcript)"
        )
        with self._conn() as conn:
            cursor = conn.execute(sql, record.to_dict())
            return cursor.rowcount > 0

    def bulk_insert(
        self,
        records: Iterator[CaseRecord],
        batch_size: int = 500,
    ) -> tuple[int, int]:
        """
        Bulk insert an iterator of CaseRecord objects.

        Returns (inserted_count, skipped_count).
        """
        inserted = 0
        skipped = 0
        batch = []

        sql = (
            "INSERT OR IGNORE INTO cases VALUES "
            "(:case_id, :title, :source, :source_id, :source_url, :court, "
            ":jurisdiction, :year, :domain, :facts_summary, :charges_or_claims, "
            ":prosecution_position, :defense_position, :actual_outcome, "
            ":outcome_notes, :difficulty, :curriculum_stage, :is_eval, :oyez_transcript)"
        )

        def _flush(batch):
            nonlocal inserted, skipped
            with self._conn() as conn:
                for record_dict in batch:
                    cursor = conn.execute(sql, record_dict)
                    if cursor.rowcount > 0:
                        inserted += 1
                    else:
                        skipped += 1

        for record in records:
            batch.append(record.to_dict())
            if len(batch) >= batch_size:
                _flush(batch)
                batch = []
                logger.debug(f"Bulk insert: {inserted} inserted, {skipped} skipped")

        if batch:
            _flush(batch)

        logger.info(f"Bulk insert complete: {inserted} inserted, {skipped} skipped")
        return inserted, skipped

    def mark_eval_split(self, eval_fraction: float = 0.1, seed: int = 42) -> int:
        """
        Randomly assign eval_fraction of cases to the held-out eval set.

        Called once after ingestion. Returns number of eval cases marked.
        """
        with self._conn() as conn:
            # Reset any existing eval marks
            conn.execute("UPDATE cases SET is_eval = 0")

            # Fetch all case IDs
            rows = conn.execute("SELECT case_id FROM cases").fetchall()
            all_ids = [r["case_id"] for r in rows]

        rng = random.Random(seed)
        rng.shuffle(all_ids)
        n_eval = max(1, int(len(all_ids) * eval_fraction))
        eval_ids = all_ids[:n_eval]

        with self._conn() as conn:
            conn.executemany(
                "UPDATE cases SET is_eval = 1 WHERE case_id = ?",
                [(cid,) for cid in eval_ids]
            )

        logger.info(f"Eval split: {n_eval} / {len(all_ids)} cases marked as eval")
        return n_eval

    # ── Read ─────────────────────────────────────────────────────────────────

    def get(self, case_id: str) -> Optional[CaseRecord]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        if row is None:
            return None
        return CaseRecord.from_dict(dict(row))

    def count(
        self,
        stage: CurriculumStage | None = None,
        is_eval: bool | None = None,
    ) -> int:
        """
        Count cases matching optional filters.

        Args:
            stage: If set, restrict to this curriculum stage.
            is_eval: If True, count eval cases only. If False, count train
                     cases only. If None (default), count ALL cases.
        """
        conditions = []
        params: list = []

        if is_eval is not None:
            conditions.append("is_eval = ?")
            params.append(int(is_eval))

        if stage is not None:
            conditions.append("curriculum_stage = ?")
            params.append(stage.value)

        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"SELECT COUNT(*) FROM cases{where}"
        with self._conn() as conn:
            return conn.execute(sql, params).fetchone()[0]

    def stats(self) -> dict:
        """Return summary statistics about the database contents."""
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
            by_source = dict(conn.execute(
                "SELECT source, COUNT(*) FROM cases GROUP BY source"
            ).fetchall())
            by_domain = dict(conn.execute(
                "SELECT domain, COUNT(*) FROM cases GROUP BY domain"
            ).fetchall())
            by_stage = dict(conn.execute(
                "SELECT curriculum_stage, COUNT(*) FROM cases GROUP BY curriculum_stage"
            ).fetchall())
            by_outcome = dict(conn.execute(
                "SELECT actual_outcome, COUNT(*) FROM cases GROUP BY actual_outcome"
            ).fetchall())
            eval_count = conn.execute(
                "SELECT COUNT(*) FROM cases WHERE is_eval = 1"
            ).fetchone()[0]

        return {
            "total": total,
            "eval": eval_count,
            "train": total - eval_count,
            "by_source": by_source,
            "by_domain": by_domain,
            "by_stage": by_stage,
            "by_outcome": by_outcome,
        }

    # ── Sampling ─────────────────────────────────────────────────────────────

    def sample(
        self,
        n: int,
        stage: CurriculumStage | None = None,
        is_eval: bool = False,
        domain: Domain | None = None,
        sources: list[DataSource] | None = None,
        exclude_ids: list[str] | None = None,
        require_ground_truth: bool = True,
    ) -> list[CaseRecord]:
        """
        Sample n cases from the database.

        Args:
            n: Number of cases to sample.
            stage: If set, restrict to this curriculum stage.
            is_eval: If True, sample from eval set; else from train set.
            domain: If set, restrict to this legal domain.
            sources: If set, restrict to these data sources.
            exclude_ids: Case IDs to exclude from sampling.
            require_ground_truth: If True, only return cases with known outcomes.

        Returns:
            List of CaseRecord objects (may be < n if not enough cases match).
        """
        conditions = ["is_eval = ?"]
        params: list = [int(is_eval)]

        if stage is not None:
            conditions.append("curriculum_stage = ?")
            params.append(stage.value)

        if domain is not None:
            conditions.append("domain = ?")
            params.append(domain.value)

        if sources:
            placeholders = ",".join("?" * len(sources))
            conditions.append(f"source IN ({placeholders})")
            params.extend(s.value for s in sources)

        if require_ground_truth:
            conditions.append("actual_outcome NOT IN ('unknown', 'mixed')")

        where = " AND ".join(conditions)
        sql = f"SELECT * FROM cases WHERE {where} ORDER BY RANDOM() LIMIT ?"
        params.append(n * 3)  # Over-fetch to allow for exclusion filtering

        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()

        exclude_set = set(exclude_ids or [])
        records = []
        for row in rows:
            if len(records) >= n:
                break
            if row["case_id"] in exclude_set:
                continue
            records.append(CaseRecord.from_dict(dict(row)))

        return records

    def curriculum_sample(
        self,
        n: int,
        episode: int,
        stage1_episodes: int = 1000,
        stage2_episodes: int = 5000,
    ) -> list[CaseRecord]:
        """
        Sample n cases using the curriculum schedule from the design doc.

        Stage 1 (episodes 0 → stage1_episodes):
            100% Stage 1 cases (SCOTUS, clear-cut).

        Stage 2 (stage1_episodes → stage1_episodes + stage2_episodes):
            100% Stage 2 cases (mixed sources, contested).

        Stage 3 (beyond):
            30% Stage 3 (hard/novel) + 70% Stage 2 (continued adversarial).

        Args:
            n: Number of cases to sample.
            episode: Current training episode number.
            stage1_episodes: Duration of Stage 1.
            stage2_episodes: Duration of Stage 2.

        Returns:
            List of CaseRecord objects.
        """
        if episode < stage1_episodes:
            return self.sample(n, stage=CurriculumStage.STAGE_1)

        elif episode < stage1_episodes + stage2_episodes:
            return self.sample(n, stage=CurriculumStage.STAGE_2)

        else:
            # Stage 3 mix: 30% hard, 70% Stage 2
            n_hard = max(1, int(n * 0.3))
            n_normal = n - n_hard
            hard = self.sample(n_hard, stage=CurriculumStage.STAGE_3)
            normal = self.sample(n_normal, stage=CurriculumStage.STAGE_2)
            combined = hard + normal
            random.shuffle(combined)
            return combined

    def iter_eval(self, batch_size: int = 32) -> Iterator[list[CaseRecord]]:
        """Iterate over the entire eval set in batches."""
        with self._conn() as conn:
            cursor = conn.execute(
                "SELECT * FROM cases WHERE is_eval = 1 AND "
                "actual_outcome NOT IN ('unknown', 'mixed')"
            )
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                yield [CaseRecord.from_dict(dict(r)) for r in rows]
