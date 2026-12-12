"""
SQLite data layer for WNN experiment tracking.

This module provides direct database access for experiment data, replacing
the HTTP-based dashboard_client.

Data model: Flow → Experiments → Iterations
- Flow: A sequence of experiments (e.g., "4ngram_baseline")
- Experiment: One config spec (e.g., "Phase 1a: GA Neurons Only"), with sequence_order
- Iteration: One GA generation or TS step within an experiment

Usage:
    from wnn.ram.experiments.data_layer import DataLayer

    db = DataLayer("/path/to/database.db")

    # Create a flow
    flow_id = db.create_flow("4ngram_baseline", {"experiments": [...]})

    # Create experiments (one per config spec)
    exp_id = db.create_experiment(
        flow_id=flow_id,
        sequence_order=0,
        name="Phase 1a: GA Neurons Only",
        phase_type="ga_neurons",
        max_iterations=250,
    )

    # Record iterations and genome evaluations
    iter_id = db.create_iteration(exp_id, iteration_num=1, best_ce=10.5)
    db.create_genome_evaluation(iter_id, genome_id, ce=10.5, accuracy=0.01)
"""

import hashlib
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional
from wnn.io import research_yaml as ry



class FlowStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExperimentStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FitnessCalculator(str, Enum):
    CE = "ce"
    HARMONIC_RANK = "harmonic_rank"
    WEIGHTED_HARMONIC = "weighted_harmonic"  # Legacy - same as HARMONIC_RANK
    NORMALIZED = "normalized"
    NORMALIZED_HARMONIC = "normalized_harmonic"


class GenomeRole(str, Enum):
    # GA roles
    ELITE = "elite"
    OFFSPRING = "offspring"
    INIT = "init"
    # TS roles
    TOP_K = "top_k"  # Top-k neighbors in TS cache (like GA elites)
    NEIGHBOR = "neighbor"  # Other evaluated neighbors
    CURRENT = "current"  # Current best genome being refined
    # Adaptation roles
    SURVIVOR = "survivor"  # Survived from previous generation (not elite, not offspring)


class CheckpointType(str, Enum):
    AUTO = "auto"
    USER = "user"
    EXPERIMENT_END = "experiment_end"


@dataclass
class TierConfig:
    """Configuration for a single tier."""
    tier: int
    clusters: int
    neurons: int
    bits: int

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "clusters": self.clusters,
            "neurons": self.neurons,
            "bits": self.bits,
        }


@dataclass
class GenomeConfig:
    """Full genome configuration with tiers."""
    tiers: list[TierConfig]

    def to_json(self) -> str:
        return ry.dumps([t.to_dict() for t in self.tiers])  # genomes.tiers_json is YAML (WNN-13)

    def compute_hash(self) -> str:
        """Compute unique hash for this genome configuration."""
        data = json.dumps([t.to_dict() for t in self.tiers], sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    @property
    def total_clusters(self) -> int:
        return sum(t.clusters for t in self.tiers)

    @property
    def total_neurons(self) -> int:
        return sum(t.clusters * t.neurons for t in self.tiers)

    @property
    def total_memory_bytes(self) -> int:
        # Each neuron has 2^bits addresses, 1 byte each (theoretical dense storage)
        # Cap at SQLite INTEGER max (2^63-1) — sparse storage uses far less in practice
        # but this column tracks theoretical worst-case for legacy schema compatibility.
        SQLITE_INT_MAX = (1 << 63) - 1
        total = 0
        for t in self.tiers:
            if t.bits >= 63:
                return SQLITE_INT_MAX
            total += t.clusters * t.neurons * (1 << t.bits)
            if total >= SQLITE_INT_MAX:
                return SQLITE_INT_MAX
        return total


def _now_iso() -> str:
    """Get current UTC time in ISO format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DataLayer:
    """
    SQLite data layer for experiment tracking.

    Thread-safe via connection pooling (one connection per thread).
    Uses WAL mode for concurrent read/write access.
    """

    def __init__(
        self,
        db_path: str | Path,
        logger: Optional[Callable[[str], None]] = None,
    ):
        self._db_path = str(db_path)
        self._logger = logger or (lambda x: None)
        self._local = threading.local()

        # Initialize database (creates tables if needed)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, "conn"):
            conn = sqlite3.connect(self._db_path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            # Enable WAL mode for concurrent access
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return self._local.conn

    @contextmanager
    def _transaction(self):
        """Context manager for database transactions."""
        conn = self._get_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _init_db(self):
        """Initialize database schema."""
        conn = self._get_conn()

        # Create tables (matches Rust schema)
        conn.executescript("""
            -- Flows
            CREATE TABLE IF NOT EXISTS flows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                config_json TEXT NOT NULL DEFAULT '{}',
                seed_checkpoint_id INTEGER,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT
            );

            -- Experiments (simplified model - no phase layer)
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                flow_id INTEGER REFERENCES flows(id),
                sequence_order INTEGER,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                fitness_calculator TEXT NOT NULL DEFAULT 'normalized',
                fitness_weight_ce REAL DEFAULT 1.0,
                fitness_weight_acc REAL DEFAULT 1.0,
                tier_config TEXT,
                context_size INTEGER DEFAULT 4,
                population_size INTEGER DEFAULT 50,
                pid INTEGER,
                last_phase_id INTEGER,  -- Deprecated, kept for compatibility
                last_iteration INTEGER,
                resume_checkpoint_id INTEGER,
                created_at TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT,
                paused_at TEXT,
                -- Fields moved from Phase (simplified model)
                phase_type TEXT,
                max_iterations INTEGER DEFAULT 250,
                current_iteration INTEGER DEFAULT 0,
                best_ce REAL,
                best_accuracy REAL
            );

            -- Iterations (now reference experiment directly)
            CREATE TABLE IF NOT EXISTS iterations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id),
                phase_id INTEGER,  -- Deprecated, kept for backward compatibility
                iteration_num INTEGER NOT NULL,
                best_ce REAL NOT NULL,
                best_accuracy REAL,
                avg_ce REAL,
                avg_accuracy REAL,  -- Population/top-k average accuracy
                elite_count INTEGER,  -- GA: elites kept, TS: top-k cache size
                offspring_count INTEGER,
                offspring_viable INTEGER,
                fitness_threshold REAL,
                elapsed_secs REAL,
                created_at TEXT NOT NULL,
                UNIQUE(experiment_id, iteration_num)
            );

            -- Genomes
            CREATE TABLE IF NOT EXISTS genomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id),
                config_hash TEXT NOT NULL,
                tiers_json TEXT NOT NULL,
                total_clusters INTEGER NOT NULL,
                total_neurons INTEGER NOT NULL,
                total_memory_bytes INTEGER NOT NULL,  -- DEPRECATED: dense 2^bits fiction (see materialized_cells)
                materialized_cells INTEGER,           -- real footprint primitive; NULL = not yet measured
                created_at TEXT NOT NULL,
                UNIQUE(experiment_id, config_hash)
            );

            -- Genome evaluations
            CREATE TABLE IF NOT EXISTS genome_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration_id INTEGER NOT NULL REFERENCES iterations(id),
                genome_id INTEGER NOT NULL REFERENCES genomes(id),
                position INTEGER NOT NULL,
                role TEXT NOT NULL,
                elite_rank INTEGER,
                ce REAL NOT NULL,
                accuracy REAL NOT NULL,
                fitness_score REAL,
                eval_time_ms INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(iteration_id, position)
            );

            -- Health checks
            CREATE TABLE IF NOT EXISTS health_checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration_id INTEGER NOT NULL REFERENCES iterations(id),
                k INTEGER NOT NULL,
                top_k_ce REAL NOT NULL,
                top_k_accuracy REAL NOT NULL,
                best_ce REAL,
                best_ce_accuracy REAL,
                best_acc_ce REAL,
                best_acc_accuracy REAL,
                patience_remaining INTEGER,
                patience_status TEXT,
                created_at TEXT NOT NULL
            );

            -- Checkpoints
            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id),
                phase_id INTEGER,
                iteration_id INTEGER,
                name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size_bytes INTEGER,
                checkpoint_type TEXT NOT NULL,
                best_ce REAL,
                best_accuracy REAL,
                created_at TEXT NOT NULL
            );

            -- Indexes
            CREATE INDEX IF NOT EXISTS idx_experiments_flow ON experiments(flow_id);
            CREATE INDEX IF NOT EXISTS idx_iterations_experiment ON iterations(experiment_id);
            CREATE INDEX IF NOT EXISTS idx_genome_evals_iteration ON genome_evaluations(iteration_id);
            CREATE INDEX IF NOT EXISTS idx_genomes_experiment ON genomes(experiment_id);
            CREATE INDEX IF NOT EXISTS idx_iterations_created ON iterations(created_at);
            CREATE INDEX IF NOT EXISTS idx_genome_evals_created ON genome_evaluations(created_at);
        """)
        conn.commit()

        # Schema migrations (add columns that may not exist in older databases)
        try:
            conn.execute("ALTER TABLE experiments ADD COLUMN status_message TEXT")
            conn.commit()
        except sqlite3.OperationalError:
            pass  # Column already exists
        # materialized_cells: real sparse footprint primitive (docs/sparse_footprint_fix.md).
        # Backfilled/populated at eval-time; total_memory_bytes is the deprecated dense fiction.
        try:
            conn.execute("ALTER TABLE genomes ADD COLUMN materialized_cells INTEGER")
            conn.commit()
        except sqlite3.OperationalError:
            pass  # Column already exists

    def close(self):
        """Close the database connection for the current thread."""
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn

    # =========================================================================
    # Flow methods
    # =========================================================================

    def create_flow(
        self,
        name: str,
        config: dict[str, Any],
        description: Optional[str] = None,
        seed_checkpoint_id: Optional[int] = None,
    ) -> int:
        """Create a new flow."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO flows (name, description, config_json, seed_checkpoint_id, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (name, description, ry.dumps(config), seed_checkpoint_id, _now_iso()),
            )
            flow_id = cursor.lastrowid
            self._logger(f"Created flow {flow_id}: {name}")
            return flow_id

    def get_flow(self, flow_id: int) -> Optional[dict]:
        """Get flow by ID."""
        row = self._get_conn().execute(
            "SELECT * FROM flows WHERE id = ?", (flow_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_flow_status(self, flow_id: int, status: FlowStatus) -> None:
        """Update flow status."""
        now = _now_iso()
        with self._transaction() as conn:
            if status == FlowStatus.RUNNING:
                conn.execute(
                    "UPDATE flows SET status = ?, started_at = ? WHERE id = ?",
                    (status.value, now, flow_id),
                )
            elif status in (FlowStatus.COMPLETED, FlowStatus.FAILED, FlowStatus.CANCELLED):
                conn.execute(
                    "UPDATE flows SET status = ?, completed_at = ? WHERE id = ?",
                    (status.value, now, flow_id),
                )
            else:
                conn.execute(
                    "UPDATE flows SET status = ? WHERE id = ?",
                    (status.value, flow_id),
                )
            self._logger(f"Flow {flow_id} -> {status.value}")

    # =========================================================================
    # Experiment methods
    # =========================================================================

    def create_experiment(
        self,
        name: str,
        flow_id: Optional[int] = None,
        sequence_order: Optional[int] = None,
        fitness_calculator: FitnessCalculator = FitnessCalculator.NORMALIZED,
        fitness_weight_ce: float = 1.0,
        fitness_weight_acc: float = 1.0,
        tier_config: Optional[str] = None,
        context_size: int = 4,
        population_size: int = 50,
        phase_type: Optional[str] = None,
        max_iterations: int = 250,
    ) -> int:
        """Create a new experiment (simplified model - each config spec is an experiment)."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO experiments
                   (flow_id, sequence_order, name, fitness_calculator, fitness_weight_ce,
                    fitness_weight_acc, tier_config, context_size, population_size,
                    phase_type, max_iterations, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    flow_id, sequence_order, name, fitness_calculator.value,
                    fitness_weight_ce, fitness_weight_acc, tier_config, context_size,
                    population_size, phase_type, max_iterations, _now_iso(),
                ),
            )
            exp_id = cursor.lastrowid
            self._logger(f"Created experiment {exp_id}: {name}")
            return exp_id

    def get_experiment(self, experiment_id: int) -> Optional[dict]:
        """Get experiment by ID."""
        row = self._get_conn().execute(
            "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_experiment_by_flow_sequence(self, flow_id: int, sequence_order: int) -> Optional[dict]:
        """Get experiment by flow_id and sequence_order."""
        row = self._get_conn().execute(
            "SELECT * FROM experiments WHERE flow_id = ? AND sequence_order = ?",
            (flow_id, sequence_order),
        ).fetchone()
        return dict(row) if row else None

    def update_experiment_status(
        self,
        experiment_id: int,
        status: ExperimentStatus,
        pid: Optional[int] = None,
    ) -> None:
        """Update experiment status.

        Resume semantics: when transitioning `paused` -> `running` (the
        pause/resume cycle), preserve all iterations, genome_evaluations,
        health_checks, and the experiment's best_ce/best_accuracy/
        current_iteration so the dashboard's iteration log continues from
        where it left off. The GA loop independently loads its population
        from the per-gen on-disk checkpoint. Only fresh starts (i.e., prior
        status anything other than `paused`) trigger the stale-data cleanup.
        """
        now = _now_iso()
        with self._transaction() as conn:
            if status == ExperimentStatus.RUNNING:
                # Detect resume before mutating. Resume = prior pause OR any prior
                # progress (current_iteration > 0): a re-pickup of a crashed run must
                # preserve its data so the worker's checkpoint-resume can continue.
                # Unconditional wiping here is what destroyed flow 4042's gen 0-75.
                prev_row = conn.execute(
                    "SELECT status, current_iteration FROM experiments WHERE id = ?",
                    (experiment_id,),
                ).fetchone()
                prev_status = prev_row[0] if prev_row else None
                prev_iter = (prev_row[1] if prev_row and prev_row[1] is not None else 0)
                is_resume = (prev_status == ExperimentStatus.PAUSED.value) or bool(prev_iter and prev_iter > 0)

                if is_resume:
                    # Resume path: keep iterations + metrics intact. Flip status,
                    # update pid (new worker process), clear ended_at and paused_at
                    # so the timing fields reflect the resumed run.
                    conn.execute(
                        "UPDATE experiments SET status = ?, pid = ?, "
                        "ended_at = NULL, paused_at = NULL WHERE id = ?",
                        (status.value, pid or os.getpid(), experiment_id),
                    )
                    self._logger(
                        f"Resumed experiment {experiment_id} from PAUSED — "
                        f"iterations preserved"
                    )
                else:
                    # Fresh start: clean up stale data from any prior crashed run.
                    iter_ids = [
                        row[0] for row in conn.execute(
                            "SELECT id FROM iterations WHERE experiment_id = ?",
                            (experiment_id,),
                        ).fetchall()
                    ]
                    if iter_ids:
                        placeholders = ",".join("?" * len(iter_ids))
                        conn.execute(
                            f"DELETE FROM genome_evaluations WHERE iteration_id IN ({placeholders})",
                            iter_ids,
                        )
                        conn.execute(
                            f"DELETE FROM health_checks WHERE iteration_id IN ({placeholders})",
                            iter_ids,
                        )
                        conn.execute(
                            "DELETE FROM iterations WHERE experiment_id = ?",
                            (experiment_id,),
                        )
                        conn.execute(
                            "DELETE FROM genomes WHERE experiment_id = ?",
                            (experiment_id,),
                        )
                        self._logger(
                            f"Cleaned {len(iter_ids)} old iterations for experiment {experiment_id}"
                        )
                    conn.execute(
                        "UPDATE experiments SET status = ?, started_at = ?, pid = ?, current_iteration = 0, "
                        "best_ce = NULL, best_accuracy = NULL, last_iteration = NULL, ended_at = NULL WHERE id = ?",
                        (status.value, now, pid or os.getpid(), experiment_id),
                    )
            elif status == ExperimentStatus.PAUSED:
                conn.execute(
                    "UPDATE experiments SET status = ?, paused_at = ? WHERE id = ?",
                    (status.value, now, experiment_id),
                )
            elif status in (ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.CANCELLED):
                conn.execute(
                    "UPDATE experiments SET status = ?, ended_at = ?, pid = NULL WHERE id = ?",
                    (status.value, now, experiment_id),
                )
            else:
                conn.execute(
                    "UPDATE experiments SET status = ? WHERE id = ?",
                    (status.value, experiment_id),
                )
            self._logger(f"Experiment {experiment_id} -> {status.value}")

    def set_experiment_max_iterations(self, experiment_id: int, max_iterations: int) -> None:
        """Set an experiment's iteration budget once it is known at runtime (the graft phase: one
        iteration per source genome, so the dashboard header reads done/total, not done/1)."""
        with self._transaction() as conn:
            conn.execute("UPDATE experiments SET max_iterations = ? WHERE id = ?", (int(max_iterations), experiment_id))

    def update_experiment_progress(
        self,
        experiment_id: int,
        current_iteration: Optional[int] = None,
        best_ce: Optional[float] = None,
        best_accuracy: Optional[float] = None,
        resume_checkpoint_id: Optional[int] = None,
        status_message: Optional[str] = None,
    ) -> None:
        """Update experiment progress (simplified model - no phase layer)."""
        with self._transaction() as conn:
            updates = []
            params = []
            if current_iteration is not None:
                updates.append("current_iteration = ?")
                updates.append("last_iteration = ?")  # Keep for backward compatibility
                params.extend([current_iteration, current_iteration])
            if best_ce is not None:
                updates.append("best_ce = CASE WHEN ? < COALESCE(best_ce, 999999) THEN ? ELSE best_ce END")
                params.extend([best_ce, best_ce])
            if best_accuracy is not None:
                updates.append("best_accuracy = CASE WHEN ? > COALESCE(best_accuracy, 0) THEN ? ELSE best_accuracy END")
                params.extend([best_accuracy, best_accuracy])
            if resume_checkpoint_id is not None:
                updates.append("resume_checkpoint_id = ?")
                params.append(resume_checkpoint_id)
            if status_message is not None:
                updates.append("status_message = ?")
                params.append(status_message)
            if updates:
                params.append(experiment_id)
                conn.execute(
                    f"UPDATE experiments SET {', '.join(updates)} WHERE id = ?",
                    params,
                )

    def update_experiment_max_iterations(self, experiment_id: int, max_iterations: int) -> None:
        """Update max_iterations for an experiment."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE experiments SET max_iterations = ? WHERE id = ?",
                (max_iterations, experiment_id),
            )

    def update_experiment_extra_metrics(self, experiment_id: int, metrics: dict) -> None:
        """Store extra metrics (IDS: F1, FPR, confusion matrix) as YAML."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE experiments SET extra_metrics_json = ? WHERE id = ?",
                (ry.dumps(metrics), experiment_id),
            )

    # =========================================================================
    # Iteration methods
    # =========================================================================

    def create_iteration(
        self,
        experiment_id: int,
        iteration_num: int,
        best_ce: float,
        best_accuracy: Optional[float] = None,
        avg_ce: Optional[float] = None,
        avg_accuracy: Optional[float] = None,
        elite_count: Optional[int] = None,
        offspring_count: Optional[int] = None,
        offspring_viable: Optional[int] = None,
        fitness_threshold: Optional[float] = None,
        elapsed_secs: Optional[float] = None,
        baseline_ce: Optional[float] = None,
        delta_baseline: Optional[float] = None,
        delta_previous: Optional[float] = None,
        patience_counter: Optional[int] = None,
        patience_max: Optional[int] = None,
        candidates_total: Optional[int] = None,
        best_f1: Optional[float] = None,
        best_fpr: Optional[float] = None,
        mean_attitude_error_deg: Optional[float] = None,
    ) -> int:
        """Create a new iteration record (simplified model - references experiment directly)."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO iterations
                   (experiment_id, iteration_num, best_ce, best_accuracy, avg_ce, avg_accuracy,
                    best_f1, best_fpr, mean_attitude_error_deg,
                    elite_count, offspring_count, offspring_viable, fitness_threshold,
                    elapsed_secs, baseline_ce, delta_baseline, delta_previous,
                    patience_counter, patience_max, candidates_total, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(experiment_id, iteration_num) DO UPDATE SET
                    best_ce = excluded.best_ce,
                    best_accuracy = excluded.best_accuracy,
                    avg_ce = excluded.avg_ce,
                    avg_accuracy = excluded.avg_accuracy,
                    best_f1 = excluded.best_f1,
                    best_fpr = excluded.best_fpr,
                    mean_attitude_error_deg = excluded.mean_attitude_error_deg,
                    elite_count = excluded.elite_count,
                    offspring_count = excluded.offspring_count,
                    offspring_viable = excluded.offspring_viable,
                    fitness_threshold = excluded.fitness_threshold,
                    elapsed_secs = excluded.elapsed_secs,
                    baseline_ce = excluded.baseline_ce,
                    delta_baseline = excluded.delta_baseline,
                    delta_previous = excluded.delta_previous,
                    patience_counter = excluded.patience_counter,
                    patience_max = excluded.patience_max,
                    candidates_total = excluded.candidates_total,
                    created_at = excluded.created_at""",
                (
                    experiment_id, iteration_num, best_ce, best_accuracy, avg_ce, avg_accuracy,
                    best_f1, best_fpr, mean_attitude_error_deg,
                    elite_count, offspring_count, offspring_viable, fitness_threshold,
                    elapsed_secs, baseline_ce, delta_baseline, delta_previous,
                    patience_counter, patience_max, candidates_total, _now_iso(),
                ),
            )
            iteration_id = cursor.lastrowid

            # Also update experiment with latest progress for live view
            conn.execute(
                """UPDATE experiments
                   SET current_iteration = ?,
                       last_iteration = ?,
                       best_ce = CASE WHEN ? < COALESCE(best_ce, 999999) THEN ? ELSE best_ce END,
                       best_accuracy = CASE WHEN ? > COALESCE(best_accuracy, 0) THEN ? ELSE best_accuracy END
                   WHERE id = ?""",
                (iteration_num, iteration_num, best_ce, best_ce, best_accuracy, best_accuracy, experiment_id),
            )
            return iteration_id

    def get_iteration(self, iteration_id: int) -> Optional[dict]:
        """Get iteration by ID."""
        row = self._get_conn().execute(
            "SELECT * FROM iterations WHERE id = ?", (iteration_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_iterations(self, experiment_id: int, limit: int = 100) -> list[dict]:
        """Get iterations for an experiment."""
        rows = self._get_conn().execute(
            """SELECT * FROM iterations WHERE experiment_id = ?
               ORDER BY iteration_num DESC LIMIT ?""",
            (experiment_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    # =========================================================================
    # Genome methods
    # =========================================================================

    def get_or_create_genome(
        self,
        experiment_id: int,
        genome_config: GenomeConfig,
    ) -> int:
        """Get existing genome or create new one (deduplicated by config hash)."""
        config_hash = genome_config.compute_hash()

        # Try to find existing
        row = self._get_conn().execute(
            "SELECT id FROM genomes WHERE experiment_id = ? AND config_hash = ?",
            (experiment_id, config_hash),
        ).fetchone()

        if row:
            return row["id"]

        # Create new
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO genomes
                   (experiment_id, config_hash, tiers_json, total_clusters,
                    total_neurons, total_memory_bytes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    experiment_id, config_hash, genome_config.to_json(),
                    genome_config.total_clusters, genome_config.total_neurons,
                    genome_config.total_memory_bytes, _now_iso(),
                ),
            )
            return cursor.lastrowid

    def get_or_create_genomes_batch(
        self,
        experiment_id: int,
        genome_configs: list[GenomeConfig],
    ) -> dict[str, int]:
        """
        Batch version of get_or_create_genome.

        Much faster for bulk operations - does ONE select and ONE bulk insert
        instead of N individual queries.

        Args:
            experiment_id: Experiment ID
            genome_configs: List of genome configurations

        Returns:
            Dict mapping config_hash -> genome_id for all provided configs
        """
        if not genome_configs:
            return {}

        # Compute hashes and build lookup
        hash_to_config = {}
        for config in genome_configs:
            config_hash = config.compute_hash()
            if config_hash not in hash_to_config:
                hash_to_config[config_hash] = config

        all_hashes = list(hash_to_config.keys())
        result = {}

        # Step 1: Find existing genomes with one query
        # SQLite supports up to 999 parameters, chunk if needed
        chunk_size = 900
        for i in range(0, len(all_hashes), chunk_size):
            chunk_hashes = all_hashes[i:i + chunk_size]
            placeholders = ",".join("?" * len(chunk_hashes))
            rows = self._get_conn().execute(
                f"SELECT id, config_hash FROM genomes WHERE experiment_id = ? AND config_hash IN ({placeholders})",
                [experiment_id] + chunk_hashes,
            ).fetchall()
            for row in rows:
                result[row["config_hash"]] = row["id"]

        # Step 2: Insert missing genomes in one transaction
        missing_hashes = [h for h in all_hashes if h not in result]
        if missing_hashes:
            now = _now_iso()
            with self._transaction() as conn:
                for config_hash in missing_hashes:
                    config = hash_to_config[config_hash]
                    cursor = conn.execute(
                        """INSERT INTO genomes
                           (experiment_id, config_hash, tiers_json, total_clusters,
                            total_neurons, total_memory_bytes, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            experiment_id, config_hash, config.to_json(),
                            config.total_clusters, config.total_neurons,
                            config.total_memory_bytes, now,
                        ),
                    )
                    result[config_hash] = cursor.lastrowid

        return result

    def get_genome(self, genome_id: int) -> Optional[dict]:
        """Get genome by ID."""
        row = self._get_conn().execute(
            "SELECT * FROM genomes WHERE id = ?", (genome_id,)
        ).fetchone()
        return dict(row) if row else None

    # =========================================================================
    # Genome evaluation methods
    # =========================================================================

    def create_genome_evaluation(
        self,
        iteration_id: int,
        genome_id: int,
        position: int,
        role: GenomeRole,
        ce: float,
        accuracy: float,
        elite_rank: Optional[int] = None,
        fitness_score: Optional[float] = None,
        eval_time_ms: Optional[int] = None,
        f1_macro: Optional[float] = None,
        fpr: Optional[float] = None,
    ) -> int:
        """Create a genome evaluation record."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT OR REPLACE INTO genome_evaluations
                   (iteration_id, genome_id, position, role, elite_rank, ce, accuracy,
                    fitness_score, eval_time_ms, f1_macro, fpr, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    iteration_id, genome_id, position, role.value, elite_rank,
                    ce, accuracy, fitness_score, eval_time_ms, f1_macro, fpr, _now_iso(),
                ),
            )
            return cursor.lastrowid

    def create_genome_evaluations_batch(
        self,
        evaluations: list[dict],
    ) -> list[int]:
        """Create multiple genome evaluations in a single transaction."""
        now = _now_iso()
        ids = []
        with self._transaction() as conn:
            for eval_data in evaluations:
                # Extract role value if it's an enum
                role = eval_data["role"]
                role_value = role.value if hasattr(role, 'value') else role
                cursor = conn.execute(
                    """INSERT OR REPLACE INTO genome_evaluations
                       (iteration_id, genome_id, position, role, elite_rank, ce, accuracy,
                        fitness_score, eval_time_ms, f1_macro, fpr, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        eval_data["iteration_id"],
                        eval_data["genome_id"],
                        eval_data["position"],
                        role_value,
                        eval_data.get("elite_rank"),
                        eval_data["ce"],
                        eval_data["accuracy"],
                        eval_data.get("fitness_score"),
                        eval_data.get("eval_time_ms"),
                        eval_data.get("f1_macro"),
                        eval_data.get("fpr"),
                        now,
                    ),
                )
                ids.append(cursor.lastrowid)
        return ids

    def update_genome_evaluation_fitness_batch(self, updates: list[tuple[int, float]]) -> None:
        """Update fitness_score for multiple genome evaluations.

        Args:
            updates: List of (eval_id, fitness_score) tuples.
        """
        if not updates:
            return
        with self._transaction() as conn:
            conn.executemany(
                "UPDATE genome_evaluations SET fitness_score = ? WHERE id = ?",
                [(score, eval_id) for eval_id, score in updates],
            )

    def get_iteration_evaluations(self, iteration_id: int) -> list[dict]:
        """Get all genome evaluations for an iteration."""
        rows = self._get_conn().execute(
            """SELECT ge.*, g.tiers_json, g.total_clusters, g.total_neurons
               FROM genome_evaluations ge
               JOIN genomes g ON ge.genome_id = g.id
               WHERE ge.iteration_id = ?
               ORDER BY ge.position""",
            (iteration_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    # =========================================================================
    # Health check methods
    # =========================================================================

    def create_health_check(
        self,
        iteration_id: int,
        k: int,
        top_k_ce: float,
        top_k_accuracy: float,
        best_ce: Optional[float] = None,
        best_ce_accuracy: Optional[float] = None,
        best_acc_ce: Optional[float] = None,
        best_acc_accuracy: Optional[float] = None,
        patience_remaining: Optional[int] = None,
        patience_status: Optional[str] = None,
    ) -> int:
        """Create a health check record."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO health_checks
                   (iteration_id, k, top_k_ce, top_k_accuracy, best_ce, best_ce_accuracy,
                    best_acc_ce, best_acc_accuracy, patience_remaining, patience_status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    iteration_id, k, top_k_ce, top_k_accuracy, best_ce, best_ce_accuracy,
                    best_acc_ce, best_acc_accuracy, patience_remaining, patience_status, _now_iso(),
                ),
            )
            return cursor.lastrowid

    # =========================================================================
    # Checkpoint methods
    # =========================================================================

    def create_checkpoint(
        self,
        experiment_id: int,
        name: str,
        file_path: str,
        checkpoint_type: CheckpointType,
        phase_id: Optional[int] = None,
        iteration_id: Optional[int] = None,
        best_ce: Optional[float] = None,
        best_accuracy: Optional[float] = None,
    ) -> int:
        """Create a checkpoint record."""
        file_size = None
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path)

        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO checkpoints
                   (experiment_id, phase_id, iteration_id, name, file_path, file_size_bytes,
                    checkpoint_type, best_ce, best_accuracy, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    experiment_id, phase_id, iteration_id, name, file_path, file_size,
                    checkpoint_type.value, best_ce, best_accuracy, _now_iso(),
                ),
            )
            checkpoint_id = cursor.lastrowid
            self._logger(f"Created checkpoint {checkpoint_id}: {name}")
            return checkpoint_id

    def get_checkpoint(self, checkpoint_id: int) -> Optional[dict]:
        """Get checkpoint by ID."""
        row = self._get_conn().execute(
            "SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_latest_checkpoint(self, experiment_id: int) -> Optional[dict]:
        """Get the most recent checkpoint for an experiment."""
        row = self._get_conn().execute(
            """SELECT * FROM checkpoints
               WHERE experiment_id = ?
               ORDER BY created_at DESC LIMIT 1""",
            (experiment_id,),
        ).fetchone()
        return dict(row) if row else None

    # =========================================================================
    # Query methods for dashboard
    # =========================================================================

    def get_running_experiment(self) -> Optional[dict]:
        """Get the currently running experiment."""
        row = self._get_conn().execute(
            "SELECT * FROM experiments WHERE status = 'running' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_all_iterations(self, experiment_id: int) -> list[dict]:
        """Get all iterations for an experiment (for trend chart)."""
        rows = self._get_conn().execute(
            """SELECT * FROM iterations
               WHERE experiment_id = ?
               ORDER BY iteration_num""",
            (experiment_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_flow_experiments(self, flow_id: int) -> list[dict]:
        """Get all experiments for a flow."""
        rows = self._get_conn().execute(
            "SELECT * FROM experiments WHERE flow_id = ? ORDER BY sequence_order",
            (flow_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_changes_since(
        self,
        table: str,
        since_id: int,
        limit: int = 100,
    ) -> list[dict]:
        """Get records added since a given ID (for change detection)."""
        if table not in ("iterations", "genome_evaluations", "health_checks"):
            raise ValueError(f"Invalid table: {table}")

        rows = self._get_conn().execute(
            f"SELECT * FROM {table} WHERE id > ? ORDER BY id LIMIT ?",
            (since_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
