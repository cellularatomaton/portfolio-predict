"""
Run manifest tracking for reproducibility.

Captures run configuration, environment, metrics, and artifacts
for complete reproducibility of portfolio optimization runs.
"""

import hashlib
import platform
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from engine import __version__


@dataclass
class EnvironmentInfo:
    """System environment information."""

    python_version: str = field(default_factory=lambda: sys.version)
    platform: str = field(default_factory=lambda: platform.platform())
    platform_node: str = field(default_factory=lambda: platform.node())
    engine_version: str = field(default_factory=lambda: __version__)

    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary."""
        return {
            "python_version": self.python_version,
            "platform": self.platform,
            "platform_node": self.platform_node,
            "engine_version": self.engine_version,
        }


@dataclass
class RunMetrics:
    """Performance metrics for a run."""

    # Backtest metrics
    total_return: Optional[float] = None
    annualized_return: Optional[float] = None
    annualized_volatility: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None
    calmar_ratio: Optional[float] = None

    # Model metrics
    model_r2: Optional[float] = None
    model_ic: Optional[float] = None
    model_hit_rate: Optional[float] = None

    # Portfolio metrics
    avg_turnover: Optional[float] = None
    avg_concentration: Optional[float] = None
    num_rebalances: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, excluding None values."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class RunManifest:
    """Complete manifest for a portfolio optimization run."""

    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: Optional[str] = None
    description: Optional[str] = None

    # Timing
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None

    # Configuration
    config_hash: Optional[str] = None
    config_path: Optional[str] = None
    resolved_config: Optional[Dict[str, Any]] = None

    # Environment
    environment: EnvironmentInfo = field(default_factory=EnvironmentInfo)

    # Status
    status: str = "pending"  # pending, running, completed, failed
    error_message: Optional[str] = None

    # Metrics
    metrics: RunMetrics = field(default_factory=RunMetrics)

    # Artifacts
    artifacts: Dict[str, str] = field(default_factory=dict)

    # Tags for organization
    tags: List[str] = field(default_factory=list)

    def start(self) -> "RunManifest":
        """Mark run as started."""
        self.started_at = datetime.now()
        self.status = "running"
        return self

    def complete(self, metrics: Optional[RunMetrics] = None) -> "RunManifest":
        """Mark run as completed.

        Args:
            metrics: Optional metrics to record
        """
        self.completed_at = datetime.now()
        self.status = "completed"

        if self.started_at:
            self.duration_seconds = (
                self.completed_at - self.started_at
            ).total_seconds()

        if metrics:
            self.metrics = metrics

        return self

    def fail(self, error_message: str) -> "RunManifest":
        """Mark run as failed.

        Args:
            error_message: Error description
        """
        self.completed_at = datetime.now()
        self.status = "failed"
        self.error_message = error_message

        if self.started_at:
            self.duration_seconds = (
                self.completed_at - self.started_at
            ).total_seconds()

        return self

    def add_artifact(self, name: str, path: Union[str, Path]) -> None:
        """Record an artifact path.

        Args:
            name: Artifact name
            path: Path to artifact
        """
        self.artifacts[name] = str(path)

    def log_metric(self, name: str, value: float) -> None:
        """Log a metric value.

        Args:
            name: Metric name
            value: Metric value
        """
        if hasattr(self.metrics, name):
            setattr(self.metrics, name, value)

    def to_dict(self) -> Dict[str, Any]:
        """Convert manifest to dictionary."""
        return {
            "run_id": self.run_id,
            "name": self.name,
            "description": self.description,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_seconds": self.duration_seconds,
            "config_hash": self.config_hash,
            "config_path": self.config_path,
            "resolved_config": self.resolved_config,
            "environment": self.environment.to_dict(),
            "status": self.status,
            "error_message": self.error_message,
            "metrics": self.metrics.to_dict(),
            "artifacts": self.artifacts,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunManifest":
        """Create manifest from dictionary.

        Args:
            data: Dictionary representation

        Returns:
            RunManifest instance
        """
        manifest = cls(
            run_id=data.get("run_id", str(uuid.uuid4())[:8]),
            name=data.get("name"),
            description=data.get("description"),
            config_hash=data.get("config_hash"),
            config_path=data.get("config_path"),
            resolved_config=data.get("resolved_config"),
            status=data.get("status", "pending"),
            error_message=data.get("error_message"),
            tags=data.get("tags", []),
            artifacts=data.get("artifacts", {}),
        )

        # Parse datetimes
        if data.get("started_at"):
            manifest.started_at = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            manifest.completed_at = datetime.fromisoformat(data["completed_at"])
        if data.get("duration_seconds"):
            manifest.duration_seconds = data["duration_seconds"]

        # Parse environment
        if data.get("environment"):
            env_data = data["environment"]
            manifest.environment = EnvironmentInfo(
                python_version=env_data.get("python_version", ""),
                platform=env_data.get("platform", ""),
                platform_node=env_data.get("platform_node", ""),
                engine_version=env_data.get("engine_version", ""),
            )

        # Parse metrics
        if data.get("metrics"):
            metrics_data = data["metrics"]
            manifest.metrics = RunMetrics(**metrics_data)

        return manifest


class ManifestManager:
    """Manage run manifests storage and retrieval."""

    def __init__(self, runs_dir: Union[str, Path]):
        """Initialize manifest manager.

        Args:
            runs_dir: Directory for storing run manifests
        """
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def _get_run_dir(self, run_id: str) -> Path:
        """Get directory for a specific run."""
        return self.runs_dir / run_id

    def _get_manifest_path(self, run_id: str) -> Path:
        """Get manifest file path for a run."""
        return self._get_run_dir(run_id) / "manifest.yaml"

    def create(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        config_hash: Optional[str] = None,
        resolved_config: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ) -> RunManifest:
        """Create a new run manifest.

        Args:
            name: Run name
            description: Run description
            config_hash: Hash of configuration
            resolved_config: Resolved configuration dict
            tags: Tags for organization

        Returns:
            New RunManifest
        """
        manifest = RunManifest(
            name=name,
            description=description,
            config_hash=config_hash,
            resolved_config=resolved_config,
            tags=tags or [],
        )

        # Create run directory
        run_dir = self._get_run_dir(manifest.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save initial manifest
        self.save(manifest)

        return manifest

    def save(self, manifest: RunManifest) -> None:
        """Save manifest to disk.

        Args:
            manifest: Manifest to save
        """
        manifest_path = self._get_manifest_path(manifest.run_id)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        with open(manifest_path, "w") as f:
            yaml.dump(manifest.to_dict(), f, default_flow_style=False, sort_keys=False)

    def load(self, run_id: str) -> Optional[RunManifest]:
        """Load manifest from disk.

        Args:
            run_id: Run identifier

        Returns:
            RunManifest or None if not found
        """
        manifest_path = self._get_manifest_path(run_id)

        if not manifest_path.exists():
            return None

        with open(manifest_path) as f:
            data = yaml.safe_load(f)

        return RunManifest.from_dict(data)

    def list_runs(
        self,
        status: Optional[str] = None,
        tags: Optional[List[str]] = None,
        limit: int = 100,
    ) -> List[RunManifest]:
        """List run manifests.

        Args:
            status: Filter by status
            tags: Filter by tags (all must match)
            limit: Maximum number to return

        Returns:
            List of RunManifests
        """
        manifests = []

        for run_dir in self.runs_dir.iterdir():
            if not run_dir.is_dir():
                continue

            manifest = self.load(run_dir.name)
            if manifest is None:
                continue

            # Apply filters
            if status and manifest.status != status:
                continue

            if tags and not all(t in manifest.tags for t in tags):
                continue

            manifests.append(manifest)

            if len(manifests) >= limit:
                break

        # Sort by start time (most recent first)
        manifests.sort(
            key=lambda m: m.started_at or datetime.min,
            reverse=True,
        )

        return manifests

    def get_latest(self, status: str = "completed") -> Optional[RunManifest]:
        """Get the most recent run with given status.

        Args:
            status: Status to filter by

        Returns:
            Most recent matching RunManifest or None
        """
        runs = self.list_runs(status=status, limit=1)
        return runs[0] if runs else None

    def delete(self, run_id: str) -> bool:
        """Delete a run and its artifacts.

        Args:
            run_id: Run identifier

        Returns:
            True if deleted, False if not found
        """
        import shutil

        run_dir = self._get_run_dir(run_id)

        if not run_dir.exists():
            return False

        shutil.rmtree(run_dir)
        return True

    def get_run_dir(self, run_id: str) -> Path:
        """Get the directory for a run's artifacts.

        Args:
            run_id: Run identifier

        Returns:
            Path to run directory
        """
        run_dir = self._get_run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def compare_runs(
        self, run_ids: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Compare metrics across runs.

        Args:
            run_ids: List of run IDs to compare

        Returns:
            Dictionary mapping run_id to metrics
        """
        comparison = {}

        for run_id in run_ids:
            manifest = self.load(run_id)
            if manifest:
                comparison[run_id] = {
                    "name": manifest.name,
                    "status": manifest.status,
                    "config_hash": manifest.config_hash,
                    "metrics": manifest.metrics.to_dict(),
                }

        return comparison
