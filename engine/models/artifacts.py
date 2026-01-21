"""
Model artifact management for Portfolio Predict.

Handles serialization, versioning, and persistence of model artifacts.
"""

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from engine.models.base import BaseModel, ModelArtifact


class ArtifactManager:
    """Manages model artifact storage and retrieval."""

    def __init__(self, models_dir: Union[str, Path]):
        """Initialize artifact manager.

        Args:
            models_dir: Directory for storing model artifacts
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _get_model_dir(self, model_name: str) -> Path:
        """Get directory for a model type."""
        return self.models_dir / model_name

    def _generate_artifact_hash(self, artifact: ModelArtifact) -> str:
        """Generate hash for artifact content."""
        content = json.dumps(artifact.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:12]

    def _get_artifact_filename(
        self,
        artifact: ModelArtifact,
        include_hash: bool = True,
    ) -> str:
        """Generate filename for artifact."""
        timestamp = artifact.created_at.strftime("%Y%m%d_%H%M%S")

        if include_hash:
            artifact_hash = self._generate_artifact_hash(artifact)
            return f"{artifact.model_version}_{timestamp}_{artifact_hash}.json"
        else:
            return f"{artifact.model_version}_{timestamp}.json"

    def save(
        self,
        artifact: ModelArtifact,
        create_latest_link: bool = True,
    ) -> Path:
        """Save model artifact to disk.

        Args:
            artifact: ModelArtifact to save
            create_latest_link: Create/update 'latest.json' symlink

        Returns:
            Path to saved artifact
        """
        model_dir = self._get_model_dir(artifact.model_name)
        model_dir.mkdir(parents=True, exist_ok=True)

        filename = self._get_artifact_filename(artifact)
        artifact_path = model_dir / filename

        # Serialize and save
        with open(artifact_path, "w") as f:
            json.dump(artifact.to_dict(), f, indent=2, default=str)

        # Create/update latest link
        if create_latest_link:
            latest_path = model_dir / "latest.json"
            if latest_path.exists() or latest_path.is_symlink():
                latest_path.unlink()

            # Use relative path for symlink
            latest_path.symlink_to(filename)

        return artifact_path

    def load(
        self,
        model_name: str,
        version: Optional[str] = None,
        artifact_path: Optional[Union[str, Path]] = None,
    ) -> ModelArtifact:
        """Load model artifact from disk.

        Args:
            model_name: Model name
            version: Specific version to load (None for latest)
            artifact_path: Direct path to artifact file

        Returns:
            Loaded ModelArtifact

        Raises:
            FileNotFoundError: If artifact not found
        """
        if artifact_path:
            path = Path(artifact_path)
        elif version:
            # Find artifact with matching version
            model_dir = self._get_model_dir(model_name)
            matching = list(model_dir.glob(f"{version}_*.json"))
            if not matching:
                raise FileNotFoundError(
                    f"No artifact found for {model_name} version {version}"
                )
            path = max(matching, key=os.path.getmtime)  # Most recent
        else:
            # Load latest
            latest_path = self._get_model_dir(model_name) / "latest.json"
            if not latest_path.exists():
                raise FileNotFoundError(f"No latest artifact for {model_name}")
            path = latest_path

        with open(path) as f:
            data = json.load(f)

        return ModelArtifact.from_dict(data)

    def load_model(
        self,
        model_name: str,
        version: Optional[str] = None,
    ) -> BaseModel:
        """Load and instantiate a model from artifact.

        Args:
            model_name: Model name
            version: Specific version to load

        Returns:
            Instantiated model with loaded parameters
        """
        from engine.models.registry import ModelRegistry

        artifact = self.load(model_name, version)

        # Create model instance
        model = ModelRegistry.get(model_name, **artifact.hyperparameters)

        # Load artifact into model
        model.load_artifact(artifact)

        return model

    def list_artifacts(
        self,
        model_name: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """List available artifacts.

        Args:
            model_name: Filter by model name
            limit: Maximum number to return

        Returns:
            List of artifact info dictionaries
        """
        artifacts = []

        if model_name:
            model_dirs = [self._get_model_dir(model_name)]
        else:
            model_dirs = [
                d for d in self.models_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            ]

        for model_dir in model_dirs:
            for artifact_file in model_dir.glob("*.json"):
                if artifact_file.name == "latest.json":
                    continue

                try:
                    with open(artifact_file) as f:
                        data = json.load(f)

                    artifacts.append({
                        "model_name": data.get("model_name"),
                        "version": data.get("model_version"),
                        "created_at": data.get("created_at"),
                        "path": str(artifact_file),
                        "is_latest": (model_dir / "latest.json").resolve() == artifact_file.resolve(),
                    })
                except (json.JSONDecodeError, KeyError):
                    continue

        # Sort by creation time (most recent first)
        artifacts.sort(key=lambda x: x.get("created_at", ""), reverse=True)

        return artifacts[:limit]

    def delete(
        self,
        model_name: str,
        version: Optional[str] = None,
        keep_latest: bool = True,
    ) -> int:
        """Delete model artifacts.

        Args:
            model_name: Model name
            version: Specific version to delete (None for all)
            keep_latest: Keep the latest artifact

        Returns:
            Number of artifacts deleted
        """
        model_dir = self._get_model_dir(model_name)

        if not model_dir.exists():
            return 0

        deleted = 0

        if version:
            # Delete specific version
            for artifact_file in model_dir.glob(f"{version}_*.json"):
                artifact_file.unlink()
                deleted += 1
        else:
            # Delete all (optionally keeping latest)
            latest_path = model_dir / "latest.json"
            latest_target = latest_path.resolve() if latest_path.exists() else None

            for artifact_file in model_dir.glob("*.json"):
                if artifact_file.name == "latest.json":
                    continue

                if keep_latest and artifact_file.resolve() == latest_target:
                    continue

                artifact_file.unlink()
                deleted += 1

        return deleted

    def cleanup_old_artifacts(
        self,
        model_name: str,
        keep_count: int = 5,
    ) -> int:
        """Remove old artifacts, keeping only recent ones.

        Args:
            model_name: Model name
            keep_count: Number of recent artifacts to keep

        Returns:
            Number of artifacts deleted
        """
        model_dir = self._get_model_dir(model_name)

        if not model_dir.exists():
            return 0

        # Get all artifacts sorted by modification time
        artifacts = sorted(
            model_dir.glob("*.json"),
            key=os.path.getmtime,
            reverse=True,
        )

        # Filter out latest.json
        artifacts = [a for a in artifacts if a.name != "latest.json"]

        # Delete all but keep_count
        deleted = 0
        for artifact_file in artifacts[keep_count:]:
            artifact_file.unlink()
            deleted += 1

        return deleted

    def get_latest_version(self, model_name: str) -> Optional[str]:
        """Get the latest version for a model.

        Args:
            model_name: Model name

        Returns:
            Latest version string or None
        """
        try:
            artifact = self.load(model_name)
            return artifact.model_version
        except FileNotFoundError:
            return None
