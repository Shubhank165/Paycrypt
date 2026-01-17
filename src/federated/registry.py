"""
Model Registry for Federated Learning

Handles versioning, storage, and retrieval of global models
across federated learning rounds.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import ModelStatus

logger = get_logger(__name__)


class ModelVersion:
    """Represents a specific version of a model."""
    
    def __init__(
        self,
        version_id: str,
        model_path: Path,
        created_at: datetime,
        metrics: dict[str, float],
        metadata: dict[str, Any],
        status: ModelStatus = ModelStatus.TRAINING,
    ) -> None:
        """
        Initialize model version.
        
        Args:
            version_id: Unique version identifier.
            model_path: Path to model weights file.
            created_at: Creation timestamp.
            metrics: Training/validation metrics.
            metadata: Additional metadata.
            status: Model lifecycle status.
        """
        self.version_id = version_id
        self.model_path = model_path
        self.created_at = created_at
        self.metrics = metrics
        self.metadata = metadata
        self.status = status
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "version_id": self.version_id,
            "model_path": str(self.model_path),
            "created_at": self.created_at.isoformat(),
            "metrics": self.metrics,
            "metadata": self.metadata,
            "status": self.status.value,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelVersion":
        """Create from dictionary."""
        return cls(
            version_id=data["version_id"],
            model_path=Path(data["model_path"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            metrics=data["metrics"],
            metadata=data["metadata"],
            status=ModelStatus(data["status"]),
        )


class ModelRegistry:
    """
    Versioned model registry for federated learning.
    
    Stores and manages global model versions, enabling:
    - Model versioning
    - Rollback capabilities
    - Promotion workflow (staging → production)
    - Metrics tracking
    """
    
    def __init__(
        self,
        base_path: Optional[Path] = None,
    ) -> None:
        """
        Initialize model registry.
        
        Args:
            base_path: Base path for storing models.
        """
        settings = get_settings()
        
        self.base_path = base_path or Path(settings.federated.model_registry_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        self.index_path = self.base_path / "index.json"
        
        # Load existing index
        self._versions: dict[str, ModelVersion] = {}
        self._stage_mapping: dict[str, str] = {}  # stage -> version_id
        self._load_index()
        
        logger.info(
            "Model registry initialized",
            base_path=str(self.base_path),
            num_versions=len(self._versions),
        )
    
    def _load_index(self) -> None:
        """Load registry index from disk."""
        if not self.index_path.exists():
            return
        
        try:
            with open(self.index_path, "r") as f:
                data = json.load(f)
            
            self._versions = {
                k: ModelVersion.from_dict(v)
                for k, v in data.get("versions", {}).items()
            }
            self._stage_mapping = data.get("stages", {})
        except Exception as e:
            logger.error("Failed to load registry index", error=str(e))
    
    def _save_index(self) -> None:
        """Save registry index to disk."""
        data = {
            "versions": {
                k: v.to_dict()
                for k, v in self._versions.items()
            },
            "stages": self._stage_mapping,
        }
        
        with open(self.index_path, "w") as f:
            json.dump(data, f, indent=2)
    
    def _generate_version_id(
        self,
        model: nn.Module,
        round_number: Optional[int] = None,
    ) -> str:
        """
        Generate a unique version ID.
        
        Args:
            model: The model.
            round_number: Optional FL round number.
            
        Returns:
            Version ID string.
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        
        # Create hash of model architecture
        arch_str = str(model)
        arch_hash = hashlib.md5(arch_str.encode()).hexdigest()[:8]
        
        if round_number is not None:
            return f"v_{timestamp}_r{round_number}_{arch_hash}"
        
        return f"v_{timestamp}_{arch_hash}"
    
    async def register_model(
        self,
        model: nn.Module,
        metrics: dict[str, float],
        metadata: Optional[dict[str, Any]] = None,
        round_number: Optional[int] = None,
    ) -> str:
        """
        Register a new model version.
        
        Args:
            model: The trained model to register.
            metrics: Training/validation metrics.
            metadata: Additional metadata.
            round_number: Optional FL round number.
            
        Returns:
            The version ID for the registered model.
        """
        version_id = self._generate_version_id(model, round_number)
        
        # Create version directory
        version_dir = self.base_path / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = version_dir / "model.pt"
        torch.save(model.state_dict(), model_path)
        
        # Save model architecture info
        arch_path = version_dir / "architecture.txt"
        with open(arch_path, "w") as f:
            f.write(str(model))
        
        # Create version record
        version = ModelVersion(
            version_id=version_id,
            model_path=model_path,
            created_at=datetime.utcnow(),
            metrics=metrics,
            metadata=metadata or {},
            status=ModelStatus.TRAINING,
        )
        
        self._versions[version_id] = version
        self._save_index()
        
        logger.info(
            "Registered model version",
            version_id=version_id,
            metrics=metrics,
        )
        
        return version_id
    
    def register_model_sync(
        self,
        model: nn.Module,
        metrics: dict[str, float],
        metadata: Optional[dict[str, Any]] = None,
        round_number: Optional[int] = None,
    ) -> str:
        """Synchronous version of register_model."""
        import asyncio
        
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                self.register_model(model, metrics, metadata, round_number)
            )
        finally:
            loop.close()
    
    async def get_model(
        self,
        model_class: type,
        version: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> nn.Module:
        """
        Retrieve a model by version or stage.
        
        Args:
            model_class: The model class to instantiate.
            version: The version to retrieve.
            stage: The stage to retrieve (production, staging).
            
        Returns:
            The loaded model.
        """
        # Determine version to load
        if stage is not None:
            if stage not in self._stage_mapping:
                raise ValueError(f"No model in stage: {stage}")
            version = self._stage_mapping[stage]
        elif version is None:
            version = await self.get_latest_version()
        
        if version not in self._versions:
            raise ValueError(f"Version not found: {version}")
        
        model_version = self._versions[version]
        
        # Load model weights
        state_dict = torch.load(model_version.model_path)
        
        # This requires the model class to be provided
        # In practice, you'd also save and load model config
        model = model_class()
        model.load_state_dict(state_dict)
        
        logger.info("Loaded model version", version=version)
        
        return model
    
    async def get_latest_version(self) -> str:
        """
        Get the latest model version ID.
        
        Returns:
            The latest version ID.
        """
        if not self._versions:
            raise ValueError("No models registered")
        
        # Sort by creation time and return latest
        sorted_versions = sorted(
            self._versions.items(),
            key=lambda x: x[1].created_at,
            reverse=True,
        )
        
        return sorted_versions[0][0]
    
    async def list_versions(
        self,
        limit: int = 10,
        status_filter: Optional[ModelStatus] = None,
    ) -> list[dict[str, Any]]:
        """
        List available model versions.
        
        Args:
            limit: Maximum versions to return.
            status_filter: Optional status filter.
            
        Returns:
            List of version metadata dictionaries.
        """
        versions = list(self._versions.values())
        
        # Apply status filter
        if status_filter is not None:
            versions = [v for v in versions if v.status == status_filter]
        
        # Sort by creation time (newest first)
        versions.sort(key=lambda v: v.created_at, reverse=True)
        
        # Limit results
        versions = versions[:limit]
        
        return [v.to_dict() for v in versions]
    
    async def promote_model(
        self,
        version: str,
        stage: str,
    ) -> None:
        """
        Promote a model version to a stage.
        
        Args:
            version: The version to promote.
            stage: Target stage (staging, production).
        """
        if version not in self._versions:
            raise ValueError(f"Version not found: {version}")
        
        valid_stages = {"staging", "production"}
        if stage not in valid_stages:
            raise ValueError(f"Invalid stage: {stage}. Must be one of {valid_stages}")
        
        # Update status based on stage
        model_version = self._versions[version]
        if stage == "production":
            model_version.status = ModelStatus.ACTIVE
        else:
            model_version.status = ModelStatus.VALIDATING
        
        self._stage_mapping[stage] = version
        self._save_index()
        
        logger.info(
            "Promoted model",
            version=version,
            stage=stage,
        )
    
    async def deprecate_version(self, version: str) -> None:
        """
        Deprecate a model version.
        
        Args:
            version: The version to deprecate.
        """
        if version not in self._versions:
            raise ValueError(f"Version not found: {version}")
        
        self._versions[version].status = ModelStatus.DEPRECATED
        self._save_index()
        
        logger.info("Deprecated model version", version=version)
    
    async def delete_version(self, version: str) -> None:
        """
        Delete a model version.
        
        Args:
            version: The version to delete.
        """
        if version not in self._versions:
            raise ValueError(f"Version not found: {version}")
        
        model_version = self._versions[version]
        
        # Remove from any stage mappings
        for stage, stage_version in list(self._stage_mapping.items()):
            if stage_version == version:
                del self._stage_mapping[stage]
        
        # Delete files
        version_dir = model_version.model_path.parent
        if version_dir.exists():
            shutil.rmtree(version_dir)
        
        # Remove from index
        del self._versions[version]
        self._save_index()
        
        logger.info("Deleted model version", version=version)
    
    def get_production_model_path(self) -> Optional[Path]:
        """Get the path to the production model."""
        if "production" not in self._stage_mapping:
            return None
        
        version = self._stage_mapping["production"]
        return self._versions[version].model_path
