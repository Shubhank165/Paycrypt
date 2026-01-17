"""
Configuration Management

Centralized configuration for the PayCrypt platform using
Pydantic settings with environment variable support.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Database connection settings."""
    
    model_config = SettingsConfigDict(env_prefix="POSTGRES_")
    
    host: str = "localhost"
    port: int = 5432
    database: str = "paycrypt"
    user: str = "paycrypt"
    password: str = Field(default="", repr=False)
    pool_size: int = 10
    max_overflow: int = 20
    
    @property
    def url(self) -> str:
        """Generate PostgreSQL connection URL."""
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
    
    @property
    def sync_url(self) -> str:
        """Generate synchronous PostgreSQL connection URL."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


class RedisSettings(BaseSettings):
    """Redis connection settings for event bus."""
    
    model_config = SettingsConfigDict(env_prefix="REDIS_")
    
    host: str = "localhost"
    port: int = 6379
    password: str = Field(default="", repr=False)
    db: int = 0
    
    @property
    def url(self) -> str:
        """Generate Redis connection URL."""
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class KafkaSettings(BaseSettings):
    """Kafka connection settings for event streaming."""
    
    model_config = SettingsConfigDict(env_prefix="KAFKA_")
    
    bootstrap_servers: str = "localhost:9092"
    consumer_group: str = "paycrypt-consumers"
    auto_offset_reset: str = "earliest"
    
    @property
    def broker_list(self) -> list[str]:
        """Get list of broker addresses."""
        return self.bootstrap_servers.split(",")


class FederatedLearningSettings(BaseSettings):
    """Federated learning configuration."""
    
    model_config = SettingsConfigDict(env_prefix="FL_")
    
    server_host: str = "localhost"
    server_port: int = 8080
    
    # Training parameters
    min_clients: int = 2
    min_fit_clients: int = 2
    min_evaluate_clients: int = 2
    fraction_fit: float = 1.0
    fraction_evaluate: float = 1.0
    
    # Round configuration
    num_rounds: int = 10
    round_timeout_seconds: int = 600
    
    # Aggregation
    aggregation_strategy: str = "fedavg"  # fedavg, fedprox, fedadam
    fedprox_mu: float = 0.01  # Proximal term for FedProx
    
    # Security
    secure_aggregation: bool = True
    encryption_enabled: bool = False
    
    # Model versioning
    model_registry_path: str = "./models"


class ModelSettings(BaseSettings):
    """ML model configuration."""
    
    model_config = SettingsConfigDict(env_prefix="MODEL_")
    
    # Architecture
    architecture: str = "transformer"  # transformer, mlp, gbdt
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8  # For transformer
    dropout: float = 0.1
    
    # Feature encoding
    feature_dim: int = 64
    categorical_embedding_dim: int = 16
    
    # Training
    learning_rate: float = 1e-4
    batch_size: int = 256
    local_epochs: int = 3
    weight_decay: float = 1e-5
    
    # Inference
    inference_batch_size: int = 64
    max_inference_latency_ms: float = 150.0
    
    # Thresholds
    fraud_threshold: float = 0.5
    high_risk_threshold: float = 0.7
    critical_threshold: float = 0.9


class AgentSettings(BaseSettings):
    """Agent configuration."""
    
    model_config = SettingsConfigDict(env_prefix="AGENT_")
    
    # LLM configuration
    llm_provider: str = "openai"  # openai, azure, local
    llm_model: str = "gpt-4-turbo-preview"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    
    # Agent behavior
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    
    # Drift detection
    drift_check_interval_seconds: int = 300
    drift_threshold: float = 0.1
    
    # Explainability
    max_shap_samples: int = 100
    explanation_cache_ttl_seconds: int = 3600


class ComplianceSettings(BaseSettings):
    """Compliance and security configuration."""
    
    model_config = SettingsConfigDict(env_prefix="COMPLIANCE_")
    
    # PII handling
    pii_masking_enabled: bool = True
    pseudonymization_salt: str = Field(default="change_me_in_production", repr=False)
    
    # Audit logging
    audit_log_enabled: bool = True
    audit_log_retention_days: int = 2555  # ~7 years for financial regulations
    
    # Data retention
    transaction_retention_days: int = 90
    explanation_retention_days: int = 365
    
    # Encryption
    encryption_algorithm: str = "AES-256-GCM"
    key_rotation_days: int = 90


class APISettings(BaseSettings):
    """API server configuration."""
    
    model_config = SettingsConfigDict(env_prefix="API_")
    
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    
    # Rate limiting
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 1000
    rate_limit_period_seconds: int = 60
    
    # CORS
    cors_origins: list[str] = ["*"]
    cors_allow_credentials: bool = True
    
    # Authentication
    auth_enabled: bool = True
    jwt_secret: str = Field(default="change_me_in_production", repr=False)
    jwt_expiry_hours: int = 24


class Settings(BaseSettings):
    """
    Main application settings.
    
    Aggregates all subsystem settings and provides
    environment-based configuration.
    """
    
    model_config = SettingsConfigDict(
        env_prefix="PAYCRYPT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    
    # Environment
    env: str = "development"  # development, staging, production
    debug: bool = True
    log_level: str = "INFO"
    
    # Institution identity
    institution_id: str = "default_institution"
    institution_name: str = "Default Institution"
    
    # Paths
    data_dir: Path = Path("./data")
    model_dir: Path = Path("./models")
    log_dir: Path = Path("./logs")
    
    # Subsystem settings
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    federated: FederatedLearningSettings = Field(default_factory=FederatedLearningSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    compliance: ComplianceSettings = Field(default_factory=ComplianceSettings)
    api: APISettings = Field(default_factory=APISettings)
    
    @field_validator("env")
    @classmethod
    def validate_env(cls, v: str) -> str:
        """Validate environment value."""
        allowed = {"development", "staging", "production"}
        if v not in allowed:
            raise ValueError(f"env must be one of {allowed}")
        return v
    
    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.env == "production"
    
    @property
    def redis_url(self) -> str:
        """Get Redis connection URL."""
        return self.redis.url
    
    @property
    def database_url(self) -> str:
        """Get database connection URL."""
        return self.database.url
    
    @property
    def kafka_bootstrap_servers(self) -> str:
        """Get Kafka bootstrap servers."""
        return self.kafka.bootstrap_servers
    
    def get_model_path(self, version: str) -> Path:
        """Get path for a specific model version."""
        return self.model_dir / version
    
    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        for path in [self.data_dir, self.model_dir, self.log_dir]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Uses LRU cache to ensure settings are loaded once
    and reused throughout the application lifecycle.
    
    Returns:
        The application settings.
    """
    return Settings()


def get_settings_for_institution(institution_id: str) -> Settings:
    """
    Get settings with institution-specific overrides.
    
    Args:
        institution_id: The institution identifier.
        
    Returns:
        Settings configured for the specific institution.
    """
    base_settings = get_settings()
    # Create new settings with institution override
    return Settings(
        institution_id=institution_id,
        **base_settings.model_dump(exclude={"institution_id"}),
    )
