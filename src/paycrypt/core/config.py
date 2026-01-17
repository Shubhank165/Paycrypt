"""
Core configuration module using Pydantic settings.

Supports environment-based configuration with sensible defaults.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """PostgreSQL database configuration."""

    model_config = SettingsConfigDict(env_prefix="DB_")

    host: str = "localhost"
    port: int = 5432
    name: str = "paycrypt"
    user: str = "paycrypt"
    password: SecretStr = SecretStr("paycrypt_secret")
    pool_size: int = 10
    max_overflow: int = 20

    @property
    def async_url(self) -> str:
        """Get async database URL."""
        pwd = self.password.get_secret_value()
        return f"postgresql+asyncpg://{self.user}:{pwd}@{self.host}:{self.port}/{self.name}"

    @property
    def sync_url(self) -> str:
        """Get sync database URL."""
        pwd = self.password.get_secret_value()
        return f"postgresql+psycopg2://{self.user}:{pwd}@{self.host}:{self.port}/{self.name}"


class RedisSettings(BaseSettings):
    """Redis configuration for event streaming."""

    model_config = SettingsConfigDict(env_prefix="REDIS_")

    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[SecretStr] = None
    stream_max_len: int = 10000

    @property
    def url(self) -> str:
        """Get Redis URL."""
        if self.password:
            pwd = self.password.get_secret_value()
            return f"redis://:{pwd}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class KafkaSettings(BaseSettings):
    """Kafka configuration for event streaming."""

    model_config = SettingsConfigDict(env_prefix="KAFKA_")

    bootstrap_servers: str = "localhost:9092"
    consumer_group: str = "paycrypt-agents"
    transaction_topic: str = "transactions"
    fraud_alerts_topic: str = "fraud-alerts"
    model_updates_topic: str = "model-updates"
    auto_offset_reset: str = "earliest"


class FederatedLearningSettings(BaseSettings):
    """Federated learning configuration."""

    model_config = SettingsConfigDict(env_prefix="FL_")

    server_address: str = "0.0.0.0:8080"
    min_clients: int = 2
    min_available_clients: int = 2
    fraction_fit: float = 1.0
    fraction_evaluate: float = 1.0
    rounds: int = 10
    local_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.001
    enable_secure_aggregation: bool = True
    enable_homomorphic_encryption: bool = False
    model_registry_path: str = "./model_registry"


class InferenceSettings(BaseSettings):
    """Real-time inference configuration."""

    model_config = SettingsConfigDict(env_prefix="INFERENCE_")

    host: str = "0.0.0.0"
    port: int = 8000
    max_batch_size: int = 32
    timeout_ms: int = 150
    risk_threshold_allow: float = 0.3
    risk_threshold_block: float = 0.8
    enable_caching: bool = True
    cache_ttl_seconds: int = 300


class AgentSettings(BaseSettings):
    """Agentic AI configuration."""

    model_config = SettingsConfigDict(env_prefix="AGENT_")

    llm_provider: Literal["openai", "anthropic", "local"] = "openai"
    llm_model: str = "gpt-4-turbo-preview"
    llm_temperature: float = 0.1
    max_iterations: int = 10
    enable_rag: bool = True
    vector_store_path: str = "./vector_store"
    drift_detection_window: int = 1000
    drift_threshold: float = 0.1
    retraining_cooldown_hours: int = 24


class OnDemandSettings(BaseSettings):
    """On-Demand.io AI agents configuration."""

    model_config = SettingsConfigDict(env_prefix="ONDEMAND_")

    api_key: Optional[SecretStr] = None
    base_url: str = "https://api.on-demand.io"
    timeout_seconds: float = 60.0
    max_retries: int = 3
    
    # Default LLM endpoint
    default_endpoint_id: str = "predefined-openai-gpt4o"
    
    # Agent IDs (from On-Demand marketplace)
    file_retrieval_agent_id: Optional[str] = None
    excel_processor_agent_id: Optional[str] = None
    knowledge_agent_id: Optional[str] = None
    web_search_agent_id: Optional[str] = None
    
    @property
    def is_configured(self) -> bool:
        """Check if On-Demand is configured with an API key."""
        return self.api_key is not None


class ComplianceSettings(BaseSettings):
    """Compliance and security configuration."""

    model_config = SettingsConfigDict(env_prefix="COMPLIANCE_")

    enable_audit_logging: bool = True
    audit_log_path: str = "./audit_logs"
    pii_masking_enabled: bool = True
    data_retention_days: int = 90
    explanation_retention_days: int = 365
    gdpr_compliant: bool = True
    pci_dss_compliant: bool = True


class ObservabilitySettings(BaseSettings):
    """Observability and monitoring configuration."""

    model_config = SettingsConfigDict(env_prefix="OBS_")

    enable_metrics: bool = True
    metrics_port: int = 9090
    enable_tracing: bool = True
    trace_sample_rate: float = 0.1
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"


class Settings(BaseSettings):
    """Main application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    institution_id: str = Field(default="inst_default", description="Unique institution identifier")

    # Sub-configurations
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    federated_learning: FederatedLearningSettings = Field(default_factory=FederatedLearningSettings)
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    ondemand: OnDemandSettings = Field(default_factory=OnDemandSettings)
    compliance: ComplianceSettings = Field(default_factory=ComplianceSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()
