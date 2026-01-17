-- PayCrypt Database Initialization Script

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create schemas
CREATE SCHEMA IF NOT EXISTS audit;
CREATE SCHEMA IF NOT EXISTS models;
CREATE SCHEMA IF NOT EXISTS gdpr;

-- ============================================================================
-- Audit Tables
-- ============================================================================

CREATE TABLE audit.events (
    event_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    event_type VARCHAR(100) NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    severity VARCHAR(20) NOT NULL DEFAULT 'info',
    actor VARCHAR(255) NOT NULL,
    resource VARCHAR(255),
    action VARCHAR(100),
    details JSONB DEFAULT '{}',
    metadata JSONB DEFAULT '{}',
    previous_hash VARCHAR(64),
    hash VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_audit_events_timestamp ON audit.events(timestamp);
CREATE INDEX idx_audit_events_type ON audit.events(event_type);
CREATE INDEX idx_audit_events_actor ON audit.events(actor);

-- ============================================================================
-- Model Registry Tables
-- ============================================================================

CREATE TABLE models.registry (
    model_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255) NOT NULL,
    version VARCHAR(50) NOT NULL,
    architecture VARCHAR(100) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'inactive',
    file_path VARCHAR(500),
    file_hash VARCHAR(64),
    metrics JSONB DEFAULT '{}',
    hyperparameters JSONB DEFAULT '{}',
    training_metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deployed_at TIMESTAMPTZ,
    UNIQUE(name, version)
);

CREATE INDEX idx_models_name ON models.registry(name);
CREATE INDEX idx_models_status ON models.registry(status);

CREATE TABLE models.training_runs (
    run_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_id UUID REFERENCES models.registry(model_id),
    round_number INTEGER NOT NULL,
    participating_clients INTEGER NOT NULL,
    metrics JSONB DEFAULT '{}',
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    status VARCHAR(20) NOT NULL DEFAULT 'running'
);

CREATE INDEX idx_training_runs_model ON models.training_runs(model_id);

-- ============================================================================
-- GDPR Tables
-- ============================================================================

CREATE TABLE gdpr.data_subject_requests (
    request_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    subject_id VARCHAR(255) NOT NULL,
    right_type VARCHAR(50) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    request_date TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    due_date TIMESTAMPTZ NOT NULL,
    completed_date TIMESTAMPTZ,
    verified BOOLEAN DEFAULT FALSE,
    verification_method VARCHAR(100),
    verified_date TIMESTAMPTZ,
    details JSONB DEFAULT '{}',
    notes TEXT[],
    result_summary TEXT,
    result_data JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_gdpr_subject ON gdpr.data_subject_requests(subject_id);
CREATE INDEX idx_gdpr_status ON gdpr.data_subject_requests(status);
CREATE INDEX idx_gdpr_due_date ON gdpr.data_subject_requests(due_date);

-- ============================================================================
-- Transaction Decision Tables (for audit and analytics)
-- ============================================================================

CREATE TABLE audit.transaction_decisions (
    decision_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    transaction_id VARCHAR(255) NOT NULL,
    risk_score DECIMAL(5,4) NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    decision VARCHAR(20) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    latency_ms DECIMAL(10,2),
    cached BOOLEAN DEFAULT FALSE,
    explanation JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_decisions_transaction ON audit.transaction_decisions(transaction_id);
CREATE INDEX idx_decisions_created ON audit.transaction_decisions(created_at);
CREATE INDEX idx_decisions_risk_level ON audit.transaction_decisions(risk_level);

-- ============================================================================
-- Functions
-- ============================================================================

-- Function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Apply trigger to tables with updated_at
CREATE TRIGGER update_models_registry_updated_at
    BEFORE UPDATE ON models.registry
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_gdpr_requests_updated_at
    BEFORE UPDATE ON gdpr.data_subject_requests
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- Initial Data
-- ============================================================================

-- Insert a placeholder model entry
INSERT INTO models.registry (name, version, architecture, status)
VALUES ('fraud_classifier', '0.0.1', 'mlp', 'inactive');

COMMIT;
