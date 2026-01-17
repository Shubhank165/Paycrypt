# PayCrypt: Privacy-Preserving AI Platform for Payment Fraud Detection

## Overview

PayCrypt is a production-grade, privacy-preserving AI platform for payment fraud detection that combines:

- **Federated Learning** across multiple financial institutions
- **Generative AI** for fraud simulation and stress-testing
- **Agentic AI** for autonomous monitoring, adaptation, and explainability
- **Real-time transaction risk scoring** with sub-150ms latency
- **Regulatory-compliant explanations** (GDPR, PCI-DSS)

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         CENTRAL AGGREGATION SERVER                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │   FL Server  │  │Model Registry│  │Secure Aggreg │  │  Monitoring  │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                              ▲
                              │ Encrypted Model Updates Only
                              │ (No Raw Data Leaves Institutions)
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│   INSTITUTION A  │  │   INSTITUTION B  │  │   INSTITUTION C  │
│  ┌────────────┐  │  │  ┌────────────┐  │  │  ┌────────────┐  │
│  │ FL Client  │  │  │  │ FL Client  │  │  │  │ FL Client  │  │
│  ├────────────┤  │  │  ├────────────┤  │  │  ├────────────┤  │
│  │Local Model │  │  │  │Local Model │  │  │  │Local Model │  │
│  ├────────────┤  │  │  ├────────────┤  │  │  ├────────────┤  │
│  │Fraud GAN   │  │  │  │Fraud GAN   │  │  │  │Fraud GAN   │  │
│  ├────────────┤  │  │  ├────────────┤  │  │  ├────────────┤  │
│  │  Agents    │  │  │  │  Agents    │  │  │  │  Agents    │  │
│  ├────────────┤  │  │  ├────────────┤  │  │  ├────────────┤  │
│  │ Event Bus  │  │  │  │ Event Bus  │  │  │  │ Event Bus  │  │
│  └────────────┘  │  │  └────────────┘  │  │  └────────────┘  │
└──────────────────┘  └──────────────────┘  └──────────────────┘
```

## Key Features

### 🔒 Privacy-First Design
- Raw transaction data **never leaves** an institution
- Cross-silo federated learning with secure aggregation
- Optional homomorphic encryption layer
- PII masking and pseudonymization

### 🤖 Agentic AI Layer
Five autonomous agents powered by LangGraph:

1. **FraudDetectionAgent**: Real-time transaction scoring
2. **ModelAdaptationAgent**: Drift detection and retraining triggers
3. **FraudEvolutionAgent**: Adversarial testing with synthetic fraud
4. **ExplainabilityAgent**: SHAP explanations + regulatory narratives
5. **AnalystChatAgent**: Conversational fraud investigation interface

### ⚡ Real-Time Performance
- Target latency: <150ms for risk scoring
- Streaming architecture with Kafka/Redis Streams
- Async processing for non-critical paths

### 📊 Compliance Ready
- GDPR-compliant explanations
- PCI-DSS audit logging
- Configurable data retention
- Complete decision traceability

## Repository Structure

```
paycrypt/
├── src/
│   ├── core/                    # Core interfaces and utilities
│   ├── federated/               # Federated learning components
│   ├── models/                  # ML models (fraud classifier, GAN)
│   ├── agents/                  # LangGraph autonomous agents
│   ├── pipeline/                # Real-time processing pipeline
│   ├── api/                     # FastAPI services
│   ├── compliance/              # Audit, masking, retention
│   └── events/                  # Event bus and messaging
├── config/                      # Configuration files
├── deploy/                      # Deployment manifests
│   ├── docker/                  # Dockerfiles
│   └── kubernetes/              # K8s manifests
├── tests/                       # Test suites
├── scripts/                     # Utility scripts
├── data/                        # Mock data generators
└── docs/                        # Extended documentation
```

## Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- Redis (for local dev event bus)
- PostgreSQL (for metadata)

### Local Development

```bash
# Clone and setup
cd paycrypt
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start infrastructure
docker-compose up -d redis postgres

# Run FL server
python -m src.federated.server

# Run FL client (in separate terminal)
python -m src.federated.client --institution-id inst_001

# Run API server
python -m src.api.main

# Run agents
python -m src.agents.runner
```

### Docker Compose (Full Stack)

```bash
docker-compose -f deploy/docker/docker-compose.yml up
```

## Federated Learning Flow

1. **Initialization**: Central server initializes global model
2. **Distribution**: Global model sent to participating institutions
3. **Local Training**: Each institution trains on local data
4. **Secure Aggregation**: Encrypted model updates aggregated
5. **Model Update**: New global model distributed
6. **Repeat**: Continuous improvement across institutions

```
Round N:
  Server → [Global Model v(N)] → Institutions
  Institutions → [Local Training] → Model Updates
  Updates → [Secure Aggregation] → Server
  Server → [FedAvg/FedProx] → Global Model v(N+1)
```

## Agent Interaction

Agents communicate via a shared event bus:

```
Transaction → FraudDetectionAgent → Risk Score
                    ↓
              ExplainabilityAgent → SHAP Explanation
                    ↓
              ModelAdaptationAgent → Drift Check
                    ↓
              FraudEvolutionAgent → Synthetic Testing
                    ↓
              AnalystChatAgent ← Analyst Query
```

## API Endpoints

### Transaction Scoring
```
POST /api/v1/transactions/score
{
  "transaction_id": "txn_123",
  "amount": 1500.00,
  "merchant_category": "electronics",
  "features": {...}
}
```

### Explanation
```
GET /api/v1/explanations/{transaction_id}
```

### Analyst Chat
```
POST /api/v1/chat
{
  "query": "Why was transaction txn_123 flagged?"
}
```

## Configuration

Environment variables:
- `PAYCRYPT_ENV`: development/staging/production
- `FL_SERVER_HOST`: Federated learning server address
- `REDIS_URL`: Event bus connection
- `POSTGRES_URL`: Metadata database
- `ENCRYPTION_ENABLED`: Enable homomorphic encryption

## Testing Status

✅ **All 21 tests pass** (as of 2026-01-17)

```bash
# Setup virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run tests
pytest tests/ -v

# Run integration test
python -m src.demo.integration
```

### Tested Components
- ✅ Core modules (types, config, logging)
- ✅ ML models (FraudClassifier, FraudGAN, Encoder)
- ✅ Federated learning (FedAvg, Server, Client)
- ✅ Agents (FraudDetection, ModelAdaptation, Explainability)
- ✅ Prometheus metrics (15 custom metrics)
- ✅ FastAPI application (21 routes)
- ✅ Fraud graph analysis (NetworkX)
- ✅ Demo integration module
- ✅ PII masking and GDPR compliance
- ✅ PCI-DSS validation

## License

Proprietary - All Rights Reserved

## Contributing

See CONTRIBUTING.md for development guidelines.
