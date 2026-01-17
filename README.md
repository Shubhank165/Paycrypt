# PayCrypt 🔐

**Privacy-Preserving AI Platform for Payment Fraud Detection**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

PayCrypt is an end-to-end, production-grade platform that combines **Federated Learning**, **Generative AI**, and **Agentic AI** for privacy-preserving payment fraud detection. It enables financial institutions to collaboratively train fraud detection models without sharing sensitive transaction data.

---

## 🌟 Key Features

### 🔒 Federated Learning
- **Cross-silo federated learning** across multiple financial institutions
- **Secure aggregation** with homomorphic encryption (Paillier scheme)
- **Byzantine-robust aggregation** for resilience against malicious clients
- **Differential privacy** support for additional privacy guarantees
- Built on [Flower](https://flower.dev/) framework

### 🎭 Generative AI
- **FraudGAN**: Adversarial network for generating synthetic fraud patterns
- **Conditional GAN**: Generate specific fraud types (card-not-present, account takeover, etc.)
- **Diffusion Model**: High-quality fraud sample generation using DDPM
- **Attack Simulator**: Simulate burst attacks, low-and-slow attacks, coordinated fraud rings

### 🤖 Agentic AI Layer (5 Autonomous Agents)
Built with [LangGraph](https://github.com/langchain-ai/langgraph):

| Agent | Responsibility |
|-------|----------------|
| **FraudDetectionAgent** | Real-time transaction scoring, risk assessment, decision making |
| **ModelAdaptationAgent** | Drift detection, automatic retraining triggers, A/B testing |
| **FraudEvolutionAgent** | Generate emerging fraud patterns, stress test models |
| **ExplainabilityAgent** | SHAP-based explanations, regulatory-compliant narratives |
| **AnalystChatAgent** | Conversational interface for fraud analysts (RAG-powered) |

### ⚡ Real-time Pipeline
- **<150ms latency** for transaction scoring
- **Batched inference** for efficiency
- **Feature caching** for repeated customers
- **Kafka/Redis Streams** integration
- **FastAPI** REST endpoints

### 📋 Compliance & Security
- **GDPR-compliant** PII handling with masking and encryption
- **PCI-DSS** compatible data retention policies
- **Immutable audit trail** with hash chain verification
- **Data minimization** per processing purpose

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         PayCrypt Platform                            │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │
│  │   FastAPI   │  │   Kafka/    │  │  PostgreSQL │  │    Redis    │ │
│  │   Gateway   │  │   Redis     │  │   Metadata  │  │    Cache    │ │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘ │
│         │                │                │                │        │
│  ┌──────┴────────────────┴────────────────┴────────────────┴──────┐ │
│  │                     Agent Orchestrator                         │ │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐  │ │
│  │  │ Fraud   │ │ Model   │ │ Fraud   │ │ Explain │ │ Analyst │  │ │
│  │  │Detection│ │Adaption │ │Evolution│ │ ability │ │  Chat   │  │ │
│  │  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘  │ │
│  └───────┴───────────┴───────────┴───────────┴───────────┴───────┘ │
│                              │                                      │
│  ┌───────────────────────────┴───────────────────────────────────┐ │
│  │                    Inference Pipeline                          │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │ │
│  │  │  Encoder    │  │  Ensemble   │  │   Drift Detector    │   │ │
│  │  │  (Features) │  │  Classifier │  │   (KS, PSI, ADWIN)  │   │ │
│  │  └─────────────┘  └─────────────┘  └─────────────────────┘   │ │
│  └───────────────────────────────────────────────────────────────┘ │
│                              │                                      │
│  ┌───────────────────────────┴───────────────────────────────────┐ │
│  │                  Federated Learning Layer                      │ │
│  │  ┌─────────────┐              ┌──────────────────────────┐    │ │
│  │  │  FL Server  │◄────────────►│  FL Clients (Institutions)│    │ │
│  │  │  (Flower)   │   Encrypted  │  Bank A │ Bank B │ Bank C │    │ │
│  │  └─────────────┘   Updates    └──────────────────────────┘    │ │
│  └───────────────────────────────────────────────────────────────┘ │
│                              │                                      │
│  ┌───────────────────────────┴───────────────────────────────────┐ │
│  │                  Generative AI Layer                           │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌───────────────────┐      │ │
│  │  │  FraudGAN   │  │  Diffusion  │  │  Attack Simulator │      │ │
│  │  └─────────────┘  └─────────────┘  └───────────────────┘      │ │
│  └───────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📦 Installation

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (for development)
- Kubernetes cluster (for production)

### Quick Start

```bash
# Clone the repository
git clone https://github.com/your-org/paycrypt.git
cd paycrypt

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[all]"

# Start development stack
docker-compose up -d

# Run the API server
uvicorn paycrypt.api.endpoints:app --reload --host 0.0.0.0 --port 8000
```

### Installation Options

```bash
# Core only
pip install -e .

# With federated learning
pip install -e ".[federated]"

# With generative models
pip install -e ".[generative]"

# With agents
pip install -e ".[agents]"

# All features
pip install -e ".[all]"

# Development dependencies
pip install -e ".[dev]"
```

---

## 🚀 Quick Start Guide

### 1. Score a Transaction

```python
import asyncio
from datetime import datetime, timezone
from paycrypt.api.pipeline import InferencePipeline, PipelineConfig
from paycrypt.core.models import Transaction

async def score_transaction():
    # Initialize pipeline
    pipeline = InferencePipeline(PipelineConfig())
    await pipeline.start()
    
    # Create transaction
    transaction = Transaction(
        transaction_id="txn_123",
        timestamp=datetime.now(timezone.utc),
        amount=1500.00,
        currency="USD",
        merchant_id="merchant_abc",
        merchant_category_code="5411",
        customer_id="cust_xyz",
        card_id="card_001",
        country_code="US",
        is_online=True,
    )
    
    # Score transaction
    assessment = await pipeline.score_transaction(transaction)
    
    print(f"Risk Score: {assessment.risk_score:.2f}")
    print(f"Decision: {assessment.decision}")
    print(f"Latency: {assessment.processing_time_ms:.1f}ms")
    
    await pipeline.stop()

asyncio.run(score_transaction())
```

### 2. Generate Synthetic Fraud

```python
from paycrypt.generative import (
    TransactionSynthesizer,
    SynthesisConfig,
    FraudType,
    FraudDifficulty,
    GenerativeModelType,
)

# Initialize synthesizer
synthesizer = TransactionSynthesizer()

# Configure synthesis
config = SynthesisConfig(
    model_type=GenerativeModelType.CONDITIONAL_GAN,
    num_samples=100,
    fraud_type=FraudType.ACCOUNT_TAKEOVER,
    difficulty=FraudDifficulty.HARD,
)

# Generate fraud samples
result = synthesizer.synthesize(config)

print(f"Generated {len(result.transactions)} transactions")
print(f"Average quality: {result.metadata['avg_quality']:.2f}")
```

### 3. Run Federated Learning

```python
from paycrypt.federated import FederatedLearningServer, FederatedLearningClient

# On the server (orchestrator)
server = FederatedLearningServer(
    min_clients=3,
    num_rounds=10,
    fraction_fit=0.8,
)
server.start()

# On each client (financial institution)
client = FederatedLearningClient(
    server_address="fl-server:8080",
    client_id="bank_a",
)
client.start()
```

### 4. Use the REST API

```bash
# Score a transaction
curl -X POST http://localhost:8000/v1/transactions/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_123",
    "timestamp": "2024-01-15T10:30:00Z",
    "amount": 1500.00,
    "currency": "USD",
    "merchant_id": "merchant_abc",
    "merchant_category_code": "5411",
    "customer_id": "cust_xyz",
    "card_id": "card_001",
    "country_code": "US",
    "is_online": true
  }'

# Get explanation
curl -X POST http://localhost:8000/v1/transactions/explain \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_123",
    "include_counterfactuals": true
  }'

# Health check
curl http://localhost:8000/health
```

---

## 🔧 Configuration

PayCrypt uses environment variables and Pydantic settings for configuration:

```bash
# Core settings
PAYCRYPT_ENVIRONMENT=production
PAYCRYPT_DEBUG=false
PAYCRYPT_LOG_LEVEL=INFO

# Database
PAYCRYPT_DB_HOST=localhost
PAYCRYPT_DB_PORT=5432
PAYCRYPT_DB_USER=paycrypt
PAYCRYPT_DB_PASSWORD=secret
PAYCRYPT_DB_NAME=paycrypt

# Redis
PAYCRYPT_REDIS_HOST=localhost
PAYCRYPT_REDIS_PORT=6379

# Kafka
PAYCRYPT_KAFKA_BOOTSTRAP_SERVERS=localhost:9092

# Inference
PAYCRYPT_INFERENCE_MAX_LATENCY_MS=150
PAYCRYPT_INFERENCE_ENABLE_BATCHING=true

# Federated Learning
PAYCRYPT_FL_MIN_CLIENTS=3
PAYCRYPT_FL_ROUNDS=100
PAYCRYPT_FL_SECURE_AGGREGATION=true

# Compliance
PAYCRYPT_PII_SALT=your-random-salt
PAYCRYPT_ENCRYPTION_KEY=32-byte-key
```

---

## 📊 API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/transactions/score` | Score single transaction |
| POST | `/v1/transactions/score/batch` | Score batch of transactions |
| POST | `/v1/transactions/explain` | Get fraud explanation |
| GET | `/v1/model/info` | Get model information |
| POST | `/v1/feedback` | Submit ground truth feedback |
| POST | `/v1/agents/file-retrieval` | Fetch and analyze files (On-Demand) |
| POST | `/v1/agents/excel-processor` | Process Excel files (On-Demand) |
| POST | `/v1/agents/knowledge/ingest` | Ingest documents (On-Demand) |
| POST | `/v1/agents/knowledge/query` | Query knowledge base (On-Demand) |
| POST | `/v1/agents/directory-ingest` | Batch process directories (On-Demand) |
| POST | `/v1/agents/fraud-analysis` | AI fraud analysis (On-Demand) |
| POST | `/v1/agents/chat` | Agent chat interface (On-Demand) |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness probe |
| GET | `/live` | Liveness probe |
| GET | `/metrics` | Prometheus metrics |

### Response Format

```json
{
  "transaction_id": "txn_123",
  "risk_score": 0.85,
  "risk_level": "high",
  "decision": "review",
  "confidence": 0.92,
  "processing_time_ms": 45.2,
  "model_version": "v1.2.3",
  "requires_review": true,
  "reasons": [
    "Unusual transaction amount",
    "New device detected"
  ]
}
```

---

## 🔌 On-Demand.io Integration

PayCrypt integrates with [On-Demand.io](https://app.on-demand.io) AI agents for enhanced fraud detection workflows.

### Available Agents

| Agent | Endpoint | Description |
|-------|----------|-------------|
| **File Retrieval** | `POST /v1/agents/file-retrieval` | Fetch and analyze files from URLs |
| **Excel Processor** | `POST /v1/agents/excel-processor` | Parse, validate, and fix Excel transaction files |
| **Knowledge Ingest** | `POST /v1/agents/knowledge/ingest` | Ingest documents into vector knowledge base |
| **Knowledge Query** | `POST /v1/agents/knowledge/query` | Query ingested knowledge base |
| **Directory Ingest** | `POST /v1/agents/directory-ingest` | Batch process entire directories of files |
| **Fraud Analysis** | `POST /v1/agents/fraud-analysis` | AI-powered fraud pattern analysis |
| **Agent Chat** | `POST /v1/agents/chat` | General conversational interface |

### Configuration

```bash
# Required - your On-Demand.io API key
export ONDEMAND_API_KEY=your-api-key

# Optional - customize settings
export ONDEMAND_BASE_URL=https://api.on-demand.io
export ONDEMAND_TIMEOUT_SECONDS=30
export ONDEMAND_DEFAULT_ENDPOINT_ID=predefined-openai-gpt4.1
```

### Usage Examples

#### Analyze Fraud Patterns

```bash
curl -X POST http://localhost:8000/v1/agents/fraud-analysis \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Analyze this transaction for fraud patterns",
    "transaction_data": {
      "amount": 15000,
      "merchant": "Unknown Online Store",
      "country": "NG",
      "is_online": true
    },
    "include_recommendations": true
  }'
```

#### Process Excel Transaction File

```bash
curl -X POST http://localhost:8000/v1/agents/excel-processor \
  -H "Content-Type: application/json" \
  -d '{
    "file_url": "https://example.com/transactions.xlsx",
    "sheet_name": "Sheet1",
    "fix_issues": true,
    "validate": true
  }'
```

#### Ingest Knowledge Documents

```bash
curl -X POST http://localhost:8000/v1/agents/knowledge/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "content": "Card-not-present fraud typically occurs...",
        "title": "CNP Fraud Patterns",
        "doc_type": "fraud_pattern",
        "metadata": {"category": "cnp", "severity": "high"}
      }
    ],
    "namespace": "fraud_knowledge"
  }'
```

#### Query Knowledge Base

```bash
curl -X POST http://localhost:8000/v1/agents/knowledge/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the common patterns in account takeover fraud?",
    "namespace": "fraud_knowledge",
    "top_k": 5
  }'
```

### Python SDK Usage

```python
import asyncio
from paycrypt.integrations import OnDemandAgentOrchestrator

async def main():
    async with OnDemandAgentOrchestrator() as orchestrator:
        # Analyze fraud
        result = await orchestrator.analyze_fraud(
            query="Is this transaction suspicious?",
            transaction_data={
                "amount": 5000,
                "merchant": "Crypto Exchange",
                "is_online": True
            }
        )
        print(f"Analysis: {result.response}")
        
        # Process Excel file
        excel_result = await orchestrator.process_excel(
            file_url="https://example.com/data.xlsx",
            fix_issues=True
        )
        print(f"Rows: {excel_result.row_count}")

asyncio.run(main())
```

---

## 🏭 Deployment

### Docker Compose (Development)

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f api

# Stop services
docker-compose down
```

### Kubernetes (Production)

```bash
# Create namespace
kubectl apply -f deploy/k8s/namespace.yaml

# Apply configurations
kubectl apply -f deploy/k8s/configmap.yaml
kubectl apply -f deploy/k8s/secrets.yaml

# Deploy services
kubectl apply -f deploy/k8s/api-deployment.yaml
kubectl apply -f deploy/k8s/fl-server-statefulset.yaml
kubectl apply -f deploy/k8s/ingress.yaml

# Check status
kubectl get pods -n paycrypt
```

---

## 📈 Monitoring

PayCrypt exposes Prometheus metrics at `/metrics`:

- `paycrypt_requests_total` - Total requests processed
- `paycrypt_latency_p50_ms` - P50 latency
- `paycrypt_latency_p99_ms` - P99 latency
- `paycrypt_decisions_total{decision="approve|decline|review"}` - Decisions by type

Access Grafana dashboards at `http://localhost:3000` (admin/admin).

---

## 🔐 Security & Compliance

### PII Handling

```python
from paycrypt.compliance import PIIMasker, PIIType

masker = PIIMasker()

# Mask credit card (keeps last 4 digits for PCI-DSS)
masked = masker.mask("4111-1111-1111-1234", PIIType.CREDIT_CARD)
# Result: "****-****-****-1234"

# Mask email
masked = masker.mask("john.doe@example.com", PIIType.EMAIL)
# Result: "j*******@example.com"
```

### Audit Trail

```python
from paycrypt.compliance import AuditLogger

audit = AuditLogger(enable_hash_chain=True)

# Log model inference
audit.log_model_inference(
    transaction_id="txn_123",
    model_version="v1.0.0",
    risk_score=0.85,
    decision="review",
    latency_ms=45.2,
)

# Verify chain integrity
is_valid, errors = audit.verify_chain_integrity()
```

### Data Retention

```python
from paycrypt.compliance import RetentionManager

manager = RetentionManager()

# Track data with automatic expiry
manager.track_record("txn_123", "transaction")

# Process expired records
await manager.process_expired()

# Handle GDPR deletion request
result = manager.request_deletion("txn_123", "user_456", "GDPR request")
```

---

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=paycrypt --cov-report=html

# Run specific test file
pytest tests/test_pipeline.py -v

# Run integration tests
pytest tests/integration/ -v --slow
```

---

## 📚 Project Structure

```
paycrypt/
├── src/paycrypt/
│   ├── agents/           # LangGraph agents
│   │   ├── analyst_chat.py
│   │   ├── base.py
│   │   ├── explainability.py
│   │   ├── fraud_detection.py
│   │   ├── fraud_evolution.py
│   │   ├── model_adaptation.py
│   │   └── orchestrator.py
│   ├── api/              # FastAPI endpoints
│   │   ├── endpoints.py
│   │   ├── models.py
│   │   └── pipeline.py
│   ├── compliance/       # GDPR/PCI-DSS
│   │   ├── audit.py
│   │   ├── pii.py
│   │   └── retention.py
│   ├── core/             # Core interfaces
│   │   ├── config.py
│   │   ├── events.py
│   │   ├── interfaces.py
│   │   ├── logging.py
│   │   └── models.py
│   ├── federated/        # FL with Flower
│   │   ├── aggregation.py
│   │   ├── client.py
│   │   ├── encryption.py
│   │   └── server.py
│   ├── generative/       # GAN/Diffusion
│   │   ├── fraud_diffusion.py
│   │   ├── fraud_gan.py
│   │   └── synthesizer.py
│   └── models/           # ML models
│       ├── classifier.py
│       ├── drift.py
│       └── encoder.py
├── deploy/
│   ├── k8s/              # Kubernetes manifests
│   └── prometheus/       # Monitoring config
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Flower](https://flower.dev/) - Federated Learning framework
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent orchestration
- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [PyTorch](https://pytorch.org/) - Deep learning framework

---

<p align="center">
  Built with ❤️ for secure, privacy-preserving fraud detection
</p>
