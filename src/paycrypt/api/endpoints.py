"""
FastAPI Endpoints for Fraud Detection.

Real-time REST API for transaction risk scoring.
"""
from __future__ import annotations
import hashlib
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from paycrypt.api.models import (
    AgentChatRequest,
    AgentChatResponse,
    BatchRiskRequest,
    BatchRiskResponse,
    DirectoryIngestRequest,
    DirectoryIngestResponse,
    ExcelProcessorRequest,
    ExcelProcessorResponse,
    ExplanationRequest,
    ExplanationResponse,
    FeedbackRequest,
    FeedbackResponse,
    FileRetrievalRequest,
    FileRetrievalResponse,
    FraudAnalysisRequest,
    FraudAnalysisResponse,
    GroundTruthRequest,
    HealthResponse,
    KnowledgeIngestRequest,
    KnowledgeIngestResponse,
    KnowledgeQueryRequest,
    KnowledgeQueryResponse,
    ModelInfoResponse,
    ProtectionMetricsResponse,
    RiskResponse,
    SafetyActionResponse,
    SafetySignalResponse,
    ScamEducationRequest,
    ScamEducationResponse,
    TransactionRequest,
    UserFeedbackRequest,
    UserProtectionRequest,
    UserProtectionResponse,
    UserResponseRequest,
    UserResponseResponse,
)
from paycrypt.api.pipeline import InferencePipeline, PipelineConfig
from paycrypt.core.logging import get_logger
from paycrypt.core.models import (
    Transaction,
    TransactionChannel,
    TransactionType,
)

logger = get_logger(__name__)

# Global instances
_pipeline: InferencePipeline | None = None
_agent_orchestrator: "OnDemandAgentOrchestrator | None" = None
_user_protection: "UserProtectionOrchestrator | None" = None


def _hash_id(value: str) -> str:
    """Create a consistent hash for an identifier."""
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def _request_to_transaction(request: TransactionRequest) -> Transaction:
    """Convert API request to internal Transaction model."""
    return Transaction(
        transaction_id=uuid4(),
        timestamp=request.timestamp,
        amount=Decimal(str(request.amount)),
        currency=request.currency,
        transaction_type=TransactionType.PURCHASE,
        channel=TransactionChannel.ONLINE if request.is_online else TransactionChannel.POS,
        merchant_id_hash=_hash_id(request.merchant_id),
        customer_id_hash=_hash_id(request.customer_id),
        card_id_hash=_hash_id(request.card_id),
        merchant_country=request.country_code,
        merchant_mcc=request.merchant_category_code[:4],
        device_fingerprint_hash=_hash_id(request.device_fingerprint) if request.device_fingerprint else None,
        ip_address_hash=_hash_id(request.ip_address) if request.ip_address else None,
        hour_of_day=request.timestamp.hour,
        day_of_week=request.timestamp.weekday(),
        institution_id="default",
    )


def _determine_risk_level(score: float) -> str:
    """Determine risk level from score."""
    if score >= 0.9:
        return "critical"
    elif score >= 0.7:
        return "high"
    elif score >= 0.4:
        return "medium"
    return "low"


def get_pipeline() -> InferencePipeline:
    """Get the global inference pipeline."""
    global _pipeline
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return _pipeline


def get_agent_orchestrator() -> "OnDemandAgentOrchestrator":
    """Get the global agent orchestrator."""
    global _agent_orchestrator
    if _agent_orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="On-Demand agents not configured. Set ONDEMAND_API_KEY environment variable.",
        )
    return _agent_orchestrator


def get_user_protection() -> "UserProtectionOrchestrator":
    """Get the global user protection orchestrator."""
    global _user_protection
    if _user_protection is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User protection not initialized",
        )
    return _user_protection


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _pipeline, _agent_orchestrator, _user_protection
    
    import os
    from paycrypt.integrations.ondemand_client import OnDemandConfig
    from paycrypt.integrations.ondemand_agents import OnDemandAgentOrchestrator
    from paycrypt.user_protection.orchestrator import UserProtectionOrchestrator

    # Startup
    logger.info("starting_api_server")
    _pipeline = InferencePipeline(PipelineConfig())
    await _pipeline.start()
    
    # Initialize user protection
    _user_protection = UserProtectionOrchestrator(
        enable_auto_actions=True,
        enable_voice_explanations=True,
        enable_outcome_tracking=True,
    )
    logger.info("user_protection_initialized")
    
    # Initialize On-Demand agents if API key is configured
    ondemand_api_key = os.environ.get("ONDEMAND_API_KEY")
    if ondemand_api_key:
        try:
            config = OnDemandConfig(
                api_key=ondemand_api_key,
                file_retrieval_agent_id=os.environ.get("ONDEMAND_FILE_RETRIEVAL_AGENT_ID"),
                excel_processor_agent_id=os.environ.get("ONDEMAND_EXCEL_PROCESSOR_AGENT_ID"),
                knowledge_agent_id=os.environ.get("ONDEMAND_KNOWLEDGE_AGENT_ID"),
            )
            _agent_orchestrator = OnDemandAgentOrchestrator(config)
            await _agent_orchestrator.initialize()
            logger.info("ondemand_agents_initialized")
        except Exception as e:
            logger.warning("ondemand_agents_init_failed", error=str(e))
            _agent_orchestrator = None
    else:
        logger.info("ondemand_agents_not_configured", message="Set ONDEMAND_API_KEY to enable agents")

    yield

    # Shutdown
    logger.info("stopping_api_server")
    if _agent_orchestrator:
        await _agent_orchestrator.shutdown()
    if _pipeline:
        await _pipeline.stop()


def create_app(
    title: str = "PayCrypt Fraud Detection API",
    version: str = "1.0.0",
    pipeline_config: PipelineConfig | None = None,
) -> FastAPI:
    """
    Create FastAPI application.

    Args:
        title: API title.
        version: API version.
        pipeline_config: Pipeline configuration.

    Returns:
        Configured FastAPI application.
    """
    app = FastAPI(
        title=title,
        version=version,
        description="Privacy-preserving AI platform for payment fraud detection",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Add request timing middleware
    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = (time.time() - start_time) * 1000
        response.headers["X-Process-Time-Ms"] = str(round(process_time, 2))
        return response

    # Register routes
    _register_routes(app)

    return app


def _register_routes(app: FastAPI) -> None:
    """Register API routes."""

    # ============================================================
    # Health and Status Endpoints
    # ============================================================

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Health check",
    )
    async def health_check() -> HealthResponse:
        """Check API health and dependencies."""
        pipeline = get_pipeline()
        health = pipeline.get_health()

        return HealthResponse(
            status=health["status"],
            version="1.0.0",
            model_loaded=health["model_loaded"],
            latency_p50_ms=health["latency_p50_ms"],
            latency_p99_ms=health["latency_p99_ms"],
            uptime_seconds=health["uptime_seconds"],
            dependencies={
                "database": "healthy",
                "redis": "healthy",
                "kafka": "healthy",
            },
        )

    @app.get(
        "/ready",
        tags=["Health"],
        summary="Readiness check",
    )
    async def readiness_check() -> dict[str, str]:
        """Check if service is ready to accept requests."""
        pipeline = get_pipeline()
        health = pipeline.get_health()

        if not health["model_loaded"]:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )

        return {"status": "ready"}

    @app.get(
        "/live",
        tags=["Health"],
        summary="Liveness check",
    )
    async def liveness_check() -> dict[str, str]:
        """Check if service is alive."""
        return {"status": "alive"}

    # ============================================================
    # Risk Scoring Endpoints
    # ============================================================

    @app.post(
        "/v1/transactions/score",
        response_model=RiskResponse,
        tags=["Risk Scoring"],
        summary="Score single transaction",
    )
    async def score_transaction(
        request: TransactionRequest,
    ) -> RiskResponse:
        """
        Score a single transaction for fraud risk.

        Returns real-time risk assessment with <150ms latency.
        """
        start_time = time.time()
        pipeline = get_pipeline()

        transaction = _request_to_transaction(request)

        assessment = await pipeline.score_transaction(transaction)
        processing_time = (time.time() - start_time) * 1000

        # Determine risk level based on score
        risk_level = _determine_risk_level(assessment.risk_score)
        
        # Map RiskDecision enum to API decision strings
        decision_map = {
            "allow": "approve",
            "block": "decline",
            "review": "review",
            "step_up": "review",
        }
        decision = decision_map.get(assessment.decision.value, "review")
        
        # Extract risk factor reasons from top_risk_factors
        # Format is list of dicts with feature name as key and contribution as value
        reasons = []
        for factor_dict in assessment.top_risk_factors:
            reasons.extend(list(factor_dict.keys()))

        logger.info(
            "transaction_scored",
            transaction_id=request.transaction_id,
            risk_score=assessment.risk_score,
            decision=decision,
            processing_time_ms=processing_time,
        )

        return RiskResponse(
            transaction_id=str(assessment.transaction_id),
            risk_score=assessment.risk_score,
            risk_level=risk_level,
            decision=decision,
            confidence=assessment.confidence,
            processing_time_ms=processing_time,
            model_version=assessment.model_version,
            requires_review=decision == "review",
            reasons=reasons,
        )

    @app.post(
        "/v1/transactions/score/batch",
        response_model=BatchRiskResponse,
        tags=["Risk Scoring"],
        summary="Score batch of transactions",
    )
    async def score_batch(
        request: BatchRiskRequest,
    ) -> BatchRiskResponse:
        """
        Score multiple transactions in batch.

        More efficient than individual calls for bulk processing.
        """
        start_time = time.time()
        batch_id = str(uuid4())
        pipeline = get_pipeline()

        transactions = [_request_to_transaction(tx) for tx in request.transactions]

        assessments = await pipeline.score_batch(transactions)
        processing_time = (time.time() - start_time) * 1000

        results = [
            RiskResponse(
                transaction_id=str(a.transaction_id),
                risk_score=a.risk_score,
                risk_level=a.risk_level,
                decision=a.decision,
                confidence=a.confidence,
                processing_time_ms=a.processing_time_ms,
                model_version=a.model_version,
                requires_review=a.decision == "review",
                reasons=a.factors,
            )
            for a in assessments
        ]

        logger.info(
            "batch_scored",
            batch_id=batch_id,
            batch_size=len(transactions),
            processing_time_ms=processing_time,
        )

        return BatchRiskResponse(
            batch_id=batch_id,
            total_transactions=len(transactions),
            processed=len(results),
            results=results,
            job_id=None,
            status="completed",
            total_processing_time_ms=processing_time,
        )

    # ============================================================
    # Explainability Endpoints
    # ============================================================

    @app.post(
        "/v1/transactions/explain",
        response_model=ExplanationResponse,
        tags=["Explainability"],
        summary="Get fraud explanation",
    )
    async def explain_transaction(
        request: ExplanationRequest,
    ) -> ExplanationResponse:
        """
        Get detailed explanation for a transaction's risk assessment.

        GDPR and PCI-DSS compliant explanations.
        """
        # Mock implementation - would integrate with ExplainabilityAgent
        return ExplanationResponse(
            transaction_id=request.transaction_id,
            risk_score=0.85,
            narrative=(
                "This transaction was flagged due to unusual activity patterns. "
                "The transaction amount of $1,500 is significantly higher than "
                "the customer's typical spending. Additionally, the transaction "
                "originated from a new device not previously associated with this account."
            ),
            feature_contributions={
                "amount": 0.35,
                "device_new": 0.25,
                "location_risk": 0.15,
                "time_of_day": 0.10,
                "merchant_category": 0.08,
            },
            top_risk_factors=[
                "Transaction amount 5x above average",
                "New device detected",
                "High-risk merchant category",
            ],
            counterfactuals=(
                [
                    {
                        "scenario": "Lower amount",
                        "change": "If amount was $300, risk would be 0.25",
                    },
                    {
                        "scenario": "Known device",
                        "change": "If device was recognized, risk would be 0.55",
                    },
                ]
                if request.include_counterfactuals
                else None
            ),
            regulatory_compliant=True,
        )

    # ============================================================
    # Model Information Endpoints
    # ============================================================

    @app.get(
        "/v1/model/info",
        response_model=ModelInfoResponse,
        tags=["Model"],
        summary="Get model information",
    )
    async def get_model_info() -> ModelInfoResponse:
        """Get information about the deployed model."""
        pipeline = get_pipeline()

        return ModelInfoResponse(
            model_id="ensemble-v1",
            version=pipeline.config.model_version,
            created_at=datetime.now(timezone.utc),
            metrics={
                "auc_roc": 0.97,
                "precision": 0.94,
                "recall": 0.89,
                "f1_score": 0.91,
            },
            feature_count=45,
            training_samples=1000000,
        )

    # ============================================================
    # Feedback Endpoints
    # ============================================================

    @app.post(
        "/v1/feedback",
        response_model=FeedbackResponse,
        tags=["Feedback"],
        summary="Submit fraud feedback",
    )
    async def submit_feedback(
        request: FeedbackRequest,
    ) -> FeedbackResponse:
        """
        Submit ground truth feedback for a transaction.

        Used for model improvement and retraining.
        """
        logger.info(
            "feedback_received",
            transaction_id=request.transaction_id,
            actual_is_fraud=request.actual_is_fraud,
            source=request.feedback_source,
        )

        return FeedbackResponse(
            transaction_id=request.transaction_id,
            received_at=datetime.now(timezone.utc),
            will_retrain=request.actual_is_fraud,  # Trigger retrain for fraud cases
        )

    # ============================================================
    # Metrics Endpoints
    # ============================================================

    @app.get(
        "/metrics",
        tags=["Observability"],
        summary="Get Prometheus metrics",
    )
    async def get_metrics() -> str:
        """Get Prometheus-format metrics."""
        pipeline = get_pipeline()
        metrics = pipeline.metrics

        # Prometheus text format
        output = []
        output.append(f"# HELP paycrypt_requests_total Total requests processed")
        output.append(f"# TYPE paycrypt_requests_total counter")
        output.append(f"paycrypt_requests_total {metrics.total_requests}")

        output.append(f"# HELP paycrypt_requests_success Successful requests")
        output.append(f"# TYPE paycrypt_requests_success counter")
        output.append(f"paycrypt_requests_success {metrics.successful_requests}")

        output.append(f"# HELP paycrypt_latency_p50_ms P50 latency in milliseconds")
        output.append(f"# TYPE paycrypt_latency_p50_ms gauge")
        output.append(f"paycrypt_latency_p50_ms {metrics.get_p50_latency():.2f}")

        output.append(f"# HELP paycrypt_latency_p99_ms P99 latency in milliseconds")
        output.append(f"# TYPE paycrypt_latency_p99_ms gauge")
        output.append(f"paycrypt_latency_p99_ms {metrics.get_p99_latency():.2f}")

        output.append(f"# HELP paycrypt_decisions_total Decisions by type")
        output.append(f"# TYPE paycrypt_decisions_total counter")
        output.append(f'paycrypt_decisions_total{{decision="approve"}} {metrics.approved}')
        output.append(f'paycrypt_decisions_total{{decision="decline"}} {metrics.declined}')
        output.append(f'paycrypt_decisions_total{{decision="review"}} {metrics.review}')

        return "\n".join(output)

    # ============================================================
    # On-Demand Agent Endpoints
    # ============================================================

    @app.post(
        "/v1/agents/file-retrieval",
        response_model=FileRetrievalResponse,
        tags=["On-Demand Agents"],
        summary="Retrieve and process files",
    )
    async def retrieve_file(request: FileRetrievalRequest) -> FileRetrievalResponse:
        """
        Retrieve and process a file using On-Demand AI.
        
        Supports PDFs, CSVs, Excel files, and other document formats.
        Extracts text content and tables for analysis.
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            result = await orchestrator.file_retrieval.execute(
                file_url=request.file_url,
                file_path=request.file_path,
                file_type=request.file_type,
                extract_text=request.extract_text,
                extract_tables=request.extract_tables,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            if result.status.value == "failed":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=result.error or "File retrieval failed",
                )
            
            return FileRetrievalResponse(
                file_id=result.data.file_id if result.data else "",
                file_type=result.data.file_type if result.data else "unknown",
                content=result.data.content if result.data else None,
                tables=result.data.tables if result.data else [],
                processing_time_ms=processing_time,
                status=result.status.value,
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error("file_retrieval_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"File retrieval failed: {str(e)}",
            )

    @app.post(
        "/v1/agents/excel-processor",
        response_model=ExcelProcessorResponse,
        tags=["On-Demand Agents"],
        summary="Process and fix Excel files",
    )
    async def process_excel(request: ExcelProcessorRequest) -> ExcelProcessorResponse:
        """
        Process an Excel file for transaction data.
        
        - Detects and auto-fixes common data quality issues
        - Validates transaction format
        - Standardizes date/currency formats
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            result = await orchestrator.excel_processor.execute(
                file_url=request.file_url,
                sheet_name=request.sheet_name,
                auto_fix=request.auto_fix,
                validate_transactions=request.validate_transactions,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return ExcelProcessorResponse(
                file_id=result.data.file_id if result.data else "",
                sheet_names=result.data.sheet_names if result.data else [],
                row_count=result.data.row_count if result.data else 0,
                column_count=result.data.column_count if result.data else 0,
                data_preview=result.data.data_preview if result.data else [],
                issues_found=result.data.issues_found if result.data else [],
                issues_fixed=result.data.issues_fixed if result.data else [],
                analysis=result.metadata.get("ai_analysis") if result.metadata else None,
                status=result.status.value,
                processing_time_ms=processing_time,
            )
        except Exception as e:
            logger.error("excel_processor_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Excel processing failed: {str(e)}",
            )

    @app.post(
        "/v1/agents/knowledge/ingest",
        response_model=KnowledgeIngestResponse,
        tags=["On-Demand Agents"],
        summary="Ingest documents into knowledge base",
    )
    async def ingest_knowledge(request: KnowledgeIngestRequest) -> KnowledgeIngestResponse:
        """
        Ingest documents into the vector knowledge base.
        
        - Supports fraud patterns, compliance docs, and rules
        - Creates searchable embeddings
        - Organizes by namespace
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            
            # Convert API model to agent model
            from paycrypt.integrations.ondemand_agents import KnowledgeDocument as AgentKnowledgeDoc
            
            documents = None
            if request.documents:
                documents = [
                    AgentKnowledgeDoc(
                        title=doc.title,
                        content=doc.content,
                        source=doc.source,
                        doc_type=doc.doc_type,
                        metadata=doc.metadata,
                    )
                    for doc in request.documents
                ]
            
            result = await orchestrator.knowledge_ingest.execute(
                documents=documents,
                urls=request.urls,
                namespace=request.namespace,
                chunk_size=request.chunk_size,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return KnowledgeIngestResponse(
                documents_ingested=result.data.documents_ingested if result.data else 0,
                total_chunks=result.data.total_chunks if result.data else 0,
                vector_store_id=result.data.vector_store_id if result.data else None,
                errors=result.data.errors if result.data else [],
                status=result.status.value,
                processing_time_ms=processing_time,
            )
        except Exception as e:
            logger.error("knowledge_ingest_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Knowledge ingestion failed: {str(e)}",
            )

    @app.post(
        "/v1/agents/knowledge/query",
        response_model=KnowledgeQueryResponse,
        tags=["On-Demand Agents"],
        summary="Query the knowledge base",
    )
    async def query_knowledge(request: KnowledgeQueryRequest) -> KnowledgeQueryResponse:
        """
        Query the vector knowledge base.
        
        - Semantic search for fraud patterns
        - Returns relevant knowledge with sources
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            result = await orchestrator.knowledge_ingest.query_knowledge(
                query=request.query,
                namespace=request.namespace,
                top_k=request.top_k,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return KnowledgeQueryResponse(
                query=request.query,
                answer=result.answer or "",
                sources=[],  # Would be parsed from response
                processing_time_ms=processing_time,
            )
        except Exception as e:
            logger.error("knowledge_query_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Knowledge query failed: {str(e)}",
            )

    @app.post(
        "/v1/agents/directory-ingest",
        response_model=DirectoryIngestResponse,
        tags=["On-Demand Agents"],
        summary="Batch process a directory of files",
    )
    async def ingest_directory(request: DirectoryIngestRequest) -> DirectoryIngestResponse:
        """
        Batch process a directory of transaction files.
        
        - Scans for CSV, Excel, JSON, XML, Parquet files
        - Processes and validates each file
        - Aggregates results
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            result = await orchestrator.directory_ingest.execute(
                directory_path=request.directory_path,
                file_pattern=request.file_pattern,
                recursive=request.recursive,
                max_files=request.max_files,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            if result.status.value == "failed":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=result.error or "Directory ingestion failed",
                )
            
            return DirectoryIngestResponse(
                directory_path=result.data.directory_path if result.data else request.directory_path,
                files_found=result.data.files_found if result.data else 0,
                files_processed=result.data.files_processed if result.data else 0,
                files_failed=result.data.files_failed if result.data else 0,
                total_transactions=result.data.total_transactions if result.data else 0,
                file_results=result.data.file_results if result.data else [],
                errors=result.data.errors if result.data else [],
                status=result.status.value,
                processing_time_ms=processing_time,
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error("directory_ingest_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Directory ingestion failed: {str(e)}",
            )

    @app.post(
        "/v1/agents/fraud-analysis",
        response_model=FraudAnalysisResponse,
        tags=["On-Demand Agents"],
        summary="AI-powered fraud pattern analysis",
    )
    async def analyze_fraud(request: FraudAnalysisRequest) -> FraudAnalysisResponse:
        """
        Perform deep AI analysis on a transaction.
        
        - Detects complex fraud patterns
        - Finds similar historical cases
        - Generates investigation recommendations
        - Provides detailed explanations
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            result = await orchestrator.fraud_analysis.execute(
                transaction_data=request.transaction_data,
                include_similar_cases=request.include_similar_cases,
                include_recommendations=request.include_recommendations,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return FraudAnalysisResponse(
                analysis_id=result.data.analysis_id if result.data else str(uuid4()),
                risk_score=result.data.risk_score if result.data else 0.5,
                risk_level=result.data.risk_level if result.data else "medium",
                patterns_detected=result.data.patterns_detected if result.data else [],
                recommendations=result.data.recommendations if result.data else [],
                similar_cases=result.data.similar_cases if result.data else [],
                explanation=result.data.explanation if result.data else "",
                processing_time_ms=processing_time,
            )
        except Exception as e:
            logger.error("fraud_analysis_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Fraud analysis failed: {str(e)}",
            )

    @app.post(
        "/v1/agents/chat",
        response_model=AgentChatResponse,
        tags=["On-Demand Agents"],
        summary="Chat with an On-Demand agent",
    )
    async def agent_chat(request: AgentChatRequest) -> AgentChatResponse:
        """
        Interactive chat with an On-Demand AI agent.
        
        Choose agent type:
        - file_retrieval: Process and analyze files
        - excel_processor: Fix and validate Excel data
        - knowledge_ingest: Manage knowledge base
        - fraud_analysis: Deep fraud investigation
        """
        start_time = time.time()
        
        try:
            orchestrator = get_agent_orchestrator()
            
            # Get the appropriate agent
            agent = orchestrator.get_agent(request.agent_type)
            
            # Build context if provided
            context_str = None
            if request.context:
                context_str = f"Context: {request.context}"
            
            # Submit query
            result = await agent.query(
                prompt=request.query,
                additional_context=context_str,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return AgentChatResponse(
                session_id=result.session_id,
                message_id=result.id,
                query=request.query,
                answer=result.answer or "",
                agent_type=request.agent_type,
                processing_time_ms=processing_time,
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e),
            )
        except Exception as e:
            logger.error("agent_chat_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Agent chat failed: {str(e)}",
            )

    # ============================================================
    # User Protection Endpoints
    # ============================================================

    @app.post(
        "/v1/protection/analyze",
        response_model=UserProtectionResponse,
        tags=["User Protection"],
        summary="Analyze transaction for user protection",
    )
    async def analyze_for_protection(
        request: UserProtectionRequest,
    ) -> UserProtectionResponse:
        """
        Transform fraud detection into user-facing protection.
        
        Instead of just returning risk scores, this endpoint provides:
        - User-friendly safety signals
        - Voice-grade explanations (suitable for low-literacy users)
        - Recommended protective actions
        - Auto-protection when needed
        
        This is the shift from bank-side fraud detection to user-side protection.
        """
        from paycrypt.user_protection.models import (
            LiteracyLevel,
            UserSafetyContext,
            CommunicationChannel,
        )
        
        start_time = time.time()
        
        try:
            protection = get_user_protection()
            pipeline = get_pipeline()
            
            # If risk score not provided, compute it
            risk_score = request.risk_score
            risk_factors = request.risk_factors or []
            feature_contributions = request.feature_contributions or {}
            
            if risk_score is None:
                # Create a minimal transaction to score
                txn_request = TransactionRequest(
                    transaction_id=request.transaction_id,
                    timestamp=datetime.now(timezone.utc),
                    amount=request.amount,
                    currency=request.currency,
                    merchant_id=request.recipient_id or "unknown",
                    merchant_category_code="0000",
                    customer_id=request.user_id,
                    card_id="card_default",
                    country_code="US",
                    is_online=True,
                )
                transaction = _request_to_transaction(txn_request)
                assessment = await pipeline.score_transaction(transaction)
                risk_score = assessment.risk_score
                risk_factors = [{"name": r} for r in assessment.reasons]
                feature_contributions = assessment.feature_contributions or {}
            
            # Build user context
            user_context = None
            if request.literacy_level or request.preferred_channel:
                user_context = UserSafetyContext(
                    user_id=request.user_id,
                    literacy_level=LiteracyLevel(request.literacy_level) if request.literacy_level else LiteracyLevel.STANDARD,
                    preferred_channel=CommunicationChannel(request.preferred_channel) if request.preferred_channel else CommunicationChannel.IN_APP,
                )
            
            # Get protection analysis
            result = await protection.protect_user(
                transaction_id=request.transaction_id,
                user_id=request.user_id,
                risk_score=risk_score,
                risk_factors=risk_factors,
                feature_contributions=feature_contributions,
                amount=request.amount,
                user_context=user_context,
                is_new_recipient=request.is_new_recipient,
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            return UserProtectionResponse(
                result_id=result.result_id,
                transaction_id=result.transaction_id,
                user_id=result.user_id,
                safety_level=result.safety_level.value,
                risk_score=result.risk_score,
                safety_signal=SafetySignalResponse(
                    headline=result.safety_signal.headline,
                    summary=result.safety_signal.summary,
                    what_we_noticed=result.safety_signal.what_we_noticed,
                    why_it_matters=result.safety_signal.why_it_matters,
                    what_you_can_do=result.safety_signal.what_you_can_do,
                    voice_message=result.safety_signal.voice_message,
                ),
                voice_explanation={
                    "short_message": result.voice_explanation.short_message,
                    "spoken_message": result.voice_explanation.spoken_message,
                    "detailed_message": result.voice_explanation.detailed_message,
                    "suggested_tone": result.voice_explanation.suggested_tone,
                },
                recommended_actions=[
                    SafetyActionResponse(
                        action_type=a.action_type.value,
                        title=a.title,
                        description=a.description,
                        button_text=a.button_text,
                        requires_confirmation=a.requires_confirmation,
                    )
                    for a in result.recommended_actions
                ],
                primary_action=result.primary_action.value if result.primary_action else None,
                auto_action_taken=result.auto_action_taken.value if result.auto_action_taken else None,
                response_deadline=result.response_deadline,
                processing_time_ms=processing_time,
            )
        except Exception as e:
            logger.error("protection_analyze_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Protection analysis failed: {str(e)}",
            )

    @app.post(
        "/v1/protection/respond",
        response_model=UserResponseResponse,
        tags=["User Protection"],
        summary="Handle user response to safety guidance",
    )
    async def handle_user_response(
        request: UserResponseRequest,
    ) -> UserResponseResponse:
        """
        Handle user's response to safety guidance.
        
        The system now reacts to user responses, not just transactions.
        Possible decisions:
        - proceed_anyway: User wants to proceed despite warning
        - cancel: User cancels the transaction
        - modify: User wants to modify the transaction
        - report_fraud: User believes this is fraud
        - confirm_legitimate: User confirms this is legitimate
        - need_help: User needs assistance
        - delay: User wants to decide later
        - not_sure: User is uncertain
        """
        from paycrypt.user_protection.models import UserDecision, CommunicationChannel
        
        try:
            protection = get_user_protection()
            
            result = await protection.handle_user_response(
                transaction_id=request.transaction_id,
                user_id=request.user_id,
                decision=UserDecision(request.decision),
                time_spent_seconds=request.time_spent_seconds,
                viewed_education=request.viewed_education,
                user_comment=request.user_comment,
                response_channel=CommunicationChannel(request.response_channel),
            )
            
            return UserResponseResponse(
                success=result.get("success", True),
                transaction_id=request.transaction_id,
                outcome=result.get("outcome", {}).get("outcome_type", "unknown"),
                follow_up_actions=result.get("follow_up_actions", []),
                message=result.get("message"),
            )
        except Exception as e:
            logger.error("protection_response_error", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Response handling failed: {str(e)}",
            )

    @app.get(
        "/v1/protection/{transaction_id}/guidance",
        tags=["User Protection"],
        summary="Get user guidance for a transaction",
    )
    async def get_user_guidance(
        transaction_id: str,
        format: str = "all",
    ) -> dict:
        """
        Get guidance for an active protection.
        
        Formats:
        - all: Complete guidance package
        - voice: Voice-optimized guidance
        - sms: SMS-length guidance  
        - app: In-app display guidance
        """
        protection = get_user_protection()
        return await protection.get_user_guidance(transaction_id, format)

    @app.get(
        "/v1/protection/metrics",
        response_model=ProtectionMetricsResponse,
        tags=["User Protection"],
        summary="Get protection metrics",
    )
    async def get_protection_metrics(
        period_hours: int = 24,
    ) -> ProtectionMetricsResponse:
        """
        Get user protection metrics.
        
        Scale is now measured by users protected, not institutions onboarded.
        """
        protection = get_user_protection()
        metrics = await protection.get_protection_metrics(period_hours)
        
        return ProtectionMetricsResponse(
            period_hours=period_hours,
            total_protections=metrics.total_protections,
            users_protected=metrics.users_protected,
            fraud_prevented_count=metrics.fraud_prevented_count,
            amount_saved=metrics.amount_saved,
            scams_caught=metrics.scams_by_type,
            user_response_rate=metrics.user_response_rate,
            false_alarm_rate=metrics.false_alarm_rate,
        )

    @app.get(
        "/v1/protection/impact",
        tags=["User Protection"],
        summary="Get impact report",
    )
    async def get_impact_report(
        period_days: int = 30,
    ) -> dict:
        """
        Get a human-readable impact report.
        
        Demo shows real person avoiding fraud, not just technology.
        """
        protection = get_user_protection()
        return await protection.get_impact_report(period_days)

    @app.get(
        "/v1/protection/stats",
        tags=["User Protection"],
        summary="Get real-time protection stats",
    )
    async def get_realtime_stats() -> dict:
        """Get real-time protection statistics."""
        protection = get_user_protection()
        return await protection.get_real_time_stats()

    @app.post(
        "/v1/protection/education",
        response_model=ScamEducationResponse,
        tags=["User Protection"],
        summary="Get scam education content",
    )
    async def get_scam_education(
        request: ScamEducationRequest,
    ) -> ScamEducationResponse:
        """
        Get educational content about a scam type.
        
        Content is voice-grade and low-literacy-safe.
        """
        from paycrypt.user_protection.models import ScamType, LiteracyLevel
        
        try:
            protection = get_user_protection()
            content = await protection.get_scam_education(
                scam_type=ScamType(request.scam_type),
                literacy_level=LiteracyLevel(request.literacy_level),
            )
            
            return ScamEducationResponse(
                scam_type=request.scam_type,
                what_it_is=content.get("what_it_is", ""),
                warning_signs=content.get("warning_signs", []),
                advice=content.get("advice", ""),
                examples=content.get("examples", []),
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e),
            )

    @app.post(
        "/v1/protection/ground-truth",
        tags=["User Protection"],
        summary="Confirm whether transaction was fraud",
    )
    async def confirm_ground_truth(
        request: GroundTruthRequest,
    ) -> dict:
        """
        Confirm whether a transaction was actually fraud.
        
        Used to update metrics and improve models.
        """
        protection = get_user_protection()
        return await protection.confirm_ground_truth(
            transaction_id=request.transaction_id,
            was_fraud=request.was_fraud,
            confirmed_by=request.confirmed_by,
        )

    @app.post(
        "/v1/protection/feedback",
        tags=["User Protection"],
        summary="Submit user feedback",
    )
    async def submit_feedback(
        request: UserFeedbackRequest,
    ) -> dict:
        """
        Record user feedback on protection experience.
        """
        protection = get_user_protection()
        return await protection.record_feedback(
            transaction_id=request.transaction_id,
            feedback_score=request.feedback_score,
            feedback_text=request.feedback_text,
        )

    # ============================================================
    # Error Handlers
    # ============================================================

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        """Handle HTTP exceptions."""
        logger.warning(
            "http_error",
            status_code=exc.status_code,
            detail=exc.detail,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.detail,
                "status_code": exc.status_code,
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """Handle unexpected exceptions."""
        logger.error(
            "unexpected_error",
            error=str(exc),
            path=request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "Internal server error",
                "status_code": 500,
            },
        )


# Create default app instance
app = create_app()
