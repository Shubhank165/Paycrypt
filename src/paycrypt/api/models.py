"""
API Request/Response Models.

Pydantic models for the FastAPI endpoints.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """Request model for transaction risk assessment."""

    transaction_id: str = Field(..., description="Unique transaction identifier")
    timestamp: datetime = Field(..., description="Transaction timestamp")
    amount: float = Field(..., gt=0, description="Transaction amount")
    currency: str = Field(..., min_length=3, max_length=3, description="Currency code")
    merchant_id: str = Field(..., description="Merchant identifier")
    merchant_category_code: str = Field(..., description="MCC code")
    customer_id: str = Field(..., description="Customer identifier")
    card_id: str = Field(..., description="Card/payment method identifier")
    country_code: str = Field(..., min_length=2, max_length=2, description="Country code")
    is_online: bool = Field(default=True, description="Online transaction flag")
    device_fingerprint: Optional[str] = Field(None, description="Device fingerprint")
    ip_address: Optional[str] = Field(None, description="Client IP address")
    features: Optional[Dict[str, Any]] = Field(None, description="Additional features")

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "txn_123456789",
                "timestamp": "2024-01-15T10:30:00Z",
                "amount": 150.00,
                "currency": "USD",
                "merchant_id": "merchant_abc",
                "merchant_category_code": "5411",
                "customer_id": "cust_xyz",
                "card_id": "card_001",
                "country_code": "US",
                "is_online": True,
                "device_fingerprint": "fp_abc123",
                "ip_address": "192.168.1.1",
            }
        }
    }


class RiskResponse(BaseModel):
    """Response model for risk assessment."""

    transaction_id: str = Field(..., description="Transaction identifier")
    risk_score: float = Field(..., ge=0, le=1, description="Fraud risk score (0-1)")
    risk_level: str = Field(..., description="Risk level: low, medium, high, critical")
    decision: str = Field(..., description="Decision: approve, review, decline")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    model_version: str = Field(..., description="Model version used")
    requires_review: bool = Field(default=False, description="Manual review required")
    reasons: list[str] = Field(default_factory=list, description="Risk factor reasons")

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "txn_123456789",
                "risk_score": 0.85,
                "risk_level": "high",
                "decision": "review",
                "confidence": 0.92,
                "processing_time_ms": 45.2,
                "model_version": "v1.2.3",
                "requires_review": True,
                "reasons": ["Unusual transaction amount", "New device detected"],
            }
        }
    }


class BatchRiskRequest(BaseModel):
    """Request model for batch risk assessment."""

    transactions: list[TransactionRequest] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of transactions to assess",
    )
    async_processing: bool = Field(
        default=False,
        description="Process asynchronously and return job ID",
    )


class BatchRiskResponse(BaseModel):
    """Response model for batch risk assessment."""

    batch_id: str = Field(..., description="Batch identifier")
    total_transactions: int = Field(..., description="Total transactions in batch")
    processed: int = Field(..., description="Number processed")
    results: Optional[List[RiskResponse]] = Field(None, description="Risk results")
    job_id: Optional[str] = Field(None, description="Job ID for async processing")
    status: str = Field(..., description="Batch status")
    total_processing_time_ms: float = Field(..., description="Total processing time")


class ExplanationRequest(BaseModel):
    """Request model for fraud explanation."""

    transaction_id: str = Field(..., description="Transaction to explain")
    include_counterfactuals: bool = Field(
        default=False,
        description="Include counterfactual explanations",
    )
    include_feature_importance: bool = Field(
        default=True,
        description="Include SHAP feature importance",
    )


class ExplanationResponse(BaseModel):
    """Response model for fraud explanation."""

    transaction_id: str = Field(..., description="Transaction identifier")
    risk_score: float = Field(..., description="Risk score")
    narrative: str = Field(..., description="Human-readable explanation")
    feature_contributions: dict[str, float] = Field(
        default_factory=dict,
        description="Feature contribution scores",
    )
    top_risk_factors: list[str] = Field(
        default_factory=list,
        description="Top contributing risk factors",
    )
    counterfactuals: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Counterfactual scenarios",
    )
    regulatory_compliant: bool = Field(
        default=True,
        description="GDPR/PCI-DSS compliant explanation",
    )


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Model status")
    latency_p50_ms: float = Field(..., description="P50 latency")
    latency_p99_ms: float = Field(..., description="P99 latency")
    uptime_seconds: float = Field(..., description="Service uptime")
    dependencies: dict[str, str] = Field(
        default_factory=dict,
        description="Dependency statuses",
    )


class ModelInfoResponse(BaseModel):
    """Response model for model information."""

    model_id: str = Field(..., description="Model identifier")
    version: str = Field(..., description="Model version")
    created_at: datetime = Field(..., description="Model creation time")
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Model performance metrics",
    )
    feature_count: int = Field(..., description="Number of features")
    training_samples: int = Field(..., description="Training sample count")


class DriftAlertResponse(BaseModel):
    """Response model for drift alerts."""

    alert_id: str = Field(..., description="Alert identifier")
    drift_type: str = Field(..., description="Type of drift detected")
    severity: str = Field(..., description="Alert severity")
    affected_features: list[str] = Field(
        default_factory=list,
        description="Features showing drift",
    )
    detected_at: datetime = Field(..., description="Detection timestamp")
    recommendations: list[str] = Field(
        default_factory=list,
        description="Recommended actions",
    )


class FeedbackRequest(BaseModel):
    """Request model for fraud feedback."""

    transaction_id: str = Field(..., description="Transaction identifier")
    actual_is_fraud: bool = Field(..., description="Actual fraud label")
    feedback_source: str = Field(..., description="Source of feedback")
    notes: Optional[str] = Field(None, description="Additional notes")


class FeedbackResponse(BaseModel):
    """Response model for feedback acknowledgment."""

    transaction_id: str = Field(..., description="Transaction identifier")
    received_at: datetime = Field(..., description="Feedback receipt time")
    will_retrain: bool = Field(
        default=False,
        description="Whether model will retrain",
    )


# ============================================================================
# On-Demand Agent Models
# ============================================================================


class FileRetrievalRequest(BaseModel):
    """Request model for file retrieval."""

    file_url: Optional[str] = Field(None, description="URL of the file to retrieve")
    file_path: Optional[str] = Field(None, description="Local file path")
    file_type: Optional[str] = Field(None, description="Expected file type")
    extract_text: bool = Field(default=True, description="Extract text content")
    extract_tables: bool = Field(default=True, description="Extract tables")

    model_config = {
        "json_schema_extra": {
            "example": {
                "file_url": "https://example.com/transactions.pdf",
                "extract_text": True,
                "extract_tables": True,
            }
        }
    }


class FileRetrievalResponse(BaseModel):
    """Response model for file retrieval."""

    file_id: str = Field(..., description="Retrieved file ID")
    file_type: str = Field(..., description="Detected file type")
    content: Optional[str] = Field(None, description="Extracted content")
    tables: list[dict[str, Any]] = Field(default_factory=list, description="Extracted tables")
    processing_time_ms: float = Field(..., description="Processing time")
    status: str = Field(..., description="Operation status")


class ExcelProcessorRequest(BaseModel):
    """Request model for Excel processing."""

    file_url: Optional[str] = Field(None, description="URL of Excel file")
    sheet_name: Optional[str] = Field(None, description="Specific sheet to process")
    auto_fix: bool = Field(default=True, description="Auto-fix detected issues")
    validate_transactions: bool = Field(default=True, description="Validate as transactions")

    model_config = {
        "json_schema_extra": {
            "example": {
                "file_url": "https://example.com/transactions.xlsx",
                "auto_fix": True,
                "validate_transactions": True,
            }
        }
    }


class ExcelProcessorResponse(BaseModel):
    """Response model for Excel processing."""

    file_id: str = Field(..., description="Processed file ID")
    sheet_names: list[str] = Field(default_factory=list, description="Sheet names found")
    row_count: int = Field(default=0, description="Total rows")
    column_count: int = Field(default=0, description="Total columns")
    data_preview: list[dict[str, Any]] = Field(default_factory=list, description="Sample data")
    issues_found: list[str] = Field(default_factory=list, description="Issues detected")
    issues_fixed: list[str] = Field(default_factory=list, description="Issues fixed")
    analysis: Optional[str] = Field(None, description="AI analysis")
    status: str = Field(..., description="Operation status")
    processing_time_ms: float = Field(..., description="Processing time")


class KnowledgeDocument(BaseModel):
    """A document for knowledge ingestion."""

    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Document content")
    source: str = Field(default="", description="Document source")
    doc_type: str = Field(default="text", description="Document type")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class KnowledgeIngestRequest(BaseModel):
    """Request model for knowledge ingestion."""

    documents: Optional[List[KnowledgeDocument]] = Field(None, description="Documents to ingest")
    urls: Optional[List[str]] = Field(None, description="URLs to fetch and ingest")
    namespace: str = Field(default="default", description="Vector store namespace")
    chunk_size: int = Field(default=1000, description="Text chunk size")

    model_config = {
        "json_schema_extra": {
            "example": {
                "documents": [
                    {
                        "title": "Fraud Pattern: Card Testing",
                        "content": "Card testing involves small transactions...",
                        "doc_type": "fraud_pattern",
                    }
                ],
                "namespace": "fraud_patterns",
            }
        }
    }


class KnowledgeIngestResponse(BaseModel):
    """Response model for knowledge ingestion."""

    documents_ingested: int = Field(..., description="Documents ingested")
    total_chunks: int = Field(..., description="Total chunks created")
    vector_store_id: Optional[str] = Field(None, description="Vector store ID")
    errors: list[str] = Field(default_factory=list, description="Ingestion errors")
    status: str = Field(..., description="Operation status")
    processing_time_ms: float = Field(..., description="Processing time")


class KnowledgeQueryRequest(BaseModel):
    """Request model for knowledge query."""

    query: str = Field(..., description="Search query")
    namespace: str = Field(default="default", description="Vector store namespace")
    top_k: int = Field(default=5, description="Number of results")

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "What are common card testing patterns?",
                "namespace": "fraud_patterns",
                "top_k": 5,
            }
        }
    }


class KnowledgeQueryResponse(BaseModel):
    """Response model for knowledge query."""

    query: str = Field(..., description="Original query")
    answer: str = Field(..., description="AI-generated answer")
    sources: list[dict[str, Any]] = Field(default_factory=list, description="Source references")
    processing_time_ms: float = Field(..., description="Processing time")


class DirectoryIngestRequest(BaseModel):
    """Request model for directory ingestion."""

    directory_path: str = Field(..., description="Path to directory")
    file_pattern: str = Field(default="*", description="Glob pattern for files")
    recursive: bool = Field(default=False, description="Search subdirectories")
    max_files: int = Field(default=100, description="Maximum files to process")

    model_config = {
        "json_schema_extra": {
            "example": {
                "directory_path": "/data/transactions/2024-01",
                "file_pattern": "*.csv",
                "recursive": True,
                "max_files": 50,
            }
        }
    }


class DirectoryIngestResponse(BaseModel):
    """Response model for directory ingestion."""

    directory_path: str = Field(..., description="Processed directory")
    files_found: int = Field(..., description="Files found")
    files_processed: int = Field(..., description="Files processed")
    files_failed: int = Field(..., description="Files failed")
    total_transactions: int = Field(..., description="Total transactions found")
    file_results: list[dict[str, Any]] = Field(default_factory=list, description="Per-file results")
    errors: list[str] = Field(default_factory=list, description="Processing errors")
    status: str = Field(..., description="Operation status")
    processing_time_ms: float = Field(..., description="Processing time")


class FraudAnalysisRequest(BaseModel):
    """Request model for AI fraud analysis."""

    transaction_data: dict[str, Any] = Field(..., description="Transaction to analyze")
    include_similar_cases: bool = Field(default=True, description="Find similar cases")
    include_recommendations: bool = Field(default=True, description="Generate recommendations")

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_data": {
                    "transaction_id": "txn_123",
                    "amount": 9999.99,
                    "merchant_id": "new_merchant",
                    "customer_id": "cust_456",
                    "country_code": "NG",
                    "is_online": True,
                },
                "include_similar_cases": True,
                "include_recommendations": True,
            }
        }
    }


class FraudAnalysisResponse(BaseModel):
    """Response model for AI fraud analysis."""

    analysis_id: str = Field(..., description="Analysis ID")
    risk_score: float = Field(..., ge=0, le=1, description="Risk score")
    risk_level: str = Field(..., description="Risk level")
    patterns_detected: list[str] = Field(default_factory=list, description="Detected patterns")
    recommendations: list[str] = Field(default_factory=list, description="Recommendations")
    similar_cases: list[dict[str, Any]] = Field(default_factory=list, description="Similar cases")
    explanation: str = Field(..., description="Detailed explanation")
    processing_time_ms: float = Field(..., description="Processing time")


class AgentChatRequest(BaseModel):
    """Request for agent chat interaction."""

    query: str = Field(..., description="User query")
    agent_type: str = Field(
        default="fraud_analysis",
        description="Agent type: file_retrieval, excel_processor, knowledge_ingest, fraud_analysis",
    )
    context: Optional[Dict[str, Any]] = Field(None, description="Additional context")
    session_id: Optional[str] = Field(None, description="Existing session ID")

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "Analyze the risk patterns in recent high-value transactions",
                "agent_type": "fraud_analysis",
            }
        }
    }


class AgentChatResponse(BaseModel):
    """Response from agent chat interaction."""

    session_id: str = Field(..., description="Chat session ID")
    message_id: str = Field(..., description="Message ID")
    query: str = Field(..., description="Original query")
    answer: str = Field(..., description="Agent response")
    agent_type: str = Field(..., description="Agent used")
    processing_time_ms: float = Field(..., description="Processing time")


# ============================================================================
# User Protection Models
# ============================================================================


class UserProtectionRequest(BaseModel):
    """Request model for user protection analysis."""

    transaction_id: str = Field(..., description="Transaction identifier")
    user_id: str = Field(..., description="User identifier")
    amount: float = Field(..., gt=0, description="Transaction amount")
    currency: str = Field(default="USD", description="Currency code")
    recipient_id: Optional[str] = Field(None, description="Recipient identifier")
    is_new_recipient: bool = Field(default=False, description="First time sending to this recipient")
    literacy_level: Optional[str] = Field(
        None,
        description="User's literacy level: basic, standard, detailed",
    )
    preferred_channel: Optional[str] = Field(
        None,
        description="Communication channel: sms, in_app, voice, email",
    )
    risk_score: Optional[float] = Field(
        None,
        ge=0,
        le=1,
        description="Pre-computed risk score (if available)",
    )
    risk_factors: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Pre-computed risk factors (if available)",
    )
    feature_contributions: Optional[Dict[str, float]] = Field(
        None,
        description="Feature contribution scores",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "txn_123456789",
                "user_id": "user_abc",
                "amount": 500.00,
                "currency": "USD",
                "recipient_id": "recipient_xyz",
                "is_new_recipient": True,
                "literacy_level": "standard",
                "preferred_channel": "in_app",
            }
        }
    }


class SafetySignalResponse(BaseModel):
    """Response with safety signal information."""

    headline: str = Field(..., description="Short headline for the safety alert")
    summary: str = Field(..., description="Brief summary of the situation")
    what_we_noticed: str = Field(..., description="What we noticed about this transaction")
    why_it_matters: str = Field(..., description="Why this matters to the user")
    what_you_can_do: str = Field(..., description="What the user can do")
    voice_message: Optional[str] = Field(None, description="Voice-optimized message")


class SafetyActionResponse(BaseModel):
    """Response with a safety action."""

    action_type: str = Field(..., description="Type of action")
    title: str = Field(..., description="Action title")
    description: str = Field(..., description="Action description")
    button_text: Optional[str] = Field(None, description="Button label")
    requires_confirmation: bool = Field(default=False, description="Requires user confirmation")


class UserProtectionResponse(BaseModel):
    """Response model for user protection analysis."""

    result_id: str = Field(..., description="Protection result identifier")
    transaction_id: str = Field(..., description="Transaction identifier")
    user_id: str = Field(..., description="User identifier")
    safety_level: str = Field(..., description="Safety level: safe, check, caution, warning, danger, blocked")
    risk_score: float = Field(..., ge=0, le=1, description="Risk score")
    safety_signal: SafetySignalResponse = Field(..., description="Safety signal")
    voice_explanation: Dict[str, Any] = Field(..., description="Voice-grade explanation")
    recommended_actions: List[SafetyActionResponse] = Field(
        default_factory=list,
        description="Recommended protective actions",
    )
    primary_action: Optional[str] = Field(None, description="Primary recommended action")
    auto_action_taken: Optional[str] = Field(None, description="Auto-executed action")
    response_deadline: Optional[datetime] = Field(None, description="Deadline for user response")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")

    model_config = {
        "json_schema_extra": {
            "example": {
                "result_id": "prot_abc123",
                "transaction_id": "txn_123456789",
                "user_id": "user_abc",
                "safety_level": "warning",
                "risk_score": 0.75,
                "safety_signal": {
                    "headline": "⚠️ Check This Payment",
                    "summary": "This payment has some signs that need your attention.",
                    "what_we_noticed": "This is going to a new person and is more than usual.",
                    "why_it_matters": "Most scams involve payments to new people.",
                    "what_you_can_do": "Take a moment to verify who you're paying.",
                    "voice_message": "Hey, heads up about this payment...",
                },
                "voice_explanation": {
                    "short_message": "We need to check something.",
                    "spoken_message": "Before you send this, let's make sure it's safe.",
                },
                "recommended_actions": [
                    {
                        "action_type": "confirm",
                        "title": "Confirm Payment",
                        "description": "I know this person and want to proceed",
                        "button_text": "Yes, I Know Them",
                        "requires_confirmation": True,
                    }
                ],
                "primary_action": "confirm",
                "processing_time_ms": 45.2,
            }
        }
    }


class UserResponseRequest(BaseModel):
    """Request model for user response to safety guidance."""

    transaction_id: str = Field(..., description="Transaction identifier")
    user_id: str = Field(..., description="User identifier")
    decision: str = Field(
        ...,
        description="User decision: proceed_anyway, cancel, modify, report_fraud, confirm_legitimate, need_help, delay, not_sure",
    )
    time_spent_seconds: float = Field(
        default=0,
        ge=0,
        description="Time user spent reviewing guidance",
    )
    viewed_education: bool = Field(
        default=False,
        description="Whether user viewed education content",
    )
    user_comment: Optional[str] = Field(None, description="Optional user comment")
    response_channel: str = Field(
        default="in_app",
        description="Channel: sms, in_app, voice, email",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "txn_123456789",
                "user_id": "user_abc",
                "decision": "cancel",
                "time_spent_seconds": 15.5,
                "viewed_education": True,
            }
        }
    }


class UserResponseResponse(BaseModel):
    """Response model for user response handling."""

    success: bool = Field(..., description="Whether response was handled")
    transaction_id: str = Field(..., description="Transaction identifier")
    outcome: str = Field(..., description="Outcome type")
    follow_up_actions: List[str] = Field(
        default_factory=list,
        description="Any follow-up actions scheduled",
    )
    message: Optional[str] = Field(None, description="Message to user")


class ProtectionMetricsResponse(BaseModel):
    """Response model for protection metrics."""

    period_hours: int = Field(..., description="Metrics period in hours")
    total_protections: int = Field(..., description="Total protections analyzed")
    users_protected: int = Field(..., description="Unique users protected")
    fraud_prevented_count: int = Field(..., description="Frauds prevented")
    amount_saved: float = Field(..., description="Total amount saved")
    scams_caught: Dict[str, int] = Field(
        default_factory=dict,
        description="Scams caught by type",
    )
    user_response_rate: float = Field(..., ge=0, le=1, description="User response rate")
    false_alarm_rate: float = Field(..., ge=0, le=1, description="False alarm rate")


class ScamEducationRequest(BaseModel):
    """Request for scam education content."""

    scam_type: str = Field(
        ...,
        description="Scam type: romance_scam, investment_scam, tech_support_scam, etc.",
    )
    literacy_level: str = Field(
        default="standard",
        description="Literacy level: basic, standard, detailed",
    )


class ScamEducationResponse(BaseModel):
    """Response with scam education content."""

    scam_type: str = Field(..., description="Scam type")
    what_it_is: str = Field(..., description="Explanation of the scam")
    warning_signs: List[str] = Field(..., description="Warning signs to watch for")
    advice: str = Field(..., description="What to do if you encounter this")
    examples: List[str] = Field(default_factory=list, description="Example scenarios")


class GroundTruthRequest(BaseModel):
    """Request to update ground truth for a transaction."""

    transaction_id: str = Field(..., description="Transaction identifier")
    was_fraud: bool = Field(..., description="Whether transaction was actually fraud")
    confirmed_by: str = Field(..., description="Who confirmed: user, analyst, system")
    notes: Optional[str] = Field(None, description="Additional notes")


class UserFeedbackRequest(BaseModel):
    """Request for user feedback on protection experience."""

    transaction_id: str = Field(..., description="Transaction identifier")
    feedback_score: int = Field(..., ge=1, le=5, description="Satisfaction score 1-5")
    feedback_text: Optional[str] = Field(None, description="Free-text feedback")
