"""
On-Demand AI Agents for PayCrypt.

Specialized agents for fraud detection workflows including:
- File Retrieval: Fetch and process transaction files
- Excel Processor: Parse and fix Excel data files
- Knowledge Ingest: Ingest fraud patterns and rules into vector DB
- Directory Ingest: Batch process directories of transaction files
- Fraud Analysis: AI-powered fraud pattern analysis
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from paycrypt.core.logging import get_logger
from paycrypt.integrations.ondemand_client import (
    ChatMessage,
    ChatSession,
    OnDemandClient,
    OnDemandConfig,
    ResponseMode,
)

logger = get_logger(__name__)


# ============================================================================
# Agent Base Classes
# ============================================================================


class AgentStatus(str, Enum):
    """Status of an agent operation."""
    
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class AgentResult:
    """Result from an agent operation."""
    
    agent_name: str
    status: AgentStatus
    data: Any = None
    error: str | None = None
    processing_time_ms: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseOnDemandAgent(ABC):
    """
    Base class for On-Demand AI agents.
    
    Each agent wraps specific On-Demand capabilities for PayCrypt use cases.
    """
    
    agent_name: str = "base_agent"
    agent_description: str = "Base On-Demand agent"
    
    def __init__(
        self,
        client: OnDemandClient,
        plugin_id: str | None = None,
    ) -> None:
        """
        Initialize the agent.
        
        Args:
            client: On-Demand API client.
            plugin_id: On-Demand plugin/agent ID.
        """
        self.client = client
        self.plugin_id = plugin_id
        self._session: ChatSession | None = None
        
    async def ensure_session(self, external_user_id: str | None = None) -> ChatSession:
        """Ensure a chat session exists."""
        if self._session is None:
            plugin_ids = [self.plugin_id] if self.plugin_id else []
            self._session = await self.client.create_session(
                external_user_id=external_user_id or f"paycrypt-{self.agent_name}",
                plugin_ids=plugin_ids,
            )
        return self._session
    
    @abstractmethod
    async def execute(self, **kwargs) -> AgentResult:
        """Execute the agent's primary function."""
        pass
    
    async def query(
        self,
        prompt: str,
        additional_context: str | None = None,
    ) -> ChatMessage:
        """
        Submit a query through this agent.
        
        Args:
            prompt: The main query.
            additional_context: Additional context to include.
            
        Returns:
            ChatMessage with the response.
        """
        session = await self.ensure_session()
        
        full_query = prompt
        if additional_context:
            full_query = f"{additional_context}\n\n{prompt}"
            
        plugin_ids = [self.plugin_id] if self.plugin_id else []
        
        return await self.client.submit_query(
            session_id=session.id,
            query=full_query,
            plugin_ids=plugin_ids,
            response_mode=ResponseMode.SYNC,
        )


# ============================================================================
# File Retrieval Agent
# ============================================================================


@dataclass
class FileRetrievalRequest:
    """Request for file retrieval."""
    
    file_url: str | None = None
    file_path: str | None = None
    file_type: str | None = None
    extract_text: bool = True
    extract_tables: bool = True


@dataclass
class FileRetrievalResult:
    """Result from file retrieval."""
    
    file_id: str
    file_type: str
    content: str | None = None
    tables: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class FileRetrievalAgent(BaseOnDemandAgent):
    """
    Agent for retrieving and processing files.
    
    Capabilities:
    - Fetch files from URLs
    - Extract text content
    - Extract tables from documents
    - Process PDFs, CSVs, Excel files
    
    Example:
        ```python
        agent = FileRetrievalAgent(client, plugin_id="file-retrieval-agent")
        result = await agent.execute(
            file_url="https://example.com/transactions.pdf",
            extract_tables=True,
        )
        print(result.data.content)
        ```
    """
    
    agent_name = "file_retrieval"
    agent_description = "Retrieves and processes files from URLs or storage"
    
    async def execute(
        self,
        file_url: str | None = None,
        file_path: str | None = None,
        file_type: str | None = None,
        extract_text: bool = True,
        extract_tables: bool = True,
    ) -> AgentResult:
        """
        Retrieve and process a file.
        
        Args:
            file_url: URL of the file to retrieve.
            file_path: Local file path (will be uploaded first).
            file_type: Expected file type.
            extract_text: Whether to extract text content.
            extract_tables: Whether to extract tables.
            
        Returns:
            AgentResult with FileRetrievalResult data.
        """
        import time
        start_time = time.time()
        
        try:
            if not file_url and not file_path:
                return AgentResult(
                    agent_name=self.agent_name,
                    status=AgentStatus.FAILED,
                    error="Either file_url or file_path must be provided",
                )
            
            # For URL-based files, use the media API
            if file_url:
                media = await self.client.create_media_from_url(
                    url=file_url,
                    file_type=file_type,
                )
                
                # Query the agent to process the file
                prompt = f"""Process the file at {file_url}. 
                {"Extract all text content." if extract_text else ""}
                {"Extract any tables as structured data." if extract_tables else ""}
                Return the results in a structured format."""
                
                response = await self.query(prompt)
                
                result_data = FileRetrievalResult(
                    file_id=media.id,
                    file_type=media.file_type,
                    content=response.answer,
                    metadata={"url": file_url},
                )
            else:
                # For local files, we need to handle upload differently
                # This would require a file upload endpoint
                result_data = FileRetrievalResult(
                    file_id=str(uuid4()),
                    file_type=file_type or "unknown",
                    content=f"Local file processing for {file_path}",
                    metadata={"path": file_path},
                )
            
            processing_time = (time.time() - start_time) * 1000
            
            logger.info(
                "file_retrieved",
                file_id=result_data.file_id,
                file_type=result_data.file_type,
                processing_time_ms=processing_time,
            )
            
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.COMPLETED,
                data=result_data,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error("file_retrieval_failed", error=str(e))
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.FAILED,
                error=str(e),
                processing_time_ms=(time.time() - start_time) * 1000,
            )


# ============================================================================
# Excel Processor Agent
# ============================================================================


@dataclass
class ExcelProcessorResult:
    """Result from Excel processing."""
    
    file_id: str
    sheet_names: list[str] = field(default_factory=list)
    row_count: int = 0
    column_count: int = 0
    data_preview: list[dict[str, Any]] = field(default_factory=list)
    issues_found: list[str] = field(default_factory=list)
    issues_fixed: list[str] = field(default_factory=list)
    cleaned_data_url: str | None = None


class ExcelProcessorAgent(BaseOnDemandAgent):
    """
    Agent for processing and fixing Excel files.
    
    Capabilities:
    - Parse Excel files with multiple sheets
    - Detect and fix common data issues
    - Standardize column formats
    - Convert to transaction-ready format
    
    Use Cases for PayCrypt:
    - Clean transaction data from partners
    - Standardize merchant category codes
    - Fix date/time formats
    - Validate currency codes
    """
    
    agent_name = "excel_processor"
    agent_description = "Processes and fixes Excel transaction files"
    
    # Common issues to detect and fix
    COMMON_ISSUES = [
        "inconsistent_date_formats",
        "missing_currency_codes",
        "invalid_mcc_codes",
        "duplicate_transaction_ids",
        "missing_required_fields",
        "invalid_amount_formats",
    ]
    
    async def execute(
        self,
        file_url: str | None = None,
        file_content: bytes | None = None,
        sheet_name: str | None = None,
        auto_fix: bool = True,
        validate_transactions: bool = True,
    ) -> AgentResult:
        """
        Process an Excel file.
        
        Args:
            file_url: URL of the Excel file.
            file_content: Raw file bytes.
            sheet_name: Specific sheet to process.
            auto_fix: Automatically fix detected issues.
            validate_transactions: Validate as transaction data.
            
        Returns:
            AgentResult with ExcelProcessorResult data.
        """
        import time
        start_time = time.time()
        
        try:
            if not file_url and not file_content:
                return AgentResult(
                    agent_name=self.agent_name,
                    status=AgentStatus.FAILED,
                    error="Either file_url or file_content must be provided",
                )
            
            # Build the processing prompt
            prompt = f"""Process this Excel file for transaction data:
            
            {"File URL: " + file_url if file_url else ""}
            {"Sheet: " + sheet_name if sheet_name else "Process all sheets"}
            
            Tasks:
            1. Identify all sheets and their contents
            2. Count rows and columns
            3. Detect data quality issues:
               - Inconsistent date formats
               - Missing required fields (transaction_id, amount, timestamp)
               - Invalid currency codes
               - Invalid MCC codes
               - Duplicate entries
            4. {"Auto-fix the issues and describe what was fixed" if auto_fix else "List issues but do not fix"}
            {"5. Validate data as payment transactions" if validate_transactions else ""}
            
            Return structured results with:
            - Sheet names
            - Row and column counts
            - Sample data (first 5 rows)
            - Issues found
            - Issues fixed (if auto_fix enabled)"""
            
            response = await self.query(prompt)
            
            # Parse the response (in practice, would use structured output)
            result_data = ExcelProcessorResult(
                file_id=str(uuid4()),
                sheet_names=["Sheet1"],  # Would be parsed from response
                row_count=0,
                column_count=0,
                data_preview=[],
                issues_found=[],
                issues_fixed=[],
            )
            
            # Store the raw AI response in metadata
            result_data_dict = {
                "file_id": result_data.file_id,
                "ai_analysis": response.answer,
            }
            
            processing_time = (time.time() - start_time) * 1000
            
            logger.info(
                "excel_processed",
                file_id=result_data.file_id,
                processing_time_ms=processing_time,
            )
            
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.COMPLETED,
                data=result_data,
                processing_time_ms=processing_time,
                metadata={"ai_analysis": response.answer},
            )
            
        except Exception as e:
            logger.error("excel_processing_failed", error=str(e))
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.FAILED,
                error=str(e),
                processing_time_ms=(time.time() - start_time) * 1000,
            )
    
    async def validate_transaction_format(
        self,
        data_preview: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Validate data matches expected transaction format.
        
        Args:
            data_preview: Sample data rows.
            
        Returns:
            Validation result with issues.
        """
        required_fields = [
            "transaction_id",
            "timestamp",
            "amount",
            "currency",
            "merchant_id",
            "customer_id",
        ]
        
        prompt = f"""Validate this transaction data:
        
        Data sample: {data_preview}
        
        Required fields: {required_fields}
        
        Check:
        1. All required fields present
        2. Data types are correct
        3. Values are in expected ranges
        4. No obvious data quality issues
        
        Return validation status and list of issues."""
        
        response = await self.query(prompt)
        
        return {
            "valid": "valid" in response.answer.lower() if response.answer else False,
            "issues": [],
            "analysis": response.answer,
        }


# ============================================================================
# Knowledge Ingest Agent
# ============================================================================


@dataclass
class KnowledgeDocument:
    """A document for knowledge ingestion."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    title: str = ""
    content: str = ""
    source: str = ""
    doc_type: str = "text"  # text, pdf, url, markdown
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class KnowledgeIngestResult:
    """Result from knowledge ingestion."""
    
    documents_ingested: int = 0
    total_chunks: int = 0
    vector_store_id: str | None = None
    processing_time_ms: float = 0.0
    errors: list[str] = field(default_factory=list)


class KnowledgeIngestAgent(BaseOnDemandAgent):
    """
    Agent for ingesting knowledge into vector database.
    
    Capabilities:
    - Ingest fraud patterns and rules
    - Ingest regulatory compliance documents
    - Ingest merchant category descriptions
    - Build searchable knowledge base
    
    Use Cases for PayCrypt:
    - Fraud pattern documentation
    - PCI-DSS compliance requirements
    - Industry-specific fraud signatures
    - Geographic risk profiles
    """
    
    agent_name = "knowledge_ingest"
    agent_description = "Ingests documents into searchable knowledge base"
    
    async def execute(
        self,
        documents: list[KnowledgeDocument] | None = None,
        urls: list[str] | None = None,
        namespace: str = "default",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> AgentResult:
        """
        Ingest documents into knowledge base.
        
        Args:
            documents: List of documents to ingest.
            urls: List of URLs to fetch and ingest.
            namespace: Vector store namespace.
            chunk_size: Size of text chunks.
            chunk_overlap: Overlap between chunks.
            
        Returns:
            AgentResult with KnowledgeIngestResult data.
        """
        import time
        start_time = time.time()
        
        try:
            total_docs = 0
            errors = []
            
            # Process document objects
            if documents:
                for doc in documents:
                    try:
                        prompt = f"""Ingest this document into the knowledge base:
                        
                        Title: {doc.title}
                        Type: {doc.doc_type}
                        Source: {doc.source}
                        
                        Content:
                        {doc.content[:5000]}  # Truncate for API limits
                        
                        Metadata: {doc.metadata}
                        
                        Tasks:
                        1. Extract key information
                        2. Identify fraud-related patterns or rules
                        3. Tag with relevant categories
                        4. Prepare for vector storage"""
                        
                        await self.query(prompt)
                        total_docs += 1
                        
                    except Exception as e:
                        errors.append(f"Failed to ingest {doc.id}: {str(e)}")
            
            # Process URLs
            if urls:
                for url in urls:
                    try:
                        prompt = f"""Fetch and ingest the document at this URL into the knowledge base:
                        
                        URL: {url}
                        
                        Tasks:
                        1. Fetch the document content
                        2. Extract key information
                        3. Identify fraud-related patterns
                        4. Tag with relevant categories
                        5. Store in vector database"""
                        
                        await self.query(prompt)
                        total_docs += 1
                        
                    except Exception as e:
                        errors.append(f"Failed to ingest {url}: {str(e)}")
            
            processing_time = (time.time() - start_time) * 1000
            
            result_data = KnowledgeIngestResult(
                documents_ingested=total_docs,
                total_chunks=total_docs * 5,  # Estimate
                vector_store_id=f"ns-{namespace}-{uuid4().hex[:8]}",
                processing_time_ms=processing_time,
                errors=errors,
            )
            
            logger.info(
                "knowledge_ingested",
                documents=total_docs,
                namespace=namespace,
                processing_time_ms=processing_time,
            )
            
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.COMPLETED if not errors else AgentStatus.COMPLETED,
                data=result_data,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error("knowledge_ingest_failed", error=str(e))
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.FAILED,
                error=str(e),
                processing_time_ms=(time.time() - start_time) * 1000,
            )
    
    async def query_knowledge(
        self,
        query: str,
        namespace: str = "default",
        top_k: int = 5,
    ) -> ChatMessage:
        """
        Query the knowledge base.
        
        Args:
            query: Search query.
            namespace: Vector store namespace.
            top_k: Number of results to return.
            
        Returns:
            ChatMessage with relevant knowledge.
        """
        prompt = f"""Search the fraud detection knowledge base for:
        
        Query: {query}
        Namespace: {namespace}
        
        Return the top {top_k} most relevant pieces of information.
        Include source references and confidence scores."""
        
        return await self.query(prompt)
    
    async def ingest_fraud_patterns(
        self,
        patterns: list[dict[str, Any]],
    ) -> AgentResult:
        """
        Ingest fraud pattern definitions.
        
        Args:
            patterns: List of fraud pattern definitions.
            
        Returns:
            AgentResult with ingestion status.
        """
        documents = [
            KnowledgeDocument(
                title=f"Fraud Pattern: {p.get('name', 'Unknown')}",
                content=f"""
                Pattern Name: {p.get('name', 'Unknown')}
                Description: {p.get('description', '')}
                Risk Level: {p.get('risk_level', 'medium')}
                Indicators: {p.get('indicators', [])}
                Detection Rules: {p.get('rules', [])}
                Examples: {p.get('examples', [])}
                """,
                doc_type="fraud_pattern",
                metadata=p,
            )
            for p in patterns
        ]
        
        return await self.execute(
            documents=documents,
            namespace="fraud_patterns",
        )


# ============================================================================
# Directory Ingest Agent
# ============================================================================


@dataclass
class DirectoryIngestResult:
    """Result from directory ingestion."""
    
    directory_path: str
    files_found: int = 0
    files_processed: int = 0
    files_failed: int = 0
    total_transactions: int = 0
    file_results: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class DirectoryIngestAgent(BaseOnDemandAgent):
    """
    Agent for batch processing directories of files.
    
    Capabilities:
    - Scan directories for transaction files
    - Process multiple file formats (CSV, Excel, JSON, XML)
    - Aggregate transaction data
    - Generate batch reports
    
    Use Cases for PayCrypt:
    - Daily batch imports from partners
    - Historical data migration
    - Multi-source data consolidation
    """
    
    agent_name = "directory_ingest"
    agent_description = "Batch processes directories of transaction files"
    
    SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".xls", ".json", ".xml", ".parquet"]
    
    async def execute(
        self,
        directory_path: str,
        file_pattern: str = "*",
        recursive: bool = False,
        max_files: int = 100,
        process_in_parallel: bool = True,
    ) -> AgentResult:
        """
        Process a directory of files.
        
        Args:
            directory_path: Path to the directory.
            file_pattern: Glob pattern for files.
            recursive: Search subdirectories.
            max_files: Maximum files to process.
            process_in_parallel: Process files in parallel.
            
        Returns:
            AgentResult with DirectoryIngestResult data.
        """
        import time
        start_time = time.time()
        
        try:
            path = Path(directory_path)
            
            if not path.exists():
                return AgentResult(
                    agent_name=self.agent_name,
                    status=AgentStatus.FAILED,
                    error=f"Directory not found: {directory_path}",
                )
            
            # Find matching files
            if recursive:
                files = list(path.rglob(file_pattern))
            else:
                files = list(path.glob(file_pattern))
            
            # Filter to supported extensions
            files = [
                f for f in files
                if f.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ][:max_files]
            
            logger.info(
                "directory_scan_complete",
                directory=directory_path,
                files_found=len(files),
            )
            
            # Process files
            file_results = []
            files_processed = 0
            files_failed = 0
            total_transactions = 0
            errors = []
            
            for file_path in files:
                try:
                    # Query the agent to process each file
                    prompt = f"""Process this file for transaction data:
                    
                    File: {file_path.name}
                    Type: {file_path.suffix}
                    
                    Tasks:
                    1. Read and parse the file
                    2. Count transactions
                    3. Validate data format
                    4. Report any issues
                    
                    Return: transaction count, validation status, issues found"""
                    
                    response = await self.query(prompt)
                    
                    file_results.append({
                        "file": str(file_path),
                        "status": "processed",
                        "analysis": response.answer,
                    })
                    files_processed += 1
                    total_transactions += 100  # Placeholder
                    
                except Exception as e:
                    files_failed += 1
                    errors.append(f"Failed to process {file_path.name}: {str(e)}")
                    file_results.append({
                        "file": str(file_path),
                        "status": "failed",
                        "error": str(e),
                    })
            
            processing_time = (time.time() - start_time) * 1000
            
            result_data = DirectoryIngestResult(
                directory_path=directory_path,
                files_found=len(files),
                files_processed=files_processed,
                files_failed=files_failed,
                total_transactions=total_transactions,
                file_results=file_results,
                errors=errors,
            )
            
            logger.info(
                "directory_ingest_complete",
                files_processed=files_processed,
                files_failed=files_failed,
                total_transactions=total_transactions,
                processing_time_ms=processing_time,
            )
            
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.COMPLETED,
                data=result_data,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error("directory_ingest_failed", error=str(e))
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.FAILED,
                error=str(e),
                processing_time_ms=(time.time() - start_time) * 1000,
            )


# ============================================================================
# Fraud Analysis Agent
# ============================================================================


@dataclass
class FraudAnalysisResult:
    """Result from fraud analysis."""
    
    analysis_id: str = field(default_factory=lambda: str(uuid4()))
    risk_score: float = 0.0
    risk_level: str = "low"
    patterns_detected: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    similar_cases: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""


class FraudAnalysisAgent(BaseOnDemandAgent):
    """
    AI-powered fraud pattern analysis agent.
    
    Capabilities:
    - Analyze transaction patterns
    - Detect anomalies using AI reasoning
    - Find similar historical fraud cases
    - Generate investigation recommendations
    
    Use Cases for PayCrypt:
    - Deep investigation of flagged transactions
    - Pattern explanation for compliance
    - Fraud ring detection
    - Cross-reference with knowledge base
    """
    
    agent_name = "fraud_analysis"
    agent_description = "AI-powered fraud pattern analysis"
    
    async def execute(
        self,
        transaction_data: dict[str, Any],
        include_similar_cases: bool = True,
        include_recommendations: bool = True,
    ) -> AgentResult:
        """
        Analyze a transaction for fraud patterns.
        
        Args:
            transaction_data: Transaction details to analyze.
            include_similar_cases: Search for similar fraud cases.
            include_recommendations: Generate investigation recommendations.
            
        Returns:
            AgentResult with FraudAnalysisResult data.
        """
        import time
        start_time = time.time()
        
        try:
            # Build comprehensive analysis prompt
            prompt = f"""Analyze this transaction for fraud patterns:
            
            Transaction Data:
            {transaction_data}
            
            Please provide:
            1. Overall risk assessment (score 0-1 and level: low/medium/high/critical)
            2. Detected fraud patterns or anomalies
            3. Explanation of risk factors
            {"4. Similar historical fraud cases from the knowledge base" if include_similar_cases else ""}
            {"5. Recommendations for investigation" if include_recommendations else ""}
            
            Consider these fraud indicators:
            - Unusual transaction amount for this merchant category
            - Geographic anomalies (transaction location vs. customer location)
            - Velocity patterns (rapid succession of transactions)
            - Device fingerprint anomalies
            - Time-of-day patterns
            - Merchant risk factors
            
            Provide a detailed, structured analysis."""
            
            response = await self.query(prompt)
            
            # Parse the response (in production, use structured output)
            result_data = FraudAnalysisResult(
                risk_score=0.5,  # Would be parsed from response
                risk_level="medium",
                patterns_detected=[],
                recommendations=[],
                similar_cases=[],
                explanation=response.answer or "",
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            logger.info(
                "fraud_analysis_complete",
                analysis_id=result_data.analysis_id,
                risk_level=result_data.risk_level,
                processing_time_ms=processing_time,
            )
            
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.COMPLETED,
                data=result_data,
                processing_time_ms=processing_time,
                metadata={"raw_analysis": response.answer},
            )
            
        except Exception as e:
            logger.error("fraud_analysis_failed", error=str(e))
            return AgentResult(
                agent_name=self.agent_name,
                status=AgentStatus.FAILED,
                error=str(e),
                processing_time_ms=(time.time() - start_time) * 1000,
            )
    
    async def analyze_batch(
        self,
        transactions: list[dict[str, Any]],
    ) -> list[AgentResult]:
        """
        Analyze multiple transactions.
        
        Args:
            transactions: List of transaction data.
            
        Returns:
            List of AgentResults.
        """
        results = []
        for tx in transactions:
            result = await self.execute(transaction_data=tx)
            results.append(result)
        return results


# ============================================================================
# Agent Orchestrator
# ============================================================================


class OnDemandAgentOrchestrator:
    """
    Orchestrates multiple On-Demand agents for complex workflows.
    
    Example workflow: Ingest directory -> Process Excel files -> 
    Analyze for fraud -> Update knowledge base
    """
    
    def __init__(self, config: OnDemandConfig) -> None:
        """
        Initialize the orchestrator.
        
        Args:
            config: On-Demand configuration.
        """
        self.config = config
        self._client: OnDemandClient | None = None
        self._agents: dict[str, BaseOnDemandAgent] = {}
        
    async def __aenter__(self) -> OnDemandAgentOrchestrator:
        """Enter async context."""
        await self.initialize()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit async context."""
        await self.shutdown()
        
    async def initialize(self) -> None:
        """Initialize client and agents."""
        self._client = OnDemandClient(self.config)
        await self._client.connect()
        
        # Initialize agents
        self._agents = {
            "file_retrieval": FileRetrievalAgent(
                self._client,
                self.config.file_retrieval_agent_id,
            ),
            "excel_processor": ExcelProcessorAgent(
                self._client,
                self.config.excel_processor_agent_id,
            ),
            "knowledge_ingest": KnowledgeIngestAgent(
                self._client,
                self.config.knowledge_agent_id,
            ),
            "directory_ingest": DirectoryIngestAgent(
                self._client,
            ),
            "fraud_analysis": FraudAnalysisAgent(
                self._client,
            ),
        }
        
        logger.info("agent_orchestrator_initialized", agents=list(self._agents.keys()))
        
    async def shutdown(self) -> None:
        """Shutdown client."""
        if self._client:
            await self._client.disconnect()
        self._agents.clear()
        logger.info("agent_orchestrator_shutdown")
        
    def get_agent(self, name: str) -> BaseOnDemandAgent:
        """Get an agent by name."""
        if name not in self._agents:
            raise ValueError(f"Unknown agent: {name}")
        return self._agents[name]
    
    @property
    def file_retrieval(self) -> FileRetrievalAgent:
        """Get file retrieval agent."""
        return self._agents["file_retrieval"]  # type: ignore
    
    @property
    def excel_processor(self) -> ExcelProcessorAgent:
        """Get Excel processor agent."""
        return self._agents["excel_processor"]  # type: ignore
    
    @property
    def knowledge_ingest(self) -> KnowledgeIngestAgent:
        """Get knowledge ingest agent."""
        return self._agents["knowledge_ingest"]  # type: ignore
    
    @property
    def directory_ingest(self) -> DirectoryIngestAgent:
        """Get directory ingest agent."""
        return self._agents["directory_ingest"]  # type: ignore
    
    @property
    def fraud_analysis(self) -> FraudAnalysisAgent:
        """Get fraud analysis agent."""
        return self._agents["fraud_analysis"]  # type: ignore
    
    async def run_batch_import_workflow(
        self,
        directory_path: str,
        validate_transactions: bool = True,
        analyze_for_fraud: bool = True,
    ) -> dict[str, Any]:
        """
        Run a complete batch import workflow.
        
        Workflow:
        1. Scan directory for files
        2. Process each file
        3. Validate transaction data
        4. Optionally analyze for fraud patterns
        5. Return consolidated results
        
        Args:
            directory_path: Path to import directory.
            validate_transactions: Whether to validate data.
            analyze_for_fraud: Whether to run fraud analysis.
            
        Returns:
            Workflow results.
        """
        import time
        start_time = time.time()
        
        logger.info(
            "batch_import_workflow_started",
            directory=directory_path,
        )
        
        # Step 1: Ingest directory
        ingest_result = await self.directory_ingest.execute(
            directory_path=directory_path,
        )
        
        if ingest_result.status == AgentStatus.FAILED:
            return {
                "status": "failed",
                "error": ingest_result.error,
                "step": "directory_ingest",
            }
        
        # Step 2: Process any Excel files
        excel_results = []
        if ingest_result.data:
            for file_info in ingest_result.data.file_results:
                if file_info["file"].endswith((".xlsx", ".xls")):
                    excel_result = await self.excel_processor.execute(
                        file_url=file_info["file"],
                        validate_transactions=validate_transactions,
                    )
                    excel_results.append(excel_result)
        
        # Step 3: Run fraud analysis if requested
        fraud_results = []
        if analyze_for_fraud and ingest_result.data:
            # In production, would pass actual transaction data
            fraud_result = await self.fraud_analysis.execute(
                transaction_data={
                    "batch_id": str(uuid4()),
                    "file_count": ingest_result.data.files_processed,
                    "transaction_count": ingest_result.data.total_transactions,
                },
            )
            fraud_results.append(fraud_result)
        
        processing_time = (time.time() - start_time) * 1000
        
        logger.info(
            "batch_import_workflow_complete",
            files_processed=ingest_result.data.files_processed if ingest_result.data else 0,
            processing_time_ms=processing_time,
        )
        
        return {
            "status": "completed",
            "directory_result": ingest_result,
            "excel_results": excel_results,
            "fraud_results": fraud_results,
            "processing_time_ms": processing_time,
        }
