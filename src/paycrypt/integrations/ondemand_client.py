"""
On-Demand AI API Client.

Provides async HTTP client for the On-Demand.io platform API.
Supports chat sessions, queries, media handling, and agent orchestration.

API Reference: https://docs.on-demand.io/reference/intro-to-ondemand-api
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx

from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class ResponseMode(str, Enum):
    """Response modes for On-Demand queries."""
    
    SYNC = "sync"
    STREAM = "stream"
    WEBHOOK = "webhook"


class MediaType(str, Enum):
    """Supported media types."""
    
    FILE = "file"
    URL = "url"


@dataclass
class OnDemandConfig:
    """Configuration for On-Demand API client."""
    
    api_key: str
    base_url: str = "https://api.on-demand.io"
    timeout: float = 60.0
    max_retries: int = 3
    
    # Default endpoints
    default_endpoint_id: str = "predefined-openai-gpt4o"
    
    # Agent IDs for different capabilities
    file_retrieval_agent_id: str | None = None
    excel_processor_agent_id: str | None = None
    knowledge_agent_id: str | None = None
    web_search_agent_id: str | None = None


@dataclass
class ChatSession:
    """Represents an On-Demand chat session."""
    
    id: str
    company_id: str
    external_user_id: str
    plugin_ids: list[str] = field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass
class ChatMessage:
    """Represents a chat message."""
    
    id: str
    session_id: str
    query: str
    answer: str | None = None
    status: str = "pending"
    plugin_ids: list[str] = field(default_factory=list)
    endpoint_id: str | None = None
    created_at: datetime | None = None


@dataclass
class MediaItem:
    """Represents an uploaded media item."""
    
    id: str
    url: str
    file_type: str
    status: str = "processing"
    created_at: datetime | None = None


class OnDemandClient:
    """
    Async HTTP client for On-Demand.io API.
    
    Provides methods for:
    - Chat session management
    - Query submission (sync/stream/webhook)
    - Media upload and retrieval
    - Agent orchestration
    
    Example:
        ```python
        config = OnDemandConfig(api_key="your-api-key")
        async with OnDemandClient(config) as client:
            session = await client.create_session(external_user_id="user-123")
            response = await client.submit_query(
                session_id=session.id,
                query="Analyze this transaction for fraud patterns",
                plugin_ids=["knowledge-agent-id"],
            )
            print(response.answer)
        ```
    """
    
    def __init__(self, config: OnDemandConfig) -> None:
        """Initialize the On-Demand client."""
        self.config = config
        self._client: httpx.AsyncClient | None = None
        
    async def __aenter__(self) -> OnDemandClient:
        """Enter async context."""
        await self.connect()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit async context."""
        await self.disconnect()
        
    async def connect(self) -> None:
        """Initialize HTTP client."""
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers={
                "Content-Type": "application/json",
                "apikey": self.config.api_key,
            },
            timeout=self.config.timeout,
        )
        logger.info("ondemand_client_connected", base_url=self.config.base_url)
        
    async def disconnect(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
            logger.info("ondemand_client_disconnected")
            
    @property
    def client(self) -> httpx.AsyncClient:
        """Get the HTTP client."""
        if self._client is None:
            raise RuntimeError("Client not connected. Use 'async with' or call connect()")
        return self._client
    
    # ========================================================================
    # Session Management
    # ========================================================================
    
    async def create_session(
        self,
        external_user_id: str | None = None,
        plugin_ids: list[str] | None = None,
    ) -> ChatSession:
        """
        Create a new chat session.
        
        Args:
            external_user_id: External user identifier for session association.
            plugin_ids: List of agent/plugin IDs to enable for this session.
            
        Returns:
            ChatSession object with session details.
        """
        payload = {
            "externalUserId": external_user_id or str(uuid4()),
            "pluginIds": plugin_ids or [],
        }
        
        response = await self.client.post("/chat/v1/sessions", json=payload)
        response.raise_for_status()
        
        data = response.json()["data"]
        
        session = ChatSession(
            id=data["id"],
            company_id=data["companyId"],
            external_user_id=data["externalUserId"],
            plugin_ids=data.get("pluginIds", []),
            created_at=datetime.fromisoformat(data["createdAt"].replace("Z", "+00:00")) if data.get("createdAt") else None,
        )
        
        logger.info(
            "session_created",
            session_id=session.id,
            external_user_id=session.external_user_id,
        )
        
        return session
    
    async def get_session(self, session_id: str) -> ChatSession:
        """
        Retrieve a chat session by ID.
        
        Args:
            session_id: The session ID to retrieve.
            
        Returns:
            ChatSession object.
        """
        response = await self.client.get(f"/chat/v1/sessions/{session_id}")
        response.raise_for_status()
        
        data = response.json()["data"]
        
        return ChatSession(
            id=data["id"],
            company_id=data["companyId"],
            external_user_id=data["externalUserId"],
            plugin_ids=data.get("pluginIds", []),
            created_at=datetime.fromisoformat(data["createdAt"].replace("Z", "+00:00")) if data.get("createdAt") else None,
        )
    
    async def list_sessions(
        self,
        limit: int = 10,
        sort: str = "desc",
        cursor: str | None = None,
    ) -> tuple[list[ChatSession], str | None]:
        """
        List all chat sessions.
        
        Args:
            limit: Maximum number of sessions to return.
            sort: Sort order ('asc' or 'desc').
            cursor: Pagination cursor.
            
        Returns:
            Tuple of (sessions, next_cursor).
        """
        params = {"limit": limit, "sort": sort}
        if cursor:
            params["cursor"] = cursor
            
        response = await self.client.get("/chat/v1/sessions", params=params)
        response.raise_for_status()
        
        result = response.json()
        sessions = [
            ChatSession(
                id=s["id"],
                company_id=s["companyId"],
                external_user_id=s["externalUserId"],
                plugin_ids=s.get("pluginIds", []),
            )
            for s in result["data"]
        ]
        
        next_cursor = result.get("pagination", {}).get("next")
        
        return sessions, next_cursor
    
    # ========================================================================
    # Query Submission
    # ========================================================================
    
    async def submit_query(
        self,
        session_id: str,
        query: str,
        plugin_ids: list[str] | None = None,
        endpoint_id: str | None = None,
        response_mode: ResponseMode = ResponseMode.SYNC,
    ) -> ChatMessage:
        """
        Submit a query to a chat session.
        
        Args:
            session_id: The session ID to submit the query to.
            query: The query text.
            plugin_ids: Agent/plugin IDs to use for this query.
            endpoint_id: LLM endpoint ID (default: GPT-4o).
            response_mode: Response mode (sync/stream/webhook).
            
        Returns:
            ChatMessage with the response.
        """
        payload = {
            "query": query,
            "pluginIds": plugin_ids or [],
            "endpointId": endpoint_id or self.config.default_endpoint_id,
            "responseMode": response_mode.value,
        }
        
        response = await self.client.post(
            f"/chat/v1/sessions/{session_id}/query",
            json=payload,
        )
        response.raise_for_status()
        
        data = response.json()["data"]
        
        message = ChatMessage(
            id=data.get("messageId", ""),
            session_id=data.get("sessionId", session_id),
            query=query,
            answer=data.get("answer"),
            status=data.get("status", "completed"),
            plugin_ids=plugin_ids or [],
            endpoint_id=endpoint_id or self.config.default_endpoint_id,
        )
        
        logger.info(
            "query_submitted",
            session_id=session_id,
            query_length=len(query),
            status=message.status,
        )
        
        return message
    
    async def submit_query_stream(
        self,
        session_id: str,
        query: str,
        plugin_ids: list[str] | None = None,
        endpoint_id: str | None = None,
    ) -> AsyncIterator[str]:
        """
        Submit a query and stream the response.
        
        Args:
            session_id: The session ID.
            query: The query text.
            plugin_ids: Agent/plugin IDs.
            endpoint_id: LLM endpoint ID.
            
        Yields:
            Response chunks as they arrive.
        """
        payload = {
            "query": query,
            "pluginIds": plugin_ids or [],
            "endpointId": endpoint_id or self.config.default_endpoint_id,
            "responseMode": "stream",
        }
        
        async with self.client.stream(
            "POST",
            f"/chat/v1/sessions/{session_id}/query",
            json=payload,
        ) as response:
            response.raise_for_status()
            async for chunk in response.aiter_text():
                if chunk:
                    yield chunk
    
    async def get_message(self, session_id: str, message_id: str) -> ChatMessage:
        """
        Retrieve a specific chat message.
        
        Args:
            session_id: The session ID.
            message_id: The message ID.
            
        Returns:
            ChatMessage object.
        """
        response = await self.client.get(
            f"/chat/v1/sessions/{session_id}/messages/{message_id}"
        )
        response.raise_for_status()
        
        data = response.json()["data"]
        
        return ChatMessage(
            id=data["id"],
            session_id=data["sessionId"],
            query=data.get("query", ""),
            answer=data.get("answer"),
            status=data.get("status", "unknown"),
            plugin_ids=data.get("pluginIds", []),
            endpoint_id=data.get("endpointId"),
        )
    
    async def list_messages(
        self,
        session_id: str,
        limit: int = 20,
        cursor: str | None = None,
    ) -> tuple[list[ChatMessage], str | None]:
        """
        List messages in a session.
        
        Args:
            session_id: The session ID.
            limit: Maximum messages to return.
            cursor: Pagination cursor.
            
        Returns:
            Tuple of (messages, next_cursor).
        """
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
            
        response = await self.client.get(
            f"/chat/v1/sessions/{session_id}/messages",
            params=params,
        )
        response.raise_for_status()
        
        result = response.json()
        messages = [
            ChatMessage(
                id=m["id"],
                session_id=m["sessionId"],
                query=m.get("query", ""),
                answer=m.get("answer"),
                status=m.get("status", "unknown"),
            )
            for m in result["data"]
        ]
        
        next_cursor = result.get("pagination", {}).get("next")
        
        return messages, next_cursor
    
    # ========================================================================
    # Media Handling
    # ========================================================================
    
    async def create_media_from_url(
        self,
        url: str,
        file_type: str | None = None,
    ) -> MediaItem:
        """
        Create a media item from a URL.
        
        Args:
            url: The URL of the media file.
            file_type: Optional file type override.
            
        Returns:
            MediaItem object.
        """
        payload = {"url": url}
        if file_type:
            payload["fileType"] = file_type
            
        response = await self.client.post("/media/v1/public/file", json=payload)
        response.raise_for_status()
        
        data = response.json()["data"]
        
        return MediaItem(
            id=data["id"],
            url=data.get("url", url),
            file_type=data.get("fileType", file_type or "unknown"),
            status=data.get("status", "processing"),
        )
    
    async def get_media(self, file_id: str) -> MediaItem:
        """
        Retrieve a media item.
        
        Args:
            file_id: The media file ID.
            
        Returns:
            MediaItem object.
        """
        response = await self.client.get(f"/media/v1/public/file/{file_id}")
        response.raise_for_status()
        
        data = response.json()["data"]
        
        return MediaItem(
            id=data["id"],
            url=data.get("url", ""),
            file_type=data.get("fileType", "unknown"),
            status=data.get("status", "unknown"),
        )
    
    async def delete_media(self, file_id: str) -> bool:
        """
        Delete a media item.
        
        Args:
            file_id: The media file ID.
            
        Returns:
            True if deleted successfully.
        """
        response = await self.client.delete(f"/media/v1/public/file/{file_id}")
        response.raise_for_status()
        
        logger.info("media_deleted", file_id=file_id)
        return True
    
    # ========================================================================
    # Cloud Services
    # ========================================================================
    
    async def speech_to_text(self, audio_url: str) -> str:
        """
        Convert audio to text.
        
        Args:
            audio_url: URL of the audio file.
            
        Returns:
            Transcribed text.
        """
        payload = {"audioUrl": audio_url}
        
        response = await self.client.post("/execute/speech_to_text", json=payload)
        response.raise_for_status()
        
        return response.json()["data"]["text"]
    
    async def text_to_speech(
        self,
        text: str,
        voice: str = "alloy",
    ) -> str:
        """
        Convert text to speech.
        
        Args:
            text: The text to convert.
            voice: Voice to use.
            
        Returns:
            URL of the generated audio.
        """
        payload = {"text": text, "voice": voice}
        
        response = await self.client.post("/execute/text_to_speech", json=payload)
        response.raise_for_status()
        
        return response.json()["data"]["audioUrl"]
    
    async def translate_text(
        self,
        text: str,
        target_language: str,
        source_language: str | None = None,
    ) -> str:
        """
        Translate text to another language.
        
        Args:
            text: Text to translate.
            target_language: Target language code.
            source_language: Source language code (auto-detect if None).
            
        Returns:
            Translated text.
        """
        payload = {
            "text": text,
            "targetLanguage": target_language,
        }
        if source_language:
            payload["sourceLanguage"] = source_language
            
        response = await self.client.post("/execute/language_translation", json=payload)
        response.raise_for_status()
        
        return response.json()["data"]["translatedText"]
    
    # ========================================================================
    # Health Check
    # ========================================================================
    
    async def health_check(self) -> bool:
        """
        Check if the API is accessible.
        
        Returns:
            True if healthy.
        """
        try:
            # Try to list sessions as a health check
            response = await self.client.get("/chat/v1/sessions", params={"limit": 1})
            return response.status_code == 200
        except Exception as e:
            logger.warning("ondemand_health_check_failed", error=str(e))
            return False
