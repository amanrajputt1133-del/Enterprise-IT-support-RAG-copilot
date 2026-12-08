"""Configurable LLM and embedding providers with deterministic offline mock mode."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings

# Lightweight synonym normalization so offline mock embeddings still bridge common IT phrasing
_SYNONYMS = {
    "2fa": "mfa",
    "two-factor": "mfa",
    "authenticator": "mfa",
    "login": "signin",
    "logon": "signin",
    "sign-in": "signin",
    "wifi": "wireless",
    "wi-fi": "wireless",
    "mac": "macos",
    "apple": "macos",
    "osx": "macos",
    "win11": "windows",
    "win10": "windows",
    "mail": "outlook",
    "email": "outlook",
    "spam": "phishing",
    "suspicious": "phishing",
    "malware": "security",
    "ransomware": "security",
    "prod": "production",
    "aws": "cloud",
    "iam": "access",
    "disk": "bitlocker",
    "encrypted": "bitlocker",
    "recovery": "bitlocker",
    "cisco": "vpn",
    "anyconnect": "vpn",
    "globalprotect": "vpn",
    "tunnel": "vpn",
}


_STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "can", "may", "might",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "into", "about", "after", "before", "this", "that", "these",
    "those", "my", "our", "your", "his", "her", "their", "it", "its", "not", "no",
    "a", "an", "how", "what", "why", "when", "where", "who", "which", "need", "help",
}


def _tokenize_for_embedding(text: str) -> List[str]:
    cleaned = text.lower()
    raw_tokens = re.findall(r"[a-z0-9][a-z0-9._-]{1,}", cleaned)
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        mapped = _SYNONYMS.get(tok)
        if mapped:
            tokens.append(mapped)
        # Add character 4-grams for partial word matching (e.g., disconnect / disconnected)
        if len(tok) >= 5:
            for i in range(len(tok) - 3):
                tokens.append(f"ng:{tok[i:i+4]}")
    return tokens


class MockHashEmbeddings(Embeddings):
    """Deterministic 384-d signed feature-hashing embeddings for zero-key local runs."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dimensions
        tokens = _tokenize_for_embedding(text)
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 0.4 if token.startswith("ng:") else 1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class MockITSupportChatModel(BaseChatModel):
    """LangChain BaseChatModel implementation for deterministic offline RAG & LangGraph testing."""

    model_name: str = "mock-it-copilot-v1"

    @property
    def _llm_type(self) -> str:
        return "mock-it-support-chat"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = str(messages[0].content) if messages else ""
        human_text = str(messages[-1].content) if len(messages) > 1 else system_text

        if "TASK:QUERY_ANALYSIS" in system_text:
            content = self._mock_analyze(human_text)
        elif "TASK:ESCALATION_SUMMARY" in system_text:
            content = self._mock_escalation_summary(human_text)
        else:
            content = self._mock_rag_answer(human_text)

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    @staticmethod
    def _has_any_keyword(text: str, keywords: tuple[str, ...]) -> bool:
        return any(re.search(rf"\b{re.escape(k)}\b", text) for k in keywords)

    def _mock_analyze(self, prompt_text: str) -> str:
        user_match = re.search(r"USER_QUERY:\s*(.+)", prompt_text, re.DOTALL)
        q = (user_match.group(1) if user_match else prompt_text).lower()

        category = "general"
        if self._has_any_keyword(q, ("vpn", "anyconnect", "globalprotect", "network", "dns", "wifi", "wi-fi", "proxy", "tunnel")):
            category = "network"
        elif self._has_any_keyword(q, ("okta", "sso", "mfa", "password", "lockout", "login", "2fa", "authenticator")):
            category = "identity"
        elif self._has_any_keyword(q, ("bitlocker", "laptop", "reboot", "hardware", "usb", "dock", "battery", "bios")):
            category = "hardware"
        elif self._has_any_keyword(q, ("outlook", "exchange", "teams", "office", "sync", "calendar", "ost")):
            category = "software"
        elif self._has_any_keyword(q, ("phishing", "malware", "breach", "compromise", "suspicious", "ransomware", "spoof")):
            category = "security"
        elif self._has_any_keyword(q, ("aws", "production", "prod", "iam", "kubernetes", "ssh", "root", "admin access")):
            category = "cloud_access"

        os_name = "all"
        if self._has_any_keyword(q, ("windows", "win10", "win11", "bitlocker", "powershell")):
            os_name = "windows"
        elif self._has_any_keyword(q, ("macos", "macbook", "mac", "osx", "apple")):
            os_name = "macos"
        elif self._has_any_keyword(q, ("linux", "ubuntu", "rhel", "debian")):
            os_name = "linux"

        urgency = "medium"
        requires_immediate_escalation = False
        escalation_hint = None

        if any(k in q for k in ("ransomware", "data breach", "stolen laptop", "active compromise", "credential leak")):
            urgency = "critical"
            requires_immediate_escalation = True
            escalation_hint = "Potential active security incident requires immediate SecOps human triage."
        elif any(k in q for k in ("production admin", "prod database", "root access", "break-glass", "bypass approval")):
            urgency = "high"
            requires_immediate_escalation = True
            escalation_hint = "Privileged production access requires human manager & IAM approval."
        elif any(k in q for k in ("urgent", "outage", "cannot work", "blocked", "locked out")):
            urgency = "high"

        inferred_filters = {}
        if category != "general":
            inferred_filters["category"] = category
        if os_name != "all":
            inferred_filters["os"] = os_name

        payload = {
            "category": category,
            "os": os_name,
            "urgency": urgency,
            "requires_immediate_escalation": requires_immediate_escalation,
            "escalation_hint": escalation_hint,
            "inferred_filters": inferred_filters,
        }
        return json.dumps(payload)

    def _mock_rag_answer(self, prompt_text: str) -> str:
        if "[NO_RELEVANT_CONTEXT]" in prompt_text:
            return (
                "NEEDS_ESCALATION: No sufficiently relevant internal SOP or troubleshooting guide "
                "was found in the knowledge base to safely resolve this request."
            )

        chunk_pattern = re.compile(
            r"\[CHUNK\s+\d+\s*\|\s*doc_id=([^|\]]+)\s*\|\s*title=([^|\]]+)\s*\|\s*section=([^|\]]+)\s*\|\s*score=([^\]]+)\]\n(.*?)(?=\n\[CHUNK|\nUSER_QUESTION:)",
            re.DOTALL,
        )
        chunks = chunk_pattern.findall(prompt_text)
        if not chunks:
            return "NEEDS_ESCALATION: Insufficient grounded SOP context provided."

        lines = [
            "Based on our internal IT support documentation, follow these verified troubleshooting steps:\n"
        ]
        seen_sources = []
        for idx, (doc_id, title, section, score, body) in enumerate(chunks[:3], start=1):
            doc_id = doc_id.strip()
            title = title.strip()
            section = section.strip()
            snippet_lines = [
                ln.strip()
                for ln in body.strip().splitlines()
                if ln.strip() and not ln.strip().startswith("---")
            ]
            condensed = " ".join(snippet_lines[:4])
            if len(condensed) > 360:
                condensed = condensed[:357] + "..."
            lines.append(
                f"{idx}. **{section}** — {condensed} `[Source: {doc_id} | {section}]`"
            )
            source_label = f"{title} (`{doc_id}`)"
            if source_label not in seen_sources:
                seen_sources.append(source_label)

        lines.append(
            "\nIf the issue persists after completing these steps, mark this ticket as **Unresolved** "
            "to escalate to a Tier-2 IT engineer with full context."
        )
        lines.append("\n**Referenced SOPs:** " + ", ".join(seen_sources))
        return "\n".join(lines)

    def _mock_escalation_summary(self, prompt_text: str) -> str:
        query_match = re.search(r"USER_QUERY:\s*(.+)", prompt_text)
        reason_match = re.search(r"ESCALATION_REASON:\s*(.+)", prompt_text)
        q = query_match.group(1).strip() if query_match else "IT support request"
        r = reason_match.group(1).strip() if reason_match else "Requires human review"
        return (
            f"Automated triage escalated request '{q}'. Reason: {r}. "
            "Tier-2/Tier-3 engineer should review attached SOP citations and follow up with requester."
        )


def get_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate the configured LangChain chat model."""
    provider = settings.llm_provider

    if provider == "mock":
        return MockITSupportChatModel()

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when LLM_PROVIDER=openai")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=0.1,
        )

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY must be set when LLM_PROVIDER=gemini")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            google_api_key=settings.google_api_key,
            model=settings.gemini_model,
            temperature=0.1,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0.1,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def get_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured LangChain embeddings model."""
    provider = settings.embedding_provider

    if provider == "mock":
        return MockHashEmbeddings()

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
        )

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY must be set when EMBEDDING_PROVIDER=gemini")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            google_api_key=settings.google_api_key,
            model=settings.gemini_embedding_model,
        )

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embedding_model,
        )

    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {provider}")
