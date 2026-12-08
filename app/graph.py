"""LangChain RAG chains and LangGraph state machine for multi-step IT support & escalation."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.escalation_store import EscalationStore
from app.guardrails import sanitize_text
from app.models import Citation, QueryAnalysis, QueryRequest, QueryResponse
from app.session_store import SessionAndMetricsStore
from app.vectorstore import ChromaKnowledgeBase


class SupportGraphState(TypedDict, total=False):
    """State passed across LangGraph nodes during a support query lifecycle."""

    session_id: str
    user_email: str
    query: str
    conversation_history: str
    explicit_filters: Dict[str, str]
    attempt_count: int
    turn_number: int
    force_escalate: bool
    prompt_injection_detected: bool
    redactions_applied: List[str]

    analysis: Dict[str, Any]
    applied_filters: Dict[str, str]
    fallback_to_unfiltered: bool
    retrieved_chunks: List[Dict[str, Any]]
    max_score: float

    should_escalate: bool
    escalation_reason: Optional[str]
    answer: str
    escalation_ticket_id: Optional[str]
    status: str
    workflow_trace: List[str]


_ANALYZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TASK:QUERY_ANALYSIS\n"
            "You are an enterprise IT service desk triage classifier. "
            "Analyze the user's IT support request and return ONLY valid JSON with keys:\n"
            '- "category": one of ["network", "identity", "hardware", "software", "security", "cloud_access", "general"]\n'
            '- "os": one of ["windows", "macos", "linux", "all"]\n'
            '- "urgency": one of ["low", "medium", "high", "critical"]\n'
            '- "requires_immediate_escalation": boolean (true for active security breaches, ransomware, stolen devices, or privileged production access requests)\n'
            '- "escalation_hint": string or null\n'
            '- "inferred_filters": object containing non-default metadata filters (e.g. category, os)',
        ),
        ("human", "CONVERSATION_HISTORY:\n{history}\n\nUSER_QUERY: {query}"),
    ]
)

_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TASK:RAG_TROUBLESHOOTING\n"
            "You are an Enterprise IT Support RAG Copilot. Answer ONLY using the provided internal SOP chunks.\n"
            "Rules:\n"
            "1. Give clear, step-by-step troubleshooting instructions taking prior conversation turns into account.\n"
            "2. Cite every procedure inline using `[Source: <doc_id> | <section>]`.\n"
            "3. Never invent commands, URLs, or policies not present in the context.\n"
            "4. If the retrieved context is insufficient or marked [NO_RELEVANT_CONTEXT], respond starting with "
            "`NEEDS_ESCALATION:` followed by a short explanation.",
        ),
        (
            "human",
            "CONVERSATION_HISTORY:\n{history}\n\nCONTEXT:\n{context}\n\nUSER_QUESTION: {query}",
        ),
    ]
)

_ESCALATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TASK:ESCALATION_SUMMARY\n"
            "Summarize this unresolved IT support request concisely for a Tier-2/Tier-3 human engineer. "
            "Include issue symptoms, why automation escalated, and any relevant SOPs already checked.",
        ),
        (
            "human",
            "USER_QUERY: {query}\n"
            "CATEGORY: {category}\n"
            "URGENCY: {urgency}\n"
            "ESCALATION_REASON: {escalation_reason}\n"
            "RETRIEVED_SOURCES: {sources}",
        ),
    ]
)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON safely from LLM output, handling optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        obj_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if obj_match:
            cleaned = obj_match.group(1)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


class SupportCopilotGraph:
    """Orchestrates multi-step RAG query handling, conditional escalation, and human review."""

    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel,
        knowledge_base: ChromaKnowledgeBase,
        escalation_store: EscalationStore,
        session_store: Optional[SessionAndMetricsStore] = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.kb = knowledge_base
        self.escalation_store = escalation_store
        self.session_store = session_store or SessionAndMetricsStore(settings.escalation_db_path)

        self.analyze_chain = _ANALYZE_PROMPT | self.llm | StrOutputParser()
        self.rag_chain = _RAG_PROMPT | self.llm | StrOutputParser()
        self.escalation_chain = _ESCALATION_PROMPT | self.llm | StrOutputParser()

        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(SupportGraphState)

        builder.add_node("analyze_query", self._node_analyze_query)
        builder.add_node("retrieve_context", self._node_retrieve_context)
        builder.add_node("evaluate_grounding", self._node_evaluate_grounding)
        builder.add_node("generate_response", self._node_generate_response)
        builder.add_node("escalate_to_human", self._node_escalate_to_human)

        builder.add_edge(START, "analyze_query")
        builder.add_edge("analyze_query", "retrieve_context")
        builder.add_edge("retrieve_context", "evaluate_grounding")

        builder.add_conditional_edges(
            "evaluate_grounding",
            self._route_after_evaluation,
            {
                "generate": "generate_response",
                "escalate": "escalate_to_human",
            },
        )
        builder.add_conditional_edges(
            "generate_response",
            self._route_after_generation,
            {
                "done": END,
                "escalate": "escalate_to_human",
            },
        )
        builder.add_edge("escalate_to_human", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _node_analyze_query(self, state: SupportGraphState) -> Dict[str, Any]:
        trace = list(state.get("workflow_trace") or [])
        trace.append("analyze_query")

        raw = self.analyze_chain.invoke(
            {
                "query": state["query"],
                "history": state.get("conversation_history") or "None",
            }
        )
        parsed = _extract_json_object(raw)

        inferred = parsed.get("inferred_filters") or {}
        if not isinstance(inferred, dict):
            inferred = {}

        analysis = QueryAnalysis(
            category=str(parsed.get("category") or "general").lower(),
            os=str(parsed.get("os") or "all").lower(),
            urgency=str(parsed.get("urgency") or "medium").lower(),
            requires_immediate_escalation=bool(parsed.get("requires_immediate_escalation", False)),
            escalation_hint=parsed.get("escalation_hint"),
            inferred_filters={str(k): str(v).lower() for k, v in inferred.items() if v},
        )

        # Explicit user/UI filters always take precedence over inferred filters
        merged_filters: Dict[str, str] = {}
        for k, v in analysis.inferred_filters.items():
            if v and v not in ("general", "all"):
                merged_filters[k] = v
        for k, v in (state.get("explicit_filters") or {}).items():
            if v:
                merged_filters[k] = str(v).strip().lower()

        return {
            "analysis": analysis.model_dump(),
            "applied_filters": merged_filters,
            "workflow_trace": trace,
        }

    def _node_retrieve_context(self, state: SupportGraphState) -> Dict[str, Any]:
        trace = list(state.get("workflow_trace") or [])
        trace.append("retrieve_context")

        applied_filters = dict(state.get("applied_filters") or {})
        fallback_used = False

        results = self.kb.search(
            query=state["query"],
            top_k=self.settings.retrieval_top_k,
            filters=applied_filters if applied_filters else None,
        )

        # If strict inferred/explicit metadata filters yield insufficient hits, broaden to unfiltered search
        if applied_filters and (
            not results or results[0][1] < self.settings.min_relevance_score
        ):
            unfiltered = self.kb.search(
                query=state["query"],
                top_k=self.settings.retrieval_top_k,
                filters=None,
            )
            if unfiltered and (not results or unfiltered[0][1] > results[0][1]):
                results = unfiltered
                fallback_used = True
                trace.append("fallback_unfiltered_search")

        serialized_chunks: List[Dict[str, Any]] = []
        for doc, score in results:
            serialized_chunks.append(
                {
                    "page_content": doc.page_content,
                    "metadata": dict(doc.metadata or {}),
                    "score": score,
                }
            )

        max_score = serialized_chunks[0]["score"] if serialized_chunks else 0.0
        return {
            "retrieved_chunks": serialized_chunks,
            "max_score": max_score,
            "fallback_to_unfiltered": fallback_used,
            "workflow_trace": trace,
        }

    def _node_evaluate_grounding(self, state: SupportGraphState) -> Dict[str, Any]:
        trace = list(state.get("workflow_trace") or [])
        trace.append("evaluate_grounding")

        analysis = state.get("analysis") or {}
        chunks = state.get("retrieved_chunks") or []
        max_score = float(state.get("max_score") or 0.0)
        attempt_count = int(state.get("attempt_count") or 1)

        should_escalate = False
        reason: Optional[str] = None

        if state.get("prompt_injection_detected"):
            should_escalate = True
            reason = "Security guardrail flagged potential prompt-injection / policy bypass attempt."
        elif state.get("force_escalate"):
            should_escalate = True
            reason = "Requester explicitly requested escalation to a human IT engineer."
        elif analysis.get("requires_immediate_escalation"):
            should_escalate = True
            reason = analysis.get("escalation_hint") or (
                "High-risk security or privileged access request requires human approval."
            )
        elif attempt_count >= self.settings.max_failed_attempts_before_escalation:
            should_escalate = True
            reason = (
                f"Issue remained unresolved after {attempt_count} troubleshooting attempts."
            )
        elif not chunks or max_score < self.settings.min_relevance_score:
            should_escalate = True
            reason = (
                f"No internal SOP met the minimum relevance threshold "
                f"({max_score:.2f} < {self.settings.min_relevance_score:.2f})."
            )

        return {
            "should_escalate": should_escalate,
            "escalation_reason": reason,
            "workflow_trace": trace,
        }

    def _node_generate_response(self, state: SupportGraphState) -> Dict[str, Any]:
        trace = list(state.get("workflow_trace") or [])
        trace.append("generate_response")

        chunks = state.get("retrieved_chunks") or []
        if not chunks:
            context_str = "[NO_RELEVANT_CONTEXT]"
        else:
            blocks = []
            for idx, item in enumerate(chunks, start=1):
                meta = item.get("metadata") or {}
                blocks.append(
                    f"[CHUNK {idx} | doc_id={meta.get('doc_id', 'unknown')} | "
                    f"title={meta.get('title', 'SOP')} | section={meta.get('section', 'Overview')} | "
                    f"score={item.get('score', 0.0)}]\n{item.get('page_content', '')}"
                )
            context_str = "\n\n".join(blocks)

        answer = self.rag_chain.invoke(
            {
                "history": state.get("conversation_history") or "None",
                "context": context_str,
                "query": state["query"],
            }
        ).strip()

        if answer.upper().startswith("NEEDS_ESCALATION:"):
            reason = answer.split(":", 1)[1].strip() or "Model flagged insufficient KB grounding."
            return {
                "should_escalate": True,
                "escalation_reason": reason,
                "answer": answer,
                "workflow_trace": trace,
            }

        return {
            "should_escalate": False,
            "answer": answer,
            "status": "resolved_with_kb",
            "workflow_trace": trace,
        }

    def _node_escalate_to_human(self, state: SupportGraphState) -> Dict[str, Any]:
        trace = list(state.get("workflow_trace") or [])
        trace.append("escalate_to_human")

        analysis = state.get("analysis") or {}
        citations = self._chunks_to_citations(state.get("retrieved_chunks") or [])
        reason = state.get("escalation_reason") or "Unresolved support request requiring human review."

        sources_summary = (
            ", ".join(f"{c.doc_id} ({c.relevance_score:.2f})" for c in citations)
            if citations
            else "None"
        )
        draft_summary = self.escalation_chain.invoke(
            {
                "query": state["query"],
                "category": analysis.get("category", "general"),
                "urgency": analysis.get("urgency", "medium"),
                "escalation_reason": reason,
                "sources": sources_summary,
            }
        ).strip()

        ticket = self.escalation_store.create_ticket(
            session_id=state["session_id"],
            user_email=state.get("user_email") or "employee@enterprise.local",
            query=state["query"],
            category=str(analysis.get("category", "general")),
            urgency=str(analysis.get("urgency", "medium")),
            escalation_reason=reason,
            ai_draft_summary=draft_summary,
            citations=citations,
        )

        user_message = (
            f"Your request has been escalated for **Human IT Engineer Review**.\n\n"
            f"- **Ticket ID:** `{ticket.ticket_id}`\n"
            f"- **Category / Urgency:** `{ticket.category}` / `{ticket.urgency}`\n"
            f"- **Reason:** {reason}\n\n"
            f"A Tier-2/Tier-3 engineer will review the attached context in the Human Review Queue and post a verified resolution."
        )

        return {
            "should_escalate": True,
            "escalation_ticket_id": ticket.ticket_id,
            "status": "escalated_pending_review",
            "answer": user_message,
            "workflow_trace": trace,
        }

    @staticmethod
    def _route_after_evaluation(state: SupportGraphState) -> str:
        return "escalate" if state.get("should_escalate") else "generate"

    @staticmethod
    def _route_after_generation(state: SupportGraphState) -> str:
        return "escalate" if state.get("should_escalate") else "done"

    @staticmethod
    def _chunks_to_citations(chunks: List[Dict[str, Any]]) -> List[Citation]:
        citations: List[Citation] = []
        for item in chunks:
            meta = item.get("metadata") or {}
            excerpt = str(item.get("page_content") or "").strip()
            if len(excerpt) > 320:
                excerpt = excerpt[:317] + "..."
            citations.append(
                Citation(
                    doc_id=str(meta.get("doc_id", "unknown")),
                    title=str(meta.get("title", "IT Support SOP")),
                    section=str(meta.get("section", "Overview")),
                    category=str(meta.get("category", "general")),
                    os=str(meta.get("os", "all")),
                    source_path=str(meta.get("source_path", "")),
                    relevance_score=float(item.get("score", 0.0)),
                    excerpt=excerpt,
                )
            )
        return citations

    def invoke(self, request: QueryRequest) -> QueryResponse:
        """Execute the full LangGraph workflow with guardrails, session memory, and telemetry."""
        start_time = time.perf_counter()
        session_id = request.session_id or f"sess_{uuid.uuid4().hex[:10]}"

        sanitized = sanitize_text(request.query)
        prior_turns = self.session_store.get_history(session_id, limit=6)
        prior_user_count = self.session_store.count_user_turns(session_id)
        turn_number = prior_user_count + 1
        effective_attempt_count = max(request.attempt_count, turn_number)

        history_text = (
            "\n".join(f"{m['role'].upper()}: {m['content']}" for m in prior_turns)
            if prior_turns
            else "None"
        )

        explicit_filters: Dict[str, str] = {}
        if request.filters:
            for k, v in request.filters.model_dump(exclude_none=True).items():
                if v:
                    explicit_filters[k] = str(v).strip().lower()

        initial_state: SupportGraphState = {
            "session_id": session_id,
            "user_email": request.user_email,
            "query": sanitized.text,
            "conversation_history": history_text,
            "explicit_filters": explicit_filters,
            "attempt_count": effective_attempt_count,
            "turn_number": turn_number,
            "force_escalate": request.force_escalate,
            "prompt_injection_detected": sanitized.prompt_injection_detected,
            "redactions_applied": sanitized.redactions_applied,
            "workflow_trace": [],
        }

        final_state = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": session_id}},
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        citations = self._chunks_to_citations(final_state.get("retrieved_chunks") or [])
        analysis = QueryAnalysis(**(final_state.get("analysis") or {}))
        answer_text = str(final_state.get("answer", ""))
        escalated = bool(final_state.get("should_escalate", False))
        top_score = float(final_state.get("max_score") or 0.0)
        fallback_used = bool(final_state.get("fallback_to_unfiltered", False))

        self.session_store.append_turn(session_id, "user", sanitized.text)
        self.session_store.append_turn(session_id, "assistant", answer_text)
        self.session_store.record_telemetry(
            session_id=session_id,
            category=analysis.category,
            urgency=analysis.urgency,
            escalated=escalated,
            top_relevance=top_score,
            latency_ms=elapsed_ms,
            fallback_used=fallback_used,
            redactions=sanitized.redactions_applied,
        )

        retrieval_mode = "hybrid_rrf" if self.settings.hybrid_search_enabled else "dense_cosine"

        return QueryResponse(
            session_id=session_id,
            status=str(final_state.get("status", "resolved_with_kb")),
            answer=answer_text,
            citations=citations,
            analysis=analysis,
            applied_filters=dict(final_state.get("applied_filters") or {}),
            fallback_to_unfiltered=fallback_used,
            retrieval_mode=retrieval_mode,
            escalated=escalated,
            escalation_ticket_id=final_state.get("escalation_ticket_id"),
            escalation_reason=final_state.get("escalation_reason"),
            redactions_applied=sanitized.redactions_applied,
            turn_number=turn_number,
            latency_ms=elapsed_ms,
            workflow_trace=list(final_state.get("workflow_trace") or []),
        )
