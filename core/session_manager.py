"""
Session Manager — Lightweight in-memory conversation context store.

PURPOSE: Enables two-way chatbot-like conversation by remembering
what the user asked previously. This is a PURE OVERLAY — it does NOT
modify the SQL generation pipeline in any way.

DESIGN:
- Dict-based, no database dependency
- TTL cleanup (30 min idle → auto-expire)
- Max 5 turns per session (memory bounded)
- Thread-safe via simple dict operations
"""
import time
import uuid
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("nl2sql.session_manager")

# Session TTL: 30 minutes of inactivity
SESSION_TTL_SECONDS = 1800
MAX_TURNS = 5


@dataclass
class ConversationTurn:
    """A single question-answer pair in the conversation."""
    question: str
    answer: str
    sql: str = ""
    entities: dict = field(default_factory=dict)  # {district: "gangtok", ...}
    timestamp: float = field(default_factory=time.time)


@dataclass
class SessionContext:
    """Full conversation context for one user session."""
    session_id: str
    turns: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    @property
    def last_turn(self) -> Optional[ConversationTurn]:
        return self.turns[-1] if self.turns else None

    @property
    def last_question(self) -> str:
        return self.turns[-1].question if self.turns else ""

    @property
    def last_entities(self) -> dict:
        return self.turns[-1].entities if self.turns else {}

    @property
    def last_sql(self) -> str:
        return self.turns[-1].sql if self.turns else ""

    def add_turn(self, question: str, answer: str, sql: str = "", entities: dict = None):
        """Add a turn, enforcing max turns limit."""
        turn = ConversationTurn(
            question=question,
            answer=answer,
            sql=sql,
            entities=entities or {},
        )
        self.turns.append(turn)
        if len(self.turns) > MAX_TURNS:
            self.turns = self.turns[-MAX_TURNS:]
        self.last_active = time.time()

    def get_context_summary(self) -> str:
        """Build a brief context summary for LLM prompt injection."""
        if not self.turns:
            return ""
        lines = ["Previous conversation context:"]
        for i, t in enumerate(self.turns[-3:], 1):  # Last 3 turns max
            lines.append(f"  Q{i}: {t.question[:80]}")
            lines.append(f"  A{i}: {t.answer[:100]}")
        return "\n".join(lines)

    def get_mentioned_places(self) -> list[str]:
        """Get all places mentioned across the conversation."""
        places = []
        for turn in self.turns:
            for key in ("district", "tehsil", "state"):
                val = turn.entities.get(key)
                if val and val not in places:
                    places.append(val)
        return places


class SessionManager:
    """In-memory session store with TTL cleanup."""

    def __init__(self):
        self._sessions: dict[str, SessionContext] = {}

    def get_or_create(self, session_id: str = None) -> SessionContext:
        """Get existing session or create a new one."""
        # Cleanup expired sessions periodically
        self._cleanup_expired()

        if session_id and session_id in self._sessions:
            ctx = self._sessions[session_id]
            ctx.last_active = time.time()
            return ctx

        # Create new session
        new_id = session_id or str(uuid.uuid4())[:12]
        ctx = SessionContext(session_id=new_id)
        self._sessions[new_id] = ctx
        logger.info(f"Session created: {new_id}")
        return ctx

    def add_turn(self, session_id: str, question: str, answer: str,
                 sql: str = "", entities: dict = None):
        """Record a conversation turn."""
        if session_id in self._sessions:
            self._sessions[session_id].add_turn(question, answer, sql, entities)

    def get_context(self, session_id: str) -> Optional[SessionContext]:
        """Get session context if it exists."""
        return self._sessions.get(session_id)

    def _cleanup_expired(self):
        """Remove sessions idle for more than TTL."""
        now = time.time()
        expired = [
            sid for sid, ctx in self._sessions.items()
            if (now - ctx.last_active) > SESSION_TTL_SECONDS
        ]
        for sid in expired:
            del self._sessions[sid]
            logger.info(f"Session expired: {sid}")

    @property
    def active_count(self) -> int:
        return len(self._sessions)


# ── Follow-Up Detection ──────────────────────────────────────
# This runs BEFORE the SQL pipeline — it only enriches the question text,
# never modifies SQL generation logic.

FOLLOW_UP_SIGNALS = [
    # Pronouns / references
    "what about", "how about", "and for", "same for",
    "and in", "what if", "how does",
    # Short references
    "that area", "that place", "that district", "those",
    "the same", "there", "over there",
    # Continuation
    "show more", "more details", "elaborate", "explain more",
    "tell me more", "go on", "continue",
    # Comparison references
    "compared to that", "vs the previous", "worse than that",
    "better than that", "is it safer",
]

CLARIFICATION_NEEDED_SIGNALS = [
    # Too vague (single word non-data terms)
    "risk", "points", "data", "show", "tell",
    "info", "information", "details", "report",
]


def detect_follow_up(question: str, session: SessionContext) -> dict:
    """
    Detect if a question is a follow-up to the previous conversation.

    Returns:
        {
            "is_follow_up": bool,
            "type": "CONTINUATION" | "COMPARISON" | "EXPANSION" | None,
            "enriched_context": str  # context to prepend to the question
        }
    """
    if not session or not session.turns:
        return {"is_follow_up": False, "type": None, "enriched_context": ""}

    q_lower = question.lower().strip()
    words = q_lower.split()

    # ── Check 1: Explicit follow-up signals ──
    for signal in FOLLOW_UP_SIGNALS:
        if signal in q_lower:
            # It's a follow-up — build context from last turn
            last = session.last_turn
            context = (
                f"[Context from previous question: '{last.question}'. "
                f"Previously discussed entities: {session.last_entities}]"
            )
            ftype = "COMPARISON" if any(w in q_lower for w in ["compared", "vs", "safer", "worse", "better"]) else "CONTINUATION"
            logger.info(f"Follow-up detected ({ftype}): '{question}' follows '{last.question}'")
            return {"is_follow_up": True, "type": ftype, "enriched_context": context}

    # ── Check 2: Very short query after a data turn ──
    # e.g., "Namchi?" or "and Pakyong?" — likely a follow-up
    if len(words) <= 3 and session.turns:
        # Check if the short query contains a place name
        KNOWN_PLACES = [
            "sikkim", "gangtok", "namchi", "mangan", "gyalshing", "pakyong", "soreng",
            "rangpo", "ravangla", "yuksom", "chungthang", "lachen", "dzongu", "nathula",
        ]
        mentioned_place = None
        for place in KNOWN_PLACES:
            if place in q_lower:
                mentioned_place = place
                break

        if mentioned_place and session.last_turn:
            last = session.last_turn
            context = (
                f"[Follow-up: User previously asked '{last.question}' "
                f"and now wants the same analysis for {mentioned_place.title()}]"
            )
            logger.info(f"Short follow-up detected: '{question}' → applying to {mentioned_place}")
            return {"is_follow_up": True, "type": "CONTINUATION", "enriched_context": context}

    return {"is_follow_up": False, "type": None, "enriched_context": ""}


def extract_entities(question: str) -> dict:
    """
    Extract geographic entities from a question for session tracking.
    Pure string matching — no LLM needed.
    """
    q_lower = question.lower()
    entities = {}

    DISTRICTS = ["gangtok", "namchi", "mangan", "gyalshing", "pakyong", "soreng"]
    STATES = ["sikkim", "west bengal", "himachal pradesh", "uttarakhand", "arunachal pradesh"]
    TEHSILS = ["rangpo", "ravangla", "yuksom", "chungthang", "lachen", "dzongu", "nathula"]

    for d in DISTRICTS:
        if d in q_lower:
            entities["district"] = d
            break
    for s in STATES:
        if s in q_lower:
            entities["state"] = s
            break
    for t in TEHSILS:
        if t in q_lower:
            entities["tehsil"] = t
            break

    # Risk level detection
    if any(r in q_lower for r in ["high risk", "dangerous", "critical", "unsafe"]):
        entities["risk_level"] = "high"
    elif any(r in q_lower for r in ["moderate risk", "medium risk", "mid-level"]):
        entities["risk_level"] = "moderate"
    elif any(r in q_lower for r in ["low risk", "safe", "no danger"]):
        entities["risk_level"] = "low"

    return entities


def needs_clarification(question: str, session: SessionContext) -> Optional[str]:
    """
    Check if the question is too vague to process and needs clarification.
    Returns a clarification prompt string, or None if the question is clear enough.
    """
    q_lower = question.lower().strip()
    words = q_lower.split()

    # Don't ask for clarification if we have a follow-up context
    if session and session.turns:
        return None

    # Very short, vague queries with no session context
    if len(words) <= 2:
        # Check if it's a single known term
        if q_lower in ("risk", "show risk", "risk level"):
            return (
                "Which area would you like to check the risk for? I can analyze any district "
                "in Sikkim (e.g., Gangtok, Namchi, Mangan) or the entire state. "
                "For example: \"Show high risk areas in Gangtok\""
            )
        if q_lower in ("points", "show points", "landslide points"):
            return (
                "Could you specify which area and what type of points? For example:\n"
                "• \"How many landslide points in Gangtok?\"\n"
                "• \"Show high risk points in Sikkim\"\n"
                "• \"Moderate risk points in Namchi today\""
            )
        if q_lower in ("data", "show data", "show me data"):
            return (
                "What data would you like to see? I can show you:\n"
                "• Landslide predictions for a specific area\n"
                "• Risk levels across all districts\n"
                "• Probability comparisons between areas\n"
                "Please ask a specific question!"
            )

    return None


def generate_follow_up_suggestions(question: str, answer: str, entities: dict) -> list[str]:
    """
    Generate smart follow-up question suggestions based on what was just asked.
    """
    suggestions = []

    district = entities.get("district")
    state = entities.get("state")
    risk_level = entities.get("risk_level")

    if district:
        OTHER_DISTRICTS = ["gangtok", "namchi", "mangan", "gyalshing", "pakyong", "soreng"]
        others = [d.title() for d in OTHER_DISTRICTS if d != district][:2]
        if others:
            suggestions.append(f"How about {others[0]}?")
        suggestions.append(f"Which tehsil in {district.title()} has the highest risk?")
    elif state:
        suggestions.append("Which district has the most landslide predictions?")
        suggestions.append("Show me high risk areas")

    if risk_level == "high":
        suggestions.append("Show me moderate risk areas too")
    elif risk_level == "moderate":
        suggestions.append("What about high risk areas?")

    if not suggestions:
        suggestions = [
            "Show me district-wise landslide predictions",
            "Which area has the highest risk?",
            "Compare risk between Gangtok and Namchi",
        ]

    return suggestions[:3]


# Singleton
session_manager = SessionManager()
