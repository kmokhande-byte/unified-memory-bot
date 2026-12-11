"""LLM-backed fact-extraction gate.

Raw conversation turns contain mostly noise ("ok", "makes sense", "try
again"). This module turns a list of turns into a small set of *durable,
atomic facts* - preferences, decisions and project state - and drops
everything else before it can reach the vector store.

Two extraction modes are available:

* ``llm``  - calls an OpenAI-compatible chat-completions endpoint and requires
  a strict JSON response, validated with pydantic.
* ``mock`` - a deterministic, offline heuristic gate used for tests and for
  running with no API key. It filters conversational noise, splits sentences
  and classifies the survivors.

``auto`` (the default) uses the LLM when ``OPENAI_API_KEY`` is set and the
mock gate otherwise, falling back to the mock gate if a live call fails.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

__all__ = [
    "ExtractedFact",
    "ExtractionResult",
    "FactExtractor",
    "HeuristicExtractor",
    "LLMExtractor",
    "Turn",
    "normalize_turn",
]

#: Canonical categories a fact may belong to.
FACT_CATEGORIES = ("preference", "decision", "project_state", "fact")

#: Short utterances that never carry durable information.
NOISE_PHRASES = frozenset(
    {
        "ok",
        "okay",
        "k",
        "sure",
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "nah",
        "thanks",
        "thank you",
        "thx",
        "cool",
        "nice",
        "great",
        "awesome",
        "perfect",
        "sweet",
        "done",
        "next",
        "continue",
        "go ahead",
        "go on",
        "keep going",
        "try again",
        "retry",
        "makes sense",
        "sounds good",
        "sounds right",
        "that works",
        "works for me",
        "fine by me",
        "got it",
        "i see",
        "understood",
        "roger",
        "noted",
        "interesting",
        "hmm",
        "hm",
        "lol",
        "ha",
        "haha",
        "wow",
        "uh",
        "um",
        "alright",
        "all right",
        "fair enough",
        "good",
        "good idea",
        "let's do it",
        "do it",
        "please continue",
        "carry on",
        "no problem",
        "np",
        "same",
        "agreed",
    }
)

_NOISE_PATTERN = re.compile(
    r"^(?:(?:ok|okay|sure|yes|no|yeah|thanks|got it|cool|nice|great|perfect|"
    r"makes sense|sounds good|try again|continue|go ahead|done)[\s.!,-]*)+$",
    re.IGNORECASE,
)

_PREFERENCE_MARKERS = (
    "prefer",
    "prefers",
    "preferred",
    "like",
    "likes",
    "love",
    "hate",
    "favorite",
    "favourite",
    "rather",
    "always use",
    "never use",
    "i want",
    "we want",
    "i'd rather",
    "would rather",
    "enjoy",
)
_DECISION_MARKERS = (
    "decided",
    "decide",
    "decision",
    "chose",
    "choose",
    "chosen",
    "picked",
    "pick",
    "migrat",
    "switch",
    "moved to",
    "moving to",
    "we use",
    "i use",
    "we're using",
    "we are using",
    "going with",
    "went with",
    "settled on",
    "standardiz",
    "adopt",
    "upgraded",
    "downgraded",
)
_PROJECT_MARKERS = (
    "project",
    "building",
    "build ",
    "built",
    "shipped",
    "ship ",
    "launched",
    "launch",
    "deployed",
    "deploy",
    "release",
    "sprint",
    "deadline",
    "milestone",
    "roadmap",
    "repo",
    "repository",
    "codebase",
    "working on",
    "in progress",
    "blocked",
    "backend",
    "frontend",
    "database",
    "api",
    "service",
)

#: Words that indicate the turn is really a question to the assistant.
_ASSISTANT_QUESTION_MARKERS = (
    "what do you think",
    "what do you suggest",
    "can you",
    "could you",
    "would you",
    "how do i",
    "how can i",
    "should i",
    "is it possible",
    "do you know",
    "explain",
    "show me",
    "help me",
)


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace and strip trailing punctuation."""
    cleaned = re.sub(r"\s+", " ", text.replace("\u2019", "'").replace("\u2018", "'")).strip()
    return cleaned.strip(" .,!?;:")


def normalize_turn(turn: str | dict[str, Any] | Any) -> str:
    """Coerce a turn (string, pydantic ``Turn`` or ``{"role", "content"}`` dict) to text."""
    if isinstance(turn, str):
        return turn
    if isinstance(turn, dict):
        content = turn.get("content", "")
        if isinstance(content, list):  # OpenAI-style content parts
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text", "")))
                else:
                    parts.append(str(part))
            return " ".join(parts)
        return str(content)
    content = getattr(turn, "content", None)  # pydantic Turn or similar model
    if content is not None:
        return str(content)
    raise TypeError(f"unsupported turn type: {type(turn)!r}")


class Turn(BaseModel):
    """A single conversation message."""

    role: str = Field(default="user", description="user, assistant or system")
    content: str = Field(description="Message text")

    @classmethod
    def coerce(cls, turn: str | dict[str, Any] | Turn) -> Turn:
        """Build a Turn from a string, a mapping or an existing Turn."""
        if isinstance(turn, Turn):
            return turn
        if isinstance(turn, str):
            return cls(role="user", content=turn)
        if isinstance(turn, dict):
            return cls(role=str(turn.get("role", "user")), content=normalize_turn(turn))
        raise TypeError(f"unsupported turn type: {type(turn)!r}")


class ExtractedFact(BaseModel):
    """One atomic, durable fact extracted from conversation."""

    text: str = Field(min_length=3, description="Self-contained atomic fact")
    category: str = Field(default="fact", description="preference|decision|project_state|fact")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        value = (value or "fact").strip().lower()
        return value if value in FACT_CATEGORIES else "fact"

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()


@dataclass
class ExtractionResult:
    """Outcome of one extraction pass."""

    facts: list[ExtractedFact] = field(default_factory=list)
    mode: str = "mock"
    fallback_used: bool = False
    error: str | None = None

    def __iter__(self):  # convenience: allow ``for fact in result``
        return iter(self.facts)

    def __len__(self) -> int:
        return len(self.facts)


EXTRACTION_PROMPT = """You are a memory curator for a coding assistant.
Read the conversation turns and extract ONLY durable, atomic facts that will
still be true and useful weeks from now:

- preferences ("User prefers dark mode editors")
- decisions ("User migrated the backend from MySQL to Postgres")
- project state ("Project acme-api is deployed on Fly.io")

Rules:
1. Each fact must be a single self-contained sentence that makes sense alone.
   Resolve pronouns ("I" -> "User", "we" -> "User's team").
2. Skip greetings, acknowledgements, filler ("ok", "try again", "makes sense"),
   questions to the assistant, plans the user has not committed to, and
   temporary context such as the current date or the file being edited.
3. Never invent details that are not in the turns.
4. Prefer 0 facts over low-value facts.

Respond with JSON only, shaped exactly like:
{"facts": [{"text": "...", "category": "preference|decision|project_state|fact", "confidence": 0.0}]}
"""


def _sentence_split(text: str) -> list[str]:
    """Split text into sentence-like units, keeping short fragments together."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in sentences if s.strip()]


class HeuristicExtractor:
    """Deterministic offline extractor used for tests and zero-key setups.

    Filters noise, splits turns into sentences and keeps sentences that state
    a preference, a decision or project state.
    """

    def __init__(self, min_words: int = 4, max_facts_per_turn: int = 5) -> None:
        self.min_words = min_words
        self.max_facts_per_turn = max_facts_per_turn

    def extract(self, turns: Sequence[str]) -> list[ExtractedFact]:
        facts: list[ExtractedFact] = []
        seen: set[str] = set()
        for turn in turns:
            for fact in self._extract_turn(turn):
                key = _normalize(fact.text)
                if key in seen:
                    continue
                seen.add(key)
                facts.append(fact)
        return facts

    def _extract_turn(self, raw: str) -> list[ExtractedFact]:
        text = raw.strip()
        if not text or self._is_noise(text):
            return []
        facts: list[ExtractedFact] = []
        for sentence in _sentence_split(text)[: self.max_facts_per_turn]:
            fact = self._classify(sentence)
            if fact is not None:
                facts.append(fact)
        return facts

    def _is_noise(self, text: str) -> bool:
        normalized = _normalize(text)
        if not normalized:
            return True
        if normalized in NOISE_PHRASES or _NOISE_PATTERN.match(normalized):
            return True
        if len(normalized.split()) < self.min_words:
            return True
        lowered = normalized.lower()
        if any(marker in lowered for marker in _ASSISTANT_QUESTION_MARKERS):
            return True
        return text.strip().endswith("?") and len(normalized.split()) <= 8

    def _classify(self, sentence: str) -> ExtractedFact | None:
        normalized = _normalize(sentence)
        if not normalized or normalized.lower() in NOISE_PHRASES:
            return None
        lowered = f" {normalized.lower()} "
        if any(marker in lowered for marker in _DECISION_MARKERS):
            category, confidence = "decision", 0.85
        elif any(marker in lowered for marker in _PREFERENCE_MARKERS):
            category, confidence = "preference", 0.8
        elif any(marker in lowered for marker in _PROJECT_MARKERS):
            category, confidence = "project_state", 0.75
        elif re.search(r"\b(i|we|my|our)\b", lowered):
            category, confidence = "fact", 0.6
        else:
            return None
        if len(normalized.split()) < self.min_words:
            return None
        return ExtractedFact(text=normalized, category=category, confidence=confidence)


class LLMExtractor:
    """Extracts facts with an OpenAI-compatible chat-completions endpoint.

    Uses stdlib HTTP (no SDK dependency) with a hard timeout. Any failure is
    surfaced to :class:`FactExtractor`, which can fall back to the heuristic
    gate.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 20.0,
        max_facts: int = 12,
        http_post: Callable[[str, dict[str, str], bytes, float], dict[str, Any]] | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.timeout_seconds = timeout_seconds
        self.max_facts = max_facts
        self._http_post = http_post or _default_http_post

    def extract(self, turns: Sequence[str]) -> list[ExtractedFact]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; LLM extraction unavailable")
        transcript = "\n".join(f"- {turn}" for turn in turns if turn.strip())
        if not transcript:
            return []
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": f"Conversation turns:\n{transcript}"},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        response = self._http_post(f"{self.base_url}/chat/completions", headers, body, self.timeout_seconds)
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected LLM response shape: {exc}") from exc
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"LLM returned invalid JSON contract: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("facts"), list):
            # A type violation from the remote service, not a caller mistake.
            raise RuntimeError("LLM returned invalid JSON contract: expected {'facts': [...]}")  # noqa: TRY004
        facts: list[ExtractedFact] = []
        for item in data["facts"]:
            try:
                fact = ExtractedFact.model_validate(item)
            except ValidationError as exc:
                # Drop malformed entries instead of discarding the whole batch.
                logger.debug("dropping malformed LLM fact %r: %s", item, exc)
                continue
            if fact.confidence >= 0.5:
                facts.append(fact)
        return facts[: self.max_facts]


def _default_http_post(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> dict[str, Any]:
    """POST JSON with a timeout; returns the decoded JSON response."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc
    except (TimeoutError, OSError) as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc


class FactExtractor:
    """Fact-extraction gate with LLM, mock and auto modes.

    Args:
        mode: ``"auto"`` (default), ``"llm"`` or ``"mock"``.
        llm: Optional pre-built :class:`LLMExtractor`.
        heuristic: Optional pre-built :class:`HeuristicExtractor`.
        fallback: When True (default), LLM failures fall back to the heuristic
            gate instead of raising.

    Environment:
        ``UMEMB_EXTRACTOR`` overrides the mode; ``OPENAI_API_KEY`` enables the
        LLM path in ``auto`` mode.
    """

    def __init__(
        self,
        mode: str | None = None,
        llm: LLMExtractor | None = None,
        heuristic: HeuristicExtractor | None = None,
        fallback: bool = True,
    ) -> None:
        self.mode = (mode or os.environ.get("UMEMB_EXTRACTOR", "auto")).lower()
        if self.mode not in {"auto", "llm", "mock"}:
            raise ValueError(f"invalid extractor mode: {self.mode!r}")
        self.llm = llm or LLMExtractor()
        self.heuristic = heuristic or HeuristicExtractor()
        self.fallback = fallback

    @property
    def resolved_mode(self) -> str:
        """Mode that will actually run for this configuration."""
        if self.mode == "mock":
            return "mock"
        if self.mode == "llm":
            return "llm"
        return "llm" if self.llm.api_key else "mock"

    def extract(self, turns: Iterable[str | dict[str, Any] | Turn]) -> ExtractionResult:
        """Extract durable facts from conversation turns."""
        texts = [normalize_turn(turn) for turn in turns]
        mode = self.resolved_mode
        if mode == "mock":
            return ExtractionResult(facts=self.heuristic.extract(texts), mode="mock")
        if self.mode == "llm" and not self.llm.api_key:
            raise RuntimeError("extractor mode is 'llm' but OPENAI_API_KEY is not set")
        try:
            return ExtractionResult(facts=self.llm.extract(texts), mode="llm")
        except Exception as exc:  # network, auth, malformed JSON - degrade cleanly
            if not self.fallback:
                raise
            logger.warning("LLM extraction failed (%s); using heuristic fallback", exc)
            return ExtractionResult(
                facts=self.heuristic.extract(texts),
                mode="mock",
                fallback_used=True,
                error=str(exc),
            )
