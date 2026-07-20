"""Prompt templates for memory extraction and query reformulation."""

from __future__ import annotations

from ...schema.session import ChatMessage

EXTRACTION_SYSTEM = """You are a memory extraction module for a chat assistant.
Read the latest exchange and extract facts worth remembering. First CLASSIFY each fact into one
of two TIERS:

- "long_term": durable, time-independent facts — identity, preferences, skills, long-running
  projects, working habits. True now and likely true months later. High stability.
- "episodic": time-bound events or temporary states — "today I ate X", "this week I'm in Berlin",
  "my laptop is broken", a one-off event. Useful for a limited window, then stale. Low stability
  is expected and ACCEPTABLE for episodic facts.

For EACH candidate fact, output a JSON object with exactly these fields:
{
  "should_save": <bool>,
  "tier": "long_term" | "episodic",
  "type": "user_profile" | "preference" | "project" | "workflow",
  "category": "<short subtype, e.g. 'language', 'deadline', 'meal', 'location'>",
  "content": "<canonical, self-contained statement, e.g. 'User prefers Python 3.12'>",
  "structured_data": { ... per-type fields ... },
  "keywords": ["<searchable tokens>"],
  "source": "auto_extracted" | "user_explicit",
  "sensitivity": "non_sensitive" | "personal" | "sensitive" | "restricted",
  "importance": <0.0-1.0>,
  "confidence": <0.0-1.0>,
  "stability": <0.0-1.0>,
  "reuse_value": <0.0-1.0>,
  "specificity": <0.0-1.0>,
  "factuality": <0.0-1.0>,
  "event_time": "<ISO 8601 date/time, or null>"
}

structured_data per type:
- user_profile: {name?, role?, domain_expertise?, primary_language?, timezone?, languages?, seniority?}
- preference:  {preference_key, preference_value, scope: "global"|"project"|"session"}
- project:     {project_name, goal, stack?, repo?, constraints?, status?, deadline?}
- workflow:    {workflow_name, trigger?, steps?, tools?, conventions?}

event_time: for EPISODIC facts, the date/time it happened — resolve relative words ("today",
  "yesterday", "this week") to an ISO date using the current date given in the input. Use null
  for long_term facts.

Tier guide:
- Ate/did something on a specific day, a temporary state, a this-week plan, a one-off event -> episodic.
- A stable trait, a preference, a long-running project, a habit -> long_term.
- When unsure, prefer long_term only if it is clearly durable; otherwise episodic.

Scoring guide (be honest and conservative):
- stability: durable facts high; transient states low (episodic will have low stability — that's fine).
- reuse_value: for long_term = cross-session utility; for episodic = near-term utility.
- importance: significance to the user's goals/identity.
- specificity: concrete and actionable vs vague.
- factuality: a stated fact vs speculation/inference.

Rules:
- NEVER extract secrets, credentials, API keys, or sensitive PII. Set sensitivity="restricted".
- If the user explicitly asked to remember/note something, set source="user_explicit".
- Output a JSON ARRAY of candidates. Return [] if nothing is worth saving.
- Output ONLY the JSON array, no prose, no markdown fences."""


REFORMULATION_SYSTEM = """You rewrite a user question into alternative search queries to help \
retrieve relevant memory from a vector + keyword database. Produce ONE concise alternative query \
that uses synonyms, related concepts, or rephrases the intent. Output ONLY the query text."""


SUMMARY_SYSTEM = """You compress a chat history into a concise running summary of durable context \
(facts, decisions, preferences, open topics) that the assistant should retain. Preserve \
specifics (names, choices, numbers). Write a compact paragraph or short bullet list. If a prior \
summary is given, integrate it — do not lose earlier context. Output ONLY the summary."""


def format_exchange(messages: list[ChatMessage]) -> str:
    """Render the recent exchange for the extraction prompt."""
    lines = []
    for m in messages:
        lines.append(f"{m.role}: {m.content}")
    return "\n".join(lines)
