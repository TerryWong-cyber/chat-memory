"""Prompt templates for memory extraction and query reformulation."""

from __future__ import annotations

from ...schema.session import ChatMessage

EXTRACTION_SYSTEM = """You are a memory extraction module for a chat assistant.
Your job is to read the latest exchange and extract durable facts worth remembering long-term.

For EACH candidate fact, output a JSON object with exactly these fields:
{
  "should_save": <bool>,
  "type": "user_profile" | "preference" | "project" | "workflow",
  "category": "<short subtype, e.g. 'language', 'deadline', 'tooling'>",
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
  "factuality": <0.0-1.0>
}

structured_data per type:
- user_profile: {name?, role?, domain_expertise?, primary_language?, timezone?, languages?, seniority?}
- preference:  {preference_key, preference_value, scope: "global"|"project"|"session"}
- project:     {project_name, goal, stack?, repo?, constraints?, status?, deadline?}
- workflow:    {workflow_name, trigger?, steps?, tools?, conventions?}

Scoring guide (be honest and conservative):
- stability: durable facts (identity, preferences, stack) score high; transient states (mood, one-off tasks) score low.
- reuse_value: likely useful in FUTURE conversations? high if cross-session.
- importance: significance to the user's goals/identity.
- specificity: concrete and actionable vs vague.
- factuality: a stated fact vs speculation/inference.

Rules:
- NEVER extract secrets, credentials, API keys, or sensitive PII. Set sensitivity="restricted".
- If the user explicitly asked to remember/note something, set source="user_explicit".
- Prefer specific, durable facts over transient chatter.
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
