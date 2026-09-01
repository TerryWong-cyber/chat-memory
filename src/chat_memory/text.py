"""Text tokenization for keyword search.

Chinese has no whitespace, so PG's ``simple`` FTS tokenizer turns a whole Chinese sentence into a
single token — keyword search then can't match. We segment with **jieba** when available and fall
back to ASCII-words + per-CJK-char otherwise. Used to (a) build search keywords at extraction time
and (b) segment keyword queries at recall time.

Install jieba for proper Chinese word segmentation::

    pip install -e ".[zh]"
"""

from __future__ import annotations

import re

# CJK Unified Ideographs + Ext A.
_CJK = r"一-鿿㐀-䶿"
# Fallback pattern: runs of ASCII alnum, OR a single CJK char.
_FALLBACK_TOKEN = re.compile(rf"[a-z0-9]+|[{_CJK}]")


def _is_punct(tok: str) -> bool:
    return not any(c.isalnum() for c in tok)


def tokenize(text: str) -> list[str]:
    """Segment ``text`` into lowercased search tokens.

    Uses jieba when installed (good Chinese word segmentation); otherwise a regex fallback that
    keeps ASCII words and individual CJK characters. Punctuation/whitespace-only tokens dropped.
    """
    text = (text or "").lower()
    try:
        import jieba  # optional dependency ([zh] extra)

        toks = [t.strip() for t in jieba.cut(text) if t.strip()]
    except Exception:
        toks = _FALLBACK_TOKEN.findall(text)
    return [t for t in toks if t and not _is_punct(t)]
