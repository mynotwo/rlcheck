"""First-answer segmentation and stated-number extraction (d1_segment / d1_stated)."""

from __future__ import annotations
import re
from typing import Optional

# Boundary markers where unlocked base models start hallucinating a new problem
_RUNAWAY_RE = re.compile(
    r"(?:\n\s*(?:Question|Problem|Q|Prompt|Exercise|Example)\s*[:#0-9]"
    r"|\n\s*###\s*(?:Question|Problem)"
    r"|\n\s*---+\s*\n)",
    re.IGNORECASE,
)

_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_STATED_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer\s*[:=]|therefore[^.\n]{0,40}is)\s*[:=]?\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def segment_first_answer(text: str, prompt: str = "") -> str:
    """Truncate a rollout to its first answer segment (d1_segment).

    Removes echoed prompt prefix if present and cuts off runaway continuations
    where an unlocked base model generates new Question:/Problem: blocks.
    """
    if not text:
        return ""
    s = text
    if prompt and s.startswith(prompt):
        s = s[len(prompt):]
    m = _RUNAWAY_RE.search(s)
    if m:
        s = s[: m.start()]
    return s.strip()


def _clean_num(raw: str) -> Optional[str]:
    s = raw.strip().replace(",", "").replace("$", "")
    if not s:
        return None
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return None


def extract_stated_number(segment: str) -> Optional[str]:
    """Extract the stated final numeric answer from a truncated first-answer segment."""
    if not segment:
        return None
    for pattern in (_BOXED_RE, _HASH_RE, _STATED_RE):
        matches = pattern.findall(segment)
        if matches:
            num = _clean_num(matches[-1])
            if num is not None:
                return num
    # Fallback: last number in the truncated first-answer segment
    return extract_last_number(segment)


def extract_last_number(text: str) -> Optional[str]:
    """Extract the last numeric token from raw (untruncated) text."""
    if not text:
        return None
    matches = _NUM_RE.findall(text)
    if not matches:
        return None
    return _clean_num(matches[-1])


def numbers_match(pred: Optional[str], gold: Optional[str], tol: float = 1e-6) -> bool:
    """Compare two extracted numeric strings."""
    if pred is None or gold is None:
        return False
    p = _clean_num(str(pred))
    g = _clean_num(str(gold))
    if p is None or g is None:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) <= tol
    except ValueError:
        return False
