"""rlcheck: Audit verifiable RL reasoning gains against format, decoding, and random-reward confounds."""

from .parser import segment_first_answer, extract_stated_number, extract_last_number, numbers_match
from .metrics import (
    pass_at_k,
    strict_maj_at_k,
    evaluate_rollout_file,
    audit_pair,
    classify_regime,
)

__all__ = [
    "segment_first_answer",
    "extract_stated_number",
    "extract_last_number",
    "numbers_match",
    "pass_at_k",
    "strict_maj_at_k",
    "evaluate_rollout_file",
    "audit_pair",
    "classify_regime",
]
__version__ = "0.1.0"
