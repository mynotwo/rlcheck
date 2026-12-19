"""Core metrics, confound decomposition, regime diagnosis, and random-reward control."""

from __future__ import annotations
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .parser import (
    extract_last_number,
    extract_stated_number,
    numbers_match,
    segment_first_answer,
)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - math.comb(n - c, k_eff) / math.comb(n, k_eff)


def strict_maj_at_k(preds: List[Optional[str]], gold: str) -> float:
    """Strict majority vote over extracted answers (ignores None; ties broken deterministically)."""
    valid = [p for p in preds if p is not None]
    if not valid:
        return 0.0
    counts = Counter(valid)
    top_count = max(counts.values())
    winners = [ans for ans, cnt in counts.items() if cnt == top_count]
    if len(winners) > 1:
        # Conservative tie handling: count fraction of tied winners that match gold
        return sum(1.0 for w in winners if numbers_match(w, gold)) / len(winners)
    return 1.0 if numbers_match(winners[0], gold) else 0.0


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_rollouts(rows: Iterable[Dict[str, Any]], ks: tuple[int, ...] = (1, 8, 32)) -> Dict[str, Any]:
    """Evaluate a list of problem records.

    Each record should have:
      - 'gold' (or 'answer'): ground-truth numeric answer
      - 'rollouts' (or 'responses'): list[str] of sampled completions
      - optional 'prompt': str
    """
    rows = list(rows)
    if not rows:
        raise ValueError("No records found in rollout file.")

    pass_sums = {k: 0.0 for k in ks}
    raw_pass1_sum = 0.0
    maj_sum = 0.0
    raw_maj_sum = 0.0
    runaway_count = 0
    total_rollouts = 0
    max_n = 0

    for rec in rows:
        gold = str(rec.get("gold", rec.get("answer", "")))
        prompt = str(rec.get("prompt", ""))
        rollouts = rec.get("rollouts", rec.get("responses", []))
        n = len(rollouts)
        if n == 0:
            continue
        max_n = max(max_n, n)
        total_rollouts += n

        audited_preds: List[Optional[str]] = []
        raw_preds: List[Optional[str]] = []
        c_audited = 0
        c_raw = 0

        for txt in rollouts:
            seg = segment_first_answer(txt, prompt=prompt)
            if len(seg) < len(txt.strip()) * 0.9:
                runaway_count += 1
            p_aud = extract_stated_number(seg)
            p_raw = extract_last_number(txt)
            audited_preds.append(p_aud)
            raw_preds.append(p_raw)
            if numbers_match(p_aud, gold):
                c_audited += 1
            if numbers_match(p_raw, gold):
                c_raw += 1

        for k in ks:
            pass_sums[k] += pass_at_k(n, c_audited, k)
        raw_pass1_sum += pass_at_k(n, c_raw, 1)
        maj_sum += strict_maj_at_k(audited_preds, gold)
        raw_maj_sum += strict_maj_at_k(raw_preds, gold)

    m = len(rows)
    metrics = {f"pass@{k}": round(pass_sums[k] / m, 4) for k in ks}
    metrics["maj@k"] = round(maj_sum / m, 4)
    metrics["raw_pass@1"] = round(raw_pass1_sum / m, 4)
    metrics["raw_maj@k"] = round(raw_maj_sum / m, 4)
    metrics["format_confound_pp"] = round((metrics["pass@1"] - metrics["raw_pass@1"]) * 100.0, 2)
    metrics["runaway_rate"] = round(runaway_count / max(total_rollouts, 1), 4)
    metrics["n_problems"] = m
    metrics["draws_per_problem"] = max_n
    return metrics


def evaluate_rollout_file(path: Path, ks: tuple[int, ...] = (1, 8, 32)) -> Dict[str, Any]:
    return evaluate_rollouts(load_jsonl(path), ks=ks)


def classify_regime(base_pass1: float, base_reach: float, rl_pass1: Optional[float] = None) -> Dict[str, str]:
    """Classify checkpoint into one of the three empirical regimes:
    - early_stasis: low latent reach (< 0.20)
    - mid_recovery: meaningful latent reach (>= 0.20) with large reach-to-pass@1 headroom (>= 0.15)
    - late_sharpening: high base pass@1 (>= 0.65) or narrow headroom (< 0.15)
    """
    headroom = base_reach - base_pass1
    if base_reach < 0.20:
        return {
            "regime": "early_stasis",
            "verdict": "Early stasis: base lacks latent reach; RLVR is unlikely to invent new reasoning.",
        }
    if headroom >= 0.15 and base_pass1 < 0.65:
        extra = ""
        if rl_pass1 is not None:
            gain = (rl_pass1 - base_pass1) * 100.0
            extra = f" Observed pass@1 recovery: {gain:+.1f} pp."
        return {
            "regime": "mid_recovery",
            "verdict": f"Recovery window: sparse latent reach ({base_reach*100:.1f}%) with {headroom*100:.1f} pp headroom for RLVR.{extra}",
        }
    return {
        "regime": "late_sharpening",
        "verdict": f"Late sharpening: base is already reliable ({base_pass1*100:.1f}% pass@1); RLVR mostly sharpens within ceiling.",
    }


def audit_pair(
    base_metrics: Dict[str, Any],
    rl_metrics: Dict[str, Any],
    random_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare Base vs RLVR (and optional Random-Reward control)."""
    naive_gain_pp = round((rl_metrics["raw_pass@1"] - base_metrics["raw_pass@1"]) * 100.0, 2)
    true_pass1_gain_pp = round((rl_metrics["pass@1"] - base_metrics["pass@1"]) * 100.0, 2)
    maj_gain_pp = round((rl_metrics["maj@k"] - base_metrics["maj@k"]) * 100.0, 2)
    reach_gain_pp = round((rl_metrics["pass@32"] - base_metrics["pass@32"]) * 100.0, 2)
    confound_pp = round(naive_gain_pp - true_pass1_gain_pp, 2)

    regime = classify_regime(
        base_pass1=base_metrics["pass@1"],
        base_reach=base_metrics["pass@32"],
        rl_pass1=rl_metrics["pass@1"],
    )

    result: Dict[str, Any] = {
        "base": base_metrics,
        "rl": rl_metrics,
        "deltas_pp": {
            "naive_pass@1": naive_gain_pp,
            "audited_pass@1": true_pass1_gain_pp,
            "format_confound": confound_pp,
            "audited_maj@k": maj_gain_pp,
            "latent_reach_pass@32": reach_gain_pp,
        },
        "diagnosis": regime,
    }

    if random_metrics is not None:
        rand_gain_pp = round((random_metrics["pass@1"] - base_metrics["pass@1"]) * 100.0, 2)
        verifiable_margin_pp = round(true_pass1_gain_pp - rand_gain_pp, 2)
        result["random_control"] = {
            "metrics": random_metrics,
            "random_pass@1_gain_pp": rand_gain_pp,
            "verifiable_minus_random_pp": verifiable_margin_pp,
            "passed": verifiable_margin_pp > 2.0,
        }

    return result
