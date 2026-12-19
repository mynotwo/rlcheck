"""Command-line interface for rlcheck."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .metrics import audit_pair, classify_regime, evaluate_rollout_file


def _pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def _print_check(m: Dict[str, Any], path: Path) -> None:
    reg = classify_regime(m["pass@1"], m["pass@32"])
    print(f"\nrlcheck · Single-Checkpoint Readiness ({path.name})")
    print("-" * 56)
    print(f"  Problems / draws : {m['n_problems']} problems x {m['draws_per_problem']} draws")
    print(f"  Raw pass@1       : {_pct(m['raw_pass@1'])}  (runaway rate: {_pct(m['runaway_rate'])})")
    print(f"  Audited pass@1   : {_pct(m['pass@1'])}  (format confound: {m['format_confound_pp']:+.1f} pp)")
    print(f"  Audited pass@8   : {_pct(m['pass@8'])}")
    print(f"  Audited Maj@k    : {_pct(m['maj@k'])}")
    print(f"  Latent pass@32   : {_pct(m['pass@32'])}")
    print("-" * 56)
    print(f"  Regime  : {reg['regime']}")
    print(f"  Verdict : {reg['verdict']}\n")


def _print_audit(res: Dict[str, Any]) -> None:
    b, r, d = res["base"], res["rl"], res["deltas_pp"]
    print("\nrlcheck · Verifiable RL Audit")
    print("=" * 62)
    print(f"  {'Metric':<22} {'Base':>10} {'RLVR':>10} {'Delta':>12}")
    print("-" * 62)
    print(f"  {'Raw pass@1':<22} {_pct(b['raw_pass@1']):>10} {_pct(r['raw_pass@1']):>10} {d['naive_pass@1']:>+10.1f} pp")
    print(f"  {'Audited pass@1':<22} {_pct(b['pass@1']):>10} {_pct(r['pass@1']):>10} {d['audited_pass@1']:>+10.1f} pp")
    print(f"  {'Audited Maj@k':<22} {_pct(b['maj@k']):>10} {_pct(r['maj@k']):>10} {d['audited_maj@k']:>+10.1f} pp")
    print(f"  {'Latent reach (p@32)':<22} {_pct(b['pass@32']):>10} {_pct(r['pass@32']):>10} {d['latent_reach_pass@32']:>+10.1f} pp")
    print("-" * 62)
    print(f"  Format/stop confound : {d['format_confound']:+.1f} pp  (Base runaway: {_pct(b['runaway_rate'])})")
    print(f"  Regime               : {res['diagnosis']['regime']}")
    print(f"  Verdict              : {res['diagnosis']['verdict']}")
    if "random_control" in res:
        rc = res["random_control"]
        status = "PASS (verifiable signal > random)" if rc["passed"] else "WARN (random reward matches RLVR)"
        print(f"  Random-reward check  : {status} ({rc['verifiable_minus_random_pp']:+.1f} pp margin)")
    print("=" * 62 + "\n")


def _demo_paths() -> tuple[Path, Path, Path]:
    root = Path(__file__).resolve().parents[2] / "examples"
    return root / "sample_base.jsonl", root / "sample_rl.jsonl", root / "sample_random.jsonl"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rlcheck",
        description="Audit verifiable RL reasoning gains against format, decoding, and random-reward confounds.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Check a single base checkpoint's latent reach & RL readiness.")
    p_check.add_argument("--rollouts", type=Path, required=True, help="JSONL file of sampled rollouts.")
    p_check.add_argument("--json", type=Path, default=None, help="Optional path to write JSON result.")

    p_audit = sub.add_parser("audit", help="Compare Base vs RLVR (and optional Random-Reward control).")
    p_audit.add_argument("--base", type=Path, required=True, help="Base checkpoint rollouts JSONL.")
    p_audit.add_argument("--rl", type=Path, required=True, help="RLVR checkpoint rollouts JSONL.")
    p_audit.add_argument("--random", type=Path, default=None, help="Optional random-reward control JSONL.")
    p_audit.add_argument("--json", type=Path, default=None, help="Optional path to write JSON result.")

    p_demo = sub.add_parser("demo", help="Run a 1-second audit on bundled sample data.")
    p_demo.add_argument("--json", type=Path, default=None, help="Optional path to write JSON result.")

    args = parser.parse_args(argv)

    if args.cmd == "check":
        m = evaluate_rollout_file(args.rollouts)
        _print_check(m, args.rollouts)
        if args.json:
            args.json.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "audit":
        b = evaluate_rollout_file(args.base)
        r = evaluate_rollout_file(args.rl)
        rand = evaluate_rollout_file(args.random) if args.random else None
        res = audit_pair(b, r, rand)
        _print_audit(res)
        if args.json:
            args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "demo":
        base_p, rl_p, rand_p = _demo_paths()
        b = evaluate_rollout_file(base_p)
        r = evaluate_rollout_file(rl_p)
        rand = evaluate_rollout_file(rand_p)
        res = audit_pair(b, r, rand)
        _print_audit(res)
        if args.json:
            args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
