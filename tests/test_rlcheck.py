import json
import subprocess
import sys
from pathlib import Path

from rlcheck import (
    audit_pair,
    classify_regime,
    evaluate_rollout_file,
    extract_last_number,
    extract_stated_number,
    pass_at_k,
    segment_first_answer,
    strict_maj_at_k,
)


def test_runaway_segmentation():
    txt = "14 + 29 = 43.\n\nQuestion: What is 5 + 5?\nAnswer: 10"
    seg = segment_first_answer(txt)
    assert extract_stated_number(seg) == "43"
    assert extract_last_number(txt) == "10"


def test_pass_at_k_and_strict_maj():
    assert pass_at_k(8, 1, 1) == 0.125
    assert pass_at_k(8, 1, 8) == 1.0
    assert strict_maj_at_k(["43", "43", "41"], "43") == 1.0
    assert strict_maj_at_k(["43", "41"], "43") == 0.5


def test_regime_classification():
    assert classify_regime(0.02, 0.10)["regime"] == "early_stasis"
    assert classify_regime(0.18, 0.75)["regime"] == "mid_recovery"
    assert classify_regime(0.80, 0.90)["regime"] == "late_sharpening"


def test_cli_demo_and_json(tmp_path: Path):
    out_json = tmp_path / "audit.json"
    res = subprocess.run(
        [sys.executable, "-m", "rlcheck.cli", "demo", "--json", str(out_json)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "rlcheck" in res.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["deltas_pp"]["format_confound"] > 0
    assert data["random_control"]["passed"] is True
