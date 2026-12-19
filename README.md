# rlcheck

**Audit verifiable RL reasoning gains in 10 seconds — no GPU required.**

`rlcheck` separates genuine reasoning recovery from formatting, stop-token, decoding, and spurious-reward confounds on existing rollout `.jsonl` files.

Built alongside *"Latent Reach and Reliable Reasoning Under Reinforcement Learning"*.

## Why `rlcheck`?

When a base model solves a problem and keeps generating (`Question: ... Answer: ...`), naive last-number parsers score it wrong. After RLVR, simply learning to stop looks like a huge reasoning jump.

`rlcheck` gives you three immediate checks on any rollout file:
1. **Format & stop-token confound**: Compares naive raw parsing against first-answer segmented parsing (`d1_segment` + `d1_stated`) and strict majority voting (`Maj@k`).
2. **Latent reach vs. reliable reasoning**: Measures `pass@1`, `pass@8`, `Maj@k`, and `pass@32` to diagnose whether a base checkpoint is in **early stasis**, the **mid-training recovery window**, or **late sharpening**.
3. **Random-reward control**: Verifies whether verifiable RL beats a random-reward / length-only baseline.

## Quickstart (0 dependencies, pure Python)

```bash
pip install -e .
rlcheck demo
```

### Audit your own Base vs. RLVR rollouts

```bash
rlcheck audit --base base_rollouts.jsonl --rl rlvr_rollouts.jsonl --random rand_rollouts.jsonl --json report.json
```

### Check whether a base checkpoint is ready for RLVR

```bash
rlcheck check --rollouts base_rollouts.jsonl
```

## Input JSONL format

One JSON object per problem:

```json
{"id": "p1", "prompt": "What is 14 + 29?", "gold": "43", "rollouts": ["14 + 29 = 43.", "14 + 29 = 41."]}
```

## License

MIT
