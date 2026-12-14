---
description: Run the evaluation harness and compare agent vs diff_only
argument-hint: "[case filter, optional]"
---

This calls a real LLM (free-tier rate limits, or real cost with a paid provider) — confirm with me
and tell me which provider/model will be used before running.

1. Run `uv run ai-reviewer eval --mode diff_only $ARGUMENTS` and `uv run ai-reviewer eval --mode agent $ARGUMENTS`.
2. Compare the two result files in `eval/results/`: recall, precision, false positives on clean cases,
   tokens, cost, duration.
3. For every missed expected finding and every false positive, give a one-line hypothesis why
   (prompt, tool missing, budget, matching rule).
4. Propose at most 3 concrete changes to improve precision first, recall second. Do not apply them yet.
